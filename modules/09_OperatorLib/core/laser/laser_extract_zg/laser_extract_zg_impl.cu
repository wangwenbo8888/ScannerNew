/**
 * @file laser_extract_zg_impl.cu
 * @brief ZG 语义激光提取算子（laser_extract_zg）— CUDA 五内核实现
 *
 * 照 ZG 原版 LaserExtractGPU_v140u 五实跑内核结构（prodline_benchmark/ZG/
 * zl/算子说明 §2.2/§4）：
 *   K1 SearchCandidate：2D 网格、线程/(3 列格 × 行)，六门＋A1 掩膜门＋
 *      A7 宽饱和分支，过门写 8B 点记录 {y, x}（全局原子计数）＋maskIdx
 *      格登记（atomicCAS 首写胜——同 CPU first-write-wins 语义）。
 *   K1b SatDedup（本仓 A7 增补，原版无）：每行饱和锚点按 ax 排序后做
 *      CPU 串行去重的等价实现（保留组首，杀点标 DEAD＋登记格重指组首）。
 *   K2 AdjustCounter：单线程把计数钳回 maxCapacity。
 *   K3 ConnectNbr：逐点找下一行接班人（同格→左格→右格，|dx|<linkDx），
 *      atomicOr 认领位竞争（败者即止，同原版）。
 *   K4 GetLineHead：未被认领＋(minChainPoints-1) 代下家 → 线头。
 *   K5 FitSubCenter：逐点 log 域 1/3 像素 15 抽头抛物线拟合（f32 位技巧
 *      ln＋f64 累加/求解，数值管线逐字对齐 CPU 核心 zg_extract_core.cpp）。
 * 收尾（宿主）：pts/subX/heads 一次 D2H → 头按 (y,x) 排序复原 CPU 行主序
 * → zgex::DecodeChains 链解码＋断线重连（与 CPU 路径同一份代码）→
 * 上层平铺上传（laser_extract_zg.cpp finishLines）。
 *
 * 与 CPU 核心的已登记偏差（D-1 等价类，同 ZG 原版 GPU 承认域）：
 *   ① 点表授予序：线程并发原子序 ≠ CPU 行主序（头排序后线序复原；
 *      ConnectNbr 认领竞争败者即止——两父抢一子时胜者随机，点集等价）。
 *   ② A7 饱和锚点：同平顶多格锚 ax 互差 ≤1-2px，GPU 保留 ax 最小者
 *      （CPU 保留扫描序首者），锚点差 ≤2px。
 *   ③ 右缘 at(x==w) 读：CPU 读下一行首列（宿主 step==w），GPU 读行垫
 *      字节（设备 step 对齐）——两者皆"调用方缓冲内任意字节"（原版
 *      D-14 照录口径，实测图像右缘亮峰才可达）。
 *   ④ 容量溢出行为：CPU 逐行 break（后续行不计 drops），GPU 全扫描只
 *      跳写（drops 照记）——仅候选 >maxCapacity(默认 25 万) 时可达。
 */

#include "laser_extract_zg_pimpl.h"
#include "common/calib_logging.h"

#include <opencv2/core/cuda_stream_accessor.hpp>
#include <opencv2/cudaarithm.hpp>   // cv::cuda::countNonZero（零点帧收尾判「掩膜全零」）
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace calib {

// ============================================================================
// 文件内常量（内核/宿主共用；不入 pimpl——内核不可及私有嵌套类成员）
// ============================================================================

constexpr int kZgMaxLineHeads = 100000;  // GetLineHead 线头上限基值（原版写死）
constexpr int kZgSatListCap = 64;        // A7 每行饱和锚点 sidecar 容量
                                         // （一行 >64 个过门饱和锚＝病态，
                                         //  超出者免去重收下，安全降级）
constexpr unsigned kZgDeadBit = 0x4000u;   // w1 位 14：A7 去重杀点标记
constexpr unsigned kZgClaimBit = 0x1000u;  // w1 位 12：认领位（同原版）

// ============================================================================
// K1 SearchCandidate — 线程/(cell, row)，六门＋A1＋A7
// ============================================================================

struct ZgScanParams {
    int w, h, cw;
    int margin, colLo, blurW;
    int lowThreshold;
    int plateauMaxEq;
    int useMask;        // 0/1（适配器 useMask）
    int wideSaturation; // 0/1（A7）
    int satPlateauCap, satShoulderDist, satShoulderGate;
    int maxCapacity;
};

__global__ void ZgSearchCandidateKernel(
    const unsigned char* __restrict__ gray, size_t stride,
    const unsigned char* __restrict__ mask, size_t maskStride,
    ZgScanParams p,
    uint2* __restrict__ pts,
    uint32_t* __restrict__ maskIdx,
    int* __restrict__ stats,            // [0]=count [1..6]=drops
    int2* __restrict__ satRec,          // 可空（!wideSaturation）
    int* __restrict__ satCount)
{
    const int cx = blockIdx.x * blockDim.x + threadIdx.x;
    const int ry = blockIdx.y * blockDim.y + threadIdx.y;   // 扫描行序（0=margin 行）
    if (3 * cx + p.colLo >= p.w) return;                    // CPU: while(3*cx+colLo<w)
    const int y = p.margin + ry;
    if (y > p.h - p.margin) return;                         // 行域 [margin, h-margin] 含端

    const unsigned char* row = gray + (size_t)y * stride;
    // at(x==w) 越行读防线：仅 stride==w 且 y==h-1（margin==1 病态配置）时
    // 越缓冲——读 0 兜底（CPU 该例本身即越界 UB，不可达于默认 marginFloor>=10）
    const bool rowEndReadable = (stride > (size_t)p.w) || (y + 1 < p.h);
    const auto at = [&](int xx) -> int {
        if (xx == p.w) return rowEndReadable ? int(row[p.w]) : 0;
        if (xx < 0 || xx > p.w) return -1;
        return int(row[xx]);
    };

    const int x0 = cx * 3;
    // 1) 三像元 argmax（GPU tie-break：中间优先；{左,右}平局取右——严格 < 链）
    const int v0 = row[x0];
    const int v1 = row[x0 + 1];
    const int v2 = row[x0 + 2];
    int bestX;
    if (v1 < v0 || v1 < v2)
        bestX = (v2 < v0) ? x0 : x0 + 2;
    else
        bestX = x0 + 1;
    if (bestX <= p.colLo) { atomicAdd(&stats[1], 1); return; }          // pos
    const int bestV = row[bestX];
    // 2) 亮度门
    if (bestV <= p.lowThreshold) { atomicAdd(&stats[2], 1); return; }   // bright
    const bool satBranch = p.wideSaturation != 0 && bestV == 255;
    // A1 掩膜门（非饱和分支在 bestX 判；饱和分支改在锚点 ax 判——下方分支内）
    if (!satBranch && mask != nullptr && p.useMask != 0 &&
        mask[(size_t)y * maskStride + bestX] == 0) {
        atomicAdd(&stats[6], 1); return;                                // mask
    }
    // 3) 支配门：+-1 严格不亮；环 2..5 恒查、6..blurW 当 blurW>=6
    if (at(bestX - 1) > bestV || at(bestX + 1) > bestV) {
        atomicAdd(&stats[3], 1); return;                                // dominance
    }
    {
        const int rings = p.blurW < 6 ? 5 : p.blurW;
        for (int k = 2; k <= rings; ++k) {
            if (at(bestX - k) > bestV || at(bestX + k) > bestV) {
                atomicAdd(&stats[3], 1); return;
            }
        }
    }
    int outX;      // 过门写入的横坐标（饱和分支=锚点 ax）
    int regCell;   // maskIdx 登记格
    if (satBranch) {
        // —— 【A7 宽饱和分支】（同 CPU 核心 zg_extract_core.cpp:155-236）——
        int pl = 0, pr = 0;
        while (pl < p.satPlateauCap && at(bestX - 1 - pl) == 255) ++pl;
        while (pr < p.satPlateauCap && at(bestX + 1 + pr) == 255) ++pr;
        if ((pl == p.satPlateauCap && at(bestX - 1 - p.satPlateauCap) == 255) ||
            (pr == p.satPlateauCap && at(bestX + 1 + p.satPlateauCap) == 255)) {
            atomicAdd(&stats[4], 1); return;                            // plateau（大白斑）
        }
        const int ax = bestX + (pr - pl) / 2;   // 重锚平顶中心（整数除法同 CPU）
        if (mask != nullptr && p.useMask != 0 &&
            mask[(size_t)y * maskStride + ax] == 0) {
            atomicAdd(&stats[6], 1); return;                            // mask@ax
        }
        int eqL = 0, eqR = 0;
        for (int k = 1; k <= 5; ++k) {
            if (at(ax - k) == 255) ++eqL;
            if (at(ax + k) == 255) ++eqR;
        }
        const int bal = eqL - eqR;
        if (bal < 0 || bal > 1) { atomicAdd(&stats[4], 1); return; }    // plateau（bal）
        int el = 0, er = 0;
        while (el < 24 && at(ax - 1 - el) == 255) ++el;
        while (er < 24 && at(ax + 1 + er) == 255) ++er;
        const auto shoulderOk = [&](int probe) -> bool {
            if (probe < 0 || probe >= p.w) return false;
            return bestV - int(row[probe]) >= p.satShoulderGate;
        };
        if (!(shoulderOk(ax - el - p.satShoulderDist) ||
              shoulderOk(ax + er + p.satShoulderDist))) {
            atomicAdd(&stats[5], 1); return;                            // shoulder
        }
        // 同排去重（CPU lastAx 串行语义）不在本内核做——sidecar 记录交 K1b
        outX = ax;
        regCell = ax / 3;
    } else {
        // —— 原味路径：平台再对位＋bal/宽度门＋肩门 ——
        int eqL = 0, eqR = 0;
        for (int k = 1; k <= 5; ++k) {
            if (at(bestX - k) == bestV) ++eqL;
            if (at(bestX + k) == bestV) ++eqR;
        }
        if (bestX == x0 + 1) {
            if (eqL - eqR == 2 && bestV == v0) {  // 平台左倾
                bestX = x0; --eqL; ++eqR;
            }
            const int d = eqR - eqL;
            if (d == 1 || d == 2) {
                if (at(bestX + 1) == bestV) { ++bestX; ++eqL; --eqR; }
            } else if (d == 3) {
                if (at(bestX + 2) == bestV) { bestX += 2; eqL += 2; eqR -= 2; }
            }
        }
        const int bal = eqL - eqR;
        if (bal < 0 || bal > 1) { atomicAdd(&stats[4], 1); return; }    // plateau（bal）
        if (eqL + eqR >= p.plateauMaxEq) { atomicAdd(&stats[4], 1); return; }  // plateau（宽）
        // 自适应肩门：dist(255)=4 常数 / gate{5,20,15}（表口径见 CPU 核心 R2 注）
        const int dist = (bestV == 255) ? (6 + 1) / 2 + 1 : 2;
        const int gate = (bestV > 230 && bestV != 255) ? 20 : (bestV == 255 ? 15 : 5);
        if (!(bestV - at(bestX - dist) >= gate || bestV - at(bestX + dist) >= gate)) {
            atomicAdd(&stats[5], 1); return;                            // shoulder
        }
        outX = bestX;
        regCell = cx;   // 原路径登记在扫描格（bestX 至多推到 x0+3 仍跨 1 格）
    }
    // —— 过门收点：原子取号（原版口径：先自增、超容量跳写）——
    const int idx = atomicAdd(&stats[0], 1);
    if (idx >= p.maxCapacity) return;
    pts[idx] = make_uint2((unsigned)y, (unsigned)outX);
    // 格登记：atomicCAS 首写胜（CPU 逐行扫描的 first-write-wins 并行等价）
    atomicCAS(&maskIdx[(size_t)y * p.cw + regCell], 0u, (unsigned)(idx + 1));
    // A7 sidecar：过门饱和锚点记账（K1b 按行序去重）
    if (satRec != nullptr) {
        const int k = atomicAdd(&satCount[y], 1);
        if (k < kZgSatListCap) satRec[(size_t)y * kZgSatListCap + k] = make_int2(outX, idx);
    }
}

// ============================================================================
// K1b SatDedup — 每行一线程：A7 饱和锚点排序去重（CPU lastAx 语义等价）
// ============================================================================

__global__ void ZgSatDedupKernel(
    const int2* __restrict__ satRec, const int* __restrict__ satCount,
    uint2* pts, uint32_t* maskIdx,
    int cw, int h, int dedupDx)
{
    const int y = blockIdx.x * blockDim.x + threadIdx.x;
    if (y >= h) return;
    const int n = satCount[y];
    if (n <= 0) return;
    // 局部快照＋插入排序（≤64 项，稳定）
    int2 list[kZgSatListCap];
    const int lim = n < kZgSatListCap ? n : kZgSatListCap;
    for (int i = 0; i < lim; ++i)
        list[i] = satRec[(size_t)y * kZgSatListCap + i];
    for (int i = 1; i < lim; ++i) {
        int2 key = list[i];
        int j = i - 1;
        while (j >= 0 && list[j].x > key.x) { list[j + 1] = list[j]; --j; }
        list[j + 1] = key;
    }
    // CPU 串行语义：lastAx=-1000 起步；|ax-lastAx|<=D 弃（不更新 lastAx）
    int lastAx = -1000, lastIdx = -1;
    for (int i = 0; i < lim; ++i) {
        const int ax = list[i].x, idx = list[i].y;
        if (ax - lastAx <= dedupDx && lastAx - ax <= dedupDx) {
            // 杀点：DEAD 位（w1 位 14）；其登记格重指组首（组首必已出现——
            // 排序后首个元素必保留，lastIdx>=0）
            atomicOr(&pts[idx].y, kZgDeadBit);
            uint32_t* slot = &maskIdx[(size_t)y * cw + (unsigned)ax / 3u];
            if (*slot == (unsigned)(idx + 1) && lastIdx >= 0)
                *slot = (unsigned)(lastIdx + 1);
        } else {
            lastAx = ax;
            lastIdx = idx;
        }
    }
}

// ============================================================================
// K2 AdjustCounter — 单线程容量钳制（原版第 5 实跑核同构）
// ============================================================================

__global__ void ZgAdjustCounterKernel(int* stats, int maxCapacity) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        if (stats[0] > maxCapacity) stats[0] = maxCapacity;
    }
}

// ============================================================================
// K3 ConnectNbr — 逐点下行接班人（同格→左格→右格；atomicOr 认领竞争）
// ============================================================================

__global__ void ZgConnectNbrKernel(
    uint2* pts, const uint32_t* __restrict__ maskIdx, const int* __restrict__ stats,
    int h, int cw, int linkDx)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= stats[0]) return;
    const uint2 r = pts[i];
    if (r.y & kZgDeadBit) return;                      // A7 杀点不参与
    const int y = int(r.x & 0xFFFu);
    if (y + 1 >= h) return;
    const int x = int(r.y & 0xFFFu);
    const int cell = x / 3;
    const uint32_t* mrow = maskIdx + (size_t)(y + 1) * cw;
    int child = -1;
    const uint32_t same = mrow[cell];
    if (same > 0) {
        child = int(same) - 1;                       // 同格：无 dx 检查（同原版）
    } else {
        const uint32_t ml = cell > 0 ? mrow[cell - 1] : 0u;
        if (ml > 0 && x - int(pts[ml - 1].y & 0xFFFu) < linkDx) {
            child = int(ml) - 1;
        } else {
            const uint32_t mr = cell + 1 < cw ? mrow[cell + 1] : 0u;
            if (mr > 0 && int(pts[mr - 1].y & 0xFFFu) - x < linkDx)
                child = int(mr) - 1;
        }
    }
    if (child < 0) return;
    // 认领竞争：atomicOr 返回旧值——位已置＝败者即止（不换格重试，同原版）
    const unsigned old = atomicOr(&pts[child].y, kZgClaimBit);
    if (old & (kZgClaimBit | kZgDeadBit))
        return;
    pts[i].x |= (unsigned)(child + 1) << 12;         // w0 位 12..31 = child+1
}

// ============================================================================
// K4 GetLineHead — 未认领 + (minChainPoints-1) 代下家 → 线头
// ============================================================================

__global__ void ZgGetLineHeadKernel(
    const uint2* __restrict__ pts, int* __restrict__ stats,
    int* __restrict__ headIdx, int gens, int headCap)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= stats[0]) return;
    const uint2 r = pts[i];
    if (r.y & (kZgClaimBit | kZgDeadBit))
        return;                                        // 被认领/杀点者非链头
    int k = i;
    bool ok = true;
    for (int g = 0; g < gens; ++g) {
        const uint32_t c = (pts[k].x >> 12) & 0xFFFFFu;
        if (c == 0) { ok = false; break; }             // 0=无下家
        k = int(c) - 1;
    }
    if (!ok) return;
    const int t = atomicAdd(&stats[7], 1);
    if (t < headCap) headIdx[t] = i;
}

// ============================================================================
// K5 FitSubCenter — log 域 1/3 像素 15 抽头抛物线亚像素（双精度同 CPU）
// ============================================================================

// f32 位技巧 ln（PTX BB5_122/124 逐式复刻；tap<=0.001f 或 NaN → -7.0f 哨兵）
__device__ __forceinline__ float zgLnSrcApprox(float x) {
    if (!(x > 0.001f)) return -7.0f;
    const uint32_t bits = __float_as_uint(x);
    const int e = int((bits >> 23) & 0xFFu) - 128;
    const uint32_t mb = (bits & 0x807FFFFFu) + 0x3F800000u;
    const float m = __uint_as_float(mb);
    const float w1 = __uint_as_float(0xBEAAAAABu);   // -1/3
    const float w2 = __uint_as_float(0xBF2AAAABu);   // -2/3
    const float ln2 = __uint_as_float(0x3F317218u);
    const float p1 = fmaf(m, w1, 2.0f);              // 2 - m/3
    const float p2 = fmaf(m, p1, w2);                // m(2-m/3) - 2/3
    return (float(e) + p2) * ln2;
}

__global__ void ZgFitSubCenterKernel(
    const unsigned char* __restrict__ gray, size_t stride,
    const uint2* __restrict__ pts, const int* __restrict__ stats,
    double* __restrict__ subX,
    int w, int h, int satScanLimit, int fitWindow, double decayFactor)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= stats[0]) return;
    const uint2 rec = pts[i];
    if (rec.y & kZgDeadBit) { subX[i] = 0.0; return; }
    const int y = int(rec.x & 0xFFFu);
    const int x = int(rec.y & 0xFFFu);
    const auto at = [&](int yy, int xx) -> int {      // 拟合用 at：出界读 0
        if (yy < 0 || yy >= h || xx < 0 || xx >= w) return 0;
        return int(gray[(size_t)yy * stride + xx]);
    };
    const int peak = at(y, x);
    // (1) 饱和平顶清点（精确 255，每侧上限 satScanLimit）
    int pl = 0, pr = 0;
    if (peak == 255) {
        while (pl < satScanLimit && at(y, x - 1 - pl) == 255) ++pl;
        while (pr < satScanLimit && at(y, x + 1 + pr) == 255) ++pr;
    }
    // (2) 拟合窗：峰＋平顶外每侧 fitWindow 抽头（平台列不入窗）
    const int fw = fitWindow < 6 ? fitWindow : 6;
    int Lv[7] = {0, 0, 0, 0, 0, 0, 0}, Rv[7] = {0, 0, 0, 0, 0, 0, 0};
    for (int k = 1; k <= fw; ++k) Lv[k] = at(y, x - k - pl);
    for (int k = 1; k <= fw; ++k) Rv[k] = at(y, x + k + pr);
    // (3) 单调衰减钳位：外亮内暗且非 255 → floor((内+1)*decay) 级联向外
    const auto decay = [&](int v, int inner) -> int {
        return (v > inner && v != 255) ? int(double(inner + 1) * decayFactor) : v;
    };
    const int dMax = fw < 4 ? fw : 4;
    for (int k = 2; k <= dMax; ++k) {
        Lv[k] = decay(Lv[k], Lv[k - 1]);
        Rv[k] = decay(Rv[k], Rv[k - 1]);
    }
    const auto V = [&](int j) -> int {
        if (j == 0) return peak;
        return j < 0 ? Lv[-j] : Rv[j];
    };
    // (4) 零肩截断的有效抽头域（1/3 像素单位）
    const int r20 = (Lv[1] == 0) ? -1 : ((Lv[2] == 0) ? -2 : -3);
    const int r21 = (Rv[1] == 0) ? 1 : ((Rv[2] == 0) ? 2 : 3);
    const int lo = max(-7, 3 * r20 - 1);
    const int hi = min(7, 3 * r21 + 1);
    // (5)+(6) 15 抽头三核过采样（|j|<=4 有效）＋ f32 ln → f64 正规方程累加
    double S[3][4] = {{0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0}};
    for (int t = lo; t <= hi; ++t) {
        const int c = (t >= 0) ? (t + 1) / 3 : (t - 1) / 3;
        const int s = t - 3 * c;   // {-1, 0, +1}
        double val;
        if (s < 0)        // 采样于 c - 1/3
            val = 0.07 * V(c - 2) + 0.18 * V(c - 1) + 0.6 * V(c)
                + 0.12 * V(c + 1) + 0.03 * V(c + 2);
        else if (s == 0)  // 采样于 c
            val = 0.05 * V(c - 2) + 0.15 * V(c - 1) + 0.6 * V(c)
                + 0.15 * V(c + 1) + 0.05 * V(c + 2);
        else              // 采样于 c + 1/3
            val = 0.03 * V(c - 2) + 0.12 * V(c - 1) + 0.6 * V(c)
                + 0.18 * V(c + 1) + 0.07 * V(c + 2);
        const double v = double(zgLnSrcApprox(float(val)));
        const double pw[3] = {1.0, double(t), double(t) * double(t)};
        for (int r = 0; r < 3; ++r) {
            for (int cc = 0; cc < 3; ++cc) S[r][cc] += pw[r] * pw[cc];
            S[r][3] += pw[r] * v;
        }
    }
    // (7) 正规方程全选主元 Gauss-Jordan（3x3，同 CPU 统一解法）
    double offset = 0.0;
    bool solved = true;
    for (int col = 0; col < 3 && solved; ++col) {
        int piv = col;
        for (int r = col + 1; r < 3; ++r)
            if (fabs(S[r][col]) > fabs(S[piv][col])) piv = r;
        if (fabs(S[piv][col]) < 1e-12) { solved = false; break; }
        if (piv != col)
            for (int cc = 0; cc < 4; ++cc) {
                const double tmp = S[col][cc]; S[col][cc] = S[piv][cc]; S[piv][cc] = tmp;
            }
        for (int r = 0; r < 3; ++r) {
            if (r == col) continue;
            const double f = S[r][col] / S[col][col];
            for (int cc = col; cc < 4; ++cc) S[r][cc] -= f * S[col][cc];
        }
    }
    if (solved) {
        const double c1 = S[1][3] / S[1][1];   // 线性系数
        const double c2 = S[2][3] / S[2][2];   // 二次系数
        // 顶点 = -c1/(6*c2)（÷3 单位换算并入；c2 退化 → 0，同原版死代码口径）
        if (fabs(c2) > 1e-12) offset = -c1 / (6.0 * c2);
    }
    // (8) 饱和补偿：+0.5*(pr-pl)
    offset += 0.5 * double(pr - pl);
    subX[i] = double(x) + offset;
}

// ============================================================================
// Impl — 宿主编排（缓冲管理＋五内核发射＋D2H＋宿主解码）
// ============================================================================

ZgLaserExtractor::Impl::Impl(const ZgLaserParams& params)
    : params_(params)
{
    params_.validate();
    bench_ = (getenv("JMW_ZGTIME") != nullptr);
    if (bench_) createEvents();
    int nDev = 0;
    if (cudaGetDeviceCount(&nDev) != cudaSuccess || nDev <= 0) {
        CALIB_LOG_WARN("no CUDA device; laser_extract_zg falls back to CPU core");
        disabled_ = true;
    }
}

ZgLaserExtractor::Impl::~Impl() {
    freeAll();
    if (events_ready_) {
        cudaEventDestroy(ev_start_);
        cudaEventDestroy(ev_search_);
        cudaEventDestroy(ev_chain_);
        events_ready_ = false;
    }
}

void ZgLaserExtractor::Impl::createEvents() {
    if (events_ready_) return;
    cudaEventCreate(&ev_start_);
    cudaEventCreate(&ev_search_);
    cudaEventCreate(&ev_chain_);
    events_ready_ = (cudaGetLastError() == cudaSuccess);
    if (!events_ready_) {
        if (ev_start_) { cudaEventDestroy(ev_start_); ev_start_ = nullptr; }
        if (ev_search_) { cudaEventDestroy(ev_search_); ev_search_ = nullptr; }
        if (ev_chain_) { cudaEventDestroy(ev_chain_); ev_chain_ = nullptr; }
    }
}

void ZgLaserExtractor::Impl::freeAll() {
    if (d_pts_)      { cudaFree(d_pts_); d_pts_ = nullptr; }
    if (d_maskIdx_)  { cudaFree(d_maskIdx_); d_maskIdx_ = nullptr; }
    if (d_subX_)     { cudaFree(d_subX_); d_subX_ = nullptr; }
    if (d_headIdx_)  { cudaFree(d_headIdx_); d_headIdx_ = nullptr; }
    if (d_stats_)    { cudaFree(d_stats_); d_stats_ = nullptr; }
    if (d_satRec_)   { cudaFree(d_satRec_); d_satRec_ = nullptr; }
    if (d_satCount_) { cudaFree(d_satCount_); d_satCount_ = nullptr; }
    if (h_stats_)    { cudaFreeHost(h_stats_); h_stats_ = nullptr; }
    if (h_headIdx_)  { cudaFreeHost(h_headIdx_); h_headIdx_ = nullptr; }
    if (h_pts_)      { cudaFreeHost(h_pts_); h_pts_ = nullptr; }
    if (h_subX_)     { cudaFreeHost(h_subX_); h_subX_ = nullptr; }
    ptsCap_ = 0; maskCap_ = 0; headAlloc_ = 0; satRows_ = 0;
    freeDecode();   // 【261126】解码暂存／输出缓冲／回传块随 K1~K5 缓冲一同释放
}

bool ZgLaserExtractor::Impl::ensureBuffers(int w, int h, int maxCapacity) {
    const size_t maskNeed = (size_t)(w / 3) * (size_t)h;
    if (d_pts_ && ptsCap_ >= maxCapacity && maskCap_ >= maskNeed && satRows_ >= h)
        return true;
    freeAll();
    headAlloc_ = kZgMaxLineHeads < maxCapacity ? kZgMaxLineHeads : maxCapacity;
    cudaMalloc(&d_pts_, sizeof(uint2) * (size_t)maxCapacity);
    cudaMalloc(&d_maskIdx_, sizeof(uint32_t) * maskNeed);
    cudaMalloc(&d_subX_, sizeof(double) * (size_t)maxCapacity);
    cudaMalloc(&d_headIdx_, sizeof(int) * (size_t)headAlloc_);
    cudaMalloc(&d_stats_, sizeof(int) * 8);
    cudaMalloc(&d_satRec_, sizeof(int2) * (size_t)kZgSatListCap * (size_t)h);
    cudaMalloc(&d_satCount_, sizeof(int) * (size_t)h);
    cudaMallocHost(&h_stats_, sizeof(int) * 8);
    cudaMallocHost(&h_headIdx_, sizeof(int) * (size_t)headAlloc_);
    cudaMallocHost(&h_pts_, sizeof(uint2) * (size_t)maxCapacity);
    cudaMallocHost(&h_subX_, sizeof(double) * (size_t)maxCapacity);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess || !d_pts_ || !d_maskIdx_ || !d_subX_ || !d_headIdx_ ||
        !d_stats_ || !d_satRec_ || !d_satCount_ || !h_stats_ || !h_headIdx_ ||
        !h_pts_ || !h_subX_) {
        CALIB_LOG_ERROR("ensureBuffers failed: {}", cudaGetErrorString(err));
        freeAll();
        disabled_ = true;
        return false;
    }
    ptsCap_ = maxCapacity;
    maskCap_ = maskNeed;
    satRows_ = h;
    return true;
}

bool ZgLaserExtractor::Impl::enabled() const {
    if (disabled_) return false;
    const char* e = getenv("JMW_ZGGPU");
    return !(e != nullptr && e[0] == '0');
}

std::optional<ZgLineList> ZgLaserExtractor::Impl::Extract(
    const cv::cuda::GpuMat& d_gray, const cv::cuda::GpuMat& d_mask, bool useMask,
    cv::cuda::Stream& stream, const zgex::ZgCoreParams& p, zgex::ZgDropStats& drops)
{
    if (disabled_) return std::nullopt;
    const int w = d_gray.cols, h = d_gray.rows;
    const int cw = w / 3;
    ZgLineList lines;
    if (cw <= 0) return lines;   // CPU 同款：cw<=0 → 空候选 → 空线

    const auto t0 = std::chrono::steady_clock::now();
    if (!launchK1toK5(d_gray, d_mask, useMask, stream, p)) return std::nullopt;
    cudaStream_t cs = cv::cuda::StreamAccessor::getStream(stream);
    static const bool trace = (getenv("JMW_ZGTRACE") != nullptr);
    const auto msOf = [](std::chrono::steady_clock::duration d) {
        return std::chrono::duration<double, std::milli>(d).count();
    };
    const auto t1 = std::chrono::steady_clock::now();

    // —— D2H 统计（第 1 次同步：定 count/headCount）——
    if (cudaMemcpyAsync(h_stats_, d_stats_, sizeof(int) * 8,
                        cudaMemcpyDeviceToHost, cs) != cudaSuccess) {
        CALIB_LOG_ERROR("stats D2H failed");
        return std::nullopt;
    }
    stream.waitForCompletion();
    const auto t2 = std::chrono::steady_clock::now();

    drops.pos = h_stats_[1];
    drops.bright = h_stats_[2];
    drops.dominance = h_stats_[3];
    drops.plateau = h_stats_[4];
    drops.shoulder = h_stats_[5];
    drops.mask = h_stats_[6];
    const int headCap = kZgMaxLineHeads < p.maxCapacity ? kZgMaxLineHeads : p.maxCapacity;
    const int count = h_stats_[0] < p.maxCapacity ? h_stats_[0] : p.maxCapacity;
    const int nHeads = h_stats_[7] < headCap ? h_stats_[7] : headCap;
    if (count <= 0 || nHeads <= 0) {
        // 零点/零头：CPU 同款（heads 空 → 空线组；drops 照填）
        bench_ms_[0] = bench_ms_[1] = bench_ms_[2] = bench_ms_[3] = 0.f;
        if (trace)
            std::printf("[ZGTRACE]   submit=%.3f sync1=%.3f ms (zero-count early"
                        " return: count=%d heads=%d gray=%p)\n",
                        msOf(t1 - t0), msOf(t2 - t1), count, nHeads,
                        (const void*)d_gray.ptr());
        return lines;
    }

    // —— D2H 载荷（第 2 次同步）——
    if (cudaMemcpyAsync(h_pts_, d_pts_, sizeof(uint2) * (size_t)count,
                        cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
        cudaMemcpyAsync(h_subX_, d_subX_, sizeof(double) * (size_t)count,
                        cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
        cudaMemcpyAsync(h_headIdx_, d_headIdx_, sizeof(int) * (size_t)nHeads,
                        cudaMemcpyDeviceToHost, cs) != cudaSuccess) {
        CALIB_LOG_ERROR("payload D2H failed");
        return std::nullopt;
    }
    stream.waitForCompletion();
    const auto t3 = std::chrono::steady_clock::now();

    // —— 宿主解码：头按 (y,x) 排序复原 CPU 行主序 → DecodeChains（与 CPU
    //    路径同一份代码：链解码＋A3 断线重连，位级复用）——
    // 【性能】pinned D2H 缓冲零拷贝直喂：免 pts(8B)/subX(8B)/heads 三份逐帧
    //    vector 拷贝＋堆分配。uint2{x,y} 与 ZgPointRec{w0,w1} 同 8B 布局
    //    （静态断言）——reinterpret 后 8B 步长索引；h_headIdx_ 原地排序
    //    （下帧 D2H 全段覆写，无跨帧残留读）。
    static_assert(sizeof(zgex::ZgPointRec) == 8 && sizeof(uint2) == 8,
                  "ZgPointRec vs uint2 layout mismatch");
    const auto ptsRaw = reinterpret_cast<const zgex::ZgPointRec*>(h_pts_);
    const auto yOf = [ptsRaw](int i) { return int(ptsRaw[i].w0 & 0xFFFu); };
    const auto xOf = [ptsRaw](int i) { return int(ptsRaw[i].w1 & 0xFFFu); };
    std::sort(h_headIdx_, h_headIdx_ + nHeads, [&](int a, int b) {
        if (yOf(a) != yOf(b)) return yOf(a) < yOf(b);
        return xOf(a) < xOf(b);
    });
    lines = zgex::DecodeChainsRaw(ptsRaw, size_t(count), h_headIdx_,
                                  size_t(nHeads), h, h_subX_, p);
    const auto t4 = std::chrono::steady_clock::now();
    if (trace) {
        std::printf("[ZGTRACE]   submit=%.3f sync1=%.3f sync2=%.3f decode=%.3f"
                    " total=%.3f ms count=%d heads=%d gray=%p\n",
                    msOf(t1 - t0), msOf(t2 - t1), msOf(t3 - t2), msOf(t4 - t3),
                    msOf(t4 - t0), count, nHeads, (const void*)d_gray.ptr());
    }

    if (bench_ && events_ready_) {
        float t = 0.f;
        cudaEventElapsedTime(&t, ev_start_, ev_chain_); bench_ms_[0] = t;
        cudaEventElapsedTime(&t, ev_start_, ev_search_); bench_ms_[1] = t;
        cudaEventElapsedTime(&t, ev_search_, ev_chain_); bench_ms_[2] = t;
        bench_ms_[3] = 0.f;   // host 段由上层 wall clock 记
        cudaGetLastError();   // 吞事件非致命错防粘性（flat 惯例）
        CALIB_LOG_INFO("[BENCH_ZG] count={} heads={} | gpu={:.3f}ms search={:.3f}ms"
                       " chainfit={:.3f}ms",
                       count, nHeads, bench_ms_[0], bench_ms_[1], bench_ms_[2]);
    }
    return lines;
}

void ZgLaserExtractor::Impl::Destroy() {
    freeAll();
}

void ZgLaserExtractor::Impl::Warmup(int rows, int cols) {
    int curDev = 0;
    if (cudaGetDevice(&curDev) == cudaSuccess && curDev != params_.deviceId)
        cudaSetDevice(params_.deviceId);
    ensureBuffers(cols, rows, params_.maxCapacity);
    (void)ensureDecodeBuffers(rows, params_.maxCapacity,
                              std::min(kZgMaxLineHeads, params_.maxCapacity));   // 【261126】
}

// ============================================================================
// 【261126】K1~K5 发射段（两条收尾路共用）＋显卡解码路径：提交段／收尾段
// ============================================================================

bool ZgLaserExtractor::Impl::hostDecode() const {
    const char* e = getenv("JMW_ZGDECODE");
    return e != nullptr && strcmp(e, "host") == 0;
}

bool ZgLaserExtractor::Impl::launchK1toK5(const cv::cuda::GpuMat& d_gray,
                                          const cv::cuda::GpuMat& d_mask, bool useMask,
                                          cv::cuda::Stream& stream,
                                          const zgex::ZgCoreParams& p) {
    const int w = d_gray.cols, h = d_gray.rows;
    const int cw = w / 3;

    // —— 设备选择（params.deviceId）——
    int curDev = 0;
    if (cudaGetDevice(&curDev) != cudaSuccess) { disabled_ = true; return false; }
    if (curDev != p.deviceId && cudaSetDevice(p.deviceId) != cudaSuccess) {
        CALIB_LOG_ERROR("cudaSetDevice({}) failed", p.deviceId);
        disabled_ = true;
        return false;
    }
    if (!ensureBuffers(w, h, p.maxCapacity)) return false;
    cudaStream_t cs = cv::cuda::StreamAccessor::getStream(stream);
    if (bench_ && !events_ready_) createEvents();

    // —— 参数预计算（公式与 CPU 核心逐字一致）——
    const int blurW = p.blurWidth > 0 ? p.blurWidth : zgex::BlurWidthFor(w);
    const int margin = zgex::ScanMargin(h, p.ratio, p.marginFloor);
    const int plateauMaxEq =
        p.plateauMaxEq < 1 ? 6 : (p.plateauMaxEq > 10 ? 10 : p.plateauMaxEq);
    const int colLo = blurW < 10 ? 10 : blurW + 1;
    const int scanRows = (h - margin) - margin + 1;   // 含端

    ZgScanParams sp{};
    sp.w = w; sp.h = h; sp.cw = cw;
    sp.margin = margin; sp.colLo = colLo; sp.blurW = blurW;
    sp.lowThreshold = p.lowThreshold;
    sp.plateauMaxEq = plateauMaxEq;
    sp.useMask = useMask ? 1 : 0;
    sp.wideSaturation = p.wideSaturation ? 1 : 0;
    sp.satPlateauCap = p.satPlateauCap;
    sp.satShoulderDist = p.satShoulderDist;
    sp.satShoulderGate = p.satShoulderGate;
    sp.maxCapacity = p.maxCapacity;

    // —— 每帧清零（流序）——
    cudaMemsetAsync(d_stats_, 0, sizeof(int) * 8, cs);
    cudaMemsetAsync(d_maskIdx_, 0, sizeof(uint32_t) * (size_t)cw * (size_t)h, cs);
    if (p.wideSaturation)
        cudaMemsetAsync(d_satCount_, 0, sizeof(int) * (size_t)h, cs);

    if (bench_ && events_ready_) cudaEventRecord(ev_start_, cs);

    // —— K1 候选搜索（线程/(3 列格 × 行)）——
    if (scanRows > 0) {
        const dim3 block(128, 4);
        const dim3 grid(static_cast<unsigned>((cw + 127) / 128),
                        static_cast<unsigned>((scanRows + 3) / 4));
        ZgSearchCandidateKernel<<<grid, block, 0, cs>>>(
            d_gray.ptr<unsigned char>(), d_gray.step,
            useMask ? d_mask.ptr<unsigned char>()
                    : static_cast<const unsigned char*>(nullptr),
            useMask ? d_mask.step : 0,
            sp, d_pts_, d_maskIdx_, d_stats_,
            p.wideSaturation ? d_satRec_ : nullptr, d_satCount_);
        const cudaError_t e1 = cudaGetLastError();
        if (e1 != cudaSuccess) {
            CALIB_LOG_ERROR("ZgSearchCandidateKernel launch failed: {}",
                            cudaGetErrorString(e1));
            return false;
        }
    }
    // —— K1b 饱和锚点同排去重（仅 A7 开且 dedup 开）——
    if (p.wideSaturation && p.satDedupDx > 0) {
        const dim3 block(128);
        const dim3 grid(static_cast<unsigned>((h + 127) / 128));
        ZgSatDedupKernel<<<grid, block, 0, cs>>>(
            d_satRec_, d_satCount_, d_pts_, d_maskIdx_, cw, h, p.satDedupDx);
        const cudaError_t e2 = cudaGetLastError();
        if (e2 != cudaSuccess) {
            CALIB_LOG_ERROR("ZgSatDedupKernel launch failed: {}",
                            cudaGetErrorString(e2));
            return false;
        }
    }
    // —— K2 计数钳制（单线程，原版同构）——
    ZgAdjustCounterKernel<<<1, 1, 0, cs>>>(d_stats_, p.maxCapacity);
    {
        const cudaError_t e3 = cudaGetLastError();
        if (e3 != cudaSuccess) {
            CALIB_LOG_ERROR("ZgAdjustCounterKernel launch failed: {}",
                            cudaGetErrorString(e3));
            return false;
        }
    }
    if (bench_ && events_ready_) cudaEventRecord(ev_search_, cs);

    // —— K3/K4/K5 逐点内核（maxCapacity 宽发射，线程按 stats[0] 早退）——
    {
        const int thr = 256;
        const int nBlk = (p.maxCapacity + thr - 1) / thr;
        ZgConnectNbrKernel<<<nBlk, thr, 0, cs>>>(d_pts_, d_maskIdx_, d_stats_,
                                                 h, cw, p.linkDx);
        ZgGetLineHeadKernel<<<nBlk, thr, 0, cs>>>(d_pts_, d_stats_, d_headIdx_,
                                                  p.minChainPoints - 1, headAlloc_);
        ZgFitSubCenterKernel<<<nBlk, thr, 0, cs>>>(
            d_gray.ptr<unsigned char>(), d_gray.step, d_pts_, d_stats_, d_subX_,
            w, h, p.satScanLimit, p.fitWindow, p.decayFactor);
        const cudaError_t e4 = cudaGetLastError();
        if (e4 != cudaSuccess) {
            CALIB_LOG_ERROR("Zg point-level kernels launch failed: {}",
                            cudaGetErrorString(e4));
            return false;
        }
    }
    if (bench_ && events_ready_) cudaEventRecord(ev_chain_, cs);
    return true;
}

StegerResult ZgLaserExtractor::Impl::Submit(const cv::cuda::GpuMat& d_gray,
                                            const cv::cuda::GpuMat& d_mask, bool useMask,
                                            cv::cuda::Stream& stream,
                                            const zgex::ZgCoreParams& p) {
    StegerResult r;   // success=false＝提交失败（上层走宿主解码路径）
    const int w = d_gray.cols, h = d_gray.rows;
    const int cap = p.maxCapacity;
    const int headCap = zgex::DecodeHeadCap(p);   // 与发射解码内核所用的线头上限同值
    cudaStream_t cs = cv::cuda::StreamAccessor::getStream(stream);
    bool ok = true;
    if (w / 3 > 0) {
        ok = launchK1toK5(d_gray, d_mask, useMask, stream, p);
    } else {
        // 宽不足 3 列：无候选——统计清零即可，解码得零点
        ok = cudaMemsetAsync(d_stats_, 0, sizeof(int) * 8, cs) == cudaSuccess;
    }
    // ⚠ 解码缓冲须在 K1~K5 缓冲之后保障：ensureBuffers 重建时会连带释放本组
    //（首帧先建解码缓冲再建 K1~K5 缓冲＝刚建即被释放——261126 实测踩过）
    if (ok) ok = ensureDecodeBuffers(h, cap, headCap);
    if (ok) {
        zgex::ZgDecodeParams prm = zgex::MakeDecodeParams(p, h, cap);
        // 帧号逐帧递增（低 21 位）；回绕时先清零暂存区（pos／重叠标记靠帧号判新旧）
        decEpoch_ = (decEpoch_ + 1) & 0x1FFFFFu;
        if (decEpoch_ == 0) {
            decEpoch_ = 1;
            ok = cudaMemsetAsync(d_decScratch_, 0, decScratchBytes_, cs) == cudaSuccess;
        }
        prm.epoch = decEpoch_;
        if (ok)
            ok = zgex::ZgLaunchDecode(cs, d_pts_, d_subX_, d_headIdx_, d_stats_, headCap, cap,
                                      prm, d_decScratch_, d_out_, d_hdr_);
    }
    // 掩膜非零像素数只在零点帧的消息里用到——不在这里扫全图，收到零点时再查（Finish）
    if (ok)
        ok = cudaMemcpyAsync(h_hdr_, d_hdr_, sizeof(zgex::ZgDecodeHdr),
                             cudaMemcpyDeviceToHost, cs) == cudaSuccess;
    if (!ok) {
        cudaGetLastError();
        CALIB_LOG_ERROR("ZG chain decode launch failed");
        return r;
    }
    lastMask_ = (useMask && !d_mask.empty()) ? &d_mask : nullptr;
    r.success = true;   // 提交级成功（点数在 FinishDeferred 定）
    r.totalPointCount = -1;
    r.lineCount = 0;
    r.mergedCount = 0;
    // 容量宽视图（N 未定——FinishDeferred 重建 [0,N)）；尾区为陈旧数据
    r.d_centerPoints = std::make_shared<cv::cuda::GpuMat>(
        cv::cuda::GpuMat(1, cap, CV_32FC2, d_out_), cv::Rect(0, 0, cap, 1));
    r.d_line_ids = std::make_shared<cv::cuda::GpuMat>(
        cv::cuda::GpuMat(1, cap, CV_32SC1, d_ids_), cv::Rect(0, 0, cap, 1));
    return r;
}

void ZgLaserExtractor::Impl::Finish(StegerResult& r, bool collectHost) {
    const zgex::ZgDecodeHdr& hdr = *h_hdr_;
    zgex::ZgDropStats drops;
    drops.pos = hdr.drops[0];
    drops.bright = hdr.drops[1];
    drops.dominance = hdr.drops[2];
    drops.plateau = hdr.drops[3];
    drops.shoulder = hdr.drops[4];
    drops.mask = hdr.drops[5];
    // 261212 根治真机崩溃：严禁在 FinishDeferred 里调无流 cv::cuda::countNonZero(*lastMask_)！
    // 原实现走 CUDA legacy 默认流 0 且内部临时 cudaMalloc，遇 1a/fuse CUDA Graph 捕获窗或显存
    // 紧张直接抛 cv::Exception，导致 1b 线程 std::terminate 崩进程。改用零 GPU 开销的 drops 判据。
    const bool maskEmpty =
        (hdr.n == 0 && lastMask_ != nullptr && drops.dominance == 0
         && drops.plateau == 0 && drops.shoulder == 0);
    StegerResult s = ZgMakeResultShell(hdr.n, hdr.lineCount, hdr.total, decCap_, drops,
                                       maskEmpty);
    if (hdr.n > 0) {
        s.d_centerPoints = std::make_shared<cv::cuda::GpuMat>(
            cv::cuda::GpuMat(1, decCap_, CV_32FC2, d_out_), cv::Rect(0, 0, hdr.n, 1));
        s.d_line_ids = std::make_shared<cv::cuda::GpuMat>(
            cv::cuda::GpuMat(1, decCap_, CV_32SC1, d_ids_), cv::Rect(0, 0, hdr.n, 1));
    }
    if (collectHost && hdr.n > 0) {
        s.centerPoints[0].resize(static_cast<size_t>(hdr.n));
        cudaMemcpy(s.centerPoints[0].data(), d_out_, sizeof(float2) * size_t(hdr.n),
                   cudaMemcpyDeviceToHost);
    }
    r = std::move(s);
}

void ZgLaserExtractor::Impl::freeDecode() {
    if (d_decScratch_) { cudaFree(d_decScratch_); d_decScratch_ = nullptr; }
    if (d_out_)        { cudaFree(d_out_); d_out_ = nullptr; }
    if (d_ids_)        { cudaFree(d_ids_); d_ids_ = nullptr; }
    if (d_hdr_)        { cudaFree(d_hdr_); d_hdr_ = nullptr; }
    if (h_hdr_)        { cudaFreeHost(h_hdr_); h_hdr_ = nullptr; }
    decScratchBytes_ = 0;
    decH_ = 0;
    decCap_ = 0;
}

bool ZgLaserExtractor::Impl::ensureDecodeBuffers(int h, int cap, int headCap) {
    const size_t bytes = zgex::ZgDecodeScratchBytes(headCap, cap);
    if (d_decScratch_ && d_hdr_ && h_hdr_ && d_out_ && d_ids_ && decH_ == h &&
        decCap_ == cap && decScratchBytes_ == bytes)
        return true;
    freeDecode();
    cudaError_t err = cudaMalloc(&d_decScratch_, bytes);
    if (err == cudaSuccess) err = cudaMalloc(&d_hdr_, sizeof(zgex::ZgDecodeHdr));
    if (err == cudaSuccess) err = cudaMallocHost(&h_hdr_, sizeof(zgex::ZgDecodeHdr));
    if (err == cudaSuccess) err = cudaMalloc(&d_out_, sizeof(float2) * size_t(cap));
    if (err == cudaSuccess) err = cudaMalloc(&d_ids_, sizeof(int) * size_t(cap));
    if (err == cudaSuccess) err = cudaMemset(d_ids_, 0, sizeof(int) * size_t(cap));
    // 暂存区新建后整体清零一次（pos／重叠标记按帧号判新旧，零＝无记录）
    if (err == cudaSuccess) err = cudaMemset(d_decScratch_, 0, bytes);
    if (err != cudaSuccess || !d_decScratch_ || !d_hdr_ || !h_hdr_ || !d_out_ || !d_ids_) {
        CALIB_LOG_ERROR("ensureDecodeBuffers failed: {}", cudaGetErrorString(err));
        freeDecode();
        return false;
    }
    decScratchBytes_ = bytes;
    decH_ = h;
    decCap_ = cap;
    decEpoch_ = 0;
    return true;
}

void ZgLaserExtractor::Impl::SetParams(const ZgLaserParams& params) {
    params.validate();
    if (params.deviceId != params_.deviceId) {
        // 设备切换：缓冲随设备走，重置后下次 Execute 重建（flat 惯例）
        freeAll();
    }
    params_ = params;
}

}  // namespace calib
