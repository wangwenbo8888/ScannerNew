#pragma once
// ============================================================================
// tsdf_hash_common.cuh — GPU 体素哈希表的公共设备件（09 内部；不进公共契约）
//
// 被 laser_cloud_tsdf_cuda_impl.cu（数据 TSDF）与 tsdf_shell_mc_cuda_impl.cu
//（收工「TSDF 接 MC」算子）共同包含。只被 .cu 包含，故可依赖 cuda_runtime.h。
//
// 261226 自 laser_cloud_tsdf_cuda_impl.cu 原样提出（纯重构，行为零改动）：
//   键＝格点下标，每轴 20 位带偏置；键低 60 位｜bit60 自旋锁｜bit63 墓碑；线性探测上限 4096；
//   法向 3×10 bit 有符号；降档合并核按参数结构体模板化（数据 TSDF 的 TsdfParamsDev 与
//   收工 MC 的 TsdfShellParamsDev 字段同名）。
// 符号约定（不可改，见两个算子的 AGENTS）：相机侧 w<0。
// ============================================================================
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace calib {
namespace tsdfhash {

constexpr int64_t kBias = int64_t(1) << 19;          // 20 位有符号字段偏置（坐标 ±524,287 格）
constexpr unsigned long long kKeyMask = (1ull << 60) - 1;
constexpr unsigned long long kLock     = 1ull << 60; // 自旋锁位
constexpr unsigned long long kDead     = 1ull << 63; // 墓碑（擦除后保留占位，不破探测链）
constexpr int   kMaxProbe  = 4096;

// ---------------- 键 / 散列 / 法向打包 ----------------
__device__ __forceinline__ unsigned long long packKey(int x, int y, int z) {
    return (static_cast<unsigned long long>(static_cast<unsigned>(x) + static_cast<unsigned>(kBias)) << 40)
         | (static_cast<unsigned long long>(static_cast<unsigned>(y) + static_cast<unsigned>(kBias)) << 20)
         |  static_cast<unsigned long long>(static_cast<unsigned>(z) + static_cast<unsigned>(kBias));
}
__device__ __forceinline__ void unpackKey(unsigned long long k, int& x, int& y, int& z) {
    x = static_cast<int>((k >> 40) & 0xFFFFFull) - static_cast<int>(kBias);
    y = static_cast<int>((k >> 20) & 0xFFFFFull) - static_cast<int>(kBias);
    z = static_cast<int>(k & 0xFFFFFull)        - static_cast<int>(kBias);
}
__device__ __forceinline__ unsigned long long hashKey(unsigned long long k) {
    k ^= k >> 33; k *= 0xff51afd7ed558ccdULL; k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL; k ^= k >> 33;
    return k;
}
/// 法向 3×10 bit 有符号（±511 ↔ ±1）；精度约 0.002
__device__ __forceinline__ unsigned int packNrm(float nx, float ny, float nz) {
    const int qx = __float2int_rn(nx * 511.f), qy = __float2int_rn(ny * 511.f), qz = __float2int_rn(nz * 511.f);
    return (static_cast<unsigned>(qx & 1023) << 20) | (static_cast<unsigned>(qy & 1023) << 10)
         |  static_cast<unsigned>(qz & 1023);
}
__device__ __forceinline__ void unpackNrm(unsigned int p, float& nx, float& ny, float& nz) {
    int qx = static_cast<int>((p >> 20) & 1023u), qy = static_cast<int>((p >> 10) & 1023u),
        qz = static_cast<int>(p & 1023u);
    qx = (qx << 22) >> 22; qy = (qy << 22) >> 22; qz = (qz << 22) >> 22;   // 10 位符号扩展
    nx = qx / 511.f; ny = qy / 511.f; nz = qz / 511.f;
}
__device__ __forceinline__ unsigned long long readKey(const unsigned long long* keys, size_t pos) {
    return *reinterpret_cast<const volatile unsigned long long*>(&keys[pos]);
}

// ---------------- 降档（合并式） ----------------
/// 降档合并核（pass 0..3）：每个旧角点向它 ±1 细格范围内的粗格点「投稿」（粗格点坐标×2 即旧坐标）。
/// 每轴候选：h＝v>>1（floor）恒为候选，偏移 0（偶）或 −1（奇）；奇数再加 h+1（偏移 +1）；偶数无第二候选
///（kNone＝99，三轴偏移绝对值之和永不为 0..3）。pass k 只投「偏移绝对值之和＝k」的候选：先精确位、
/// 再距离 1/2/3——只写空槽（CAS），更近的投稿先占，远者见同键即止。w 以 mm 计原样搬（位置误差 ≤ 半个粗格）。
/// 为什么不是纯抽取偶数角点：贴着格点层的平面（如放平的上表面）两个角点层恰是一奇一偶，
/// 纯抽取只剩一层、没有符号翻转，整面消失；合并保证窄带两侧都有采样。墓碑不搬（顺带清掉）。
///
/// ParamsDev 须有 keys/w/wt/nrm/hits/frame/capacity 字段（按值传核）。
template <class ParamsDev>
__global__ void mergeKernel(ParamsDev p, unsigned long long* nk, float* nw, float* nwt,
                            unsigned int* nnm, unsigned short* nh, unsigned int* nf, int* count, int pass) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.capacity) return;
    const unsigned long long cur = readKey(p.keys, i);
    if (cur == 0ull || (cur & kDead)) return;
    int x, y, z; unpackKey(cur & kKeyMask, x, y, z);
    constexpr int kNone = 99;
    const int xyz[3] = {x, y, z};
    int cand[3][2];   // [轴][候选] 粗坐标
    int wgt[3][2];    // 对应轴向偏移的绝对值（偶数的第二候选＝kNone）
    for (int a = 0; a < 3; ++a) {
        const int v = xyz[a];
        const int h = v >> 1;                       // floor(v/2)，负数亦成立
        cand[a][0] = h;        wgt[a][0] = v & 1;                     // 偶→0；奇→1
        cand[a][1] = h + 1;    wgt[a][1] = (v & 1) ? 1 : kNone;       // 奇→偏移 +1；偶→无此候选
    }
    for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b)
            for (int c = 0; c < 2; ++c) {
                if (wgt[0][a] + wgt[1][b] + wgt[2][c] != pass) continue;
                const unsigned long long key2 = packKey(cand[0][a], cand[1][b], cand[2][c]);
                size_t pos = static_cast<size_t>(hashKey(key2)) & (p.capacity - 1);
                // 每个候选独立处理（三轴皆奇时 8 个候选等距，都要投）；同一粗格点可被多个旧角点
                // 盯上：先 CAS 成功者写入，后来者见到同键即止
                for (int probe = 0; probe < kMaxProbe; ++probe) {
                    const unsigned long long cur2 = readKey(nk, pos);
                    if (cur2 == key2) break;
                    if (cur2 == 0ull) {
                        if (atomicCAS(&nk[pos], 0ull, key2) == 0ull) {
                            nw[pos] = p.w[i]; nwt[pos] = p.wt[i]; nnm[pos] = p.nrm[i];
                            nh[pos] = p.hits[i]; nf[pos] = p.frame[i];
                            atomicAdd(count, 1);
                            break;
                        }
                        continue;                                    // 被抢先：重读本槽
                    }
                    pos = (pos + 1) & (p.capacity - 1);
                }
            }
}

} // namespace tsdfhash
} // namespace calib
