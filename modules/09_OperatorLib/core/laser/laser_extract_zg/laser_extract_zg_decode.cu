/**
 * @file laser_extract_zg_decode.cu
 * @brief ZG 链解码的显卡实现：解码成线＋断线重连＋平铺（D1~D4）
 *
 * 语义＝处理器 zgex::DecodeChainsRaw（线头先按 (行,列) 排序）＋ zgex::FlattenLines。
 * 261126「连成线」搬上显卡（设计：docs/plans/2026-11-26-zg-gpu-chain-decode-design.md）。
 *
 *   D1 量线（每线头一线程）：沿下家指针走一遍，记线长、尾点、两个方向参考点、排序键；
 *      走的过程中给每个点记下「本帧｜线头表槽位｜线内名次」（pos）——后面写出不再走链。
 *      若某个点被**不同的链**第二次走到（链重叠，生产不会发生），记下重叠标记
 *   D2 排序（每线头一线程）：丢掉不足 minChainPoints 点的线头；名次＝排序键比它小的
 *      线头数（两两比较，共享内存分块）；按键写出线记录与「槽位→线号」
 *   D3 重连＋定位（单线程）：照 DecodeChainsRaw 逐行做断线重连（「线头行 < r 的线数」
 *      现算二分，不另开内核），再算拼接表与回传块
 *   D4 写出：每点一线程，按 pos 直写（快路，链不重叠时）
 *   D4b 写出（串行兜底）：每线一线程沿链走一遍写——仅链重叠时干活，否则立即返回
 *
 * 与处理器逐位相同的保证：
 *   - 断线重连有先后依赖（前一条线选走了谁，影响后一条线能选谁）——D3 单线程按
 *     处理器完全相同的顺序执行；被接走的线仍照常充当接线者（与处理器一致）。
 *   - D3 的乘、加、减、除全部用显式就近舍入内建函数，开方用 sqrtf（默认 IEEE）；
 *     不依赖 -fmad=false（zg 提取器的显卡编译单元未加该选项）。
 *   - 已知差别：两个线头落在同一像素时，先后按线头下标定（处理器 std::sort 不稳定）。
 *   - 同一线头在线头表里出现两次：两条线内容相同、在线序里相邻；各点写给这两条线
 *     各一份（不算重叠）。
 *   - 链重叠（一个线头落在另一条线的中间等）：快路会漏点，改走 D4b 串行，结果精确。
 *
 * 已知上限：「沿链走」是串行的（每步等上一步的地址），一条线一个线程；线越长越慢
 * （约 0.3 微秒/点）。全程只走一遍。
 *
 * 点数与线头数只在设备侧读；发射按容量宽定网格，线程自行早退。
 * pos／重叠标记带帧号（每帧递增），故无须每帧清空。
 */

#include "zg_decode_launch.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace calib {
namespace zgex {

namespace {

constexpr int kBlock = 256;
constexpr int kMaxLineHeads = 100000;   // 与处理器 GetLineHeads 相同
constexpr int kMaxRowBound = 4096;      // zgRow 为 12-bit (0..4095)，行桶上限 4096+1

/// 261212 D3 重连预取的紧凑线几何（每线 48B 连续排布，消除单线程对 65536 点大表的随机跳跃读）
struct ZgLineGeo {
    int headY;
    int tailY;
    int len;
    int _pad;
    double headX;
    double tailX;
    float dxi;   // float(tailX - double(float(subX[pA])))
    float dyi;   // float(tailY) - float(row(pA))
    float dxj;   // float(subX[pB]) - float(subX[hi])
    float dyj;   // float(row(pB)) - float(row(hi))
};

static_assert(sizeof(ZgPointRec) == 8 && sizeof(uint2) == 8,
              "ZgPointRec vs uint2 layout mismatch");

// pos 布局：帧号(高 21 位)｜线头表槽位(21 位)｜线内名次(低 22 位)
__device__ __forceinline__ unsigned long long zgPosPack(unsigned epoch, int slot, int rank) {
    return (static_cast<unsigned long long>(epoch) << 43)
         | (static_cast<unsigned long long>(static_cast<unsigned>(slot)) << 22)
         | static_cast<unsigned long long>(static_cast<unsigned>(rank));
}

__device__ __forceinline__ int zgRow(uint2 r) { return int(r.x & 0xFFFu); }

__device__ __forceinline__ int zgChild(uint2 r) {
    const unsigned c = (r.x >> 12u) & 0xFFFFFu;
    return c == 0u ? -1 : int(c) - 1;
}

// ————————————————————————————————————————————————————————————————————————
// D1 量线：沿链走一遍，逐点记 pos（普通写入——走链路径上不放任何要等结果的
// 原子操作，否则每步延迟翻倍）。重叠检测放在 D2（并行的每点一次检查）。
// ————————————————————————————————————————————————————————————————————————
__global__ void zgDecodeMeasure(const uint2* __restrict__ pts,
                                const int* __restrict__ headIdx,
                                const int* __restrict__ stats, int walkGuard, int headCap,
                                int ptsCap, unsigned epoch, ZgHeadRec* __restrict__ rec,
                                int* __restrict__ nLines, int* __restrict__ lineOfSlot,
                                int* __restrict__ slotOfPoint, int* __restrict__ indeg,
                                unsigned long long* __restrict__ pos) {
    const int t = int(blockIdx.x * blockDim.x + threadIdx.x);
    // 全网格覆盖 [0, max(headCap, ptsCap))：先做每帧初始化
    if (t < ptsCap) indeg[t] = 0;
    if (t < headCap) lineOfSlot[t] = -1;
    if (t == 0) *nLines = 0;
    if (t >= stats[7]) return;
    const int hi = headIdx[t];
    const int nPts = stats[0];
    if (hi >= 0 && hi < nPts) slotOfPoint[hi] = t;   // 线头点 → 槽位（D2 的重叠检查用；读时校验）
    ZgHeadRec r;
    r.hi = hi;
    r.slot = t;
    r.tail = -1;
    r.pA = -1;
    r.pB = -1;
    r.key = 0ull;
    int ring[10];     // 最近 10 步访问过的点下标
    int pB9 = -1;     // 第 9 步的点（没有则为 −1）
    int i = hi;
    int guard = 0;    // 与处理器同款保险丝：最多走 walkGuard 步
    while (i >= 0 && i < nPts && guard < walkGuard) {
        const int s = guard;
        ring[s % 10] = i;
        if (s == 9) pB9 = i;
        r.tail = i;
        pos[i] = zgPosPack(epoch, t, s);   // 先到者或后到者任一（重复线头同内容，无碍）
        ++guard;
        i = zgChild(pts[i]);
    }
    r.len = guard;
    if (guard > 0) {
        r.pA = guard < 10 ? hi : ring[guard % 10];
        r.pB = guard < 10 ? r.tail : pB9;
        const uint2 h = pts[hi];
        r.key = (((static_cast<unsigned long long>(static_cast<unsigned>(zgRow(h))) << 12)
                  | static_cast<unsigned long long>(static_cast<unsigned>(h.y & 0xFFFu)))
                 << 20)
                | static_cast<unsigned long long>(static_cast<unsigned>(hi));
    }
    rec[t] = r;
}

// ————————————————————————————————————————————————————————————————————————
// D2 排序＋重叠检测（网格覆盖点表容量）
//   每点一次：①上家数（某点有两个上家＝两条链在此汇合）②某线头点落在别的链里。
//   ①②合起来恰等价于「链重叠」——快路会漏点，置重叠标记交给 D4b 串行。
//   线头线程：名次＝排序键比它小的（保留下来的）线头数
// ————————————————————————————————————————————————————————————————————————
__global__ void zgDecodeOrder(const uint2* __restrict__ pts,
                              const int* __restrict__ headIdx,
                              const ZgHeadRec* __restrict__ rec,
                              const int* __restrict__ stats, int headCap, int minPts,
                              unsigned epoch, ZgHeadRec* __restrict__ line,
                              int* __restrict__ nLines, int* __restrict__ lineOfSlot,
                              const int* __restrict__ slotOfPoint, int* __restrict__ indeg,
                              const unsigned long long* __restrict__ pos,
                              unsigned* __restrict__ overlap) {
    __shared__ unsigned long long sKey[kBlock];
    __shared__ int sLen[kBlock];
    const int nHeads = stats[7] < headCap ? stats[7] : headCap;
    const int nPts = stats[0];
    const int t = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (t < nPts) {
        // ① 上家数
        const int c = zgChild(pts[t]);
        if (c >= 0 && c < nPts && atomicAdd(&indeg[c], 1) >= 1) atomicMax(overlap, epoch);
        // ② 本点被槽位 t1 的链走到，且本点自己是不与之同链的线头
        const unsigned long long pk = pos[t];
        if (unsigned(pk >> 43) == epoch) {
            const int t1 = int((pk >> 22) & 0x1FFFFFull);
            const int s2 = slotOfPoint[t];
            if (s2 >= 0 && s2 < nHeads && headIdx[s2] == t) {
                const int h1 = headIdx[t1];
                const int h2 = headIdx[s2];
                if (h2 != h1) atomicMax(overlap, epoch);
            }
        }
    }
    const bool kept = t < nHeads && rec[t].len >= minPts;
    const unsigned long long myKey = kept ? rec[t].key : 0ull;
    int rank = 0;
    for (int base = 0; base < nHeads; base += kBlock) {
        const int src = base + int(threadIdx.x);
        const bool v = src < nHeads;
        sKey[threadIdx.x] = v ? rec[src].key : ~0ull;
        sLen[threadIdx.x] = v ? rec[src].len : 0;
        __syncthreads();
        if (kept) {
            const int lim = (nHeads - base) < kBlock ? (nHeads - base) : kBlock;
            for (int k = 0; k < lim; ++k) {
                if (sLen[k] < minPts) continue;
                // 键相同（同一线头在表里出现两次）时按表内先后分名次——处理器
                // 稳定排序下重复线头相邻且先出现者在前
                if (sKey[k] < myKey || (sKey[k] == myKey && base + k < t)) ++rank;
            }
        }
        __syncthreads();
    }
    if (kept) {
        line[rank] = rec[t];
        lineOfSlot[t] = rank;
        atomicAdd(nLines, 1);
    }
}

// ————————————————————————————————————————————————————————————————————————
// D2b 预取紧凑线几何 + 并行建行桶 rowBound[0..h]（精确等于 zgLowerBound(r)）
// ————————————————————————————————————————————————————————————————————————
__global__ void zgPrepLineGeo(const uint2* __restrict__ pts,
                              const double* __restrict__ subX,
                              const ZgHeadRec* __restrict__ line,
                              const int* __restrict__ nLines,
                              ZgLineGeo* __restrict__ geo) {
    const int k = int(blockIdx.x * blockDim.x + threadIdx.x);
    const int n = *nLines;
    if (k >= n) return;
    const ZgHeadRec r = line[k];
    ZgLineGeo g;
    const int hy = zgRow(pts[r.hi]);
    const int ty = zgRow(pts[r.tail]);
    const double hx = subX[r.hi];
    const double tx = subX[r.tail];
    g.headY = hy;
    g.tailY = ty;
    g.len = r.len;
    g._pad = 0;
    g.headX = hx;
    g.tailX = tx;
    // 与原 D3 逐字一致的 f32/f64 混序方向向量预计算
    g.dxi = float(tx - double(float(subX[r.pA])));
    g.dyi = float(ty) - float(zgRow(pts[r.pA]));
    g.dxj = float(subX[r.pB]) - float(hx);
    g.dyj = float(zgRow(pts[r.pB])) - float(hy);
    geo[k] = g;
}

__global__ void zgBuildRowBounds(const ZgLineGeo* __restrict__ geo,
                                 const int* __restrict__ nLines,
                                 int h, int* __restrict__ rowBound) {
    const int r = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (r > h || r > kMaxRowBound) return;
    const int n = *nLines;
    int lo = 0, hi = n;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (geo[mid].headY < r) lo = mid + 1;
        else hi = mid;
    }
    rowBound[r] = lo;
}

// ————————————————————————————————————————————————————————————————————————
// D3 重连＋定位（1 个 Warp = 32 线程协作）——外层 i=0..n-1 严格保序，内层
// 候选区间 [rowBound[tailY+1], rowBound[end+1]) 32 线程并行筛选 + Warp 规约
// 取 (min d, min j)，结果与处理器 DecodeChainsRaw 100% 逐位一致。
// ————————————————————————————————————————————————————————————————————————
__global__ void zgDecodeReconnect(const ZgLineGeo* __restrict__ geo,
                                  const int* __restrict__ rowBound,
                                  const int* __restrict__ nLines,
                                  const int* __restrict__ stats, ZgDecodeParams prm,
                                  ZgDecodeScratch s, ZgDecodeHdr* __restrict__ hdr) {
    const int lane = int(threadIdx.x);
    const int n = *nLines;
    for (int k = lane; k < n; k += 32) {
        s.next[k] = -1;
        s.taken[k] = 0;
        s.prev[k] = -1;
    }
    __syncwarp();

    const int hLim = prm.h < kMaxRowBound ? prm.h : kMaxRowBound;
    const int endCap = prm.h - prm.reconnectWindow - 1;
    // —— 断线重连：外层按 i 升序严格串行；被接走的线仍照常充当接线者 ——
    for (int i = 0; i < n; ++i) {
        const int lenI = geo[i].len;
        if (lenI <= prm.minChainPoints) continue;   // 接线者须 > minChainPoints 点
        const int tailY = geo[i].tailY;
        const int end = (tailY + prm.reconnectWindow) < endCap ? (tailY + prm.reconnectWindow)
                                                                : endCap;
        if (end <= tailY) continue;
        int rLo = tailY + 1;
        if (rLo < 0) rLo = 0;
        if (rLo > hLim) rLo = hLim;
        int rHi = end + 1;
        if (rHi < 0) rHi = 0;
        if (rHi > hLim) rHi = hLim;
        const int kLo = rowBound[rLo];
        const int kHi = rowBound[rHi];
        if (kLo >= kHi) continue;

        const double tailX = geo[i].tailX;
        const float dxi = geo[i].dxi;
        const float dyi = geo[i].dyi;
        const float ni = sqrtf(__fadd_rn(__fmul_rn(dyi, dyi), __fmul_rn(dxi, dxi)));

        unsigned long long bestCand = ~0ull;   // (d << 32) | j；越小越优
        for (int j = kLo + lane; j < kHi; j += 32) {
            if (s.taken[j]) continue;
            const ZgLineGeo gj = geo[j];
            if (gj.len <= prm.minChainPoints) continue;
            const int d = gj.headY - tailY;
            const int dIdx = d < 1 ? 1 : (d > 6 ? 6 : d);
            const int thr = prm.gapLadder[dIdx - 1];
            const double dxh = tailX - gj.headX;
            const int gap = int(__dadd_rn(fabs(dxh), 0.5));
            if (gap >= thr) continue;
            if (gap > 4 || d > 4) {
                const float dxj = gj.dxj;
                const float dyj = gj.dyj;
                const float nj = sqrtf(__fadd_rn(__fmul_rn(dyj, dyj), __fmul_rn(dxj, dxj)));
                const float cosv = __fdiv_rn(
                    __fadd_rn(__fmul_rn(dyj, dyi), __fmul_rn(dxj, dxi)),
                    __fmul_rn(nj, ni));
                if (!(double(cosv) > prm.cosGate)) continue;
            }
            const unsigned long long cand =
                (static_cast<unsigned long long>(static_cast<unsigned>(d)) << 32)
                | static_cast<unsigned long long>(static_cast<unsigned>(j));
            if (cand < bestCand) bestCand = cand;
        }
        // Warp 内 5 步规约取最小 (d, j)
        for (int off = 16; off > 0; off >>= 1) {
            const unsigned long long other = __shfl_down_sync(0xFFFFFFFFu, bestCand, off);
            if (other < bestCand) bestCand = other;
        }
        if (lane == 0 && bestCand != ~0ull) {
            const int bestJ = int(bestCand & 0xFFFFFFFFull);
            s.next[i] = bestJ;
            s.taken[bestJ] = 1;
            s.prev[bestJ] = i;
        }
        __syncwarp();
    }

    if (lane == 0) {
        // —— 拼接定位：存活线沿 next 链吸收 ——
        int acc = 0, lineCount = 0;
        for (int i = 0; i < n; ++i) {
            if (s.taken[i]) continue;
            s.finalOff[i] = acc;
            int chain = 0;
            for (int j = i; j >= 0; j = s.next[j]) chain += geo[j].len;
            acc += chain;
            ++lineCount;
        }
        for (int j = 0; j < n; ++j) {
            if (!s.taken[j]) {
                s.root[j] = j;
                s.startIn[j] = 0;
            } else {
                const int p = s.prev[j];
                s.root[j] = s.root[p];
                s.startIn[j] = s.startIn[p] + geo[p].len;
            }
        }
        hdr->total = acc;
        hdr->lineCount = lineCount;
        hdr->n = acc < prm.outCap ? acc : prm.outCap;
        hdr->truncated = acc > prm.outCap ? 1 : 0;
        for (int k = 0; k < 6; ++k) hdr->drops[k] = stats[1 + k];
    }
}

// ————————————————————————————————————————————————————————————————————————
// D4 写出·快路：每点一线程，按 pos 直写（不走链）。链重叠时让给 D4b。
// ————————————————————————————————————————————————————————————————————————
__global__ void zgDecodeWriteScatter(const uint2* __restrict__ pts,
                                     const double* __restrict__ subX,
                                     const ZgHeadRec* __restrict__ line,
                                     const int* __restrict__ nLines,
                                     const int* __restrict__ stats, ZgDecodeScratch s,
                                     const ZgDecodeHdr* __restrict__ hdr, unsigned epoch,
                                     const unsigned long long* __restrict__ pos,
                                     float2* __restrict__ out) {
    if (*s.overlap >= epoch) return;   // 本帧有链重叠：交给串行兜底
    const int p = int(blockIdx.x * blockDim.x + threadIdx.x);
    const int nPts = stats[0];
    if (p >= nPts) return;
    const unsigned long long pk = pos[p];
    if (unsigned(pk >> 43) != epoch) return;   // 本帧没被任何链走到
    const int slot = int((pk >> 22) & 0x1FFFFFull);
    int k = s.lineOfSlot[slot];
    if (k < 0) return;                          // 所在线不足最短点数，已丢弃
    // 同一线头在表里重复出现：各线内容相同且在线序里相邻——从组首向组尾各写一份
    while (k > 0 && line[k - 1].hi == line[k].hi) --k;
    const int rank = int(pk & 0x3FFFFFull);
    const int n = *nLines;
    const int nOut = hdr->n;
    const float2 v = make_float2(float(subX[p]), float(zgRow(pts[p])));
    for (int k2 = k; k2 < n && line[k2].hi == line[k].hi; ++k2) {
        const int posOut = s.finalOff[s.root[k2]] + s.startIn[k2] + rank;
        if (posOut < nOut) out[posOut] = v;     // 超容量处不写
    }
}

// ————————————————————————————————————————————————————————————————————————
// D4b 写出·串行兜底：每线一线程沿链走一遍写。仅本帧有链重叠时干活。
// ————————————————————————————————————————————————————————————————————————
__global__ void zgDecodeWalkSerial(const uint2* __restrict__ pts,
                                   const double* __restrict__ subX,
                                   const ZgHeadRec* __restrict__ line,
                                   const int* __restrict__ nLines,
                                   const int* __restrict__ stats, ZgDecodeScratch s,
                                   const ZgDecodeHdr* __restrict__ hdr, unsigned epoch,
                                   int walkGuard, float2* __restrict__ out) {
    if (*s.overlap < epoch) return;   // 无重叠：快路已写完
    const int k = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (k >= *nLines) return;
    const int nPts = stats[0];
    const int nOut = hdr->n;
    int pos = s.finalOff[s.root[k]] + s.startIn[k];
    int i = line[k].hi;
    int guard = 0;
    while (i >= 0 && i < nPts && guard < walkGuard) {
        if (pos >= nOut) break;   // 超容量处不写
        out[pos] = make_float2(float(subX[i]), float(zgRow(pts[i])));
        ++pos;
        ++guard;
        i = zgChild(pts[i]);
    }
}

size_t up256(size_t b) { return (b + size_t(255)) & ~size_t(255); }

struct DevBuf {
    void* p = nullptr;
    explicit DevBuf(size_t bytes) {
        if (bytes == 0) bytes = 1;
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            p = nullptr;
            cudaGetLastError();
        }
    }
    ~DevBuf() {
        if (p) cudaFree(p);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
};

}  // namespace

// ============================================================================
// 暂存区布局与发射
// ============================================================================

size_t ZgDecodeScratchBytes(int headCap, int ptsCap) {
    if (headCap < 1) headCap = 1;
    if (ptsCap < 1) ptsCap = 1;
    return up256(size_t(headCap) * sizeof(ZgHeadRec))            // headRec
         + up256(size_t(headCap) * sizeof(ZgHeadRec))            // lineRec
         + size_t(8) * up256(size_t(headCap) * sizeof(int))      // nLines/next/taken/prev/root/start/finalOff/lineOfSlot
         + up256(sizeof(unsigned))                               // overlap
         + size_t(2) * up256(size_t(ptsCap) * sizeof(int))       // slotOfPoint / indeg（每点一条）
         + up256(size_t(ptsCap) * sizeof(unsigned long long))    // pos（每点一条）
         + up256(size_t(headCap) * sizeof(ZgLineGeo))            // 261212 D3 紧凑线几何
         + up256(size_t(kMaxRowBound + 1) * sizeof(int));        // 261212 D3 行桶 rowBound[0..4096]
}

ZgDecodeScratch ZgDecodeCarve(void* scratch, int headCap, int ptsCap) {
    if (headCap < 1) headCap = 1;
    if (ptsCap < 1) ptsCap = 1;
    unsigned char* b = static_cast<unsigned char*>(scratch);
    const size_t intSeg = up256(size_t(headCap) * sizeof(int));
    const size_t ptsIntSeg = up256(size_t(ptsCap) * sizeof(int));
    ZgDecodeScratch s;
    size_t o = 0;
    s.headRec = reinterpret_cast<ZgHeadRec*>(b + o);
    o += up256(size_t(headCap) * sizeof(ZgHeadRec));
    s.lineRec = reinterpret_cast<ZgHeadRec*>(b + o);
    o += up256(size_t(headCap) * sizeof(ZgHeadRec));
    s.nLines = reinterpret_cast<int*>(b + o);
    o += intSeg;
    s.next = reinterpret_cast<int*>(b + o);
    o += intSeg;
    s.taken = reinterpret_cast<int*>(b + o);
    o += intSeg;
    s.prev = reinterpret_cast<int*>(b + o);
    o += intSeg;
    s.root = reinterpret_cast<int*>(b + o);
    o += intSeg;
    s.startIn = reinterpret_cast<int*>(b + o);
    o += intSeg;
    s.finalOff = reinterpret_cast<int*>(b + o);
    o += intSeg;
    s.lineOfSlot = reinterpret_cast<int*>(b + o);
    o += intSeg;
    s.overlap = reinterpret_cast<unsigned*>(b + o);
    o += up256(sizeof(unsigned));
    s.slotOfPoint = reinterpret_cast<int*>(b + o);
    o += ptsIntSeg;
    s.indeg = reinterpret_cast<int*>(b + o);
    o += ptsIntSeg;
    s.pos = reinterpret_cast<unsigned long long*>(b + o);
    return s;
}

bool ZgLaunchDecode(cudaStream_t stream, const uint2* d_pts, const double* d_subX,
                     const int* d_headIdx, const int* d_stats, int headCap, int ptsCap,
                     const ZgDecodeParams& prm, void* scratch, float2* d_out,
                     ZgDecodeHdr* d_hdr) {
    if (headCap <= 0 || ptsCap <= 0 || prm.h <= 0 || scratch == nullptr || d_out == nullptr
        || d_hdr == nullptr)
        return false;
    const ZgDecodeScratch s = ZgDecodeCarve(scratch, headCap, ptsCap);
    // 尾部追加的 D3 加速段（无需改头结构体 ZgDecodeScratch）
    unsigned char* const tailPtr =
        reinterpret_cast<unsigned char*>(s.pos)
        + up256(size_t(ptsCap < 1 ? 1 : ptsCap) * sizeof(unsigned long long));
    ZgLineGeo* const d_geo = reinterpret_cast<ZgLineGeo*>(tailPtr);
    int* const d_rowBound = reinterpret_cast<int*>(
        tailPtr + up256(size_t(headCap < 1 ? 1 : headCap) * sizeof(ZgLineGeo)));

    const int headBlocks = (headCap + kBlock - 1) / kBlock;
    const int ptsBlocks = (ptsCap + kBlock - 1) / kBlock;
    const int hLim = prm.h < kMaxRowBound ? prm.h : kMaxRowBound;
    const int rowBlocks = (hLim + 1 + kBlock - 1) / kBlock;
    zgDecodeMeasure<<<ptsBlocks, kBlock, 0, stream>>>(d_pts, d_headIdx, d_stats,
                                                      prm.walkGuard, headCap, ptsCap, prm.epoch,
                                                      s.headRec, s.nLines, s.lineOfSlot,
                                                      s.slotOfPoint, s.indeg, s.pos);
    zgDecodeOrder<<<ptsBlocks, kBlock, 0, stream>>>(d_pts, d_headIdx, s.headRec, d_stats, headCap,
                                                    prm.minChainPoints, prm.epoch, s.lineRec,
                                                    s.nLines, s.lineOfSlot, s.slotOfPoint,
                                                    s.indeg, s.pos, s.overlap);
    zgPrepLineGeo<<<headBlocks, kBlock, 0, stream>>>(d_pts, d_subX, s.lineRec, s.nLines, d_geo);
    zgBuildRowBounds<<<rowBlocks, kBlock, 0, stream>>>(d_geo, s.nLines, hLim, d_rowBound);
    zgDecodeReconnect<<<1, 32, 0, stream>>>(d_geo, d_rowBound, s.nLines, d_stats, prm,
                                            s, d_hdr);
    zgDecodeWriteScatter<<<ptsBlocks, kBlock, 0, stream>>>(d_pts, d_subX, s.lineRec, s.nLines,
                                                           d_stats, s, d_hdr, prm.epoch, s.pos,
                                                           d_out);
    zgDecodeWalkSerial<<<headBlocks, kBlock, 0, stream>>>(d_pts, d_subX, s.lineRec, s.nLines,
                                                          d_stats, s, d_hdr, prm.epoch,
                                                          prm.walkGuard, d_out);
    return cudaGetLastError() == cudaSuccess;
}

const int* ZgDecodeDeviceCountPtr(const ZgDecodeHdr* d_hdr) {
    return &(d_hdr->n);
}

// ============================================================================
// 参数展开与宿主对拍入口
// ============================================================================

ZgDecodeParams MakeDecodeParams(const ZgCoreParams& p, int h, int outCap) {
    ZgDecodeParams d;
    d.h = h;
    d.minChainPoints = p.minChainPoints;
    d.reconnectWindow = p.reconnectWindow;
    for (int k = 0; k < 6; ++k) d.gapLadder[k] = p.reconnectGapLadder[size_t(k)];
    d.cosGate = p.reconnectCosGate;
    d.walkGuard = std::max(300000, p.maxCapacity + 50000);   // 同处理器 kChainWalkGuard 口径
    d.outCap = outCap;
    d.epoch = 0;
    return d;
}

int DecodeHeadCap(const ZgCoreParams& p) {
    return std::min(kMaxLineHeads, p.maxCapacity);
}

bool DecodeChainsGpu(const ZgPointRec* pts, int nPts, const int* heads, int nHeads,
                     int h, const double* subX, const ZgCoreParams& p, int outCap,
                     std::vector<ZgOutPoint>& out, int& lineCount, bool& truncated) {
    out.clear();
    lineCount = 0;
    truncated = false;
    int nDev = 0;
    if (cudaGetDeviceCount(&nDev) != cudaSuccess || nDev <= 0) {
        cudaGetLastError();
        return false;
    }
    if (h <= 0 || outCap < 0 || nPts < 0 || nHeads < 0) return false;
    if (nPts > p.maxCapacity) return false;   // 点表超出容量——生产口径不可达
    if (nPts > 0 && (pts == nullptr || subX == nullptr)) return false;
    if (nHeads > 0 && heads == nullptr) return false;
    ZgDecodeParams prm = MakeDecodeParams(p, h, outCap);
    const int headCap = DecodeHeadCap(p);
    if (nHeads > headCap) nHeads = headCap;   // 同生产口径：线头数取 min(stats[7], headCap)

    int stats[8] = {nPts, 0, 0, 0, 0, 0, 0, nHeads};
    const size_t inPts = size_t(nPts) * sizeof(uint2);
    const size_t inSub = size_t(nPts) * sizeof(double);
    const size_t inHeads = size_t(nHeads) * sizeof(int);
    DevBuf dPts(inPts), dSub(inSub), dHeads(inHeads), dStats(sizeof(stats));
    DevBuf dScratch(ZgDecodeScratchBytes(headCap, p.maxCapacity));
    DevBuf dOut(size_t(outCap > 0 ? outCap : 1) * sizeof(float2));
    DevBuf dHdr(sizeof(ZgDecodeHdr));
    if (!dScratch.p || !dOut.p || !dHdr.p || !dStats.p) return false;
    // 暂存区新建（内容未定）：清零一次——pos／重叠标记按「帧号」判新旧，零＝无记录
    bool ok = cudaMemset(dScratch.p, 0, ZgDecodeScratchBytes(headCap, p.maxCapacity))
              == cudaSuccess;
    static unsigned counter = 0;
    prm.epoch = (++counter & 0x1FFFFFu);
    if (prm.epoch == 0) prm.epoch = 1;
    if (ok) ok = cudaMemcpy(dStats.p, stats, sizeof(stats), cudaMemcpyHostToDevice) == cudaSuccess;
    if (ok && inPts > 0) ok = cudaMemcpy(dPts.p, pts, inPts, cudaMemcpyHostToDevice) == cudaSuccess;
    if (ok && inSub > 0) ok = cudaMemcpy(dSub.p, subX, inSub, cudaMemcpyHostToDevice) == cudaSuccess;
    if (ok && inHeads > 0)
        ok = cudaMemcpy(dHeads.p, heads, inHeads, cudaMemcpyHostToDevice) == cudaSuccess;
    if (ok)
        ok = ZgLaunchDecode(nullptr, static_cast<const uint2*>(dPts.p),
                            static_cast<const double*>(dSub.p),
                            static_cast<const int*>(dHeads.p),
                            static_cast<const int*>(dStats.p), headCap, p.maxCapacity, prm,
                            dScratch.p, static_cast<float2*>(dOut.p),
                            static_cast<ZgDecodeHdr*>(dHdr.p));
    if (ok) ok = cudaDeviceSynchronize() == cudaSuccess;
    if (ok) {
        ZgDecodeHdr hdr;
        ok = cudaMemcpy(&hdr, dHdr.p, sizeof(hdr), cudaMemcpyDeviceToHost) == cudaSuccess;
        if (ok) {
            lineCount = hdr.n > 0 ? hdr.lineCount : 0;
            truncated = hdr.truncated != 0;
            out.resize(size_t(hdr.n));
            if (hdr.n > 0)
                ok = cudaMemcpy(out.data(), dOut.p, size_t(hdr.n) * sizeof(float2),
                                cudaMemcpyDeviceToHost) == cudaSuccess;
        }
    }
    if (!ok) {
        out.clear();
        lineCount = 0;
        truncated = false;
        cudaGetLastError();
    }
    return ok;
}

} }  // namespace calib::zgex
