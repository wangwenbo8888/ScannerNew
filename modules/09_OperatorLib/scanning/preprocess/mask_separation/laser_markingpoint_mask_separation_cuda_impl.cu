#include "laser_markingpoint_mask_separation_cuda_pimpl.h"
#include "common/calib_types.h"
#include "common/calib_logging.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <opencv2/cudaimgproc.hpp>
#include <stdexcept>
#include <vector>

using namespace calib;


CALIB_DEFINE_LOG_TAG(LaserMarkingSep, LaserMarkingSeparationCUDA);

constexpr int BW = 16;
constexpr int BH = 16;

// ============================================================
// 261206 分块局部阈值：网格参数（按值传参；全部由图像尺寸/步长/分块数即时算出，
// 不依赖任何随尺寸变化的设备端查找表——separate/separateDev/图捕获三条路径通用）
// ============================================================
struct AtTileGrid {
    int perX, nX, nSx;
    int perY, nY, nSy;
    int stride;
};
static AtTileGrid atMakeTileGrid(int width, int height, int stride, int gridX, int gridY) {
    AtTileGrid g;
    g.stride = stride;
    g.nSx = atSampleCount(width, stride);
    g.nSy = atSampleCount(height, stride);
    atTileSpan(g.nSx, gridX, g.perX, g.nX);
    atTileSpan(g.nSy, gridY, g.perY, g.nY);
    return g;
}

// 【261206 实验·两尺度】小块网格：固定边长 cell 个样本（perX=perY=cell）、末块吸收余数——
// 块心/插值沿用 atTileCenter2/atAxisInterp（per＝cell），与 CPU 孪生同一 atCellCount
static AtTileGrid atMakeCellGrid(int width, int height, int stride, int cell) {
    AtTileGrid g;
    g.stride = stride;
    g.nSx = atSampleCount(width, stride);
    g.nSy = atSampleCount(height, stride);
    g.perX = cell;
    g.perY = cell;
    g.nX = atCellCount(g.nSx, cell);
    g.nY = atCellCount(g.nSy, cell);
    return g;
}

// ============================================================
// Kernel: Fused Gaussian 5x5 + Threshold (Step 1)
//   Mode=0：阈值取标量参数（原路径，代码不变）
//   Mode=1：阈值从设备端 dT 读（261201 自适应；全线程读同一地址→广播）
//   Mode=2：阈值逐像素取自分块阈值场 dTq（261206 分块局部阈值；与 CPU 孪生同一 atTileFieldSample）
// ============================================================
template <int Mode>   // 0＝标量阈值（原路径） 1＝整帧读 dT[0]（261201 自适应） 2＝分块阈值场（261206）
__global__ void fusedGaussianThresholdKernel(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
    int width, int height, int threshold, const int* __restrict__ dT,
    AtTileGrid grid, const int* __restrict__ dTq)
{
    if constexpr (Mode == 1) threshold = dT[0];
    __shared__ uint8_t smem[BH + 4][BW + 4];
    int tx = threadIdx.x, ty = threadIdx.y;

    for (int j = ty; j < BH + 4; j += BH) {
        for (int i = tx; i < BW + 4; i += BW) {
            // 261206 修复：blockIdx 是无符号类型，原式 blockIdx.x*BW+i-2 在最左线程块的左两列晕圈（i<2）回绕成极大值，
            //   经 min/max 落到对侧边缘（x=width-1）；最上线程块的上两行晕圈同理落到 y=height-1。转有符号再钳位＝复制边界
            //   （与 atFixedBlurGray / CPU 参考同语义）。影响面：每幅图最左两列、最上两行像素的高斯邻域取值
            int gx = min(max((int)blockIdx.x * BW + i - 2, 0), width - 1);
            int gy = min(max((int)blockIdx.y * BH + j - 2, 0), height - 1);
            smem[j][i] = src[gy * width + gx];
        }

    }
    __syncthreads();

    int x = blockIdx.x * BW + tx;
    int y = blockIdx.y * BH + ty;
    if (x >= width || y >= height) return;

    const int g[5] = {19, 66, 100, 66, 19};
    int sum = 0;
    #pragma unroll
    for (int dy = -2; dy <= 2; ++dy)
        #pragma unroll
        for (int dx = -2; dx <= 2; ++dx)
            sum += g[dy+2] * g[dx+2] * smem[ty+2+dy][tx+2+dx];
    int T = threshold;
    if constexpr (Mode == 2) {
        // 261206 分块：逐像素取阈值（与标定链 CPU 孪生 atTileFieldSample 同一函数 → 逐位同）；钳到 255
        T = atTileFieldSample(dTq, grid.perX, grid.nX, grid.nSx, grid.perY, grid.nY, grid.nSy, grid.stride, x, y);
        if (T > 255) T = 255;
    }
    dst[y * width + x] = (sum > T * 72900) ? 255 : 0;
}

// ============================================================
// 261201 自适应阈值（设计 docs/plans/2026-12-01-激光分离阈值自适应-design.md §4；
// 口径定义在 common/adaptive_threshold.h，与标定链 CPU 孪生同源）
// ============================================================
constexpr int AT_BW = 16, AT_BH = 16;   // 直方图核块形（256 线程＝直方图 bin 数）

// ① 子采样定点高斯（与上核同权重/同边界钳位）→ 块内共享内存直方图 → 非零 bin 原子累加到全局。
//    每线程一个采样点：x=(bx·BW+tx)·stride+stride/2（CPU 孪生采样点集合严格相同）
__global__ void adaptiveHistKernel(const uint8_t* __restrict__ src, int width, int height, int stride,
                                   unsigned int* __restrict__ hist)
{
    __shared__ unsigned int sh[256];
    const int t = threadIdx.y * AT_BW + threadIdx.x;
    sh[t] = 0u;
    __syncthreads();
    const int x = (blockIdx.x * AT_BW + threadIdx.x) * stride + stride / 2;
    const int y = (blockIdx.y * AT_BH + threadIdx.y) * stride + stride / 2;
    if (x < width && y < height)
        atomicAdd(&sh[atFixedBlurGray(src, width, height, width, x, y)], 1u);
    __syncthreads();
    if (sh[t]) atomicAdd(&hist[t], sh[t]);
}

// ② 单块 256 线程：前缀和 → P50/P99.9（atBinIsPercentile）→ 公式 → 平滑 → 设备端 T；
//    顺手把直方图清零（下一帧从 0 起，免 memset 节点）
__global__ void adaptiveThresholdKernel(unsigned int* __restrict__ hist, AdaptiveThresholdParams p,
                                        float* __restrict__ ema, int* __restrict__ dT, int* __restrict__ diag)
{
    __shared__ unsigned int cum[256];
    __shared__ int sP50, sP85, sP999;
    const int i = threadIdx.x;
    if (i == 0) { sP50 = 0; sP85 = 0; sP999 = 0; }   // N=0 / 无命中 → 保持 0（初始化在首个同步点前）
    cum[i] = hist[i];
    __syncthreads();
    for (int off = 1; off < 256; off <<= 1) {     // Hillis–Steele 含前缀和（读→同步→写→同步）
        const unsigned int add = (i >= off) ? cum[i - off] : 0u;
        __syncthreads();
        cum[i] += add;
        __syncthreads();
    }
    const unsigned int total = cum[255];
    const unsigned int prev = i ? cum[i - 1] : 0u;
    if (atBinIsPercentile(prev, cum[i], total, 1u, 2u)) sP50 = i;        // 恰一线程命中
    if (atBinIsPercentile(prev, cum[i], total, 17u, 20u)) sP85 = i;      // 261202：背景上沿
    if (atBinIsPercentile(prev, cum[i], total, 999u, 1000u)) sP999 = i;
    hist[i] = 0u;
    __syncthreads();
    if (i == 0) {
        const float raw = atThresholdRaw(sP50, sP85, sP999, p);
        const float sm = atSmooth(raw, ema[0], p);
        ema[0] = sm;
        dT[0] = atFinalThreshold(sm);
        diag[0] = sP50; diag[1] = sP999; diag[2] = sP85;
    }
}

// 【261206 实验·两尺度】块内峰值：sh[256]＝本块/本小块的直方图（共享内存，调用方保证已同步就绪）→ 首个 cum ≥ ceil(N·num/den)
//   的 bin；N=0 → 0。只用 0 号 warp：每线程管 8 个 bin（读 8 个计数求和）→ warp 内 shfl 包含前缀和（5 步）→ 命中线程在自己
//   的 8 个 bin 里顺序找到首个越线者 → warp 内寄存器归约把命中的 bin 号带给 0 号线程（不经共享内存、不需要任何同步）。
//   全体线程调用（rank ≥ 32 立即返回 0）；返回值只对 rank 0 有意义。全程整数加法、与顺序前缀和逐位同
//   （原实现：256 线程 Hillis–Steele 前缀和 8 步、每步 2 次块同步共 16 次（整核 18 次）→ 本版 0 次同步；261206 核级计时见 docs/plans/2026-12-06-分块与两尺度阈值-实验记录.md）
__device__ inline int atPeakOfBins(const unsigned int* __restrict__ sh, int rank, int permille) {
    int hitBin = 256;                                         // 无命中/非 0 号 warp
    if (rank < 32) {
        const int lane = rank;
        unsigned int v[8], local = 0u;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { v[k] = sh[lane * 8 + k]; local += v[k]; }
        unsigned int x = local;                               // warp 内包含前缀和（Kogge–Stone）
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const unsigned int add = __shfl_up_sync(0xffffffffu, x, off);
            if (lane >= off) x += add;
        }
        const unsigned int total = __shfl_sync(0xffffffffu, x, 31);
        if (total != 0u) {                                    // N=0 → 无命中 → 0
            const unsigned int target = atCeilRatio(total, (unsigned)permille, 1000u);   // ≥1
            const unsigned int before = x - local;            // 本 lane 之前 8·lane 个 bin 的累加
            if (x >= target && before < target) {             // 命中在本 lane 的 8 个 bin 之内（恰一 lane）
                unsigned int c = before;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    c += v[k];
                    if (c >= target) { hitBin = lane * 8 + k; break; }   // 首个 cum ≥ target 的 bin
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)                // warp 内取最小的命中 bin 号（无命中保持 256）
            hitBin = min(hitBin, __shfl_xor_sync(0xffffffffu, hitBin, off));
    }
    return hitBin < 256 ? hitBin : 0;
}

// ①' 分块直方图核（261206）：与 adaptiveHistKernel 同体（子采样定点高斯→块内共享内存直方图→原子累加），只是按块累加。
//     块界对齐 16 个采样 → 一个线程块的 16 个样本落在同一块内；块号＝块首样本下标 / per。
//     块数上限 kAtMaxTiles → 计数器按块数上限一次分配、地址固定（图可捕获、飞行中零分配）
//     【261206 实验·两尺度】cell > 0 时同一趟再按小块累加一份（小块边长是 16 的倍数 → 一个线程块不跨小块；
//     cell=0 时这些分支对所有线程一致不执行——单尺度路径的原子操作与结果不变）
//     【就地峰值】soloPeak≠0（小块边长恰为 16 个采样）且本线程块就是整个小块（末块吸收余数时末行/末列的小块会跨 2 个
//     线程块，不在此列）→ 峰值直接由块内直方图算出写入 pk，不再写全局小块直方图；跨多块的小块仍走全局直方图＋峰值核
__global__ void adaptiveTilesHistKernel(const uint8_t* __restrict__ src, int width, int height, AtTileGrid g,
                                        unsigned int* __restrict__ histTiles,
                                        int cell, int ncX, int ncY, unsigned int* __restrict__ histCells,
                                        int soloPeak, int permille, int* __restrict__ pk)
{
    __shared__ unsigned int sh[256];
    const int t = threadIdx.y * AT_BW + threadIdx.x;
    sh[t] = 0u;
    __syncthreads();
    const int x = (blockIdx.x * AT_BW + threadIdx.x) * g.stride + g.stride / 2;
    const int y = (blockIdx.y * AT_BH + threadIdx.y) * g.stride + g.stride / 2;
    if (x < width && y < height) atomicAdd(&sh[atFixedBlurGray(src, width, height, width, x, y)], 1u);
    __syncthreads();                                          // 此后 sh[] 只读——就地峰值不再需要块同步
    const int bx = (int)blockIdx.x * AT_BW;                     // 本线程块的块首样本下标
    const int by = (int)blockIdx.y * AT_BH;
    int cx = 0, cy = 0;
    bool solo = false;
    if (cell > 0) {                                             // 单尺度（cell=0）不读小块相关量（避免除零）
        cx = min(bx / cell, ncX - 1);
        cy = min(by / cell, ncY - 1);
        // 本线程块是否恰好是整个小块（块内一致）且本身有样本在图内——判定见 atHistBlockIsSolo
        // （261206 代码审查：此前不查「在图内」，整块落在图外的线程块会被钳到末行/末列小块并就地写出峰值 0，与真块竞态）
        solo = atHistBlockIsSolo(bx, by, g.nSx, g.nSy, cell, ncX, ncY, soloPeak);
    }
    if (sh[t]) {
        const int tx = min(bx / g.perX, g.nX - 1);
        const int ty = min(by / g.perY, g.nY - 1);
        atomicAdd(&histTiles[(ty * g.nX + tx) * 256 + t], sh[t]);
        if (cell > 0 && !solo) atomicAdd(&histCells[(cy * ncX + cx) * 256 + t], sh[t]);
    }
    if (solo) {
        const int peak = atPeakOfBins(sh, t, permille);       // 全体线程调用（只用 0 号 warp 干活，不经共享内存、无同步）
        if (t == 0) pk[cy * ncX + cx] = peak;
    }
}

// ②' 分块 T 核（261206）：每块一个线程块（并行），与 adaptiveThresholdKernel 同一前缀和/分位口径 →
//     atTileThresholdQ（余量按块内对比度缩放）→ 各块 EMA → 1/16 级整数 Tq（二值化核读）；
//     读后把本块直方图清零（下一帧从 0 起，免 memset 节点）
//     【261206 实验·两尺度】另写出本块 P50/P85 的紧凑副本（小块 T 核插值到小块块心用；单尺度路径无人读、无影响）
__global__ void adaptiveTilesTKernel(unsigned int* __restrict__ histTiles, AdaptiveThresholdParams p, int crefI,
                                     float* __restrict__ emaTiles, int* __restrict__ Tq, int* __restrict__ diagTiles,
                                     int* __restrict__ p50Tiles, int* __restrict__ p85Tiles)
{
    __shared__ unsigned int cum[256];
    __shared__ int sP50, sP85, sP999;
    const int i = threadIdx.x;
    unsigned int* hist = histTiles + (size_t)blockIdx.x * 256;
    if (i == 0) { sP50 = 0; sP85 = 0; sP999 = 0; }   // 初始化在首个同步点之前（N=0 / 无命中 → 保持 0）
    cum[i] = hist[i];
    __syncthreads();
    for (int off = 1; off < 256; off <<= 1) {
        const unsigned int add = (i >= off) ? cum[i - off] : 0u;
        __syncthreads();
        cum[i] += add;
        __syncthreads();
    }
    const unsigned int total = cum[255];
    const unsigned int prev = i ? cum[i - 1] : 0u;
    if (atBinIsPercentile(prev, cum[i], total, 1u, 2u)) sP50 = i;         // 恰一线程命中
    if (atBinIsPercentile(prev, cum[i], total, 17u, 20u)) sP85 = i;
    if (atBinIsPercentile(prev, cum[i], total, 999u, 1000u)) sP999 = i;
    hist[i] = 0u;                                                          // 自清零
    __syncthreads();
    if (i == 0) {
        p50Tiles[blockIdx.x] = sP50;
        p85Tiles[blockIdx.x] = sP85;
        const int tq = atTileThresholdQ(sP50, sP85, sP999, p, crefI);
        // 原始值＝1/16 级整数折回浮点（精确）→ 与 CPU 孪生同一 atSmooth
        const float sm = atSmooth((float)tq * (1.f / 16.f), emaTiles[blockIdx.x], p);
        emaTiles[blockIdx.x] = sm;
        Tq[blockIdx.x] = atQuantize16(sm);
        diagTiles[blockIdx.x * 3 + 0] = sP50;
        diagTiles[blockIdx.x * 3 + 1] = sP999;
        diagTiles[blockIdx.x * 3 + 2] = sP85;
    }
}

// ============================================================
// 【261206 实验·两尺度】小块两核（须在分块直方图核、分块 T 核之后发射——同流即有序）
// ============================================================
// ②"a 小块峰值核：处理「跨多个直方图线程块」的小块（直方图核已把它们的计数累加进全局小块直方图）——
//     小块边长 > 16 个采样时是全部小块；边长 = 16 时只有末行/末列（末块吸收余数 > 16 个采样时才有）——
//     其余小块的峰值由直方图核就地算出（见 adaptiveTilesHistKernel 的 soloPeak）。
//     每小块一个线程块：读小块直方图 → atPeakOfBins（与顺序前缀和逐位同）→ 写 pk；读后把本小块直方图清零。
//     线程块号 → 小块号的映射与发射处一致：multiX/multiY 同时为 0＝逐块处理全部小块；否则先末列（含角上那块，共 ncY 块）、
//     再末行（不含角上那块）
__global__ void adaptiveCellsPeakKernel(unsigned int* __restrict__ histCells, int permille, int* __restrict__ pk,
                                        int ncX, int ncY, int multiX, int multiY)
{
    __shared__ unsigned int sh[256];
    const int i = threadIdx.x;
    int tx = 0, ty = 0;                       // 本线程块负责的小块
    if (multiX == 0 && multiY == 0) {         // 全部小块（小块边长 > 16 个采样）
        tx = blockIdx.x % ncX;
        ty = blockIdx.x / ncX;
    } else if (multiX != 0 && (int)blockIdx.x < ncY) {
        tx = ncX - 1;                         // 末列（含角上那块）
        ty = (int)blockIdx.x;
    } else {
        tx = (int)blockIdx.x - (multiX != 0 ? ncY : 0);   // 末行（不含角上那块）
        ty = ncY - 1;
    }
    unsigned int* hist = histCells + ((size_t)ty * ncX + tx) * 256;
    sh[i] = hist[i];
    hist[i] = 0u;                             // 自清零（下一帧从 0 起）
    __syncthreads();                          // sh[] 就绪
    const int peak = atPeakOfBins(sh, i, permille);
    if (i == 0) pk[(size_t)ty * ncX + tx] = peak;
}

// ②"b 小块 T 核：每小块一个线程——8 邻域最大峰值（图边外没有的邻块不参与）→ 降阈值门 atCellLowers →
//     原始阈值（降：现役公式但线峰/w 用小块峰值，背景取大块 P50/P85 插值到小块块心；否则：大块 Tq 插值到小块块心）
//     → 各小块 EMA → 1/16 级整数 Tqc（二值化核逐像素读）；与 CPU 孪生 computeAdaptiveThresholdFieldHost 逐位同
__global__ void adaptiveCellsTKernel(const int* __restrict__ pk, const int* __restrict__ p50Tiles, const int* __restrict__ p85Tiles,
                                     const int* __restrict__ TqTiles, AtTileGrid tg, int cell, int ncX, int ncY,
                                     AdaptiveThresholdParams p, int crefI,
                                     float* __restrict__ emaCells, int* __restrict__ Tqc, int* __restrict__ use)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ncX * ncY) return;
    const int tx = idx % ncX, ty = idx / ncX;
    int nbMax = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        const int yy = ty + dy;
        if (yy < 0 || yy >= ncY) continue;
        for (int dx = -1; dx <= 1; ++dx) {
            const int xx = tx + dx;
            if (xx < 0 || xx >= ncX) continue;
            nbMax = max(nbMax, pk[yy * ncX + xx]);
        }
    }
    const int p50c = atCellCenterStat(p50Tiles, tg.perX, tg.nX, tg.nSx, tg.perY, tg.nY, tg.nSy, tg.stride, cell, ncX, ncY, tx, ty);
    const int p85c = atCellCenterStat(p85Tiles, tg.perX, tg.nX, tg.nSx, tg.perY, tg.nY, tg.nSy, tg.stride, cell, ncX, ncY, tx, ty);
    const int tc   = atCellCenterStat(TqTiles,  tg.perX, tg.nX, tg.nSx, tg.perY, tg.nY, tg.nSy, tg.stride, cell, ncX, ncY, tx, ty);
    const int pkv = pk[idx];
    const bool u = atCellLowers(pkv, p50c, nbMax, p);
    const int raw = u ? atTileThresholdQ(p50c, p85c, pkv, p, crefI) : tc;
    const float sm = atSmooth((float)raw * (1.f / 16.f), emaCells[idx], p);
    emaCells[idx] = sm;
    Tqc[idx] = atQuantize16(sm);
    use[idx] = u ? 1 : 0;
}

// ============================================================
// Kernel: Binary Erode / Dilate with shared memory
// circle=true 时按圆盘核（dy²+dx²≤KHALF²）；越界像素按「腐蚀补 255／膨胀补 0」填充（见下方 smem 装载的 IS_ERODE ? 255 : 0）
// ============================================================
template<int KHALF, bool IS_ERODE>
__global__ void binaryMorphKernel(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
    int width, int height, bool circle, bool skipBlank = false)
{
    constexpr int SW = BW + 2*KHALF, SH = BH + 2*KHALF;
    __shared__ uint8_t smem[SH][SW];
    __shared__ int anyFg_;              // 【方案一·P2b】step5 膨胀空白旗标
    int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = ty * BW + tx;

    for (int j = ty; j < SH; j += BH)
        for (int i = tx; i < SW; i += BW) {
            int gx = (int)blockIdx.x*BW + i - KHALF;   // (int)：blockIdx 是无符号，先转再减（越界为负由下一行判掉）——同第①步核的回绕教训
            int gy = (int)blockIdx.y*BH + j - KHALF;
            smem[j][i] = (gx >= 0 && gx < width && gy >= 0 && gy < height)
                         ? src[gy*width + gx] : (IS_ERODE ? 255 : 0);
        }
    if (tid == 0) anyFg_ = 0;
    __syncthreads();

    // ── 【方案一·P2b】step5 边缘膨胀空白跳过（2026-10-25）──
    //    膨胀窗口包含引理 L2：dilate(p)=255 ⇔ p 的 R 邻域（界外按 0）含
    //    前景 ⇒ 块+halo（整个 smem，OOB 已填 0）全零 ⇒ 输出全 0。
    //    决策栅栏后全块一致；后续逐点扫描无栅栏——早退分支安全。
    if (skipBlank) {
        const uint8_t* t = &smem[0][0];
        for (int i = tid; i < SW * SH; i += BW * BH)
            if (t[i] != 0) anyFg_ = 1;
        __syncthreads();
        if (anyFg_ == 0) {
            int x = blockIdx.x*BW + tx, y = blockIdx.y*BH + ty;
            if (x < width && y < height) dst[y*width+x] = 0;
            return;   // 全块一致返回：跳过逐点窗口扫描
        }
    }

    int x = blockIdx.x*BW + tx, y = blockIdx.y*BH + ty;
    if (x >= width || y >= height) return;

    constexpr int R2 = KHALF * KHALF;
    uint8_t result = IS_ERODE ? 255 : 0;
    for (int dy = -KHALF; dy <= KHALF; ++dy)
        for (int dx = -KHALF; dx <= KHALF; ++dx) {
            if (circle && dy*dy + dx*dx > R2) continue;
            uint8_t v = smem[ty+KHALF+dy][tx+KHALF+dx];
            if constexpr (IS_ERODE) { if (v == 0) { dst[y*width+x]=0; return; } }
            else                     { if (v != 0) { dst[y*width+x]=255; return; } }
        }
    dst[y*width+x] = result;
}

// ============================================================
// Kernel: Fused Dilate + Subtract（顶帽：从被减数里减去膨胀结果）
// dst = subtrahend − dilate(src)：被减数为 255 且膨胀结果为 0 处取 255；dst_dilated 可空，非空时输出 dilate(src)
// ============================================================
template<int KHALF>
__global__ void fusedDilateSubtractKernel(
    const uint8_t* __restrict__ src, const uint8_t* __restrict__ subtrahend,
    uint8_t* __restrict__ dst, uint8_t* __restrict__ dst_dilated,
    int width, int height, bool circle)
{
    constexpr int SW = BW+2*KHALF, SH = BH+2*KHALF;
    __shared__ uint8_t smem[SH][SW];
    int tx = threadIdx.x, ty = threadIdx.y;

    for (int j = ty; j < SH; j += BH)
        for (int i = tx; i < SW; i += BW) {
            int gx = (int)blockIdx.x*BW+i-KHALF, gy = (int)blockIdx.y*BH+j-KHALF;   // (int)：先转有符号再减（同第①步核的回绕教训）
            smem[j][i] = (gx>=0 && gx<width && gy>=0 && gy<height)
                         ? src[gy*width+gx] : 0;
        }
    __syncthreads();

    int x = blockIdx.x*BW+tx, y = blockIdx.y*BH+ty;
    if (x >= width || y >= height) return;

    constexpr int R2 = KHALF * KHALF;
    uint8_t dilated = 0;
    for (int dy = -KHALF; dy <= KHALF; ++dy)
        for (int dx = -KHALF; dx <= KHALF; ++dx) {
            if (circle && dy*dy + dx*dx > R2) continue;
            if (smem[ty+KHALF+dy][tx+KHALF+dx] != 0) { dilated=255; goto done; }
        }
    done:
    if (dst_dilated) dst_dilated[y*width+x] = dilated;
    dst[y*width+x] = (subtrahend[y*width+x]==255 && dilated==0) ? 255 : 0;
}

// ============================================================
// 【速度优化】2026-10-16 两遍法：行内「最近 0／最近非 0」预计算＋区间端点查询（261206 重写：原注释乱码不可逆，按代码重写）
//   Pass A（prevZeroRowKernel／prevOneRowKernel）：prevZero[x]＝该行 x 处及其左侧最近的 0 的位置（编码＝位置+1，0＝无）；
//                                               prevOne 同理取最近的非 0。64 位整字快速路径：整字全 0／全非 0 时直接批量写，否则逐字节
//   Pass B（diskErodePrevZeroKernel／fusedDilateSubPrevOneKernel）：逐 dy 只查区间右端点——
//           prevZero[yy][x+hw] > x−hw ⇔ 区间 [x−hw, x+hw] 内存在 0（腐蚀：置 0 并结束）
//           prevOne [yy][x+hw] > x−hw ⇔ 区间内存在非 0（膨胀：命中）；越界行不参与；复杂度 O(N·K²) → O(N·K)，不用共享内存
// ============================================================
__global__ void prevZeroRowKernel(
    const uint8_t* __restrict__ src, unsigned short* __restrict__ prevZero,
    int width, int height)
{
    int y = blockIdx.x * blockDim.x + threadIdx.x;
    if (y >= height) return;
    const uint8_t* row = src + (size_t)y * width;
    unsigned short* out = prevZero + (size_t)y * width;
    if ((width & 7) == 0
        && (reinterpret_cast<uintptr_t>(row) & 7) == 0) {
        const uint64_t* row64 = reinterpret_cast<const uint64_t*>(row);
        unsigned short last = 0;   // 编码：位置+1（0=无）
        int x = 0;
        for (int i = 0; i < width / 8; ++i) {
            const uint64_t v = row64[i];
            const uint64_t t = ((v & 0x7F7F7F7F7F7F7F7Full) + 0x7F7F7F7F7F7F7F7Full) | v;
            if (~(t) & 0x8080808080808080ull) {  // 整字内存在 0 字节 → 逐字节更新 last
                for (int k = 0; k < 8; ++k) {
                    if (((v >> (8 * k)) & 0xFFull) == 0) last = (unsigned short)(x + 1);
                    out[x] = last;
                    ++x;
                }
            } else {  // 整字全非 0：last 不变，直接批量写
                for (int k = 0; k < 8; ++k) out[x++] = last;
            }
        }
    } else {
        unsigned short last = 0;   // 编码：位置+1（0=无）
        for (int x = 0; x < width; ++x) {
            if (row[x] == 0) last = (unsigned short)(x + 1);
            out[x] = last;
        }
    }
}

// 【速度优化】同上，prevOne[x]＝该行 x 处及其左侧最近的非 0 的位置（编码＝位置+1，0＝无）
// 用途：区间 [a,b] 内存在非 0 ⇔ prevOne[b] > a（fusedDilateSubPrevOneKernel 的端点查询）
// 64 位整字快速路径：位技巧一次判断整字内是否存在非 0 字节（t 的各字节最高位＝该字节非 0）
__global__ void prevOneRowKernel(
    const uint8_t* __restrict__ src, unsigned short* __restrict__ prevOne,
    int width, int height)
{
    int y = blockIdx.x * blockDim.x + threadIdx.x;
    if (y >= height) return;
    const uint8_t* row = src + (size_t)y * width;
    unsigned short* out = prevOne + (size_t)y * width;
    if ((width & 7) == 0
        && (reinterpret_cast<uintptr_t>(row) & 7) == 0) {
        const uint64_t* row64 = reinterpret_cast<const uint64_t*>(row);
        unsigned short last = 0;   // 编码：位置+1（0=无）
        int x = 0;
        for (int i = 0; i < width / 8; ++i) {
            const uint64_t v = row64[i];
            const uint64_t t = ((v & 0x7F7F7F7F7F7F7F7Full) + 0x7F7F7F7F7F7F7F7Full) | v;
            if (t & 0x8080808080808080ull) {  // 整字内存在非 0 字节 → 逐字节更新 last
                for (int k = 0; k < 8; ++k) {
                    if (((v >> (8 * k)) & 0xFFull) != 0) last = (unsigned short)(x + 1);
                    out[x] = last;
                    ++x;
                }
            } else {  // 整字全 0：last 不变，直接批量写
                for (int k = 0; k < 8; ++k) out[x++] = last;
            }
        }
    } else {
        unsigned short last = 0;   // 编码：位置+1（0=无）
        for (int x = 0; x < width; ++x) {
            if (row[x] != 0) last = (unsigned short)(x + 1);
            out[x] = last;
        }
    }
}

// 【速度优化】基于 prevOne 的融合「膨胀＋减法」：替代 fusedDilateSubtractKernel 的共享内存逐邻域扫描——
//   对每个 dy 只查区间 [x−hw, x+hw] 右端点的 prevOne（区间内是否存在非 0＝OR），命中即停；输出与 fusedDilateSubtractKernel 同
template<int KHALF>
__global__ void fusedDilateSubPrevOneKernel(
    const unsigned short* __restrict__ prevOne,
    const uint8_t* __restrict__ subtrahend,
    uint8_t* __restrict__ dst, uint8_t* __restrict__ dst_dilated,
    int width, int height, bool circle)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    constexpr int R2 = KHALF * KHALF;
    uint8_t dilated = 0;
    for (int dy = -KHALF; dy <= KHALF && dilated == 0; ++dy) {
        const int yy = y + dy;
        if (yy < 0 || yy >= height) continue;  // 越界行不参与（界外不提供非 0）
        int hw = circle ? (int)sqrtf((float)(R2 - dy * dy)) : KHALF;
        int a = x - hw, b = x + hw;
        if (a < 0) a = 0;
        if (b > width - 1) b = width - 1;
        if (a > b) continue;
        if ((int)prevOne[(size_t)yy * width + b] > a) dilated = 255;
    }
    if (dst_dilated) dst_dilated[(size_t)y * width + x] = dilated;
    dst[(size_t)y * width + x] =
        (subtrahend[(size_t)y * width + x] == 255 && dilated == 0) ? 255 : 0;
}

template<int KHALF>
__global__ void diskErodePrevZeroKernel(
    const unsigned short* __restrict__ prevZero, uint8_t* __restrict__ dst,
    int width, int height, bool circle)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    constexpr int R2 = KHALF * KHALF;
    for (int dy = -KHALF; dy <= KHALF; ++dy) {
        const int yy = y + dy;
        if (yy < 0 || yy >= height) continue;  // 越界行不参与（界外不当作 0，不因出界腐蚀掉边缘）
        int hw = circle ? (int)sqrtf((float)(R2 - dy * dy)) : KHALF;
        int a = x - hw, b = x + hw;
        if (a < 0) a = 0;
        if (b > width - 1) b = width - 1;
        if (a > b) continue;
        if ((int)prevZero[(size_t)yy * width + b] > a) {  // 区间 [a,b] 内存在 0（最近 0 的位置 ≥ a）→ 腐蚀输出 0
            dst[(size_t)y * width + x] = 0;
            return;
        }
    }
    dst[(size_t)y * width + x] = 255;
}

// ============================================================
// 【速度优化·二轮】块内融合形态学：tile＋光晕载入共享内存 → 块内建行前缀
// （最近目标位置+1，0=无）→ 输出像素 O(R) 查表。一次全局读＋一次写；
// 无独立建表核、无全局前缀表流量。语义与逐点窗口扫描逐位一致：
// 界外填充（erode=255/dilate=0）、圆盘 dx²+dy²≤R²（hw=⌊√(R²-dy²)⌋）。
// ============================================================
template<int R, bool IS_ERODE, int TW = 64, int TH = 16>
__global__ void blockMorphKernel(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
    int width, int height, bool circle, bool skipBlank = false,
    bool innerFirst = false)
{
    constexpr int SW = TW + 2 * R, SH = TH + 2 * R;
    __shared__ uint8_t tile[SH][SW];
    __shared__ unsigned short pfx[SH][SW];
    __shared__ int hwTab[2 * R + 1];   // 圆盘半宽表（每块一次，替每像素 sqrtf）
    __shared__ int anyFg_;             // 【方案一·P1】块空白旗标（K2 跳过用）
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = ty * TW + tx;
    // 0) 半宽表：hw[dy+R]=⌊√(R²−dy²)⌋（circle）/ R（方核）
    if (tid < 2 * R + 1) {
        const int dy = tid - R;
        hwTab[tid] = circle ? (int)sqrtf((float)(R * R - dy * dy)) : R;
    }
    if (skipBlank && IS_ERODE && innerFirst) {
        // ── 【方案一·P1+】两段式载入（2026-10-25）：先载内域（1:1）判空，命中 ──
        //    （全零）直接短路返回，免 halo 环载入（R19 环面积＝内域 4.4×/整片 5.4×）；
        //    未命中再补环带（一道额外栅栏）。判据＝腐蚀中心引理（同 P1，无需 halo）；
        //    内域 OOB 槽按 erode=255 填充（供未命中路径后续形态学消费），判空只认在图像素。
        {
            const int gx = blockIdx.x * TW + tx, gy = blockIdx.y * TH + ty;
            tile[ty + R][tx + R] = (gx < width && gy < height)
                                       ? src[(size_t)gy * width + gx]
                                       : (IS_ERODE ? 255 : 0);
        }
        if (tid == 0) anyFg_ = 0;
        __syncthreads();
        {
            const int gx0 = blockIdx.x * TW + tx, gy0 = blockIdx.y * TH + ty;
            if (gx0 < width && gy0 < height && tile[ty + R][tx + R] != 0) anyFg_ = 1;
        }
        __syncthreads();
        if (anyFg_ == 0) {
            const int gx0 = blockIdx.x * TW + tx, gy0 = blockIdx.y * TH + ty;
            if (gx0 < width && gy0 < height) dst[(size_t)gy0 * width + gx0] = 0;
            return;   // 全块一致返回：跳过环载入＋前缀＋查表
        }
        // 1b) 补 halo 环带（全 tile 除内域外格子；OOB 填充同整片规则）
        for (int idx = tid; idx < SW * SH; idx += TW * TH) {
            const int j = idx / SW, i = idx % SW;
            if (j >= R && j < SH - R && i >= R && i < SW - R) continue;   // 内域已载
            const int gx = (int)blockIdx.x * TW + i - R;
            const int gy = (int)blockIdx.y * TH + j - R;
            tile[j][i] = (gx >= 0 && gx < width && gy >= 0 && gy < height)
                             ? src[(size_t)gy * width + gx]
                             : (IS_ERODE ? 255 : 0);
        }
        __syncthreads();
    } else {
    // 1) 载入 tile（界外：erode=255 / dilate=0）
    for (int j = ty; j < SH; j += TH)
        for (int i = tx; i < SW; i += TW) {
            const int gx = (int)blockIdx.x * TW + i - R;
            const int gy = (int)blockIdx.y * TH + j - R;
            tile[j][i] = (gx >= 0 && gx < width && gy >= 0 && gy < height)
                             ? src[(size_t)gy * width + gx]
                             : (IS_ERODE ? 255 : 0);
        }
    if (tid == 0) anyFg_ = 0;
    __syncthreads();
    // ── 【方案一·P1】K2 空白跳过（2026-10-24 侦察实测空白率 97.5%）──
    //    判据：块内域（64×16）src 全零 ⇒ 输出全零——腐蚀中心引理：输出 255 需
    //    窗口内全部非零（含中心像素自身），与邻域无关，无需 halo。
    //    决策在栅栏后全块一致（部分线程不得先 return——CUDA 同步纪律）。
    if (skipBlank && IS_ERODE) {
        const int gx0 = blockIdx.x * TW + tx, gy0 = blockIdx.y * TH + ty;
        if (gx0 < width && gy0 < height && tile[ty + R][tx + R] != 0) anyFg_ = 1;
        __syncthreads();
        if (anyFg_ == 0) {
            if (gx0 < width && gy0 < height) dst[(size_t)gy0 * width + gx0] = 0;
            return;   // 全块一致返回：跳过前缀与查表（重活）
        }
    }
    }
    // 2) 行前缀——SWAR 向量化（4 字节/步，无目标组批量写同一 last，有目标回退逐字节）
    if (tid < SH) {
        unsigned short last = 0;
        const int aligned_end = SW & ~3;
        if (IS_ERODE) {
            for (int i = 0; i < aligned_end; i += 4) {
                const uint32_t v = (uint32_t)tile[tid][i]
                                 | ((uint32_t)tile[tid][i+1] << 8)
                                 | ((uint32_t)tile[tid][i+2] << 16)
                                 | ((uint32_t)tile[tid][i+3] << 24);
                if ((v - 0x01010101u) & ~v & 0x80808080u) {
                    for (int k = 0; k < 4; ++k) {
                        if (tile[tid][i+k] == 0) last = (unsigned short)(i + k + 1);
                        pfx[tid][i+k] = last;
                    }
                } else {
                    pfx[tid][i] = last; pfx[tid][i+1] = last;
                    pfx[tid][i+2] = last; pfx[tid][i+3] = last;
                }
            }
            for (int i = aligned_end; i < SW; ++i) {
                if (tile[tid][i] == 0) last = (unsigned short)(i + 1);
                pfx[tid][i] = last;
            }
        } else {
            for (int i = 0; i < aligned_end; i += 4) {
                const uint32_t v = (uint32_t)tile[tid][i]
                                 | ((uint32_t)tile[tid][i+1] << 8)
                                 | ((uint32_t)tile[tid][i+2] << 16)
                                 | ((uint32_t)tile[tid][i+3] << 24);
                if (v != 0) {
                    for (int k = 0; k < 4; ++k) {
                        if (tile[tid][i+k] != 0) last = (unsigned short)(i + k + 1);
                        pfx[tid][i+k] = last;
                    }
                } else {
                    pfx[tid][i] = last; pfx[tid][i+1] = last;
                    pfx[tid][i+2] = last; pfx[tid][i+3] = last;
                }
            }
            for (int i = aligned_end; i < SW; ++i) {
                if (tile[tid][i] != 0) last = (unsigned short)(i + 1);
                pfx[tid][i] = last;
            }
        }
    }
    __syncthreads();
    // 3) 输出：erode＝段内无 0 → 255；dilate＝段内有 1 → 255
    const int x = blockIdx.x * TW + tx, y = blockIdx.y * TH + ty;
    if (x >= width || y >= height) return;
    uint8_t out = IS_ERODE ? 255 : 0;
    for (int dy = -R; dy <= R; ++dy) {
        const int hw = hwTab[dy + R];
        int a = tx + R - hw, b = tx + R + hw;   // tile 内列
        if (a < 0) a = 0;
        if (b > SW - 1) b = SW - 1;
        if (a > b) continue;
        const int pv = pfx[ty + R + dy][b];
        if (pv > a) { out = IS_ERODE ? 0 : 255; break; }
    }
    dst[(size_t)y * width + x] = out;
}

// 块内融合「膨胀＋减法」——【速度优化·四轮·修正版】
// 块级一致跳过：整块被减数全非 255 且不需 dilated → 全块统一跳过 tile＋前缀＋膨胀
// （决策在 __syncthreads 后对所有线程一致——无部分返回的同步未定义行为）
// s4 场景 survivor 背景 95%+，大量块命中 → s4b 从 0.77ms → ~0.1ms
template<int R, int TW = 64, int TH = 16>
__global__ void blockDilateSubKernel(
    const uint8_t* __restrict__ src,
    const uint8_t* __restrict__ subtrahend,
    uint8_t* __restrict__ dst, uint8_t* __restrict__ dst_dilated,
    int width, int height, bool circle, bool skipBlank = false)
{
    constexpr int SW = TW + 2 * R, SH = TH + 2 * R;
    __shared__ uint8_t tile[SH][SW];
    __shared__ unsigned short pfx[SH][SW];
    __shared__ int hwTab[2 * R + 1];
    __shared__ int anySub255;
    __shared__ int anySrcFg;             // 【方案一·P2】K3 膨胀源空白旗标
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = ty * TW + tx;
    const int x0 = blockIdx.x * TW, y0 = blockIdx.y * TH;

    // —— 块级被减数检查（两步同步保证一致）——
    if (tid == 0) { anySub255 = 0; anySrcFg = 0; }
    __syncthreads();
    {
        const int x = x0 + tx, y = y0 + ty;
        if (x < width && y < height && subtrahend[(size_t)y * width + x] == 255)
            anySub255 = 1;
    }
    __syncthreads();
    if (!anySub255 && dst_dilated == nullptr) {
        // 全块被减数全 0 → 输出全 0（决策一致——整块安全返回，不再触同步）
        const int x = x0 + tx, y = y0 + ty;
        if (x < width && y < height) dst[(size_t)y * width + x] = 0;
        return;
    }

    // —— 常规路径（全块到达）——
    if (tid < 2 * R + 1) {
        const int dy = tid - R;
        hwTab[tid] = circle ? (int)sqrtf((float)(R * R - dy * dy)) : R;
    }
    for (int j = ty; j < SH; j += TH)
        for (int i = tx; i < SW; i += TW) {
            const int gx = x0 + i - R;
            const int gy = y0 + j - R;
            tile[j][i] = (gx >= 0 && gx < width && gy >= 0 && gy < height)
                             ? src[(size_t)gy * width + gx] : 0;
        }
    __syncthreads();
    // ── 【方案一·P2】K3 空白跳过（2026-10-24 侦察 m3a：64×16+halo7 空白率 97.4%）──
    //    判据（膨胀窗口包含引理 L2）：dilate(p)=255 ⇔ p 的 R 邻域（界外按 0）含
    //    前景 ⇒ 块+halo（整个共享 tile）全零 ⇒ 输出全 0——扫描必须含 halo。
    //    双输出红线（step3 双消费）：d_survivor 全 0 必写＋d_laserRaw 按
    //    anySub255 分支拷贝写（L3：dilated≡0 ⇒ dst≡sub，sub 为纯二值）。
    //    决策在栅栏后全块一致；skipBlank 为 uniform 内核参数，分支内栅栏合法。
    if (skipBlank) {
        const uint8_t* t = &tile[0][0];
        for (int i = tid; i < SW * SH; i += TW * TH)
            if (t[i] != 0) anySrcFg = 1;
        __syncthreads();
        if (anySrcFg == 0) {
            const int x = x0 + tx, y = y0 + ty;
            if (x < width && y < height) {
                // 双输出①：survivor 全 0。判空（261206）：这条分支只在 skipBlank=true 时走到，而本函数在 dst_dilated 为空时
                //   在这里是非法写（未定义行为）。现役调用点都不满足「skipBlank=true＋空指针」——第④步（markerKillSize 37/39）
                //   传的是空指针但走 skipBlank=false，第③步 skipBlank 可开但传的是非空缓冲；测试程序按「半径 19、skipBlank=true、
                //   空指针」构造才复现：本机多数情况静默、地址偏 1 即报非法访存，compute-sanitizer 单帧报约 16.7 万次非法写
                if (dst_dilated) dst_dilated[(size_t)y * width + x] = 0;
                dst[(size_t)y * width + x] =
                    (anySub255 && subtrahend[(size_t)y * width + x] == 255)
                        ? 255 : 0;                        // 双输出②：laserRaw 拷贝写
            }
            return;   // 全块一致返回：跳过前缀与 O(R) 查表（重活）
        }
    }
    if (tid < SH) {
        unsigned short last = 0;
        const int aligned_end = SW & ~3;
        for (int i = 0; i < aligned_end; i += 4) {
            const uint32_t v = (uint32_t)tile[tid][i]
                             | ((uint32_t)tile[tid][i+1] << 8)
                             | ((uint32_t)tile[tid][i+2] << 16)
                             | ((uint32_t)tile[tid][i+3] << 24);
            if (v != 0) {
                for (int k = 0; k < 4; ++k) {
                    if (tile[tid][i+k] != 0) last = (unsigned short)(i + k + 1);
                    pfx[tid][i+k] = last;
                }
            } else {
                pfx[tid][i] = last; pfx[tid][i+1] = last;
                pfx[tid][i+2] = last; pfx[tid][i+3] = last;
            }
        }
        for (int i = aligned_end; i < SW; ++i) {
            if (tile[tid][i] != 0) last = (unsigned short)(i + 1);
            pfx[tid][i] = last;
        }
    }
    __syncthreads();
    const int x = x0 + tx, y = y0 + ty;
    if (x >= width || y >= height) return;
    uint8_t dilated = 0;
    for (int dy = -R; dy <= R && dilated == 0; ++dy) {
        const int hw = hwTab[dy + R];
        int a = tx + R - hw, b = tx + R + hw;
        if (a < 0) a = 0;
        if (b > SW - 1) b = SW - 1;
        if (a > b) continue;
        if (pfx[ty + R + dy][b] > a) dilated = 255;
    }
    if (dst_dilated) dst_dilated[(size_t)y * width + x] = dilated;
    dst[(size_t)y * width + x] =
        (subtrahend[(size_t)y * width + x] == 255 && dilated == 0) ? 255 : 0;
}

// —— 块内融合核发射器（kh 覆盖当前产线配置；其他尺寸回退旧路径兜底）——
static void launchErode(const uint8_t* s, uint8_t* d, int w, int h, int ks,
                        bool circle, cudaStream_t st);
static void launchDilate(const uint8_t* s, uint8_t* d, int w, int h, int ks,
                         bool circle, cudaStream_t st);
static void launchFusedDilateSub(const uint8_t* s, const uint8_t* sub,
                                 uint8_t* dst, uint8_t* dstDil,
                                 int w, int h, int ks, bool circle, cudaStream_t st);
static void launchBlockMorphDispatch(const uint8_t* s, uint8_t* d, int w, int h,
                                     int ks, bool circle, bool erode, cudaStream_t st) {
    const int kh = (ks - 1) / 2;
    // 膨胀全走旧逐点（小半径稀疏图早退优——块内核前缀扫描开销反超）
    if (!erode || kh < 6) {
        if (erode) launchErode(s, d, w, h, ks, circle, st);
        else launchDilate(s, d, w, h, ks, circle, st);
        return;
    }
    dim3 b(64, 16);
    dim3 g((w + 63) / 64, (h + 15) / 16);
    // 【方案一·P1】K2（kh=19）空白跳过：默认开；JMW_SEPSKIP=0 关（对照臂/回退）。
    //    侦察口径：survivor 64×16 块空白率 97.5%（blank_rates.csv）。kh=6（K1）
    //    64×16 空白率仅 29.7% 不过门槛——不启用。static 读 env：图捕获参数一致。
    static const bool k2SkipOn = [] {
        const char* e = getenv("JMW_SEPSKIP");
        return !(e != nullptr && e[0] == '0');
    }();
    // 【方案一·P1+】K2 两段式载入（内域先载判空、命中免 halo 环载入）：默认开；
    //    JMW_SEPSKIP_P1P=0 回退整片载入（隔离对照臂）。static 读 env：图捕获一致。
    static const bool p1pOn = [] {
        const char* p = getenv("JMW_SEPSKIP_P1P");
        if (p != nullptr && p[0] == '0') return false;
        const char* ga = getenv("JMW_SEPSKIP");
        return !(ga != nullptr && ga[0] == '0');
    }();
    // ⚠ 改 markerKillSize / laserKillSize 时必须同步下面两个发射器的 case——块核是按半径模板实例化的：
    //   261206 发现：产线 markerKillSize 由 39 换成 37 后，腐蚀半径 18、还原膨胀半径 19 都对不上原有的块核分支
    //   （只有 6/19 与 7/20），第④步两半全部回落逐像素暴力核，整步 1.97 ms/图（占分离算子约八成耗时）。
    switch (kh) {
        case 6:  blockMorphKernel<6, true><<<g,b,0,st>>>(s,d,w,h,circle,false,false); return;
        case 18: blockMorphKernel<18,true><<<g,b,0,st>>>(s,d,w,h,circle,k2SkipOn,p1pOn); return;   // markerKillSize=37（261206 补；与暴力核逐像素同，0.28→0.03 ms）
        case 19: blockMorphKernel<19,true><<<g,b,0,st>>>(s,d,w,h,circle,k2SkipOn,p1pOn); return;
        default: break;
    }
    launchErode(s, d, w, h, ks, circle, st);
}

static void launchBlockDilateSubDispatch(const uint8_t* s, const uint8_t* sub,
                                         uint8_t* dst, uint8_t* dstDil,
                                         int w, int h, int ks, bool circle,
                                         cudaStream_t st) {
    const int kh = (ks - 1) / 2;
    if (kh < 6) {   // 小半径保留原路径（早退/小窗本来快）
        launchFusedDilateSub(s, sub, dst, dstDil, w, h, ks, circle, st);
        return;
    }
    dim3 b(64, 16);
    dim3 g((w + 63) / 64, (h + 15) / 16);
    // 【方案一·P2】K3（kh=7）膨胀源空白跳过：默认开；JMW_SEPSKIP_K3=0 单独关
    // （隔离对照臂），JMW_SEPSKIP=0 全局关。侦察口径：temp3a 块+halo7 空白率
    // 97.4%（blank_rates.csv）。kh=19/20（step4：markerKillSize 37/39 的还原核）不启用——已有 anySub255 停写跳过
    // （dst_dilated==nullptr 场景）覆盖其空白。static 读 env：图捕获参数一致
    // （改 env 须重启进程）。
    // ⚠ 改 markerKillSize / laserKillSize 时必须同步下面的 case（块核按半径模板实例化）——同 launchBlockMorphDispatch 的提示：
    //   还原膨胀核尺寸＝kill 尺寸＋2，半径＝(killSize＋1)/2；对不上 case 时回落逐像素核（结果相同、慢约 50 倍）
    static const bool k3SkipOn = [] {
        const char* k3 = getenv("JMW_SEPSKIP_K3");
        if (k3 != nullptr && k3[0] == '0') return false;
        const char* ga = getenv("JMW_SEPSKIP");
        return !(ga != nullptr && ga[0] == '0');
    }();
    switch (kh) {
        case 7:  blockDilateSubKernel<7><<<g,b,0,st>>>(s,sub,dst,dstDil,w,h,circle,k3SkipOn); return;
        case 19: blockDilateSubKernel<19><<<g,b,0,st>>>(s,sub,dst,dstDil,w,h,circle,false); return;  // markerKillSize=37→还原核 39（261206 补；与暴力核逐像素同，1.69→0.03 ms）
        case 20: blockDilateSubKernel<20><<<g,b,0,st>>>(s,sub,dst,dstDil,w,h,circle,false); return;
        default: break;
    }
    launchFusedDilateSub(s, sub, dst, dstDil, w, h, ks, circle, st);
}

static dim3 gridSz(int w, int h) { return dim3((w+BW-1)/BW, (h+BH-1)/BH); }

// 【速度优化】两遍法腐蚀快速路径：prevZeroRowKernel 行内「最近 0」预计算（uint16，w*h）→ diskErodePrevZeroKernel（核半径 8..31）；261206：全文件检索无调用，保留备查
static void launchErodeFast(const uint8_t* s, uint8_t* d, int w, int h, int kh,
                            bool circle, cudaStream_t st, unsigned short* prevZeroBuf) {
    {
        int threads = 128;
        int blocks = (h + threads - 1) / threads;
        prevZeroRowKernel<<<blocks, threads, 0, st>>>(s, prevZeroBuf, w, h);
    }
    dim3 b(16, 16);
    dim3 g((w + 15) / 16, (h + 15) / 16);
    switch (kh) {
        case 8:  diskErodePrevZeroKernel<8><<<g,b,0,st>>>(prevZeroBuf,d,w,h,circle);break;
        case 9:  diskErodePrevZeroKernel<9><<<g,b,0,st>>>(prevZeroBuf,d,w,h,circle);break;
        case 10: diskErodePrevZeroKernel<10><<<g,b,0,st>>>(prevZeroBuf,d,w,h,circle);break;
        case 11: diskErodePrevZeroKernel<11><<<g,b,0,st>>>(prevZeroBuf,d,w,h,circle);break;
        case 12: diskErodePrevZeroKernel<12><<<g,b,0,st>>>(prevZeroBuf,d,w,h,circle);break;
        case 13: diskErodePrevZeroKernel<13><<<g,b,0,st>>>(prevZeroBuf,d,w,h,circle);break;
        case 14: diskErodePrevZeroKernel<14><<<g,b,0,st>>>(prevZeroBuf,d,w,h,circle);break;
        case 15: diskErodePrevZeroKernel<15><<<g,b,0,st>>>(prevZeroBuf,d,w,h,circle);break;
        case 16: diskErodePrevZeroKernel<16><<<g,b,0,st>>>(prevZeroBuf,d,w,h,circle);break;
        case 17: diskErodePrevZeroKernel<17><<<g,b,0,st>>>(prevZeroBuf,d,w,h,circle);break;
        case 18: diskErodePrevZeroKernel<18><<<g,b,0,st>>>(prevZeroBuf,d,w,h,circle);break;
        case 19: diskErodePrevZeroKernel<19><<<g,b,0,st>>>(prevZeroBuf,d,w,h,circle);break;
        case 20: diskErodePrevZeroKernel<20><<<g,b,0,st>>>(prevZeroBuf,d,w,h,circle);break;
        case 21: diskErodePrevZeroKernel<21><<<g,b,0,st>>>(prevZeroBuf,d,w,h,circle);break;
        case 22: diskErodePrevZeroKernel<22><<<g,b,0,st>>>(prevZeroBuf,d,w,h,circle);break;
        case 23: diskErodePrevZeroKernel<23><<<g,b,0,st>>>(prevZeroBuf,d,w,h,circle);break;
        case 24: diskErodePrevZeroKernel<24><<<g,b,0,st>>>(prevZeroBuf,d,w,h,circle);break;
        case 25: diskErodePrevZeroKernel<25><<<g,b,0,st>>>(prevZeroBuf,d,w,h,circle);break;
        case 26: diskErodePrevZeroKernel<26><<<g,b,0,st>>>(prevZeroBuf,d,w,h,circle);break;
        case 27: diskErodePrevZeroKernel<27><<<g,b,0,st>>>(prevZeroBuf,d,w,h,circle);break;
        case 28: diskErodePrevZeroKernel<28><<<g,b,0,st>>>(prevZeroBuf,d,w,h,circle);break;
        case 29: diskErodePrevZeroKernel<29><<<g,b,0,st>>>(prevZeroBuf,d,w,h,circle);break;
        case 30: diskErodePrevZeroKernel<30><<<g,b,0,st>>>(prevZeroBuf,d,w,h,circle);break;
        case 31: diskErodePrevZeroKernel<31><<<g,b,0,st>>>(prevZeroBuf,d,w,h,circle);break;
        default: throw std::runtime_error("Bad erode khalf (fast path max 31)");
    }
}

static void launchErode(const uint8_t* s, uint8_t* d, int w, int h, int ks, bool circle, cudaStream_t st) {
    int kh=(ks-1)/2; dim3 b(BW,BH), g=gridSz(w,h);
    switch(kh){        case 1: binaryMorphKernel<1,true><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 2: binaryMorphKernel<2,true><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 3: binaryMorphKernel<3,true><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 4: binaryMorphKernel<4,true><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 5: binaryMorphKernel<5,true><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 6: binaryMorphKernel<6,true><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 7: binaryMorphKernel<7,true><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 8: binaryMorphKernel<8,true><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 9: binaryMorphKernel<9,true><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 10: binaryMorphKernel<10,true><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 11: binaryMorphKernel<11,true><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 12: binaryMorphKernel<12,true><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 13: binaryMorphKernel<13,true><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 14: binaryMorphKernel<14,true><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 15: binaryMorphKernel<15,true><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 16: binaryMorphKernel<16,true><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 17: binaryMorphKernel<17,true><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 18: binaryMorphKernel<18,true><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 19: binaryMorphKernel<19,true><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 20: binaryMorphKernel<20,true><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 21: binaryMorphKernel<21,true><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 22: binaryMorphKernel<22,true><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 23: binaryMorphKernel<23,true><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 24: binaryMorphKernel<24,true><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 25: binaryMorphKernel<25,true><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 26: binaryMorphKernel<26,true><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 27: binaryMorphKernel<27,true><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 28: binaryMorphKernel<28,true><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 29: binaryMorphKernel<29,true><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 30: binaryMorphKernel<30,true><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 31: binaryMorphKernel<31,true><<<g,b,0,st>>>(s,d,w,h,circle);break;
        default: throw std::runtime_error("Bad erode khalf (max 31 = kernel 63)");
    }
}
static void launchDilate(const uint8_t* s, uint8_t* d, int w, int h, int ks, bool circle, cudaStream_t st) {
    int kh=(ks-1)/2; dim3 b(BW,BH), g=gridSz(w,h);
    // 【方案一·P2b】step5 边缘膨胀（kh=3/4，本算子唯一 dilate 调用族）空白跳过：
    //    默认开；JMW_SEPSKIP5=0 单独关（隔离对照臂），JMW_SEPSKIP=0 全局关。
    //    判据＝膨胀窗口包含引理 L2（块+halo 全零 ⇒ 输出全 0，OOB 填 0 不点亮）。
    //    static 读 env：图捕获参数一致（改 env 须重启进程）。
    static const bool s5SkipOn = [] {
        const char* s5 = getenv("JMW_SEPSKIP5");
        if (s5 != nullptr && s5[0] == '0') return false;
        const char* ga = getenv("JMW_SEPSKIP");
        return !(ga != nullptr && ga[0] == '0');
    }();
    switch(kh){
        case 1: binaryMorphKernel<1,false><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 2: binaryMorphKernel<2,false><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 3: binaryMorphKernel<3,false><<<g,b,0,st>>>(s,d,w,h,circle,s5SkipOn);break;
        case 4: binaryMorphKernel<4,false><<<g,b,0,st>>>(s,d,w,h,circle,s5SkipOn);break;
        case 5: binaryMorphKernel<5,false><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 6: binaryMorphKernel<6,false><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 7: binaryMorphKernel<7,false><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 8: binaryMorphKernel<8,false><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 9: binaryMorphKernel<9,false><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 10: binaryMorphKernel<10,false><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 11: binaryMorphKernel<11,false><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 12: binaryMorphKernel<12,false><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 13: binaryMorphKernel<13,false><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 14: binaryMorphKernel<14,false><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 15: binaryMorphKernel<15,false><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 16: binaryMorphKernel<16,false><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 17: binaryMorphKernel<17,false><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 18: binaryMorphKernel<18,false><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 19: binaryMorphKernel<19,false><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 20: binaryMorphKernel<20,false><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 21: binaryMorphKernel<21,false><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 22: binaryMorphKernel<22,false><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 23: binaryMorphKernel<23,false><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 24: binaryMorphKernel<24,false><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 25: binaryMorphKernel<25,false><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 26: binaryMorphKernel<26,false><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 27: binaryMorphKernel<27,false><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 28: binaryMorphKernel<28,false><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 29: binaryMorphKernel<29,false><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 30: binaryMorphKernel<30,false><<<g,b,0,st>>>(s,d,w,h,circle);break;
        case 31: binaryMorphKernel<31,false><<<g,b,0,st>>>(s,d,w,h,circle);break;
        default: throw std::runtime_error("Bad dilate khalf (max 31 = kernel 63)");
    }
}
static void launchFusedDilateSub(const uint8_t* s, const uint8_t* sub,
                                 uint8_t* d, uint8_t* dd, int w, int h, int ks,
                                 bool circle, cudaStream_t st) {
    int kh=(ks-1)/2; dim3 b(BW,BH), g=gridSz(w,h);
    switch(kh){
        case 1: fusedDilateSubtractKernel<1><<<g,b,0,st>>>(s,sub,d,dd,w,h,circle);break;
        case 2: fusedDilateSubtractKernel<2><<<g,b,0,st>>>(s,sub,d,dd,w,h,circle);break;
        case 3: fusedDilateSubtractKernel<3><<<g,b,0,st>>>(s,sub,d,dd,w,h,circle);break;
        case 4: fusedDilateSubtractKernel<4><<<g,b,0,st>>>(s,sub,d,dd,w,h,circle);break;
        case 5: fusedDilateSubtractKernel<5><<<g,b,0,st>>>(s,sub,d,dd,w,h,circle);break;
        case 6: fusedDilateSubtractKernel<6><<<g,b,0,st>>>(s,sub,d,dd,w,h,circle);break;
        case 7: fusedDilateSubtractKernel<7><<<g,b,0,st>>>(s,sub,d,dd,w,h,circle);break;
        case 8: fusedDilateSubtractKernel<8><<<g,b,0,st>>>(s,sub,d,dd,w,h,circle);break;
        case 9: fusedDilateSubtractKernel<9><<<g,b,0,st>>>(s,sub,d,dd,w,h,circle);break;
        case 10: fusedDilateSubtractKernel<10><<<g,b,0,st>>>(s,sub,d,dd,w,h,circle);break;
        case 11: fusedDilateSubtractKernel<11><<<g,b,0,st>>>(s,sub,d,dd,w,h,circle);break;
        case 12: fusedDilateSubtractKernel<12><<<g,b,0,st>>>(s,sub,d,dd,w,h,circle);break;
        case 13: fusedDilateSubtractKernel<13><<<g,b,0,st>>>(s,sub,d,dd,w,h,circle);break;
        case 14: fusedDilateSubtractKernel<14><<<g,b,0,st>>>(s,sub,d,dd,w,h,circle);break;
        case 15: fusedDilateSubtractKernel<15><<<g,b,0,st>>>(s,sub,d,dd,w,h,circle);break;
        case 16: fusedDilateSubtractKernel<16><<<g,b,0,st>>>(s,sub,d,dd,w,h,circle);break;
        case 17: fusedDilateSubtractKernel<17><<<g,b,0,st>>>(s,sub,d,dd,w,h,circle);break;
        case 18: fusedDilateSubtractKernel<18><<<g,b,0,st>>>(s,sub,d,dd,w,h,circle);break;
        case 19: fusedDilateSubtractKernel<19><<<g,b,0,st>>>(s,sub,d,dd,w,h,circle);break;
        case 20: fusedDilateSubtractKernel<20><<<g,b,0,st>>>(s,sub,d,dd,w,h,circle);break;
        case 21: fusedDilateSubtractKernel<21><<<g,b,0,st>>>(s,sub,d,dd,w,h,circle);break;
        case 22: fusedDilateSubtractKernel<22><<<g,b,0,st>>>(s,sub,d,dd,w,h,circle);break;
        case 23: fusedDilateSubtractKernel<23><<<g,b,0,st>>>(s,sub,d,dd,w,h,circle);break;
        case 24: fusedDilateSubtractKernel<24><<<g,b,0,st>>>(s,sub,d,dd,w,h,circle);break;
        case 25: fusedDilateSubtractKernel<25><<<g,b,0,st>>>(s,sub,d,dd,w,h,circle);break;
        case 26: fusedDilateSubtractKernel<26><<<g,b,0,st>>>(s,sub,d,dd,w,h,circle);break;
        case 27: fusedDilateSubtractKernel<27><<<g,b,0,st>>>(s,sub,d,dd,w,h,circle);break;
        case 28: fusedDilateSubtractKernel<28><<<g,b,0,st>>>(s,sub,d,dd,w,h,circle);break;
        case 29: fusedDilateSubtractKernel<29><<<g,b,0,st>>>(s,sub,d,dd,w,h,circle);break;
        case 30: fusedDilateSubtractKernel<30><<<g,b,0,st>>>(s,sub,d,dd,w,h,circle);break;
        case 31: fusedDilateSubtractKernel<31><<<g,b,0,st>>>(s,sub,d,dd,w,h,circle);break;
        default: throw std::runtime_error("Bad fused sub khalf (max 31 = kernel 63)");
    }
}

// 【速度优化】基于 prevOne 的 fused dilate-sub 快速路径：核半径 6..31 走两遍法（行预计算 uint16，w*h），其余回退 fusedDilateSub；261206：全文件检索无调用，保留备查
static void launchFusedDilateSubFast(const uint8_t* s, const uint8_t* sub,
                                     uint8_t* dst, uint8_t* dstDil,
                                     int w, int h, int ks, bool circle,
                                     cudaStream_t st, unsigned short* prevOneBuf) {
    const int kh = (ks - 1) / 2;
    if (kh < 6 || kh > 31) {
        launchFusedDilateSub(s, sub, dst, dstDil, w, h, ks, circle, st);
        return;
    }
    {
        int threads = 128;
        int blocks = (h + threads - 1) / threads;
        prevOneRowKernel<<<blocks, threads, 0, st>>>(s, prevOneBuf, w, h);
    }
    dim3 b(16, 16);
    dim3 g((w + 15) / 16, (h + 15) / 16);
    switch (kh) {
        case 6:  fusedDilateSubPrevOneKernel<6><<<g,b,0,st>>>(prevOneBuf,sub,dst,dstDil,w,h,circle);break;
        case 7:  fusedDilateSubPrevOneKernel<7><<<g,b,0,st>>>(prevOneBuf,sub,dst,dstDil,w,h,circle);break;
        case 8:  fusedDilateSubPrevOneKernel<8><<<g,b,0,st>>>(prevOneBuf,sub,dst,dstDil,w,h,circle);break;
        case 9:  fusedDilateSubPrevOneKernel<9><<<g,b,0,st>>>(prevOneBuf,sub,dst,dstDil,w,h,circle);break;
        case 10: fusedDilateSubPrevOneKernel<10><<<g,b,0,st>>>(prevOneBuf,sub,dst,dstDil,w,h,circle);break;
        case 11: fusedDilateSubPrevOneKernel<11><<<g,b,0,st>>>(prevOneBuf,sub,dst,dstDil,w,h,circle);break;
        case 12: fusedDilateSubPrevOneKernel<12><<<g,b,0,st>>>(prevOneBuf,sub,dst,dstDil,w,h,circle);break;
        case 13: fusedDilateSubPrevOneKernel<13><<<g,b,0,st>>>(prevOneBuf,sub,dst,dstDil,w,h,circle);break;
        case 14: fusedDilateSubPrevOneKernel<14><<<g,b,0,st>>>(prevOneBuf,sub,dst,dstDil,w,h,circle);break;
        case 15: fusedDilateSubPrevOneKernel<15><<<g,b,0,st>>>(prevOneBuf,sub,dst,dstDil,w,h,circle);break;
        case 16: fusedDilateSubPrevOneKernel<16><<<g,b,0,st>>>(prevOneBuf,sub,dst,dstDil,w,h,circle);break;
        case 17: fusedDilateSubPrevOneKernel<17><<<g,b,0,st>>>(prevOneBuf,sub,dst,dstDil,w,h,circle);break;
        case 18: fusedDilateSubPrevOneKernel<18><<<g,b,0,st>>>(prevOneBuf,sub,dst,dstDil,w,h,circle);break;
        case 19: fusedDilateSubPrevOneKernel<19><<<g,b,0,st>>>(prevOneBuf,sub,dst,dstDil,w,h,circle);break;
        case 20: fusedDilateSubPrevOneKernel<20><<<g,b,0,st>>>(prevOneBuf,sub,dst,dstDil,w,h,circle);break;
        case 21: fusedDilateSubPrevOneKernel<21><<<g,b,0,st>>>(prevOneBuf,sub,dst,dstDil,w,h,circle);break;
        case 22: fusedDilateSubPrevOneKernel<22><<<g,b,0,st>>>(prevOneBuf,sub,dst,dstDil,w,h,circle);break;
        case 23: fusedDilateSubPrevOneKernel<23><<<g,b,0,st>>>(prevOneBuf,sub,dst,dstDil,w,h,circle);break;
        case 24: fusedDilateSubPrevOneKernel<24><<<g,b,0,st>>>(prevOneBuf,sub,dst,dstDil,w,h,circle);break;
        case 25: fusedDilateSubPrevOneKernel<25><<<g,b,0,st>>>(prevOneBuf,sub,dst,dstDil,w,h,circle);break;
        case 26: fusedDilateSubPrevOneKernel<26><<<g,b,0,st>>>(prevOneBuf,sub,dst,dstDil,w,h,circle);break;
        case 27: fusedDilateSubPrevOneKernel<27><<<g,b,0,st>>>(prevOneBuf,sub,dst,dstDil,w,h,circle);break;
        case 28: fusedDilateSubPrevOneKernel<28><<<g,b,0,st>>>(prevOneBuf,sub,dst,dstDil,w,h,circle);break;
        case 29: fusedDilateSubPrevOneKernel<29><<<g,b,0,st>>>(prevOneBuf,sub,dst,dstDil,w,h,circle);break;
        case 30: fusedDilateSubPrevOneKernel<30><<<g,b,0,st>>>(prevOneBuf,sub,dst,dstDil,w,h,circle);break;
        case 31: fusedDilateSubPrevOneKernel<31><<<g,b,0,st>>>(prevOneBuf,sub,dst,dstDil,w,h,circle);break;
        default: break;
    }
}
static const uint8_t* gp(const cv::cuda::GpuMat& m) { return m.ptr<uint8_t>(); }
static uint8_t* gp(cv::cuda::GpuMat& m) { return m.ptr<uint8_t>(); }

// ============================================================
// Impl
// ============================================================
LaserMarkingSeparationCUDA::Impl::Impl(const LaserMarkingSeparationParams& p) : params_(p) {
    params_.validate();
    if (cv::cuda::getCudaEnabledDeviceCount() <= 0)
        throw std::runtime_error("No CUDA GPU");
    createEvents();
    allocAdaptive();   // 261201 自适应阈值状态（无论是否开启都分配：1KB+12B，构造期一次；地址固定）
}
LaserMarkingSeparationCUDA::Impl::~Impl() {
    destroyEvents();
    freeAdaptive();
    if (h_grayPin_) { cudaFreeHost(h_grayPin_); h_grayPin_ = nullptr; grayPinCap_ = 0; }
    if (graphExec_) { cudaGraphExecDestroy(graphExec_); graphExec_ = nullptr; }
    if (graph_) { cudaGraphDestroy(graph_); graph_ = nullptr; }
        if (graphExecDev_) { cudaGraphExecDestroy(graphExecDev_); graphExecDev_ = nullptr; }
        if (graphDev_) { cudaGraphDestroy(graphDev_); graphDev_ = nullptr; }
}

// ============================================================
// 261201 自适应阈值：设备端状态（构造一次分配、地址固定 → 图可捕获；飞行中零分配零回读）
// ============================================================
void LaserMarkingSeparationCUDA::Impl::allocAdaptive() {
    cudaError_t e = cudaMalloc(&d_hist_, 256 * sizeof(unsigned int));
    if (e == cudaSuccess) e = cudaMalloc(&d_ema_, sizeof(float));
    if (e == cudaSuccess) e = cudaMalloc(&d_T_, sizeof(int));
    if (e == cudaSuccess) e = cudaMalloc(&d_diag_, 3 * sizeof(int));
    if (e == cudaSuccess) e = cudaMalloc(&d_histT_, (size_t)kAtMaxTiles * 256 * sizeof(unsigned int));   // 261206 分块状态
    if (e == cudaSuccess) e = cudaMalloc(&d_emaT_, (size_t)kAtMaxTiles * sizeof(float));
    if (e == cudaSuccess) e = cudaMalloc(&d_Tq_, (size_t)kAtMaxTiles * sizeof(int));
    if (e == cudaSuccess) e = cudaMalloc(&d_diagT_, (size_t)kAtMaxTiles * 3 * sizeof(int));
    if (e == cudaSuccess) e = cudaMalloc(&d_p50T_, (size_t)kAtMaxTiles * sizeof(int));   // 261206 实验·两尺度：各块 P50/P85 紧凑副本
    if (e == cudaSuccess) e = cudaMalloc(&d_p85T_, (size_t)kAtMaxTiles * sizeof(int));
    if (e != cudaSuccess) {
        freeAdaptive();
        throw std::runtime_error(std::string("LaserMarkingSeparationCUDA: adaptive state alloc failed: ")
                                 + cudaGetErrorString(e));
    }
    resetAdaptiveState(0);
    cudaStreamSynchronize(0);   // 配置期：重置必须先于任何后续帧（默认流与算子的非阻塞流间无隐式同步）
}
void LaserMarkingSeparationCUDA::Impl::freeAdaptive() {
    if (d_hist_) { cudaFree(d_hist_); d_hist_ = nullptr; }
    if (d_ema_)  { cudaFree(d_ema_);  d_ema_ = nullptr; }
    if (d_T_)    { cudaFree(d_T_);    d_T_ = nullptr; }
    if (d_diag_) { cudaFree(d_diag_); d_diag_ = nullptr; }
    if (d_histT_) { cudaFree(d_histT_); d_histT_ = nullptr; }
    if (d_emaT_)  { cudaFree(d_emaT_);  d_emaT_ = nullptr; }
    if (d_Tq_)    { cudaFree(d_Tq_);    d_Tq_ = nullptr; }
    if (d_diagT_) { cudaFree(d_diagT_); d_diagT_ = nullptr; }
    if (d_p50T_)  { cudaFree(d_p50T_);  d_p50T_ = nullptr; }
    if (d_p85T_)  { cudaFree(d_p85T_);  d_p85T_ = nullptr; }
    freeAdaptiveCells();       // 261206 实验·两尺度：小块状态随自适应状态一起释放
}
void LaserMarkingSeparationCUDA::Impl::resetAdaptiveState(cudaStream_t st) {
    if (!d_hist_) return;
    static const float kFirst = -1.f;   // 静态存储期：异步 H2D 源在拷贝完成前恒有效
    cudaMemsetAsync(d_hist_, 0, 256 * sizeof(unsigned int), st);
    cudaMemcpyAsync(d_ema_, &kFirst, sizeof(float), cudaMemcpyHostToDevice, st);
    // 261206 分块状态：直方图清零、各块 EMA 置首帧（按块数上限；静态存储期 → 异步 H2D 源在拷贝完成前恒有效）
    static const std::vector<float> kFirstTiles(kAtMaxTiles, -1.f);
    cudaMemsetAsync(d_histT_, 0, (size_t)kAtMaxTiles * 256 * sizeof(unsigned int), st);
    cudaMemcpyAsync(d_emaT_, kFirstTiles.data(), (size_t)kAtMaxTiles * sizeof(float), cudaMemcpyHostToDevice, st);
    // 261206 实验·两尺度：小块状态一并回首帧（若已分配）。登记不清：cellsReady 按登记的（尺寸、步长、小块边长）比对，
    //   SetParams 改了步长/小块参数自然判为未就绪、由下一帧的 ensure 重新登记——07 大图路径 warmup 后直接 EmitPipelineBody，登记必须留着
    if (d_histC_ && cellCap_ > 0) resetAdaptiveCells(st);
}
bool LaserMarkingSeparationCUDA::Impl::readAdaptiveDiag(AdaptiveThresholdStats& out) const {
    if (!params_.adaptive.enabled || atIsTiled(params_.adaptive) || atIsTwoScale(params_.adaptive) || !d_T_) return false;
    // ↑ 两尺度（含大块 1×1）也走分块路径：adaptiveThresholdKernel 不再发射，d_T_/d_diag_/d_ema_ 不更新——
    //   261206 代码审查：此前只排除分块，两尺度 1×1 下会返回 true 并回读未初始化显存。两尺度请用 ReadAdaptiveCellThresholds / ReadAdaptiveTileThresholds
    int T = 0, d[3] = {0, 0, 0};
    float ema = 0.f;
    if (cudaMemcpy(&T, d_T_, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    if (cudaMemcpy(d, d_diag_, sizeof(d), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    if (cudaMemcpy(&ema, d_ema_, sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    out.p50 = d[0]; out.p999 = d[1]; out.p85 = d[2]; out.tSmoothed = ema; out.threshold = T;
    out.tRaw = atThresholdRaw(out.p50, out.p85, out.p999, params_.adaptive);   // 纯函数重算，与核内逐位同
    out.samples = 0;
    return true;
}
bool LaserMarkingSeparationCUDA::Impl::readAdaptiveTilesDiag(std::vector<int>& tileT, int& nX, int& nY) const {
    if (!params_.adaptive.enabled || !atIsTiled(params_.adaptive) || !d_Tq_ || !warmed_up_) return false;
    const AtTileGrid g = atMakeTileGrid(warmup_cols_, warmup_rows_, params_.adaptive.stride,
                                        params_.adaptive.gridX, params_.adaptive.gridY);
    std::vector<int> tq((size_t)g.nX * g.nY);
    if (cudaMemcpy(tq.data(), d_Tq_, tq.size() * sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    tileT.resize(tq.size());
    for (size_t i = 0; i < tq.size(); ++i) {
        const int v = (tq[i] + 8) >> 4;     // 1/16 级 → 整数级（与二值化核同一取整）
        tileT[i] = v > 255 ? 255 : v;
    }
    nX = g.nX; nY = g.nY;
    return true;
}

// ============================================================
// 【261206 实验·两尺度】小块状态：按图像尺寸所需容量分配（只增不减）；尺寸/步长/小块边长变了 → 状态回首帧
//   只在配置路径调用（warmup / 首帧 / 尺寸变化——都在图捕获之前）；飞行中零分配零回读
// ============================================================
namespace {
constexpr int kAtMaxCells = 16384;   // 小块数上限（2048×1536、stride 1、小块 16 个采样 → 128×96＝12288）
}

void LaserMarkingSeparationCUDA::Impl::freeAdaptiveCells() {
    if (d_histC_) { cudaFree(d_histC_); d_histC_ = nullptr; }
    if (d_pk_)    { cudaFree(d_pk_);    d_pk_ = nullptr; }
    if (d_useC_)  { cudaFree(d_useC_);  d_useC_ = nullptr; }
    if (d_emaC_)  { cudaFree(d_emaC_);  d_emaC_ = nullptr; }
    if (d_Tqc_)   { cudaFree(d_Tqc_);   d_Tqc_ = nullptr; }
    cellCap_ = 0;
    cellCfg_[0] = cellCfg_[1] = cellCfg_[2] = cellCfg_[3] = 0;
}

void LaserMarkingSeparationCUDA::Impl::resetAdaptiveCells(cudaStream_t st) {
    static const std::vector<float> kFirstCells(kAtMaxCells, -1.f);   // 静态存储期：异步 H2D 源在拷贝完成前恒有效
    cudaMemsetAsync(d_histC_, 0, (size_t)cellCap_ * 256 * sizeof(unsigned int), st);
    cudaMemcpyAsync(d_emaC_, kFirstCells.data(), (size_t)cellCap_ * sizeof(float), cudaMemcpyHostToDevice, st);
}

bool LaserMarkingSeparationCUDA::Impl::cellsReady(int rows, int cols) const {
    const AdaptiveThresholdParams& p = params_.adaptive;
    return d_Tqc_ != nullptr && cellCfg_[0] == rows && cellCfg_[1] == cols
        && cellCfg_[2] == p.stride && cellCfg_[3] == p.peakCell;
}

void LaserMarkingSeparationCUDA::Impl::ensureAdaptiveCells(int rows, int cols, cudaStream_t st) {
    const AdaptiveThresholdParams& p = params_.adaptive;
    if (!p.enabled || !atIsTwoScale(p)) return;                 // 单尺度：不需要小块状态
    if (cellsReady(rows, cols)) return;
    // 容量按最小合法小块（16 个采样）计：之后把 peakCell 调大不必重新分配
    const int nSx = atSampleCount(cols, p.stride), nSy = atSampleCount(rows, p.stride);
    const int need = atCellCount(nSx, kAtTileAlign) * atCellCount(nSy, kAtTileAlign);
    if (need > cellCap_) {
        if (need > kAtMaxCells)
            throw std::runtime_error("LaserMarkingSeparationCUDA: two-scale cell count " + std::to_string(need)
                                     + " exceeds limit " + std::to_string(kAtMaxCells));
        freeAdaptiveCells();
        cudaError_t e = cudaMalloc(&d_histC_, (size_t)need * 256 * sizeof(unsigned int));
        if (e == cudaSuccess) e = cudaMalloc(&d_pk_, (size_t)need * sizeof(int));
        if (e == cudaSuccess) e = cudaMalloc(&d_useC_, (size_t)need * sizeof(int));
        if (e == cudaSuccess) e = cudaMalloc(&d_emaC_, (size_t)need * sizeof(float));
        if (e == cudaSuccess) e = cudaMalloc(&d_Tqc_, (size_t)need * sizeof(int));
        if (e != cudaSuccess) {
            freeAdaptiveCells();
            throw std::runtime_error(std::string("LaserMarkingSeparationCUDA: two-scale cell state alloc failed: ")
                                     + cudaGetErrorString(e));
        }
        cellCap_ = need;
    }
    resetAdaptiveCells(st);       // 新分配或网格变了 → 小块状态回首帧（流内发射：排在本帧各核之前、在飞帧之后）
    cellCfg_[0] = rows; cellCfg_[1] = cols; cellCfg_[2] = p.stride; cellCfg_[3] = p.peakCell;
}

bool LaserMarkingSeparationCUDA::Impl::readAdaptiveCellsDiag(std::vector<int>& cellT, int& nX, int& nY) const {
    if (!params_.adaptive.enabled || !atIsTwoScale(params_.adaptive) || !d_Tqc_ || !warmed_up_) return false;
    if (!cellsReady(warmup_rows_, warmup_cols_)) return false;
    const AtTileGrid g = atMakeCellGrid(warmup_cols_, warmup_rows_, params_.adaptive.stride, params_.adaptive.peakCell);
    std::vector<int> tq((size_t)g.nX * g.nY);
    if (cudaMemcpy(tq.data(), d_Tqc_, tq.size() * sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    cellT.resize(tq.size());
    for (size_t i = 0; i < tq.size(); ++i) {
        const int v = (tq[i] + 8) >> 4;     // 1/16 级 → 整数级（与二值化核同一取整）
        cellT[i] = v > 255 ? 255 : v;
    }
    nX = g.nX; nY = g.nY;
    return true;
}

void LaserMarkingSeparationCUDA::Impl::createEvents() {
    if (events_created_) return;
    cudaEventCreate(&event_start_);
    cudaEventCreate(&event_upload_done_);
    cudaEventCreate(&event_step1_done_);
    cudaEventCreate(&event_step2_done_);
    cudaEventCreate(&event_step3_done_);
    cudaEventCreate(&event_step4_done_);
    cudaEventCreate(&event_step5_done_);
    cudaEventCreate(&ev_dbgA_);
    cudaEventCreate(&ev_dbgB_);
    events_created_ = true;
}
void LaserMarkingSeparationCUDA::Impl::destroyEvents() {
    if (!events_created_) return;
    cudaEventDestroy(event_start_);   cudaEventDestroy(event_upload_done_);
    cudaEventDestroy(event_step1_done_); cudaEventDestroy(event_step2_done_);
    cudaEventDestroy(event_step3_done_); cudaEventDestroy(event_step4_done_);
    cudaEventDestroy(event_step5_done_);
    cudaEventDestroy(ev_dbgA_); cudaEventDestroy(ev_dbgB_);
    events_created_ = false;
}

// ============================================================
// executePipeline
// ============================================================
void LaserMarkingSeparationCUDA::Impl::executePipeline(
    cv::cuda::Stream& stream, MaskSeparationTimings& timings, bool recordEvents)
{
    auto cs = cv::cuda::StreamAccessor::getStream(stream);
    int w = d_inputBuffer.cols, h = d_inputBuffer.rows;
    const bool circle = (params_.kernelShape == 1);  // kernelShape：0＝方形核，1＝圆盘核
    // 还原核（膨胀）尺寸＝杀除核＋2：半径比腐蚀多 1px——第②步去噪腐蚀已让结构每边缩 1px，这里按 kill 尺寸腐蚀后用大一号的核
    //   膨胀回来，幸存结构恰好补平第②步的 −1px/边（相对本步输入每边多 1px），kill 尺寸的语义＝真实宽度（见公共头 @file 说明）；
    //   细于 kill 尺寸的结构腐蚀后不剩、膨胀不回来（即被杀掉）
    const int laserRestore  = params_.laserKillSize + 2;
    const int markerRestore = params_.markerKillSize + 2;

    // 计时（recordEvents＝诊断路径，不用图）：event_start_／event_upload_done_ 由调用方在上传前后记录（separate/separateDev），
    // 本函数只记各步完成事件，末尾在 JMW_SEPTIME 下同步并统一取差；常规路径不记事件、不同步

    // ① Fused Gaussian + Threshold
    //    261201 自适应：先在设备端算本帧 T（子采样直方图核 → 分位/公式/平滑核，+2 个图节点，
    //    零主机回读、零分配），二值化核读设备端 T；关闭时走原标量路径（代码与改前一致）
    const bool twoScale = params_.adaptive.enabled && atIsTwoScale(params_.adaptive);
    if (params_.adaptive.enabled && (atIsTiled(params_.adaptive) || twoScale)) {
        // 261206 分块：直方图按块累加 → 每块一个线程块算 T → 二值化核逐像素读阈值场
        //   （+2 个图节点，两尺度再 +2~3 个：小块峰值核＋小块 T 核；零回读零分配；网格参数按值传入，图可捕获）
        const AtTileGrid grid = atMakeTileGrid(w, h, params_.adaptive.stride, params_.adaptive.gridX, params_.adaptive.gridY);
        dim3 gH((w + AT_BW * grid.stride - 1) / (AT_BW * grid.stride), (h + AT_BH * grid.stride - 1) / (AT_BH * grid.stride));
        // 【261206 实验·两尺度】小块状态就绪（warmup/首帧/尺寸变化时在配置路径分配）→ 直方图同一趟按小块累加 →
        //   分块 T 核 → 小块峰值核 → 小块 T 核 → 二值化核读小块场（与 atTileFieldSample 同一函数，per＝cell）；
        //   未就绪（不应发生：未经 warmup 的 07 大图路径）→ 退回单尺度场（cell=0：直方图核不多一次原子加）
        AtTileGrid fieldGrid = grid;
        const int* fieldTq = d_Tq_;
        if (twoScale && cellsReady(h, w)) {
            const AtTileGrid cg = atMakeCellGrid(w, h, grid.stride, params_.adaptive.peakCell);
            const int nc = cg.nX * cg.nY;
            // 小块峰值：小块边长恰为 16 个采样（＝一个直方图线程块）时，峰值由直方图核就地算（soloPeak），不写全局小块直方图；
            // 只有跨多个线程块的小块（末行/末列——末块吸收的余数超过 16 个采样时才有）仍累加全局直方图并由峰值核处理。
            // 小块边长 > 16 时全部小块都跨多块 → 峰值核处理全部小块（multiX=multiY=0）
            const bool soloPeak = cg.perX == kAtTileAlign && cg.perY == kAtTileAlign;
            const int multiX = (soloPeak && cg.nX * kAtTileAlign < cg.nSx) ? 1 : 0;   // 末列小块跨多个线程块
            const int multiY = (soloPeak && cg.nY * kAtTileAlign < cg.nSy) ? 1 : 0;   // 末行小块跨多个线程块
            const int nPk = soloPeak ? ((multiX ? cg.nY : 0) + (multiY ? cg.nX : 0) - ((multiX && multiY) ? 1 : 0)) : nc;
            adaptiveTilesHistKernel<<<gH, dim3(AT_BW, AT_BH), 0, cs>>>(gp(d_inputBuffer), w, h, grid, d_histT_, cg.perX, cg.nX, cg.nY, d_histC_,
                                                                      soloPeak ? 1 : 0, params_.adaptive.peakPermille, d_pk_);
            adaptiveTilesTKernel<<<grid.nX * grid.nY, 256, 0, cs>>>(d_histT_, params_.adaptive, atCrefInt(params_.adaptive),
                                                                    d_emaT_, d_Tq_, d_diagT_, d_p50T_, d_p85T_);
            if (nPk > 0)
                adaptiveCellsPeakKernel<<<nPk, 256, 0, cs>>>(d_histC_, params_.adaptive.peakPermille, d_pk_, cg.nX, cg.nY,
                                                             soloPeak ? multiX : 0, soloPeak ? multiY : 0);
            adaptiveCellsTKernel<<<(nc + 255) / 256, 256, 0, cs>>>(d_pk_, d_p50T_, d_p85T_, d_Tq_, grid, cg.perX, cg.nX, cg.nY,
                                                                    params_.adaptive, atCrefInt(params_.adaptive), d_emaC_, d_Tqc_, d_useC_);
            fieldGrid = cg;
            fieldTq = d_Tqc_;
        } else {
            if (twoScale) {   // 未就绪而退回单尺度场：与标定链（按两尺度算）不再同源——只告警一次（261206 代码审查）
                static std::atomic<bool> sTwoScaleFallbackWarned{false};
                if (!sTwoScaleFallbackWarned.exchange(true))
                    fprintf(stderr, "[LaserMarkingSeparationCUDA] WARN: two-scale requested but cell state not ready "
                                    "(no Warmup for this size?) -- falling back to the single-scale threshold field\n");
            }
            adaptiveTilesHistKernel<<<gH, dim3(AT_BW, AT_BH), 0, cs>>>(gp(d_inputBuffer), w, h, grid, d_histT_, 0, 0, 0, nullptr, 0, 0, nullptr);
            adaptiveTilesTKernel<<<grid.nX * grid.nY, 256, 0, cs>>>(d_histT_, params_.adaptive, atCrefInt(params_.adaptive),
                                                                    d_emaT_, d_Tq_, d_diagT_, d_p50T_, d_p85T_);
        }
        fusedGaussianThresholdKernel<2><<<gridSz(w,h),dim3(BW,BH),0,cs>>>(
            gp(d_inputBuffer), gp(d_binary), w, h, params_.threshold, nullptr, fieldGrid, fieldTq);
    } else if (params_.adaptive.enabled) {
        const int s = params_.adaptive.stride;
        dim3 gH((w + AT_BW * s - 1) / (AT_BW * s), (h + AT_BH * s - 1) / (AT_BH * s));
        adaptiveHistKernel<<<gH, dim3(AT_BW, AT_BH), 0, cs>>>(gp(d_inputBuffer), w, h, s, d_hist_);
        adaptiveThresholdKernel<<<1, 256, 0, cs>>>(d_hist_, params_.adaptive, d_ema_, d_T_, d_diag_);
        fusedGaussianThresholdKernel<1><<<gridSz(w,h),dim3(BW,BH),0,cs>>>(
            gp(d_inputBuffer), gp(d_binary), w, h, params_.threshold, d_T_, AtTileGrid{}, nullptr);
    } else {
        fusedGaussianThresholdKernel<0><<<gridSz(w,h),dim3(BW,BH),0,cs>>>(
            gp(d_inputBuffer), gp(d_binary), w, h, params_.threshold, nullptr, AtTileGrid{}, nullptr);
    }
    if (recordEvents) cudaEventRecord(event_step1_done_, cs);

    // ② 去小噪点腐蚀 → 全量结构图 X（各结构 -1px/边）——【块内融合核】
    launchBlockMorphDispatch(gp(d_binary), gp(d_structures), w, h,
                             params_.noiseErodeSize, circle, true, cs);
    if (recordEvents) cudaEventRecord(event_step2_done_, cs);

    // ③ 杀激光：腐蚀 → 融合[膨胀还原+减法] → laserRaw + survivor
    //    laserRaw = X − 还原幸存者（激光线 4-7px 死透落入）
    //    survivor = 标记点+中/大噪点（还原至真实宽度域）
    launchBlockMorphDispatch(gp(d_structures), gp(d_temp), w, h,
                             params_.laserKillSize, circle, true, cs);
    if (recordEvents) cudaEventRecord(ev_dbgA_, cs);
    launchBlockDilateSubDispatch(gp(d_temp), gp(d_structures), gp(d_laserRaw),
                                 gp(d_survivor), w, h, laserRestore, circle, cs);
    if (recordEvents) cudaEventRecord(event_step3_done_, cs);

    // ④ 杀标记点：腐蚀 → 融合[膨胀还原+减法] → markingRaw（大噪点→d_discard 弃）
    //    markingRaw = survivor − 还原幸存者（标记点死透落入；中噪点同入，
    //    靠下游 ccl 面积闸过滤）——【块内融合核】
    launchBlockMorphDispatch(gp(d_survivor), gp(d_temp), w, h,
                             params_.markerKillSize, circle, true, cs);
    if (recordEvents) cudaEventRecord(ev_dbgB_, cs);
    launchBlockDilateSubDispatch(gp(d_temp), gp(d_survivor), gp(d_markingRaw),
                                 nullptr, w, h, markerRestore, circle, cs);  // discard 无消费方——停写省一遍全局写
    if (recordEvents) cudaEventRecord(event_step4_done_, cs);

    // ⑤ 边缘保留膨胀（供下游亚像素边缘提取；净外扩 ~3px/边）——【块内融合核】
    launchBlockMorphDispatch(gp(d_laserRaw), gp(d_laserFinal), w, h,
                             params_.laserEdgeDilateSize, circle, false, cs);
    launchBlockMorphDispatch(gp(d_markingRaw), gp(d_markingFinal), w, h,
                             params_.markingEdgeDilateSize, circle, false, cs);
    if (recordEvents) cudaEventRecord(event_step5_done_, cs);
    // 【速度优化】内部计时同步改 env 门控——计时跑（JMW_SEPTIME）才同步；
    // 常规回放免同步（harness 事件计时制下链路直通）
    if (getenv("JMW_SEPTIME")) {
        cudaEventSynchronize(event_step5_done_);
        float ms;
        float dbg3a = 0, dbg3b = 0, dbg4a = 0, dbg4b = 0;
        cudaEventElapsedTime(&ms, event_start_, event_upload_done_);      timings.upload_ms = ms;
        cudaEventElapsedTime(&ms, event_upload_done_, event_step1_done_); timings.step1_gaussian_threshold_ms = ms;
        cudaEventElapsedTime(&ms, event_step1_done_, event_step2_done_);  timings.step2_noise_erode_ms = ms;
        cudaEventElapsedTime(&ms, event_step2_done_, ev_dbgA_);           dbg3a = ms;
        cudaEventElapsedTime(&ms, ev_dbgA_, event_step3_done_);           dbg3b = ms;
        cudaEventElapsedTime(&ms, event_step2_done_, event_step3_done_);  timings.step3_laser_extract_ms = ms;
        cudaEventElapsedTime(&ms, event_step3_done_, ev_dbgB_);           dbg4a = ms;
        cudaEventElapsedTime(&ms, ev_dbgB_, event_step4_done_);           dbg4b = ms;
        cudaEventElapsedTime(&ms, event_step3_done_, event_step4_done_);  timings.step4_marking_extract_ms = ms;
        cudaEventElapsedTime(&ms, event_step4_done_, event_step5_done_);  timings.step5_edge_dilate_ms = ms;
        cudaEventElapsedTime(&ms, event_start_, event_step5_done_);       timings.total_pipeline_ms = ms;
        fprintf(stderr, "[sep-t] up=%.2f s1=%.2f s2=%.2f s3=%.2f(%.2f+%.2f) s4=%.2f(%.2f+%.2f) s5=%.2f tot=%.2f\n",
                timings.upload_ms, timings.step1_gaussian_threshold_ms,
                timings.step2_noise_erode_ms, timings.step3_laser_extract_ms,
                dbg3a, dbg3b, timings.step4_marking_extract_ms, dbg4a, dbg4b,
                timings.step5_edge_dilate_ms,
                timings.total_pipeline_ms);
    }
}

void LaserMarkingSeparationCUDA::Impl::warmup(int rows, int cols) {
    auto a = [&](cv::cuda::GpuMat& b){ cv::cuda::createContinuous(rows,cols,CV_8UC1,b); };
    a(d_inputBuffer); a(d_binary); a(d_structures); a(d_temp);
    a(d_survivor); a(d_laserRaw); a(d_markingRaw); a(d_discard);
    a(d_laserFinal); a(d_markingFinal);
    warmup_rows_=rows; warmup_cols_=cols;
    // 【P1 修复】warmup 重分配 GpuMat → 旧图持有悬垂指针，必须失效
    if (graphExec_) { cudaGraphExecDestroy(graphExec_); graphExec_ = nullptr; }
    if (graph_) { cudaGraphDestroy(graph_); graph_ = nullptr; }
        if (graphExecDev_) { cudaGraphExecDestroy(graphExecDev_); graphExecDev_ = nullptr; }
        if (graphDev_) { cudaGraphDestroy(graphDev_); graphDev_ = nullptr; }

    cv::Mat z = cv::Mat::zeros(rows,cols,CV_8UC1);
    d_inputBuffer.upload(z);
    cv::cuda::Stream s;
    MaskSeparationTimings t;
    // 261206 实验·两尺度：小块状态按本尺寸就位（在 executePipeline 之前；随后的 resetAdaptiveState 一并回首帧）
    ensureAdaptiveCells(rows, cols, cv::cuda::StreamAccessor::getStream(s));
    cudaEventRecord(event_start_, cv::cuda::StreamAccessor::getStream(s));
    d_inputBuffer.upload(z, s);
    executePipeline(s, t);
    // 261201 自适应：warmup 用全零图跑过管线，会把 EMA 状态从首帧(-1)污染成 60（P50+margin）——
    // 必须重置，否则真实首帧若 |T_raw−60|<40 会被错误平滑
    resetAdaptiveState(cv::cuda::StreamAccessor::getStream(s));
#ifndef NDEBUG
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("warmup failed: ")+cudaGetErrorString(err));
#endif
    warmed_up_ = true;
}

void LaserMarkingSeparationCUDA::Impl::setParams(const LaserMarkingSeparationParams& p) {
#ifndef NDEBUG
    assert(!inProcess_.load());
#endif
    // 先校验再落盘（261206 代码审查：此前先赋值后校验，非法参数抛出后实例带着非法参数、旧图未失效）
    LaserMarkingSeparationParams checked = p; checked.validate();
    params_ = checked; warmed_up_ = false;
    // 参数变化 → 捕获的图失效，下次 separate 重新捕获
    if (graphExec_) { cudaGraphExecDestroy(graphExec_); graphExec_ = nullptr; }
    if (graph_) { cudaGraphDestroy(graph_); graph_ = nullptr; }
        if (graphExecDev_) { cudaGraphExecDestroy(graphExecDev_); graphExecDev_ = nullptr; }
        if (graphDev_) { cudaGraphDestroy(graphDev_); graphDev_ = nullptr; }
    resetAdaptiveState(0);   // 261201 自适应：参数变了 → 平滑状态回首帧（配置期，不在飞行中——C2）
    cudaStreamSynchronize(0);
    ++paramsEpoch_;   // 【N-6】SetParams——形态学参数/阈值烧值变化（自图已毁＋1a 大图签名失配）
}

// ============================================================================
// 【N-6·1a 三合一大图】裸发射口＋结果壳——executor FrontSepGraph 捕获窗专用
// （与 separateDev 稳态路径同源：D2D 入驻 copyTo＋executePipeline 纯核序列）
// ============================================================================
void LaserMarkingSeparationCUDA::Impl::emitPipelineBody(
    const cv::cuda::GpuMat& d_grayImage, cv::cuda::Stream& stream) {
    // ⚠ copyTo 处理行距（源 GpuMat 可能带 pitch——按字节裸拷会压扁布局）
    d_grayImage.copyTo(d_inputBuffer, stream);
    MaskSeparationTimings dummy;
    executePipeline(stream, dummy, /*recordEvents=*/false);
}

LaserMarkingSeparationResult LaserMarkingSeparationCUDA::Impl::makeShell() const {
    LaserMarkingSeparationResult result;
    result.success = true;
    result.message = "Separation successful";
    result.qualityFlag = calib::QualityFlag::Normal;
    result.d_laserMask = std::make_shared<cv::cuda::GpuMat>(d_laserFinal);
    result.d_markingPointMask = std::make_shared<cv::cuda::GpuMat>(d_markingFinal);
    result.d_combinedMask = std::make_shared<cv::cuda::GpuMat>(d_structures);
    result.d_step1_binary = std::make_shared<cv::cuda::GpuMat>(d_binary);
    return result;
}

// 【批D·c1】1a 分离图逃生口（图族 B-3）：JMW_SEPGRAPH=0 干净关断（legacyPath/
// 直发逐核——此前仅 JMW_SEPTIME 诊断旁路，非干净关断）；JMW_NOGRAPH=1 统一
// 总闸优先级最高（c2 翻默认后产线一键全关/ABBA 对照臂）。static 一次性读。
static bool sepGraphEnabled_() {
    static const bool off = [] {
        const char* ng = getenv("JMW_NOGRAPH");
        if (ng != nullptr && ng[0] == '1') return true;
        const char* e = getenv("JMW_SEPGRAPH");
        return e != nullptr && e[0] == '0';
    }();
    return !off;
}

LaserMarkingSeparationResult LaserMarkingSeparationCUDA::Impl::separate(
    const cv::Mat& grayImage, cv::cuda::Stream& stream)
{
#ifndef NDEBUG
    assert(!inProcess_.load());
    struct SF { std::atomic<bool>*f; SF(std::atomic<bool>*f_):f(f_){} ~SF(){f->store(false);} };
    SF guard(&inProcess_); inProcess_.store(true);
#endif

    LaserMarkingSeparationResult result;
    try {
        int r=grayImage.rows, c=grayImage.cols;
        if (!warmed_up_||warmup_rows_!=r||warmup_cols_!=c) {
            auto a = [&](cv::cuda::GpuMat& b){ cv::cuda::createContinuous(r,c,CV_8UC1,b); };
            a(d_inputBuffer); a(d_binary); a(d_structures); a(d_temp);
            a(d_survivor); a(d_laserRaw); a(d_markingRaw); a(d_discard);
            a(d_laserFinal); a(d_markingFinal);
            warmup_rows_=r; warmup_cols_=c; warmed_up_=true;
            // 尺寸变化 → 捕获的图持有旧指针/旧尺寸，必须失效重捕获
            if (graphExec_) { cudaGraphExecDestroy(graphExec_); graphExec_ = nullptr; }
            if (graph_) { cudaGraphDestroy(graph_); graph_ = nullptr; }
        if (graphExecDev_) { cudaGraphExecDestroy(graphExecDev_); graphExecDev_ = nullptr; }
        if (graphDev_) { cudaGraphDestroy(graphDev_); graphDev_ = nullptr; }
            // 261206：尺寸变了 → 自适应阈值的平滑状态回首帧（块/小块网格随图变，同一下标盖的是别的区域；
            //   与 CPU 孪生一致）。此前只重建图像缓冲、不重置状态（既有挂账）
            resetAdaptiveState(cv::cuda::StreamAccessor::getStream(stream));
        }
        auto cs = cv::cuda::StreamAccessor::getStream(stream);
        ensureAdaptiveCells(r, c, cs);   // 261206 实验·两尺度：首帧/尺寸变化/参数变化后的小块状态（图捕获之前；单尺度立即返回）
        // 【速度优化·二轮】pinned 暂存上传（免 pageable staging/隐式同步）
        {
            const size_t n = static_cast<size_t>(r) * c;
            if (grayPinCap_ < n) {
                if (h_grayPin_) cudaFreeHost(h_grayPin_);
                cudaMallocHost(&h_grayPin_, n);
                grayPinCap_ = n;
                if (graphExec_) { cudaGraphExecDestroy(graphExec_); graphExec_ = nullptr; }
                if (graph_) { cudaGraphDestroy(graph_); graph_ = nullptr; }
        if (graphExecDev_) { cudaGraphExecDestroy(graphExecDev_); graphExecDev_ = nullptr; }
        if (graphDev_) { cudaGraphDestroy(graphDev_); graphDev_ = nullptr; }
            }
            memcpy(h_grayPin_, grayImage.data, n);
        }
        const bool graphOff = !sepGraphEnabled_();
        const bool diagMode = getenv("JMW_SEPTIME") != nullptr;
        if (!graphOff && !diagMode && graphExec_) {
            // 稳态：整管线一次提交（图内含 H2D 上传——pinned 源地址恒定）
            cudaGraphLaunch(graphExec_, cs);
            goto pipelineDone;   // 【P0 修复】防 fall-through 到 legacy 双执行
        } else if (!diagMode) {
            // 首帧：捕获完整序列（上传＋全部分步核），实例化后立即执行
            // 【案件二修复】Global→ThreadLocal：Global 模式下捕获窗内进程级禁止
            // cudaMalloc——fivechain 多线程并发首帧分配（1b/marker 等）撞窗即
            // cv::Exception→terminate→abort(0xC0000409/param7)。捕获体单流单线程，
            // ThreadLocal 语义等价且解除跨线程禁令（竞态消除）
            cudaError_t ce = cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal);
            if (ce != cudaSuccess) goto legacyPath;
            {
                const cv::Mat wrap(r, c, CV_8UC1, h_grayPin_);
                d_inputBuffer.upload(wrap, stream);
            }
            executePipeline(stream, result.timings, /*recordEvents=*/false);
            if (cudaStreamEndCapture(cs, &graph_) != cudaSuccess) { graph_ = nullptr; goto legacyPath; }
            if (cudaGraphInstantiate(&graphExec_, graph_, nullptr, nullptr, 0) != cudaSuccess || !graphExec_) {
                graphExec_ = nullptr; goto legacyPath;
            }
            if (cudaGraphLaunch(graphExec_, cs) != cudaSuccess) goto legacyPath;
            goto pipelineDone;
        }
        { legacyPath:;
            // 【批D·c1 逃生口】SEPGRAPH=0/NOGRAPH=1 → 纯逐发零诊断开销
            if (graphOff) {
                const cv::Mat wrap(r, c, CV_8UC1, h_grayPin_);
                d_inputBuffer.upload(wrap, stream);
                executePipeline(stream, result.timings, /*recordEvents=*/false);
            } else {
            cudaEventRecord(event_start_, cs);
            {
                const cv::Mat wrap(r, c, CV_8UC1, h_grayPin_);
                d_inputBuffer.upload(wrap, stream);
            }
            cudaEventRecord(event_upload_done_, cs);
            executePipeline(stream, result.timings, /*recordEvents=*/true);
            }
        }
        pipelineDone:;

        result.success = true;
        result.message = "Separation successful";
        result.qualityFlag = calib::QualityFlag::Normal;
        // 【速度优化·二轮】结果浅引用替 clone（省 4 次 2.36MB 显存拷贝）；
        // 有效性契约不变：至本实例下一次 Execute 前（harness 每眼一实例、每帧一次）
        result.d_laserMask = std::make_shared<cv::cuda::GpuMat>(d_laserFinal);
        result.d_markingPointMask = std::make_shared<cv::cuda::GpuMat>(d_markingFinal);
        result.d_combinedMask = std::make_shared<cv::cuda::GpuMat>(d_structures);
        // ④ 回显掩膜（给 harness S0 双链矫正系一致性检查用）
        result.d_step1_binary = std::make_shared<cv::cuda::GpuMat>(d_binary);
        if (params_.dumpAllSteps) {          // 携带分步中间掩膜（额外显存拷贝，诊断期才付）
            result.d_structuresMask = std::make_shared<cv::cuda::GpuMat>(d_structures);
            result.d_laserRaw       = std::make_shared<cv::cuda::GpuMat>(d_laserRaw);
            result.d_survivorMask   = std::make_shared<cv::cuda::GpuMat>(d_survivor);
            result.d_markingRaw     = std::make_shared<cv::cuda::GpuMat>(d_markingRaw);
        }

        CALIB_LOG_DEBUG("Pipeline timings (ms): upload={:.3f} step1={:.3f} "
            "step2={:.3f} step3={:.3f} step4={:.3f} step5={:.3f} total={:.3f}",
            result.timings.upload_ms, result.timings.step1_gaussian_threshold_ms,
            result.timings.step2_noise_erode_ms, result.timings.step3_laser_extract_ms,
            result.timings.step4_marking_extract_ms, result.timings.step5_edge_dilate_ms,
            result.timings.total_pipeline_ms);
    } catch (const cv::Exception& e) {
        result.success=false; result.message=std::string("OpenCV: ")+e.what();
        result.qualityFlag=calib::QualityFlag::Degraded;
    } catch (const std::exception& e) {
        result.success=false; result.message=std::string("Err: ")+e.what();
        result.qualityFlag=calib::QualityFlag::Degraded;
    }
    return result;
}

// 【速度优化】GpuMat 直输：输入已在显存（steger 同源帧）——免每帧二次 H2D 上传。
// 图＝纯管线（无上传节点）；D2D 入 d_inputBuffer 图外发射（源指针可变）。
// 逐内核序列/参数与 separate() 完全一致 → 结果逐位一致。
LaserMarkingSeparationResult LaserMarkingSeparationCUDA::Impl::separateDev(
    const cv::cuda::GpuMat& d_grayImage, cv::cuda::Stream& stream)
{
#ifndef NDEBUG
    assert(!inProcess_.load());
    struct SF { std::atomic<bool>*f; SF(std::atomic<bool>*f_):f(f_){} ~SF(){f->store(false);} };
    SF guard(&inProcess_); inProcess_.store(true);
#endif

    LaserMarkingSeparationResult result;
    try {
        if (d_grayImage.empty()) throw std::runtime_error("device input is empty");
        if (d_grayImage.type() != CV_8UC1)
            throw std::runtime_error("device input must be CV_8UC1");
        int r = d_grayImage.rows, c = d_grayImage.cols;
        if (!warmed_up_ || warmup_rows_ != r || warmup_cols_ != c) {
            auto a = [&](cv::cuda::GpuMat& b){ cv::cuda::createContinuous(r,c,CV_8UC1,b); };
            a(d_inputBuffer); a(d_binary); a(d_structures); a(d_temp);
            a(d_survivor); a(d_laserRaw); a(d_markingRaw); a(d_discard);
            a(d_laserFinal); a(d_markingFinal);
            warmup_rows_=r; warmup_cols_=c; warmed_up_=true;
            if (graphExec_) { cudaGraphExecDestroy(graphExec_); graphExec_ = nullptr; }
            if (graph_) { cudaGraphDestroy(graph_); graph_ = nullptr; }
        if (graphExecDev_) { cudaGraphExecDestroy(graphExecDev_); graphExecDev_ = nullptr; }
        if (graphDev_) { cudaGraphDestroy(graphDev_); graphDev_ = nullptr; }
            ++paramsEpoch_;   // 【N-6】尺寸重建——内部缓冲全体重分配（指针变化）
            // 261206：尺寸变了 → 自适应阈值的平滑状态回首帧（同 separate()；块/小块网格随图变）
            resetAdaptiveState(cv::cuda::StreamAccessor::getStream(stream));
        }
        auto cs = cv::cuda::StreamAccessor::getStream(stream);
        ensureAdaptiveCells(r, c, cs);   // 261206 实验·两尺度：首帧/尺寸变化/参数变化后的小块状态（图捕获之前；单尺度立即返回）
        const size_t n = static_cast<size_t>(r) * c;

        const bool graphOff = !sepGraphEnabled_();
        const bool diagMode = getenv("JMW_SEPTIME") != nullptr;
        if (!graphOff && !diagMode && graphExecDev_) {
            // 稳态：D2D 入驻 + 一次 graphLaunch。
            // ⚠ 必须用 copyTo：源 GpuMat 可能带行距（pitch），按字节裸拷会压扁布局
            d_grayImage.copyTo(d_inputBuffer, stream);
            cudaGraphLaunch(graphExecDev_, cs);
        } else if (!diagMode) {
            // 首次：捕获纯管线（无上传节点），实例化后立即执行；
            // 捕获/实例化失败 → 直接发射兜底（捕获模式不执行，必须重跑管线）
            d_grayImage.copyTo(d_inputBuffer, stream);
            // 【WDDM 边界修复】同流前序图仍在飞时紧接 BeginCapture 会触发驱动
            // 崩溃——捕获仅每实例一次，排空等待代价可忽略
            stream.waitForCompletion();
            // 【案件二修复】Global→ThreadLocal（同 separate() 处，跨线程分配竞态）
            cudaError_t ce = cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal);
            if (ce == cudaSuccess) {
                executePipeline(stream, result.timings, /*recordEvents=*/false);
                if (cudaStreamEndCapture(cs, &graphDev_) != cudaSuccess) graphDev_ = nullptr;
            }
            if (graphDev_ &&
                cudaGraphInstantiate(&graphExecDev_, graphDev_, nullptr, nullptr, 0)
                    == cudaSuccess && graphExecDev_) {
                cudaGraphLaunch(graphExecDev_, cs);
            } else {
                executePipeline(stream, result.timings, /*recordEvents=*/false);
            }
        } else {
            // 诊断路径（与 host 版一致：逐核事件＋同步计时）；
            // 【批D·c1 逃生口】SEPGRAPH=0/NOGRAPH=1 → 纯逐发零诊断开销
            if (!graphOff) {
                cudaEventRecord(event_start_, cs);
                d_grayImage.copyTo(d_inputBuffer, stream);   // ⚠ copyTo 处理行距
                cudaEventRecord(event_upload_done_, cs);
                executePipeline(stream, result.timings, /*recordEvents=*/true);
            } else {
                d_grayImage.copyTo(d_inputBuffer, stream);
                executePipeline(stream, result.timings, /*recordEvents=*/false);
            }
        }

        result.success = true;
        result.message = "Separation successful";
        result.qualityFlag = calib::QualityFlag::Normal;
        result.d_laserMask = std::make_shared<cv::cuda::GpuMat>(d_laserFinal);
        result.d_markingPointMask = std::make_shared<cv::cuda::GpuMat>(d_markingFinal);
        result.d_combinedMask = std::make_shared<cv::cuda::GpuMat>(d_structures);
        result.d_step1_binary = std::make_shared<cv::cuda::GpuMat>(d_binary);
        if (params_.dumpAllSteps) {
            result.d_structuresMask = std::make_shared<cv::cuda::GpuMat>(d_structures);
            result.d_laserRaw       = std::make_shared<cv::cuda::GpuMat>(d_laserRaw);
            result.d_survivorMask   = std::make_shared<cv::cuda::GpuMat>(d_survivor);
            result.d_markingRaw     = std::make_shared<cv::cuda::GpuMat>(d_markingRaw);
        }
    } catch (const cv::Exception& e) {
        result.success=false; result.message=std::string("OpenCV: ")+e.what();
        result.qualityFlag=calib::QualityFlag::Degraded;
    } catch (const std::exception& e) {
        result.success=false; result.message=std::string("Err: ")+e.what();
        result.qualityFlag=calib::QualityFlag::Degraded;
    }
    return result;
}
