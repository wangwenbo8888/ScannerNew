#include "laser_cloud_tsdf_cuda_pimpl.h"
#include "common/calib_logging.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace calib {
namespace {

constexpr int64_t kBias = int64_t(1) << 19;          // 20 位有符号字段偏置（坐标 ±524,287 格）
constexpr unsigned long long kKeyMask = (1ull << 60) - 1;
constexpr unsigned long long kLock     = 1ull << 60; // 自旋锁位
constexpr unsigned long long kDead     = 1ull << 63; // 墓碑（擦除后保留占位，不破探测链）
constexpr int   kBlockSize = 256;
constexpr int   kMaxProbe  = 4096;
constexpr float kMaxWeight = 48.0f;                  // 同 Z6 kMaxVoxelWeight
constexpr int   kStopPct   = 95;                     // 占用达此百分比停止新建
constexpr size_t kEraseChunk = 1u << 22;             // 擦除时每批位置数（区域哈希 ≤64 MB、暂存 ≤48 MB）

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

// ---------------- 积分 ----------------
/// 单个角点的读改写（键的锁位自旋）。与 Z6 VoxelTsdfAccumulator::accumulate_ 同口径：
/// 已有槽：同面门 dot<0 拒绝；跨帧加权 w += (wVal−w)·α，法向同式；权重上限 48；帧号去重计 hitFrames。
/// 新键：占用达上限则放弃；否则 CAS 抢空槽初始化。墓碑视同「不是本键」。
__device__ void updateSlot(TsdfParamsDev& p, unsigned long long key, float wVal,
                           float nx, float ny, float nz, float wt) {
    size_t pos = static_cast<size_t>(hashKey(key)) & (p.capacity - 1);
    for (int probe = 0; probe < kMaxProbe; ++probe) {
        const unsigned long long cur = readKey(p.keys, pos);
        if (cur != 0ull && (cur & kDead) == 0 && (cur & kKeyMask) == key) {
            const unsigned long long unlocked = cur & ~kLock;
            if (atomicCAS(&p.keys[pos], unlocked, unlocked | kLock) != unlocked) continue;   // 争用：重读本槽
            float sx, sy, sz; unpackNrm(p.nrm[pos], sx, sy, sz);
            if (sx * nx + sy * ny + sz * nz >= 0.f) {          // 同面门：防薄壁反面污染
                const float wSum = p.wt[pos] + wt;
                const float alpha = wt / wSum;
                p.w[pos] += (wVal - p.w[pos]) * alpha;
                p.nrm[pos] = packNrm(sx + (nx - sx) * alpha, sy + (ny - sy) * alpha, sz + (nz - sz) * alpha);
                p.wt[pos] = fminf(wSum, kMaxWeight);
            }
            if (p.frame[pos] != p.frameId) {
                p.frame[pos] = p.frameId;
                if (p.hits[pos] < 65535) ++p.hits[pos];
            }
            __threadfence();
            atomicAnd(&p.keys[pos], ~kLock);
            return;
        }
        if (cur == 0ull) {
            if (atomicAdd(p.newSlots, 1) >= p.maxSlots) { atomicSub(p.newSlots, 1); return; }
            if (atomicCAS(&p.keys[pos], 0ull, key | kLock) == 0ull) {
                p.w[pos] = wVal; p.wt[pos] = wt; p.nrm[pos] = packNrm(nx, ny, nz);
                p.hits[pos] = 1; p.frame[pos] = p.frameId;
                __threadfence();
                atomicAnd(&p.keys[pos], ~kLock);
                return;
            }
            atomicSub(p.newSlots, 1);                          // 被抢先：让回名额，重读本槽
            --probe;
            continue;
        }
        pos = (pos + 1) & (p.capacity - 1);
    }
}

/// 积分核：每点一线程，写所在格 8 个角（三线性权重；算式逐行镜像 Z6 ingestFrame）
__global__ void integrateKernel(TsdfParamsDev p) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.n) return;
    const double px = p.xyz[3 * i], py = p.xyz[3 * i + 1], pz = p.xyz[3 * i + 2];
    if (!(isfinite(px) && isfinite(py) && isfinite(pz))) return;   // 设备码用 CUDA 的 isfinite（std::isfinite 非 __device__）
    const double wx = p.R[0] * px + p.R[1] * py + p.R[2] * pz + p.t[0];
    const double wy = p.R[3] * px + p.R[4] * py + p.R[5] * pz + p.t[1];
    const double wz = p.R[6] * px + p.R[7] * py + p.R[8] * pz + p.t[2];
    const double nx = p.t[0] - wx, ny = p.t[1] - wy, nz = p.t[2] - wz;   // 指向相机
    const double nl = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (nl < 1e-12) return;
    const float fnx = static_cast<float>(nx / nl), fny = static_cast<float>(ny / nl), fnz = static_cast<float>(nz / nl);
    const double gx = wx * p.invGrid, gy = wy * p.invGrid, gz = wz * p.invGrid;
    const int cx = static_cast<int>(std::floor(gx)), cy = static_cast<int>(std::floor(gy)), cz = static_cast<int>(std::floor(gz));
    const float fx = static_cast<float>(gx - cx), fy = static_cast<float>(gy - cy), fz = static_cast<float>(gz - cz);
    const float wxA[2] = {0.05f + 0.95f * (1.f - fx), 0.05f + 0.95f * fx};
    const float wyA[2] = {0.05f + 0.95f * (1.f - fy), 0.05f + 0.95f * fy};
    const float wzA[2] = {0.05f + 0.95f * (1.f - fz), 0.05f + 0.95f * fz};
    for (int dz = 0; dz <= 1; ++dz) {
        const float oz = (fz - dz) * p.grid;
        for (int dy = 0; dy <= 1; ++dy) {
            const float oy = (fy - dy) * p.grid;
            const float wyz = wyA[dy] * wzA[dz];
            for (int dx = 0; dx <= 1; ++dx) {
                const float ox = (fx - dx) * p.grid;
                updateSlot(p, packKey(cx + dx, cy + dy, cz + dz), ox * fnx + oy * fny + oz * fnz,
                           fnx, fny, fnz, wxA[dx] * wyz);
            }
        }
    }
}

// ---------------- 提取 ----------------
/// 查角点 (x,y,z) 的 w：存在且非墓碑 → true（读者不取锁：积分线程持锁写入的 w 可能略旧，预览可接受）。
/// 墓碑视同「不是本键」、继续探测——擦除后重扫会在更靠后的空槽重建同键活槽；遇到墓碑就判「找不到」
/// 会让擦除过的区域在本会话里永远出不了表面点（261226 三期全切实施中发现：07 门控用例
/// PauseResumeKeepsChainAlive「删除定案→重扫，球内只剩 4 点」；人工「可以改」后修）
__device__ __forceinline__ bool lookupW(const TsdfParamsDev& p, int x, int y, int z, float& w) {
    const unsigned long long key = packKey(x, y, z);
    size_t pos = static_cast<size_t>(hashKey(key)) & (p.capacity - 1);
    for (int probe = 0; probe < kMaxProbe; ++probe) {
        const unsigned long long cur = readKey(p.keys, pos);
        if (cur == 0ull) return false;
        if ((cur & kKeyMask) == key && !(cur & kDead)) {
            w = p.w[pos];
            return true;
        }
        pos = (pos + 1) & (p.capacity - 1);
    }
    return false;
}

/// 提取核：每槽一线程；过权重/命中门 → 沿 +x/+y/+z 找符号相反的有效邻角 → 棱上零交叉点；
/// 法线＝−∇w 归一：积分式 w＝dot(点−角点, 朝相机方向)（同 Z6 ingestFrame）⇒ 相机侧 w<0、
/// 远离相机 w 增大，故朝外（朝相机）＝w 减小方向＝负梯度；邻角缺席时单侧差分。
/// 每条棱只归下标角点所有 → 每个零交叉恰出 1 点；输出超 maxSurfacePoints 的部分丢弃并计数。
__global__ void extractKernel(TsdfParamsDev p, float* outXyz, float* outNrm, int cap, int* count) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.capacity) return;
    const unsigned long long cur = readKey(p.keys, i);
    if (cur == 0ull || (cur & kDead)) return;
    if (p.wt[i] < p.minWeight || p.hits[i] < p.minHits) return;
    int x, y, z; unpackKey(cur & kKeyMask, x, y, z);
    const float wc = p.w[i];
    float wpx, wmx, wpy, wmy, wpz, wmz;
    const bool hpx = lookupW(p, x + 1, y, z, wpx), hmx = lookupW(p, x - 1, y, z, wmx);
    const bool hpy = lookupW(p, x, y + 1, z, wpy), hmy = lookupW(p, x, y - 1, z, wmy);
    const bool hpz = lookupW(p, x, y, z + 1, wpz), hmz = lookupW(p, x, y, z - 1, wmz);
    const float gx = (hpx && hmx) ? 0.5f * (wpx - wmx) : (hpx ? (wpx - wc) : (hmx ? (wc - wmx) : 0.f));
    const float gy = (hpy && hmy) ? 0.5f * (wpy - wmy) : (hpy ? (wpy - wc) : (hmy ? (wc - wmy) : 0.f));
    const float gz = (hpz && hmz) ? 0.5f * (wpz - wmz) : (hpz ? (wpz - wc) : (hmz ? (wc - wmz) : 0.f));
    const float gl = sqrtf(gx * gx + gy * gy + gz * gz);
    if (gl < 1e-12f) return;
    const float nx = -gx / gl, ny = -gy / gl, nz = -gz / gl;   // 负梯度＝朝相机＝朝外
    auto emit = [&](float X, float Y, float Z) {
        const int idx = atomicAdd(count, 1);
        if (idx < cap) {
            outXyz[3 * idx] = X * p.grid; outXyz[3 * idx + 1] = Y * p.grid; outXyz[3 * idx + 2] = Z * p.grid;
            outNrm[3 * idx] = nx; outNrm[3 * idx + 1] = ny; outNrm[3 * idx + 2] = nz;
        }
    };
    if (hpx && wc * wpx < 0.f) emit(x + wc / (wc - wpx), static_cast<float>(y), static_cast<float>(z));
    if (hpy && wc * wpy < 0.f) emit(static_cast<float>(x), y + wc / (wc - wpy), static_cast<float>(z));
    if (hpz && wc * wpz < 0.f) emit(static_cast<float>(x), static_cast<float>(y), z + wc / (wc - wpz));
}

// ---------------- 区域擦除 ----------------
/// 区域位置量化到当前格 → 去重进区域哈希（开放寻址，键＝packKey）
__global__ void buildRegionKernel(const float* xyz, int n, double invGrid,
                                   unsigned long long* rk, size_t rc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double px = xyz[3 * i], py = xyz[3 * i + 1], pz = xyz[3 * i + 2];
    if (!(isfinite(px) && isfinite(py) && isfinite(pz))) return;
    const unsigned long long key = packKey(static_cast<int>(std::llround(px * invGrid)),
                                            static_cast<int>(std::llround(py * invGrid)),
                                            static_cast<int>(std::llround(pz * invGrid)));
    size_t pos = static_cast<size_t>(hashKey(key)) & (rc - 1);
    for (int probe = 0; probe < kMaxProbe; ++probe) {
        const unsigned long long cur = readKey(rk, pos);
        if (cur == key) return;
        if (cur == 0ull) { if (atomicCAS(&rk[pos], 0ull, key) == 0ull) return; continue; }
        pos = (pos + 1) & (rc - 1);
    }
}
__device__ __forceinline__ bool regionHas(const unsigned long long* rk, size_t rc, int x, int y, int z) {
    const unsigned long long key = packKey(x, y, z);
    size_t pos = static_cast<size_t>(hashKey(key)) & (rc - 1);
    for (int probe = 0; probe < kMaxProbe; ++probe) {
        const unsigned long long cur = readKey(rk, pos);
        if (cur == 0ull) return false;
        if (cur == key) return true;
        pos = (pos + 1) & (rc - 1);
    }
    return false;
}
/// 擦除核：槽自身或 ±reach 轴向邻角落在区域集 → 置墓碑（保留键位，不破探测链；降档时自然清除）。
/// 置墓碑要与积分线程的锁位互斥：对方持锁时自旋重读（锁只 held 几条指令），不静默漏擦。
__global__ void eraseKernel(TsdfParamsDev p, const unsigned long long* rk, size_t rc, int reach, int* removed) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.capacity) return;
    const unsigned long long cur = readKey(p.keys, i);
    if (cur == 0ull || (cur & kDead)) return;
    int x, y, z; unpackKey(cur & kKeyMask, x, y, z);
    bool hit = regionHas(rk, rc, x, y, z);
    static constexpr int kDirs[6][3] = {{-1,0,0},{1,0,0},{0,-1,0},{0,1,0},{0,0,-1},{0,0,1}};
    for (int r = 1; r <= reach && !hit; ++r)
        for (int d = 0; d < 6 && !hit; ++d)
            hit = regionHas(rk, rc, x + kDirs[d][0] * r, y + kDirs[d][1] * r, z + kDirs[d][2] * r);
    if (!hit) return;
    unsigned long long c = cur;
    for (;;) {
        if (c & kDead) return;                                   // 已被并发擦除
        if (!(c & kLock) && atomicCAS(&p.keys[i], c, c | kDead) == c) { atomicAdd(removed, 1); return; }
        c = readKey(p.keys, i);                                  // 积分线程持锁中：等它放锁
    }
}

// ---------------- 降档（合并式） ----------------
/// 降档合并核（pass 0..3）：每个旧角点向它 ±1 细格范围内的粗格点「投稿」（粗格点坐标×2 即旧坐标）。
/// 每轴候选：h＝v>>1（floor）恒为候选，偏移 0（偶）或 −1（奇）；奇数再加 h+1（偏移 +1）；偶数无第二候选
///（kNone＝99，三轴偏移绝对值之和永不为 0..3）。pass k 只投「偏移绝对值之和＝k」的候选：先精确位、
/// 再距离 1/2/3——只写空槽（CAS），更近的投稿先占，远者见同键即止。w 以 mm 计原样搬（位置误差 ≤ 半个粗格）。
/// 为什么不是纯抽取偶数角点：贴着格点层的平面（如放平的上表面）两个角点层恰是一奇一偶，
/// 纯抽取只剩一层、没有符号翻转，整面消失；合并保证窄带两侧都有采样。墓碑不搬（顺带清掉）。
__global__ void mergeKernel(TsdfParamsDev p, unsigned long long* nk, float* nw, float* nwt,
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

} // namespace

// ============================================================
// Impl — 构造 / 分配 / 析构
// ============================================================
LaserCloudTsdfCuda::Impl::Impl(const LaserCloudTsdfCUDAParams& p) : params_(p) {
    params_.validate();
    grid_ = params_.voxelSize; invGrid_ = 1.0 / grid_;
    cap_ = params_.slotCount;
    // 显存余量预检：表＋提取缓冲，再留 25%
    {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            cudaGetLastError();
            throw std::runtime_error("LaserCloudTsdfCuda: no CUDA device");
        }
        size_t freeB = 0, totalB = 0;
        const size_t needB = cap_ * 26 + params_.maxSurfacePoints * 24 + 64;
        if (cudaMemGetInfo(&freeB, &totalB) != cudaSuccess || freeB < needB + needB / 4) {
            cudaGetLastError();
            throw std::runtime_error("LaserCloudTsdfCuda: not enough free VRAM (need ~"
                                     + std::to_string(needB >> 20) + " MB, free ~"
                                     + std::to_string(freeB >> 20) + " MB)");
        }
    }
    auto chk = [&](cudaError_t e, const char* what) {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string("LaserCloudTsdfCuda: ") + what + ": " + cudaGetErrorString(e));
    };
    chk(cudaMalloc(&d_keys_,  cap_ * sizeof(unsigned long long)), "alloc keys");
    chk(cudaMalloc(&d_w_,     cap_ * sizeof(float)), "alloc w");
    chk(cudaMalloc(&d_wt_,    cap_ * sizeof(float)), "alloc wt");
    chk(cudaMalloc(&d_nrm_,   cap_ * sizeof(unsigned int)), "alloc nrm");
    chk(cudaMalloc(&d_hits_,  cap_ * sizeof(unsigned short)), "alloc hits");
    chk(cudaMalloc(&d_frame_, cap_ * sizeof(unsigned int)), "alloc frame");
    chk(cudaMalloc(&d_sx_,    params_.maxSurfacePoints * 3 * sizeof(float)), "alloc surface xyz");
    chk(cudaMalloc(&d_sn_,    params_.maxSurfacePoints * 3 * sizeof(float)), "alloc surface nrm");
    chk(cudaMalloc(&d_stats_, 4 * sizeof(int)), "alloc stats");
    chk(cudaHostAlloc(&h_stats_, 4 * sizeof(int), cudaHostAllocDefault), "alloc stats host");
    // 任一步抛出 → 析构函数不会运行（对象未构造完成）→ 此处自行回收
    struct Rollback {
        Impl* self;
        ~Rollback() { if (std::uncaught_exceptions()) self->freeAll(); }
    } rollback{this};
    clear(0);
    CALIB_LOG_INFO("LaserCloudTsdfCuda initialized (grid={}mm slots={} {}MB surfaceCap={})",
                   grid_, cap_, cap_ * 26 / (1024 * 1024), params_.maxSurfacePoints);
}
LaserCloudTsdfCuda::Impl::~Impl() {
    cudaDeviceSynchronize();
    freeAll();
}
void LaserCloudTsdfCuda::Impl::freeAll() noexcept {
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f(d_keys_); f(d_w_); f(d_wt_); f(d_nrm_); f(d_hits_); f(d_frame_); f(d_sx_); f(d_sn_); f(d_stats_);
    if (h_stats_) { cudaFreeHost(h_stats_); h_stats_ = nullptr; }
}
void LaserCloudTsdfCuda::Impl::fillParams(TsdfParamsDev& p) const {
    p.keys = d_keys_; p.w = d_w_; p.wt = d_wt_; p.nrm = d_nrm_; p.hits = d_hits_; p.frame = d_frame_;
    p.capacity = cap_; p.grid = static_cast<float>(grid_); p.invGrid = static_cast<float>(invGrid_);
    p.minWeight = params_.minWeight; p.minHits = params_.minHitFrames; p.newSlots = d_stats_;
    p.maxSlots = static_cast<int>(cap_ * kStopPct / 100);
}

// ============================================================
// ExecuteDeferred / Finish
// ============================================================
LaserCloudTsdfCudaResult LaserCloudTsdfCuda::Impl::executeDeferred(const cv::cuda::GpuMat& xyz,
                                                                   const cv::Matx33d& R,
                                                                   const cv::Vec3d& T, cudaStream_t s) {
    LaserCloudTsdfCudaResult r;
    if (xyz.empty() || xyz.rows != 1 || xyz.type() != CV_32FC3 || xyz.cols > 1 << 24) {
        r.message = "xyz must be 1 x n CV_32FC3 (n < 16M)";
        return r;
    }
    const int n = static_cast<int>(xyz.cols);
    TsdfParamsDev p; fillParams(p);
    p.xyz = xyz.ptr<float>(); p.n = n;
    for (int k = 0; k < 9; ++k) p.R[k] = R.val[k];
    p.t[0] = T[0]; p.t[1] = T[1]; p.t[2] = T[2];
    p.frameId = ++frameId_;
    // 只清/只回读本帧新建数那 4 字节：统计缓冲的 [1][2][3] 归采集线程的提取/擦除/降档所有，
    // 两条流无序——整块清零会盖掉并发提取的计数
    if (cudaMemsetAsync(d_stats_, 0, sizeof(int), s) != cudaSuccess) {
        cudaGetLastError(); r.message = "memset failed"; return r;
    }
    const int grid = (n + kBlockSize - 1) / kBlockSize;
    integrateKernel<<<grid, kBlockSize, 0, s>>>(p);
    if (cudaMemcpyAsync(h_stats_, d_stats_, sizeof(int), cudaMemcpyDeviceToHost, s) != cudaSuccess) {
        cudaGetLastError(); r.message = "D2H failed"; return r;
    }
    pending_ = true; pendStream_ = s; pendInput_ = n; pendT0_ = std::chrono::steady_clock::now();
    r.success = true; r.message = "Deferred"; r.inputCount = n;
    return r;
}
LaserCloudTsdfCudaResult LaserCloudTsdfCuda::Impl::finish() {
    LaserCloudTsdfCudaResult r;
    if (!pending_) { r.message = "no pending frame"; return r; }
    if (cudaStreamSynchronize(pendStream_) != cudaSuccess) {
        cudaGetLastError(); pending_ = false; r.message = "stream sync failed"; return r;
    }
    pending_ = false;
    const int newSlots = h_stats_[0];
    inUse_ += static_cast<size_t>(std::max(0, newSlots));
    r.success = true; r.message = "Frame tsdf completed (CUDA)";
    r.inputCount = pendInput_; r.newSlotCount = newSlots; r.capacity = cap_;
    // 自适应降档：活槽数超过 regridLoad×容量 → 格长×2（到 maxVoxelSize 为止）。融合流已排干，
    // 降档核在同一条流上跑；采集线程的提取/擦除与本段经 mtx_ 互斥
    if (inUse_ > static_cast<size_t>(params_.regridLoad * static_cast<double>(cap_))
        && grid_ + 1e-9 < static_cast<double>(params_.maxVoxelSize)) {
        if (regrid_(pendStream_)) r.regridHappened = true;
    }
    if (inUse_ * 100 >= cap_ * static_cast<size_t>(kStopPct)) {
        r.tableFull = true;
        if (!tableFullWarned_) {
            tableFullWarned_ = true;
            CALIB_LOG_WARN("tsdf table full at grid {}mm: {} slots in use -- new voxels are dropped",
                           grid_, inUse_.load(std::memory_order_relaxed));
        }
    }
    r.slotCountInUse = inUse_;
    r.voxelSizeAfter = static_cast<float>(grid_);
    r.totalTimeMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pendT0_).count();
    return r;
}
void LaserCloudTsdfCuda::Impl::clear(cudaStream_t s) {
    std::lock_guard<std::mutex> lk(mtx_);     // 与提取/擦除/降档互斥（它们持有设备指针在流上跑）
    cudaMemsetAsync(d_keys_,  0, cap_ * sizeof(unsigned long long), s);
    cudaMemsetAsync(d_hits_,  0, cap_ * sizeof(unsigned short), s);
    cudaMemsetAsync(d_stats_, 0, 4 * sizeof(int), s);
    cudaStreamSynchronize(s);
    inUse_ = 0; surfaceCount_ = 0; tableFullWarned_ = false;
    grid_ = params_.voxelSize; invGrid_ = 1.0 / grid_;
    pending_ = false;
}

// ============================================================
// 提取＋下载（采集线程；与降档/擦除互斥——它们会换设备指针）
// ============================================================
ResultStatus LaserCloudTsdfCuda::Impl::extractAndDownload(std::vector<float>& xyz, std::vector<float>* nrm,
                                                           cudaStream_t s) {
    std::lock_guard<std::mutex> lk(mtx_);
    xyz.clear();
    if (nrm) nrm->clear();
    surfaceCount_.store(0, std::memory_order_relaxed);
    const int cap = static_cast<int>(params_.maxSurfacePoints);
    int nAll = 0;
    if (!extractCountCore_(s, cap, nAll)) return ResultStatus::fail("tsdf extract: sync failed");
    const int n = std::min(nAll, cap);
    if (n > 0) {
        xyz.resize(static_cast<size_t>(n) * 3);
        if (cudaMemcpyAsync(xyz.data(), d_sx_, xyz.size() * sizeof(float), cudaMemcpyDeviceToHost, s) != cudaSuccess) {
            cudaGetLastError(); xyz.clear(); return ResultStatus::fail("tsdf extract: D2H xyz failed");
        }
        if (nrm) {
            nrm->resize(xyz.size());
            if (cudaMemcpyAsync(nrm->data(), d_sn_, nrm->size() * sizeof(float), cudaMemcpyDeviceToHost, s) != cudaSuccess) {
                cudaGetLastError(); xyz.clear(); nrm->clear(); return ResultStatus::fail("tsdf extract: D2H nrm failed");
            }
        }
        if (cudaStreamSynchronize(s) != cudaSuccess) {
            cudaGetLastError(); xyz.clear(); if (nrm) nrm->clear(); return ResultStatus::fail("tsdf extract: D2H sync failed");
        }
    }
    surfaceCount_.store(static_cast<size_t>(n), std::memory_order_relaxed);
    if (nAll > cap)
        CALIB_LOG_WARN("tsdf surface points truncated: {} > cap {} (grid {}mm)", nAll, cap, grid_);
    return ResultStatus::ok();
}

// 提取共用段（调用方持 mtx_）。统计缓冲只清/只回读 [1]（表面点数）那 4 字节：[0] 归融合线程、
// [2][3] 归擦除/降档，两条流无序。cap＝可写表面点上限；只计数路径传 0——核仍逐点累加计数但一个点都不写。
bool LaserCloudTsdfCuda::Impl::extractCountCore_(cudaStream_t s, int cap, int& nOut) {
    TsdfParamsDev p; fillParams(p);
    if (cudaMemsetAsync(d_stats_ + 1, 0, sizeof(int), s) != cudaSuccess) {
        cudaGetLastError(); return false;
    }
    const int grid = static_cast<int>((cap_ + kBlockSize - 1) / kBlockSize);
    extractKernel<<<grid, kBlockSize, 0, s>>>(p, d_sx_, d_sn_, cap, d_stats_ + 1);
    if (cudaMemcpyAsync(h_stats_ + 1, d_stats_ + 1, sizeof(int), cudaMemcpyDeviceToHost, s) != cudaSuccess
        || cudaStreamSynchronize(s) != cudaSuccess) {
        cudaGetLastError(); return false;
    }
    nOut = h_stats_[1];
    return true;
}

// 只计数提取（261222）：点云层隐藏期给点数读数做节流刷新——扫全表、D2H 仅 4 字节，不产出点、不动提取缓冲。
ResultStatus LaserCloudTsdfCuda::Impl::extractSurfaceCount(size_t& count, cudaStream_t s) {
    std::lock_guard<std::mutex> lk(mtx_);
    count = 0;
    int nAll = 0;
    if (!extractCountCore_(s, 0, nAll)) return ResultStatus::fail("tsdf extract: sync failed");
    const size_t n = static_cast<size_t>(std::min(nAll, static_cast<int>(params_.maxSurfacePoints)));
    count = n;
    surfaceCount_.store(n, std::memory_order_relaxed);   // 与全量提取同口径：不超过缓冲上限的可取点数
    return ResultStatus::ok();
}

// ============================================================
// 区域擦除（定案）：分批建区域哈希 → 擦除核置墓碑
// ============================================================
size_t LaserCloudTsdfCuda::Impl::eraseRegions(const std::vector<float>& worldXyz, float tolMm, cudaStream_t s) {
    std::lock_guard<std::mutex> lk(mtx_);
    const size_t n = worldXyz.size() / 3;
    if (n == 0 || inUse_.load(std::memory_order_relaxed) == 0) return 0;
    const int reach = (tolMm > grid_ * 1.25) ? 2 : 1;          // 同 VoxelTsdfAccumulator::eraseNear
    const size_t tableGrid = (cap_ + kBlockSize - 1) / kBlockSize;
    size_t removedTotal = 0;
    for (size_t off = 0; off < n; off += kEraseChunk) {
        const size_t m = std::min(kEraseChunk, n - off);
        size_t rc = 4096;
        while (rc < m * 2) rc <<= 1;                            // 2× 容量、2 的幂
        unsigned long long* rk = nullptr;
        float* rp = nullptr;
        if (cudaMalloc(&rk, rc * sizeof(unsigned long long)) != cudaSuccess
            || cudaMalloc(&rp, m * 3 * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            if (rk) cudaFree(rk);
            if (rp) cudaFree(rp);
            CALIB_LOG_WARN("tsdf eraseRegions: alloc failed -- region not erased ({} of {} positions done)", off, n);
            break;
        }
        cudaMemcpyAsync(rp, worldXyz.data() + off * 3, m * 3 * sizeof(float), cudaMemcpyHostToDevice, s);
        cudaMemsetAsync(rk, 0, rc * sizeof(unsigned long long), s);
        cudaMemsetAsync(d_stats_ + 2, 0, sizeof(int), s);
        buildRegionKernel<<<static_cast<int>((m + kBlockSize - 1) / kBlockSize), kBlockSize, 0, s>>>(
            rp, static_cast<int>(m), invGrid_, rk, rc);
        TsdfParamsDev p; fillParams(p);
        eraseKernel<<<static_cast<int>(tableGrid), kBlockSize, 0, s>>>(p, rk, rc, reach, d_stats_ + 2);
        const bool ok = cudaMemcpyAsync(h_stats_ + 2, d_stats_ + 2, sizeof(int), cudaMemcpyDeviceToHost, s) == cudaSuccess
                     && cudaStreamSynchronize(s) == cudaSuccess;
        cudaFree(rp);
        cudaFree(rk);
        if (!ok) {
            cudaGetLastError();
            CALIB_LOG_WARN("tsdf eraseRegions: sync failed ({} of {} positions done)", off, n);
            break;
        }
        removedTotal += static_cast<size_t>(std::max(0, h_stats_[2]));
    }
    // 活槽数减去擦除数：CAS 循环（融合线程可能并发地在本帧 Finish 里 += 新建数，不能读改写丢更新）
    {
        size_t cur = inUse_.load(std::memory_order_relaxed);
        for (;;) {
            const size_t next = cur - std::min(cur, removedTotal);
            if (inUse_.compare_exchange_weak(cur, next, std::memory_order_relaxed)) break;
        }
    }
    return removedTotal;
}

// ============================================================
// 降档（融合线程，Finish 内；流 s＝融合流，此时已排干）：格长×2；合并式（见 mergeKernel 注）
// ============================================================
bool LaserCloudTsdfCuda::Impl::regrid_(cudaStream_t s) {
    std::lock_guard<std::mutex> lk(mtx_);
    unsigned long long* nk = nullptr;
    float* nw = nullptr;
    float* nwt = nullptr;
    unsigned int* nnm = nullptr;
    unsigned short* nh = nullptr;
    unsigned int* nf = nullptr;
    const size_t needB = cap_ * 26;
    {   // 余量预检：降档期间新旧两套并存，再留 25%
        size_t freeB = 0, totalB = 0;
        if (cudaMemGetInfo(&freeB, &totalB) != cudaSuccess || freeB < needB + needB / 4) {
            cudaGetLastError();
            CALIB_LOG_WARN("tsdf regrid skipped: not enough free VRAM (need ~{} MB) -- keep grid {}mm",
                           needB >> 20, grid_);
            return false;
        }
    }
    const bool ok = cudaMalloc(&nk,  cap_ * sizeof(unsigned long long)) == cudaSuccess
                 && cudaMalloc(&nw,  cap_ * sizeof(float)) == cudaSuccess
                 && cudaMalloc(&nwt, cap_ * sizeof(float)) == cudaSuccess
                 && cudaMalloc(&nnm, cap_ * sizeof(unsigned int)) == cudaSuccess
                 && cudaMalloc(&nh,  cap_ * sizeof(unsigned short)) == cudaSuccess
                 && cudaMalloc(&nf,  cap_ * sizeof(unsigned int)) == cudaSuccess;
    auto releaseNew = [&]() {
        if (nk) cudaFree(nk);
        if (nw) cudaFree(nw);
        if (nwt) cudaFree(nwt);
        if (nnm) cudaFree(nnm);
        if (nh) cudaFree(nh);
        if (nf) cudaFree(nf);
    };
    if (!ok) {
        cudaGetLastError();
        releaseNew();
        CALIB_LOG_WARN("tsdf regrid failed: allocation -- keep grid {}mm", grid_);
        return false;
    }
    cudaMemsetAsync(nk, 0, cap_ * sizeof(unsigned long long), s);
    cudaMemsetAsync(d_stats_ + 3, 0, sizeof(int), s);
    TsdfParamsDev p; fillParams(p);
    const int grid = static_cast<int>((cap_ + kBlockSize - 1) / kBlockSize);
    for (int pass = 0; pass < 4; ++pass)          // 精确位 → 距离 1 → 2 → 3（近者先占）
        mergeKernel<<<grid, kBlockSize, 0, s>>>(p, nk, nw, nwt, nnm, nh, nf, d_stats_ + 3, pass);
    const bool rbOk = cudaMemcpyAsync(h_stats_ + 3, d_stats_ + 3, sizeof(int), cudaMemcpyDeviceToHost, s) == cudaSuccess
                   && cudaStreamSynchronize(s) == cudaSuccess;
    if (!rbOk || h_stats_[3] <= 0) {
        // 读不回计数／新表为空：无法确认新表完整 → 放弃降档，保留旧表
        cudaGetLastError();
        releaseNew();
        CALIB_LOG_WARN("tsdf regrid aborted: {} -- keep grid {}mm",
                       rbOk ? "merged table empty" : "count read-back failed", grid_);
        return false;
    }
    cudaFree(d_keys_); cudaFree(d_w_); cudaFree(d_wt_); cudaFree(d_nrm_); cudaFree(d_hits_); cudaFree(d_frame_);
    d_keys_ = nk; d_w_ = nw; d_wt_ = nwt; d_nrm_ = nnm; d_hits_ = nh; d_frame_ = nf;
    const double oldGrid = grid_;
    const size_t oldUse = inUse_.load(std::memory_order_relaxed);
    grid_ *= 2.0;
    invGrid_ = 1.0 / grid_;
    inUse_.store(static_cast<size_t>(h_stats_[3]), std::memory_order_relaxed);
    tableFullWarned_ = false;
    CALIB_LOG_WARN("tsdf regrid: grid {}->{}mm, slots {}->{} (cap {}) -- scanning cloud continues at a coarser grid",
                   oldGrid, grid_, oldUse, inUse_.load(std::memory_order_relaxed), cap_);
    return true;
}

} // namespace calib
