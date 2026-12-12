// ============================================================================
// vfg_fuse.cu — 【M1 Task 7＋Task 9＋Task 10】K0 变换＋K1 泼溅出票（合核
//               实现）＋K3b 段内秩中位核（warp/block bitonic＋秩选择）
//               ＋K5 场更新核（CAS 占槽＋单写 float 递推——applyVotes）
// ============================================================================
// 裁定：K0/K1 合核——world(float3) 无后续消费者（K2 起消费票据流），合核省
// 一次 12B/点 global 往返；bit-exact 链不受影响——K0 的 float 窄转输出契约
// 在寄存器内显式完成后再提升 double，与 CPU world 数组落盘再读回的语义
// 逐位同（parity 单测锁定）。
//
// 线程组织（设计口径）：1 点/线程；内层 dz,dy,dx∈[−r,r]（枚举序与 CPU
// :74-76 的集合等价即可——票序无关性由 K2 排序保证）。两遍窗口法：
//   pass1 数票 → 块内 shared atomicAdd 归约（返回值＝线程独占前缀）→
//   每块一笔 atomicAdd(d_count)（u32）领全局基址 → pass2 重算写票。
// IEEE 决定性（-fmad=false＋__d*_rn 左结合）保证两遍判定逐位同——计数与
// 写数严格一致。
//
// 溢出纪律：pass2 写槽 ≥cap → atomicOr(d_error, kSplatErrOverflow) 哨兵
// （粘性硬错——host poll 聚合后拒载，绝不静默）。
//
// 发射纪律：全部 host 接口同步语义（默认流＋返回前 D2H poll）——沿
// vfg_table.cu 先例；分配全检＋粘性错误位（不 throw）。
// 字符串字面量一律 ASCII（nvcc DBCS 坑——中文只进注释，Task 6 实证）。
// ============================================================================
#include "vfg_fuse.h"
#include "vfg_math.h"
#include "vfg_table.cuh"  // vfgPackKey（设备原语，Task 6 交付）

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "common/calib_logging.h"

CALIB_DEFINE_LOG_TAG(09, VfgFuse)

namespace vfg {
namespace {

constexpr int kBlock = 256;

/// 全检助手：失败＝log（调用方置 sticky 位）——vfg_table.cu 同款纪律
bool cudaOk(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        CALIB_LOG_ERROR("{}: {}", what, cudaGetErrorString(e));
        return false;
    }
    return true;
}

unsigned gridOf(size_t n) {  // n≥1 契约（调用方已处理 n==0）
    return unsigned((n + kBlock - 1) / kBlock);
}

/// 设备侧帧参数（kernel 实参传值＝H2D；host 由 SplatParams 逐字段 CPU
/// 同款 double 表达式派生一次）
struct SplatDevParams {
    double R[9];
    double t[3];
    double grid;     // 窗数学口径：double(grid_size float)（float 提升值）
    double tau;      // trunc 原值（double，不经 float——与 grid 不同源！）
    double tau2;     // tau*tau（:68 右侧独立子表达式，可预乘）
    double latWin2;  // (1.5*grid)*(1.5*grid)（:76）
    int r;           // (int)ceil(tau/grid)+1（:70/:120）
};

/// :62-85 —— 单偏移窗口判定（pass1 数票/pass2 写票共用——两遍逐位同的
/// 单一事实源）。通过＝true 且 alongOut 带出 :83 视线投影。
__device__ __forceinline__ bool windowPass(int dx, int dy, int dz, int cx,
                                           int cy, int cz, double wx,
                                           double wy, double wz, double ux,
                                           double uy, double uz,
                                           const SplatDevParams& par,
                                           double& alongOut) {
    if (vfgSphereReject(dx * dx + dy * dy + dz * dz, par.grid, par.tau2))
        return false;  // :77 球窗（严格大于跳过）
    const double rx = vfgDelta(vfgVoxelCenter(cx, dx, par.grid), wx);  // :79-82
    const double ry = vfgDelta(vfgVoxelCenter(cy, dy, par.grid), wy);
    const double rz = vfgDelta(vfgVoxelCenter(cz, dz, par.grid), wz);
    const double along = vfgAlong(rx, ry, rz, ux, uy, uz);  // :83
    const double lat2 = vfgLat2(rx, ry, rz, along);         // :84
    if (vfgLateralReject(lat2, par.latWin2)) return false;  // :85 横向窗
    alongOut = along;
    return true;
}

/// K0＋K1 合核（1 点/线程；两遍窗口法）。
/// ⚠ 无提前 return 直至末尾 __syncthreads 之后——块内全员到达同步点
/// （跳点/越界线程以 ok=false 旁观，防止发散同步 UB）。
__global__ void splatKernel(const float* __restrict__ pts, size_t n,
                            SplatDevParams par, Ticket* __restrict__ out,
                            unsigned cap, unsigned* __restrict__ d_count,
                            uint32_t* __restrict__ d_error) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    __shared__ unsigned s_n;
    __shared__ unsigned s_base;
    if (threadIdx.x == 0) s_n = 0;
    __syncthreads();

    // ===== K0 :367-371 —— world＝float(R·p) 逐分量（无 t；左结合）=====
    float wfx = 0.0f, wfy = 0.0f, wfz = 0.0f;
    if (i < n) {
        wfx = vfgRotRow(par.R[0], par.R[1], par.R[2], pts[3 * i],
                        pts[3 * i + 1], pts[3 * i + 2]);
        wfy = vfgRotRow(par.R[3], par.R[4], par.R[5], pts[3 * i],
                        pts[3 * i + 1], pts[3 * i + 2]);
        wfz = vfgRotRow(par.R[6], par.R[7], par.R[8], pts[3 * i],
                        pts[3 * i + 1], pts[3 * i + 2]);
    }
    // ===== :63-73 —— w=world+t；u=w−t；归一；c=floor(w/grid) =====
    bool ok = i < n;
    double wx = 0.0, wy = 0.0, wz = 0.0;
    double ux = 0.0, uy = 0.0, uz = 0.0;
    int cx = 0, cy = 0, cz = 0;
    if (ok) {
        wx = vfgWorldPlusT(wfx, par.t[0]);  // :63
        wy = vfgWorldPlusT(wfy, par.t[1]);  // :64
        wz = vfgWorldPlusT(wfz, par.t[2]);  // :65
        ux = vfgWorldMinusT(wx, par.t[0]);  // :66
        uy = vfgWorldMinusT(wy, par.t[1]);
        uz = vfgWorldMinusT(wz, par.t[2]);
        const double ul = vfgRayNorm(ux, uy, uz);  // :67
        if (ul < 1e-12) {
            ok = false;  // :68 跳点（CPU continue——无票）
        } else {
            ux = vfgDivRay(ux, ul);  // :69（三处独立除法，禁乘逆）
            uy = vfgDivRay(uy, ul);
            uz = vfgDivRay(uz, ul);
        }
        cx = vfgFloorCell(wx, par.grid);  // :71
        cy = vfgFloorCell(wy, par.grid);  // :72
        cz = vfgFloorCell(wz, par.grid);  // :73
    }

    // ===== K1 pass1 :74-85 —— 数票（判定与 CPU 逐位同；只数不写）=====
    unsigned my = 0;
    if (ok) {
        double along = 0.0;
        for (int dz = -par.r; dz <= par.r; ++dz)
            for (int dy = -par.r; dy <= par.r; ++dy)
                for (int dx = -par.r; dx <= par.r; ++dx)
                    if (windowPass(dx, dy, dz, cx, cy, cz, wx, wy, wz, ux, uy,
                                   uz, par, along))
                        ++my;
    }
    const unsigned mine = atomicAdd(&s_n, my);  // 块内独占前缀
    __syncthreads();
    if (threadIdx.x == 0)
        s_base = atomicAdd(d_count, s_n);  // 每块一笔全局基址（u32）
    __syncthreads();
    const unsigned base = s_base;

    // ===== pass2 :74-90 —— 重算写票＋溢出哨兵（此后再无 __syncthreads，
    // 溢出提前 return 安全）=====
    if (ok) {
        unsigned slot = base + mine;
        double along = 0.0;
        for (int dz = -par.r; dz <= par.r; ++dz)
            for (int dy = -par.r; dy <= par.r; ++dy)
                for (int dx = -par.r; dx <= par.r; ++dx) {
                    if (!windowPass(dx, dy, dz, cx, cy, cz, wx, wy, wz, ux, uy,
                                    uz, par, along))
                        continue;
                    if (slot >= cap) {  // 溢出哨兵（粘性硬错，绝不静默）
                        atomicOr(d_error, unsigned(kSplatErrOverflow));
                        return;
                    }
                    out[slot].key =
                        vfgPackKey(cx + dx, cy + dy, cz + dz);  // :90 键
                    out[slot].sdf =
                        static_cast<float>(vfgClampSdf(along, par.tau));  // :89
                    out[slot]._pad = 0u;
                    ++slot;
                }
    }
}

// ============================================================
// 【M1 Task 9】K3b —— 段内秩中位核（纯 float 域比较）
// ============================================================
//
// 裁定（比较域）：排序路径（warp/shared bitonic）用 float 域直接比较
// （fminf/fmaxf）——标准 u32 位变换虽可借整型网排序，但引入变换/逆变换
// bug 面；float 比较语义即 CPU nth_element 语义，直白无面。唯 >1024 秩
// 选择路径以 segF2U 的 u32 单调映射作位型全序（兼二分格点与 ±0 并列的
// 位型破并列——见该路径注释）。bitonic 路径 ±0 并列由 fmin/fmax 择一
// （生产不触发）；注入流对拍含 −0.0 时两路径可能异位型——以秩路径位型
// 序为 canonical。
//
// 确定性论证：median＝秩统计量（段值多重集的函数——与段内并列序/输入
// 乱序无关，K2 stable 排序契约的消费端）；warp/shared bitonic 为定长比较
// 网络（控制流不依赖数据）；秩选择为整数域二分（≤32 轮，格点唯一）；
// 每段单写者写 votes[s]——全程无原子、无调度序依赖。
//
// 路径分工（段长 len；两核全段表发射、按 len 早退——空 warp/块成本＝
// 一次 16B 装载，段数＝键数上界下可忽略，换取零分类 pass/零索引表）：
//   len<=32      → 每段一 warp：寄存器 shuffle bitonic（5 轮定长，补 +INF）
//   33..1024     → 每段一 block：shared bitonic（补 2 的幂 +INF）
//   >1024        → 每段一 block：迭代秩选择（防御路径——K1 出票工程上界
//                  ＝每格数百票量级，远小于 1024；保留以对任意票据流正确）
// median＝sorted[len/2]（上中位，秩 n/2——CPU vf_impl.cpp:95-96 同义）。

constexpr unsigned kSegWarpMax = 32;
constexpr unsigned kSegBlockMax = 1024;
constexpr unsigned kWarpsPerBlock = kBlock / 32u;   // 与 kBlock 联动（grid/归约槽统一引用）

__device__ __forceinline__ float segPosInf() {
    return __int_as_float(0x7F800000u);
}

/// float 位型 → 单调 u32（保序双射：负数取反、非负置最高位）。仅秩选择
/// 路径作二分格点——见上裁定注。
__device__ __forceinline__ unsigned segF2U(float f) {
    const unsigned b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
/// 逆映射（segF2U 的逆）
__device__ __forceinline__ float segU2F(unsigned u) {
    return __uint_as_float((u & 0x80000000u) ? (u ^ 0x80000000u) : ~u);
}

/// K3b-warp：每 warp 一段（kWarpsPerBlock warp/块；grid 与 host 端
/// (nseg+kWarpsPerBlock-1)/kWarpsPerBlock 配对）。len>32 早退（block 核
/// 职责）。段级早退 warp 一致（len 对全 lane 相同）——shuffle 全掩码安全。
__global__ void medianWarpKernel(const VoteSegment* __restrict__ segs,
                                 unsigned nseg,
                                 const Ticket* __restrict__ tickets,
                                 Vote* __restrict__ votes) {
    const unsigned gw =
        blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const unsigned lane = threadIdx.x & 31u;
    if (gw >= nseg) return;
    const unsigned start = segs[gw].start;
    const unsigned len = segs[gw + 1].start - start;   // 哨兵段供末段同式
    if (len > kSegWarpMax) return;
    float v = (lane < len) ? tickets[start + lane].sdf : segPosInf();
    for (unsigned width = 2; width <= 32; width <<= 1)
        for (unsigned sub = width >> 1; sub > 0; sub >>= 1) {
            const float pv = __shfl_xor_sync(0xFFFFFFFFu, v, int(sub));
            const bool lower = (lane & sub) == 0;   // 对偶低位侧
            const bool asc = (lane & width) == 0;   // 该子序列升向
            v = (lower == asc) ? fminf(v, pv) : fmaxf(v, pv);
        }
    const float med = __shfl_sync(0xFFFFFFFFu, v, int(len >> 1));
    if (lane == 0) {
        votes[gw].key = segs[gw].key;
        votes[gw].median = med;
        votes[gw]._pad = 0u;
    }
}

/// K3b-block：每 block 一段。len<=32 早退（warp 核职责）——块级一致，
/// 无 __syncthreads 发散。len<=1024 走 shared bitonic；更大走迭代秩选择。
__global__ void medianBlockKernel(const VoteSegment* __restrict__ segs,
                                  unsigned nseg,
                                  const Ticket* __restrict__ tickets,
                                  Vote* __restrict__ votes) {
    if (blockIdx.x >= nseg) return;
    const unsigned start = segs[blockIdx.x].start;
    const unsigned len = segs[blockIdx.x + 1].start - start;
    if (len <= kSegWarpMax) return;
    const unsigned rank = len >> 1;   // 上中位（秩 n/2）
    float med;
    if (len <= kSegBlockMax) {
        // —— shared bitonic：补 2 的幂（>=64，len>32）+INF；线程跨步持多元素 ——
        __shared__ float s[kSegBlockMax];
        unsigned p = 64;
        while (p < len) p <<= 1;
        for (unsigned i = threadIdx.x; i < p; i += blockDim.x)
            s[i] = (i < len) ? tickets[start + i].sdf : segPosInf();
        __syncthreads();
        for (unsigned width = 2; width <= p; width <<= 1)
            for (unsigned sub = width >> 1; sub > 0; sub >>= 1) {
                __syncthreads();
                for (unsigned i = threadIdx.x; i < p; i += blockDim.x) {
                    const unsigned q = i ^ sub;
                    if (q > i) {   // 每对恰一写（低位侧）
                        const float a = s[i], b = s[q];
                        const bool asc = ((i & width) == 0);
                        if (asc ? (a > b) : (a < b)) {
                            s[i] = b;
                            s[q] = a;
                        }
                    }
                }
            }
        __syncthreads();
        med = s[rank];
    } else {
        // —— 迭代秩选择（>1024 防御路径）：票值经 segF2U 映射到 u32 单调
        //    全序后纯整数二分——"使 count(map(x)<=u) >= rank+1 的最小 u"。
        //    计数仅在实值位型处跳变 → 收敛 u＝第 rank 小（0 基）的位型，
        //    unmap 即 CPU nth_element 同位答案。映射序与 float 值域序同序，
        //    唯 ±0.0 并列按位型破（map(-0)=0x7FFFFFFF < map(+0)=0x80000000
        //    ——K1 出票不产生 -0.0，并列不触发；防御口径下 CPU 对 ±0 并列
        //    亦实现自定义，位级对拍以位型全序为准）。块内 strided 计数＋
        //    warp/shared 归约；<=32 轮；全同值 s_lo==s_hi 零轮直取。——
        __shared__ unsigned s_lo, s_hi;
        __shared__ unsigned s_red[kWarpsPerBlock];
        __shared__ unsigned s_redMin[kWarpsPerBlock], s_redMax[kWarpsPerBlock];
        unsigned mMin = 0xFFFFFFFFu, mMax = 0u;
        for (unsigned i = threadIdx.x; i < len; i += blockDim.x) {
            const unsigned m = segF2U(tickets[start + i].sdf);
            mMin = (m < mMin) ? m : mMin;
            mMax = (m > mMax) ? m : mMax;
        }
        for (unsigned off = 16; off > 0; off >>= 1) {
            const unsigned pm = __shfl_down_sync(0xFFFFFFFFu, mMin, int(off));
            mMin = (pm < mMin) ? pm : mMin;
            const unsigned pM = __shfl_down_sync(0xFFFFFFFFu, mMax, int(off));
            mMax = (pM > mMax) ? pM : mMax;
        }
        if ((threadIdx.x & 31u) == 0) {
            s_redMin[threadIdx.x >> 5] = mMin;
            s_redMax[threadIdx.x >> 5] = mMax;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned mn = 0xFFFFFFFFu, mx = 0u;
            for (unsigned w = 0; w < kWarpsPerBlock; ++w) {
                mn = (s_redMin[w] < mn) ? s_redMin[w] : mn;
                mx = (s_redMax[w] > mx) ? s_redMax[w] : mx;
            }
            s_lo = mn;
            s_hi = mx;
        }
        __syncthreads();
        while (s_lo < s_hi) {
            const unsigned mid = s_lo + ((s_hi - s_lo) >> 1);
            unsigned c = 0;
            for (unsigned i = threadIdx.x; i < len; i += blockDim.x)
                c += (segF2U(tickets[start + i].sdf) <= mid) ? 1u : 0u;
            for (unsigned off = 16; off > 0; off >>= 1)
                c += __shfl_down_sync(0xFFFFFFFFu, c, int(off));
            if ((threadIdx.x & 31u) == 0) s_red[threadIdx.x >> 5] = c;
            __syncthreads();
            if (threadIdx.x == 0) {
                unsigned total = 0;
                for (unsigned w = 0; w < kWarpsPerBlock; ++w)
                    total += s_red[w];
                if (total >= rank + 1u)
                    s_hi = mid;
                else
                    s_lo = mid + 1u;
            }
            __syncthreads();
        }
        med = segU2F(s_lo);
    }
    if (threadIdx.x == 0) {
        votes[blockIdx.x].key = segs[blockIdx.x].key;
        votes[blockIdx.x].median = med;
        votes[blockIdx.x]._pad = 0u;
    }
}

// ============================================================
// 【M1 Task 10】K5 场更新核——CAS 占槽＋单写 float 递推（收官数学核）
// ============================================================
//
// 语义：CPU vf_impl.cpp:93-107 vote 分支帧末聚合的设备镜像——
//   新格（:98-102）：tsdf=median/weight=1.0f 直写；
//   旧格（:103-106）：weight 先 +=1.0f（:104），再 tsdf=(tsdf*(w1−1.0f)+median)
//   /w1（:105）——float 域 __f*_rn 逐运算（vfg_math.h vfgVote* 法典函数，
//   禁 FMA；-fmad=false per-TU 双保险）。
//
// 线程组织：每段一线程（Vote 流每 key 恰一条——K3 段表契约，VoteStore
// 按段产出）→ 每格单写者：批内无同 key 竞争（同 key 双票＝调用方契约
// 违规，值未定义——vfg_table.h 头注纪律）。
// 确定性论证（设计 §3）：CAS（vfgProbeClaim）只决定键落哪个槽（布局），
// 不影响槽内容——{tsdf,weight} 是 key×帧序的确定函数；跨帧递推序由调用
// 序保证（host 接口同步语义：返回前 stream sync——Task 11 单流编排续接）。
// 内存序：本核内 tsdf/weight 的读只与前序核发射（上帧 applyVotes）的写
// 相关——同流核发射间有隐式设备级序，无须核内线程间同步；核内不同线程
// 永不读写同槽（单写者上文）。探测超限＝设备 sticky 旗标（vfgProbeClaim
// 内置位）＋本线程早退（该票不写——host poll 聚合后拒载，绝不静默）。
__global__ void applyVotesKernel(const Vote* __restrict__ votes, size_t n,
                                 uint64_t* __restrict__ keys,
                                 float* __restrict__ tsdf,
                                 float* __restrict__ weight, size_t cap,
                                 unsigned long long* d_count,
                                 uint32_t* d_error) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int newly = 0;
    const uint64_t slot =
        vfgProbeClaim(keys, cap, votes[i].key, d_count, d_error, &newly);
    if (slot == kProbeOverflow) return;   // 旗标已置（硬错；host poll 聚合）
    if (newly) {                          // CPU :98-102 新格
        tsdf[slot] = votes[i].median;     // :100 float 直写
        weight[slot] = 1.0f;              // :100
    } else {                              // CPU :103-106 旧格递推
        const float w1 = vfgVoteWeightNext(weight[slot]);            // :104
        tsdf[slot] = vfgVoteRecurseTsdf(tsdf[slot], votes[i].median, w1);  // :105
        weight[slot] = w1;                // :104 落盘
    }
}

/// grow-only 扩容（旧票据无保留价值——帧首口径；只增不减）
bool ensureTicketCap(TicketStore& ts, size_t need) {
    if (ts.cap >= need) return true;
    Ticket* nd = nullptr;
    if (::cudaMalloc(reinterpret_cast<void**>(&nd), need * sizeof(Ticket)) !=
        cudaSuccess) {
        CALIB_LOG_ERROR("ticket buffer alloc failed ({} x 16B): {}", need,
                        cudaGetErrorString(cudaGetLastError()));
        return false;
    }
    cudaFree(ts.d);
    ts.d = nd;
    ts.cap = need;
    return true;
}

bool ensurePtsCap(TicketStore& ts, size_t needFloats) {
    if (ts.pts_cap >= needFloats) return true;
    float* nd = nullptr;
    if (::cudaMalloc(reinterpret_cast<void**>(&nd),
                     needFloats * sizeof(float)) != cudaSuccess) {
        CALIB_LOG_ERROR("pts buffer alloc failed ({} floats): {}", needFloats,
                        cudaGetErrorString(cudaGetLastError()));
        return false;
    }
    cudaFree(ts.d_pts);
    ts.d_pts = nd;
    ts.pts_cap = needFloats;
    return true;
}

/// 投票仓扩容（grow-only；旧投票无保留价值——每帧重算；失败由调用方置
/// TicketStore 粘性位——VoteStore 本身无独立粘错位，见 vfg_fuse.h 注）
bool ensureVoteCap(VoteStore& vs, size_t need) {
    if (vs.cap >= need) return true;
    Vote* nd = nullptr;
    if (::cudaMalloc(reinterpret_cast<void**>(&nd), need * sizeof(Vote)) !=
        cudaSuccess) {
        CALIB_LOG_ERROR("vote buffer alloc failed ({} x 16B): {}", need,
                        cudaGetErrorString(cudaGetLastError()));
        return false;
    }
    cudaFree(vs.d);
    vs.d = nd;
    vs.cap = need;
    return true;
}

}  // namespace

// ============================================================
// host API（同步语义）
// ============================================================

bool ticketStoreCreate(TicketStore& ts, size_t minTickets) {
    ts = TicketStore{};
    do {
        if (!cudaOk(::cudaMalloc(reinterpret_cast<void**>(&ts.d_count),
                                 sizeof(unsigned)),
                    "d_count alloc"))
            break;
        if (!cudaOk(::cudaMalloc(reinterpret_cast<void**>(&ts.d_error),
                                 sizeof(uint32_t)),
                    "d_error alloc"))
            break;
        if (!cudaOk(::cudaMemset(ts.d_count, 0, sizeof(unsigned)),
                    "d_count zero") ||
            !cudaOk(::cudaMemset(ts.d_error, 0, sizeof(uint32_t)),
                    "d_error zero"))
            break;
        if (minTickets > 0 && !ensureTicketCap(ts, minTickets)) break;
        return true;
    } while (false);
    // 失败＝粘性硬错（部分分配清光，空仓＋错误位——不 throw）
    ticketStoreDestroy(ts);
    ts.error |= kSplatErrAlloc;
    return false;
}

void ticketStoreDestroy(TicketStore& ts) {
    if (ts.d) cudaFree(ts.d);
    if (ts.d_count) cudaFree(ts.d_count);
    if (ts.d_error) cudaFree(ts.d_error);
    if (ts.d_pts) cudaFree(ts.d_pts);
    if (ts.d_alt) cudaFree(ts.d_alt);          // K2 排序 scratch（Task 8）
    if (ts.d_keys_in) cudaFree(ts.d_keys_in);
    if (ts.d_keys_out) cudaFree(ts.d_keys_out);
    if (ts.d_cub_tmp) cudaFree(ts.d_cub_tmp);
    if (ts.d_seg_flags) cudaFree(ts.d_seg_flags);  // K3 段表 scratch（Task 9）
    if (ts.d_seg_scan) cudaFree(ts.d_seg_scan);
    if (ts.d_segments) cudaFree(ts.d_segments);
    ts = TicketStore{};
}

void ticketStoreClear(TicketStore& ts) {
    // 分配全检纪律（M-2）：memset 失败＝状态不明——置粘性硬错（Destroy 前
    // 拒载），不得在失败时盲目复位 host 错误位
    const bool okC =
        !ts.d_count ||
        cudaOk(::cudaMemset(ts.d_count, 0, sizeof(unsigned)), "clear d_count");
    const bool okE =
        !ts.d_error ||
        cudaOk(::cudaMemset(ts.d_error, 0, sizeof(uint32_t)), "clear d_error");
    if (okC && okE)
        ts.error = 0;  // 新起始（保容量保指针——同 tableClear 语义）
    else
        ts.error |= kSplatErrCuda;
}

size_t ticketStoreCount(const TicketStore& ts) {
    if (ts.error || !ts.d_count) return SIZE_MAX;
    unsigned c = 0;
    if (!cudaOk(::cudaMemcpy(&c, ts.d_count, sizeof(unsigned),
                             cudaMemcpyDeviceToHost),
                "count D2H"))
        return SIZE_MAX;
    return c;
}

bool ticketStoreDownload(const TicketStore& ts, size_t count,
                         std::vector<Ticket>& out) {
    if (ts.error || count > ts.cap) return false;
    out.resize(count);
    if (count == 0) return true;
    return cudaOk(::cudaMemcpy(out.data(), ts.d, count * sizeof(Ticket),
                               cudaMemcpyDeviceToHost),
                  "tickets D2H");
}

size_t sphereCellBound(double grid, double tau) {
    const int r = static_cast<int>(std::ceil(tau / grid)) + 1;  // :61 同款
    const double tau2 = tau * tau;
    size_t c = 0;
    for (int dz = -r; dz <= r; ++dz)
        for (int dy = -r; dy <= r; ++dy)
            for (int dx = -r; dx <= r; ++dx)
                if (!vfgSphereReject(dx * dx + dy * dy + dz * dz, grid, tau2))
                    ++c;
    return c;
}

bool ticketStoreUpload(TicketStore& ts, const Ticket* h, size_t n) {
    if (ts.error) {
        CALIB_LOG_ERROR("ticketStoreUpload: sticky error {} ({:#x}) -- refused",
                        splatErrorText(ts.error), ts.error);
        return false;
    }
    if (n == 0) {  // 清计数直通（空帧/空重放）
        if (!cudaOk(::cudaMemset(ts.d_count, 0, sizeof(unsigned)),
                    "count reset")) {
            ts.error |= kSplatErrCuda;
            return false;
        }
        return true;
    }
    if (!h) {
        CALIB_LOG_ERROR("ticketStoreUpload: null tickets with n={}", n);
        return false;
    }
    if (n > 0xFFFFFFFFull) {  // u32 计数域
        CALIB_LOG_ERROR("ticketStoreUpload: n={} exceeds u32 counter", n);
        ts.error |= kSplatErrOverflow;
        return false;
    }
    if (!ensureTicketCap(ts, n)) {
        ts.error |= kSplatErrAlloc;
        return false;
    }
    const unsigned cnt = unsigned(n);
    if (!cudaOk(::cudaMemcpy(ts.d, h, n * sizeof(Ticket),
                             cudaMemcpyHostToDevice),
                 "tickets H2D") ||
        !cudaOk(::cudaMemcpy(ts.d_count, &cnt, sizeof(unsigned),
                             cudaMemcpyHostToDevice),
                 "count H2D")) {
        ts.error |= kSplatErrCuda;
        return false;
    }
    return true;
}

const char* splatErrorText(uint32_t bits) {  // vfg_table.cu errorText 先例
    if (bits & kSplatErrOverflow) return "ticket-overflow";
    if (bits & kSplatErrAlloc) return "alloc";
    if (bits & kSplatErrCuda) return "cuda";
    return bits == kSplatErrNone ? "none" : "unknown";
}

bool splatFrame(TicketStore& ts, const float* h_pts, size_t n,
                const SplatParams& p, size_t* outCount) {
    if (ts.error) {
        CALIB_LOG_ERROR("splatFrame: sticky error {} ({:#x}) -- refused",
                        splatErrorText(ts.error), ts.error);
        return false;
    }
    if (n == 0) {
        if (!cudaOk(::cudaMemset(ts.d_count, 0, sizeof(unsigned)),
                    "count reset")) {
            ts.error |= kSplatErrCuda;
            return false;
        }
        if (outCount) *outCount = 0;
        return true;
    }
    if (!h_pts) {
        CALIB_LOG_ERROR("splatFrame: null pts with n={}", n);
        return false;
    }

    // —— 帧参数派生（host 一次算好；逐字段 CPU 同款 double 表达式）——
    const double grid = static_cast<double>(p.grid_size);  // float 提升值
    const double tau = p.trunc;                            // double 原值
    SplatDevParams par;
    for (int k = 0; k < 9; ++k) par.R[k] = p.R[k];
    for (int k = 0; k < 3; ++k) par.t[k] = p.t[k];
    par.grid = grid;
    par.tau = tau;
    par.tau2 = tau * tau;                              // :68 右侧
    par.latWin2 = (1.5 * grid) * (1.5 * grid);         // :76
    par.r = static_cast<int>(std::ceil(tau / grid)) + 1;  // :70/:120

    // —— 帧首容量（grow-only）：max(123, 球窗格数)×n —— 123＝d²≤9 闭球
    //    计数（生产 3×trunc 构造上界；Task 5 实测 FP 生效 93 格）；
    //    sphereCellBound 使非 3×trunc 的 config 也构造安全 ——
    const size_t per = std::max<size_t>(123, sphereCellBound(grid, tau));
    const size_t need = per * n;
    if (need > 0xFFFFFFFFull) {  // u32 计数域（n>~28M @93/点——工程不可达）
        CALIB_LOG_ERROR("splatFrame: need {} tickets exceeds u32 counter",
                        need);
        ts.error |= kSplatErrOverflow;
        return false;
    }
    if (!ensureTicketCap(ts, need) || !ensurePtsCap(ts, 3 * n)) {
        ts.error |= kSplatErrAlloc;  // 粘性硬错
        return false;
    }

    if (!cudaOk(::cudaMemcpy(ts.d_pts, h_pts, 3 * n * sizeof(float),
                             cudaMemcpyHostToDevice),
                "pts H2D") ||
        !cudaOk(::cudaMemset(ts.d_count, 0, sizeof(unsigned)),
                "count reset")) {
        ts.error |= kSplatErrCuda;
        return false;
    }
    splatKernel<<<gridOf(n), kBlock>>>(ts.d_pts, n, par, ts.d,
                                       unsigned(ts.cap), ts.d_count, ts.d_error);
    if (!cudaOk(cudaGetLastError(), "splatKernel launch")) {
        ts.error |= kSplatErrCuda;
        return false;
    }
    if (!cudaOk(::cudaDeviceSynchronize(), "splatKernel sync")) {
        ts.error |= kSplatErrCuda;
        return false;
    }
    // poll：票数＋设备哨兵 → host 粘性镜像
    unsigned cnt = 0, err = 0;
    if (!cudaOk(::cudaMemcpy(&cnt, ts.d_count, sizeof(unsigned),
                             cudaMemcpyDeviceToHost),
                "count D2H") ||
        !cudaOk(::cudaMemcpy(&err, ts.d_error, sizeof(uint32_t),
                             cudaMemcpyDeviceToHost),
                "error D2H")) {
        ts.error |= kSplatErrCuda;
        return false;
    }
    if (err != 0) {
        CALIB_LOG_ERROR("splatKernel: device sticky error {} ({:#x})",
                        splatErrorText(err), err);
        ts.error |= err;
        return false;
    }
    if (outCount) *outCount = cnt;
    return true;
}

void voteStoreDestroy(VoteStore& vs) {
    if (vs.d) cudaFree(vs.d);
    vs = VoteStore{};
}

bool voteStoreDownload(const VoteStore& vs, size_t count,
                       std::vector<Vote>& out) {
    if (count > vs.cap) return false;
    out.resize(count);
    if (count == 0) return true;
    return cudaOk(::cudaMemcpy(out.data(), vs.d, count * sizeof(Vote),
                               cudaMemcpyDeviceToHost),
                  "votes D2H");
}

bool medianVotes(TicketStore& ts, VoteStore& vs, cudaStream_t stream,
                 size_t* outCount) {
    if (ts.error) {
        CALIB_LOG_ERROR("medianVotes: sticky error {} ({:#x}) -- refused",
                        splatErrorText(ts.error), ts.error);
        return false;
    }
    // K3a（vfg_sort.cu——cub scan 隔离 TU；sticky 已在其内置位）
    size_t nseg = 0;
    if (!buildVoteSegments(ts, stream, &nseg)) return false;
    if (nseg == 0) {
        if (outCount) *outCount = 0;
        return true;   // 空仓直通（无设备工作）
    }
    if (nseg > size_t(0x7fffffff)) {  // grid.x 域防御（nseg<=n 已过 int 检）
        CALIB_LOG_ERROR("medianVotes: nseg={} exceeds grid limit", nseg);
        ts.error |= kSplatErrOverflow;
        return false;
    }
    if (!ensureVoteCap(vs, nseg)) {
        ts.error |= kSplatErrAlloc;
        return false;
    }
    // K3b 双核全段表发射（warp 核 kWarpsPerBlock warp/块——与核内
    // blockDim.x>>5 索引配对；block 核按 len 早退）——同流有序，末段一次同步
    const unsigned nsegU = unsigned(nseg);
    medianWarpKernel<<<(nsegU + kWarpsPerBlock - 1u) / kWarpsPerBlock, kBlock,
                       0, stream>>>(ts.d_segments, nsegU, ts.d, vs.d);
    if (!cudaOk(cudaGetLastError(), "medianWarpKernel launch")) {
        ts.error |= kSplatErrCuda;
        return false;
    }
    medianBlockKernel<<<nsegU, kBlock, 0, stream>>>(ts.d_segments, nsegU,
                                                    ts.d, vs.d);
    if (!cudaOk(cudaGetLastError(), "medianBlockKernel launch")) {
        ts.error |= kSplatErrCuda;
        return false;
    }
    if (!cudaOk(::cudaStreamSynchronize(stream), "medianVotes stream sync")) {
        ts.error |= kSplatErrCuda;
        return false;
    }
    if (outCount) *outCount = nseg;
    return true;
}

bool applyVotes(Table& table, TicketStore& ts, const VoteStore& vs,
                size_t votes, cudaStream_t stream) {
    // sticky 双门拒载：ts（管线粘错位——sortTickets/medianVotes 同款）＋
    // table（表粘错位——tableUpsert 同款：poll 聚合后查）
    if (ts.error) {
        CALIB_LOG_ERROR("applyVotes: sticky error {} ({:#x}) -- refused",
                        splatErrorText(ts.error), ts.error);
        return false;
    }
    tablePollState(table);
    if (table.error) {
        CALIB_LOG_ERROR("applyVotes: table sticky error {} ({:#x}) -- refused",
                        errorText(table.error), table.error);
        return false;
    }
    if (votes == 0) return true;   // 空投票直通（空帧——无设备工作）
    if (!vs.d || votes > vs.cap) {
        // 调用方契约违规（投票仓未建/计数越仓）——照 splatFrame null 检
        // 先例：log＋false 不置粘错（可修正后重试）
        CALIB_LOG_ERROR(
            "applyVotes: vote store not ready (d={} cap={} votes={})",
            static_cast<const void*>(vs.d), vs.cap, votes);
        return false;
    }
    if (!table.keys || !table.d_count || !table.d_error) {
        // 【Task 10 遗留 M1·Task 11 修】空表判定改粘性——对齐 tableUpsert
        // null 检先例（log＋置位＋后续入口拒载；此前仅 log＋false，第二次
        // 调用仍重走设备入口——死表反复报错无恢复语义）
        CALIB_LOG_ERROR("applyVotes: table not ready (keys={})",
                        static_cast<const void*>(table.keys));
        table.error |= kErrCuda;
        return false;
    }
    if (votes > size_t(0x7fffffff)) {   // grid.x 域防御（上游 int 检已拦）
        CALIB_LOG_ERROR("applyVotes: votes={} exceeds grid limit", votes);
        ts.error |= kSplatErrOverflow;
        table.error |= kErrCuda;
        return false;
    }
    applyVotesKernel<<<gridOf(votes), kBlock, 0, stream>>>(
        vs.d, votes, table.keys, table.tsdf, table.weight, table.capacity,
        table.d_count, table.d_error);
    if (!cudaOk(cudaGetLastError(), "applyVotesKernel launch")) {
        ts.error |= kSplatErrCuda;
        table.error |= kErrCuda;
        return false;
    }
    if (!cudaOk(::cudaStreamSynchronize(stream), "applyVotes stream sync")) {
        ts.error |= kSplatErrCuda;
        table.error |= kErrCuda;
        return false;
    }
    // poll：占用计数＋设备错误旗标聚合（探测超限→kErrProbeOverflow）。
    // 错误双挂（Task 10 纪律）：表位（原生）＋ts 位（管线门镜像——Task 11
    // 帧间编排查 ts.error 即拦停）。【Task 10 遗留 M2·Task 11 修】表位含
    // kErrProbeOverflow 时镜像 kSplatErrOverflow（诊断保真：管线门可分辨
    // 探测超限与 CUDA API 失败）；其余仍挂 kSplatErrCuda。
    tablePollState(table);
    if (table.error) {
        CALIB_LOG_ERROR("applyVotes: table device error {} ({:#x})",
                        errorText(table.error), table.error);
        ts.error |= (table.error & kErrProbeOverflow) ? kSplatErrOverflow
                                                      : kSplatErrCuda;
        return false;
    }
    return true;
}

// ============================================================================
// 【M2 Task 14】B1 BlurField：六邻面 Jacobi 场模糊（CPU :250-271 镜像）
// ============================================================================
namespace {

/// 单轮核：每槽一线程（空槽早退）；读 A 写 B（轮边界＝CPU old 快照边界）。
/// 数学逐运算镜像（vfg_math.h 纪律，禁 FMA）：
///   sum = Σ double(A[hit])（邻序 {+x,−x,+y,−y,+z,−z} :261 串行）
///   n>0: B = float(v + 0.5·(sum/n − v))；n==0: B=A（:266-268／n=0 不动）
__global__ void blurRoundKernel(const uint64_t* __restrict__ keys,
                                const float* __restrict__ A,
                                float* __restrict__ B, size_t cap,
                                uint32_t* d_error) {
    for (size_t s = size_t(blockIdx.x) * blockDim.x + threadIdx.x; s < cap;
         s += size_t(gridDim.x) * blockDim.x) {
        const uint64_t key = keys[s];
        if (key == 0) continue;   // 空槽无格（GPU 模式无软删——key!=0 即 valid）
        int x, y, z;
        vfgUnpackKey(key, x, y, z);
        const double v = double(A[s]);   // 本格旧值（float 提升＝CPU :268 同）
        // CPU off 序（vf_impl.cpp:261 截至 261123）
        const int ox[6] = {1, -1, 0, 0, 0, 0};
        const int oy[6] = {0, 0, 1, -1, 0, 0};
        const int oz[6] = {0, 0, 0, 0, 1, -1};
        double sum = 0.0;
        int n = 0;
#pragma unroll
        for (int i = 0; i < 6; ++i) {
            const uint64_t hit = vfgProbeFind(
                keys, cap, vfgPackKey(x + ox[i], y + oy[i], z + oz[i]), d_error);
            if (hit != kProbeMiss && hit != kProbeOverflow) {
                sum = VFG_ADD(sum, double(A[hit]));   // double 累加 float 邻值
                ++n;
            }
        }
        if (n > 0) {
            const double avg = VFG_DIV(sum, double(n));
            B[s] = float(VFG_ADD(v, VFG_MUL(0.5, VFG_SUB(avg, v))));
        } else {
            B[s] = A[s];
        }
    }
}

}  // namespace

bool blurField(Table& t, float* d_pp[2], int rounds, cudaStream_t stream) {
    if (!t.keys || !d_pp[0] || !d_pp[1]) {
        CALIB_LOG_ERROR("blurField: table/ping-pong buffers not initialized");
        t.error |= kErrCuda;
        return false;
    }
    if (t.error) {
        CALIB_LOG_ERROR("blurField: sticky table error {} ({:#x})",
                        errorText(t.error), t.error);
        return false;
    }
    if (rounds <= 0) return true;   // CPU for 0 轮＝no-op
    // 播种：tsdf → pp[0]（D2D）
    if (!cudaOk(cudaMemcpyAsync(d_pp[0], t.tsdf, t.capacity * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream),
                "blurField seed D2D") ||
        !cudaOk(::cudaStreamSynchronize(stream), "blurField seed sync")) {
        t.error |= kErrCuda;
        return false;
    }
    for (int r = 0; r < rounds; ++r) {
        const unsigned grid = gridOf(unsigned(t.capacity));
        blurRoundKernel<<<grid, kBlock, 0, stream>>>(
            t.keys, d_pp[r & 1], d_pp[(r + 1) & 1], t.capacity, t.d_error);
        if (!cudaOk(cudaGetLastError(), "blurRoundKernel launch") ||
            !cudaOk(::cudaStreamSynchronize(stream), "blurField round sync")) {
            t.error |= kErrCuda;
            return false;
        }
    }
    // 回写：pp[rounds&1] → tsdf（D2D）
    if (!cudaOk(cudaMemcpyAsync(t.tsdf, d_pp[rounds & 1],
                                t.capacity * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream),
                "blurField writeback D2D") ||
        !cudaOk(::cudaStreamSynchronize(stream), "blurField writeback sync")) {
        t.error |= kErrCuda;
        return false;
    }
    tablePollState(t);   // 聚合探测超限等设备错误（sticky）
    if (t.error) {
        CALIB_LOG_ERROR("blurField: table device error {} ({:#x})",
                        errorText(t.error), t.error);
        return false;
    }
    return true;
}

}  // namespace vfg
