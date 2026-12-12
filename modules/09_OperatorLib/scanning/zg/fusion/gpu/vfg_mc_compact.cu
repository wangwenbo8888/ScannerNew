// ============================================================================
// vfg_mc_compact.cu — 【M3 Task 18】M3 归并：C1 棱票排序→C2 段边界＋代表→
//                     C3 世界化→C4 三角票排序→C5 展开→C6 法向→C7 计数回读
// ============================================================================
// 合同见 vfg_mc.h Task 18 节注释。实现要点：
//   · 裁定（独立 TU·cub 编译隔离——vfg_sort.cu 先例）：cub 头引入会使宿主
//     TU 编译时长 +~50s 量级——归并的三个排序＋段扫描集中本 TU，vfg_mc.cu
//     （M1/M2 核）保持无 cub 快迭代。构建经既有 GLOB（zg/fusion/gpu/*.cu
//     CONFIGURE_DEPENDS）自动纳入，零 CMake 改动；-fmad=false per-source 照
//     目录纪律（数学另经 vfg_math.h 法典 __f*_rn 双保险）。
//   · 裁定（排序结果落 MeshOut scratch，store 输入零改动）：K2 sortTickets
//     的 ping-pong 指针交换在同仓内闭合；跨仓交换（es.d↔scratch）会打散
//     所有权（Destroy 交叠释放）——弃。代价＝棱票/三角票各一份排序副本
//     （24B/40B 每票），收益＝mcCompact 幂等可重入（双跑确定性不依赖
//     store 内部序）＋store 合同稳定（edgeStoreDownload 恒返发射序原票）。
//     显存峰值优化（in-place ping-pong 化）登记 Task 28 探针材料。
//   · 字符串字面量一律 ASCII（nvcc DBCS 坑——目录三纪律之一）。
//   · 分配全检＋sticky 错误位（不 throw）——vfg_table.cu 先例。
// ============================================================================
#include "vfg_mc.h"
#include "vfg_math.h"   // vfgMc*/VFG_F*（M3 法典段——Task 18）

#include <cuda_runtime.h>
#include <cub/cub.cuh>   // DeviceRadixSort/DeviceScan（CUDA 12.6 自带）

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "common/calib_logging.h"

CALIB_DEFINE_LOG_TAG(09, VfgMcCompact)

namespace vfg {
namespace {

constexpr int kBlock = 256;

/// 全检助手：失败＝log（调用方置 sticky 位）——vfg_mc.cu 同款纪律
bool cudaOk(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        CALIB_LOG_ERROR("{}: {}", what, cudaGetErrorString(e));
        return false;
    }
    return true;
}

unsigned gridOf(size_t n) {  // n>=1 契约（调用方已处理空态）
    return unsigned((n + kBlock - 1) / kBlock);
}

// ============================================================
// 内核（C1-C6；同步序由 host 编排保证——全部同流有序发射）
// ============================================================

/// C1 前置：AoS 棱票 → 连续 u64 键（cub 需连续键数组；ekey 内嵌于票）
__global__ void mcEdgeKeyKernel(const EdgeTicket* __restrict__ in,
                                uint64_t* __restrict__ keys, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) keys[i] = in[i].ekey;
}

/// C2 flag（K3a segmentFlagKernel 同式）：flag[i]＝(i==0 ||
/// ekey[i]!=ekey[i-1])。前置：棱票已按 ekey 升序（C1 后）
__global__ void mcEdgeFlagKernel(const EdgeTicket* __restrict__ in,
                                 uint32_t* __restrict__ flags, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    flags[i] = (i == 0 || in[i].ekey != in[i - 1].ekey) ? 1u : 0u;
}

/// C2 compact（K3a segmentCompactKernel 同式＋唯一键数组）：段首票 →
/// 段表 {ekey,start}＋d_uniq[段号]＝ekey（升序唯一键数组——C5 二分用）；
/// 末票补写哨兵段 [nseg]（start＝n——各段 len 差分同式无末段特判；哨兵与
/// 段写异槽，见 vfg_sort.cu 头注论证）
__global__ void mcEdgeCompactKernel(const EdgeTicket* __restrict__ in, size_t n,
                                    const uint32_t* __restrict__ flags,
                                    const uint32_t* __restrict__ scan,
                                    VoteSegment* __restrict__ segs,
                                    uint64_t* __restrict__ uniq) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (i == n - 1) {
        VoteSegment& s = segs[scan[i] + flags[i]];
        s.key = 0;
        s.start = uint32_t(n);
        s._pad = 0;
    }
    if (flags[i]) {
        VoteSegment& s = segs[scan[i]];
        s.key = in[i].ekey;
        s.start = uint32_t(i);
        s._pad = 0;
        uniq[scan[i]] = in[i].ekey;
    }
}

/// C2 段代表（每段一线程，段＝共享同棱票组——棱由 ≤4 立方体共享）：
///   · 代表＝段内 pos 位模式字典序最小者（(fbits(px),fbits(py),fbits(pz))
///     三元组全序取 min——**多重集固定 → min 确定，不依赖段内并列序**
///     〔Task 17 规格审查 ⚠-1 义务：不依赖两写恒同〕）；
///   · 全同校验（防线）：段内任一票对代表的三分量位偏差 ≠0 →
///     kMcErrBlendNonIdempotent 设备哨兵（host poll 后硬错）。实现＝位偏差
///     XOR 取值＋**OR 折叠**累积——纯 XOR 折叠在 {p,p',p,p'} 偶重差异模式
///     下互相消没（漏检）；OR 组合子检测严格更强（含 XOR 可检出全部情形，
///     且无误报——全同时每项偏差恒 0）；
///   · 通过校验后写 keypos[段号]（key 空间代表位置——C3/C6 输入）。
__global__ void mcEdgeRepKernel(const EdgeTicket* __restrict__ sorted,
                                const VoteSegment* __restrict__ segs,
                                size_t nseg, float* __restrict__ keypos,
                                uint32_t* __restrict__ devError) {
    const size_t s = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (s >= nseg) return;
    const uint32_t beg = segs[s].start, end = segs[s + 1].start;
    // pass 1：代表＝位模式字典序 min（两遍扫——min 与校验须对终值代表取）
    uint32_t rx = __float_as_uint(sorted[beg].px);
    uint32_t ry = __float_as_uint(sorted[beg].py);
    uint32_t rz = __float_as_uint(sorted[beg].pz);
    for (uint32_t i = beg + 1; i < end; ++i) {
        const uint32_t bx = __float_as_uint(sorted[i].px);
        const uint32_t by = __float_as_uint(sorted[i].py);
        const uint32_t bz = __float_as_uint(sorted[i].pz);
        if (bx < rx || (bx == rx && (by < ry || (by == ry && bz < rz)))) {
            rx = bx;
            ry = by;
            rz = bz;
        }
    }
    // pass 2：全同校验（对代表的位偏差 OR 折叠——见头注）
    uint32_t dev = 0;
    for (uint32_t i = beg; i < end; ++i)
        dev |= (__float_as_uint(sorted[i].px) ^ rx) |
               (__float_as_uint(sorted[i].py) ^ ry) |
               (__float_as_uint(sorted[i].pz) ^ rz);
    if (dev != 0) {
        atomicOr(devError, unsigned(kMcErrBlendNonIdempotent));
        return;   // 不写代表（硬错下输出整体作废）
    }
    keypos[3 * s + 0] = __uint_as_float(rx);
    keypos[3 * s + 1] = __uint_as_float(ry);
    keypos[3 * s + 2] = __uint_as_float(rz);
}

/// C3 世界化：CPU vf_impl.cpp:401-402 `v *= g` 逐位镜像（float×float；
/// vfgMcWorldComp——法典 M3 Task 18 段）
__global__ void mcWorldKernel(const float* __restrict__ keypos, size_t nvert,
                              float grid, float* __restrict__ verts) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= nvert) return;
    verts[3 * i + 0] = vfgMcWorldComp(keypos[3 * i + 0], grid);
    verts[3 * i + 1] = vfgMcWorldComp(keypos[3 * i + 1], grid);
    verts[3 * i + 2] = vfgMcWorldComp(keypos[3 * i + 2], grid);
}

/// C4 前置：AoS 三角票 → 复合键 u64＝(cubeKey<<3)|slot（slot≤4 三位、
/// cubeKey 60 位——63 位无碰撞；(锚,槽) 每票唯一→键唯一，排序序确定）
__global__ void mcTriKeyKernel(const TriTicket* __restrict__ in,
                               uint64_t* __restrict__ keys, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) keys[i] = (in[i].cubeKey << 3) | uint64_t(in[i].slot);
}

/// 升序 u64 数组 lower_bound（C5 唯一键二分／C6 组起点二分共用；n==0
/// 安全不取址）
__device__ __forceinline__ size_t mcLowerBound(
    const uint64_t* __restrict__ keys, size_t n, uint64_t k) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (keys[mid] < k)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

/// C5 展开（每排序三角票一线程——线程号＝tri_rank 规范三角序）：3 ekey
/// 二分→idx 三元组（miss＝kMcErrEkeyMiss 防御哨兵——棱票/三角票发射同构
/// 下不可达）；wound=1 → 换后两 idx 序（CPU :370-371 swap(b,c) 同决策）；
/// 写 d_indices＋面法向（vfgMcFaceNormal——输入＝key 空间代表位置＝CPU
/// 注册后位置幂等口径）×3 法向票据 {key=(vid<<32)|tri_rank, n}
__global__ void mcExpandKernel(const TriTicket* __restrict__ tris, size_t ntri,
                               const uint64_t* __restrict__ uniq, size_t nseg,
                               const float* __restrict__ keypos,
                               uint32_t* __restrict__ indices,
                               NormalTicket* __restrict__ nt,
                               uint32_t* __restrict__ devError) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= ntri) return;
    const TriTicket& tt = tris[i];
    uint32_t idx[3];
    bool ok = true;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const size_t p = mcLowerBound(uniq, nseg, tt.ekey[j]);
        if (p >= nseg || uniq[p] != tt.ekey[j]) {
            atomicOr(devError, unsigned(kMcErrEkeyMiss));
            ok = false;
            idx[j] = 0;
        } else {
            idx[j] = uint32_t(p);
        }
    }
    uint32_t a = idx[0], b = idx[1], c = idx[2];
    if (tt.wound) {
        const uint32_t tmp = b;
        b = c;
        c = tmp;   // 换后两 idx 序（vfg_mc.h 头注约定）
    }
    indices[3 * i + 0] = a;
    indices[3 * i + 1] = b;
    indices[3 * i + 2] = c;
    // 面法向仅在搜索全中时计算（miss＝防御硬错路径：keypos 可能未配〔零棱
    // 票敌意输入〕——不取址；零法向票保持结构良构，硬错下输出整体作废）
    float nx = 0.0f, ny = 0.0f, nz = 0.0f;
    if (ok)
        vfgMcFaceNormal(keypos[3 * a + 0], keypos[3 * a + 1], keypos[3 * a + 2],
                        keypos[3 * b + 0], keypos[3 * b + 1], keypos[3 * b + 2],
                        keypos[3 * c + 0], keypos[3 * c + 1], keypos[3 * c + 2],
                        nx, ny, nz);
    const uint64_t base = uint64_t(i);   // tri_rank＝C4 序号
    nt[3 * i + 0] = NormalTicket{(uint64_t(a) << 32) | base, nx, ny, nz, 0u};
    nt[3 * i + 1] = NormalTicket{(uint64_t(b) << 32) | base, nx, ny, nz, 0u};
    nt[3 * i + 2] = NormalTicket{(uint64_t(c) << 32) | base, nx, ny, nz, 0u};
}

/// C6 前置：法向票据 → 连续 u64 键
__global__ void mcNormKeyKernel(const NormalTicket* __restrict__ in,
                                uint64_t* __restrict__ keys, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) keys[i] = in[i].key;
}

/// C6 每顶点串行累加＋归一（每顶点一线程）：组起点＝(vid<<32) 二分；组内
/// tri_rank 升序串行累加（0.0f 起＝CPU assign(0.0f) 位级同源——累入序＝
/// 规范三角序，与 CPU 发射序的 K-ulp 受控偏差＝D4 登记项）；归一＝
/// vfgMcNormalFinalize（n<1e-20f→(0,0,1) 原条件照抄）。无票据顶点（健康
/// 流不可达——每段必有发射三角）→ 零累加→退化约定，与 CPU 零三角路径同
__global__ void mcNormalAccumKernel(const uint64_t* __restrict__ ntKeys,
                                    const NormalTicket* __restrict__ nt,
                                    size_t nnt, size_t nvert,
                                    float* __restrict__ normals) {
    const size_t v = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (v >= nvert) return;
    const size_t lo = mcLowerBound(ntKeys, nnt, uint64_t(v) << 32);
    float ax = 0.0f, ay = 0.0f, az = 0.0f;
    for (size_t k = lo; k < nnt && (ntKeys[k] >> 32) == uint64_t(v); ++k) {
        ax = VFG_FADD(ax, nt[k].nx);
        ay = VFG_FADD(ay, nt[k].ny);
        az = VFG_FADD(az, nt[k].nz);
    }
    vfgMcNormalFinalize(ax, ay, az, normals[3 * v + 0], normals[3 * v + 1],
                        normals[3 * v + 2]);
}

// ============================================================
// scratch 扩容（grow-only；不足则释放旧/分配新——逐字段独立，失败不回滚
// 已成字段〔它们自洽有效，下次重试〕；粘性位由调用方置）
// ============================================================

template <typename T>
bool ensureOne(T*& p, size_t& capField, size_t need, const char* what) {
    if (p && capField >= need) return true;
    const size_t cap = std::max(need, capField);
    T* np = nullptr;
    if (!cudaOk(::cudaMalloc(reinterpret_cast<void**>(&np), cap * sizeof(T)),
                what))
        return false;
    ::cudaFree(p);
    p = np;
    capField = cap;
    return true;
}

/// C1 棱票排序 scratch（键×2＋排序棱票副本）
bool ensureEdgeSortScratch(MeshOut& mo, size_t need) {
    return ensureOne(mo.d_ekeys_in, mo.edge_sort_cap, need,
                     "edge sort keys_in alloc") &&
           ensureOne(mo.d_ekeys_out, mo.edge_sort_cap, need,
                     "edge sort keys_out alloc") &&
           ensureOne(mo.d_edges_sorted, mo.edge_sort_cap, need,
                     "edge sort tickets alloc");
}

/// C2 段表 scratch（flag/scan/uniq 按票数 nE；段表实配 nE+1 哨兵；d_keypos
/// 并入 vertCap 配额〔每顶点一份 3f〕）。**段表先配**（用未抬升的 seg_cap
/// 定尺 +1——ensureOne 会抬 seg_cap，后配会漏扩段表〔哨兵越界〕；四数组
/// 共享 seg_cap、段表恒配 seg_cap+1 → 部分失败重试自洽）
bool ensureEdgeSegScratch(MeshOut& mo, size_t need) {
    if (mo.seg_cap < need || !mo.d_esegs) {
        const size_t cap = std::max(need, mo.seg_cap) + 1;
        VoteSegment* np = nullptr;
        if (!cudaOk(
                ::cudaMalloc(reinterpret_cast<void**>(&np),
                             cap * sizeof(VoteSegment)),
                "edge seg table alloc"))
            return false;
        ::cudaFree(mo.d_esegs);
        mo.d_esegs = np;
        mo.seg_cap = cap - 1;   // seg_cap 记票数域容量（flags/scan/uniq 同尺）
    }
    return ensureOne(mo.d_eflags, mo.seg_cap, need, "edge seg flags alloc") &&
           ensureOne(mo.d_escan, mo.seg_cap, need, "edge seg scan alloc") &&
           ensureOne(mo.d_uniq, mo.seg_cap, need, "edge seg uniq alloc");
}

/// 输出面（d_keypos/d_verts/d_normals——3f×nvert；vertCap 记 **float 元素数**
/// ＝3×顶点数——ensureOne 以元素为尺）
bool ensureVertScratch(MeshOut& mo, size_t needVerts) {
    const size_t need = needVerts * 3;   // 每顶点 3 分量
    return ensureOne(mo.d_keypos, mo.vertCap, need, "keypos alloc") &&
           ensureOne(mo.d_verts, mo.vertCap, need, "verts alloc") &&
           ensureOne(mo.d_normals, mo.vertCap, need, "normals alloc");
}

/// C4 三角票排序 scratch（复合键×2＋排序三角票副本）
bool ensureTriSortScratch(MeshOut& mo, size_t need) {
    return ensureOne(mo.d_tkeys_in, mo.tri_sort_cap, need,
                     "tri sort keys_in alloc") &&
           ensureOne(mo.d_tkeys_out, mo.tri_sort_cap, need,
                     "tri sort keys_out alloc") &&
           ensureOne(mo.d_tris_sorted, mo.tri_sort_cap, need,
                     "tri sort tickets alloc");
}

/// C5/C6 输出面（d_indices 3u32×ntri＋法向票据面 3×ntri：票据×2＋键×2；
/// triCap 记**元素数**＝3×三角数）
bool ensureTriOutScratch(MeshOut& mo, size_t needTris) {
    const size_t need = needTris * 3;   // 每三角 3 索引/3 法向票据
    return ensureOne(mo.d_indices, mo.triCap, need, "indices alloc") &&
           ensureOne(mo.d_nt, mo.triCap, need, "normal tickets alloc") &&
           ensureOne(mo.d_nt_sorted, mo.triCap, need,
                     "normal tickets sorted alloc") &&
           ensureOne(mo.d_nt_keys_in, mo.triCap, need,
                     "normal keys_in alloc") &&
           ensureOne(mo.d_nt_keys_out, mo.triCap, need,
                     "normal keys_out alloc");
}

/// cub 临时缓冲（三排序＋scan 共用；查询按实际 n、缓冲只增不减——K2 纪律；
/// tmpNeed==0 垫 1B：nullptr+0 传入实调用会被 cub 解释为查询模式〔静默无
/// 输出〕——vfg_sort.cu 头注坑）。失败/分配失败置 mo.error（本助手自含）
bool ensureCubTmp(MeshOut& mo, size_t need) {
    if (need == 0) need = 1;
    if (mo.d_cub_tmp && mo.cub_tmp_bytes >= need) return true;
    void* nd = nullptr;
    if (!cudaOk(::cudaMalloc(&nd, need), "mc cub temp alloc")) {
        mo.error |= kMcErrAlloc;
        return false;
    }
    ::cudaFree(mo.d_cub_tmp);
    mo.d_cub_tmp = nd;
    mo.cub_tmp_bytes = need;
    return true;
}

/// cub SortPairs 查询→ensure→执行（begin/end_bit 显式全 64 位：语义同默认，
/// 且使 stream 落位正确形参〔CCCL 重载集 DecomposerT 变体坑——K2 先例〕）。
/// API 失败置 kMcErrCuda、分配失败 kMcErrAlloc（mo.error——本助手自含）
template <typename ValueT>
bool radixSortPairs(MeshOut& mo, uint64_t* keysIn, uint64_t* keysOut,
                    ValueT* valsIn, ValueT* valsOut, size_t n,
                    cudaStream_t stream, const char* what) {
    size_t tmpNeed = 0;
    if (!cudaOk(cub::DeviceRadixSort::SortPairs(
                    nullptr, tmpNeed, keysIn, keysOut, valsIn, valsOut, int(n),
                    0, int(sizeof(uint64_t) * 8), stream),
                "mc cub sort temp size query")) {
        mo.error |= kMcErrCuda;
        return false;
    }
    if (!ensureCubTmp(mo, tmpNeed)) return false;
    if (!cudaOk(cub::DeviceRadixSort::SortPairs(
                    mo.d_cub_tmp, mo.cub_tmp_bytes, keysIn, keysOut, valsIn,
                    valsOut, int(n), 0, int(sizeof(uint64_t) * 8), stream),
                what)) {
        mo.error |= kMcErrCuda;
        return false;
    }
    return true;
}

/// cub ExclusiveSum（K3a 同式；错误位同 radixSortPairs 自含）
bool exclusiveSumFlags(MeshOut& mo, uint32_t* in, uint32_t* out, size_t n,
                       cudaStream_t stream) {
    size_t tmpNeed = 0;
    if (!cudaOk(cub::DeviceScan::ExclusiveSum(nullptr, tmpNeed, in, out,
                                              int(n), stream),
                "mc cub scan temp size query")) {
        mo.error |= kMcErrCuda;
        return false;
    }
    if (!ensureCubTmp(mo, tmpNeed)) return false;
    if (!cudaOk(cub::DeviceScan::ExclusiveSum(mo.d_cub_tmp, mo.cub_tmp_bytes,
                                              in, out, int(n), stream),
                "cub ExclusiveSum")) {
        mo.error |= kMcErrCuda;
        return false;
    }
    return true;
}

/// 设备哨兵 D2H 轮询（返回时已同步；非零＝log＋镜像 mo 返 false）
bool pollDeviceError(MeshOut& mo, const char* what) {
    unsigned e = 0;
    if (!cudaOk(::cudaMemcpy(&e, mo.d_error, sizeof(uint32_t),
                             cudaMemcpyDeviceToHost),
                "mcCompact error D2H")) {
        mo.error |= kMcErrCuda;
        return false;
    }
    if (e != 0) {
        CALIB_LOG_ERROR("{}: device sticky error {} ({:#x})", what,
                        mcErrorText(e), e);
        mo.error |= e;
        return false;
    }
    return true;
}

}  // namespace

// ============================================================
// host API（MeshOut 生命周期＋mcCompact 编排——发射于所给流，返回前同步）
// ============================================================

bool meshOutCreate(MeshOut& mo) {
    mo = MeshOut{};
    do {
        if (!cudaOk(::cudaMalloc(reinterpret_cast<void**>(&mo.d_error),
                                 sizeof(uint32_t)),
                    "mesh error alloc"))
            break;
        if (!cudaOk(::cudaMemset(mo.d_error, 0, sizeof(uint32_t)),
                    "mesh error zero"))
            break;
        return true;
    } while (false);
    meshOutDestroy(mo);
    mo.error |= kMcErrAlloc;
    return false;
}

void meshOutDestroy(MeshOut& mo) {
    ::cudaFree(mo.d_verts);
    ::cudaFree(mo.d_normals);
    ::cudaFree(mo.d_indices);
    ::cudaFree(mo.d_error);
    ::cudaFree(mo.d_ekeys_in);
    ::cudaFree(mo.d_ekeys_out);
    ::cudaFree(mo.d_edges_sorted);
    ::cudaFree(mo.d_eflags);
    ::cudaFree(mo.d_escan);
    ::cudaFree(mo.d_esegs);
    ::cudaFree(mo.d_uniq);
    ::cudaFree(mo.d_keypos);
    ::cudaFree(mo.d_tkeys_in);
    ::cudaFree(mo.d_tkeys_out);
    ::cudaFree(mo.d_tris_sorted);
    ::cudaFree(mo.d_nt);
    ::cudaFree(mo.d_nt_sorted);
    ::cudaFree(mo.d_nt_keys_in);
    ::cudaFree(mo.d_nt_keys_out);
    ::cudaFree(mo.d_cub_tmp);
    mo = MeshOut{};
}

void meshOutClear(MeshOut& mo) {
    // memset 失败＝状态不明——置粘性硬错，不得盲目复位 host 错误位
    //（activeListClear/ticketStoreClear 同款纪律）
    const bool okE =
        !mo.d_error ||
        cudaOk(::cudaMemset(mo.d_error, 0, sizeof(uint32_t)),
               "mesh clear error");
    if (okE) {
        mo.error = 0;
        mo.vertCount = mo.triCount = 0;   // 新起始（保容量保指针）
    } else {
        mo.error |= kMcErrCuda;
    }
}

bool meshOutDownload(const MeshOut& mo, std::vector<float>& verts,
                     std::vector<float>& normals,
                     std::vector<uint32_t>& indices) {
    if (mo.error || !mo.d_error) return false;
    // vertCap/triCap 记元素数（3×顶点/三角数——scratch 配额同尺）
    if (3 * mo.vertCount > mo.vertCap || 3 * mo.triCount > mo.triCap)
        return false;
    verts.resize(3 * mo.vertCount);
    normals.resize(3 * mo.vertCount);
    indices.resize(3 * mo.triCount);
    if (mo.vertCount > 0) {
        if (!cudaOk(::cudaMemcpy(verts.data(), mo.d_verts,
                                 verts.size() * sizeof(float),
                                 cudaMemcpyDeviceToHost),
                    "mesh verts D2H") ||
            !cudaOk(::cudaMemcpy(normals.data(), mo.d_normals,
                                 normals.size() * sizeof(float),
                                 cudaMemcpyDeviceToHost),
                    "mesh normals D2H"))
            return false;
    }
    if (mo.triCount > 0) {
        if (!cudaOk(::cudaMemcpy(indices.data(), mo.d_indices,
                                 indices.size() * sizeof(uint32_t),
                                 cudaMemcpyDeviceToHost),
                    "mesh indices D2H"))
            return false;
    }
    return true;
}

bool mcCompact(Table& t, float grid, EdgeStore& es, TriStore& tst, MeshOut& mo,
               cudaStream_t stream) {
    // 入口 sticky 门——死组件置自身位拒载，健康方不毒化（mcEmit 先例）：
    // MeshOut → 两仓 → 表（poll 后查）
    if (mo.error) {
        CALIB_LOG_ERROR("mcCompact: mesh-out sticky error {} ({:#x}) -- refused",
                        mcErrorText(mo.error), mo.error);
        return false;
    }
    if (es.error) {
        CALIB_LOG_ERROR("mcCompact: edge store sticky error {} ({:#x}) -- refused",
                        mcErrorText(es.error), es.error);
        return false;
    }
    if (tst.error) {
        CALIB_LOG_ERROR("mcCompact: tri store sticky error {} ({:#x}) -- refused",
                        mcErrorText(tst.error), tst.error);
        return false;
    }
    tablePollState(t);
    if (t.error) {
        CALIB_LOG_ERROR("mcCompact: table sticky error {} ({:#x}) -- refused",
                        errorText(t.error), t.error);
        mo.error |= (t.error & kErrProbeOverflow) ? kMcErrProbeOverflow
                                                  : kMcErrCuda;
        return false;
    }
    // not-ready 检查（空指针→各自位；表位＝kErrCuda——mcEmit 同款）
    if (!mo.d_error) {
        CALIB_LOG_ERROR("mcCompact: mesh-out not ready (error={})",
                        static_cast<const void*>(mo.d_error));
        mo.error |= kMcErrCuda;
        return false;
    }
    if (!es.d || !es.d_count || !es.d_error) {
        CALIB_LOG_ERROR("mcCompact: edge store not ready (d={})",
                        static_cast<const void*>(es.d));
        es.error |= kMcErrCuda;
        return false;
    }
    if (!tst.d || !tst.d_count || !tst.d_error) {
        CALIB_LOG_ERROR("mcCompact: tri store not ready (d={})",
                        static_cast<const void*>(tst.d));
        tst.error |= kMcErrCuda;
        return false;
    }
    if (!t.keys || !t.d_error) {
        CALIB_LOG_ERROR("mcCompact: table not ready (keys={})",
                        static_cast<const void*>(t.keys));
        t.error |= kErrCuda;
        return false;
    }
    const size_t nE = edgeStoreCount(es);
    const size_t nT = triStoreCount(tst);
    if (nE == SIZE_MAX || nT == SIZE_MAX) {
        mo.error |= kMcErrCuda;
        return false;
    }
    if (nE > size_t(0x7fffffff) || nT > size_t(0x7fffffff) ||
        nT > size_t(0x7fffffff) / 3) {   // cub num_items int 域（法向票据 3×）
        CALIB_LOG_ERROR(
            "mcCompact: n exceeds cub int limit (nE={} nT={})", nE, nT);
        mo.error |= kMcErrOverflow;
        return false;
    }
    // 设备哨兵复位（同流有序；错误位不复位＝sticky，新起始走 meshOutClear）
    if (!cudaOk(::cudaMemsetAsync(mo.d_error, 0, sizeof(uint32_t), stream),
                "mcCompact sentinel reset")) {
        mo.error |= kMcErrCuda;
        return false;
    }
    mo.vertCount = mo.triCount = 0;
    size_t nseg = 0;

    // —— C1 棱票排序（ekey u64 升序 stable；结果落 scratch——store 零改动）——
    if (nE > 0) {
        if (!ensureEdgeSortScratch(mo, nE)) {
            mo.error |= kMcErrAlloc;
            return false;
        }
        mcEdgeKeyKernel<<<gridOf(nE), kBlock, 0, stream>>>(es.d, mo.d_ekeys_in,
                                                           nE);
        if (!cudaOk(cudaGetLastError(), "mcEdgeKeyKernel launch")) {
            mo.error |= kMcErrCuda;
            return false;
        }
        if (!radixSortPairs(mo, mo.d_ekeys_in, mo.d_ekeys_out, es.d,
                            mo.d_edges_sorted, nE, stream,
                            "cub SortPairs (edge)"))
            return false;   // 位已由助手置
    }

    // —— C2 段边界＋代表（flag＋ExclusiveSum＋compact；nseg 回读→代表→
    //    C3 世界化——同流两级同步〔compact 后回读 nseg、代表后轮询哨兵〕）——
    if (nE > 0) {
        if (!ensureEdgeSegScratch(mo, nE)) {
            mo.error |= kMcErrAlloc;
            return false;
        }
        mcEdgeFlagKernel<<<gridOf(nE), kBlock, 0, stream>>>(
            mo.d_edges_sorted, mo.d_eflags, nE);
        if (!cudaOk(cudaGetLastError(), "mcEdgeFlagKernel launch")) {
            mo.error |= kMcErrCuda;
            return false;
        }
        if (!exclusiveSumFlags(mo, mo.d_eflags, mo.d_escan, nE, stream))
            return false;
        mcEdgeCompactKernel<<<gridOf(nE), kBlock, 0, stream>>>(
            mo.d_edges_sorted, nE, mo.d_eflags, mo.d_escan, mo.d_esegs,
            mo.d_uniq);
        if (!cudaOk(cudaGetLastError(), "mcEdgeCompactKernel launch")) {
            mo.error |= kMcErrCuda;
            return false;
        }
        if (!cudaOk(::cudaStreamSynchronize(stream), "mcCompact C2 sync")) {
            mo.error |= kMcErrCuda;
            return false;
        }
        // 段数＝scan[n-1]+flags[n-1]（末票独占和——无设备计数器；流已同步，
        // 默认流 8B D2H 无依赖风险——K3a 同式）
        uint32_t lastScan = 0, lastFlag = 0;
        if (!cudaOk(::cudaMemcpy(&lastScan, &mo.d_escan[nE - 1],
                                 sizeof(uint32_t), cudaMemcpyDeviceToHost),
                    "seg count D2H (scan)") ||
            !cudaOk(::cudaMemcpy(&lastFlag, &mo.d_eflags[nE - 1],
                                 sizeof(uint32_t), cudaMemcpyDeviceToHost),
                    "seg count D2H (flag)")) {
            mo.error |= kMcErrCuda;
            return false;
        }
        nseg = size_t(lastScan) + size_t(lastFlag);
        if (!ensureVertScratch(mo, nseg)) {
            mo.error |= kMcErrAlloc;
            return false;
        }
        mcEdgeRepKernel<<<gridOf(nseg), kBlock, 0, stream>>>(
            mo.d_edges_sorted, mo.d_esegs, nseg, mo.d_keypos, mo.d_error);
        if (!cudaOk(cudaGetLastError(), "mcEdgeRepKernel launch")) {
            mo.error |= kMcErrCuda;
            return false;
        }
        mcWorldKernel<<<gridOf(nseg), kBlock, 0, stream>>>(
            mo.d_keypos, nseg, grid, mo.d_verts);
        if (!cudaOk(cudaGetLastError(), "mcWorldKernel launch")) {
            mo.error |= kMcErrCuda;
            return false;
        }
        if (!cudaOk(::cudaStreamSynchronize(stream), "mcCompact C2/C3 sync")) {
            mo.error |= kMcErrCuda;
            return false;
        }
        if (!pollDeviceError(mo, "mcEdgeRepKernel")) return false;
    }

    // —— C4 三角票排序（复合键 (cubeKey<<3)|slot 升序——键唯一序确定）——
    if (nT > 0) {
        if (!ensureTriSortScratch(mo, nT)) {
            mo.error |= kMcErrAlloc;
            return false;
        }
        mcTriKeyKernel<<<gridOf(nT), kBlock, 0, stream>>>(tst.d, mo.d_tkeys_in,
                                                          nT);
        if (!cudaOk(cudaGetLastError(), "mcTriKeyKernel launch")) {
            mo.error |= kMcErrCuda;
            return false;
        }
        if (!radixSortPairs(mo, mo.d_tkeys_in, mo.d_tkeys_out, tst.d,
                            mo.d_tris_sorted, nT, stream,
                            "cub SortPairs (tri)"))
            return false;
    }

    // —— C5 展开（二分成 idx＋wound 展开＋索引＋法向票据）＋C6 法向票据
    //    排序＋每顶点串行累加。哨兵轮询合并至末 sync（中间硬错下后续核
    //    对垃圾票据空转——输出整体作废，仅错误位保真）——
    if (nT > 0) {
        if (!ensureTriOutScratch(mo, nT)) {
            mo.error |= kMcErrAlloc;
            return false;
        }
        mcExpandKernel<<<gridOf(nT), kBlock, 0, stream>>>(
            mo.d_tris_sorted, nT, mo.d_uniq, nseg, mo.d_keypos, mo.d_indices,
            mo.d_nt, mo.d_error);
        if (!cudaOk(cudaGetLastError(), "mcExpandKernel launch")) {
            mo.error |= kMcErrCuda;
            return false;
        }
        const size_t nnt = 3 * nT;
        mcNormKeyKernel<<<gridOf(nnt), kBlock, 0, stream>>>(
            mo.d_nt, mo.d_nt_keys_in, nnt);
        if (!cudaOk(cudaGetLastError(), "mcNormKeyKernel launch")) {
            mo.error |= kMcErrCuda;
            return false;
        }
        if (!radixSortPairs(mo, mo.d_nt_keys_in, mo.d_nt_keys_out, mo.d_nt,
                            mo.d_nt_sorted, nnt, stream,
                            "cub SortPairs (normal)"))
            return false;
    }
    if (nseg > 0) {
        mcNormalAccumKernel<<<gridOf(nseg), kBlock, 0, stream>>>(
            mo.d_nt_keys_out, mo.d_nt_sorted, (nT > 0 ? 3 * nT : 0), nseg,
            mo.d_normals);
        if (!cudaOk(cudaGetLastError(), "mcNormalAccumKernel launch")) {
            mo.error |= kMcErrCuda;
            return false;
        }
    }
    if (!cudaOk(::cudaStreamSynchronize(stream), "mcCompact C6 sync")) {
        mo.error |= kMcErrCuda;
        return false;
    }
    if (!pollDeviceError(mo, "mcCompact")) return false;

    // —— C7 计数回读（host 镜像；verts/indices 供 meshOutDownload 拼装）——
    mo.vertCount = nseg;
    mo.triCount = nT;
    return true;
}

}  // namespace vfg
