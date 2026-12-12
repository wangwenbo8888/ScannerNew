// ============================================================================
// vfg_sort.cu — 【M1 Task 8＋Task 9】K2 票据排序（cub radix stable）
//               ＋K3a 段表构建（flag＋exclusive scan＋compact）
// ============================================================================
// 裁定（独立 TU）：cub 头引入会使宿主 TU 编译时长 +~50s 量级（Task 6
// vfg_table.cu 引 cub 的实测口径）——隔离到排序单元，K0/K1 数学核心 TU
// （vfg_fuse.cu）保持快速迭代。构建经既有 GLOB（zg/fusion/gpu/*.cu
// CONFIGURE_DEPENDS）自动纳入，零 CMake 改动；-fmad=false per-source 照目录
// 纪律（排序无浮点运算——于此为无害一致性）。
//
// 裁定（value＝Ticket 16B 原样，不做 u64 组合/序号次键）：cub
// DeviceRadixSort::SortPairs 仅对 KeyT 做 radix 位提取，ValueT 为纯搬运
// payload（trivially copyable 即可，16B 聚合合法；契约另钉死四段缓冲禁
// in-place 重叠——见 device_radix_sort.cuh 头注）。设计已论证：中位是秩
// 统计量、与并列打破方式无关——stable radix 的并列保序已足够（K3b 秩 n/2
// 中位、K5 单写递推、导出按 key 规范序均不依赖段内具体并列序）。序号组合
// 方案（(seq<<32)|sdf_bits 类）须加 iota/pack/unpack 内核且无正确性收益
// ——弃。段内并列序非确定是良性的：K1 出票序因块调度非确定，stable 排序
// 后同 key 段内序＝"某确定于输入序的排列"（单测 SortStability 锁契约），
// 链路确定性不受影响。
//
// 票据池纪律：scratch（d_alt/d_keys_in/d_keys_out/cub 临时）由 TicketStore
// 统一管理、grow-only 跨帧复用（避免 399 帧每帧 cudaMalloc）；cub 临时
// "查询缓存复用"对象＝缓冲（cudaMalloc 只在不足时发生）——查询本身是纯
// host 端算术（不发射设备工作）且 cub 对临时大小随 num_items 无单调性
// 契约（策略随规模切换），故按实际票数每次查询、不跨 n 缓存查询值。
// 原地语义：ping-pong 指针交换（ts.d <-> d_alt），ts.d 恒持当前有效票据；
// 两票据缓冲容量恒 >= ts.cap（scratch 按 ts.cap 配额）——交换不破坏 cap
// 元数据真实性（splatFrame/upload 的 ensureTicketCap 依赖 cap 判免扩）。
// 错误纪律照 splatFrame 先例（sticky SplatErrorBits；分配全检不 throw）。
// 字符串字面量一律 ASCII（nvcc DBCS 坑——目录三纪律之一）。
//
// K3a 裁定（Task 9）：段边界三件套中 exclusive scan 依赖 cub——放本 TU
// 复用已付的 cub 编译隔离成本（vfg_fuse.cu 保持无 cub 快迭代）；K3b 中位
// 核纯设备代码（无 cub 依赖）在 vfg_fuse.cu，经本头文件的
// buildVoteSegments/medianVotes 衔接。段表 scratch（d_seg_flags/d_seg_scan/
// d_segments）同仓统一 grow-only；cub 临时字节池与 K2 排序共用（同一查询
// 纪律：按实际 n 查询、缓冲只增不减）。段表容量按票数 n（段数上界＝全异
// 键），d_segments 实配 n+1——末位哨兵段（start＝n）使各段 len 差分同式。
// 段数 host 侧不经设备计数器：nseg＝scan[n-1]＋flags[n-1]（8B D2H，流已
// 同步后默认流取回——无依赖风险）。
// ============================================================================
#include "vfg_fuse.h"

#include <cuda_runtime.h>
#include <cub/cub.cuh>   // DeviceRadixSort（u64 键升序 stable；CUDA 12.6 自带）

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "common/calib_logging.h"

CALIB_DEFINE_LOG_TAG(09, VfgSort)

namespace vfg {
namespace {

constexpr int kBlock = 256;

/// 全检助手：失败＝log（调用方置 sticky 位）——vfg_fuse.cu 同款纪律
bool cudaOk(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        CALIB_LOG_ERROR("{}: {}", what, cudaGetErrorString(e));
        return false;
    }
    return true;
}

unsigned gridOf(size_t n) {  // n>=1 契约（调用方已处理 n==0）
    return unsigned((n + kBlock - 1) / kBlock);
}

/// AoS 票 -> 连续 u64 键（cub 需连续键数组；Ticket.key 为 16B 步长）
__global__ void extractKeysKernel(const Ticket* __restrict__ in,
                                  uint64_t* __restrict__ keys, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) keys[i] = in[i].key;
}

/// 排序 scratch 扩容（grow-only；按 need＝ts.cap 配额——ping-pong 两票据
/// 缓冲恒同额，指针交换不破坏 ts.cap 真实性）。失败＝新分配清光、仓原样
/// （粘性硬错位由调用方置）。
bool ensureSortScratch(TicketStore& ts, size_t need) {
    if (ts.sort_cap >= need && ts.d_alt && ts.d_keys_in && ts.d_keys_out)
        return true;
    const size_t cap = std::max(need, ts.sort_cap);
    Ticket* alt = nullptr;
    uint64_t *ki = nullptr, *ko = nullptr;
    const auto eA =
        ::cudaMalloc(reinterpret_cast<void**>(&alt), cap * sizeof(Ticket));
    const auto eI = eA == cudaSuccess
        ? ::cudaMalloc(reinterpret_cast<void**>(&ki), cap * sizeof(uint64_t))
        : cudaSuccess;
    const auto eO = eI == cudaSuccess
        ? ::cudaMalloc(reinterpret_cast<void**>(&ko), cap * sizeof(uint64_t))
        : cudaSuccess;
    if (eA != cudaSuccess || eI != cudaSuccess || eO != cudaSuccess) {
        if (alt) cudaFree(alt);
        if (ki) cudaFree(ki);
        if (ko) cudaFree(ko);
        CALIB_LOG_ERROR("sort scratch alloc failed ({} tickets): {}", cap,
                        cudaGetErrorString(eA != cudaSuccess
                                               ? eA
                                               : eI != cudaSuccess ? eI : eO));
        return false;
    }
    cudaFree(ts.d_alt);
    cudaFree(ts.d_keys_in);
    cudaFree(ts.d_keys_out);
    ts.d_alt = alt;
    ts.d_keys_in = ki;
    ts.d_keys_out = ko;
    ts.sort_cap = cap;
    return true;
}

/// K3a flag（Task 9）：段首旗标 u32——flag[i]＝(i==0 || key[i]!=key[i-1])，
/// 供 cub::DeviceScan::ExclusiveSum 消费（scan[i]＝票 i 的段下标）。
/// 前置：票据已按 key 升序（sortTickets 后）——未排序输入的"段"＝按键
/// 分 run（不报错，语义弱化——见 vfg_fuse.h 契约注）。
__global__ void segmentFlagKernel(const Ticket* __restrict__ in,
                                  uint32_t* __restrict__ flags, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    flags[i] = (i == 0 || in[i].key != in[i - 1].key) ? 1u : 0u;
}

/// K3a compact：段首票 → 段表 {key,start}（scan[i]＝段下标，唯一写者）。
/// 末票（i==n-1）补写哨兵段 [nseg]（start＝n；scan[n-1]+flags[n-1]==nseg
/// 恒成立）——K3b 各段 len＝segs[s+1].start−segs[s].start 全段同式无末段
/// 特判。哨兵与段写异槽（flags[n-1]==1 时写 [nseg-1] 与 [nseg]，==0 时
/// 仅哨兵 [nseg]——无覆盖）。
__global__ void segmentCompactKernel(const Ticket* __restrict__ in, size_t n,
                                     const uint32_t* __restrict__ flags,
                                     const uint32_t* __restrict__ scan,
                                     VoteSegment* __restrict__ segs) {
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
        s.key = in[i].key;
        s.start = uint32_t(i);
        s._pad = 0;
    }
}

/// K3 段表 scratch 扩容（grow-only；容量按票数 n——段数上界＝全异键；
/// d_segments 实配 n+1 哨兵位）。失败＝新分配清光、仓原样（粘性硬错位
/// 由调用方置）。
bool ensureSegScratch(TicketStore& ts, size_t need) {
    if (ts.seg_cap >= need && ts.d_seg_flags && ts.d_seg_scan && ts.d_segments)
        return true;
    const size_t cap = std::max(need, ts.seg_cap);
    uint32_t* fl = nullptr;
    uint32_t* sc = nullptr;
    VoteSegment* sg = nullptr;
    const auto eF =
        ::cudaMalloc(reinterpret_cast<void**>(&fl), cap * sizeof(uint32_t));
    const auto eS = eF == cudaSuccess
        ? ::cudaMalloc(reinterpret_cast<void**>(&sc), cap * sizeof(uint32_t))
        : cudaSuccess;
    const auto eG = eS == cudaSuccess
        ? ::cudaMalloc(reinterpret_cast<void**>(&sg),
                       (cap + 1) * sizeof(VoteSegment))
        : cudaSuccess;
    if (eF != cudaSuccess || eS != cudaSuccess || eG != cudaSuccess) {
        if (fl) cudaFree(fl);
        if (sc) cudaFree(sc);
        if (sg) cudaFree(sg);
        CALIB_LOG_ERROR("segment scratch alloc failed ({} tickets): {}", cap,
                        cudaGetErrorString(eF != cudaSuccess
                                               ? eF
                                               : eS != cudaSuccess ? eS : eG));
        return false;
    }
    cudaFree(ts.d_seg_flags);
    cudaFree(ts.d_seg_scan);
    cudaFree(ts.d_segments);
    ts.d_seg_flags = fl;
    ts.d_seg_scan = sc;
    ts.d_segments = sg;
    ts.seg_cap = cap;
    return true;
}

}  // namespace

// ============================================================
// host API（发射于所给流；返回前同步该流——沿 vfg_fuse.h 惯例）
// ============================================================

bool sortTickets(TicketStore& ts, cudaStream_t stream) {
    if (ts.error) {
        CALIB_LOG_ERROR("sortTickets: sticky error {} ({:#x}) -- refused",
                        splatErrorText(ts.error), ts.error);
        return false;
    }
    const size_t n = ticketStoreCount(ts);  // D2H 同步读计数（前置：票数已定）
    if (n == SIZE_MAX) {
        ts.error |= kSplatErrCuda;
        return false;
    }
    if (n == 0) return true;               // 空仓直通（无设备工作）
    if (n > size_t(0x7fffffff)) {          // cub num_items 为 int 域
        CALIB_LOG_ERROR("sortTickets: n={} exceeds cub int limit", n);
        ts.error |= kSplatErrOverflow;
        return false;
    }
    // scratch 按 ts.cap 配额（>= n 恒成立：票数不超容量）
    if (!ensureSortScratch(ts, ts.cap)) {
        ts.error |= kSplatErrAlloc;
        return false;
    }
    // cub 临时大小查询（纯 host 算术，按实际 n）＋ grow-only 缓冲复用。
    // begin/end_bit 显式全 64 位：语义同默认，且使 stream 落位正确形参
    // （CCCL 重载集含 DecomposerT 变体——缺省位参时 stream 会被误绑定）。
    // tmpNeed==0 哨兵垫 1B：nullptr+0 传入实调用会被 cub 解释为查询模式
    // （不排序不报错——静默无输出），非 null 缓冲＋size>=所需即安全。
    size_t tmpNeed = 0;
    if (!cudaOk(cub::DeviceRadixSort::SortPairs(
                    nullptr, tmpNeed, ts.d_keys_in, ts.d_keys_out, ts.d,
                    ts.d_alt, int(n), 0, int(sizeof(uint64_t) * 8), stream),
                "cub temp size query")) {
        ts.error |= kSplatErrCuda;
        return false;
    }
    if (tmpNeed == 0) tmpNeed = 1;
    if (tmpNeed > ts.cub_tmp_bytes) {  // 只在不足时重配（缓冲跨帧复用）
        void* nd = nullptr;
        if (!cudaOk(::cudaMalloc(&nd, tmpNeed), "cub temp alloc")) {
            ts.error |= kSplatErrAlloc;
            return false;
        }
        cudaFree(ts.d_cub_tmp);
        ts.d_cub_tmp = nd;
        ts.cub_tmp_bytes = tmpNeed;
    }
    // K2：key=u64 cellKey 升序 stable；value=Ticket 16B 原样（裁定见头注）
    extractKeysKernel<<<gridOf(n), kBlock, 0, stream>>>(ts.d, ts.d_keys_in, n);
    if (!cudaOk(cudaGetLastError(), "extractKeysKernel launch")) {
        ts.error |= kSplatErrCuda;
        return false;
    }
    if (!cudaOk(cub::DeviceRadixSort::SortPairs(
                    ts.d_cub_tmp, ts.cub_tmp_bytes, ts.d_keys_in, ts.d_keys_out,
                    ts.d, ts.d_alt, int(n), 0, int(sizeof(uint64_t) * 8),
                    stream),
                "cub SortPairs")) {
        ts.error |= kSplatErrCuda;
        return false;
    }
    if (!cudaOk(::cudaStreamSynchronize(stream), "sortTickets stream sync")) {
        ts.error |= kSplatErrCuda;
        return false;
    }
    // 原地 ping-pong：指针交换——ts.d 恒持当前有效（此处＝排序后）票据；
    // d_count/d_error 独立分配不受交换影响
    Ticket* t = ts.d;
    ts.d = ts.d_alt;
    ts.d_alt = t;
    return true;
}

bool buildVoteSegments(TicketStore& ts, cudaStream_t stream,
                       size_t* outSegCount) {
    if (ts.error) {
        CALIB_LOG_ERROR(
            "buildVoteSegments: sticky error {} ({:#x}) -- refused",
            splatErrorText(ts.error), ts.error);
        return false;
    }
    const size_t n = ticketStoreCount(ts);  // D2H 同步读计数（前置：票数已定）
    if (n == SIZE_MAX) {
        ts.error |= kSplatErrCuda;
        return false;
    }
    if (n == 0) {
        if (outSegCount) *outSegCount = 0;
        return true;                        // 空仓直通（无设备工作）
    }
    if (n > size_t(0x7fffffff)) {           // cub num_items 为 int 域
        CALIB_LOG_ERROR("buildVoteSegments: n={} exceeds cub int limit", n);
        ts.error |= kSplatErrOverflow;
        return false;
    }
    // 段表 scratch 按票数配额（段数上界＝全异键；哨兵位含内）
    if (!ensureSegScratch(ts, n)) {
        ts.error |= kSplatErrAlloc;
        return false;
    }
    segmentFlagKernel<<<gridOf(n), kBlock, 0, stream>>>(ts.d, ts.d_seg_flags,
                                                        n);
    if (!cudaOk(cudaGetLastError(), "segmentFlagKernel launch")) {
        ts.error |= kSplatErrCuda;
        return false;
    }
    // cub 临时字节池与 K2 排序共用（grow-only；查询按实际 n——同 sortTickets
    // 裁定：查询是纯 host 算术、临时大小随规模无单调性契约）。tmpNeed==0
    // 哨兵垫 1B：nullptr+0 传入会被 cub 解释为查询模式（同 K2 坑）。
    size_t tmpNeed = 0;
    if (!cudaOk(cub::DeviceScan::ExclusiveSum(nullptr, tmpNeed, ts.d_seg_flags,
                                              ts.d_seg_scan, int(n), stream),
                "cub scan temp size query")) {
        ts.error |= kSplatErrCuda;
        return false;
    }
    if (tmpNeed == 0) tmpNeed = 1;
    if (tmpNeed > ts.cub_tmp_bytes) {
        void* nd = nullptr;
        if (!cudaOk(::cudaMalloc(&nd, tmpNeed), "cub scan temp alloc")) {
            ts.error |= kSplatErrAlloc;
            return false;
        }
        cudaFree(ts.d_cub_tmp);
        ts.d_cub_tmp = nd;
        ts.cub_tmp_bytes = tmpNeed;
    }
    if (!cudaOk(cub::DeviceScan::ExclusiveSum(ts.d_cub_tmp, ts.cub_tmp_bytes,
                                              ts.d_seg_flags, ts.d_seg_scan,
                                              int(n), stream),
                "cub ExclusiveSum")) {
        ts.error |= kSplatErrCuda;
        return false;
    }
    // compact 与 scan 同流有序（设备侧依赖正确）；此后一次同步再取段数
    segmentCompactKernel<<<gridOf(n), kBlock, 0, stream>>>(
        ts.d, n, ts.d_seg_flags, ts.d_seg_scan, ts.d_segments);
    if (!cudaOk(cudaGetLastError(), "segmentCompactKernel launch")) {
        ts.error |= kSplatErrCuda;
        return false;
    }
    if (!cudaOk(::cudaStreamSynchronize(stream),
                "buildVoteSegments stream sync")) {
        ts.error |= kSplatErrCuda;
        return false;
    }
    // 段数＝scan[n-1]＋flags[n-1]（末票独占和——无设备计数器；流已同步，
    // 默认流 8B D2H 无依赖风险）
    uint32_t lastScan = 0, lastFlag = 0;
    if (!cudaOk(::cudaMemcpy(&lastScan, &ts.d_seg_scan[n - 1],
                             sizeof(uint32_t), cudaMemcpyDeviceToHost),
                "seg count D2H (scan)") ||
        !cudaOk(::cudaMemcpy(&lastFlag, &ts.d_seg_flags[n - 1],
                             sizeof(uint32_t), cudaMemcpyDeviceToHost),
                "seg count D2H (flag)")) {
        ts.error |= kSplatErrCuda;
        return false;
    }
    const size_t nseg = size_t(lastScan) + size_t(lastFlag);
    if (outSegCount) *outSegCount = nseg;
    return true;
}

}  // namespace vfg
