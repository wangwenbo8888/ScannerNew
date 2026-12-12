#pragma once
// ============================================================================
// vfg_fuse.h — 【M1 Task 7＋Task 8＋Task 9＋Task 10】K0 变换＋K1 泼溅出票
//              ＋K2 稳定排序＋K3 段边界与秩中位＋K5 场更新（host API；
//              K0/K1/K3b/K5 内核见 vfg_fuse.cu，K2 排序与 K3a 段表见
//              vfg_sort.cu）
// ============================================================================
// 数据流：sensor 系 float 点列＋位姿（R,t）→ K0 world=float(R·p) → K1 逐点
// 球窗/横向窗泼溅 → 票据流 {key,sdf} → K2 按 key 稳定升序（cub radix——
// K3 秩中位/K5 入表由后续任务接）。
// bit-exact 映射法典（CPU vf_impl.cpp:367-371/:62-90 ↔ CUDA 表达式逐行对照；
// 行号截至 261123）
// 见 vfg_math.h 头注释——数值纪律的家。
//
// —— 精度用点（Task 5 实测产线混合精度终态，最高优先）——
// 产线 Initialize(opt{grid_size=float})＋SetGrid(g) 终态：
//   opt.grid_size ＝ float(g)（如 0.3f＝0.30000001192092896）
//   trunc         ＝ 3.0×double(g)（如 0.89999999999999991）——两者不同源！
// 窗数学 grid＝double(grid_size)（float 提升值）——球窗 d²=9 环因此被严格
// 大于判掉（93 vs 123 格差的根因）。SplatParams 以产线两字段原值入参
// （float grid_size＋double trunc），精度口径在接口处锁死。
//
// —— 票据仓纪律 ——
//   · Ticket 16B（key u64＋sdf f32＋pad u32）；host grow-only（帧首检查扩容，
//     分配失败＝粘性硬错）；跨帧复用不每帧 malloc。
//   · 容量构造上界：max(123, 球窗格数)×n——123＝d²≤9 闭球格数（生产 3×trunc
//     口径；Task 5 实测 FP 生效 93 格）；球窗格数＝host 同款判定精确计数
//     （sphereCellBound——非 3×trunc 的 config 也构造安全）。
//   · d_overflow 哨兵：写槽越界（≥cap）→ atomicOr 置位 → host 粘性硬错
//     （绝不静默；ticketStoreClear 复位新起始）。
//   · K2 排序 scratch（d_alt/d_keys_in/d_keys_out/cub 临时）同仓统一管理，
//     grow-only 跨帧复用（避免 399 帧每帧 cudaMalloc）；见 struct 内注。
//   · host 接口同步语义（默认流＋返回前同步）——沿 vfg_table.h 惯例。
// ============================================================================
#include <cuda_runtime.h>  // cudaStream_t（K2 排序入参——Task 11 单流编排预留）

#include <cstddef>
#include <cstdint>
#include <vector>

#include "vfg_table.h"  // vfg::Table（K5 applyVotes 入参——Task 10）

namespace vfg {

/// 票据（16B）：key＝PackKey 20bit 补码格键（与 CPU vf_core.cpp:24-29 逐位
/// 同——设备侧 vfgPackKey，Task 6 已锁定键位级对拍）；sdf＝票值
/// (float)clamp(along/τ,−1,1)；_pad 仅对齐（写 0，不读）。
struct Ticket {
    uint64_t key;
    float sdf;
    uint32_t _pad;
};
static_assert(sizeof(Ticket) == 16, "Ticket 须 16B 紧凑");

/// K3a 段表项（Task 9；内部中间产物——vfg_sort.cu 生成、K3b 中位核消费）：
/// start＝段首在有序票据流中的下标。len 不落表——由下一段 start 差分求得
/// （末段经哨兵段 segs[nseg].start＝n，全段同式无特判）。_pad 写 0 不读。
struct VoteSegment {
    uint64_t key;
    uint32_t start;
    uint32_t _pad;
};
static_assert(sizeof(VoteSegment) == 16, "VoteSegment 须 16B 紧凑");

/// sticky 错误位（可叠加；纪律同 vfg_table.h ErrorBits）
enum SplatErrorBits : uint32_t {
    kSplatErrNone = 0,
    kSplatErrAlloc = 1u << 0,    ///< 票据/点列缓冲分配失败（粘性）
    kSplatErrCuda = 1u << 1,     ///< CUDA API/内核失败（粘性）
    kSplatErrOverflow = 1u << 2, ///< 票据写槽 ≥cap（设备哨兵转发；粘性硬错）
};

/// 错误位→诊断文本（静态串，勿 free）——照 vfg_table.h errorText 先例
/// （多位置位时报首个命中位；完整位形以调用侧十六进制打印为准）
const char* splatErrorText(uint32_t bits);

/// 帧参数（产线两字段原值入参——精度口径见头注释）
struct SplatParams {
    double R[9];      ///< world-from-sensor 行主序
    double t[3];      ///< 平移
    float grid_size;  ///< 产线 opt.grid_size（float 原值）
    double trunc;     ///< 产线 impl->trunc（double 原值；生产＝3.0×grid config）
};

/// 票据仓（host 侧 grow-only；跨帧复用）
struct TicketStore {
    Ticket* d = nullptr;          ///< 票据数组（设备）
    unsigned* d_count = nullptr;  ///< 票数 u32（每块一笔 atomicAdd 累加）
    uint32_t* d_error = nullptr;  ///< 设备 sticky 错误旗标（溢出哨兵）
    float* d_pts = nullptr;       ///< 点列上传缓冲（设备，grow-only）
    size_t cap = 0;               ///< 票据容量（票数）
    size_t pts_cap = 0;           ///< 点列容量（float 计）
    uint32_t error = 0;           ///< host sticky 镜像（置位后 splatFrame 拒载）
    // —— K2 排序 scratch（Task 8；grow-only 跨帧复用——避免每帧 cudaMalloc；
    //    容量按 ts.cap 配额：ping-pong 两票据缓冲恒同额，指针交换不破坏
    //    cap 元数据真实性）——
    Ticket* d_alt = nullptr;       ///< ping-pong 票据输出（cub 禁 in-place 重叠）
    uint64_t* d_keys_in = nullptr; ///< 键抽取 scratch（AoS 票 → 连续 u64 键）
    uint64_t* d_keys_out = nullptr;///< 排序键输出 scratch（键内嵌于票，纯过渡）
    void* d_cub_tmp = nullptr;     ///< cub 临时缓冲（K2 排序/K3a 扫描共用；大小查询按实际票数，缓冲只增不减）
    size_t sort_cap = 0;           ///< 键/票据 scratch 容量（票数计）
    size_t cub_tmp_bytes = 0;      ///< d_cub_tmp 实配字节数
    // —— K3 段表 scratch（Task 9；grow-only 跨帧复用——同 K2 纪律）——
    uint32_t* d_seg_flags = nullptr;    ///< 段首旗标（flag[i]=i==0||key[i]!=key[i-1]）
    uint32_t* d_seg_scan = nullptr;     ///< 旗标 exclusive scan（＝票 i 的段下标）
    VoteSegment* d_segments = nullptr;  ///< 段表（nseg 段＋哨兵段 [nseg]——len 差分用）
    size_t seg_cap = 0;                 ///< K3 scratch 容量（票数计；段表实配＋1 哨兵）
};

/// 建仓：分配 d_count/d_error（清零）＋可选首批票据容量；失败＝粘性错误＋false
bool ticketStoreCreate(TicketStore&, size_t minTickets);

/// 释放全部设备内存并复位（空仓/错误态安全）
void ticketStoreDestroy(TicketStore&);

/// 清仓：计数/错误旗标复位（保容量保指针——粘性错误的新起始）
void ticketStoreClear(TicketStore&);

/// 当前票数（D2H 同步；错误态/无仓 → SIZE_MAX）
size_t ticketStoreCount(const TicketStore&);

/// D2H 取前 count 笔（同步；count>cap 或错误态 → false）
bool ticketStoreDownload(const TicketStore&, size_t count,
                         std::vector<Ticket>& out);

/// K0＋K1 合核泼溅（同步语义）：帧首 grow-only 扩容（max(123,球窗格数)×n）
/// → 点列 H2D → 内核 → 同步 → poll（票数＋设备哨兵→host 粘性镜像）。
/// outCount 可空。错误态（sticky）入口拒载返回 false。
bool splatFrame(TicketStore&, const float* h_pts, size_t n,
                const SplatParams&, size_t* outCount = nullptr);

/// 球窗格数：host 同款 double 判定（((d²·grid)·grid) ≤ τ·τ）对 d∈[−r,r]³
/// 精确计数——生产 3×trunc 口径＝93（d²=9 环被 FP 严格大于判掉）；
/// 全精确口径（如 grid=0.5f、τ=1.5）＝123（闭球 d²≤9）。
size_t sphereCellBound(double grid, double tau);

/// host 票据注入：h[0..n) H2D ＋ d_count 置 n（grow-only 扩容）。固定输入序
/// 的测试/确定性重放入口（K2 稳定性单测的乱序输入来源）。错误纪律同
/// splatFrame（sticky；n==0＝清计数直通）。
bool ticketStoreUpload(TicketStore&, const Ticket* h, size_t n);

/// 【M1 Task 8】K2 排序：仓内全部票据（d_count 笔）按 key（u64）稳定升序
/// （cub::DeviceRadixSort::SortPairs；实现见 vfg_sort.cu——cub 编译隔离 TU）。
/// 原地 ping-pong：结果经指针交换回主缓冲（ts.d 恒持当前有效票据＝排序后
/// 票据；d_count 不变）。前置：票数已定（上游 splatFrame 同步语义返回后）。
/// stream＝发射流（0＝默认流）；返回前同步该流。错误纪律同 splatFrame。
/// 内部计数 D2H 经默认流（前置成立时无排序依赖）。
bool sortTickets(TicketStore&, cudaStream_t stream);

/// 【M1 Task 9】K3 投票（16B）：key＝段键；median＝段内 sdf 上中位（秩
/// n/2——CPU vf_impl.cpp:95-96 nth_element(v.begin()+size()/2) 同义）。
/// 供 K5 场更新消费。_pad 写 0 不读。
struct Vote {
    uint64_t key;
    float median;
    uint32_t _pad;
};
static_assert(sizeof(Vote) == 16, "Vote 须 16B 紧凑");

/// 投票仓（host 侧 grow-only；跨帧复用）。错误纪律挂 TicketStore：仓本身无
/// 独立粘错位——medianVotes 的分配/内核失败置 ts.error（管线粘性门在 ts）。
struct VoteStore {
    Vote* d = nullptr;   ///< 投票数组（设备）
    size_t cap = 0;      ///< 容量（段数计）
};

/// 释放投票仓设备内存并复位（空仓安全）
void voteStoreDestroy(VoteStore&);

/// D2H 取前 count 笔投票（同步；count>cap → false）
bool voteStoreDownload(const VoteStore&, size_t count,
                       std::vector<Vote>& out);

/// 【M1 Task 9】K3a 段表构建：有序票据流 → 段表 {key,start}（flag 内核＋
/// cub::DeviceScan::ExclusiveSum＋compact 内核；实现见 vfg_sort.cu——cub
/// 编译隔离 TU，段表落 ts.d_segments）。前置：仓内票据已按 key 升序
/// （sortTickets 后）——未排序输入不报错，段＝按键分 run（语义弱化）。
/// 哨兵段 [nseg].start＝n（末段 len 差分）；段数经 outSegCount 带出（可空）。
/// stream＝发射流（0＝默认流）；返回前同步该流。错误纪律同 sortTickets。
bool buildVoteSegments(TicketStore&, cudaStream_t stream,
                       size_t* outSegCount = nullptr);

/// 【M1 Task 9】K3 段边界＋秩中位＝buildVoteSegments（K3a）＋中位核（K3b，
/// vfg_fuse.cu）：每段一 warp shuffle bitonic（段长≤32）；33..1024 每段一
/// block shared bitonic；>1024 每段一 block 迭代秩选择（防御路径——K1 出票
/// 的工程上界远小于此）。前置：仓内票据已按 key 升序（sortTickets 后）——
/// 乱序输入静默产出错段（段＝按键分 run，见 buildVoteSegments 契约）。
/// float 域比较（无 u32 位变换 bug 面；秩选择路径的
/// u32 单调映射作位型全序——兼二分格点与 ±0 并列破并列）。输出投票 vs.d[0..nseg)（按键升序对齐段序）
/// → 供 K5 场更新消费。确定性：median＝秩统计量（与段内并列序/输入乱序无
/// 关）＋定长比较网络＋每段单写者。outCount 可空；返回前同步该流。
bool medianVotes(TicketStore&, VoteStore&, cudaStream_t stream,
                 size_t* outCount = nullptr);

/// 【M1 Task 10】K5 场更新：VoteStore 内 {key,median} 流写入表——融合域
/// 收官数学核（CPU 金标准 vf_impl.cpp:93-107 vote 分支帧末聚合的设备镜像）。
/// 每段一线程（Vote 流每 key 恰一条——无同 key 竞争）：vfgProbeClaim CAS
/// 占槽＋newly 旗标分派——新格 tsdf=median/weight=1.0f 直写（:98-100）；
/// 旧格先 weight+=1.0f 再 tsdf=(tsdf*(w1−1.0f)+median)/w1（:103-106——float
/// 域 __f*_rn 逐运算镜像，禁 FMA；法典函数 vfg_math.h vfgVote*）。
/// votes＝投票数（＝段数——medianVotes outCount 带出，调用方透传）。
/// 确定性：每 key 单写者（段唯一）＋CAS 只影响布局不影响内容；跨帧递推
/// 序由调用序（帧序）保证（Task 11 单流编排）。不自动扩容（rehash 决策
/// 归帧间编排——tableGrowIfNeeded 由调用方调）。错误纪律两处：ts sticky
/// SplatErrorBits（管线门）＋Table error 位（表门）——设备探测超限经
/// tablePollState 聚合到表位后镜像置 ts 位。返回前同步该流。
bool applyVotes(Table& table, TicketStore& ts, const VoteStore& vs,
                size_t votes, cudaStream_t stream);

/// 【M2 Task 14】B1 BlurField：六邻面 Jacobi 场模糊（CPU 金标准
/// vf_impl.cpp:250-271 截至 261123 的设备镜像——blur 数学本体零改动）。
/// d_pp[0]/d_pp[1]＝ping-pong 双缓冲（各 ≥table.capacity floats，调用方
/// 管理与扩容）；rounds 轮读 A 写 B 交替（轮内一律读 A＝CPU old 快照语义），
/// 首轮前 D2D 播种 table.tsdf→pp[0]、末轮后回写 pp[rounds&1]→table.tsdf。
/// 数学：邻序 {+x,−x,+y,−y,+z,−z}（:261）串行 6 步 double 累加 float 邻值；
/// n==0 不动（B=A）；avg=sum/n；B=float(v+0.5·(avg−v))（:266-268 逐运算，
/// VFG_* 禁 FMA）。rounds<=0＝no-op（CPU for 0 轮同义）。
/// 错误＝Table error 位 sticky＋false；返回前同步该流。
bool blurField(Table& t, float* d_pp[2], int rounds, cudaStream_t stream);

}  // namespace vfg
