#pragma once
// ============================================================================
// zfo_integrate_refine.h — 【261129 原版复刻引擎 ZFO】BIG-A 的三段邻域细化
// ----------------------------------------------------------------------------
// 依据：docs/plans/orig-port/02c-biga-stages.md §1.2（FLUSH_Nk）、§2.0（规则表）、§2.1（收集
// 0x1807B24A0）、§2.2（批压入 0x1807B0040）、§2.3（访问邻居 0x1807B0120）、§2.4（细化 0x1807E80D0）、
// §2.6（细化求解器：标量 0x1807E6B80 / AVX 批 8 0x1807E75F0＋查表 exp 0x1807E8840）。
// 反汇编文本：Temp\opencode\zfo_impl\integrate\dis_1807B24A0.txt 等。
// 细化只读邻居的输出记录与 count，不写邻居；只改批内各项自己的 r->pos、r->n、r->valid、e->flags。
// ============================================================================
#include <cstdint>
#include <vector>

#include "zfo/zfo_store.h"

namespace zfo {

/// 批容量＝求解器批大小（mode 2 → 8）
constexpr int kRefineCap = 8;
/// 邻域记录上限：自己 ＋ 12 方向 × 每体素最多 3 条（主／second／暂存）
constexpr int kNbrMax = 37;

/// BIG-A 的工作项（原版 WorkItem28，P+0x40 / P+0x840 等）
struct RefineItem {
    int32_t hashIdx = 0;     // +0x00 哈希条目下标（第一层条目）
    int32_t outIdx = 0;      // +0x04 输出记录下标
    uint8_t vis0 = 0;        // +0x08 ≠0 → 目标是第二层条目 e->next
    uint8_t usedStore = 0;   // +0x09 ≠0 → 目标是暂存（对偶）条目
    int32_t x = 0, y = 0, z = 0;        // +0x0C..+0x14 格点整数坐标
    int32_t lx = 0, ly = 0, lz = 0;     // +0x18..+0x20 块内坐标
    int32_t base = 0;        // +0x24 块起始线性下标（＝h_index）
};

/// 批记录（原版 BatchRec3C，0x1807B0040 压入）
struct RefineBatchRec {
    RefineItem it;
    float meanPos[3];        // 邻域均值位置（含自己）
    float meanN[3];          // 邻域均值法线（含自己；已归一化；≤2 条时＝自己输出记录的 n）
    int32_t listStart = 0;   // 本项的邻域记录在 list 里的起始下标
    int32_t nFound = 0;      // 邻域记录数（含自己）
};

/// 收集结果（原版 NbrItem 的可变部分；list 为 P+0x1680 的 gather 缓冲）
struct Neighborhood {
    Rec list[kNbrMax];       // list[0]＝自己；只保证 pos/n 六个 float 有效（第 7 个 dword 原版不拷）
    int nFound = 0;          // 含自己
    float nNb = 0.0f;        // 不含自己（浮点计数）
    float meanPos[3] = {0, 0, 0};
    float meanN[3] = {0, 0, 0};
    int32_t listEntry[kNbrMax] = {0};   // 诊断：list[j] 来自哪个条目（store.entries() 下标；自己＝it.hashIdx）
};

/// 收集【0x1807B24A0】：自己在 list[0]，按固定顺序访问 12 个方向（6 面＋6 角），每个邻居体素最多取
/// 3 条（主 count>1、second count>1、暂存 count>2），入选条件 dot(e->view, n_j) > −0.17365 且 ≠ 0；
/// 最后求均值（inv＝(float)(1.0/(double)nb)，cnt>1 时法线均值在双精度里归一化）。
/// e＝目标条目（it.vis0 时为第二层条目）。
void GatherNeighborhood(VoxelStore& store, const Entry& e, const RefineItem& it, Neighborhood& out);

/// 细化求解（对 8 个 lane）：mode 0＝标量 0x1807E6B80（expf、Quake rsqrt 两步牛顿；批 1，只看 lane 0）；
/// mode 2＝AVX 批 8 0x1807E75F0 的标量逐 lane 复刻（查表 exp、批级回退、单精度除、vrsqrtps＋一步牛顿），
/// 8 个 lane 全算（nFound/listStart/mean 是 RefineCtx 的全部 8 项，含残留 lane）。
/// list／nFound／listStart／mean 的含义同原版；输出 out[k]＝第 k 个 lane 的法线 (x,y,z)。
void RefineSolve(int mode, const Rec* list, const int32_t* nFound, const int32_t* listStart, const Rec* mean, int n, float out[kRefineCap][3]);

/// 细化上下文（原版 NbrCtx，P+0x30，0x1A8 字节；构造 0x1807E7F10 清零、BIG-A 不清——按线程跨帧持久）。
/// refine 每批只重写 k<n 的 lane，AVX 批求解器却 8 个 lane 全算，所以 k≥n 的「残留 lane」用的是上一批的值，
/// 且整批回退判据对残留 lane 也成立——要逐位复刻必须把它建成跨帧持久状态。
struct RefineCtx {
    Rec mean[8];                  // +0x70 每项「均值虚拟记录」（valid＝1）
    int32_t nFound[8] = {0};      // +0x150
    int32_t listStart[8] = {0};   // +0x170
};

/// 调试钩子（默认空）：FLUSH_Nk 收集完一个工作项的邻域后被调用；检查工具用来打印某个体素的细化输入
using RefineTraceFn = void (*)(int thread, int stage, const RefineItem& it, const Neighborhood& nb, const Entry& e, int idxInN, int start, int nN, int nBatch, bool tail);
extern RefineTraceFn g_refineTrace;
/// 调试钩子（默认空）：每次批求解后被调用（thread、stage、是否触发了整批回退、8 个 lane 的 nFound）
using RefineSolveTraceFn = void (*)(int thread, int stage, bool fallback, const int32_t nFound[8], const int32_t listStart[8], int n);
extern RefineSolveTraceFn g_refineSolveTrace;
/// 调试钩子（默认空）：批求解之后被调用，带 8 个 lane 的输出（检查工具用来给每批输出做校验和、比对两次运行）
using RefineSolveOutTraceFn = void (*)(int thread, int stage, int n, const int32_t nFound[8], const int32_t listStart[8], const float out[kRefineCap][3]);
extern RefineSolveOutTraceFn g_refineSolveOutTrace;
/// 调试钩子（默认空）：FLUSH_Nk 收集段结束时调用（thread、stage、是否收尾、本轮起点、N 表长度、批内条数、暂存条数）
using RefineFlushTraceFn = void (*)(int thread, int stage, bool tail, int start, int nN, int nBatch, int nNb, int gathered, int dropped);
extern RefineFlushTraceFn g_refineFlushTrace;
/// 调试：上一次批求解是否触发了整批回退（AVX 版的批级判据）
extern bool g_refineFallback;

/// 细化【0x1807E80D0】：把批记录拆进 ctx（k<n），对 8 个 lane 求解（含残留 lane），再对 k<n 重定稿
/// （pos＝格点·g＋(n·m)n、按 m·n 与 n·view 定向、bit0、bit4 nFound>6&&count>5、暂存条目 nFound<4→valid=0、
/// bit6 双精度阈值；不写 view、不碰 fused 计数）。list＝本段的收集缓冲（跨帧持久、不收缩）。
/// 返回实际重定稿的项数。
int RefineBatch(VoxelStore& store, RefineCtx& ctx, const Rec* list, const RefineBatchRec* batch, int n, float g, int mode, int thread = -1, int stage = -1);

}  // namespace zfo
