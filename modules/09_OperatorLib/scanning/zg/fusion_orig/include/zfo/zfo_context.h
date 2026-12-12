#pragma once
// ============================================================================
// zfo_context.h — 【261129 原版复刻引擎 ZFO】阶段 4 的上下文：角点 → A→B→C→D 四级 → 40 字节观测记录
// ----------------------------------------------------------------------------
// 依据：docs/plans/orig-port/05-stages-and-weights.md §2.8（四级流水、各道门）、02a-integration-dataflow.md
// （四级的精确数学）。本机原版走模式 2（AVX，8 路）；逐位对账要求按该路径的运算次序书写。
// 每个角点与它所属的线段配成一对，经过 A→B→C→D 四道门；精确算式（含原版地址）见 src/zfo_context.cpp 文件头。
// 两层接口：
//   · ContextCorner / ContextCornerTraced：一对（线段，角点）的直算（四级公式本身，单测用）；
//   · ContextPipeline：原版每线程的四级流水（点记录槽、角点缓冲、三级队列及其溢出队列）的精确复刻——
//     原版的队列不只是搬运：A→B 队列满时过门的角点会被推迟到下一次冲刷、并用「当时的点记录槽」重新配对，
//     所以逐位对账（参考转储 splat_%04u.bin）必须走 ContextPipeline，不能用逐对直算去拼。
// VRSQRTPS / 向量 exp 的软件复刻见 zfo_context_simd.h。
// ============================================================================
#include <cstdint>
#include <memory>
#include <vector>

#include "zfo/zfo_splat.h"
#include "zfo/zfo_types.h"

namespace zfo {

/// 处理一对（线段，角点）。通过全部四道门返回 true 并写 out；被某道门丢弃返回 false。
/// 【05 §2.8】A：dir＝unit(cross(b, a))，a＝p0−c，b＝c−p1；v1/v2＝切向去掉 dir 分量；flagA＝((p1−c)·v2)·((p0−c)·v1) ≤ 0
///            B：n1/n2 定向法向（n1 用 v1、n2 用 v2），解 (e1+t·n1)×(e2+t·n2)=0 取最小绝对值根 dist；|dist| < R
///            C：|o1|≤1 ∧ |o2|≤1 ∧ |o3|≤1；D：体素整数坐标、A/B 向量、键、权重、标志
///            （R＝格子·系数＝上下文半径，见 ContextTrace 上方说明与 .cpp 文件头）
bool ContextCorner(const SegmentRecord& s, const CornerRecord& c, const SplatParams& P, Obs& out);

/// 四级的中间量（诊断与单元测试用；原版各工作区里的值）
struct ContextTrace {
    enum Stage : int { kDroppedAtA = 0, kDroppedAtB = 1, kDroppedAtC = 2, kPassedAll = 3 };
    int stage = kDroppedAtA;     // 被哪道门丢弃；3＝四道门全过
    // A 级（ctx+0x2540/2560/2580 dir；+0x25A0/25C0/25E0 v1；+0x2600/2620/2640 v2；门 0x1807CBA90）
    float dir[3] = {0, 0, 0};
    float v1[3] = {0, 0, 0};
    float v2[3] = {0, 0, 0};
    float gateA = 0.0f;          // ((p0−c)·v1)·((p1−c)·v2)，≤ 0 通过
    // B 级（ctx+0x2660.. n1；+0x26C0.. n2；+0x2720 dist；门 |dist| < R）
    float n1[3] = {0, 0, 0};
    float n2[3] = {0, 0, 0};
    float dist = 0.0f;
    // C 级（ctx+0x2740/2760/2780 o1/o2/o3；门 |o_k| ≤ 1）
    float o[3] = {0, 0, 0};
    // D 级（+0x2800 w′ 的 exp 因子；+0x2880.. A；+0x28E0.. B）
    float expFactor = 0.0f;      // VectorExp((dist·dist·(−2))/(R·R))
};

/// 同上，并把四级中间量写进 trace（trace 可为空）。ContextCorner(s, c, P, out) ≡ 本函数传 nullptr。
bool ContextCornerTraced(const SegmentRecord& s, const CornerRecord& c, const SplatParams& P, Obs& out, ContextTrace* trace);

/// 原版每线程的四级流水（模式 2，容量 8）【译 0x1807CDF10 主循环的槽位簿记＋0x1807CC8A0 冲刷＋0x1807CD4E0 全部冲刷】
/// ----------------------------------------------------------------------------
/// 点记录槽（ctx+0x20，8×64 字节）与角点缓冲（ctx+0x230，8×24 字节）按下标配对：角点 k ↔ 点槽 k。
/// 每段线段开始时：c＝待冲刷角点数；点槽 c..7 ← 本段记录（c＝0 时槽 0..7 全填）；
/// 角点写满 8 个即冲刷；冲刷后若本段开始时 c＜8，再把点槽 0..c−1 回填为本段记录（剩下的角点仍与本段配对）。
/// 一次冲刷依次做四级，每级「输入队列 ≥ 8 条才处理一批（8 条）」：
///   A：8 个角点各配点槽 k → 过门者入 A→B 队列；队列已满则角点进「角点溢出队列」，冲刷末尾搬回角点缓冲区首、
///      角点计数置为溢出数 → 这些角点在下一次冲刷时用**当时**的点槽重新配对（原版自身的错配来源，必须照抄）；
///   B：A→B 队列前 8 条 → 过门者入 B→C 队列（满则进 B 溢出队列，末尾搬回 A→B 队首）；处理过的 8 条出队；
///   C：B→C 队列前 8 条 → 过门者入 C→D 队列（溢出同理，搬回 B→C 队首）；
///   D：C→D 队列 8 条 → 直接写 8 条输出记录，计数清零。
/// 末尾「全部冲刷」：只要四个计数有一个非零就再来一遍，每级处理前 min(count, 8) 条（其余道门屏蔽），
/// D 级只写 count 条。
class ContextPipeline {
public:
    explicit ContextPipeline(const SplatParams& P);
    ~ContextPipeline();
    ContextPipeline(const ContextPipeline&) = delete;
    ContextPipeline& operator=(const ContextPipeline&) = delete;

    /// 喂一段线段及其全部角点（SplatCorners 的顺序）。等价于 0x1807CDF10 处理一个有效线段。
    void AddSegment(const SegmentRecord& s, const std::vector<CornerRecord>& corners);

    /// 末尾：全部冲刷直到四个计数为 0（0x1807CDF10 的 while 循环 → 0x1807CD4E0）。
    void Finish();

    /// 已输出的记录（按输出顺序）。Finish() 之前只含已冲刷的部分。
    const std::vector<Obs>& records() const;

    /// 诊断：被 A→B 队列满而推迟（进过角点溢出队列）的角点次数；同一段线段内推迟是透明的，
    /// 跨段的推迟会让角点与下一段的点记录重新配对（原版行为）。
    size_t deferredCorners() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace zfo
