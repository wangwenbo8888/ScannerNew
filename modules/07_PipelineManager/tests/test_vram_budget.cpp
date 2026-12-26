// ============================================================================
// test_vram_budget.cpp — 显存预算纯逻辑（三期全切 §7）
// 设计：docs/plans/2026-12-26-点云融合切换TSDF-三期全切-design.md §7
// ============================================================================
#include "pipelines/scan/vram_budget.h"

#include <gtest/gtest.h>

namespace fp = Scanner::pipeline;

// 分配之后空闲不低于总显存的 (1−cap)；cap 0.8 即留 20%
TEST(VramBudget, AllocAllowedKeepsReserve) {
    const size_t gib = 1ull << 30;
    const size_t total = 12 * gib;
    EXPECT_TRUE(fp::vramAllocAllowed(9 * gib, total, 2 * gib, 0.8));     // 9−2=7 GiB ≥ 预留 2.4 GiB
    EXPECT_FALSE(fp::vramAllocAllowed(4 * gib, total, 2 * gib, 0.8));    // 4−2=2 GiB < 2.4 GiB
    EXPECT_FALSE(fp::vramAllocAllowed(1 * gib, total, 2 * gib, 0.8));    // 连需求都装不下
    EXPECT_FALSE(fp::vramAllocAllowed(9 * gib, 0, 2 * gib, 0.8));        // 取不到总显存＝不许
    EXPECT_TRUE(fp::vramAllocAllowed(3 * gib, total, 2 * gib, 1.0));     // cap=1：装得下就行
}

// 表容量＋提取缓冲的选择：先把表逐次减半到最小，表已最小再把缓冲减半；都不行返回 false。
// 裕量按 1.25 算——算子构造函数自带「再留 25%」的检查，框架先按同一口径选，算子就不会拒
TEST(VramBudget, ChooseTsdfCapacityWithinBudget) {
    const double gib = 1073741824.0;
    const size_t total = 12ull << 30;                    // 预留 2.4 GiB
    fp::TsdfVramFit f;
    // A. 2^27 槽（3.25 GiB）＋1600 万缓冲（0.375 GiB）×1.25=4.53 GiB，只许用 4 GiB
    //    → 表降到 2^26（2.0×1.25=2.5 GiB ≤ 4），缓冲不动
    EXPECT_TRUE(fp::chooseTsdfCapacityWithinBudget(1ull << 27, 16000000,
                                                   static_cast<size_t>(6.4 * gib), total, f));
    EXPECT_EQ(f.slotCount, 1ull << 26);
    EXPECT_EQ(f.maxSurfacePoints, 16000000u);
    // B. 表已最小（2^20）＋6400 万缓冲（1.5 GiB×1.25=1.9 GiB），只许用 1.0 GiB → 表不动，缓冲减到 3200 万
    EXPECT_TRUE(fp::chooseTsdfCapacityWithinBudget(1ull << 20, 64000000,
                                                   static_cast<size_t>(3.4 * gib), total, f));
    EXPECT_EQ(f.slotCount, 1ull << 20);
    EXPECT_EQ(f.maxSurfacePoints, 32000000u);
    // C. 最小表＋最小缓冲（约 27.5 MiB×1.25）也放不进 10 MiB 的预算 → false
    EXPECT_FALSE(fp::chooseTsdfCapacityWithinBudget(1ull << 26, 16000000,
                                                    static_cast<size_t>(2.41 * gib), total, f));
}
// 收工重放表的请求容量（设计 §6.4）：不小于 1.25×估算槽数的最小 2 的幂，夹在 [2^20, 2^26]；估算未知 → 2^26
TEST(VramBudget, ReplaySlotsFromEstimate) {
    EXPECT_EQ(fp::tsdfSlotsForEstimated(0.0), 1ull << 26) << "估算未知 → 上限";
    EXPECT_EQ(fp::tsdfSlotsForEstimated(1000.0), 1ull << 20) << "再小也取下限";
    EXPECT_EQ(fp::tsdfSlotsForEstimated(1000000.0), 1ull << 21) << "125 万 → 2^21";
    EXPECT_EQ(fp::tsdfSlotsForEstimated(30000000.0), 1ull << 26) << "预算 4500 万槽以内恒为 2^26";
    EXPECT_EQ(fp::tsdfSlotsForEstimated(1e12), 1ull << 26) << "超限夹到上限";
}
