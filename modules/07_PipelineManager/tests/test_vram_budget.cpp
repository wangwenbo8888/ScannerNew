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

// ============================================================================
// 261226 收工「TSDF 接 MC」：Marching Cubes 的输出缓冲与表一起纳预算
//（设计 docs/plans/2026-12-26-收工TSDF接MC出点云-design.md §6.4）
// ============================================================================

// 字节口径与 09 算子 TsdfShellMcCuda::Impl 构造函数的分配逐项对应
TEST(VramBudget, McBufferBytesMatchOperatorLayout) {
    // 顶点哈希：≥2×顶点数的最小 2 的幂（下限 1024）
    EXPECT_EQ(fp::mcVhashCapacity(16u), 1024u);
    EXPECT_EQ(fp::mcVhashCapacity(1u << 20), 1u << 21);
    EXPECT_EQ(fp::mcVhashCapacity((1u << 20) + 1), 1u << 22);
    EXPECT_EQ(fp::mcVhashCapacity(27000000u), 1u << 26);
    // 1024×36 ＋ 16×24 ＋ 16×24
    EXPECT_EQ(fp::mcBufferBytes(16, 16), 1024u * 36 + 16u * 24 + 16u * 24);
    // 表 2^20×26 ＋ 缓冲 ＋ 128 B 杂项
    EXPECT_EQ(fp::mcTotalBytes(1u << 20, 16, 16), (1u << 20) * 26 + fp::mcBufferBytes(16, 16) + 128);
}

// 输出缓冲按带内估算槽数定额：顶点 0.6 est、三角 1.0 est，夹在上下限之间；取整不因 0.6 的浮点误差少 1
TEST(VramBudget, McBufferSizesFromEstimate) {
    size_t maxV = 0, maxT = 0;
    fp::mcBufferSizesForEstimated(1000.0, maxV, maxT);            // 再小也取下限
    EXPECT_EQ(maxV, fp::kMinMcVertices);
    EXPECT_EQ(maxT, fp::kMinMcTriangles);
    fp::mcBufferSizesForEstimated(10000000.0, maxV, maxT);
    EXPECT_EQ(maxV, 6000000u);
    EXPECT_EQ(maxT, 10000000u);
    fp::mcBufferSizesForEstimated(45000000.0, maxV, maxT);
    EXPECT_EQ(maxV, 27000000u);
    EXPECT_EQ(maxT, 45000000u);
    fp::mcBufferSizesForEstimated(1e12, maxV, maxT);              // 超限夹到上限
    EXPECT_EQ(maxV, fp::kMaxMcVertices);
    EXPECT_EQ(maxT, fp::kMaxMcTriangles);
}

// 显存预算反推「带内槽数预算」：每个 2 的幂表容量按其 est 上界（cap/1.25）连缓冲试，取装得下的最大者
TEST(VramBudget, McSlotBudgetFromVram) {
    const size_t gib = 1ull << 30;
    const size_t total = 16 * gib;                                // 预留 3.2 GiB
    // 可用 300 MiB：2^22 表的上界要 464 MiB（装不下）；2^21 表的上界要 245 MiB
    const size_t free300 = static_cast<size_t>(3.2 * gib) + 300u * 1024 * 1024;
    EXPECT_EQ(fp::mcSlotBudgetFromVram(free300, total), static_cast<long long>((1ull << 21) / 1.25));
    // 充裕（可用 8.8 GiB）：最大表 2^26 的上界要 6.86 GiB
    EXPECT_EQ(fp::mcSlotBudgetFromVram(12 * gib, total), static_cast<long long>((1ull << 26) / 1.25));
    // 可用 4.8 GiB：2^26 的上界装不下，2^25 的上界要 3.62 GiB
    EXPECT_EQ(fp::mcSlotBudgetFromVram(8 * gib, total), static_cast<long long>((1ull << 25) / 1.25));
    EXPECT_EQ(fp::mcSlotBudgetFromVram(8 * gib, 0), 0);          // 取不到总显存
}

// mc 模式建表：估算装得下按估算建；装不下或估算未知 → 按显存预算反推的规模，表与缓冲一起缩
TEST(VramBudget, ChooseMcCapacityWithinBudget) {
    const size_t gib = 1ull << 30;
    const size_t total = 16 * gib;                                // 预留 3.2 GiB
    fp::McVramFit f;
    // A. 空闲 12 GiB（可用 8.8 GiB）：4500 万槽的估算原样装下（表 1.62＋缓冲 3.86＝5.48 GiB，×1.25＝6.86 GiB）
    EXPECT_TRUE(fp::chooseMcCapacityWithinBudget(45000000.0, 12 * gib, total, f));
    EXPECT_EQ(f.slotCount, 1ull << 26);
    EXPECT_EQ(f.maxVertices, 27000000u);
    EXPECT_EQ(f.maxTriangles, 45000000u);
    // B. 同一估算、空闲只有 8 GiB（可用 4.8 GiB）：装不下 → 表 2^25 的上界规模（est＝2^25/1.25）——
    //    表与缓冲同步缩，不是把表一路减到最小而留着几 GB 缓冲
    EXPECT_TRUE(fp::chooseMcCapacityWithinBudget(45000000.0, 8 * gib, total, f));
    EXPECT_EQ(f.slotCount, 1ull << 25);
    EXPECT_NEAR(static_cast<double>(f.maxVertices), 0.6 * (1ull << 25) / 1.25, 1.0);
    EXPECT_EQ(f.maxTriangles, static_cast<size_t>((1ull << 25) / 1.25));
    // C. 估算未知（定档关）：同样按显存预算反推
    EXPECT_TRUE(fp::chooseMcCapacityWithinBudget(0.0, 8 * gib, total, f));
    EXPECT_EQ(f.slotCount, 1ull << 25);
    EXPECT_EQ(f.maxTriangles, static_cast<size_t>((1ull << 25) / 1.25));
    // D. 小估算、空闲 4 GiB（可用 0.8 GiB）：按估算建最小表＋最小缓冲
    EXPECT_TRUE(fp::chooseMcCapacityWithinBudget(1000.0, 4 * gib, total, f));
    EXPECT_EQ(f.slotCount, 1ull << 20);
    EXPECT_EQ(f.maxVertices, fp::kMinMcVertices);
    EXPECT_EQ(f.maxTriangles, fp::kMinMcTriangles);
    // E. 空闲恰等于预留（可用 0）→ 连最小表＋最小缓冲都放不下
    EXPECT_FALSE(fp::chooseMcCapacityWithinBudget(45000000.0, static_cast<size_t>(3.2 * gib), total, f));
}
