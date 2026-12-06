// ============================================================================
// test_scan_obsaccum.cpp — FrameObsAccumulator（逐帧观测累加器 + 激光帧缓存）
// 覆盖：往返导出 / 预算超限降级 / 预算边界(<=) / 快照深拷贝稳定 / clear 复位 / 空激光
// ============================================================================
#include <gtest/gtest.h>

#include <filesystem>
#include <set>
#include <vector>

#include "pipelines/scan/FrameObsAccumulator.h"

using namespace Scanner::pipeline;

namespace {

FrameObs makeObs(uint64_t frameId, int nMarkers) {
    FrameObs fo;
    fo.frameId = frameId;
    fo.R_init[0] = 1.0 * frameId;
    fo.R_init[4] = 2.0 * frameId;
    fo.t_init[0] = 0.5 * frameId;
    fo.t_init[2] = -0.25 * frameId;
    for (int i = 0; i < nMarkers; ++i) {
        MarkerObs mo;
        mo.xyz[0] = 0.1 * frameId + i;
        mo.xyz[1] = 0.2 * frameId - i;
        mo.xyz[2] = 0.3 * frameId + 10 * i;
        mo.globalId = static_cast<int>(100 * frameId + i);
        mo.isHighPrecision = (i % 2 == 0);
        fo.markerObs.push_back(mo);
    }
    return fo;
}

void expectObsEquals(const FrameObs& got, const FrameObs& want) {
    EXPECT_EQ(got.frameId, want.frameId);
    for (int i = 0; i < 9; ++i) EXPECT_DOUBLE_EQ(got.R_init[i], want.R_init[i]);
    for (int i = 0; i < 3; ++i) EXPECT_DOUBLE_EQ(got.t_init[i], want.t_init[i]);
    ASSERT_EQ(got.markerObs.size(), want.markerObs.size());
    for (size_t i = 0; i < want.markerObs.size(); ++i) {
        const auto& g = got.markerObs[i];
        const auto& w = want.markerObs[i];
        for (int k = 0; k < 3; ++k) EXPECT_DOUBLE_EQ(g.xyz[k], w.xyz[k]);
        EXPECT_EQ(g.globalId, w.globalId);
        EXPECT_EQ(g.isHighPrecision, w.isHighPrecision);
    }
}

} // namespace

// 1：push 3 帧（第 2 帧带激光 9 float）→ snapshot：obs 3 条字段逐帧一致；laserFrames[第2帧槽]==9 float
TEST(FrameObsAccumTest, PushThenSnapshotRoundtrip) {
    FrameObsAccumulator acc(1 << 20);
    std::vector<FrameObs> want;
    want.push_back(makeObs(1, 2));
    want.push_back(makeObs(2, 3));
    want.push_back(makeObs(3, 1));

    const std::vector<float> laser = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f};
    acc.push(want[0], {});
    acc.push(want[1], laser);
    acc.push(want[2], {});
    ASSERT_EQ(acc.frameCount(), 3u);

    auto snap = acc.snapshot();
    ASSERT_EQ(snap.obs.size(), 3u);
    for (int i = 0; i < 3; ++i) expectObsEquals(snap.obs[i], want[i]);
    EXPECT_EQ(snap.obs[0].laserCacheSlot, FrameObs::kNoLaserSlot);   // 无激光帧
    EXPECT_EQ(snap.obs[2].laserCacheSlot, FrameObs::kNoLaserSlot);
    const size_t slot1 = snap.obs[1].laserCacheSlot;
    ASSERT_NE(slot1, FrameObs::kNoLaserSlot);
    ASSERT_LT(slot1, snap.laserFrames.size());
    EXPECT_EQ(snap.laserFrames[slot1], laser);
    EXPECT_EQ(acc.laserBytesUsed(), laser.size() * sizeof(float));
    EXPECT_FALSE(acc.degradedLaser());
}

// 2：预算 64 字节 → 第 1 帧小激光可入；第 2 帧大激光 → slot=kNoLaserSlot、degraded、markerObs 照常 2 帧
TEST(FrameObsAccumTest, LaserBudgetExceededDegrades) {
    FrameObsAccumulator acc(64);
    const std::vector<float> small(4, 1.f);         // 16 字节
    const std::vector<float> big(100, 2.f);         // 400 字节
    auto o1 = makeObs(1, 2);
    auto o2 = makeObs(2, 3);
    acc.push(o1, small);
    ASSERT_FALSE(acc.degradedLaser());
    acc.push(o2, big);

    EXPECT_TRUE(acc.degradedLaser());               // 超限停累加记 Degraded
    ASSERT_EQ(acc.frameCount(), 2u);                // 整体不失败
    auto snap = acc.snapshot();
    ASSERT_EQ(snap.obs.size(), 2u);
    EXPECT_EQ(snap.obs[0].laserCacheSlot, 0u);      // 第 1 帧小激光已入槽
    EXPECT_EQ(snap.obs[0].markerObs.size(), 2u);    // markerObs 照常累加
    EXPECT_EQ(snap.obs[1].laserCacheSlot, FrameObs::kNoLaserSlot);
    EXPECT_EQ(snap.obs[1].markerObs.size(), 3u);    // 超限帧 markerObs 也照常
    ASSERT_EQ(snap.laserFrames.size(), 1u);         // 大激光未入缓存
    EXPECT_EQ(snap.laserFrames[0].size(), 4u);
    EXPECT_EQ(acc.laserBytesUsed(), 16u);
}

// 3：恰好等于预算的帧可入（<= 判定）
TEST(FrameObsAccumTest, BudgetBoundaryExact) {
    const std::vector<float> exact(9, 7.f);         // 36 字节
    FrameObsAccumulator acc(exact.size() * sizeof(float));
    acc.push(makeObs(7, 1), exact);
    EXPECT_FALSE(acc.degradedLaser());
    EXPECT_EQ(acc.laserBytesUsed(), exact.size() * sizeof(float));
    auto snap = acc.snapshot();
    ASSERT_EQ(snap.obs.size(), 1u);
    EXPECT_EQ(snap.obs[0].laserCacheSlot, 0u);
    ASSERT_EQ(snap.laserFrames.size(), 1u);
    EXPECT_EQ(snap.laserFrames[0], exact);
}

// 4：snapshot 后再 push 不影响已导出快照（深拷贝验证）
TEST(FrameObsAccumTest, SnapshotStableAfterMorePush) {
    FrameObsAccumulator acc(1 << 20);
    const std::vector<float> laser = {9.f, 8.f, 7.f};
    auto o1 = makeObs(1, 1);
    acc.push(o1, laser);
    auto s1 = acc.snapshot();

    acc.push(makeObs(2, 4), {});                    // 快照后再 push
    acc.push(makeObs(3, 0), {1.f});

    // s1 不受后续 push 影响
    ASSERT_EQ(s1.obs.size(), 1u);
    expectObsEquals(s1.obs[0], o1);
    ASSERT_EQ(s1.laserFrames.size(), 1u);
    EXPECT_EQ(s1.laserFrames[0], laser);

    // s1 是深拷贝：改 s1 不影响累加器内部状态
    s1.obs[0].markerObs.clear();
    s1.laserFrames[0][0] = -999.f;
    auto s2 = acc.snapshot();
    ASSERT_EQ(s2.obs.size(), 3u);
    expectObsEquals(s2.obs[0], o1);
    ASSERT_EQ(s2.laserFrames.size(), 2u);
    EXPECT_EQ(s2.laserFrames[0][0], 9.f);
}

// 5：clear 后 frameCount=0、degraded=false、usedBytes=0（且可继续使用）
TEST(FrameObsAccumTest, ClearResets) {
    FrameObsAccumulator acc(64);
    acc.push(makeObs(1, 1), std::vector<float>(100, 1.f));   // 超限 → degraded
    ASSERT_TRUE(acc.degradedLaser());
    acc.push(makeObs(2, 1), {});
    ASSERT_EQ(acc.frameCount(), 2u);

    acc.clear();
    EXPECT_EQ(acc.frameCount(), 0u);
    EXPECT_FALSE(acc.degradedLaser());
    EXPECT_EQ(acc.laserBytesUsed(), 0u);
    auto snap = acc.snapshot();
    EXPECT_TRUE(snap.obs.empty());
    EXPECT_TRUE(snap.laserFrames.empty());

    acc.push(makeObs(3, 1), {1.f, 2.f});            // clear 复位后预算恢复可用
    EXPECT_EQ(acc.frameCount(), 1u);
    EXPECT_EQ(acc.laserBytesUsed(), 2 * sizeof(float));
    EXPECT_FALSE(acc.degradedLaser());
}

// 6：laserXyz 空 → slot=kNoLaserSlot、不占预算
TEST(FrameObsAccumTest, NullLaserFrame) {
    FrameObsAccumulator acc(1024);
    acc.push(makeObs(1, 2), {});
    EXPECT_EQ(acc.frameCount(), 1u);
    EXPECT_EQ(acc.laserBytesUsed(), 0u);
    EXPECT_FALSE(acc.degradedLaser());
    auto snap = acc.snapshot();
    ASSERT_EQ(snap.obs.size(), 1u);
    EXPECT_EQ(snap.obs[0].laserCacheSlot, FrameObs::kNoLaserSlot);
    EXPECT_TRUE(snap.laserFrames.empty());
}

// —— 编辑账本（05 D4·obs 侧，实施计划 P2）——

// 剔除后 snapshot 出口过滤已删 id；恢复（undo 路径）后回到全量
//（makeObs id 公式＝100*frameId+i：帧1→{100,101}，帧2→{200,201,202}）
TEST(FrameObsAccumTest, ExcludeMarkerObsFiltersSnapshot) {
    FrameObsAccumulator acc(1 << 20);
    acc.push(makeObs(1, 2), {});                      // ids 100,101
    acc.push(makeObs(2, 3), {});                      // ids 200,201,202
    ASSERT_EQ(acc.frameCount(), 2u);

    acc.excludeMarkerObs({101, 202}, true);
    EXPECT_EQ(acc.excludedMarkerObsCount(), 2u);

    auto snap = acc.snapshot();
    ASSERT_EQ(snap.obs.size(), 2u);
    ASSERT_EQ(snap.obs[0].markerObs.size(), 1u);      // 100 留
    EXPECT_EQ(snap.obs[0].markerObs[0].globalId, 100);
    ASSERT_EQ(snap.obs[1].markerObs.size(), 2u);      // 200,201 留
    EXPECT_EQ(snap.obs[1].markerObs[0].globalId, 200);
    EXPECT_EQ(snap.obs[1].markerObs[1].globalId, 201);

    acc.excludeMarkerObs({101, 202}, false);          // undo 恢复
    EXPECT_EQ(acc.excludedMarkerObsCount(), 0u);
    auto snap2 = acc.snapshot();
    ASSERT_EQ(snap2.obs[0].markerObs.size(), 2u);
    ASSERT_EQ(snap2.obs[1].markerObs.size(), 3u);
}

// 未知 id 幂等；负 id（链断观测）不参与；clear 清剔除集
TEST(FrameObsAccumTest, ExcludeMarkerObsIdempotentAndClear) {
    FrameObsAccumulator acc(1 << 20);
    acc.push(makeObs(1, 2), {});

    acc.excludeMarkerObs({999}, true);                // 未知 id
    EXPECT_EQ(acc.excludedMarkerObsCount(), 1u);
    EXPECT_EQ(acc.snapshot().obs[0].markerObs.size(), 2u);  // 不影响现有

    acc.excludeMarkerObs({-1}, true);                 // 负 id 忽略
    EXPECT_EQ(acc.excludedMarkerObsCount(), 1u);

    acc.excludeMarkerObs({999}, true);                // 重复剔除幂等
    EXPECT_EQ(acc.excludedMarkerObsCount(), 1u);

    acc.clear();
    EXPECT_EQ(acc.excludedMarkerObsCount(), 0u);
}

// —— 261205 全局优化输入门（终版卫生）：全程被观测少于 n 帧的标志点不进快照／检查点 ——
// 背景：真机趟收尾甩动瞬间一个只闪现一帧的误检出被当帧发号（gid=20），全局优化原样保留 →
// 「飞出去的标志点」进了终版／导出／续扫基准。只被观测一帧的自由点在 BA 里残差恒为零
//（单个观测、单个自由点），对解没有任何约束——滤掉它不改变优化结果，只去掉垃圾。

namespace {

FrameObs frameWithGids(uint64_t frameId, std::initializer_list<int> gids) {
    FrameObs fo;
    fo.frameId = frameId;
    int k = 0;
    for (int g : gids) {
        MarkerObs mo;
        mo.xyz[0] = 10.0 * static_cast<double>(frameId) + k;
        mo.xyz[1] = 1.0 * k;
        mo.xyz[2] = 300.0 + 10.0 * k;
        mo.globalId = g;
        fo.markerObs.push_back(mo);
        ++k;
    }
    return fo;
}

std::vector<int> gidsOf(const FrameObs& fo) {
    std::vector<int> out;
    for (const auto& m : fo.markerObs) out.push_back(m.globalId);
    return out;
}

std::set<int> allGids(const FrameObsAccumulator::Snapshot& s) {
    std::set<int> out;
    for (const auto& fo : s.obs)
        for (const auto& m : fo.markerObs) out.insert(m.globalId);
    return out;
}

} // namespace

// 缺省不滤（原有行为）
TEST(FrameObsAccumTest, MinObsGateDefaultOff) {
    FrameObsAccumulator acc(1 << 20);
    acc.push(frameWithGids(1, {100, 101}), {});
    acc.push(frameWithGids(2, {100, 200}), {});
    acc.push(frameWithGids(3, {100}), {});
    EXPECT_EQ(acc.minObsPerMarker(), 1);
    const auto snap = acc.snapshot();
    ASSERT_EQ(snap.obs.size(), 3u);
    EXPECT_EQ(gidsOf(snap.obs[0]), (std::vector<int>{100, 101}));
    EXPECT_EQ(gidsOf(snap.obs[1]), (std::vector<int>{100, 200}));
    EXPECT_EQ(gidsOf(snap.obs[2]), (std::vector<int>{100}));
}

// 门=2：只被观测 1 帧的 101／200 不进快照；观测 3 帧的 100 留；帧数不变、同帧其它观测不受影响
TEST(FrameObsAccumTest, MinObsGateDropsMarkersSeenInFewerFrames) {
    FrameObsAccumulator acc(1 << 20);
    acc.push(frameWithGids(1, {100, 101}), {});
    acc.push(frameWithGids(2, {100, 200}), {});
    acc.push(frameWithGids(3, {100}), {});
    acc.setMinObsPerMarker(2);
    const auto snap = acc.snapshot();
    ASSERT_EQ(snap.obs.size(), 3u);
    EXPECT_EQ(gidsOf(snap.obs[0]), (std::vector<int>{100}));
    EXPECT_EQ(gidsOf(snap.obs[1]), (std::vector<int>{100}));
    EXPECT_EQ(gidsOf(snap.obs[2]), (std::vector<int>{100}));
}

// 门=3：观测 2 帧的也不进；门是出口过滤不是物理删除——调回 1 全部回来
TEST(FrameObsAccumTest, MinObsGateIsExitFilterNotDestructive) {
    FrameObsAccumulator acc(1 << 20);
    acc.push(frameWithGids(1, {100, 101, 300}), {});
    acc.push(frameWithGids(2, {100, 200, 300}), {});
    acc.push(frameWithGids(3, {100}), {});
    acc.setMinObsPerMarker(3);
    EXPECT_EQ(allGids(acc.snapshot()), (std::set<int>{100}));
    acc.setMinObsPerMarker(2);
    EXPECT_EQ(allGids(acc.snapshot()), (std::set<int>{100, 300}));
    acc.setMinObsPerMarker(1);
    EXPECT_EQ(allGids(acc.snapshot()), (std::set<int>{100, 101, 200, 300}));
}

// 无编号观测（链断帧 globalId=-1，09 全局优化本就跳过）与激光帧缓存不受门影响
TEST(FrameObsAccumTest, MinObsGateLeavesUnnamedObsAndLaserAlone) {
    FrameObsAccumulator acc(1 << 20);
    acc.push(frameWithGids(1, {100, -1}), {1.f, 2.f, 3.f});
    acc.push(frameWithGids(2, {101, -1}), {4.f, 5.f, 6.f});
    acc.setMinObsPerMarker(2);
    const auto snap = acc.snapshot();
    ASSERT_EQ(snap.obs.size(), 2u);
    EXPECT_EQ(gidsOf(snap.obs[0]), (std::vector<int>{-1}));
    EXPECT_EQ(gidsOf(snap.obs[1]), (std::vector<int>{-1}));
    ASSERT_EQ(snap.laserFrames.size(), 2u);
    EXPECT_EQ(snap.laserFrames[0], (std::vector<float>{1.f, 2.f, 3.f}));
    EXPECT_EQ(snap.laserFrames[1], (std::vector<float>{4.f, 5.f, 6.f}));
}

// —— 261205 真机趟复现：真点各被观测上百帧、误匹配点只被观测 1 帧 → 门=2 时后者不进全局优化输入 ——
TEST(FrameObsAccumTest, MinObsGateDropsFieldFalseMarker) {
    FrameObsAccumulator acc(1 << 20);
    for (uint64_t f = 1; f <= 175; ++f)
        acc.push(frameWithGids(f, {0, 1, 2, 3, 4, 5, 11}), {});
    acc.push(frameWithGids(5616, {5, 11, 20}), {});     // 第 5616 帧：gid=20 唯一一次观测
    EXPECT_EQ(allGids(acc.snapshot()).count(20), 1u) << "门关：假点在（原行为）";
    acc.setMinObsPerMarker(2);
    const auto gated = allGids(acc.snapshot());
    EXPECT_EQ(gated.count(20), 0u) << "门=2：只被观测 1 帧的假点不进";
    EXPECT_EQ(gated, (std::set<int>{0, 1, 2, 3, 4, 5, 11})) << "真点全部保留";
    ASSERT_EQ(acc.snapshot().obs.size(), 176u);
    EXPECT_EQ(gidsOf(acc.snapshot().obs[175]), (std::vector<int>{5, 11})) << "同一帧里的真点观测不受影响";
}

// 检查点落盘与全局优化输入同口径：门=2 落盘 → 载入（新累加器，门缺省关）后单帧标志点不在
TEST(FrameObsAccumTest, CheckpointMatchesGatedSnapshot) {
    FrameObsAccumulator acc(1 << 20);
    acc.push(frameWithGids(1, {100, 101}), {});
    acc.push(frameWithGids(2, {100}), std::vector<float>{7.f, 8.f, 9.f});
    acc.setMinObsPerMarker(2);
    namespace fs = std::filesystem;
    const auto path = (fs::temp_directory_path() / "jmw_obsaccum_gate_test.dat").string();
    ASSERT_TRUE(acc.saveCheckpoint(path).success);
    FrameObsAccumulator acc2(1 << 20);
    ASSERT_TRUE(acc2.loadCheckpoint(path).success);
    fs::remove(path);
    const auto snap = acc2.snapshot();
    ASSERT_EQ(snap.obs.size(), 2u);
    EXPECT_EQ(gidsOf(snap.obs[0]), (std::vector<int>{100}));
    EXPECT_EQ(gidsOf(snap.obs[1]), (std::vector<int>{100}));
    ASSERT_EQ(snap.laserFrames.size(), 1u);
    EXPECT_EQ(acc.snapshot().obs[0].markerObs.size(), snap.obs[0].markerObs.size());
}

// 已剔除的编号（excludeMarkerObs）同样不进检查点——「删掉的不回来的」对落盘记录同样成立
TEST(FrameObsAccumTest, CheckpointObeysExcludedIds) {
    FrameObsAccumulator acc(1 << 20);
    acc.push(frameWithGids(1, {100, 101}), {});
    acc.push(frameWithGids(2, {100, 101}), {});
    acc.excludeMarkerObs({101}, true);
    namespace fs = std::filesystem;
    const auto path = (fs::temp_directory_path() / "jmw_obsaccum_excl_test.dat").string();
    ASSERT_TRUE(acc.saveCheckpoint(path).success);
    FrameObsAccumulator acc2(1 << 20);
    ASSERT_TRUE(acc2.loadCheckpoint(path).success);
    fs::remove(path);
    const auto snap = acc2.snapshot();
    ASSERT_EQ(snap.obs.size(), 2u);
    EXPECT_EQ(gidsOf(snap.obs[0]), (std::vector<int>{100}));
    EXPECT_EQ(gidsOf(snap.obs[1]), (std::vector<int>{100}));
}

// —— 261206 断档补帧：未配准帧事后按插值位姿补融合——观测累加器里该帧改用插值位姿并计入重放 ——

namespace {

const double kEyeR[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};

FrameObs outageFrame(uint64_t frameId, int laserFuse, double tx) {
    FrameObs fo = frameWithGids(frameId, {-1});
    fo.laserFuse = laserFuse;
    fo.t_init[0] = tx;
    return fo;
}

} // namespace

// 标记后：该帧位姿换成插值位姿、laserFuse=1（重放不再跳过）；其它帧与激光缓存不动
TEST(FrameObsAccumTest, MarkGapFilledUpdatesPoseAndFuseFlag) {
    FrameObsAccumulator acc(1 << 20);
    // 帧 1 配准成功；帧 2、3 断档（位姿＝过期位姿 t=10）；帧 4 恢复（t=40）
    acc.push(outageFrame(1, 1, 10.0), {1.f, 2.f, 3.f});
    acc.push(outageFrame(2, 0, 10.0), {4.f, 5.f, 6.f});
    acc.push(outageFrame(3, 0, 10.0), {7.f, 8.f, 9.f});
    acc.push(outageFrame(4, 1, 40.0), {1.f, 1.f, 1.f});
    const double T2[3] = {20.0, 0.0, 0.0}, T3[3] = {30.0, 0.0, 0.0};
    EXPECT_TRUE(acc.markGapFilled(2, kEyeR, T2)) << "帧已在缓存里＝当即应用";
    EXPECT_TRUE(acc.markGapFilled(3, kEyeR, T3));
    const auto snap = acc.snapshot();
    ASSERT_EQ(snap.obs.size(), 4u);
    EXPECT_EQ(snap.obs[0].laserFuse, 1);
    EXPECT_DOUBLE_EQ(snap.obs[0].t_init[0], 10.0);
    EXPECT_EQ(snap.obs[1].laserFuse, 1) << "补帧后计入重放";
    EXPECT_DOUBLE_EQ(snap.obs[1].t_init[0], 20.0) << "改用插值位姿";
    EXPECT_EQ(snap.obs[2].laserFuse, 1);
    EXPECT_DOUBLE_EQ(snap.obs[2].t_init[0], 30.0);
    EXPECT_EQ(snap.obs[3].laserFuse, 1);
    EXPECT_DOUBLE_EQ(snap.obs[3].t_init[0], 40.0);
    ASSERT_EQ(snap.laserFrames.size(), 4u);
    EXPECT_EQ(snap.laserFrames[1], (std::vector<float>{4.f, 5.f, 6.f}));
    for (const auto& fo : snap.obs)
        EXPECT_NE(fo.laserCacheSlot, FrameObs::kNoLaserSlot);
}

// 融合线程先于采集线程处理到：帧还没 push 进来就标记 → 先记下，push 时自动应用
TEST(FrameObsAccumTest, MarkGapFilledBeforePushIsAppliedOnPush) {
    FrameObsAccumulator acc(1 << 20);
    const double T[3] = {25.0, 1.0, -1.0};
    EXPECT_TRUE(acc.markGapFilled(5, kEyeR, T)) << "帧未到＝先记下";
    acc.push(outageFrame(4, 1, 10.0), {});
    acc.push(outageFrame(5, 0, 10.0), {1.f, 2.f, 3.f});     // push 进来的是过期位姿、laserFuse=0
    acc.push(outageFrame(6, 1, 40.0), {});
    const auto snap = acc.snapshot();
    ASSERT_EQ(snap.obs.size(), 3u);
    EXPECT_EQ(snap.obs[1].laserFuse, 1);
    EXPECT_DOUBLE_EQ(snap.obs[1].t_init[0], 25.0);
    EXPECT_DOUBLE_EQ(snap.obs[1].t_init[1], 1.0);
    EXPECT_DOUBLE_EQ(snap.obs[1].t_init[2], -1.0);
    EXPECT_DOUBLE_EQ(snap.obs[0].t_init[0], 10.0) << "别的帧不受影响";
    EXPECT_DOUBLE_EQ(snap.obs[2].t_init[0], 40.0);
}

// 永远不来的帧号：记录留着不影响现有观测；clear() 清掉
TEST(FrameObsAccumTest, MarkGapFilledMissingFrameDoesNotDisturbOthers) {
    FrameObsAccumulator acc(1 << 20);
    acc.push(outageFrame(1, 1, 10.0), {});
    const double T[3] = {7.0, 0.0, 0.0};
    EXPECT_TRUE(acc.markGapFilled(99, kEyeR, T));
    const auto snap = acc.snapshot();
    ASSERT_EQ(snap.obs.size(), 1u);
    EXPECT_EQ(snap.obs[0].laserFuse, 1);
    EXPECT_DOUBLE_EQ(snap.obs[0].t_init[0], 10.0);
    acc.clear();
    acc.push(outageFrame(99, 0, 0.0), {});                  // clear 之后才来的帧：不再套用旧记录
    const auto snap2 = acc.snapshot();
    ASSERT_EQ(snap2.obs.size(), 1u);
    EXPECT_EQ(snap2.obs[0].laserFuse, 0);
    EXPECT_DOUBLE_EQ(snap2.obs[0].t_init[0], 0.0);
}