// ============================================================================
// test_fc_weak_map_reanchor.cpp — 弱地图重锚判定（fc_weak_map_reanchor.h 纯逻辑）
// 覆盖：缺省关／死锁场景重锚／时长未到不重锚／当前帧不够丰富不重锚／已融合激光不重锚／
//       地图不小不重锚／尚无首次配准不重锚／配置解析与钳位
// 无 CUDA／无设备：纯逻辑 gtest（每文件一 exe，仿本目录其它测试）
// 场景取自 261211 真机 17:39 趟：首帧锁入 4 点、755 帧仅 1 帧配准成功、激光零融合，
// 其后 84 帧有效标志点 ≥6（重锚本可发生）。
// ============================================================================
#include <gtest/gtest.h>

#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>

#include "pipelines/scan/fivechain/fc_tracking_recovery.h"
#include "pipelines/scan/fivechain/fc_weak_map_reanchor.h"

namespace fc = Scanner::pipeline::fc;

namespace {

/// 开关打开、其余参数取缺省
fc::FcTrackingRecovery reanchorOn() {
    return fc::fcTrackingRecoveryOf(
        nlohmann::json{{"tracking_recovery", {{"weakMapReanchor", true}}}});
}

/// 17:39 趟的形态：首帧后 3.2 秒无成功配准、地图 4 点、当前帧 6 个有效点、融合云 0 点
fc::FcWeakMapReanchorInput deadlockScene() {
    fc::FcWeakMapReanchorInput in;
    in.firstPoseTaken = true;
    in.secondsSinceLastSuccess = 3.2;
    in.mapSize = 4;
    in.curValidPts = 6;
    in.fusedLaserPts = 0;
    return in;
}

} // namespace

TEST(FcWeakMapReanchor, DisabledByDefaultNeverReanchors) {
    const auto r = fc::fcTrackingRecoveryOf(nlohmann::json::object());
    EXPECT_FALSE(r.weakMapReanchor);
    EXPECT_TRUE(fc::fcWeakMapReanchorReason(r, deadlockScene()).empty());
}

TEST(FcWeakMapReanchor, WeakMapDeadlockReanchors) {
    EXPECT_FALSE(fc::fcWeakMapReanchorReason(reanchorOn(), deadlockScene()).empty());
}

TEST(FcWeakMapReanchor, WaitsForHoldSeconds) {
    auto in = deadlockScene();
    in.secondsSinceLastSuccess = 2.99;
    EXPECT_TRUE(fc::fcWeakMapReanchorReason(reanchorOn(), in).empty()) << "时长未到";
    in.secondsSinceLastSuccess = 3.0;
    EXPECT_FALSE(fc::fcWeakMapReanchorReason(reanchorOn(), in).empty()) << "刚好到点";
}

TEST(FcWeakMapReanchor, NeedsRichCurrentFrame) {
    auto in = deadlockScene();
    in.curValidPts = 5;
    EXPECT_TRUE(fc::fcWeakMapReanchorReason(reanchorOn(), in).empty()) << "5 个不够";
    in.curValidPts = 6;
    EXPECT_FALSE(fc::fcWeakMapReanchorReason(reanchorOn(), in).empty()) << "6 个够";
}

TEST(FcWeakMapReanchor, RefusesOnceLaserWasFused) {
    auto in = deadlockScene();
    in.fusedLaserPts = 3000;                 // 旧世界系里已有激光点：丢了就是丢数据
    EXPECT_TRUE(fc::fcWeakMapReanchorReason(reanchorOn(), in).empty());
}

TEST(FcWeakMapReanchor, RefusesWhenMapIsNotWeak) {
    auto in = deadlockScene();
    in.mapSize = 6;
    EXPECT_TRUE(fc::fcWeakMapReanchorReason(reanchorOn(), in).empty()) << "6 点超过上限 5";
    in.mapSize = 5;
    EXPECT_FALSE(fc::fcWeakMapReanchorReason(reanchorOn(), in).empty()) << "5 点仍算弱";
}

TEST(FcWeakMapReanchor, NotBeforeFirstPose) {
    auto in = deadlockScene();
    in.firstPoseTaken = false;               // 还没首帧：本来就会走首帧建图，不需要重锚
    EXPECT_TRUE(fc::fcWeakMapReanchorReason(reanchorOn(), in).empty());
}

TEST(FcWeakMapReanchor, ConfigParsesAndClamps) {
    const auto r = fc::fcTrackingRecoveryOf(nlohmann::json{{"tracking_recovery", {
        {"weakMapReanchor", true}, {"weakMapHoldSeconds", 0.1}, {"weakMapMaxSize", 1},
        {"weakMapMinValidPts", 9999}}}});
    EXPECT_TRUE(r.weakMapReanchor);
    EXPECT_DOUBLE_EQ(r.weakMapHoldSeconds, 0.5);
    EXPECT_EQ(r.weakMapMaxSize, 4);
    EXPECT_EQ(r.weakMapMinValidPts, 64);

    const auto r2 = fc::fcTrackingRecoveryOf(nlohmann::json{{"tracking_recovery", {
        {"weakMapHoldSeconds", 999.0}, {"weakMapMaxSize", 9999}, {"weakMapMinValidPts", 1}}}});
    EXPECT_DOUBLE_EQ(r2.weakMapHoldSeconds, 60.0);
    EXPECT_EQ(r2.weakMapMaxSize, 64);
    EXPECT_EQ(r2.weakMapMinValidPts, 4);
    // 键类型不对：取缺省
    const auto r3 = fc::fcTrackingRecoveryOf(nlohmann::json{{"tracking_recovery", {
        {"weakMapReanchor", "yes"}, {"weakMapHoldSeconds", "3"}, {"weakMapMaxSize", 4.5}}}});
    EXPECT_FALSE(r3.weakMapReanchor);
    EXPECT_DOUBLE_EQ(r3.weakMapHoldSeconds, 3.0);
    EXPECT_EQ(r3.weakMapMaxSize, 5);
    EXPECT_EQ(r3.weakMapMinValidPts, 6);
}
