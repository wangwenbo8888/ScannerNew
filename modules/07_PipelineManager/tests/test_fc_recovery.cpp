// ============================================================================
// test_fc_recovery.cpp — 定位断档的恢复与补帧（fc_tracking_recovery.h 纯逻辑）
// 覆盖：配置读取（缺省全关／解析／钳位）／位姿插值（端点／中点仍是旋转／平移线性）／
//       断档缓存（关＝不存／按序存＋插值系数／超限整段判废／恢复后复位／坏区间不出系数）
// 无 CUDA／无设备：纯逻辑 gtest（每文件一 exe，仿本目录其它测试）
// ============================================================================
#include <gtest/gtest.h>

#include <cmath>

#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>

#include "pipelines/scan/fivechain/fc_tracking_recovery.h"

namespace fc = Scanner::pipeline::fc;

TEST(FcTrackingRecovery, ConfigDefaultsAllOff) {
    const auto r = fc::fcTrackingRecoveryOf(nlohmann::json::object());
    EXPECT_FALSE(r.relockEveryFrame);
    EXPECT_FALSE(r.gapFill);
    EXPECT_FALSE(r.laserReplay);
    EXPECT_EQ(r.gapFillMaxFrames, 45);
    EXPECT_EQ(r.fuseFailDump, 0);
    // 节名缺失／不是对象／键类型不对：一律按缺省
    EXPECT_EQ(fc::fcTrackingRecoveryOf(nlohmann::json{{"tracking_recovery", 3}}).laserReplay, false);
    EXPECT_EQ(fc::fcTrackingRecoveryOf(nlohmann::json{{"tracking_recovery", {{"gapFill", "yes"}}}}).gapFill, false);
}

TEST(FcTrackingRecovery, ConfigParsesAndClamps) {
    const auto r = fc::fcTrackingRecoveryOf(nlohmann::json{
        {"tracking_recovery", {{"relockEveryFrame", true}, {"gapFill", true}, {"gapFillMaxFrames", 30},
                               {"laserReplay", true}, {"fuseFailDump", 40}}}});
    EXPECT_TRUE(r.relockEveryFrame);
    EXPECT_TRUE(r.gapFill);
    EXPECT_EQ(r.gapFillMaxFrames, 30);
    EXPECT_TRUE(r.laserReplay);
    EXPECT_EQ(r.fuseFailDump, 40);
    const auto c = fc::fcTrackingRecoveryOf(nlohmann::json{
        {"tracking_recovery", {{"gapFillMaxFrames", -5}, {"fuseFailDump", 99999}}}});
    EXPECT_GE(c.gapFillMaxFrames, 1) << "上限至少 1";
    EXPECT_LE(c.fuseFailDump, 1000);
}

namespace {

cv::Matx33d rotZ(double deg) {
    const double a = deg * CV_PI / 180.0, c = std::cos(a), s = std::sin(a);
    return {c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0};
}

cv::Matx33d rotX(double deg) {
    const double a = deg * CV_PI / 180.0, c = std::cos(a), s = std::sin(a);
    return {1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c};
}

void expectNear(const cv::Matx33d& A, const cv::Matx33d& B, double tol) {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) EXPECT_NEAR(A(i, j), B(i, j), tol) << "(" << i << "," << j << ")";
}

} // namespace

// 插值端点：系数 0＝上一位姿，1＝本一位姿
TEST(FcTrackingRecovery, InterpPoseEndpoints) {
    const cv::Matx33d R0 = rotX(10.0), R1 = rotZ(35.0) * rotX(10.0);
    const cv::Vec3d T0(1.0, 2.0, 3.0), T1(11.0, -2.0, 8.0);
    cv::Matx33d R;
    cv::Vec3d T;
    fc::fcInterpPose(R0, T0, R1, T1, 0.0, R, T);
    expectNear(R, R0, 1e-12);
    EXPECT_DOUBLE_EQ(T(0), T0(0));
    EXPECT_DOUBLE_EQ(T(1), T0(1));
    EXPECT_DOUBLE_EQ(T(2), T0(2));
    fc::fcInterpPose(R0, T0, R1, T1, 1.0, R, T);
    expectNear(R, R1, 1e-12);
    EXPECT_DOUBLE_EQ(T(0), T1(0));
    EXPECT_DOUBLE_EQ(T(1), T1(1));
    EXPECT_DOUBLE_EQ(T(2), T1(2));
}

// 中点：旋转走测地线（一半的转角）、平移线性、结果仍是合法旋转
TEST(FcTrackingRecovery, InterpPoseMidpoint) {
    const cv::Matx33d R0 = cv::Matx33d::eye(), R1 = rotZ(40.0);
    const cv::Vec3d T0(0.0, 0.0, 0.0), T1(10.0, 20.0, -6.0);
    cv::Matx33d R;
    cv::Vec3d T;
    fc::fcInterpPose(R0, T0, R1, T1, 0.5, R, T);
    expectNear(R, rotZ(20.0), 1e-9);
    EXPECT_NEAR(T(0), 5.0, 1e-12);
    EXPECT_NEAR(T(1), 10.0, 1e-12);
    EXPECT_NEAR(T(2), -3.0, 1e-12);
    // 一般位姿对：中点仍是正交且行列式 +1
    const cv::Matx33d A0 = rotX(12.0) * rotZ(-70.0), A1 = rotZ(150.0) * rotX(-40.0);
    fc::fcInterpPose(A0, T0, A1, T1, 0.3, R, T);
    expectNear(R.t() * R, cv::Matx33d::eye(), 1e-9);
    EXPECT_NEAR(cv::determinant(R), 1.0, 1e-9);
    EXPECT_DOUBLE_EQ(T(0), 3.0);
}

// 缓存关（上限 0）：不存、不算断档
TEST(FcTrackingRecovery, GapBufferDisabled) {
    fc::FcGapBuffer g(0);
    EXPECT_FALSE(g.enabled());
    const float xyz[6] = {0, 0, 300, 1, 1, 300};
    EXPECT_FALSE(g.add(7, 7, xyz, 2));
    EXPECT_EQ(g.size(), 0u);
    EXPECT_FALSE(g.broken());
}

// 按序缓存；恢复时按帧序在「上一次成功帧、本次成功帧」之间线性定比
TEST(FcTrackingRecovery, GapBufferStoresInOrderAndComputesAlphas) {
    fc::FcGapBuffer g(45);
    const float xyz[3] = {0, 0, 300};
    ASSERT_TRUE(g.add(11, 11, xyz, 1));
    ASSERT_TRUE(g.add(12, 12, xyz, 1));
    ASSERT_TRUE(g.add(13, 13, xyz, 1));
    ASSERT_EQ(g.size(), 3u);
    EXPECT_EQ(g.points(), 3u);
    EXPECT_EQ(g.frames()[1].idx, 12);
    const auto a = g.alphas(10, 14);
    ASSERT_EQ(a.size(), 3u);
    EXPECT_DOUBLE_EQ(a[0], 0.25);
    EXPECT_DOUBLE_EQ(a[1], 0.50);
    EXPECT_DOUBLE_EQ(a[2], 0.75);
}

// 断档超过上限：整段判废（已缓存的清掉、之后的帧也不再存）
TEST(FcTrackingRecovery, GapBufferOverflowBreaksTheGap) {
    fc::FcGapBuffer g(3);
    const float xyz[3] = {0, 0, 300};
    for (int i = 1; i <= 3; ++i)
        ASSERT_TRUE(g.add(static_cast<uint64_t>(i), i, xyz, 1)) << i;
    EXPECT_FALSE(g.add(4, 4, xyz, 1)) << "第 4 帧超限";
    EXPECT_TRUE(g.broken());
    EXPECT_EQ(g.size(), 0u);
    EXPECT_FALSE(g.add(5, 5, xyz, 1)) << "判废后不再存";
    EXPECT_TRUE(g.alphas(0, 6).empty());
}

// 恢复后复位：可以开始记下一段
TEST(FcTrackingRecovery, GapBufferResetAfterRecovery) {
    fc::FcGapBuffer g(3);
    const float xyz[3] = {0, 0, 300};
    for (int i = 0; i < 5; ++i)
        g.add(static_cast<uint64_t>(i), i, xyz, 1);
    ASSERT_TRUE(g.broken());
    g.reset();
    EXPECT_FALSE(g.broken());
    EXPECT_TRUE(g.add(100, 100, xyz, 1));
    EXPECT_EQ(g.size(), 1u);
}

// 坏区间（本次成功帧不晚于上次成功帧 1 帧以上）不出系数
TEST(FcTrackingRecovery, GapBufferRejectsDegenerateSpan) {
    fc::FcGapBuffer g(45);
    const float xyz[3] = {0, 0, 300};
    g.add(5, 5, xyz, 1);
    EXPECT_TRUE(g.alphas(5, 5).empty());
    EXPECT_TRUE(g.alphas(6, 5).empty());
    EXPECT_EQ(g.alphas(4, 6).size(), 1u);
}

// 空帧（无激光点）不入缓存
TEST(FcTrackingRecovery, GapBufferIgnoresEmptyFrames) {
    fc::FcGapBuffer g(45);
    EXPECT_FALSE(g.add(9, 9, nullptr, 0));
    EXPECT_EQ(g.size(), 0u);
    EXPECT_FALSE(g.broken());
}

// —— 261206 真机 08:50 趟实证的缺陷：断档长短要按「距上一次配准成功的帧数」算，不是按
//    「有激光点的帧数」算。那趟日志「上一成功帧 1122 → 本次成功帧 1301」隔 179 帧，期间只有
//    2 帧有激光点，被当成短断档补了（运动早已不可插值）——
TEST(FcTrackingRecovery, GapLengthIsFramesSinceLastRegistration) {
    fc::FcGapBuffer g(10);
    const float xyz[3] = {0, 0, 300};
    ASSERT_TRUE(g.add(105, 105, xyz, 1, 100)) << "距上次成功 5 帧：在窗内";
    EXPECT_FALSE(g.add(115, 115, xyz, 1, 100)) << "第 15 帧：超出上限 10 → 整段判废";
    EXPECT_TRUE(g.broken());
    EXPECT_EQ(g.size(), 0u);
    EXPECT_TRUE(g.alphas(100, 130).empty());
}

// 恢复时再核一次区间：断档总帧数超过上限的不给插值系数（缓存里只有几帧也不行）
TEST(FcTrackingRecovery, AlphasRejectSpanLongerThanLimit) {
    fc::FcGapBuffer g(10);
    const float xyz[3] = {0, 0, 300};
    g.add(105, 105, xyz, 1, 100);
    g.add(106, 106, xyz, 1, 100);
    EXPECT_EQ(g.alphas(100, 109).size(), 2u) << "断档 8 帧：可补";
    EXPECT_TRUE(g.alphas(100, 120).empty()) << "断档 19 帧：超限不补";
}

// 不知道上一次成功帧（传 -1）时不按帧数判废——保持原口径（只看缓存条数）
TEST(FcTrackingRecovery, GapLengthUnknownOriginUsesCountOnly) {
    fc::FcGapBuffer g(3);
    const float xyz[3] = {0, 0, 300};
    EXPECT_TRUE(g.add(500, 500, xyz, 1));
    EXPECT_TRUE(g.add(900, 900, xyz, 1));
    EXPECT_FALSE(g.broken());
}

// —— 261206 补帧运动门（真机趟 3 实证：99 个被补断档按「两端位姿相对运动」分组——
//    旋转 <2° 的孤立点 2.2%、2~5° 27%、≥5° 55%；平移 <3mm 1.1%、≥30mm 58%。
//    「旋转 <2° 且平移 <10mm 才补」保留 51% 补帧点、保留部分孤立率 1.8%（＝配准帧
//    水平）、拦掉 95% 的补帧孤立点）——

// 配置：缺省 2°／10mm；浮点解析；钳位；0＝不限；类型不对取缺省
TEST(FcTrackingRecovery, ConfigParsesGapMotionGate) {
    const auto d = fc::fcTrackingRecoveryOf(nlohmann::json::object());
    EXPECT_DOUBLE_EQ(d.gapFillMaxRotDeg, 2.0);
    EXPECT_DOUBLE_EQ(d.gapFillMaxTransMm, 10.0);
    const auto r = fc::fcTrackingRecoveryOf(nlohmann::json{
        {"tracking_recovery", {{"gapFillMaxRotDeg", 1.5}, {"gapFillMaxTransMm", 30}}}});
    EXPECT_DOUBLE_EQ(r.gapFillMaxRotDeg, 1.5);
    EXPECT_DOUBLE_EQ(r.gapFillMaxTransMm, 30.0);
    const auto z = fc::fcTrackingRecoveryOf(nlohmann::json{
        {"tracking_recovery", {{"gapFillMaxRotDeg", 0}, {"gapFillMaxTransMm", 0}}}});
    EXPECT_DOUBLE_EQ(z.gapFillMaxRotDeg, 0.0) << "0＝不限（原行为），不得被钳成别的值";
    EXPECT_DOUBLE_EQ(z.gapFillMaxTransMm, 0.0);
    const auto c = fc::fcTrackingRecoveryOf(nlohmann::json{
        {"tracking_recovery", {{"gapFillMaxRotDeg", -3}, {"gapFillMaxTransMm", 1e9}}}});
    EXPECT_GE(c.gapFillMaxRotDeg, 0.0);
    EXPECT_LE(c.gapFillMaxRotDeg, 180.0);
    EXPECT_LE(c.gapFillMaxTransMm, 100000.0);
    const auto s = fc::fcTrackingRecoveryOf(nlohmann::json{
        {"tracking_recovery", {{"gapFillMaxRotDeg", "wide"}, {"gapFillMaxTransMm", true}}}});
    EXPECT_DOUBLE_EQ(s.gapFillMaxRotDeg, 2.0);
    EXPECT_DOUBLE_EQ(s.gapFillMaxTransMm, 10.0);
}

// 运动量度量与判定：两端相对旋转角/平移量；任一项超上限＝不许补；0＝该项不限
TEST(FcTrackingRecovery, GapMotionMeasuredAndGated) {
    const cv::Matx33d R0 = rotX(10.0);
    const cv::Vec3d T0(1.0, 2.0, 3.0);
    const auto m0 = fc::fcGapMotionOf(R0, T0, R0, T0);
    EXPECT_DOUBLE_EQ(m0.rotDeg, 0.0);
    EXPECT_DOUBLE_EQ(m0.transMm, 0.0);
    // 绕世界 z 转 3°、平移 (3,0,4)mm
    const auto m1 = fc::fcGapMotionOf(R0, T0, rotZ(3.0) * R0, T0 + cv::Vec3d(3.0, 0.0, 4.0));
    EXPECT_NEAR(m1.rotDeg, 3.0, 1e-9);
    EXPECT_NEAR(m1.transMm, 5.0, 1e-9);
    fc::FcTrackingRecovery cfg;                       // 缺省 2°／10mm
    EXPECT_TRUE(fc::fcGapFillMotionOk(m0, cfg));
    EXPECT_FALSE(fc::fcGapFillMotionOk(m1, cfg)) << "旋转 3° 超上限";
    const auto m2 = fc::fcGapMotionOf(R0, T0, rotZ(1.0) * R0, T0 + cv::Vec3d(12.0, 0.0, 0.0));
    EXPECT_FALSE(fc::fcGapFillMotionOk(m2, cfg)) << "平移 12mm 超上限";
    const auto m3 = fc::fcGapMotionOf(R0, T0, rotZ(1.9) * R0, T0 + cv::Vec3d(9.0, 0.0, 0.0));
    EXPECT_TRUE(fc::fcGapFillMotionOk(m3, cfg));
    cfg.gapFillMaxRotDeg = 0.0;                       // 旋转不限 → 只按平移判
    EXPECT_TRUE(fc::fcGapFillMotionOk(m1, cfg));
    EXPECT_FALSE(fc::fcGapFillMotionOk(m2, cfg));
    cfg.gapFillMaxTransMm = 0.0;                      // 都不限＝原行为
    EXPECT_TRUE(fc::fcGapFillMotionOk(m1, cfg));
    EXPECT_TRUE(fc::fcGapFillMotionOk(m2, cfg));
}
