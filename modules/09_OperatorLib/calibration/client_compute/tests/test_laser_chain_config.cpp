/**
 * @file test_laser_chain_config.cpp
 * @brief 客户端标定计算链——自适应阈值相关配置默认值回归（CPU，无 CUDA）
 *
 * 261202 人工决定「默认使用自适应阈值」：标定链 LaserChainConfig::sepAdaptive 默认开、参数取设计初值
 * （与扫描链分离算子共用 common/adaptive_threshold.h），定值对照臂 sepThresholdSide 150/80 保留；
 * 离线工具覆盖项默认不覆盖（--sep-threshold / --sep-adaptive 均未给）。
 */

#include <utility>

#include <gtest/gtest.h>
#include <opencv2/imgproc.hpp>

#include "client_calib_compute.h"
#include "laser/laser_chain.h"
#include "laser/laser_params.h"

TEST(LaserChainConfig, AdaptiveThresholdDefaultsOnWithDesignParams) {
    calib::laser::LaserChainConfig c;
    EXPECT_TRUE(c.sepAdaptive);
    EXPECT_FLOAT_EQ(c.sepAdaptiveParams.k, 0.45f);
    EXPECT_FLOAT_EQ(c.sepAdaptiveParams.margin, 60.f);
    EXPECT_FLOAT_EQ(c.sepAdaptiveParams.marginHigh, 35.f);
    EXPECT_FLOAT_EQ(c.sepAdaptiveParams.cap, 200.f);
    EXPECT_FLOAT_EQ(c.sepAdaptiveParams.tMin, 40.f);
    EXPECT_EQ(c.sepAdaptiveParams.stride, 2);
    // 对照臂（--sep-adaptive 0）的按侧定值保留
    EXPECT_EQ(c.sepThresholdSide[0], 150);
    EXPECT_EQ(c.sepThresholdSide[1], 80);
    EXPECT_EQ(c.sepThreshold, 150);
    // 默认前端仍是 ScanThreshold（阈值→圆点盘扣除→Steger），扫描链配置可读则覆盖参数
    EXPECT_EQ(c.frontend, calib::laser::LaserChainConfig::Frontend::ScanThreshold);
    EXPECT_TRUE(c.scanParamsFromJson);
}

TEST(LaserChainConfig, AdaptiveParamsValidateAndRoundtrip) {
    calib::laser::LaserChainConfig c;
    EXPECT_NO_THROW(c.sepAdaptiveParams.validate());
    const auto j = c.sepAdaptiveParams.toJson();
    EXPECT_EQ(j.at("adaptiveThreshold"), true);
    EXPECT_FLOAT_EQ(j.at("adaptiveMarginHigh").get<float>(), 35.f);
    auto restored = calib::AdaptiveThresholdParams::fromJson(j);
    EXPECT_FLOAT_EQ(restored.marginHigh, 35.f);
}

TEST(ClientCalibComputeConfig, SepAdaptiveOverrideDefaultUnset) {
    Scanner::calibration::ClientCalibComputeConfig cc;
    EXPECT_EQ(cc.sepAdaptiveOverride, -1);
    EXPECT_EQ(cc.sepThresholdOverride, -1);
}

// 261206 分块局部阈值（设计 docs/plans/2026-12-06-分块局部阈值-design.md §4、§5）：三个键缺省关闭、
// 随 sepAdaptiveParams 与扫描链同源（B5 同参）
TEST(LaserChainConfig, TiledKeysDefaultOffAndRoundtrip) {
    calib::laser::LaserChainConfig c;
    EXPECT_EQ(c.sepAdaptiveParams.gridX, 1);
    EXPECT_EQ(c.sepAdaptiveParams.gridY, 1);
    EXPECT_FLOAT_EQ(c.sepAdaptiveParams.marginCref, 0.f);
    EXPECT_FALSE(calib::atIsTiled(c.sepAdaptiveParams));
    c.sepAdaptiveParams.gridX = 6; c.sepAdaptiveParams.gridY = 5; c.sepAdaptiveParams.marginCref = 150.f;
    EXPECT_TRUE(calib::atIsTiled(c.sepAdaptiveParams));
    const auto r = calib::AdaptiveThresholdParams::fromJson(c.sepAdaptiveParams.toJson());
    EXPECT_EQ(r.gridX, 6); EXPECT_EQ(r.gridY, 5); EXPECT_FLOAT_EQ(r.marginCref, 150.f);
    c.sepAdaptiveParams.marginCref = 0.5f;
    EXPECT_THROW(c.sepAdaptiveParams.validate(), std::invalid_argument);
}

// 261206 实验·两尺度阈值：四个键缺省关闭（peakCell=0）、随 sepAdaptiveParams 与扫描链同源（B5 同参）；
// 标定链在大块 1×1 时也走阈值场（扫描链两尺度下同样读小块场）
TEST(LaserChainConfig, TwoScaleKeysDefaultOffAndRoundtrip) {
    calib::laser::LaserChainConfig c;
    EXPECT_EQ(c.sepAdaptiveParams.peakCell, 0);
    EXPECT_EQ(c.sepAdaptiveParams.peakPermille, 990);
    EXPECT_EQ(c.sepAdaptiveParams.peakProminence, 40);
    EXPECT_EQ(c.sepAdaptiveParams.peakShadow, 60);
    EXPECT_FALSE(calib::atIsTwoScale(c.sepAdaptiveParams));
    c.sepAdaptiveParams.peakCell = 16; c.sepAdaptiveParams.peakPermille = 999;
    c.sepAdaptiveParams.peakProminence = 30; c.sepAdaptiveParams.peakShadow = 45;
    EXPECT_TRUE(calib::atIsTwoScale(c.sepAdaptiveParams));
    const auto r = calib::AdaptiveThresholdParams::fromJson(c.sepAdaptiveParams.toJson());
    EXPECT_EQ(r.peakCell, 16); EXPECT_EQ(r.peakPermille, 999); EXPECT_EQ(r.peakProminence, 30); EXPECT_EQ(r.peakShadow, 45);
    c.sepAdaptiveParams.peakCell = 24;
    EXPECT_THROW(c.sepAdaptiveParams.validate(), std::invalid_argument);
}

#if WITH_CUDA_TESTS
// 261206 标定链分块分支（ScanThreshold 前端，CPU 孪生阈值场）：左半暗背景上一条暗线（90），右半一条亮线（255）
//   整帧一个阈值：P99.9=237（亮线平滑后）→ 线峰项 0.45·237≈107 > 90 → 暗线整条丢，只剩亮线的中心点；
//   2×2 分块：左块没有亮内容 → 阈值＝背景项 4+60=64 < 90 → 暗线保住，中心点约翻倍
//   （掩膜预期已用 Python 精确参考核对：全局 1 个连通域、分块 2 个）
TEST(LaserChainConfig, TiledFrontendKeepsDimLinesDroppedByGlobalThreshold) {
    const int w = 256, h = 256;
    cv::Mat g(h, w, CV_8UC1, cv::Scalar(4));
    cv::rectangle(g, cv::Rect(60, 20, 5, 216), cv::Scalar(90), -1);
    cv::rectangle(g, cv::Rect(190, 20, 5, 216), cv::Scalar(255), -1);
    auto count = [&](int gx, int gy) {
        calib::laser::LaserChainConfig cfg;
        cfg.scanParamsFromJson = false;                 // 不读扫描链配置，用下面的参数
        cfg.sepAdaptive = true;
        cfg.sepAdaptiveParams.gridX = gx; cfg.sepAdaptiveParams.gridY = gy;
        calib::laser::LaserFrontend fe(cfg);
        const auto r = fe.Extract(g, 0);
        return std::make_pair(r.ok, r.points.size());
    };
    const auto glob = count(1, 1);
    const auto tiled = count(2, 2);
    ASSERT_TRUE(glob.first);
    ASSERT_TRUE(tiled.first);
    EXPECT_GT(glob.second, 100u);                       // 亮线本身在两臂都有
    EXPECT_GT(tiled.second, glob.second * 3 / 2);       // 暗线回来了（两条线等长 → 约两倍）
}
#endif
