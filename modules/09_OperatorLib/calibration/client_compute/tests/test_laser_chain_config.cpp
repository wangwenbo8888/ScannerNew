/**
 * @file test_laser_chain_config.cpp
 * @brief 客户端标定计算链——自适应阈值相关配置默认值回归（CPU，无 CUDA）
 *
 * 261202 人工决定「默认使用自适应阈值」：标定链 LaserChainConfig::sepAdaptive 默认开、参数取设计初值
 * （与扫描链分离算子共用 common/adaptive_threshold.h），定值对照臂 sepThresholdSide 150/80 保留；
 * 离线工具覆盖项默认不覆盖（--sep-threshold / --sep-adaptive 均未给）。
 */

#include <gtest/gtest.h>

#include "client_calib_compute.h"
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
