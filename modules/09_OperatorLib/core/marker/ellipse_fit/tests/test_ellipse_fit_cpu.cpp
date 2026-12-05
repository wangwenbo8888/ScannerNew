/**
 * @file test_ellipse_fit_cpu.cpp
 * @brief 椭圆拟合和中心提取算子 - 单元测试
 *
 * 测试覆盖：
 * 参数校验 / JSON序列化 / Result结构体 / 空输入 / 完美椭圆 / 含噪声 /
 * 含离群点 / EdgePoint重载 / Point2d重载 / 边界 / setParams/getParams
 */

#include <gtest/gtest.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "../ellipse_fit_cpu.h"
#include "common/calib_warmup_config.h"

using namespace calib;


namespace {

std::vector<cv::Point2f> generateEllipsePoints(
    float cx, float cy, float a, float b, float angleDeg, int n, float noiseStd = 0.0f)
{
    std::vector<cv::Point2f> pts;
    pts.reserve(n);
    float rad = angleDeg * static_cast<float>(CV_PI) / 180.0f;
    float cosA = std::cos(rad);
    float sinA = std::sin(rad);
    cv::RNG rng(42);

    for (int i = 0; i < n; ++i) {
        float theta = 2.0f * static_cast<float>(CV_PI) * i / n;
        float ex = a * std::cos(theta);
        float ey = b * std::sin(theta);
        float x = cx + ex * cosA - ey * sinA;
        float y = cy + ex * sinA + ey * cosA;
        if (noiseStd > 0.0f) {
            x += static_cast<float>(rng.gaussian(noiseStd));
            y += static_cast<float>(rng.gaussian(noiseStd));
        }
        pts.emplace_back(x, y);
    }
    return pts;
}

std::vector<cv::Point2f> addOutliers(
    const std::vector<cv::Point2f>& pts, int count, float cx, float cy, float spread)
{
    std::vector<cv::Point2f> result = pts;
    cv::RNG rng(123);
    for (int i = 0; i < count; ++i) {
        float x = cx + static_cast<float>(rng.uniform(-spread, spread));
        float y = cy + static_cast<float>(rng.uniform(-spread, spread));
        result.emplace_back(x, y);
    }
    return result;
}

} // anonymous namespace

// ============================================================
// 参数校验
// ============================================================
class EllipseFitCPUParamTest : public ::testing::Test {
protected:
    EllipseFitCPUParams defaultParams_;
};

TEST_F(EllipseFitCPUParamTest, DefaultParamsPassValidate) {
    EXPECT_NO_THROW(defaultParams_.validate());
}

TEST_F(EllipseFitCPUParamTest, ZeroRansacIterationsThrows) {
    auto p = defaultParams_; p.ransacIterations = 0;
    EXPECT_THROW(p.validate(), std::invalid_argument);
}

TEST_F(EllipseFitCPUParamTest, NegativeRansacIterationsThrows) {
    auto p = defaultParams_; p.ransacIterations = -1;
    EXPECT_THROW(p.validate(), std::invalid_argument);
}

TEST_F(EllipseFitCPUParamTest, ZeroRansacThresholdThrows) {
    auto p = defaultParams_; p.ransacThreshold = 0.0;
    EXPECT_THROW(p.validate(), std::invalid_argument);
}

TEST_F(EllipseFitCPUParamTest, ZeroMinEllipseAxisThrows) {
    auto p = defaultParams_; p.minEllipseAxis = 0.0;
    EXPECT_THROW(p.validate(), std::invalid_argument);
}

TEST_F(EllipseFitCPUParamTest, MaxAxisRatioOneThrows) {
    auto p = defaultParams_; p.maxAxisRatio = 1.0;
    EXPECT_THROW(p.validate(), std::invalid_argument);
}

TEST_F(EllipseFitCPUParamTest, MinInliersLessThanFiveThrows) {
    auto p = defaultParams_; p.minInliers = 4;
    EXPECT_THROW(p.validate(), std::invalid_argument);
}

TEST_F(EllipseFitCPUParamTest, EarlyStopRatioZeroThrows) {
    auto p = defaultParams_; p.earlyStopRatio = 0.0;
    EXPECT_THROW(p.validate(), std::invalid_argument);
}

TEST_F(EllipseFitCPUParamTest, EarlyStopRatioAboveOneThrows) {
    auto p = defaultParams_; p.earlyStopRatio = 1.1;
    EXPECT_THROW(p.validate(), std::invalid_argument);
}

TEST_F(EllipseFitCPUParamTest, NegativeMinLongAxisThrows) {
    auto p = defaultParams_; p.minLongAxis = -1.0;
    EXPECT_THROW(p.validate(), std::invalid_argument);
}

TEST_F(EllipseFitCPUParamTest, NegativeMaxLongAxisThrows) {
    auto p = defaultParams_; p.maxLongAxis = -1.0;
    EXPECT_THROW(p.validate(), std::invalid_argument);
}

TEST_F(EllipseFitCPUParamTest, MinRoundnessAboveOneThrows) {
    auto p = defaultParams_; p.minRoundness = 1.1;
    EXPECT_THROW(p.validate(), std::invalid_argument);
}

TEST_F(EllipseFitCPUParamTest, MinLongAxisExceedsMaxLongAxisThrows) {
    auto p = defaultParams_; p.minLongAxis = 30.0; p.maxLongAxis = 20.0;
    EXPECT_THROW(p.validate(), std::invalid_argument);
}

// ============================================================
// JSON 序列化
// ============================================================
TEST_F(EllipseFitCPUParamTest, JsonRoundtrip) {
    defaultParams_.minInlierRatio = 0.6;
    defaultParams_.outputInliersOnly = true;
    defaultParams_.minLongAxis = 20.0;
    defaultParams_.maxLongAxis = 30.0;
    defaultParams_.minRoundness = 0.7;
    auto j = defaultParams_.toJson();
    auto restored = EllipseFitCPUParams::fromJson(j);
    EXPECT_NO_THROW(restored.validate());
    EXPECT_EQ(restored.ransacIterations, defaultParams_.ransacIterations);
    EXPECT_DOUBLE_EQ(restored.ransacThreshold, defaultParams_.ransacThreshold);
    EXPECT_DOUBLE_EQ(restored.minEllipseAxis, defaultParams_.minEllipseAxis);
    EXPECT_DOUBLE_EQ(restored.maxAxisRatio, defaultParams_.maxAxisRatio);
    EXPECT_EQ(restored.minInliers, defaultParams_.minInliers);
    EXPECT_DOUBLE_EQ(restored.earlyStopRatio, defaultParams_.earlyStopRatio);
    EXPECT_EQ(restored.useAMS, defaultParams_.useAMS);
    EXPECT_DOUBLE_EQ(restored.minInlierRatio, defaultParams_.minInlierRatio);
    EXPECT_EQ(restored.outputInliersOnly, defaultParams_.outputInliersOnly);
    EXPECT_DOUBLE_EQ(restored.minLongAxis, defaultParams_.minLongAxis);
    EXPECT_DOUBLE_EQ(restored.maxLongAxis, defaultParams_.maxLongAxis);
    EXPECT_DOUBLE_EQ(restored.minRoundness, defaultParams_.minRoundness);
}

TEST_F(EllipseFitCPUParamTest, JsonEmptyObjectGivesDefaults) {
    auto restored = EllipseFitCPUParams::fromJson(nlohmann::json{});
    EXPECT_EQ(restored.ransacIterations, 100);
    EXPECT_DOUBLE_EQ(restored.ransacThreshold, 0.5);
    EXPECT_TRUE(restored.useAMS);
    EXPECT_DOUBLE_EQ(restored.minLongAxis, 0.0);
    EXPECT_DOUBLE_EQ(restored.maxLongAxis, 0.0);
    EXPECT_DOUBLE_EQ(restored.minRoundness, 0.0);
}

TEST_F(EllipseFitCPUParamTest, JsonUnknownFieldsIgnored) {
    auto j = defaultParams_.toJson();
    j["unknownField"] = 42;
    auto restored = EllipseFitCPUParams::fromJson(j);
    EXPECT_DOUBLE_EQ(restored.ransacThreshold, defaultParams_.ransacThreshold);
}

// ============================================================
// Result 结构体
// ============================================================
TEST_F(EllipseFitCPUParamTest, ResultDefaultValues) {
    EllipseFitCPUResult result;
    EXPECT_FALSE(result.success);
    EXPECT_TRUE(result.message.empty());
    EXPECT_EQ(result.qualityFlag, calib::QualityFlag::Normal);
    EXPECT_DOUBLE_EQ(result.centerX, 0.0);
    EXPECT_DOUBLE_EQ(result.centerY, 0.0);
    EXPECT_DOUBLE_EQ(result.majorAxis, 0.0);
    EXPECT_DOUBLE_EQ(result.minorAxis, 0.0);
    EXPECT_DOUBLE_EQ(result.angle, 0.0);
    EXPECT_EQ(result.inlierCount, 0);
    EXPECT_EQ(result.totalPointCount, 0);
    EXPECT_TRUE(result.inlierPoints.empty());
}

TEST_F(EllipseFitCPUParamTest, ResultMoveSemantics) {
    EllipseFitCPUResult r1;
    r1.success = true;
    r1.centerX = 100.0;
    r1.inlierCount = 50;
    r1.inlierPoints = {cv::Point2f(1, 2)};
    EllipseFitCPUResult r2 = std::move(r1);
    EXPECT_TRUE(r2.success);
    EXPECT_DOUBLE_EQ(r2.centerX, 100.0);
    EXPECT_EQ(r2.inlierCount, 50);
}

// ============================================================
// 构造 / warmup
// ============================================================
TEST_F(EllipseFitCPUParamTest, ConstructWithDefaultParams) {
    EXPECT_NO_THROW(EllipseFitCPU op(defaultParams_));
}

TEST_F(EllipseFitCPUParamTest, WarmupWithMaxPointCount) {
    EllipseFitCPU op(defaultParams_);
    EXPECT_NO_THROW(op.Warmup(500));
}

TEST_F(EllipseFitCPUParamTest, WarmupWithConfig) {
    EllipseFitCPU op(defaultParams_);
    EXPECT_NO_THROW(op.Warmup(calib::WarmupConfig::forPointCloud(500)));
}

// ============================================================
// 261205 形状闸拒后补做（retryRoundOnShapeFail）
// ============================================================
#include "ellipse_fit_retry_fixture_261205.h"

TEST_F(EllipseFitCPUParamTest, RetryRoundOnShapeFail_DefaultOffAndJsonRoundtrip) {
    EXPECT_FALSE(defaultParams_.retryRoundOnShapeFail);
    EllipseFitCPUParams p = defaultParams_;
    p.retryRoundOnShapeFail = true;
    EXPECT_TRUE(EllipseFitCPUParams::fromJson(p.toJson()).retryRoundOnShapeFail);
    EXPECT_FALSE(EllipseFitCPUParams::fromJson(nlohmann::json{}).retryRoundOnShapeFail);
}

// 真机夹具（矫正系）：链路原实现对它报「圆度不足」而漏检；补做第二遍后应给出圆的、中心准确的椭圆
// 注：算子 5 点拟合的降级路径使用 OpenCV 全局 RNG（vendor fitEllipseNoDirect 口径），每次
// Execute 前复位 theRNG 保证用例可重复
TEST(EllipseFitCPURetryTest, RealGroupDefaultFailsRoundnessAndRetryRescues) {
    std::vector<cv::Point2f> pts;
    cv::Point2f centroid(0.f, 0.f);
    for (const auto& q : kRetryFixturePts) {
        pts.emplace_back(q[0], q[1]);
        centroid += cv::Point2f(q[0], q[1]);
    }
    ASSERT_GE(pts.size(), 5u);
    centroid *= 1.f / static_cast<float>(pts.size());
    // 门槛＝产线 fivechain_operators.json 的 ellipse_fit 节
    EllipseFitCPUParams base;
    base.ransacIterations = 100;
    base.ransacThreshold = 0.5;
    base.minInliers = 5;
    base.minInlierRatio = 0.5;
    base.useAMS = true;
    base.minLongAxis = 15.0;
    base.maxLongAxis = 40.0;
    base.minRoundness = 0.7;
    EllipseFitCPU plain(base);
    EllipseFitCPUParams rp = base;
    rp.retryRoundOnShapeFail = true;
    EllipseFitCPU retry(rp);
    // 算子 5 点拟合的降级路径用 OpenCV 全局 RNG——同一组点在不同全局 RNG 状态下时过时不过
    //（真机逐帧漏检的根源）。扫 300 个种子量化：默认实现的「圆度不足」失败占比
    int nOk = 0, nFailRound = 0, nFailOther = 0;
    uint64_t okSeed = 0;
    for (uint64_t seed = 1; seed <= 300; ++seed) {
        cv::theRNG() = cv::RNG(seed);
        const auto r = plain.Execute(pts);
        if (r.success) {
            ++nOk;
            if (okSeed == 0) okSeed = seed;
        } else if (r.message.find("minRoundness") != std::string::npos) {
            ++nFailRound;
        } else {
            ++nFailOther;
        }
    }
    std::cout << "[RetryFixture] 300 seeds: default ok=" << nOk << " roundnessFail=" << nFailRound
              << " otherFail=" << nFailOther << std::endl;
    EXPECT_GT(nFailRound, 0) << "默认实现对同一组真实边缘点应出现「圆度不足」失败（真机漏检复现）";
    EXPECT_EQ(nFailOther, 0);
    // 补做：每个种子下都必须成功、形状圆、中心贴组质心（两圈同心，离群点近对称）
    int nRetryFail = 0;
    double worstCenterErr = 0.0, worstRound = 1.0, worstAxisDev = 0.0;
    for (uint64_t seed = 1; seed <= 300; ++seed) {
        cv::theRNG() = cv::RNG(seed);
        const auto r1 = retry.Execute(pts);
        if (!r1.success) {
            ++nRetryFail;
            continue;
        }
        worstCenterErr = std::max(worstCenterErr, cv::norm(cv::Point2f(static_cast<float>(r1.centerX),
                                                                      static_cast<float>(r1.centerY)) - centroid));
        worstRound = std::min(worstRound, std::min(r1.majorAxis, r1.minorAxis) / std::max(r1.majorAxis, r1.minorAxis));
        worstAxisDev = std::max(worstAxisDev, std::fabs(r1.majorAxis - r1.minorAxis));
    }
    EXPECT_EQ(nRetryFail, 0);
    EXPECT_LT(worstCenterErr, 1.0) << "worst center error = " << worstCenterErr;
    EXPECT_GE(worstRound, 0.7);
    std::cout << "[RetryFixture] retry: worstCenterErr=" << worstCenterErr << " worstRound=" << worstRound
              << " worstAxisDev=" << worstAxisDev << std::endl;
}

// 第一遍就成功时，补做开关不得改变任何输出（逐字段相等；全局 RNG 复位后逐位可比）
TEST(EllipseFitCPURetryTest, SuccessfulFirstPassUnaffectedByRetryFlag) {
    std::vector<cv::Point2f> pts;
    for (int i = 0; i < 48; ++i) {
        const double t = 2.0 * CV_PI * i / 48.0;
        pts.emplace_back(static_cast<float>(100.0 + 10.0 * std::cos(t)),
                         static_cast<float>(80.0 + 10.0 * std::sin(t)));
    }
    EllipseFitCPUParams base;
    base.minLongAxis = 15.0;
    base.maxLongAxis = 40.0;
    base.minRoundness = 0.7;
    EllipseFitCPU plain(base);
    EllipseFitCPUParams rp = base;
    rp.retryRoundOnShapeFail = true;
    EllipseFitCPU retry(rp);
    cv::theRNG() = cv::RNG(0x12345678);
    const auto a = plain.Execute(pts);
    cv::theRNG() = cv::RNG(0x12345678);
    const auto b = retry.Execute(pts);
    ASSERT_TRUE(a.success) << a.message;
    ASSERT_TRUE(b.success) << b.message;
    EXPECT_EQ(a.centerX, b.centerX);
    EXPECT_EQ(a.centerY, b.centerY);
    EXPECT_EQ(a.majorAxis, b.majorAxis);
    EXPECT_EQ(a.minorAxis, b.minorAxis);
    EXPECT_EQ(a.angle, b.angle);
    EXPECT_EQ(a.inlierCount, b.inlierCount);
}

// ============================================================
// 拟合功能
// ============================================================
class EllipseFitCPUFitTest : public ::testing::Test {
protected:
    EllipseFitCPUParams params_;
    void SetUp() override {
        params_.ransacIterations = 200;
        params_.ransacThreshold = 0.5;
        params_.minInliers = 5;
    }
};

TEST_F(EllipseFitCPUFitTest, EmptyPointsReturnsFalse) {
    EllipseFitCPU op(params_);
    auto result = op.Execute(std::vector<cv::Point2f>{});
    EXPECT_FALSE(result.success);
    EXPECT_EQ(result.totalPointCount, 0);
}

TEST_F(EllipseFitCPUFitTest, TooFewPointsReturnsFalse) {
    EllipseFitCPU op(params_);
    std::vector<cv::Point2f> pts = {{0,0}, {1,1}, {2,2}, {3,3}};
    auto result = op.Execute(pts);
    EXPECT_FALSE(result.success);
}

TEST_F(EllipseFitCPUFitTest, PerfectCircle) {
    auto pts = generateEllipsePoints(100.0f, 100.0f, 15.0f, 15.0f, 0.0f, 60);
    EllipseFitCPU op(params_);
    auto result = op.Execute(pts);
    ASSERT_TRUE(result.success);
    EXPECT_NEAR(result.centerX, 100.0, 0.5);
    EXPECT_NEAR(result.centerY, 100.0, 0.5);
    EXPECT_NEAR(result.majorAxis, 30.0, 2.0);
    EXPECT_NEAR(result.minorAxis, 30.0, 2.0);
}

// 可选输出过滤：outputInliersOnly=true 时交付点全部贴最终椭圆（带外点全删）
TEST_F(EllipseFitCPUFitTest, OutputInliersOnlyFiltersOutsiders) {
    auto pts = generateEllipsePoints(100.0f, 100.0f, 15.0f, 15.0f, 0.0f, 60);
    pts.push_back({5.0f, 5.0f});      // 远离椭圆的野点×4
    pts.push_back({250.0f, 60.0f});
    pts.push_back({60.0f, 250.0f});
    pts.push_back({190.0f, 190.0f});
    EllipseFitCPUParams p = params_;
    p.outputInliersOnly = true;
    EllipseFitCPU op(p);
    auto result = op.Execute(pts);
    ASSERT_TRUE(result.success) << result.message;
    EXPECT_LT(result.inlierCount, static_cast<int>(pts.size()));   // 野点被删
    EXPECT_GE(result.inlierCount, 55);                             // 椭圆点保留
    // 全部输出点均满足 |x²/a²+y²/b²−1| < ransacThreshold（用拟合结果验证）
    const float a = static_cast<float>(result.majorAxis) / 2.0f;
    const float b = static_cast<float>(result.minorAxis) / 2.0f;
    const float rad = static_cast<float>(result.angle) * CV_PI / 180.0f;
    const float cs = std::cos(rad), sn = std::sin(rad);
    for (const auto& pt : result.inlierPoints) {
        const float dx = pt.x - static_cast<float>(result.centerX);
        const float dy = pt.y - static_cast<float>(result.centerY);
        const float xr = dx * cs + dy * sn;
        const float yr = -dx * sn + dy * cs;
        EXPECT_LT(std::abs((xr * xr) / (a * a) + (yr * yr) / (b * b) - 1.0f),
                  static_cast<float>(p.ransacThreshold));
    }
}

TEST_F(EllipseFitCPUFitTest, EllipseWithRotation) {
    auto pts = generateEllipsePoints(200.0f, 150.0f, 20.0f, 10.0f, 30.0f, 80);
    EllipseFitCPU op(params_);
    auto result = op.Execute(pts);
    ASSERT_TRUE(result.success);
    EXPECT_NEAR(result.centerX, 200.0, 1.0);
    EXPECT_NEAR(result.centerY, 150.0, 1.0);
}

TEST_F(EllipseFitCPUFitTest, NoisyEllipse) {
    auto pts = generateEllipsePoints(50.0f, 50.0f, 12.0f, 8.0f, 0.0f, 80, 0.3f);
    EllipseFitCPU op(params_);
    auto result = op.Execute(pts);
    ASSERT_TRUE(result.success);
    EXPECT_NEAR(result.centerX, 50.0, 1.0);
    EXPECT_NEAR(result.centerY, 50.0, 1.0);
}

TEST_F(EllipseFitCPUFitTest, EllipseWithOutliers) {
    auto pts = generateEllipsePoints(320.0f, 240.0f, 25.0f, 15.0f, 45.0f, 100);
    auto noisy = addOutliers(pts, 20, 320.0f, 240.0f, 60.0f);
    EllipseFitCPU op(params_);
    auto result = op.Execute(noisy);
    ASSERT_TRUE(result.success);
    EXPECT_NEAR(result.centerX, 320.0, 2.0);
    EXPECT_NEAR(result.centerY, 240.0, 2.0);
    EXPECT_GT(result.inlierCount, 50);
}

TEST_F(EllipseFitCPUFitTest, EdgePointInput) {
    auto pts = generateEllipsePoints(100.0f, 100.0f, 15.0f, 15.0f, 0.0f, 60);
    std::vector<EdgePoint> edgePts;
    edgePts.reserve(pts.size());
    for (const auto& p : pts) {
        EdgePoint ep;
        ep.x = p.x; ep.y = p.y;
        ep.pixelX = static_cast<int>(p.x);
        ep.pixelY = static_cast<int>(p.y);
        edgePts.push_back(ep);
    }
    EllipseFitCPU op(params_);
    auto result = op.Execute(edgePts);
    ASSERT_TRUE(result.success);
    EXPECT_NEAR(result.centerX, 100.0, 0.5);
    EXPECT_NEAR(result.centerY, 100.0, 0.5);
}

TEST_F(EllipseFitCPUFitTest, Point2dInput) {
    auto ptsF = generateEllipsePoints(100.0f, 100.0f, 15.0f, 15.0f, 0.0f, 60);
    std::vector<cv::Point2d> ptsD;
    ptsD.reserve(ptsF.size());
    for (const auto& p : ptsF)
        ptsD.emplace_back(static_cast<double>(p.x), static_cast<double>(p.y));
    EllipseFitCPU op(params_);
    auto result = op.Execute(ptsD);
    ASSERT_TRUE(result.success);
    EXPECT_NEAR(result.centerX, 100.0, 0.5);
}

TEST_F(EllipseFitCPUFitTest, UseAMSFalse) {
    EllipseFitCPUParams p = params_;
    p.useAMS = false;
    auto pts = generateEllipsePoints(100.0f, 100.0f, 15.0f, 15.0f, 0.0f, 60);
    EllipseFitCPU op(p);
    auto result = op.Execute(pts);
    ASSERT_TRUE(result.success);
    EXPECT_NEAR(result.centerX, 100.0, 0.5);
}

TEST_F(EllipseFitCPUFitTest, LargeNumberOfPoints) {
    auto pts = generateEllipsePoints(500.0f, 500.0f, 100.0f, 80.0f, 0.0f, 5000);
    EllipseFitCPU op(params_);
    auto result = op.Execute(pts);
    ASSERT_TRUE(result.success);
    EXPECT_NEAR(result.centerX, 500.0, 1.0);
    EXPECT_NEAR(result.centerY, 500.0, 1.0);
    EXPECT_EQ(result.totalPointCount, 5000);
}

TEST_F(EllipseFitCPUFitTest, SmallEllipse) {
    auto pts = generateEllipsePoints(50.0f, 50.0f, 3.0f, 3.0f, 0.0f, 30);
    EllipseFitCPU op(params_);
    auto result = op.Execute(pts);
    ASSERT_TRUE(result.success);
    EXPECT_NEAR(result.centerX, 50.0, 1.0);
    EXPECT_NEAR(result.centerY, 50.0, 1.0);
}

// ============================================================
// 形状闸：长轴上/下限＋椭圆度（0=不启用）
// ============================================================
TEST_F(EllipseFitCPUFitTest, LongAxisAboveMaxRejected) {
    auto pts = generateEllipsePoints(400.0f, 400.0f, 40.0f, 40.0f, 0.0f, 120);   // 直径 80px
    EllipseFitCPUParams p = params_;
    p.maxLongAxis = 30.0;
    EllipseFitCPU op(p);
    auto result = op.Execute(pts);
    EXPECT_FALSE(result.success);
}

TEST_F(EllipseFitCPUFitTest, LongAxisBelowMinRejected) {
    auto pts = generateEllipsePoints(200.0f, 200.0f, 8.0f, 8.0f, 0.0f, 40);      // 直径 16px
    EllipseFitCPUParams p = params_;
    p.minLongAxis = 20.0;
    EllipseFitCPU op(p);
    auto result = op.Execute(pts);
    EXPECT_FALSE(result.success);
}

TEST_F(EllipseFitCPUFitTest, RoundnessBelowMinRejected) {
    auto pts = generateEllipsePoints(300.0f, 300.0f, 25.0f, 10.0f, 0.0f, 100);   // 圆度 0.4
    EllipseFitCPUParams p = params_;
    p.minRoundness = 0.7;
    EllipseFitCPU op(p);
    auto result = op.Execute(pts);
    EXPECT_FALSE(result.success);
}

TEST_F(EllipseFitCPUFitTest, ShapeLimitsDisabledByDefault) {
    auto big = generateEllipsePoints(400.0f, 400.0f, 40.0f, 40.0f, 0.0f, 120);
    auto flat = generateEllipsePoints(300.0f, 300.0f, 25.0f, 10.0f, 0.0f, 100);
    EllipseFitCPU op(params_);                                                    // 默认 0=全关
    EXPECT_TRUE(op.Execute(big).success);
    EXPECT_TRUE(op.Execute(flat).success);
}

TEST_F(EllipseFitCPUFitTest, ShapeLimitsAcceptNormalMarker) {
    auto pts = generateEllipsePoints(150.0f, 150.0f, 12.0f, 11.5f, 30.0f, 100);  // 长轴 24px 圆度 0.96
    EllipseFitCPUParams p = params_;
    p.minLongAxis = 20.0;
    p.maxLongAxis = 30.0;
    p.minRoundness = 0.7;
    EllipseFitCPU op(p);
    auto result = op.Execute(pts);
    ASSERT_TRUE(result.success) << result.message;
    EXPECT_NEAR(result.centerX, 150.0, 0.5);
    EXPECT_NEAR(result.centerY, 150.0, 0.5);
}

// ============================================================
// setParams / getParams
// ============================================================
class EllipseFitCPUSetParamsTest : public ::testing::Test {
protected:
    EllipseFitCPUParams params_;
};

TEST_F(EllipseFitCPUSetParamsTest, GetParamsReflectsConstructor) {
    EllipseFitCPU op(params_);
    EXPECT_EQ(op.GetParams().ransacIterations, params_.ransacIterations);
    EXPECT_DOUBLE_EQ(op.GetParams().ransacThreshold, params_.ransacThreshold);
}

TEST_F(EllipseFitCPUSetParamsTest, SetParamsUpdates) {
    EllipseFitCPU op(params_);
    EllipseFitCPUParams np;
    np.ransacIterations = 300;
    np.ransacThreshold = 0.3;
    op.SetParams(np);
    EXPECT_EQ(op.GetParams().ransacIterations, 300);
    EXPECT_DOUBLE_EQ(op.GetParams().ransacThreshold, 0.3);
}

TEST_F(EllipseFitCPUSetParamsTest, SetParamsInvalidThrows) {
    EllipseFitCPU op(params_);
    EllipseFitCPUParams bad;
    bad.ransacIterations = 0;
    EXPECT_THROW(op.SetParams(bad), std::invalid_argument);
}
