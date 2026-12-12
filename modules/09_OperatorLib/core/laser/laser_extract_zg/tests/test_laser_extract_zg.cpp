// test_laser_extract_zg.cpp — ZG 激光中心提取算子（laser_extract_zg）产线单测
#include <gtest/gtest.h>
#include <opencv2/core.hpp>
#include <opencv2/core/cuda.hpp>
#include <cmath>
#include <vector>

#include "core/laser/laser_extract_zg/laser_extract_zg.h"

using namespace calib;

namespace {

// 构造合成灰度图 + 掩膜：垂直高斯激光条纹（居中在 cx，半宽 sigma）
void makeSynthStripe(int H, int W, float cx, float sigma, float peak,
                     cv::Mat& gray, cv::Mat& mask, bool saturatePlateau = false) {
    gray = cv::Mat::zeros(H, W, CV_8UC1);
    mask = cv::Mat::zeros(H, W, CV_8UC1);
    for (int y = 20; y < H - 20; ++y) {
        for (int x = 0; x < W; ++x) {
            const float dx = static_cast<float>(x) - cx;
            float v = peak * std::exp(-0.5f * (dx * dx) / (sigma * sigma));
            if (saturatePlateau && std::fabs(dx) <= 3.5f) v = 255.0f;
            if (v >= 1.0f) {
                gray.at<uint8_t>(y, x) = static_cast<uint8_t>(std::min(255.0f, std::round(v)));
            }
            if (std::fabs(dx) <= sigma * 3.0f + 4.0f) {
                mask.at<uint8_t>(y, x) = 255;
            }
        }
    }
}

}  // namespace

TEST(ZgLaserExtractorTest, ParamsJsonRoundTripAndValidate) {
    ZgLaserParams p;
    p.ratio = 0.95;
    p.useMask = true;
    p.plateauMaxEq = 10;
    p.wideSaturation = true;
    p.lowThreshold = 12;
    p.blurWidth = 5;
    p.marginFloor = 12;
    p.satPlateauCap = 14;
    p.satShoulderDist = 3;
    p.satShoulderGate = 18;
    p.satDedupDx = 2;
    p.reconnectWindow = 8;
    p.reconnectGapLadder = {8, 7, 6, 5, 4, 3};
    p.reconnectCosGate = 0.95;
    p.linkDx = 5;
    p.minChainPoints = 5;
    p.satScanLimit = 4;
    p.fitWindow = 5;
    p.decayFactor = 0.75;
    p.maxCapacity = 300000;
    p.deviceId = 0;

    const auto j = p.toJson();
    const auto q = ZgLaserParams::fromJson(j);
    EXPECT_DOUBLE_EQ(q.ratio, p.ratio);
    EXPECT_EQ(q.useMask, p.useMask);
    EXPECT_EQ(q.plateauMaxEq, p.plateauMaxEq);
    EXPECT_EQ(q.wideSaturation, p.wideSaturation);
    EXPECT_EQ(q.lowThreshold, p.lowThreshold);
    EXPECT_EQ(q.blurWidth, p.blurWidth);
    EXPECT_EQ(q.reconnectGapLadder, p.reconnectGapLadder);
    EXPECT_DOUBLE_EQ(q.reconnectCosGate, p.reconnectCosGate);
    EXPECT_EQ(q.maxCapacity, p.maxCapacity);

    // 越界校验
    ZgLaserParams bad;
    bad.plateauMaxEq = 0;
    EXPECT_THROW(bad.validate(), std::invalid_argument);
    bad = ZgLaserParams{};
    bad.minChainPoints = 1;
    EXPECT_THROW(bad.validate(), std::invalid_argument);
    bad = ZgLaserParams{};
    bad.maxCapacity = 100;
    EXPECT_THROW(bad.validate(), std::invalid_argument);
}

TEST(ZgLaserExtractorTest, EmptyMaskReturnsZeroPointsCleanly) {
    ZgLaserParams p;
    ZgLaserExtractor op(p);
    cv::Mat gray = cv::Mat::zeros(128, 128, CV_8UC1);
    cv::Mat mask = cv::Mat::zeros(128, 128, CV_8UC1);
    cv::cuda::GpuMat dGray(gray), dMask(mask);
    cv::cuda::Stream stream;
    const auto res = op.Execute(dGray, dMask, stream, GroupMode::Flat);
    EXPECT_TRUE(res.success);
    EXPECT_EQ(res.totalPointCount, 0);
}

TEST(ZgLaserExtractorTest, SynthGaussianStripeSubpixelAccuracy) {
    const int H = 200, W = 256;
    const float trueX = 123.35f;
    cv::Mat gray, mask;
    makeSynthStripe(H, W, trueX, 1.8f, 220.0f, gray, mask, false);

    ZgLaserParams p;
    p.useMask = true;
    p.plateauMaxEq = 10;
    p.wideSaturation = true;
    ZgLaserExtractor op(p);
    cv::cuda::GpuMat dGray(gray), dMask(mask);
    cv::cuda::Stream stream;
    const auto res = op.Execute(dGray, dMask, stream, GroupMode::Flat);
    ASSERT_TRUE(res.success) << res.message;
    ASSERT_GT(res.totalPointCount, 120);
    ASSERT_TRUE(res.d_centerPoints != nullptr);
    cv::Mat hPts;
    res.d_centerPoints->download(hPts, stream);
    stream.waitForCompletion();
    ASSERT_EQ(hPts.total(), static_cast<size_t>(res.totalPointCount));
    double maxErr = 0.0;
    for (int i = 0; i < res.totalPointCount; ++i) {
        const auto pt = hPts.at<cv::Point2f>(i);
        maxErr = std::max(maxErr, static_cast<double>(std::fabs(pt.x - trueX)));
    }
    EXPECT_LT(maxErr, 0.35) << "subpixel stripe center error too large";
}

TEST(ZgLaserExtractorTest, WideSaturationPlateauRecovered) {
    const int H = 200, W = 256;
    const float trueX = 140.0f;
    cv::Mat gray, mask;
    makeSynthStripe(H, W, trueX, 2.2f, 255.0f, gray, mask, true);

    ZgLaserParams p;
    p.useMask = true;
    p.plateauMaxEq = 10;
    p.wideSaturation = true;
    ZgLaserExtractor op(p);
    cv::cuda::GpuMat dGray(gray), dMask(mask);
    cv::cuda::Stream stream;
    const auto res = op.Execute(dGray, dMask, stream, GroupMode::Flat);
    ASSERT_TRUE(res.success) << res.message;
    EXPECT_GT(res.totalPointCount, 120);
}

TEST(ZgLaserExtractorTest, DeferredInterfaceMatchesSyncCount) {
    const int H = 200, W = 256;
    cv::Mat gray, mask;
    makeSynthStripe(H, W, 110.5f, 1.8f, 210.0f, gray, mask, false);
    cv::cuda::GpuMat dGray(gray), dMask(mask);
    cv::cuda::Stream stream;

    ZgLaserParams p;
    p.useMask = true;
    p.plateauMaxEq = 10;
    p.wideSaturation = true;

    ZgLaserExtractor opSync(p);
    const auto rSync = opSync.Execute(dGray, dMask, stream, GroupMode::Flat);
    ASSERT_TRUE(rSync.success);
    ASSERT_GT(rSync.totalPointCount, 100);

    ZgLaserExtractor opDef(p);
    auto rDef = opDef.ExecuteDeferred(dGray, dMask, stream);
    ASSERT_TRUE(rDef.success) << rDef.message;
    EXPECT_NE(opDef.GetDeviceCountPtr(), nullptr);
    stream.waitForCompletion();
    opDef.FinishDeferred(rDef);
    ASSERT_TRUE(rDef.success) << rDef.message;
    EXPECT_EQ(rDef.totalPointCount, rSync.totalPointCount);
}
