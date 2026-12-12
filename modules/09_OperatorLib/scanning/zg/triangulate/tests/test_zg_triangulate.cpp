// test_zg_triangulate.cpp — Z1 ZG 三维化算子（CPU + GPU）产线单测
#include <gtest/gtest.h>
#include <opencv2/core.hpp>
#include <opencv2/core/cuda.hpp>
#include <cmath>
#include <cstring>
#include <vector>

#include "zg/triangulate/zg_triangulate.h"
#include "zg/triangulate/zg_triangulate_gpu.h"

using namespace zg;

namespace {

ZgTriangulateParams makeCalibParams() {
    cv::Mat P1 = cv::Mat::zeros(3, 4, CV_64F);
    cv::Mat P2 = cv::Mat::zeros(3, 4, CV_64F);
    const double f = 2500.0, cx = 844.0, cy = 700.0, b = 133.0;
    P1.at<double>(0, 0) = f;  P1.at<double>(1, 1) = f;
    P1.at<double>(0, 2) = cx; P1.at<double>(1, 2) = cy; P1.at<double>(2, 2) = 1.0;
    P2.at<double>(0, 0) = f;  P2.at<double>(1, 1) = f;
    P2.at<double>(0, 2) = cx; P2.at<double>(1, 2) = cy; P2.at<double>(2, 2) = 1.0;
    P2.at<double>(0, 3) = -f * b;
    return paramsFromCalib(P1, P2);
}

}  // namespace

TEST(ZgTriangulateTest, ParamsJsonRoundTrip) {
    ZgTriangulateParams p = makeCalibParams();
    p.depth_lo = -500.0;
    p.depth_hi = -180.0;
    p.x_lo = -350.0; p.x_hi = 550.0;
    p.y_lo = -450.0; p.y_hi = 450.0;
    p.temp_c = 28.0; p.temp_ref_c = 22.5; p.temp_coef_per_mille = 0.05;
    p.point_scan_mode = true;
    p.min_disparity_px = 1.0;

    const auto j = p.toJson();
    const auto q = ZgTriangulateParams::fromJson(j, p);
    EXPECT_DOUBLE_EQ(q.depth_lo, -500.0);
    EXPECT_DOUBLE_EQ(q.depth_hi, -180.0);
    EXPECT_DOUBLE_EQ(q.x_lo, -350.0);
    EXPECT_DOUBLE_EQ(q.x_hi, 550.0);
    EXPECT_DOUBLE_EQ(q.temp_c, 28.0);
    EXPECT_DOUBLE_EQ(q.temp_ref_c, 22.5);
    EXPECT_DOUBLE_EQ(q.temp_coef_per_mille, 0.05);
    EXPECT_TRUE(q.point_scan_mode);
    EXPECT_DOUBLE_EQ(q.min_disparity_px, 1.0);
}

TEST(ZgTriangulateTest, CpuDepthXyGatesAndTempComp) {
    ZgTriangulateParams p = makeCalibParams();
    // 构造 4 个点：0=正常（z≈-332.5mm），1=太远（z≈-665mm），2=太近（z≈-166mm），3=视差过小
    cv::Mat mL(4, 1, CV_32FC2), mR(4, 1, CV_32FC2), lids(4, 1, CV_32SC1);
    const float uL = 844.0f, v = 700.0f;
    mL.at<cv::Vec2f>(0) = {uL, v}; mR.at<cv::Vec2f>(0) = {uL - 1000.0f, v}; lids.at<int>(0) = 5;
    mL.at<cv::Vec2f>(1) = {uL, v}; mR.at<cv::Vec2f>(1) = {uL - 500.0f, v};  lids.at<int>(1) = 6;
    mL.at<cv::Vec2f>(2) = {uL, v}; mR.at<cv::Vec2f>(2) = {uL - 2000.0f, v}; lids.at<int>(2) = 7;
    mL.at<cv::Vec2f>(3) = {uL, v}; mR.at<cv::Vec2f>(3) = {uL - 0.1f, v};    lids.at<int>(3) = 8;

    ZgTriangulateStats st;
    const auto pts = triangulateZg(mL, mR, lids, 4, p, st);
    EXPECT_EQ(st.n_input, 4);
    EXPECT_EQ(st.n_kept, 1);
    EXPECT_EQ(st.n_depth_out, 2);
    EXPECT_EQ(st.n_nonfinite, 1);
    ASSERT_EQ(pts.size(), 1u);
    EXPECT_NEAR(pts[0].z, -332.5f, 0.01f);
    EXPECT_NEAR(pts[0].x, 0.0f, 1e-4f);
    EXPECT_NEAR(pts[0].y, 0.0f, 1e-4f);
    EXPECT_EQ(pts[0].status & 0xFFu, 5u);

    // 温度补偿：+10°C × 1‰/°C → Z 按 1.01 倍缩放
    p.temp_c = 35.0;
    p.temp_ref_c = 25.0;
    p.temp_coef_per_mille = 1.0;
    ZgTriangulateStats stT;
    const auto ptsT = triangulateZg(mL, mR, lids, 4, p, stT);
    ASSERT_EQ(ptsT.size(), 1u);
    EXPECT_NEAR(ptsT[0].z, -332.5f * 1.01f, 0.02f);
}

TEST(ZgTriangulateTest, GpuMatchesCpuBitExact) {
    ZgTriangulateParams p = makeCalibParams();
    const int N = 256;
    cv::Mat mL(1, N, CV_32FC2), mR(1, N, CV_32FC2), lids(1, N, CV_32SC1);
    for (int i = 0; i < N; ++i) {
        const float uL = 500.0f + static_cast<float>(i) * 3.0f;
        const float v = 300.0f + static_cast<float>((i * 7) % 800);
        const float d = 800.0f + static_cast<float>(i % 500);
        mL.at<cv::Vec2f>(i) = {uL, v};
        mR.at<cv::Vec2f>(i) = {uL - d, v};
        lids.at<int>(i) = (i % 25) + 1;
    }
    ZgTriangulateStats stCpu;
    const auto cpuPts = triangulateZg(mL, mR, lids, N, p, stCpu);

    cv::cuda::GpuMat dL(mL), dR(mR), dIds(lids);
    ZgTriangulateGpu gpuOp(p);
    ASSERT_TRUE(gpuOp.healthy());
    std::vector<ZgFramePoint> gpuPts;
    ZgTriangulateStats stGpu;
    ASSERT_TRUE(gpuOp.run(dL, dR, &dIds, N, gpuPts, stGpu));
    EXPECT_EQ(stGpu.n_kept, stCpu.n_kept);
    EXPECT_EQ(stGpu.n_depth_out, stCpu.n_depth_out);
    EXPECT_EQ(stGpu.n_xy_out, stCpu.n_xy_out);
    ASSERT_EQ(gpuPts.size(), cpuPts.size());
    EXPECT_EQ(std::memcmp(gpuPts.data(), cpuPts.data(),
                          gpuPts.size() * sizeof(ZgFramePoint)), 0);
}
