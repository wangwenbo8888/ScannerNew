// ============================================================================
// test_tv_image.cpp — 激光线主方向角（图像判管号的候选特征）单测
//
// 261207 离线可行性（Python 原型，沙盒 243 帧已查实管号）：T 管 ≈ −60°、V 管 ≈ +46°，
// 两类间隔 102°，全部分对。本文件把该特征固化为 C++（纯 OpenCV CPU），作为 T/V 管号诊断的
// 第三个独立估计（只记录）。先测后码：头文件为桩时 5 红（沙盒帧不在则 4 红＋1 跳过），
// 真实现后全绿。沙盒两帧另核对与 Python 原型一致的数值（V +45.9°／T −59.3°）。
//   - 斜线组：方向相反的两张图，方向角符号相反、相差 > 60°
//   - 水平镜像后方向角反号
//   - 空白／亮像素太少：无效
//   - 无方向结构的亮块：一致性低
//   - 沙盒真机帧（存在时才跑）：已知管号的两帧符号正确
// ============================================================================
#include <gtest/gtest.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <chrono>
#include <cmath>
#include <fstream>
#include "pipelines/scan/fivechain/fc_tv_image.h"

using scr::fc::tvLineOrientation;

namespace {

// nLines 条厚 3 px 的亮线，与竖直方向夹角 degFromVert（正值＝上端偏左、下端偏右）
cv::Mat slanted(int w, int h, double degFromVert, int nLines) {
    cv::Mat img(h, w, CV_8U, cv::Scalar(0));
    const double rad = degFromVert * CV_PI / 180.0;
    const int L = w + h;
    for (int k = 0; k < nLines; ++k) {
        const double cx = (k + 0.5) * w / nLines, cy = h / 2.0;
        cv::line(img, cv::Point(cvRound(cx - L * std::sin(rad)), cvRound(cy - L * std::cos(rad))),
                 cv::Point(cvRound(cx + L * std::sin(rad)), cvRound(cy + L * std::cos(rad))),
                 cv::Scalar(230), 3, cv::LINE_AA);
    }
    return img;
}

bool fileExists(const std::string& p) {
    std::ifstream f(p);
    return f.good();
}

} // namespace

TEST(TvImageOrientation, OppositeSlantsGiveOppositeSignsFarApart) {
    // 倾角按真机几何：T 管线离竖直 60°、V 管 45°（沙盒实测 −60°／+46°）。线方向 φ ⇒ 梯度
    // 主方向 θ = −φ（垂直于线）
    const auto oa = tvLineOrientation(slanted(400, 400, 60.0, 8), 200, 200);
    const auto ob = tvLineOrientation(slanted(400, 400, -45.0, 8), 200, 200);
    ASSERT_TRUE(oa.valid);
    ASSERT_TRUE(ob.valid);
    EXPECT_GT(oa.brightPx, 1000);
    EXPECT_GT(ob.brightPx, 1000);
    EXPECT_GT(oa.coherence, 0.5);
    EXPECT_GT(ob.coherence, 0.5);
    EXPECT_NEAR(oa.thetaDeg, -60.0, 2.0);
    EXPECT_NEAR(ob.thetaDeg, 45.0, 2.0);
    EXPECT_GT(std::fabs(oa.thetaDeg - ob.thetaDeg), 60.0);
    EXPECT_LT(oa.thetaDeg * ob.thetaDeg, 0.0) << "opposite slants must give opposite signs";
}

TEST(TvImageOrientation, HorizontalFlipFlipsTheSign) {
    const cv::Mat a = slanted(400, 400, 25.0, 6);
    cv::Mat m;
    cv::flip(a, m, 1);
    const auto oa = tvLineOrientation(a, 200, 200);
    const auto om = tvLineOrientation(m, 200, 200);
    ASSERT_TRUE(oa.valid);
    ASSERT_TRUE(om.valid);
    EXPECT_NEAR(om.thetaDeg, -oa.thetaDeg, 0.5);
    EXPECT_EQ(om.brightPx, oa.brightPx);
}

TEST(TvImageOrientation, BlankOrTooFewBrightPixelsIsInvalid) {
    const cv::Mat black(300, 300, CV_8U, cv::Scalar(0));
    const auto o0 = tvLineOrientation(black, 200, 200);
    EXPECT_FALSE(o0.valid);
    EXPECT_EQ(o0.brightPx, 0);
    cv::Mat few = black.clone();
    cv::line(few, cv::Point(20, 20), cv::Point(60, 60), cv::Scalar(230), 1);   // ~57 px
    const auto o1 = tvLineOrientation(few, 200, 200);
    EXPECT_FALSE(o1.valid);
    EXPECT_GT(o1.brightPx, 0);
    EXPECT_LT(o1.brightPx, 200);
}

TEST(TvImageOrientation, UnstructuredBrightBlockHasLowCoherence) {
    cv::Mat img(300, 300, CV_8U, cv::Scalar(0));
    cv::rectangle(img, cv::Rect(60, 60, 180, 180), cv::Scalar(255), cv::FILLED);
    const auto o = tvLineOrientation(img, 200, 200);
    ASSERT_TRUE(o.valid);
    EXPECT_LT(o.coherence, 0.2);
}

TEST(TvImageOrientation, SandboxFramesWithKnownTubeHaveTheExpectedSign) {
    const char* sb = std::getenv("JMW_FC_SANDBOX");
    const std::string root = sb ? std::string(sb) : "D:/workfold0822/JEAMMWARE261116/build/fcsb/newcal05";
    const std::string pV = root + "/frames_1554/L_000001.png";   // 已查实：V 右斜（原型 +45.9°）
    const std::string pT = root + "/frames_1554/L_000005.png";   // 已查实：T 左斜（原型 −59.3°）
    if (!fileExists(pV) || !fileExists(pT)) {
        GTEST_SKIP() << "sandbox frames not present: " << root;
    }
    cv::Mat v = cv::imread(pV, cv::IMREAD_GRAYSCALE), t = cv::imread(pT, cv::IMREAD_GRAYSCALE);
    ASSERT_FALSE(v.empty() || t.empty());
    // 与扫描链一致的居中裁剪
    const auto crop = [](cv::Mat& m) {
        const int x0 = (m.cols - 1688) / 2, y0 = (m.rows - 1400) / 2;
        return m(cv::Rect(x0, y0, 1688, 1400)).clone();
    };
    v = crop(v);
    t = crop(t);
    const auto t0 = std::chrono::steady_clock::now();
    const auto ov = tvLineOrientation(v, 200, 200);
    const auto ot = tvLineOrientation(t, 200, 200);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 2.0;
    // 与 Python 原型（lt_img_tube.py，float64）同帧同裁剪的数值：V +45.9°／T −59.3°
    EXPECT_NEAR(ov.thetaDeg, 45.9, 1.0) << "V frame";
    EXPECT_NEAR(ot.thetaDeg, -59.3, 1.0) << "T frame";
    EXPECT_GT(ov.coherence, 0.8);
    EXPECT_GT(ot.coherence, 0.8);
    EXPECT_GT(ov.brightPx, 10000);
    EXPECT_GT(ot.brightPx, 10000);
#ifndef NDEBUG
    // 261220：Debug（/Od）不优化，耗时量级不同——40 ms 是产线 Release 口径，只在 Release 把关；
    // Debug 只做宽松兜底（防退化成秒级），实测值照常打印
    EXPECT_LT(ms, 400.0) << "per frame, single thread (ms; Debug sanity bound)";
#else
    EXPECT_LT(ms, 40.0) << "per frame, single thread (ms)";
#endif
    std::cout << "[  INFO  ] sandbox frames: V theta=" << ov.thetaDeg << " coh=" << ov.coherence
              << " npx=" << ov.brightPx << "; T theta=" << ot.thetaDeg << " coh=" << ot.coherence
              << " npx=" << ot.brightPx << "; " << ms << " ms/frame" << std::endl;
}
