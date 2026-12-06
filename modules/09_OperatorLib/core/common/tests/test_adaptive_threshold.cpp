/**
 * @file test_adaptive_threshold.cpp
 * @brief 激光分离阈值自适应 —— 主机/设备共用纯函数 + CPU 孪生 单元测试
 *
 * 覆盖（设计 docs/plans/2026-12-01-激光分离阈值自适应-design.md §3）：
 * - 参数默认值/校验/JSON 往返与缺键容错
 * - 定点高斯 atFixedBlurGray：与手算参考一致（含边界钳位、非紧致行距）
 * - 分位整数定义 atPercentileFromHist / atBinIsPercentile（N=0、恰落在 bin 边界、q=0）
 * - 公式 atThresholdRaw：线峰项 / 背景项 / cap / tMin / 背景项优先于 cap（含真机帧算例）
 * - 平滑 atSmooth：首帧、α=1 无状态、跳变直取、指数滑动
 * - CPU 孪生 computeAdaptiveThresholdHost：合成帧（亮背景亮线 / 暗背景暗线）的 T 符合公式；
 *   stride 1 与独立参考（排序分位）逐位一致；stride 2 的 T 与 stride 1 相差 ≤1；EMA 跨帧演进；参数校验
 */

#include <gtest/gtest.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "common/adaptive_threshold.h"

using namespace calib;

namespace {
// 手算参考：5×5 定点高斯（g={19,66,100,66,19}/72900，边界钳位）
int refBlur(const std::vector<uint8_t>& img, int w, int h, int x, int y) {
    static const int g[5] = {19, 66, 100, 66, 19};
    long long sum = 0;
    for (int dy = -2; dy <= 2; ++dy) {
        int yy = y + dy; yy = yy < 0 ? 0 : (yy >= h ? h - 1 : yy);
        for (int dx = -2; dx <= 2; ++dx) {
            int xx = x + dx; xx = xx < 0 ? 0 : (xx >= w ? w - 1 : xx);
            sum += (long long)g[dy + 2] * g[dx + 2] * img[(size_t)yy * w + xx];
        }
    }
    return (int)(sum / 72900);
}
cv::Mat makeFrame(int w, int h, uint8_t bg, const std::vector<cv::Rect>& lines, uint8_t lineVal) {
    cv::Mat m(h, w, CV_8UC1, cv::Scalar(bg));
    for (const auto& r : lines) cv::rectangle(m, r, cv::Scalar(lineVal), -1);
    return m;
}
// 独立参考分位：排序后首个 cum ≥ ceil(q·N) 的灰度（与直方图版定义相同、实现不同）
int percentileRef(const std::vector<uint8_t>& blur, double q) {
    std::vector<uint8_t> v = blur;
    std::sort(v.begin(), v.end());
    const long long N = (long long)v.size();
    const long long target = (long long)std::ceil(q * (double)N);
    long long cum = 0;
    for (long long i = 0; i < N; ++i) {
        ++cum;
        if (cum >= target) return v[(size_t)i];
    }
    return 0;
}
} // namespace

// ============================================================
// 参数
// ============================================================
TEST(AdaptiveThreshold, DefaultsMatchDesign) {
    AdaptiveThresholdParams p;
    EXPECT_TRUE(p.enabled);             // 261202 人工决定：默认开
    EXPECT_FLOAT_EQ(p.k, 0.45f);
    EXPECT_FLOAT_EQ(p.margin, 60.f);
    EXPECT_FLOAT_EQ(p.marginHigh, 35.f);   // 261202 批准：背景上沿项 P85+35
    EXPECT_FLOAT_EQ(p.cap, 200.f);
    EXPECT_FLOAT_EQ(p.tMin, 40.f);
    EXPECT_FLOAT_EQ(p.emaAlpha, 0.25f);
    EXPECT_FLOAT_EQ(p.snapDelta, 40.f);
    EXPECT_EQ(p.stride, 2);             // 261201 大样本定档：2×2 子采样误差 ≤1 级
    EXPECT_NO_THROW(p.validate());
}

TEST(AdaptiveThreshold, ValidateRejectsBadValues) {
    AdaptiveThresholdParams p;
    p.k = 1.2f;      EXPECT_THROW(p.validate(), std::invalid_argument);
    p = {}; p.margin = -1.f;   EXPECT_THROW(p.validate(), std::invalid_argument);
    p = {}; p.marginHigh = 300.f; EXPECT_THROW(p.validate(), std::invalid_argument);
    p = {}; p.cap = 0.f;       EXPECT_THROW(p.validate(), std::invalid_argument);
    p = {}; p.emaAlpha = 1.5f; EXPECT_THROW(p.validate(), std::invalid_argument);
    p = {}; p.stride = 0;      EXPECT_THROW(p.validate(), std::invalid_argument);
    p = {}; p.stride = 9;      EXPECT_THROW(p.validate(), std::invalid_argument);
    p = {}; p.emaAlpha = 1.f; p.stride = 1; EXPECT_NO_THROW(p.validate());   // 边界合法
}

TEST(AdaptiveThreshold, JsonRoundtripAndMissingKeys) {
    AdaptiveThresholdParams p;
    p.enabled = false; p.k = 0.5f; p.margin = 55.f; p.marginHigh = 30.f; p.cap = 190.f; p.tMin = 35.f;
    p.emaAlpha = 1.f; p.snapDelta = 30.f; p.stride = 4;
    auto restored = AdaptiveThresholdParams::fromJson(p.toJson());
    EXPECT_FALSE(restored.enabled);
    EXPECT_FLOAT_EQ(restored.k, 0.5f);
    EXPECT_FLOAT_EQ(restored.margin, 55.f);
    EXPECT_FLOAT_EQ(restored.marginHigh, 30.f);
    EXPECT_FLOAT_EQ(restored.cap, 190.f);
    EXPECT_FLOAT_EQ(restored.tMin, 35.f);
    EXPECT_FLOAT_EQ(restored.emaAlpha, 1.f);
    EXPECT_FLOAT_EQ(restored.snapDelta, 30.f);
    EXPECT_EQ(restored.stride, 4);
    // 缺键＝默认（旧 config 容错）：261202 起默认开
    auto d = AdaptiveThresholdParams::fromJson(nlohmann::json{{"threshold", 150}});
    EXPECT_TRUE(d.enabled);
    EXPECT_EQ(d.stride, 2);
    EXPECT_FLOAT_EQ(d.marginHigh, 35.f);
    // 部分键
    auto part = AdaptiveThresholdParams::fromJson(nlohmann::json{{"adaptiveThreshold", false}, {"adaptiveK", 0.4}});
    EXPECT_FALSE(part.enabled);
    EXPECT_FLOAT_EQ(part.k, 0.4f);
    EXPECT_FLOAT_EQ(part.margin, 60.f);
    // 非法值经 fromJson 也抛
    EXPECT_THROW(AdaptiveThresholdParams::fromJson(nlohmann::json{{"adaptiveStride", 16}}), std::invalid_argument);
}

// ============================================================
// 定点高斯
// ============================================================
TEST(AdaptiveThreshold, FixedBlurMatchesReferenceInclBorder) {
    const int w = 37, h = 23;
    std::vector<uint8_t> img((size_t)w * h);
    uint32_t s = 12345u;
    for (auto& v : img) { s = s * 1664525u + 1013904223u; v = (uint8_t)(s >> 24); }
    for (int y : {0, 1, 2, 3, h / 2, h - 3, h - 2, h - 1})
        for (int x : {0, 1, 2, 3, w / 2, w - 3, w - 2, w - 1})
            EXPECT_EQ(atFixedBlurGray(img.data(), w, h, w, x, y), refBlur(img, w, h, x, y))
                << "x=" << x << " y=" << y;
    // 非紧致行距：step > w 也能正确寻址
    const int step = w + 3;
    std::vector<uint8_t> padded((size_t)step * h, 77);
    for (int y = 0; y < h; ++y)
        std::copy(img.begin() + (size_t)y * w, img.begin() + (size_t)(y + 1) * w, padded.begin() + (size_t)y * step);
    for (int y : {0, 5, h - 1}) for (int x : {0, 9, w - 1})
        EXPECT_EQ(atFixedBlurGray(padded.data(), w, h, step, x, y), refBlur(img, w, h, x, y));
    // 恒定图恒等：背景 88 → 88
    std::vector<uint8_t> flat((size_t)w * h, 88);
    EXPECT_EQ(atFixedBlurGray(flat.data(), w, h, w, 0, 0), 88);
}

// ============================================================
// 分位（整数定义）
// ============================================================
TEST(AdaptiveThreshold, PercentileIntegerDefinition) {
    unsigned hist[256] = {0};
    EXPECT_EQ(atPercentileFromHist(hist, 1, 2), 0);      // N=0 → 0
    hist[10] = 3; hist[20] = 5; hist[30] = 2;            // N=10：cum 10→3, 20→8, 30→10
    EXPECT_EQ(atPercentileFromHist(hist, 1, 2), 20);     // ceil(5)=5 → 首个 cum≥5 = bin 20
    EXPECT_EQ(atPercentileFromHist(hist, 999, 1000), 30);// ceil(9.99)=10 → bin 30
    EXPECT_EQ(atPercentileFromHist(hist, 3, 10), 10);    // target 3 → bin 10 的 cum 恰 =3 → 命中
    EXPECT_EQ(atPercentileFromHist(hist, 31, 100), 20);  // target 4 → bin 20
    EXPECT_EQ(atPercentileFromHist(hist, 0, 1), 0);      // q=0 → target 0 → bin 0（空 bin 也算）
    // atBinIsPercentile：恰一 bin 命中
    EXPECT_TRUE(atBinIsPercentile(3, 8, 10, 1, 2));      // bin 20
    EXPECT_FALSE(atBinIsPercentile(0, 3, 10, 1, 2));     // bin 10：cum 3 < 5
    EXPECT_FALSE(atBinIsPercentile(8, 10, 10, 1, 2));    // bin 30：prev 8 已 ≥5 → 不是首个
}

// ============================================================
// 公式
// ============================================================
TEST(AdaptiveThreshold, FormulaOnRealFrameStatistics) {
    AdaptiveThresholdParams p;   // k .45 m 60 mHigh 35 cap 200 tMin 40
    // 真机帧统计量（P50, P85, P99.9）：
    //   石膏 L (88,118,255) / R (94,133,255)：背景上沿项胜 → 153 / 168（旧 P50 项给 148/154，右图偏低的根因）
    EXPECT_FLOAT_EQ(atThresholdRaw(88, 118, 255, p), 153.f);
    EXPECT_FLOAT_EQ(atThresholdRaw(94, 133, 255, p), 168.f);
    //   10-06 亮而不均匀 L (85,145,255) / R (101,180,255)：旧规则 145/161 偏低 40~60 级 → 180 / 215
    EXPECT_FLOAT_EQ(atThresholdRaw(85, 145, 255, p), 180.f);
    EXPECT_FLOAT_EQ(atThresholdRaw(101, 180, 255, p), 215.f);
    //   标定帧（暗背景，线峰项胜，与旧规则逐位同）：近站 T L (7,19,242) / R (5,14,210)；远站 V L (3,10,181) / R (2,9,142)
    EXPECT_FLOAT_EQ(atThresholdRaw(7, 19, 242, p), 108.9f);
    EXPECT_FLOAT_EQ(atThresholdRaw(5, 14, 210, p), 94.5f);
    EXPECT_FLOAT_EQ(atThresholdRaw(3, 10, 181, p), 81.45f);
    EXPECT_FLOAT_EQ(atThresholdRaw(2, 9, 142, p), 63.9f);
    //   C 管远站右 (1,3,168)：75.6（线峰项）
    EXPECT_FLOAT_EQ(atThresholdRaw(1, 3, 168, p), 75.6f);
    // P50 项仍是下限：均匀背景（P85≈P50）时 P50+60 胜
    EXPECT_FLOAT_EQ(atThresholdRaw(20, 21, 120, p), 80.f);
}

TEST(AdaptiveThreshold, FormulaCapTminAndBackgroundPriority) {
    AdaptiveThresholdParams p;
    EXPECT_FLOAT_EQ(atThresholdRaw(0, 0, 255, p), 114.75f);     // 线峰项 0.45·255，背景项 max(60,35)，tMin 40
    p.k = 0.9f;  p.margin = 10.f; p.marginHigh = 10.f;
    EXPECT_FLOAT_EQ(atThresholdRaw(0, 0, 255, p), 200.f);        // 229.5 → cap 200
    p.cap = 150.f;
    EXPECT_FLOAT_EQ(atThresholdRaw(120, 125, 255, p), 150.f);    // min(229.5,150)=150 ≥ max(130,135)
    EXPECT_FLOAT_EQ(atThresholdRaw(0, 0, 255, p), 150.f);
    p.margin = 100.f;
    EXPECT_FLOAT_EQ(atThresholdRaw(120, 125, 255, p), 220.f);    // 背景项 220 > cap 150 → 背景项优先
    p.margin = 0.f; p.marginHigh = 100.f;
    EXPECT_FLOAT_EQ(atThresholdRaw(120, 125, 255, p), 225.f);    // 上沿项胜（125+100）
    p = {};
    EXPECT_FLOAT_EQ(atThresholdRaw(0, 0, 0, p), 60.f);           // 全零：max(0+60, 0+35)=60 > tMin
    p.margin = 0.f;
    EXPECT_FLOAT_EQ(atThresholdRaw(0, 0, 0, p), 40.f);           // max(0, 35)=35 → tMin 兜底
    EXPECT_EQ(atRound(63.5f), 64);
    EXPECT_EQ(atRound(63.49f), 63);
    EXPECT_EQ(atRound(0.f), 0);
}

// ============================================================
// 平滑
// ============================================================
TEST(AdaptiveThreshold, SmoothRules) {
    AdaptiveThresholdParams p;                      // α .25 snap 40
    EXPECT_FLOAT_EQ(atSmooth(95.f, -1.f, p), 95.f);         // 首帧
    EXPECT_FLOAT_EQ(atSmooth(95.f, 90.f, p), 91.25f);        // 0.75·90 + 0.25·95
    EXPECT_FLOAT_EQ(atSmooth(150.f, 90.f, p), 150.f);        // 跳变 ≥40 → 直取
    EXPECT_FLOAT_EQ(atSmooth(50.f, 90.f, p), 50.f);          // 反向跳变（差 40）
    EXPECT_FLOAT_EQ(atSmooth(129.9f, 90.f, p), 99.975f);     // 差 39.9 < 40 → 平滑
    p.emaAlpha = 1.f;
    EXPECT_FLOAT_EQ(atSmooth(95.f, 90.f, p), 95.f);          // α=1 无状态
}

// ============================================================
// CPU 孪生
// ============================================================
TEST(AdaptiveThreshold, HostBrightBackgroundBrightLines) {
    // 背景 88 + 两条宽 5 亮线 255 + 圆点：亮背景 → T 由背景项决定（88+60=148，固定 150 会切掉暗段）
    cv::Mat f = makeFrame(400, 300, 88, {{100, 20, 5, 260}, {300, 20, 5, 260}}, 255);
    cv::circle(f, cv::Point(200, 150), 17, cv::Scalar(255), -1);
    AdaptiveThresholdParams p; p.enabled = true;
    AdaptiveThresholdState st;
    const auto s = computeAdaptiveThresholdHost(f.ptr<uint8_t>(), f.cols, f.rows, (int)f.step, p, st);
    EXPECT_EQ(s.samples, 30000u);
    EXPECT_EQ(s.p50, 88);
    EXPECT_EQ(s.p85, 88);              // 背景均匀：上沿项 123 < 中位项 148 → T 仍由 P50 项定
    EXPECT_GE(s.p999, 200);
    EXPECT_FLOAT_EQ(s.tRaw, atThresholdRaw(s.p50, s.p85, s.p999, p));
    EXPECT_FLOAT_EQ(s.tRaw, 148.f);
    EXPECT_EQ(s.threshold, (int)(s.tRaw + 0.5f));
    EXPECT_FLOAT_EQ(st.ema, s.tRaw);
}

TEST(AdaptiveThreshold, HostBrightNonUniformBackgroundUsesUpperTail) {
    // 261202 批准的 P85 项：背景从 40 线性渐变到 140（中位 90），旧规则 P50+60=150 会被亮半边背景淹没；
    // 新规则 P85+35 ≈ 125+35=160 > 150 → T 由上沿项决定
    const int w = 400, h = 300;
    cv::Mat f(h, w, CV_8UC1);
    for (int x = 0; x < w; ++x) f.col(x).setTo(cv::Scalar(40 + 100 * x / (w - 1)));
    AdaptiveThresholdParams p; p.enabled = true;
    AdaptiveThresholdState st;
    const auto s = computeAdaptiveThresholdHost(f.ptr<uint8_t>(), f.cols, f.rows, (int)f.step, p, st);
    EXPECT_GE(s.p50, 85); EXPECT_LE(s.p50, 95);
    EXPECT_GE(s.p85, 120); EXPECT_LE(s.p85, 130);
    EXPECT_FLOAT_EQ(s.tRaw, (float)s.p85 + 35.f);   // 上沿项胜出
    EXPECT_GT(s.tRaw, 150.f);
    // 旧规则（marginHigh=0）会停在 P50+60
    p.marginHigh = 0.f; AdaptiveThresholdState st2;
    const auto s0 = computeAdaptiveThresholdHost(f.ptr<uint8_t>(), f.cols, f.rows, (int)f.step, p, st2);
    EXPECT_FLOAT_EQ(s0.tRaw, (float)s0.p50 + 60.f);
}

TEST(AdaptiveThreshold, HostDimLinesOnDarkBackground) {
    // 背景 4，线峰 120（暗线）：T 由背景项 4+60=64 决定（0.45·111=49.95 更小），远低于固定 150
    cv::Mat f = makeFrame(400, 300, 4, {{100, 20, 5, 260}, {300, 20, 5, 260}}, 120);
    AdaptiveThresholdParams p; p.enabled = true;
    AdaptiveThresholdState st;
    const auto s = computeAdaptiveThresholdHost(f.ptr<uint8_t>(), f.cols, f.rows, (int)f.step, p, st);
    EXPECT_EQ(s.p50, 4);
    EXPECT_EQ(s.p999, 111);          // 奇数列采样：窗含 1 列背景 → (19·4+251·120)/270
    EXPECT_EQ(s.threshold, 64);
}

TEST(AdaptiveThreshold, HostStride1MatchesIndependentReference) {
    // stride 1：与「参考高斯 → 排序分位 → 公式」逐位一致
    const int w = 160, h = 120;
    std::vector<uint8_t> img((size_t)w * h, 30);
    for (int x = 20; x < 25; ++x) for (int y = 0; y < h; ++y) img[(size_t)y * w + x] = 200;
    for (int x = 100; x < 104; ++x) for (int y = 0; y < h; ++y) img[(size_t)y * w + x] = 140;
    AdaptiveThresholdParams p; p.enabled = true; p.stride = 1;
    AdaptiveThresholdState st;
    const auto s = computeAdaptiveThresholdHost(img.data(), w, h, w, p, st);
    EXPECT_EQ(s.samples, (unsigned)(w * h));
    std::vector<uint8_t> blur((size_t)w * h);
    for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x)
        blur[(size_t)y * w + x] = (uint8_t)refBlur(img, w, h, x, y);
    const int r50 = percentileRef(blur, 0.5), r85 = percentileRef(blur, 0.85), r999 = percentileRef(blur, 0.999);
    EXPECT_EQ(s.p50, r50);
    EXPECT_EQ(s.p85, r85);
    EXPECT_EQ(s.p999, r999);
    EXPECT_FLOAT_EQ(s.tRaw, atThresholdRaw(r50, r85, r999, p));
    EXPECT_EQ(s.threshold, atRound(s.tRaw));
}

TEST(AdaptiveThreshold, HostStride2ThresholdWithinOneLevel) {
    // stride 2（默认）与 stride 1：T 相差 ≤1（细硬边线的 P99.9 对采样相位敏感是真实现象，
    // 真机 758 图实测 T 偏差 ≤1，见设计 §3.6；此处背景项决定 T，与相位无关）
    const int w = 400, h = 300;
    cv::Mat f = makeFrame(w, h, 4, {{100, 20, 5, 260}, {120, 20, 5, 260}, {300, 20, 5, 260}}, 120);
    AdaptiveThresholdParams p; p.enabled = true;
    AdaptiveThresholdState st;
    p.stride = 1; const auto s1 = computeAdaptiveThresholdHost(f.ptr<uint8_t>(), f.cols, f.rows, (int)f.step, p, st);
    p.stride = 2; const auto s2 = computeAdaptiveThresholdHost(f.ptr<uint8_t>(), f.cols, f.rows, (int)f.step, p, st);
    EXPECT_EQ(s1.samples, (unsigned)(w * h));
    EXPECT_EQ(s2.samples, 30000u);
    EXPECT_LE(std::abs(s2.threshold - s1.threshold), 1);
    EXPECT_LE(std::abs(s2.p50 - s1.p50), 1);
}

TEST(AdaptiveThreshold, HostEmaEvolves) {
    cv::Mat a = makeFrame(64, 64, 4, {{10, 0, 5, 64}}, 120);      // T_raw=64
    cv::Mat b = makeFrame(64, 64, 4, {{10, 0, 5, 64}}, 200);      // 线更亮 → T_raw 更高，差 <40 → 平滑
    AdaptiveThresholdParams p; p.enabled = true;
    AdaptiveThresholdState st;
    const auto s1 = computeAdaptiveThresholdHost(a.ptr<uint8_t>(), a.cols, a.rows, (int)a.step, p, st);
    EXPECT_FLOAT_EQ(s1.tSmoothed, s1.tRaw);
    EXPECT_FLOAT_EQ(st.ema, s1.tRaw);
    const auto s2 = computeAdaptiveThresholdHost(b.ptr<uint8_t>(), b.cols, b.rows, (int)b.step, p, st);
    EXPECT_GT(s2.tRaw, s1.tRaw);
    EXPECT_LT(std::abs(s2.tRaw - s1.tRaw), 40.f);                 // 未触发跳变
    EXPECT_FLOAT_EQ(s2.tSmoothed, 0.75f * s1.tRaw + 0.25f * s2.tRaw);
    EXPECT_FLOAT_EQ(st.ema, s2.tSmoothed);
    EXPECT_EQ(s2.threshold, (int)(s2.tSmoothed + 0.5f));
    // α=1：无状态
    p.emaAlpha = 1.f; AdaptiveThresholdState st2;
    const auto t1 = computeAdaptiveThresholdHost(a.ptr<uint8_t>(), a.cols, a.rows, (int)a.step, p, st2);
    const auto t2 = computeAdaptiveThresholdHost(b.ptr<uint8_t>(), b.cols, b.rows, (int)b.step, p, st2);
    EXPECT_FLOAT_EQ(t1.tSmoothed, t1.tRaw);
    EXPECT_FLOAT_EQ(t2.tSmoothed, t2.tRaw);
}

TEST(AdaptiveThreshold, HostRejectsBadArgs) {
    AdaptiveThresholdParams p; p.enabled = true;
    AdaptiveThresholdState st;
    uint8_t buf[64] = {0};
    EXPECT_THROW(computeAdaptiveThresholdHost(nullptr, 4, 4, 4, p, st), std::invalid_argument);
    EXPECT_THROW(computeAdaptiveThresholdHost(buf, 0, 4, 4, p, st), std::invalid_argument);
    EXPECT_THROW(computeAdaptiveThresholdHost(buf, 4, 4, 3, p, st), std::invalid_argument);   // step < w
}

// 261202 边界帧与收尾钳位
TEST(AdaptiveThreshold, HostEdgeFramesAllZeroAndSaturated) {
    const int w = 160, h = 120;
    std::vector<uint8_t> zero((size_t)w * h, 0), sat((size_t)w * h, 255);
    AdaptiveThresholdParams p; p.enabled = true;
    AdaptiveThresholdState st;
    const auto z = computeAdaptiveThresholdHost(zero.data(), w, h, w, p, st);   // 全零：P50=P85=P99.9=0 → max(60,35)=60
    EXPECT_EQ(z.p50, 0); EXPECT_EQ(z.p85, 0); EXPECT_EQ(z.p999, 0);
    EXPECT_FLOAT_EQ(z.tRaw, 60.f);
    EXPECT_EQ(z.threshold, 60);
    const auto s = computeAdaptiveThresholdHost(sat.data(), w, h, w, p, st);    // 全饱和：背景项 315 > 255 → 钳 255（无前景）
    EXPECT_EQ(s.p50, 255); EXPECT_EQ(s.p85, 255);
    EXPECT_FLOAT_EQ(s.tRaw, 315.f);                 // 背景项优先，可超 cap 与 255
    EXPECT_EQ(s.threshold, 255);                    // 最终阈值钳到灰度范围
    EXPECT_EQ(atFinalThreshold(315.f), 255);
    EXPECT_EQ(atFinalThreshold(149.5f), 150);
    EXPECT_EQ(atFinalThreshold(0.f), 0);
}

// P85 跨子采样步长一致性（stride 1 vs 2 vs 4）：渐变背景＋两条线，分位差 ≤1
TEST(AdaptiveThreshold, HostP85ConsistentAcrossStrides) {
    const int w = 400, h = 300;
    cv::Mat f(h, w, CV_8UC1);
    for (int x = 0; x < w; ++x) f.col(x).setTo(cv::Scalar(40 + 140 * x / (w - 1)));
    cv::rectangle(f, cv::Rect(100, 20, 5, 260), cv::Scalar(255), -1);
    cv::rectangle(f, cv::Rect(300, 20, 5, 260), cv::Scalar(255), -1);
    AdaptiveThresholdParams p; p.enabled = true;
    int p85[3] = {-1, -1, -1}, T[3] = {-1, -1, -1}, i = 0;
    for (int stride : {1, 2, 4}) {
        p.stride = stride; AdaptiveThresholdState st;
        const auto s = computeAdaptiveThresholdHost(f.ptr<uint8_t>(), f.cols, f.rows, (int)f.step, p, st);
        p85[i] = s.p85; T[i] = s.threshold; ++i;
    }
    for (int k = 1; k < 3; ++k) {
        EXPECT_LE(std::abs(p85[k] - p85[0]), 1) << "stride " << (1 << k);
        EXPECT_LE(std::abs(T[k] - T[0]), 1) << "stride " << (1 << k);
    }
    EXPECT_GE(T[0], 196); EXPECT_LE(T[0], 198);      // 线占 2.2% 像素 → 背景 85% 分位≈162 → 上沿项 162+35=197（±1）
}

// ============================================================
// 261206 分块局部阈值（设计 docs/plans/2026-12-06-分块局部阈值-design.md §3、§4）
// ============================================================
TEST(AdaptiveThreshold, TileParamsDefaultOffAndJsonRoundtrip) {
    AdaptiveThresholdParams p;
    EXPECT_EQ(p.gridX, 1);
    EXPECT_EQ(p.gridY, 1);
    EXPECT_FLOAT_EQ(p.marginCref, 0.f);
    EXPECT_FALSE(atIsTiled(p));
    EXPECT_NO_THROW(p.validate());
    EXPECT_EQ(p.toJson().at("adaptiveGridX"), 1);
    EXPECT_EQ(p.toJson().at("adaptiveGridY"), 1);
    EXPECT_FLOAT_EQ(p.toJson().at("adaptiveMarginCref").get<float>(), 0.f);
    p.gridX = 6; p.gridY = 5; p.marginCref = 150.f;
    const auto r = AdaptiveThresholdParams::fromJson(p.toJson());
    EXPECT_EQ(r.gridX, 6);
    EXPECT_EQ(r.gridY, 5);
    EXPECT_FLOAT_EQ(r.marginCref, 150.f);
    EXPECT_TRUE(atIsTiled(r));
    // 缺键＝默认（关闭）：旧 config 容错
    const auto d = AdaptiveThresholdParams::fromJson(nlohmann::json{{"adaptiveK", 0.5}});
    EXPECT_EQ(d.gridX, 1); EXPECT_EQ(d.gridY, 1); EXPECT_FLOAT_EQ(d.marginCref, 0.f);
}

TEST(AdaptiveThreshold, TileParamsValidateRejectsBadValues) {
    AdaptiveThresholdParams p;
    p.gridX = 0;    EXPECT_THROW(p.validate(), std::invalid_argument);
    p = {}; p.gridY = 65;     EXPECT_THROW(p.validate(), std::invalid_argument);
    p = {}; p.gridX = 17; p.gridY = 17; EXPECT_THROW(p.validate(), std::invalid_argument);   // 289 > 256
    p = {}; p.gridX = 16; p.gridY = 16; EXPECT_NO_THROW(p.validate());                      // 256：边界合法
    p = {}; p.marginCref = -1.f;   EXPECT_NO_THROW(p.validate());                           // ≤0＝不缩放
    p = {}; p.marginCref = 0.5f;   EXPECT_THROW(p.validate(), std::invalid_argument);        // (0,1) 无意义
    p = {}; p.marginCref = 1001.f; EXPECT_THROW(p.validate(), std::invalid_argument);
    p = {}; p.marginCref = std::nanf(""); EXPECT_THROW(p.validate(), std::invalid_argument);
    EXPECT_THROW(AdaptiveThresholdParams::fromJson(nlohmann::json{{"adaptiveGridX", -3}}), std::invalid_argument);
    EXPECT_THROW(AdaptiveThresholdParams::fromJson(nlohmann::json{{"adaptiveMarginCref", 0.5}}), std::invalid_argument);
}

TEST(AdaptiveThreshold, TileSpanMatchesPrototypeRule) {
    int per = 0, n = 0;
    atTileSpan(844, 6, per, n);  EXPECT_EQ(per, 144); EXPECT_EQ(n, 6);    // 1688 宽 stride 2：块界 0,144,…,720,844
    atTileSpan(700, 5, per, n);  EXPECT_EQ(per, 144); EXPECT_EQ(n, 5);
    atTileSpan(844, 8, per, n);  EXPECT_EQ(per, 112); EXPECT_EQ(n, 8);
    atTileSpan(844, 64, per, n); EXPECT_EQ(per, 16);  EXPECT_EQ(n, 52);
    atTileSpan(100, 6, per, n);  EXPECT_EQ(per, 16);  EXPECT_EQ(n, 6);     // 末块 20 个样本
    atTileSpan(8, 6, per, n);    EXPECT_EQ(n, 1);                         // 样本不足：单块
    atTileSpan(844, 1, per, n);  EXPECT_EQ(n, 1);
    atTileSpan(16, 4, per, n);   EXPECT_EQ(n, 1);
    // 规则：整块对齐 16；末块吸收余数且不少于 16（样本不足 16 时＝全部）；提前收尾时再加一块凑不满 16
    for (int nS : {17, 31, 32, 47, 100, 319, 320, 700, 844, 2048})
        for (int g : {1, 2, 3, 6, 8, 16, 64}) {
            atTileSpan(nS, g, per, n);
            EXPECT_LE(n, g) << "nS=" << nS << " g=" << g;
            for (int t = 1; t < n; ++t) EXPECT_EQ(t * per % kAtTileAlign, 0) << "nS=" << nS << " g=" << g;
            EXPECT_GE(nS - (n - 1) * per, nS < kAtTileAlign ? nS : kAtTileAlign) << "nS=" << nS << " g=" << g;
            if (n < g) EXPECT_LT(nS - (n - 1) * per - per, kAtTileAlign) << "nS=" << nS << " g=" << g;
        }
}

TEST(AdaptiveThreshold, MarginWeightAndTileFormula) {
    EXPECT_EQ(atMarginWeightQ8(11, 181, 150), 256);     // (181−11)·256/150 = 290 → 钳 256
    EXPECT_EQ(atMarginWeightQ8(12, 146, 150), 228);     // 134·256/150 = 228.69 → 228
    EXPECT_EQ(atMarginWeightQ8(1, 44, 150), 73);        // 43·256/150 = 73.4 → 73
    EXPECT_EQ(atMarginWeightQ8(5, 3, 150), 0);          // 负对比度 → 0
    EXPECT_EQ(atMarginWeightQ8(1, 44, 0), 256);         // cref ≤ 0 → 不缩放
    AdaptiveThresholdParams p;                          // k .45 m 60 mHigh 35 cap 200 tMin 40
    EXPECT_EQ(atCrefInt(p), 0);
    EXPECT_EQ(atTileThresholdQ(88, 118, 255, p, 0), 153 * 16);                 // 不缩放：＝现役公式
    EXPECT_EQ(atTileThresholdQ(7, 19, 242, p, 0), (int)(0.45f * 242.f * 16.f + 0.5f));
    EXPECT_EQ(atTileThresholdQ(0, 0, 0, p, 0), 60 * 16);
    EXPECT_EQ(atTileThresholdQ(0, 0, 255, p, 150), (int)(0.45f * 255.f * 16.f + 0.5f));   // 亮块：w=256，同现役
    EXPECT_EQ(atTileThresholdQ(2, 3, 44, p, 150), 40 * 16);                    // 暗块：落到下限 tMin
    EXPECT_EQ(atTileThresholdQ(12, 21, 146, p, 150), (int)(0.45f * 146.f * 16.f + 0.5f));  // w8=228：背景项 12+53=65、21+31=52 均低于线峰 65.7
    p.marginCref = 149.6f;
    EXPECT_EQ(atCrefInt(p), 150);
}

TEST(AdaptiveThreshold, TileInterpMatchesBruteForce) {
    // 参考定义：块心 c(t)（半像素单位）；j＝最大的满足 c(j) ≤ 2x 的块号；2x < c(0) → 钳到块 0
    for (int nS : {40, 100, 160, 321, 700, 844})
        for (int g : {2, 3, 5, 6})
            for (int stride : {1, 2, 4}) {
                int per = 0, n = 0;
                atTileSpan(nS, g, per, n);
                auto c2 = [&](int t) { return atTileCenter2(t, per, n, nS, stride); };
                const int npix = nS * stride + stride / 2;
                for (int x = 0; x < npix; ++x) {
                    int L = 0, R = 0, w8 = 0;
                    atAxisInterp(x, stride, per, n, nS, L, R, w8);
                    int j = 0;
                    for (int t = 0; t < n; ++t) if (c2(t) <= 2 * x) j = t;
                    const bool before = 2 * x < c2(0);
                    const int eL = before ? 0 : j;
                    const int eR = before ? 0 : (j + 1 < n ? j + 1 : n - 1);
                    ASSERT_EQ(L, eL) << "nS=" << nS << " g=" << g << " s=" << stride << " x=" << x;
                    ASSERT_EQ(R, eR) << "nS=" << nS << " g=" << g << " s=" << stride << " x=" << x;
                    const int ew = (eR == eL) ? 0 : (2 * x - c2(eL)) * 256 / (c2(eR) - c2(eL));
                    ASSERT_EQ(w8, ew) << "nS=" << nS << " g=" << g << " s=" << stride << " x=" << x;
                    EXPECT_GE(w8, 0);
                    EXPECT_LE(w8, 255);
                }
            }
}

TEST(AdaptiveThreshold, TileFieldSampleIsBilinearAndClamped) {
    const int nSx = 844, nSy = 700, stride = 2, perX = 144, nX = 6, perY = 144, nY = 5;
    // 常量场：处处等于该值
    std::vector<int> flat((size_t)nX * nY, 100 * 16);
    for (int y : {0, 1, 300, 1399}) for (int x : {0, 1, 900, 1687})
        EXPECT_EQ(atTileFieldSample(flat.data(), perX, nX, nSx, perY, nY, nSy, stride, x, y), 100);
    // 棋盘：块心处＝本块值（块心落在整数像素上，stride=2 时恒成立）
    std::vector<int> Tq((size_t)nX * nY);
    for (int t = 0; t < nX * nY; ++t) Tq[t] = (t % 2 ? 160 : 100) * 16;
    for (int ty = 0; ty < nY; ++ty)
        for (int tx = 0; tx < nX; ++tx) {
            const int cx = atTileCenter2(tx, perX, nX, nSx, stride) / 2;
            const int cy = atTileCenter2(ty, perY, nY, nSy, stride) / 2;
            EXPECT_EQ(atTileFieldSample(Tq.data(), perX, nX, nSx, perY, nY, nSy, stride, cx, cy), Tq[ty * nX + tx] / 16);
        }
    // 值域：夹在两值之间（棋盘最小 100、最大 160）
    for (int x = 0; x < 1688; x += 7) for (int y = 0; y < 1399; y += 11) {
        const int v = atTileFieldSample(Tq.data(), perX, nX, nSx, perY, nY, nSy, stride, x, y);
        EXPECT_GE(v, 100); EXPECT_LE(v, 160);
    }
}

TEST(AdaptiveThreshold, HostFieldUniformImageAllTilesEqual) {
    const int w = 400, h = 300;                       // stride 2 → 200×150 样本；请求 6×5 → 实际 6×5（每块 32 个样本，列向末块 40 个）
    std::vector<uint8_t> img((size_t)w * h, 88);
    AdaptiveThresholdParams p; p.gridX = 6; p.gridY = 5;
    AdaptiveThresholdState st;
    std::vector<int> field((size_t)w * h, -1);
    const auto t = computeAdaptiveThresholdFieldHost(img.data(), w, h, w, p, st, field.data());
    ASSERT_EQ(t.nX, 6); ASSERT_EQ(t.nY, 5);
    ASSERT_EQ(t.Tq.size(), 30u); ASSERT_EQ(st.emaTiles.size(), 30u);
    for (int v : t.Tq) EXPECT_EQ(v, 148 * 16);        // 均匀背景：P50+60
    for (float e : st.emaTiles) EXPECT_FLOAT_EQ(e, 148.f);
    for (int v : field) EXPECT_EQ(v, 148);
}

TEST(AdaptiveThreshold, HostFieldGradientFollowsTilesAndCrefLowersDimTiles) {
    // 左半：暗背景 4＋一条暗线 90；右半：亮背景 150＋一条亮线 255。2×2 分块（块界在 x≈192、y≈160，与明暗分界 x=200 接近）
    const int w = 400, h = 300;
    cv::Mat f = makeFrame(w, h, 4, {{60, 20, 5, 260}}, 90);
    f.colRange(200, 400).setTo(cv::Scalar(150));
    cv::rectangle(f, cv::Rect(300, 20, 5, 260), cv::Scalar(255), -1);
    std::vector<int> field((size_t)w * h);
    AdaptiveThresholdParams p; p.gridX = 2; p.gridY = 2;                 // cref=0：不缩放
    AdaptiveThresholdState st;
    const auto t0 = computeAdaptiveThresholdFieldHost(f.ptr<uint8_t>(), w, h, (int)f.step, p, st, field.data());
    ASSERT_EQ(t0.nX, 2); ASSERT_EQ(t0.nY, 2);
    for (int ty = 0; ty < 2; ++ty) {
        EXPECT_EQ(t0.Tq[ty * 2 + 0], 64 * 16) << "ty=" << ty;           // 左：背景项 4+60
        EXPECT_EQ(t0.Tq[ty * 2 + 1], 210 * 16) << "ty=" << ty;          // 右：背景项 150+60
    }
    p.marginCref = 150.f;                                                 // 余量随对比度缩放
    AdaptiveThresholdState st2;
    const auto t1 = computeAdaptiveThresholdFieldHost(f.ptr<uint8_t>(), w, h, (int)f.step, p, st2, field.data());
    const int crefI = atCrefInt(p);
    for (int i = 0; i < t1.nX * t1.nY; ++i)
        EXPECT_EQ(t1.Tq[i], atTileThresholdQ(t1.p50[i], t1.p85[i], t1.p999[i], p, crefI)) << "tile=" << i;
    for (int ty = 0; ty < 2; ++ty) {
        EXPECT_LE(t1.Tq[ty * 2 + 0], 45 * 16);                            // 左块：阈值落到下限 40 附近
        EXPECT_LT(t1.Tq[ty * 2 + 0], 64 * 16);
        EXPECT_GE(t1.Tq[ty * 2 + 1], 185 * 16);                           // 右块：仍高于亮背景 150
        EXPECT_LE(t1.Tq[ty * 2 + 1], 210 * 16);
    }
}

TEST(AdaptiveThreshold, HostFieldTileEmaEvolvesPerTile) {
    const int w = 128, h = 128;
    cv::Mat a = makeFrame(w, h, 4, {{20, 0, 5, h}}, 120);
    cv::Mat b = makeFrame(w, h, 4, {{20, 0, 5, h}, {90, 0, 5, h}}, 200);
    AdaptiveThresholdParams p; p.gridX = 2; p.gridY = 2; p.marginCref = 150.f;    // α=0.25
    AdaptiveThresholdState st;
    std::vector<int> field((size_t)w * h);
    const auto t1 = computeAdaptiveThresholdFieldHost(a.ptr<uint8_t>(), w, h, (int)a.step, p, st, field.data());
    const auto t2 = computeAdaptiveThresholdFieldHost(b.ptr<uint8_t>(), w, h, (int)b.step, p, st, field.data());
    const int crefI = atCrefInt(p);
    for (int i = 0; i < t1.nX * t1.nY; ++i) {
        const int q1 = atTileThresholdQ(t1.p50[i], t1.p85[i], t1.p999[i], p, crefI);
        const int q2 = atTileThresholdQ(t2.p50[i], t2.p85[i], t2.p999[i], p, crefI);
        EXPECT_EQ(t1.Tq[i], q1) << "tile=" << i;                          // 首帧直取
        const float sm1 = atSmooth(q1 / 16.f, -1.f, p);
        EXPECT_FLOAT_EQ(st.emaTiles[i], atSmooth(q2 / 16.f, sm1, p)) << "tile=" << i;
        EXPECT_EQ(t2.Tq[i], atQuantize16(st.emaTiles[i])) << "tile=" << i;
    }
}

TEST(AdaptiveThreshold, HostFieldEqualsPerPixelFunction) {
    const int w = 161, h = 121;                                            // 奇数尺寸
    std::vector<uint8_t> img((size_t)w * h);
    uint32_t s = 777u;
    for (auto& v : img) { s = s * 1664525u + 1013904223u; v = (uint8_t)(s >> 24); }
    AdaptiveThresholdParams p; p.gridX = 3; p.gridY = 2; p.marginCref = 150.f;
    AdaptiveThresholdState st;
    std::vector<int> field((size_t)w * h, -1);
    const auto t = computeAdaptiveThresholdFieldHost(img.data(), w, h, w, p, st, field.data());
    int perX = 0, nX = 0, perY = 0, nY = 0;
    const int nSx = atSampleCount(w, p.stride), nSy = atSampleCount(h, p.stride);
    atTileSpan(nSx, p.gridX, perX, nX);
    atTileSpan(nSy, p.gridY, perY, nY);
    ASSERT_EQ(nX, t.nX); ASSERT_EQ(nY, t.nY);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            int v = atTileFieldSample(t.Tq.data(), perX, nX, nSx, perY, nY, nSy, p.stride, x, y);
            if (v > 255) v = 255;
            EXPECT_EQ(field[(size_t)y * w + x], v) << "x=" << x << " y=" << y;
        }
}

TEST(AdaptiveThreshold, HostFieldRejectsBadArgs) {
    AdaptiveThresholdParams p; p.gridX = 2; p.gridY = 2;
    AdaptiveThresholdState st;
    uint8_t buf[64] = {0};
    int field[64] = {0};
    EXPECT_THROW(computeAdaptiveThresholdFieldHost(nullptr, 4, 4, 4, p, st, field), std::invalid_argument);
    EXPECT_THROW(computeAdaptiveThresholdFieldHost(buf, 4, 4, 4, p, st, nullptr), std::invalid_argument);
    EXPECT_THROW(computeAdaptiveThresholdFieldHost(buf, 0, 4, 4, p, st, field), std::invalid_argument);
    EXPECT_THROW(computeAdaptiveThresholdFieldHost(buf, 4, 4, 3, p, st, field), std::invalid_argument);
    p.stride = 9;
    EXPECT_THROW(computeAdaptiveThresholdFieldHost(buf, 4, 4, 4, p, st, field), std::invalid_argument);
}

// ============================================================
// 261206 实验·两尺度阈值：背景分位（P50/P85）与基准阈值用大块（现定稿 C），线峰项与余量权重用小块（目标尺度）
//   规则：小块峰值 pk 比大块背景中位（插值到小块块心）高出 ≥ peakProminence（显著），且 8 邻域最大峰值不比它高出超过
//         peakShadow（不在更亮邻块的阴影里——原厂找激光「唯一性」闸的思路，挡亮线两侧的光晕）
//         → 小块阈值＝现役公式但线峰项/w 都用小块峰值；否则＝大块 C 的阈值（与现定稿逐点相同）
//   借鉴点：Python 参考 14×14 局部窗、原厂找贴片逐行局部对比——目标和「自己紧邻的 surroundings」比，不和几百像素外最亮的东西比
//   （设计 docs/plans/2026-12-06-分块局部阈值-design.md §8 局限 1、2 的成因：线峰/w 量的是大块里最亮的东西）
// ============================================================
TEST(AdaptiveThreshold, PeakCellParamsDefaultOffAndJsonRoundtrip) {
    AdaptiveThresholdParams p;
    EXPECT_EQ(p.peakCell, 0);
    EXPECT_EQ(p.peakPermille, 990);
    EXPECT_EQ(p.peakProminence, 40);
    EXPECT_EQ(p.peakShadow, 60);
    EXPECT_FALSE(atIsTwoScale(p));
    EXPECT_NO_THROW(p.validate());
    EXPECT_EQ(p.toJson().at("adaptivePeakCell"), 0);
    EXPECT_EQ(p.toJson().at("adaptivePeakPermille"), 990);
    EXPECT_EQ(p.toJson().at("adaptivePeakProminence"), 40);
    EXPECT_EQ(p.toJson().at("adaptivePeakShadow"), 60);
    p.gridX = 6; p.gridY = 5; p.marginCref = 150.f;
    p.peakCell = 32; p.peakPermille = 999; p.peakProminence = 30; p.peakShadow = 45;
    const auto r = AdaptiveThresholdParams::fromJson(p.toJson());
    EXPECT_EQ(r.peakCell, 32);
    EXPECT_EQ(r.peakPermille, 999);
    EXPECT_EQ(r.peakProminence, 30);
    EXPECT_EQ(r.peakShadow, 45);
    EXPECT_TRUE(atIsTwoScale(r));
    // 缺键＝默认（关闭）：旧 config 容错
    const auto d = AdaptiveThresholdParams::fromJson(nlohmann::json{{"adaptiveK", 0.5}});
    EXPECT_EQ(d.peakCell, 0); EXPECT_EQ(d.peakPermille, 990); EXPECT_EQ(d.peakProminence, 40); EXPECT_EQ(d.peakShadow, 60);
}

TEST(AdaptiveThreshold, PeakCellParamsValidateRejectsBadValues) {
    AdaptiveThresholdParams p;
    p.peakCell = 8;     EXPECT_THROW(p.validate(), std::invalid_argument);     // 须是 16 的倍数（直方图核一个线程块＝16 个采样）
    p = {}; p.peakCell = -16;   EXPECT_THROW(p.validate(), std::invalid_argument);
    p = {}; p.peakCell = 16;    EXPECT_NO_THROW(p.validate());
    p.peakCell = 4096;          EXPECT_NO_THROW(p.validate());
    p.peakCell = 4112;          EXPECT_THROW(p.validate(), std::invalid_argument);
    p = {}; p.peakPermille = 0;    EXPECT_THROW(p.validate(), std::invalid_argument);
    p = {}; p.peakPermille = 1001; EXPECT_THROW(p.validate(), std::invalid_argument);
    p = {}; p.peakPermille = 1000; EXPECT_NO_THROW(p.validate());              // 1000＝最大值
    p = {}; p.peakProminence = -1;  EXPECT_THROW(p.validate(), std::invalid_argument);
    p = {}; p.peakProminence = 256; EXPECT_THROW(p.validate(), std::invalid_argument);
    p = {}; p.peakShadow = -1;  EXPECT_THROW(p.validate(), std::invalid_argument);
    p = {}; p.peakShadow = 256; EXPECT_THROW(p.validate(), std::invalid_argument);
    p = {}; p.peakCell = 16; EXPECT_NO_THROW(p.validate());                    // 两尺度缺省参数合法（两道门取 0 也合法：只要不低于背景中位且无更亮邻块就降）
    EXPECT_THROW(AdaptiveThresholdParams::fromJson(nlohmann::json{{"adaptivePeakCell", 24}}), std::invalid_argument);
    EXPECT_THROW(AdaptiveThresholdParams::fromJson(nlohmann::json{{"adaptivePeakPermille", 0}}), std::invalid_argument);
}

TEST(AdaptiveThreshold, CellCountMatchesRule) {
    EXPECT_EQ(atCellCount(844, 16), 52);    // 53×16=848 > 844：末块只剩 12 个样本（<16）→ 并入前一块（末块 28）
    EXPECT_EQ(atCellCount(844, 32), 26);    // 末块 44
    EXPECT_EQ(atCellCount(844, 48), 18);    // 末块 28
    EXPECT_EQ(atCellCount(844, 64), 13);    // 末块 76
    EXPECT_EQ(atCellCount(844, 96), 9);     // 末块 76
    EXPECT_EQ(atCellCount(700, 16), 43);
    EXPECT_EQ(atCellCount(700, 32), 22);
    EXPECT_EQ(atCellCount(700, 64), 11);
    EXPECT_EQ(atCellCount(10, 16), 1);      // 样本不足：单块
    EXPECT_EQ(atCellCount(32, 16), 2);
    EXPECT_EQ(atCellCount(33, 16), 2);      // 末块 17 ≥ 16
    EXPECT_EQ(atCellCount(47, 16), 2);      // 3 块时末块 15 < 16 → 2 块（末块 31）
    EXPECT_EQ(atCellCount(2048, 4096), 1);
    // 规则：小块界对齐 cell；末块吸收余数且不少于 16（样本不足 16 时＝全部）；再多切一块就不足 16
    for (int nS : {1, 15, 16, 17, 31, 32, 47, 100, 319, 320, 700, 844, 2048})
        for (int c : {16, 32, 48, 64, 96, 128}) {
            const int n = atCellCount(nS, c);
            ASSERT_GE(n, 1);
            EXPECT_GE(nS - (n - 1) * c, nS < kAtTileAlign ? nS : kAtTileAlign) << "nS=" << nS << " c=" << c;
            EXPECT_LT(nS - n * c, kAtTileAlign) << "nS=" << nS << " c=" << c;
        }
}

// 降阈值门：显著（pk − 背景中位 ≥ prominence）且不在更亮邻块的阴影里（邻域最大峰值 − pk ≤ shadow）
TEST(AdaptiveThreshold, CellLowersNeedsProminenceAndNoBrighterNeighbor) {
    AdaptiveThresholdParams p;                          // 缺省：显著 40、阴影 60
    EXPECT_TRUE (atCellLowers(67, 11, 67, p));          // 显著 56；邻块不更亮
    EXPECT_FALSE(atCellLowers(45, 11, 45, p));          // 不显著（34 < 40）
    EXPECT_FALSE(atCellLowers(80, 11, 255, p));         // 邻块 255：80 < 255−60 → 在亮线的阴影里（光晕）
    EXPECT_TRUE (atCellLowers(200, 11, 255, p));        // 邻块只亮 55（≤60）→ 不算阴影
    EXPECT_TRUE (atCellLowers(195, 11, 255, p));        // 邻块恰好亮 60（＝shadow）→ 不算阴影
    p.peakProminence = 0; p.peakShadow = 0;
    EXPECT_TRUE (atCellLowers(255, 200, 255, p));       // 显著门取 0：只要不低于背景中位；阴影门取 0：邻块不得更亮
    EXPECT_FALSE(atCellLowers(200, 255, 255, p));       // 低于背景中位 → 不降
    p = {}; p.peakShadow = 0;
    EXPECT_FALSE(atCellLowers(254, 11, 255, p));        // 阴影门取 0：邻块只要更亮就算阴影
    EXPECT_TRUE (atCellLowers(255, 11, 255, p));
}

// 小块块心处的大块分位/阈值：常量场＝该值；小块块心恰落在大块块心上时＝该大块的值；值域夹在四邻块之间
TEST(AdaptiveThreshold, CellCenterStatMatchesDefinition) {
    const int nSx = 320, nSy = 240, stride = 2;
    int perX = 0, nX = 0, perY = 0, nY = 0;
    atTileSpan(nSx, 6, perX, nX); atTileSpan(nSy, 5, perY, nY);           // 各块 48 个样本（6×5）
    ASSERT_EQ(nX, 6); ASSERT_EQ(nY, 5);
    std::vector<int> ramp((size_t)nX * nY);
    for (int t = 0; t < nX * nY; ++t) ramp[t] = 10 * (t % nX) + 4 * (t / nX);
    std::vector<int> flat((size_t)nX * nY, 77);
    const int cell = 16;                                                   // 小块 16 个样本：每 3 个小块一块心重合
    const int cNX = atCellCount(nSx, cell), cNY = atCellCount(nSy, cell);
    ASSERT_EQ(cNX, 20); ASSERT_EQ(cNY, 15);
    for (int ty = 0; ty < cNY; ++ty)
        for (int tx = 0; tx < cNX; ++tx) {
            EXPECT_EQ(atCellCenterStat(flat.data(), perX, nX, nSx, perY, nY, nSy, stride, cell, cNX, cNY, tx, ty), 77)
                << "tx=" << tx << " ty=" << ty;
            // 小块块心（半像素单位）恰等于某个大块块心 → 取值＝该大块的值（前 5 块跨度 48＝3 小块；末块 80＝5 小块）
            const int cx2 = atTileCenter2(tx, cell, cNX, nSx, stride), cy2 = atTileCenter2(ty, cell, cNY, nSy, stride);
            int ix = -1, iy = -1;
            for (int t = 0; t < nX; ++t) if (atTileCenter2(t, perX, nX, nSx, stride) == cx2) ix = t;
            for (int t = 0; t < nY; ++t) if (atTileCenter2(t, perY, nY, nSy, stride) == cy2) iy = t;
            if (ix >= 0 && iy >= 0) {
                const int t = iy * nX + ix;
                EXPECT_EQ(atCellCenterStat(ramp.data(), perX, nX, nSx, perY, nY, nSy, stride, cell, cNX, cNY, tx, ty), ramp[t])
                    << "tx=" << tx << " ty=" << ty;
            }
        }
    // 上面覆盖到了全部 30 个大块块心（每块至少一个小块块心重合：48/16 与 80/16 都是整数倍的小块跨度，块心对齐）
    {
        int hits = 0;
        for (int ty = 0; ty < cNY; ++ty)
            for (int tx = 0; tx < cNX; ++tx) {
                const int cx2 = atTileCenter2(tx, cell, cNX, nSx, stride), cy2 = atTileCenter2(ty, cell, cNY, nSy, stride);
                for (int a = 0; a < nX; ++a) for (int b = 0; b < nY; ++b)
                    if (atTileCenter2(a, perX, nX, nSx, stride) == cx2 && atTileCenter2(b, perY, nY, nSy, stride) == cy2) ++hits;
            }
        EXPECT_EQ(hits, nX * nY);
    }
    // 沿列向的线性斜坡（每大块 +10）：参考＝小块块心像素处、按大块块心分段线性内插（首块心左侧钳到块 0；末块心右侧钳到末块）
    std::vector<int> lin((size_t)nX * nY);
    for (int t = 0; t < nX * nY; ++t) lin[t] = 100 + 10 * (t % nX);
    auto centerPx = [&](int t) { return atTileCenter2(t, perX, nX, nSx, stride) / 2; };
    for (int ty = 0; ty < cNY; ++ty)
        for (int tx = 0; tx < cNX; ++tx) {
            const int u = atTileCenter2(tx, cell, cNX, nSx, stride) / 2;
            const int v = atCellCenterStat(lin.data(), perX, nX, nSx, perY, nY, nSy, stride, cell, cNX, cNY, tx, ty);
            if (u < centerPx(0)) { EXPECT_EQ(v, lin[0]) << "tx=" << tx; continue; }
            int j = 0;
            for (int t = 0; t < nX; ++t) if (centerPx(t) <= u) j = t;
            if (j == nX - 1) { EXPECT_EQ(v, lin[j]) << "tx=" << tx; continue; }
            const double f = (double)(u - centerPx(j)) / (centerPx(j + 1) - centerPx(j));
            EXPECT_NEAR(v, lin[j] + (lin[j + 1] - lin[j]) * f, 1.01) << "tx=" << tx << " ty=" << ty;
        }
}

// 行为用例：一条亮线和一个暗圆点同在一个大块（1×1）里、相隔超过一个小块
//   单尺度：大块 P99.9 被亮线撑到 255 → 线峰项 114.75 → 暗圆点（峰值 70）过不了阈
//   两尺度（小块 32 个样本＝64px）：圆点所在小块自己的峰值 ≈70 → 显著（60≥40）、不在阴影里（邻块不更亮）
//                             → 余量按 (70−10)/150 打折 → 阈值落到下限 40；亮线所在小块阈值不变
TEST(AdaptiveThreshold, HostFieldTwoScaleKeepsDimMarkerBesideBrightLine) {
    const int w = 512, h = 256;                     // stride 2 → 256×128 样本
    cv::Mat f = makeFrame(w, h, 10, {{60, 0, 6, h}}, 255);
    cv::circle(f, cv::Point(360, 128), 14, cv::Scalar(70), -1);
    AdaptiveThresholdParams p; p.marginCref = 150.f;               // 1×1：整帧一个大块
    std::vector<int> field((size_t)w * h, -1);
    AdaptiveThresholdState st;
    const auto t0 = computeAdaptiveThresholdFieldHost(f.ptr<uint8_t>(), w, h, (int)f.step, p, st, field.data());
    const int Tline0 = field[(size_t)100 * w + 62], Tmark0 = field[(size_t)128 * w + 360];
    EXPECT_EQ(Tmark0, std::min(255, (t0.Tq[0] + 8) >> 4));
    EXPECT_GT(Tmark0, 70);                           // 单尺度：暗圆点过不了阈
    EXPECT_GT(Tline0, 100);
    EXPECT_TRUE(t0.cuse.empty()); EXPECT_EQ(t0.cNX, 0);              // 单尺度：没有小块
    p.peakCell = 32;
    AdaptiveThresholdState st2;
    const auto t1 = computeAdaptiveThresholdFieldHost(f.ptr<uint8_t>(), w, h, (int)f.step, p, st2, field.data());
    ASSERT_EQ(t1.cNX, atCellCount(256, 32)); ASSERT_EQ(t1.cNY, atCellCount(128, 32));
    ASSERT_EQ(t1.cuse.size(), (size_t)t1.cNX * t1.cNY);
    EXPECT_LE(field[(size_t)128 * w + 360], 60);     // 两尺度：圆心处阈值 ≤60（圆点峰值 70）
    EXPECT_GE(field[(size_t)100 * w + 62], Tline0 - 1);   // 亮线处阈值不变（±1 级取整）
    EXPECT_LE(field[(size_t)100 * w + 62], Tline0 + 1);
}

// 行为用例：阴影门——紧挨亮线的暗结构（亮线两侧的光晕）不降阈值；四周只有背景的暗结构才降
TEST(AdaptiveThreshold, HostFieldTwoScaleShadowedCellKeepsTileThreshold) {
    const int w = 640, h = 256;                      // stride 2 → 320×128 样本；小块 32 样本＝64px → 10×4 块
    cv::Mat f = makeFrame(w, h, 10, {{30, 0, 6, h}}, 255);                          // 亮线：小块 0
    f.colRange(100, 106).setTo(cv::Scalar(80));                                     // 近处暗条：小块 1（与亮线相邻）
    f.colRange(480, 486).setTo(cv::Scalar(80));                                     // 远处暗条：小块 7
    AdaptiveThresholdParams p; p.marginCref = 150.f; p.peakCell = 32;
    std::vector<int> field((size_t)w * h, -1);
    AdaptiveThresholdState st;
    const auto t = computeAdaptiveThresholdFieldHost(f.ptr<uint8_t>(), w, h, (int)f.step, p, st, field.data());
    ASSERT_EQ(t.cNX, 10); ASSERT_EQ(t.cNY, 4);
    ASSERT_EQ(t.cuse.size(), 40u);
    for (int ty = 0; ty < 4; ++ty) {
        EXPECT_EQ(t.cuse[(size_t)ty * 10 + 0], 1) << "ty=" << ty;     // 亮线所在小块：降（用自身峰值，与单尺度同值）
        EXPECT_EQ(t.cuse[(size_t)ty * 10 + 1], 0) << "ty=" << ty;     // 亮线旁的暗条：在阴影里 → 不降
        EXPECT_EQ(t.cuse[(size_t)ty * 10 + 7], 1) << "ty=" << ty;     // 远处暗条：显著且不在阴影里 → 降
        EXPECT_EQ(t.cuse[(size_t)ty * 10 + 4], 0) << "ty=" << ty;     // 纯背景：不显著 → 不降
    }
    const int TC = (t.Tq[0] + 8) >> 4;                                 // 1×1：整帧一个阈值（线峰项 0.45·255）
    EXPECT_GE(field[(size_t)128 * w + 103], TC - 1);                   // 近处暗条处＝大块阈值（不降）
    EXPECT_LE(field[(size_t)128 * w + 483], 45);                       // 远处暗条处：降到下限 40 附近
    EXPECT_EQ(field[(size_t)128 * w + 250], TC);                       // 纯背景处＝大块阈值
}

// 各小块直方图完全相同（图案周期＝小块边长、大块跨度是小块的整数倍）→ 两尺度阈值场逐像素等于单尺度
TEST(AdaptiveThreshold, HostFieldTwoScaleEqualsSingleScaleWhenCellsAreIdentical) {
    const int w = 640, h = 480;                      // stride 2 → 320×240 样本；6×5 → 各块 48 个样本（＝3 小块），末块同
    cv::Mat f(h, w, CV_8UC1, cv::Scalar(20));
    for (int y = 0; y < h; y += 32)
        for (int x = 0; x < w; x += 32)
            cv::rectangle(f, cv::Rect(x + 4, y + 4, 24, 8), cv::Scalar(160), -1);   // 每个 32×32 像素周期一块 24×8 亮斑
    AdaptiveThresholdParams p; p.gridX = 6; p.gridY = 5; p.marginCref = 150.f;
    std::vector<int> f0((size_t)w * h), f1((size_t)w * h);
    AdaptiveThresholdState s0, s1;
    computeAdaptiveThresholdFieldHost(f.ptr<uint8_t>(), w, h, (int)f.step, p, s0, f0.data());
    p.peakCell = 16;
    const auto t = computeAdaptiveThresholdFieldHost(f.ptr<uint8_t>(), w, h, (int)f.step, p, s1, f1.data());
    ASSERT_EQ(t.cNX, 20); ASSERT_EQ(t.cNY, 15);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            EXPECT_EQ(f1[(size_t)y * w + x], f0[(size_t)y * w + x]) << "x=" << x << " y=" << y;
}

namespace {
// 独立参考：小块 (tx,ty) 的峰值分位——把该小块的采样值排序，取首个 cum ≥ ceil(N·num/den) 的值
int cellPeakRef(const std::vector<uint8_t>& img, int w, int h, int stride, int nSx, int cell, int tx, int ty, int num, int den) {
    const int nSy = atSampleCount(h, stride);
    const int cNY = atCellCount(nSy, cell), cNX = atCellCount(nSx, cell);
    const int y1 = (ty + 1 < cNY) ? ty * cell + cell : nSy;     // 末块吸收余数（延伸到图边）
    const int x1 = (tx + 1 < cNX) ? tx * cell + cell : nSx;
    std::vector<uint8_t> v;
    for (int sy = ty * cell; sy < y1; ++sy) {
        const int y = stride / 2 + sy * stride;
        for (int sx = tx * cell; sx < x1; ++sx)
            v.push_back((uint8_t)refBlur(img, w, h, stride / 2 + sx * stride, y));
    }
    std::sort(v.begin(), v.end());
    const long long target = ((long long)v.size() * num + den - 1) / den;
    long long cum = 0;
    for (size_t i = 0; i < v.size(); ++i) { ++cum; if (cum >= target) return v[i]; }
    return 0;
}
} // namespace

// 逐小块核对规则：cuse＝显著∧不在阴影里；craw＝降 ? 现役公式(小块峰值) : 大块 C 的阈值（块心插值）；ctc/cp50/cp85＝块心插值
TEST(AdaptiveThreshold, HostFieldTwoScaleFollowsRulePerCell) {
    const int w = 321, h = 241;                      // 奇数尺寸
    std::vector<uint8_t> img((size_t)w * h);
    uint32_t s = 4242u;
    for (auto& v : img) { s = s * 1664525u + 1013904223u; v = (uint8_t)(s >> 24); }
    struct Case { int stride, gx, gy, cell, pm; };
    const Case cases[] = {{2, 6, 5, 16, 990}, {2, 6, 5, 32, 999}, {1, 3, 2, 32, 990}, {3, 2, 2, 48, 950}, {2, 1, 1, 16, 990}};
    for (const auto& c : cases) {
        AdaptiveThresholdParams p; p.gridX = c.gx; p.gridY = c.gy; p.marginCref = 150.f;
        p.peakCell = c.cell; p.peakPermille = c.pm; p.stride = c.stride;
        AdaptiveThresholdState st;
        std::vector<int> field((size_t)w * h, -1);
        const auto t = computeAdaptiveThresholdFieldHost(img.data(), w, h, w, p, st, field.data());
        const int nSx = atSampleCount(w, p.stride), nSy = atSampleCount(h, p.stride);
        int perX = 0, nX = 0, perY = 0, nY = 0;
        atTileSpan(nSx, p.gridX, perX, nX); atTileSpan(nSy, p.gridY, perY, nY);
        const int cNX = atCellCount(nSx, p.peakCell), cNY = atCellCount(nSy, p.peakCell);
        ASSERT_EQ(t.nX, nX); ASSERT_EQ(t.nY, nY);
        ASSERT_EQ(t.cNX, cNX); ASSERT_EQ(t.cNY, cNY);
        const size_t nc = (size_t)cNX * cNY;
        ASSERT_EQ(t.cpk.size(), nc); ASSERT_EQ(t.cuse.size(), nc); ASSERT_EQ(t.craw.size(), nc);
        const int crefI = atCrefInt(p);
        for (int ty = 0; ty < cNY; ++ty)
            for (int tx = 0; tx < cNX; ++tx) {
                const size_t i = (size_t)ty * cNX + tx;
                EXPECT_EQ(t.cpk[i], cellPeakRef(img, w, h, p.stride, nSx, p.peakCell, tx, ty, p.peakPermille, 1000))
                    << "cell=" << c.cell << " tx=" << tx << " ty=" << ty;
                EXPECT_EQ(t.cp50[i], atCellCenterStat(t.p50.data(), perX, nX, nSx, perY, nY, nSy, p.stride, p.peakCell, cNX, cNY, tx, ty)) << "cell=" << i;
                EXPECT_EQ(t.cp85[i], atCellCenterStat(t.p85.data(), perX, nX, nSx, perY, nY, nSy, p.stride, p.peakCell, cNX, cNY, tx, ty)) << "cell=" << i;
                EXPECT_EQ(t.ctc[i], atCellCenterStat(t.Tq.data(), perX, nX, nSx, perY, nY, nSy, p.stride, p.peakCell, cNX, cNY, tx, ty)) << "cell=" << i;
                int nbMax = 0;
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        int x = tx + dx, y = ty + dy;
                        x = x < 0 ? 0 : (x >= cNX ? cNX - 1 : x);
                        y = y < 0 ? 0 : (y >= cNY ? cNY - 1 : y);
                        nbMax = std::max(nbMax, t.cpk[(size_t)y * cNX + x]);
                    }
                const bool use = atCellLowers(t.cpk[i], t.cp50[i], nbMax, p);
                EXPECT_EQ(t.cuse[i], use ? 1 : 0) << "cell=" << c.cell << " tx=" << tx << " ty=" << ty;
                const int raw = use ? atTileThresholdQ(t.cp50[i], t.cp85[i], t.cpk[i], p, crefI) : t.ctc[i];
                EXPECT_EQ(t.craw[i], raw) << "cell=" << c.cell << " tx=" << tx << " ty=" << ty;
                EXPECT_EQ(t.cq[i], atQuantize16(atSmooth(raw / 16.f, -1.f, p))) << "cell=" << i;     // 首帧直取
            }
        // 逐像素阈值＝小块阈值（小块块心之间双线性，图边外钳位）
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                int v = atTileFieldSample(t.cq.data(), p.peakCell, cNX, nSx, p.peakCell, cNY, nSy, p.stride, x, y);
                if (v > 255) v = 255;
                EXPECT_EQ(field[(size_t)y * w + x], v) << "cell=" << c.cell << " stride=" << c.stride << " x=" << x << " y=" << y;
            }
    }
}

TEST(AdaptiveThreshold, HostFieldTwoScaleCellEmaEvolvesPerCell) {
    const int w = 256, h = 128;
    cv::Mat a = makeFrame(w, h, 10, {{30, 0, 6, h}}, 120);                             // 一条中等亮度的线
    cv::Mat b = a.clone();
    cv::rectangle(b, cv::Rect(180, 0, 6, h), cv::Scalar(255), -1);                   // 第二帧：右半多一条亮线
    AdaptiveThresholdParams p; p.gridX = 2; p.gridY = 2; p.marginCref = 150.f; p.peakCell = 32;   // α=0.25
    AdaptiveThresholdState st;
    std::vector<int> field((size_t)w * h);
    const auto t1 = computeAdaptiveThresholdFieldHost(a.ptr<uint8_t>(), w, h, (int)a.step, p, st, field.data());
    ASSERT_EQ(t1.cNX, atCellCount(128, 32)); ASSERT_EQ(t1.cNY, atCellCount(64, 32));
    const size_t nc = (size_t)t1.cNX * t1.cNY;
    ASSERT_EQ(t1.cq.size(), nc); ASSERT_EQ(st.emaCells.size(), nc);
    EXPECT_EQ(st.cellNX, t1.cNX); EXPECT_EQ(st.cellNY, t1.cNY);
    const auto t2 = computeAdaptiveThresholdFieldHost(b.ptr<uint8_t>(), w, h, (int)b.step, p, st, field.data());
    for (size_t i = 0; i < nc; ++i) {
        const float sm1 = atSmooth(t1.craw[i] / 16.f, -1.f, p);
        EXPECT_FLOAT_EQ(st.emaCells[i], atSmooth(t2.craw[i] / 16.f, sm1, p)) << "cell=" << i;
        EXPECT_EQ(t1.cq[i], atQuantize16(sm1)) << "cell=" << i;
        EXPECT_EQ(t2.cq[i], atQuantize16(st.emaCells[i])) << "cell=" << i;
    }
    // 行为：第二条亮线（255）出现在右半 → 右侧大块阈值升高；右下角纯背景小块不显著、不降 → 取大块阈值（随之升高）
    const int rightCell = (size_t)(t1.cNX - 1) * t1.cNY / 2;      // 右侧一列的中间那块
    EXPECT_EQ(t2.cuse[rightCell], 0);
    EXPECT_GT(t2.craw[rightCell], t1.craw[rightCell]);
    // 左侧第一条线所在小块：显著且不在阴影里 → 降阈值（用自身峰值），两帧之间不变
    EXPECT_EQ(t1.cuse[0], 1);
    EXPECT_EQ(t2.cuse[0], 1);
    EXPECT_EQ(t2.craw[0], t1.craw[0]);
}

// 换图像尺寸/参数使块网格变化（哪怕块数不变）→ 各块平滑状态回首帧：不能按下标沿用上一网格的状态
//   （新网格的同一下标盖的是别的区域，头几帧的阈值会是别处平滑过来的）。
//   两尺度的小块状态本来就按「尺寸/步长/边长变了回首帧」处理；大块状态此前不重置（既有挂账，261206 人工指令修复）
TEST(AdaptiveThreshold, HostFieldTileStateResetsWhenGridChanges) {
    AdaptiveThresholdParams p; p.gridX = 2; p.gridY = 2; p.marginCref = 150.f;          // α=0.25、跳变门限 40
    AdaptiveThresholdState st;
    std::vector<int> field((size_t)260 * 260, 0);                                         // 逐像素阈值缓冲（按最大的图分配）
    cv::Mat a = makeFrame(256, 256, 10, {{30, 0, 6, 256}}, 120);                        // 网格 A：2×2，块跨度 64 个采样
    computeAdaptiveThresholdFieldHost(a.ptr<uint8_t>(), 256, 256, (int)a.step, p, st, field.data());
    computeAdaptiveThresholdFieldHost(a.ptr<uint8_t>(), 256, 256, (int)a.step, p, st, field.data());
    ASSERT_EQ(st.emaTiles.size(), 4u);
    // 网格 B：图 260×260（块数仍是 2×2，块跨度不同）、背景更亮 → 同一下标的块原始阈值从 54 变 66（差 12 < 跳变门限，
    // 沿用旧状态会走平滑得到 57）
    cv::Mat b = makeFrame(260, 260, 30, {{30, 0, 6, 260}}, 120);
    const auto tb = computeAdaptiveThresholdFieldHost(b.ptr<uint8_t>(), 260, 260, (int)b.step, p, st, field.data());
    AdaptiveThresholdState fresh;
    const auto tbf = computeAdaptiveThresholdFieldHost(b.ptr<uint8_t>(), 260, 260, (int)b.step, p, fresh, field.data());
    ASSERT_EQ(tb.nX, 2); ASSERT_EQ(tb.nY, 2);
    const int crefI = atCrefInt(p);
    for (int i = 0; i < tb.nX * tb.nY; ++i) {
        const int rawB = atTileThresholdQ(tb.p50[i], tb.p85[i], tb.p999[i], p, crefI);
        EXPECT_EQ(tb.Tq[i], rawB) << "tile=" << i;                             // 网格变了 → 本帧直取
        EXPECT_EQ(tb.Tq[i], tbf.Tq[i]) << "tile=" << i;                        // 与全新状态逐位同
    }
    // 同一网格内连续帧：状态照常演进（不被误重置）
    const auto tb2 = computeAdaptiveThresholdFieldHost(b.ptr<uint8_t>(), 260, 260, (int)b.step, p, st, field.data());
    for (int i = 0; i < tb.nX * tb.nY; ++i) {
        const float sm1 = atSmooth(tb.Tq[i] / 16.f, -1.f, p);
        EXPECT_FLOAT_EQ(st.emaTiles[i], atSmooth(tb2.Tq[i] / 16.f, sm1, p)) << "tile=" << i;
    }
}

// 直方图线程块的「就地峰值」判定（261206 代码审查发现）：只有「本线程块有样本落在图内、且它就是整个小块」才成立。
//   此前核内判定只看块号：整块落在图外的线程块（块首样本下标 ≥ 样本数）被钳到末行/末列小块，也算 solo，
//   对全零直方图算出峰值 0 写 pk——与真正负责该小块的线程块写同一地址（竞态，结果随机）。
//   触发尺寸：某轴像素数 n mod (16·stride) ∈ [1, stride/2]（stride 2 即宽或高 ≡ 1 mod 32，如 321）。
TEST(AdaptiveThreshold, HistBlockIsSoloRequiresBlockInsideImage) {
    // w=321、stride=2 → 样本数 160；直方图线程块 11 个，x=10 那个整块在图外；小块边长 16 → 10 块（末块恰一个线程块）
    ASSERT_EQ(atSampleCount(321, 2), 160);
    const int nSy = atSampleCount(241, 2);                 // 120
    ASSERT_EQ(nSy, 120);
    const int cell = 16, ncX = atCellCount(160, cell), ncY = atCellCount(nSy, cell);
    ASSERT_EQ(ncX, 10);
    ASSERT_EQ(ncY, 7);                                      // 末行小块吸收余数：24 个样本，跨 2 个线程块
    EXPECT_TRUE (atHistBlockIsSolo(0, 0, 160, nSy, cell, ncX, ncY, 1));            // 非末行/末列的小块恒成立
    EXPECT_TRUE (atHistBlockIsSolo(9 * 16, 3 * 16, 160, nSy, cell, ncX, ncY, 1));  // 末列：样本数恰为 16 的倍数 → 一个线程块
    EXPECT_FALSE(atHistBlockIsSolo(10 * 16, 0, 160, nSy, cell, ncX, ncY, 1));     // 整块在图外（x=10）：不得就地写
    EXPECT_FALSE(atHistBlockIsSolo(0, 6 * 16, 160, nSy, cell, ncX, ncY, 1));      // 末行小块跨 2 个线程块（样本 96..119）→ 都不 solo
    EXPECT_FALSE(atHistBlockIsSolo(0, 7 * 16, 160, nSy, cell, ncX, ncY, 1));      //   （这一块有样本在图内，但不是整个小块）
    // y 方向图外块：h=321 → 样本数 160、线程块 11 个
    ASSERT_EQ(atCellCount(160, cell), 10);
    EXPECT_TRUE (atHistBlockIsSolo(0, 9 * 16, nSy, 160, cell, ncY, 10, 1));
    EXPECT_FALSE(atHistBlockIsSolo(0, 10 * 16, nSy, 160, cell, ncY, 10, 1));     // y=10 整块在图外
    // 末列小块跨两个线程块（样本数 161：末块 17 个样本）→ 两块都不 solo，走全局小块直方图＋峰值核
    const int ncX161 = atCellCount(161, cell);
    ASSERT_EQ(ncX161, 10);
    EXPECT_FALSE(atHistBlockIsSolo(9 * 16, 0, 161, nSy, cell, ncX161, ncY, 1));
    EXPECT_FALSE(atHistBlockIsSolo(10 * 16, 0, 161, nSy, cell, ncX161, ncY, 1));
    EXPECT_FALSE(atHistBlockIsSolo(9 * 16, 0, 160, nSy, cell, ncX, ncY, 0));      // soloPeak=0（非就地模式）恒 false
    EXPECT_FALSE(atHistBlockIsSolo(0, 0, 160, nSy, 0, ncX, ncY, 1));              // cell=0（单尺度）恒 false，不做除法
}

// 整帧 1×1 的 CPU 孪生：换图像尺寸后平滑状态回首帧（与 GPU 侧尺寸变化分支一致；261206 代码审查发现的不对称）
//   尺寸 A（256×256，背景 10）连出两帧后换尺寸 B（260×260，背景 30）：原始阈值 70→90，差 20 < 跳变门限 40 →
//   沿用旧状态会平滑成 75；正确行为是直取 90（与全新状态逐位同）。同一尺寸内继续出帧照常平滑。
TEST(AdaptiveThreshold, HostGlobalStateResetsWhenSizeChanges) {
    AdaptiveThresholdParams p;                                          // 整帧一个阈值（缺省 k/余量）
    AdaptiveThresholdState st;
    cv::Mat a(256, 256, CV_8UC1, cv::Scalar(10));
    cv::rectangle(a, cv::Rect(30, 0, 6, 256), cv::Scalar(120), -1);     // T = max(0.45·120, 10+60) = 70
    cv::Mat b(260, 260, CV_8UC1, cv::Scalar(30));
    cv::rectangle(b, cv::Rect(30, 0, 6, 260), cv::Scalar(120), -1);     // T = max(54, 30+60) = 90
    const auto a1 = computeAdaptiveThresholdHost(a.ptr<uint8_t>(), 256, 256, (int)a.step, p, st);
    const auto a2 = computeAdaptiveThresholdHost(a.ptr<uint8_t>(), 256, 256, (int)a.step, p, st);
    EXPECT_FLOAT_EQ(a1.tSmoothed, 70.f);
    EXPECT_FLOAT_EQ(a2.tSmoothed, 70.f);
    const auto s1 = computeAdaptiveThresholdHost(b.ptr<uint8_t>(), 260, 260, (int)b.step, p, st);
    AdaptiveThresholdState fresh;
    const auto f1 = computeAdaptiveThresholdHost(b.ptr<uint8_t>(), 260, 260, (int)b.step, p, fresh);
    EXPECT_FLOAT_EQ(f1.tSmoothed, 90.f);                                // 区分力：全新状态直取 90
    EXPECT_FLOAT_EQ(s1.tSmoothed, f1.tSmoothed);                        // 换尺寸 → 回首帧（不是 0.75·70+0.25·90=75）
    EXPECT_FLOAT_EQ(st.ema, fresh.ema);
    // 同一尺寸内继续出帧：照常平滑（线更亮的一帧 T=0.45·255=114.75，与 90 相差不到门限 → 平滑）
    cv::Mat b2(260, 260, CV_8UC1, cv::Scalar(30));
    cv::rectangle(b2, cv::Rect(30, 0, 6, 260), cv::Scalar(255), -1);
    const auto s2 = computeAdaptiveThresholdHost(b2.ptr<uint8_t>(), 260, 260, (int)b2.step, p, st);
    EXPECT_FLOAT_EQ(s2.tSmoothed, atSmooth(0.45f * 255.f, 90.f, p));
}
