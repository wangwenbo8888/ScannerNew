/**
 * @file test_laser_markingpoint_mask_separation_cuda.cpp
 * @brief 激光线与标记点掩膜分离算子 - 单元测试
 *
 * 测试覆盖：
 * - 参数校验（默认值/阈值范围/奇偶/单调递增/上限 63、markerKill≤61/核形状）
 * - JSON 序列化/反序列化（往返/部分反序列化/旧 step 键忽略容错）
 * - Result 结构体默认值/移动语义
 * - 构造/析构（GPU）
 * - warmup 预热（GPU）
 * - 宽度分档落位：激光条 w=5→激光掩膜 / 标记点 φ35→标记点掩膜 / 分档噪点（GPU）
 * - separate 空图像/错误类型输入（GPU）
 * - setParams 动态更新 / getParams 参数查询（GPU）
 */

#include <gtest/gtest.h>
#include <opencv2/core.hpp>
#include <opencv2/core/cuda.hpp>
#include <opencv2/core/cuda_stream_accessor.hpp>
#include <opencv2/imgproc.hpp>
#include <cuda_runtime.h>
#include <fstream>
#include <string>
#include <vector>

#include "../laser_markingpoint_mask_separation_cuda.h"
#include "common/calib_warmup_config.h"
#include "core/laser/flat_center/flat_center.h"   // 产线 config 回归：flat_center_fine

using namespace calib;


class LaserMarkingSepTest : public ::testing::Test {
protected:
    void SetUp() override {
        params_ = LaserMarkingSeparationParams{};
    }

    LaserMarkingSeparationParams params_;
};

// ============================================================
// 参数校验测试（CPU）
// ============================================================
TEST_F(LaserMarkingSepTest, DefaultParamsAreValid) {
    EXPECT_NO_THROW(params_.validate());
    EXPECT_EQ(params_.threshold, 80);
    EXPECT_TRUE(params_.adaptive.enabled);   // 261202 人工决定：默认开
    EXPECT_EQ(params_.noiseErodeSize, 3);
    EXPECT_EQ(params_.laserKillSize, 9);
    EXPECT_EQ(params_.markerKillSize, 37);
    EXPECT_EQ(params_.laserEdgeDilateSize, 9);
    EXPECT_EQ(params_.markingEdgeDilateSize, 7);
    EXPECT_EQ(params_.kernelShape, 1);
    EXPECT_FALSE(params_.dumpAllSteps);
}

TEST_F(LaserMarkingSepTest, InvalidThresholdThrows) {
    params_.threshold = -1;
    EXPECT_THROW(params_.validate(), std::invalid_argument);
    params_ = LaserMarkingSeparationParams{};
    params_.threshold = 256;
    EXPECT_THROW(params_.validate(), std::invalid_argument);
    params_ = LaserMarkingSeparationParams{};
    params_.threshold = 0;             // 合法边界
    EXPECT_NO_THROW(params_.validate());
    params_.threshold = 255;           // 合法边界
    EXPECT_NO_THROW(params_.validate());
}

TEST_F(LaserMarkingSepTest, EvenKernelSizeThrows) {
    for (auto* f : {&params_.noiseErodeSize, &params_.laserKillSize,
                    &params_.markerKillSize, &params_.laserEdgeDilateSize,
                    &params_.markingEdgeDilateSize}) {
        params_ = LaserMarkingSeparationParams{};
        *f = 4;
        EXPECT_THROW(params_.validate(), std::invalid_argument);
    }
}

TEST_F(LaserMarkingSepTest, KillSizesMustIncrease) {
    params_.markerKillSize = 9;       // == laserKillSize
    EXPECT_THROW(params_.validate(), std::invalid_argument);
    params_ = LaserMarkingSeparationParams{};
    params_.markerKillSize = 5;       // 反向：markerKill < laserKill
    EXPECT_THROW(params_.validate(), std::invalid_argument);
    // laserKill == / < noiseErode 合法（下限抬升编码：②=7/③=5＝原始带宽 [7,11)）
    params_ = LaserMarkingSeparationParams{};
    params_.noiseErodeSize = 7;
    params_.laserKillSize = 5;
    EXPECT_NO_THROW(params_.validate());
}

TEST_F(LaserMarkingSepTest, KernelSizeAboveLimitThrows) {
    // 上限 61：laserKill/markerKill 的内部还原核(+2) 不得超 CUDA 模板上限 63
    params_.markerKillSize = 63;
    EXPECT_THROW(params_.validate(), std::invalid_argument);
    params_ = LaserMarkingSeparationParams{};
    params_.laserKillSize = 63;       // laserKill 同理（还原 65 超模板上限）
    EXPECT_THROW(params_.validate(), std::invalid_argument);
    params_ = LaserMarkingSeparationParams{};
    params_.markerKillSize = 61;
    EXPECT_NO_THROW(params_.validate());
    params_.laserEdgeDilateSize = 65;   // 膨胀核本身上限 63
    EXPECT_THROW(params_.validate(), std::invalid_argument);
}

TEST_F(LaserMarkingSepTest, InvalidKernelShapeThrows) {
    params_.kernelShape = 2;
    EXPECT_THROW(params_.validate(), std::invalid_argument);
    params_.kernelShape = 1;
    EXPECT_NO_THROW(params_.validate());
}

// ============================================================
// JSON 序列化测试（CPU）
// ============================================================
TEST_F(LaserMarkingSepTest, JsonRoundtrip) {
    params_.threshold = 120;
    params_.noiseErodeSize = 5;
    params_.laserKillSize = 11;
    params_.markerKillSize = 41;
    params_.laserEdgeDilateSize = 11;
    params_.markingEdgeDilateSize = 9;
    params_.kernelShape = 1;
    params_.dumpAllSteps = true;
    auto j = params_.toJson();
    auto restored = LaserMarkingSeparationParams::fromJson(j);
    EXPECT_EQ(restored.threshold, params_.threshold);
    EXPECT_EQ(restored.noiseErodeSize, params_.noiseErodeSize);
    EXPECT_EQ(restored.laserKillSize, params_.laserKillSize);
    EXPECT_EQ(restored.markerKillSize, params_.markerKillSize);
    EXPECT_EQ(restored.laserEdgeDilateSize, params_.laserEdgeDilateSize);
    EXPECT_EQ(restored.markingEdgeDilateSize, params_.markingEdgeDilateSize);
    EXPECT_EQ(restored.kernelShape, params_.kernelShape);
    EXPECT_EQ(restored.dumpAllSteps, params_.dumpAllSteps);
}

TEST_F(LaserMarkingSepTest, JsonPartialDeserialization) {
    nlohmann::json j = {{"threshold", 120}};
    auto restored = LaserMarkingSeparationParams::fromJson(j);
    EXPECT_EQ(restored.threshold, 120);
    EXPECT_EQ(restored.markerKillSize, 37);
}

TEST_F(LaserMarkingSepTest, JsonOldStepKeysIgnored) {
    // 旧 step2/3/4/6 键被安全忽略（config 迁移期容错）
    nlohmann::json j = {{"step2_erodeSize", 5}, {"swapOutputs", true},
                        {"gaussianSize", 7}};
    auto restored = LaserMarkingSeparationParams::fromJson(j);
    EXPECT_EQ(restored.noiseErodeSize, 3);
    EXPECT_EQ(restored.threshold, 80);   // 未被旧键污染
}

// ============================================================
// Result 结构体测试（CPU）
// ============================================================
TEST_F(LaserMarkingSepTest, ResultDefaultValues) {
    LaserMarkingSeparationResult result;
    EXPECT_FALSE(result.success);
    EXPECT_TRUE(result.message.empty());
    EXPECT_EQ(result.qualityFlag, calib::QualityFlag::Normal);
    EXPECT_EQ(result.d_laserMask, nullptr);
    EXPECT_EQ(result.d_markingPointMask, nullptr);
    EXPECT_EQ(result.d_combinedMask, nullptr);
}

TEST_F(LaserMarkingSepTest, ResultMoveSemantics) {
    LaserMarkingSeparationResult result1;
    result1.success = true;
    result1.message = "test";
    LaserMarkingSeparationResult result2 = std::move(result1);
    EXPECT_TRUE(result2.success);
    EXPECT_EQ(result2.message, "test");
}

// ============================================================
// GPU 测试（需要 CUDA）
// ============================================================
#ifdef WITH_CUDA_TESTS
// 宽度分档落位（核心用例）：合成图 640x480
//   激光条 w=5 ×2 ｜ 标记点圆 φ35 ×2 ｜ 小噪点 φ2 ×3 ｜ 中噪点 φ15 ×1 ｜ 大噪点 φ50 ×1
namespace {
cv::Mat makeBandScene() {
    cv::Mat g = cv::Mat::zeros(480, 640, CV_8UC1);
    // 激光条（竖直，w=5——水平游程量宽）
    cv::rectangle(g, cv::Point(150, 80), cv::Point(154, 440), cv::Scalar(200), -1);
    cv::rectangle(g, cv::Point(450, 80), cv::Point(454, 440), cv::Scalar(200), -1);
    // 标记点 φ35
    cv::circle(g, cv::Point(120, 400), 17, cv::Scalar(200), -1);
    cv::circle(g, cv::Point(520, 400), 17, cv::Scalar(200), -1);
    // 中噪点 φ15（设计语义：落标记点掩膜，靠下游 ccl 面积闸过滤）
    cv::circle(g, cv::Point(320, 200), 7, cv::Scalar(200), -1);
    // 大噪点 φ50（设计语义：丢弃）
    cv::circle(g, cv::Point(320, 60), 25, cv::Scalar(200), -1);
    // 小噪点 φ2（设计语义：全灭）
    cv::circle(g, cv::Point(200, 200), 1, cv::Scalar(200), -1);
    cv::circle(g, cv::Point(240, 210), 1, cv::Scalar(200), -1);
    cv::circle(g, cv::Point(280, 190), 1, cv::Scalar(200), -1);
    return g;
}
int runLengthAt(const cv::Mat& m, cv::Point p) {   // 水平游程长（p 处）
    if (m.at<uint8_t>(p) == 0) return 0;
    int l = p.x, r = p.x;
    while (l > 0 && m.at<uint8_t>(p.y, l - 1)) --l;
    while (r < m.cols - 1 && m.at<uint8_t>(p.y, r + 1)) ++r;
    return r - l + 1;
}
} // namespace

TEST_F(LaserMarkingSepTest, WidthBandSeparation) {
    LaserMarkingSeparationCUDA sep(params_);
    sep.Warmup(480, 640);
    auto r = sep.Execute(makeBandScene());
    ASSERT_TRUE(r.success) << r.message;

    cv::Mat laser, marking;
    r.d_laserMask->download(laser);
    r.d_markingPointMask->download(marking);

    // 激光条进激光掩膜（膨胀后水平游程 ≈ 5+6=11，容差 ±2）
    EXPECT_GT(laser.at<uint8_t>(102, 152), 0);
    EXPECT_NEAR(runLengthAt(laser, {152, 102}), 11, 2);
    // 标记点进标记点掩膜（膨胀后直径 ≈ 35+6=41，容差 ±3）
    EXPECT_GT(marking.at<uint8_t>(400, 120), 0);
    EXPECT_NEAR(runLengthAt(marking, {120, 400}), 41, 3);
    // 交叉不污染
    EXPECT_EQ(marking.at<uint8_t>(102, 152), 0);   // 激光条不在标记点掩膜
    EXPECT_EQ(laser.at<uint8_t>(400, 120), 0);     // 标记点不在激光掩膜（中心）
    EXPECT_EQ(laser.at<uint8_t>(60, 320), 0);      // 大噪点不在激光掩膜（中心）
    EXPECT_EQ(marking.at<uint8_t>(60, 320), 0);    // 大噪点不在标记点掩膜（中心）
    // 中噪点 φ15 落标记点掩膜（设计语义）
    EXPECT_GT(marking.at<uint8_t>(200, 320), 0);
    // 小噪点全灭
    EXPECT_EQ(laser.at<uint8_t>(200, 200), 0);
    EXPECT_EQ(marking.at<uint8_t>(200, 200), 0);
    // 主输出齐全
    EXPECT_NE(r.d_combinedMask, nullptr);
    // 二值图常驻（无需 dumpAllSteps——harness S0 产物消费）
    EXPECT_NE(r.d_step1_binary, nullptr);
}

TEST_F(LaserMarkingSepTest, ConstructWithDefaultParams) {
    EXPECT_NO_THROW({
        LaserMarkingSeparationCUDA separator(params_);
    });
}

TEST_F(LaserMarkingSepTest, ConstructWithInvalidParamsThrows) {
    LaserMarkingSeparationParams badParams;
    badParams.threshold = 999;
    EXPECT_THROW({
        LaserMarkingSeparationCUDA separator(badParams);
    }, std::invalid_argument);
}

// 模板上限覆盖：61 杀核（还原 63）＋63 膨胀核全实例化
TEST_F(LaserMarkingSepTest, LargeKernelsUpToLimit) {
    LaserMarkingSeparationParams p;
    p.markerKillSize = 61;          // 还原核 63 恰达模板上限
    p.markingEdgeDilateSize = 63;
    p.kernelShape = 1;              // 圆形核路径
    p.dumpAllSteps = true;
    LaserMarkingSeparationCUDA sep(p);
    sep.Warmup(240, 240);
    cv::Mat gray = cv::Mat::zeros(240, 240, CV_8UC1);
    cv::circle(gray, cv::Point(120, 120), 45, cv::Scalar(200), -1);  // φ90 大结构
    cv::rectangle(gray, cv::Point(20, 200), cv::Point(220, 204), cv::Scalar(200), -1);
    auto r = sep.Execute(gray);
    EXPECT_TRUE(r.success) << r.message;
    EXPECT_NE(r.d_step1_binary, nullptr);
    EXPECT_NE(r.d_structuresMask, nullptr);
    EXPECT_NE(r.d_laserRaw, nullptr);
    EXPECT_NE(r.d_survivorMask, nullptr);
    EXPECT_NE(r.d_markingRaw, nullptr);
}

// 圆形核（kernelShape=1）：磁盘窗口实跑。φ35 标记点两种核形均应落入标记点掩膜
TEST_F(LaserMarkingSepTest, CircleKernelSeparate) {
    cv::Mat gray = cv::Mat::zeros(200, 200, CV_8UC1);
    cv::circle(gray, cv::Point(100, 100), 17, cv::Scalar(200), -1);  // φ35 标记点
    for (int shape : {0, 1}) {
        LaserMarkingSeparationParams p;
        p.kernelShape = shape;
        LaserMarkingSeparationCUDA sep(p);
        sep.Warmup(200, 200);
        auto r = sep.Execute(gray);
        ASSERT_TRUE(r.success) << r.message;
        cv::Mat marking;
        r.d_markingPointMask->download(marking);
        EXPECT_GT(marking.at<uint8_t>(100, 100), 0);
    }
}

TEST_F(LaserMarkingSepTest, WarmupAndTimings) {
    LaserMarkingSeparationCUDA sep(params_);
    sep.Warmup(480, 640);
    cv::Mat gray = makeBandScene();
    for (int i = 0; i < 5; ++i) {
        auto r = sep.Execute(gray);
        ASSERT_TRUE(r.success);
        // 261024 合并适配：ops 版默认走 CUDA Graph 路径（P0 优化——一次性提交
        // 整图内核链），recordEvents=false → timings 恒 0 是预期；仅
        // JMW_SEPTIME=1 诊断模式/Graph 失败回退 legacy 路径才有分段计时。
        // 断言改为条件式：有计时才校验（沙盒口径同 JMW_SEPTIME 环境下验证）
        if (r.timings.upload_ms > 0.0) {
            EXPECT_GE(r.timings.total_pipeline_ms, 0.0);
            EXPECT_GT(r.timings.step3_laser_extract_ms, 0.0);
            EXPECT_GT(r.timings.step4_marking_extract_ms, 0.0);
        }
    }
}

TEST_F(LaserMarkingSepTest, SeparateEmptyImageReturnsError) {
    LaserMarkingSeparationCUDA sep(params_);
    auto r = sep.Execute(cv::Mat());
    EXPECT_FALSE(r.success);
    EXPECT_FALSE(r.message.empty());
}

TEST_F(LaserMarkingSepTest, SeparateWrongTypeReturnsError) {
    LaserMarkingSeparationCUDA sep(params_);
    cv::Mat color(100, 100, CV_8UC3, cv::Scalar(0, 0, 0));
    auto r = sep.Execute(color);
    EXPECT_FALSE(r.success);
}

TEST_F(LaserMarkingSepTest, WarmupWithConfig) {
    LaserMarkingSeparationCUDA sep(params_);
    EXPECT_NO_THROW(sep.Warmup(calib::WarmupConfig::forImage(100, 100)));
}

TEST_F(LaserMarkingSepTest, SetParamsAndGetParams) {
    LaserMarkingSeparationCUDA sep(params_);
    LaserMarkingSeparationParams np;
    np.threshold = 120;
    np.noiseErodeSize = 5;
    np.laserKillSize = 11;
    np.markerKillSize = 41;
    sep.SetParams(np);
    EXPECT_EQ(sep.GetParams().threshold, 120);
    EXPECT_EQ(sep.GetParams().markerKillSize, 41);
}

TEST_F(LaserMarkingSepTest, SetInvalidParamsThrows) {
    LaserMarkingSeparationCUDA sep(params_);
    LaserMarkingSeparationParams bad;
    bad.markerKillSize = 5;   // <= laserKillSize
    EXPECT_THROW(sep.SetParams(bad), std::invalid_argument);
}

// ============================================================
// 261201 自适应阈值（设计 docs/plans/2026-12-01-激光分离阈值自适应-design.md）
// ============================================================
namespace {
// 参考二值图：第①步核的精确语义——定点和 sum > T·72900（注意不是截断灰度 > T：
// sum=150.x 的像素核判前景、截断后判背景），CPU 逐像素
long long refBlurSum(const cv::Mat& gray, int x, int y) {
    static const int g[5] = {19, 66, 100, 66, 19};
    long long sum = 0;
    for (int dy = -2; dy <= 2; ++dy) {
        int yy = y + dy; yy = yy < 0 ? 0 : (yy >= gray.rows ? gray.rows - 1 : yy);
        for (int dx = -2; dx <= 2; ++dx) {
            int xx = x + dx; xx = xx < 0 ? 0 : (xx >= gray.cols ? gray.cols - 1 : xx);
            sum += (long long)g[dy + 2] * g[dx + 2] * gray.at<uint8_t>(yy, xx);
        }
    }
    return sum;
}
cv::Mat refBinary(const cv::Mat& gray, int T) {
    cv::Mat b(gray.size(), CV_8UC1);
    for (int y = 0; y < gray.rows; ++y)
        for (int x = 0; x < gray.cols; ++x)
            b.at<uint8_t>(y, x) = refBlurSum(gray, x, y) > (long long)T * 72900 ? 255 : 0;
    return b;
}
// 两条竖直激光线（w=5）＋两个圆点 φ34
cv::Mat laserScene(uint8_t bg, uint8_t lineVal) {
    cv::Mat g(240, 320, CV_8UC1, cv::Scalar(bg));
    cv::rectangle(g, cv::Rect(80, 20, 5, 200), cv::Scalar(lineVal), -1);
    cv::rectangle(g, cv::Rect(230, 20, 5, 200), cv::Scalar(lineVal), -1);
    cv::circle(g, cv::Point(160, 60), 17, cv::Scalar(lineVal), -1);
    cv::circle(g, cv::Point(160, 190), 17, cv::Scalar(lineVal), -1);
    return g;
}
// 跑一帧并取回第①步二值图（流完成后）
cv::Mat runSep(LaserMarkingSeparationCUDA& sep, const cv::Mat& gray, cv::cuda::Stream& stream) {
    auto r = sep.Execute(gray, stream);
    stream.waitForCompletion();
    EXPECT_TRUE(r.success) << r.message;
    cv::Mat bin;
    r.d_step1_binary->download(bin, stream);
    stream.waitForCompletion();
    return bin;
}
} // namespace

// 第①步核的图像边界（261206 修复；此前是只报告的附带发现）：高斯 5×5 的越界邻域按「复制边界」取，与 atFixedBlurGray / refBlurSum 同语义。
//   原码共享内存装载写作 blockIdx.x * BW + i - 2（无符号运算）：最左线程块的左两列晕圈、最上线程块的上两行晕圈下标回绕成极大值，
//   经 min/max 后落到对侧边缘（x=width-1 / y=height-1）——对侧边缘比近侧亮时，最左一列/最上一行被算亮。
//   场景：背景 0，仅右缘一列与下缘一行亮（255），阈值 50：正确 → 最左一列、最上一行全背景；回绕 → 它们变前景（(19+66)/351·255≈80>50）。
//   覆盖标量阈值 / 整帧自适应（强制 T=50）/ 分块阈值场（强制 T=50）三种二值化模式，全图逐像素比。
TEST_F(LaserMarkingSepTest, Step1BorderUsesReplicatedEdge) {
    const int w = 100, h = 74;                                 // 非 16 的倍数：含不完整线程块
    cv::Mat g(h, w, CV_8UC1, cv::Scalar(0));
    g.col(w - 1).setTo(255);
    g.row(h - 1).setTo(255);
    const cv::Mat ref = refBinary(g, 50);
    // 区分力：参考（复制边界）语义下，最左一列除紧挨亮底边的两个像素外全背景、最上一行除紧挨亮右边的两个像素外全背景
    EXPECT_EQ(cv::countNonZero(ref.col(0).rowRange(0, h - 2)), 0);
    EXPECT_EQ(cv::countNonZero(ref.row(0).colRange(0, w - 2)), 0);
    EXPECT_EQ(cv::countNonZero(ref.col(w - 1)), h);            //           而亮边自身是前景
    EXPECT_EQ(cv::countNonZero(ref.row(h - 1)), w);
    cv::cuda::Stream stream;
    LaserMarkingSeparationParams pf; pf.threshold = 50; pf.adaptive.enabled = false;
    LaserMarkingSeparationCUDA sepF(pf);
    EXPECT_EQ(cv::countNonZero(runSep(sepF, g, stream) != ref), 0) << "scalar threshold";
    LaserMarkingSeparationParams pa; pa.threshold = 50; pa.adaptive.enabled = true; pa.adaptive.emaAlpha = 1.f;
    pa.adaptive.tMin = 50.f; pa.adaptive.cap = 50.f; pa.adaptive.margin = 0.f; pa.adaptive.marginHigh = 0.f;
    LaserMarkingSeparationCUDA sepA(pa);                       // 整帧自适应（1×1 走现役路径）
    const cv::Mat binA = runSep(sepA, g, stream);
    AdaptiveThresholdStats st;
    ASSERT_TRUE(sepA.ReadAdaptiveThresholdDiag(st));
    ASSERT_EQ(st.threshold, 50);
    EXPECT_EQ(cv::countNonZero(binA != refBinary(g, st.threshold)), 0) << "adaptive 1x1";
    LaserMarkingSeparationParams pt = pa; pt.adaptive.gridX = 3; pt.adaptive.gridY = 2;   // 分块阈值场
    LaserMarkingSeparationCUDA sepT(pt);
    EXPECT_EQ(cv::countNonZero(runSep(sepT, g, stream) != ref), 0) << "tiled field";
}

TEST_F(LaserMarkingSepTest, AdaptiveKeysJsonRoundtripAndDefaultOn) {
    EXPECT_TRUE(params_.adaptive.enabled);           // 261202 人工决定：默认开
    auto j = params_.toJson();
    EXPECT_EQ(j.at("adaptiveThreshold"), true);
    EXPECT_EQ(j.at("adaptiveStride"), 2);
    EXPECT_FLOAT_EQ(j.at("adaptiveK").get<float>(), 0.45f);
    EXPECT_FLOAT_EQ(j.at("adaptiveMarginHigh").get<float>(), 35.f);
    params_.adaptive.enabled = false; params_.adaptive.k = 0.5f; params_.adaptive.stride = 1; params_.adaptive.marginHigh = 30.f;
    auto restored = LaserMarkingSeparationParams::fromJson(params_.toJson());
    EXPECT_FALSE(restored.adaptive.enabled);
    EXPECT_FLOAT_EQ(restored.adaptive.k, 0.5f);
    EXPECT_EQ(restored.adaptive.stride, 1);
    EXPECT_FLOAT_EQ(restored.adaptive.marginHigh, 30.f);
    EXPECT_EQ(restored.threshold, params_.threshold);
    // 旧 config（无 adaptive 键）→ 默认开；非法 stride 抛
    auto old = LaserMarkingSeparationParams::fromJson(nlohmann::json{{"threshold", 150}});
    EXPECT_TRUE(old.adaptive.enabled);
    EXPECT_THROW(LaserMarkingSeparationParams::fromJson(nlohmann::json{{"adaptiveStride", 0}}), std::invalid_argument);
}

// 回归：adaptive=false 时第①步二值图 ＝ 定点高斯 > T·72900（改前核的数学定义，逐像素）
TEST_F(LaserMarkingSepTest, FixedPathMatchesMathDefinition) {
    LaserMarkingSeparationParams p; p.threshold = 150; p.adaptive.enabled = false;   // 显式关（261202 起默认开）
    LaserMarkingSeparationCUDA sep(p);
    cv::cuda::Stream stream;
    const cv::Mat g = laserScene(88, 255);
    EXPECT_EQ(cv::countNonZero(runSep(sep, g, stream) != refBinary(g, 150)), 0);
}

// 自适应 T 钉死在 150（tMin=cap=150）→ 第①步二值图与固定阈值 150 路径逐位一致
TEST_F(LaserMarkingSepTest, AdaptiveForcedTEqualsFixedPath) {
    const cv::Mat g = laserScene(88, 255);
    cv::cuda::Stream stream;
    LaserMarkingSeparationParams pf; pf.threshold = 150; pf.adaptive.enabled = false;
    LaserMarkingSeparationCUDA sepF(pf);
    const cv::Mat bf = runSep(sepF, g, stream);
    LaserMarkingSeparationParams pa; pa.threshold = 150; pa.adaptive.enabled = true;
    pa.adaptive.tMin = 150.f; pa.adaptive.cap = 150.f; pa.adaptive.emaAlpha = 1.f;
    LaserMarkingSeparationCUDA sepA(pa);
    const cv::Mat ba = runSep(sepA, g, stream);
    EXPECT_EQ(cv::countNonZero(ba != bf), 0);
    AdaptiveThresholdStats st;
    ASSERT_TRUE(sepA.ReadAdaptiveThresholdDiag(st));
    EXPECT_EQ(st.threshold, 150);
    EXPECT_EQ(st.p50, 88);
    EXPECT_EQ(st.p999, 255);              // 圆点内部满值（≥0.1% 像素）
    EXPECT_FALSE(sepF.ReadAdaptiveThresholdDiag(st));   // 未开启 → false
}

// GPU 与 CPU 孪生逐位一致：多尺寸 / stride 1~4 / GpuMat 直输路径
TEST_F(LaserMarkingSepTest, AdaptiveGpuMatchesCpuTwin) {
    struct Case { int w, h; uint8_t bg, lv; int stride; };
    const Case cases[] = {{320, 240, 88, 255, 2}, {320, 240, 4, 120, 2}, {321, 241, 4, 200, 1},
                          {100, 60, 30, 180, 3}, {64, 64, 0, 90, 4}};
    for (const auto& c : cases) {
        cv::Mat g(c.h, c.w, CV_8UC1, cv::Scalar(c.bg));
        cv::rectangle(g, cv::Rect(c.w / 4, 0, 5, c.h), cv::Scalar(c.lv), -1);
        cv::rectangle(g, cv::Rect(2 * c.w / 4, 0, 5, c.h), cv::Scalar(c.lv), -1);
        LaserMarkingSeparationParams p; p.threshold = 150; p.adaptive.enabled = true;
        p.adaptive.stride = c.stride; p.adaptive.emaAlpha = 1.f;
        LaserMarkingSeparationCUDA sep(p);
        cv::cuda::Stream stream;
        runSep(sep, g, stream);
        AdaptiveThresholdStats gpu;
        ASSERT_TRUE(sep.ReadAdaptiveThresholdDiag(gpu)) << "w=" << c.w;
        AdaptiveThresholdState hs;
        const auto cpu = computeAdaptiveThresholdHost(g.ptr<uint8_t>(), g.cols, g.rows, (int)g.step, p.adaptive, hs);
        EXPECT_EQ(gpu.p50, cpu.p50) << "w=" << c.w << " stride=" << c.stride;
        EXPECT_EQ(gpu.p85, cpu.p85) << "w=" << c.w << " stride=" << c.stride;
        EXPECT_EQ(gpu.p999, cpu.p999) << "w=" << c.w << " stride=" << c.stride;
        EXPECT_EQ(gpu.threshold, cpu.threshold) << "w=" << c.w << " stride=" << c.stride;
        EXPECT_FLOAT_EQ(gpu.tRaw, cpu.tRaw);
        EXPECT_FLOAT_EQ(gpu.tSmoothed, cpu.tSmoothed);
        // GpuMat 直输路径同值
        cv::cuda::GpuMat dGray; dGray.upload(g, stream);
        auto r = sep.Execute(dGray, stream);
        stream.waitForCompletion();
        ASSERT_TRUE(r.success) << r.message;
        AdaptiveThresholdStats gpu2;
        ASSERT_TRUE(sep.ReadAdaptiveThresholdDiag(gpu2));
        EXPECT_EQ(gpu2.threshold, cpu.threshold) << "GpuMat path w=" << c.w;
        cv::Mat bin; r.d_step1_binary->download(bin, stream); stream.waitForCompletion();
        EXPECT_EQ(cv::countNonZero(bin != refBinary(g, cpu.threshold)), 0) << "binary w=" << c.w;
    }
}

// warmup 用全零图跑过管线，不得污染 EMA 状态：暗线场景 T_raw=64，若残留 prev=60 会平滑成 61
TEST_F(LaserMarkingSepTest, AdaptiveWarmupDoesNotContaminateFirstFrame) {
    LaserMarkingSeparationParams p; p.threshold = 150; p.adaptive.enabled = true;   // α=0.25 默认
    LaserMarkingSeparationCUDA sep(p);
    sep.Warmup(240, 320);
    cv::cuda::Stream stream;
    const cv::Mat dim = laserScene(4, 120);
    runSep(sep, dim, stream);
    AdaptiveThresholdStats st;
    ASSERT_TRUE(sep.ReadAdaptiveThresholdDiag(st));
    EXPECT_FLOAT_EQ(st.tRaw, 64.f);
    EXPECT_FLOAT_EQ(st.tSmoothed, 64.f);
    EXPECT_EQ(st.threshold, 64);
}

TEST_F(LaserMarkingSepTest, AdaptiveEmaAcrossFrames) {
    // 序列 暗线 → 更亮（差<40 平滑）→ 再亮（继续逼近）→ 亮背景（跳变 ≥40 直取）；GPU 与 CPU EMA 同步演进
    LaserMarkingSeparationParams p; p.threshold = 150; p.adaptive.enabled = true;
    LaserMarkingSeparationCUDA sep(p);
    cv::cuda::Stream stream;
    AdaptiveThresholdState ref;
    auto step = [&](const cv::Mat& g, const char* tag) -> AdaptiveThresholdStats {   // ASSERT_* 宏含 return; → 用 EXPECT
        runSep(sep, g, stream);
        AdaptiveThresholdStats st;
        EXPECT_TRUE(sep.ReadAdaptiveThresholdDiag(st)) << tag;
        const auto cpu = computeAdaptiveThresholdHost(g.ptr<uint8_t>(), g.cols, g.rows, (int)g.step, p.adaptive, ref);
        EXPECT_FLOAT_EQ(st.tRaw, cpu.tRaw) << tag;
        EXPECT_FLOAT_EQ(st.tSmoothed, cpu.tSmoothed) << tag;
        EXPECT_EQ(st.threshold, cpu.threshold) << tag;
        return st;
    };
    const auto s1 = step(laserScene(4, 120), "dim");       // T_raw=64（背景项 4+60 > 0.45·120）
    const auto s2 = step(laserScene(4, 200), "brighter");  // T_raw=90（0.45·200），差 26<40 → 平滑 70.5
    EXPECT_FLOAT_EQ(s1.tRaw, 64.f);
    EXPECT_FLOAT_EQ(s2.tRaw, 90.f);
    EXPECT_NE(s2.tSmoothed, s2.tRaw);                      // 发生了平滑
    EXPECT_FLOAT_EQ(s2.tSmoothed, 70.5f);
    step(laserScene(4, 200), "again");                     // 继续逼近（75.375）
    const auto s4 = step(laserScene(120, 255), "jump");    // 亮背景 120+60=180，差 ≥40 → 直取
    EXPECT_FLOAT_EQ(s4.tRaw, 180.f);
    EXPECT_FLOAT_EQ(s4.tSmoothed, 180.f);
}

TEST_F(LaserMarkingSepTest, AdaptiveSetParamsResetsState) {
    LaserMarkingSeparationParams p; p.threshold = 150; p.adaptive.enabled = true;
    LaserMarkingSeparationCUDA sep(p);
    cv::cuda::Stream stream;
    runSep(sep, laserScene(4, 120), stream);
    runSep(sep, laserScene(4, 200), stream);               // 状态＝平滑值（≠tRaw）
    AdaptiveThresholdStats st;
    ASSERT_TRUE(sep.ReadAdaptiveThresholdDiag(st));
    EXPECT_NE(st.tSmoothed, st.tRaw);
    sep.SetParams(p);                                      // 同参数重设 → 状态回首帧
    runSep(sep, laserScene(4, 200), stream);
    ASSERT_TRUE(sep.ReadAdaptiveThresholdDiag(st));
    EXPECT_FLOAT_EQ(st.tSmoothed, st.tRaw);
}

// 功能：背景 4、线峰 120——固定 150 丢线（激光掩膜为空）；自适应 T=64 救回
TEST_F(LaserMarkingSepTest, AdaptiveRescuesDimLineLostByFixed) {
    const cv::Mat g = laserScene(4, 120);
    cv::cuda::Stream stream;
    LaserMarkingSeparationParams pf; pf.threshold = 150; pf.adaptive.enabled = false;
    LaserMarkingSeparationCUDA sepF(pf);
    auto rf = sepF.Execute(g, stream); stream.waitForCompletion();
    ASSERT_TRUE(rf.success);
    cv::Mat laserF; rf.d_laserMask->download(laserF, stream); stream.waitForCompletion();
    EXPECT_EQ(cv::countNonZero(laserF), 0);
    LaserMarkingSeparationParams pa; pa.threshold = 150; pa.adaptive.enabled = true; pa.adaptive.emaAlpha = 1.f;
    LaserMarkingSeparationCUDA sepA(pa);
    auto ra = sepA.Execute(g, stream); stream.waitForCompletion();
    ASSERT_TRUE(ra.success);
    cv::Mat laserA; ra.d_laserMask->download(laserA, stream); stream.waitForCompletion();
    EXPECT_GT(laserA.at<uint8_t>(120, 82), 0);             // 线中心
    EXPECT_GT(cv::countNonZero(laserA), 300);              // 两条线 × ~200 行
}

// 07 大图捕获路径：EmitPipelineBody 的核序列（含自适应两核）可被捕获进外层图并正确回放
TEST_F(LaserMarkingSepTest, AdaptiveEmitPipelineBodyCapturable) {
    LaserMarkingSeparationParams p; p.threshold = 150; p.adaptive.enabled = true; p.adaptive.emaAlpha = 1.f;
    LaserMarkingSeparationCUDA sep(p);
    sep.Warmup(240, 320);
    const cv::Mat g = laserScene(4, 120);
    cv::cuda::Stream stream;
    cv::cuda::GpuMat dGray; dGray.upload(g, stream);
    const cudaStream_t cs = cv::cuda::StreamAccessor::getStream(stream);
    stream.waitForCompletion();
    ASSERT_EQ(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal), cudaSuccess);
    sep.EmitPipelineBody(dGray, stream);
    cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(cudaStreamEndCapture(cs, &graph), cudaSuccess);
    ASSERT_NE(graph, nullptr);
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), cudaSuccess);
    ASSERT_EQ(cudaGraphLaunch(exec, cs), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(cs), cudaSuccess);
    AdaptiveThresholdStats st;
    ASSERT_TRUE(sep.ReadAdaptiveThresholdDiag(st));
    EXPECT_EQ(st.threshold, 64);
    auto shell = sep.MakeShell();
    ASSERT_TRUE(shell.success);
    cv::Mat bin; shell.d_step1_binary->download(bin, stream); stream.waitForCompletion();
    EXPECT_EQ(cv::countNonZero(bin != refBinary(g, 64)), 0);
    cudaGraphExecDestroy(exec); cudaGraphDestroy(graph);
}

// 261202 产线 config 回归（入库交付 config/，09 测试目标统一注入 JMW_CONFIG_SOURCE_DIR）：
//   基准组与精细组自适应均开（其余键缺省＝设计默认），精细组回退阈值 150、两组形态学参数一致；
//   flat_center_fine（D 帧行模式实例）scanAxis=1 / minRun 8 / segMerge 8——缺此节 D 帧回落列模式（精细扫描失效）
TEST_F(LaserMarkingSepTest, ProductionConfigBaseAndFineAdaptiveOn) {
    const std::string path = std::string(JMW_CONFIG_SOURCE_DIR) + "/fivechain_operators.json";
    std::ifstream f(path);
    if (!f) GTEST_SKIP() << "config 缺席: " << path;
    nlohmann::json cfg; f >> cfg;
    ASSERT_TRUE(cfg.contains("operators"));
    const auto& ops = cfg.at("operators");
    ASSERT_TRUE(ops.contains("mask_separation"));
    auto base = LaserMarkingSeparationParams::fromJson(ops.at("mask_separation"));
    EXPECT_TRUE(base.adaptive.enabled);
    EXPECT_FLOAT_EQ(base.adaptive.k, 0.45f);
    EXPECT_FLOAT_EQ(base.adaptive.margin, 60.f);
    EXPECT_FLOAT_EQ(base.adaptive.marginHigh, 35.f);
    EXPECT_FLOAT_EQ(base.adaptive.cap, 200.f);
    EXPECT_FLOAT_EQ(base.adaptive.tMin, 40.f);
    EXPECT_FLOAT_EQ(base.adaptive.emaAlpha, 0.25f);
    EXPECT_EQ(base.adaptive.stride, 2);
    EXPECT_EQ(base.threshold, 150);
    ASSERT_TRUE(ops.contains("mask_separation_fine"));
    auto fine = LaserMarkingSeparationParams::fromJson(ops.at("mask_separation_fine"));
    EXPECT_TRUE(fine.adaptive.enabled);                 // 261202 精细参数标定：D 帧自适应（→115）最优
    EXPECT_FLOAT_EQ(fine.adaptive.marginHigh, base.adaptive.marginHigh);
    EXPECT_EQ(fine.threshold, 150);                      // 回退阈值（仅 adaptiveThreshold:false 时生效）
    EXPECT_EQ(fine.noiseErodeSize, base.noiseErodeSize);
    EXPECT_EQ(fine.laserKillSize, base.laserKillSize);
    EXPECT_EQ(fine.markerKillSize, base.markerKillSize);
    EXPECT_EQ(fine.laserEdgeDilateSize, base.laserEdgeDilateSize);
    EXPECT_EQ(fine.markingEdgeDilateSize, base.markingEdgeDilateSize);
    EXPECT_EQ(fine.kernelShape, base.kernelShape);
    // flat_center_fine：D 帧行模式（261107 终版设计，261202 标定 minRun 8）
    ASSERT_TRUE(ops.contains("flat_center_fine"));
    auto fcf = calib::FlatCenterParams::fromJson(ops.at("flat_center_fine"));
    EXPECT_EQ(fcf.scanAxis, 1);
    EXPECT_EQ(fcf.minRunLength, 8);
    EXPECT_EQ(fcf.segMergeGap, 8);
    auto fcb = calib::FlatCenterParams::fromJson(ops.at("flat_center"));
    EXPECT_EQ(fcb.scanAxis, 0);                          // 基准组列模式（面片/深孔）
    EXPECT_FLOAT_EQ(fcf.lowThreshold, fcb.lowThreshold); // 其余键同基准
    EXPECT_FLOAT_EQ(fcf.halfRatio, fcb.halfRatio);
    EXPECT_EQ(fcf.plateauMinWidth, fcb.plateauMinWidth);
    EXPECT_EQ(base.adaptive.gridX, 1); EXPECT_EQ(base.adaptive.gridY, 1);   // 261206 分块局部阈值：生产 config 缺省关（打开须人工批准）
    EXPECT_FLOAT_EQ(base.adaptive.marginCref, 0.f);
    EXPECT_EQ(fine.adaptive.gridX, 1); EXPECT_FLOAT_EQ(fine.adaptive.marginCref, 0.f);
}

// 亮而不均匀背景（横向渐变 60→200）：固定 150 把右半边背景当前景，贴着它的激光线被当大块吃掉；自适应（P85 项）救回
TEST_F(LaserMarkingSepTest, AdaptiveBrightNonUniformBackgroundRescuesLines) {
    cv::Mat g(240, 320, CV_8UC1);
    for (int x = 0; x < g.cols; ++x) g.col(x).setTo(cv::Scalar(60 + 140 * x / (g.cols - 1)));
    cv::rectangle(g, cv::Rect(80, 20, 5, 200), cv::Scalar(255), -1);     // 暗区线（背景 ~95）
    cv::rectangle(g, cv::Rect(300, 20, 5, 200), cv::Scalar(255), -1);    // 亮区线（背景 ~191 > 150）
    cv::circle(g, cv::Point(140, 60), 17, cv::Scalar(255), -1);           // 圆点在暗区（背景 ~113），两臂都应进标记点掩膜
    cv::circle(g, cv::Point(140, 190), 17, cv::Scalar(255), -1);
    cv::cuda::Stream stream;
    LaserMarkingSeparationParams pf; pf.threshold = 150; pf.adaptive.enabled = false;
    LaserMarkingSeparationCUDA sepF(pf);
    auto rf = sepF.Execute(g, stream); stream.waitForCompletion();
    ASSERT_TRUE(rf.success) << rf.message;
    cv::Mat laserF, markF;
    rf.d_laserMask->download(laserF, stream); rf.d_markingPointMask->download(markF, stream); stream.waitForCompletion();
    LaserMarkingSeparationParams pa; pa.threshold = 150; pa.adaptive.enabled = true; pa.adaptive.emaAlpha = 1.f;
    LaserMarkingSeparationCUDA sepA(pa);
    auto ra = sepA.Execute(g, stream); stream.waitForCompletion();
    ASSERT_TRUE(ra.success) << ra.message;
    cv::Mat laserA, markA;
    ra.d_laserMask->download(laserA, stream); ra.d_markingPointMask->download(markA, stream); stream.waitForCompletion();
    AdaptiveThresholdStats st;
    ASSERT_TRUE(sepA.ReadAdaptiveThresholdDiag(st));
    EXPECT_GE(st.p85, 175); EXPECT_LE(st.p85, 183);     // 渐变 60..200 的 85% 分位 ≈ 179
    EXPECT_GE(st.threshold, 210);                        // 上沿项 ≈ 214 > 200（亮半边背景最高）
    EXPECT_GT(laserF.at<uint8_t>(120, 82), 0);           // 暗区线：两臂都在
    EXPECT_EQ(laserF.at<uint8_t>(120, 302), 0);          // 亮区线：固定 150 被背景大块吃掉
    EXPECT_GT(laserA.at<uint8_t>(120, 302), 0);          // 亮区线：自适应救回
    EXPECT_GT(laserA.at<uint8_t>(120, 82), 0);
    EXPECT_GT(markF.at<uint8_t>(60, 140), 0);           // 圆点两臂都在标记点掩膜
    EXPECT_GT(markA.at<uint8_t>(60, 140), 0);
    EXPECT_EQ(markA.at<uint8_t>(120, 302), 0);           // 线不进标记点掩膜
}

// 边界帧：全零（T=60，二值全空）与全饱和（背景项 315 → 钳 255，二值全空）均成功
TEST_F(LaserMarkingSepTest, AdaptiveEdgeFramesAllZeroAndSaturated) {
    LaserMarkingSeparationParams p; p.threshold = 150; p.adaptive.enabled = true; p.adaptive.emaAlpha = 1.f;
    LaserMarkingSeparationCUDA sep(p);
    sep.Warmup(240, 320);
    cv::cuda::Stream stream;
    const cv::Mat zero = cv::Mat::zeros(240, 320, CV_8UC1), sat(240, 320, CV_8UC1, cv::Scalar(255));
    for (int k = 0; k < 2; ++k) {
        const cv::Mat& g = k ? sat : zero;
        auto r = sep.Execute(g, stream); stream.waitForCompletion();
        ASSERT_TRUE(r.success) << r.message;
        AdaptiveThresholdStats st;
        ASSERT_TRUE(sep.ReadAdaptiveThresholdDiag(st));
        cv::Mat bin, laser;
        r.d_step1_binary->download(bin, stream); r.d_laserMask->download(laser, stream); stream.waitForCompletion();
        EXPECT_EQ(cv::countNonZero(bin), 0) << "k=" << k;
        EXPECT_EQ(cv::countNonZero(laser), 0) << "k=" << k;
        EXPECT_EQ(st.threshold, k ? 255 : 60) << "k=" << k;
        EXPECT_EQ(st.p85, k ? 255 : 0);
    }
}

// 07 大图路径：EmitPipelineBody 捕获一次、多帧重放（输入拷进固定 GpuMat 再 launch）——EMA 状态在显存里跨帧演进，
// 逐帧与 CPU 孪生（同序列、α=0.25）一致
TEST_F(LaserMarkingSepTest, AdaptiveBigGraphReplayKeepsEmaState) {
    LaserMarkingSeparationParams p; p.threshold = 150; p.adaptive.enabled = true;   // α=0.25 默认
    LaserMarkingSeparationCUDA sep(p);
    sep.Warmup(240, 320);
    cv::cuda::Stream stream;
    const cudaStream_t cs = cv::cuda::StreamAccessor::getStream(stream);
    const std::vector<cv::Mat> frames = { laserScene(4, 120), laserScene(4, 200), laserScene(4, 200), laserScene(120, 255), laserScene(4, 120) };
    std::vector<cv::cuda::GpuMat> d(frames.size());
    for (size_t i = 0; i < frames.size(); ++i) d[i].upload(frames[i], stream);
    stream.waitForCompletion();
    ASSERT_EQ(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal), cudaSuccess);
    sep.EmitPipelineBody(d[0], stream);
    cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(cudaStreamEndCapture(cs, &graph), cudaSuccess);
    ASSERT_NE(graph, nullptr);
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), cudaSuccess);
    AdaptiveThresholdState ref;
    for (size_t i = 0; i < frames.size(); ++i) {
        if (i > 0) d[i].copyTo(d[0], stream);          // 产线口径：帧入驻固定槽后重放图
        ASSERT_EQ(cudaGraphLaunch(exec, cs), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(cs), cudaSuccess);
        AdaptiveThresholdStats st;
        ASSERT_TRUE(sep.ReadAdaptiveThresholdDiag(st)) << "i=" << i;
        const auto cpu = computeAdaptiveThresholdHost(frames[i].ptr<uint8_t>(), frames[i].cols, frames[i].rows, (int)frames[i].step, p.adaptive, ref);
        EXPECT_EQ(st.p50, cpu.p50) << "i=" << i;
        EXPECT_EQ(st.p85, cpu.p85) << "i=" << i;
        EXPECT_EQ(st.p999, cpu.p999) << "i=" << i;
        EXPECT_FLOAT_EQ(st.tRaw, cpu.tRaw) << "i=" << i;
        EXPECT_FLOAT_EQ(st.tSmoothed, cpu.tSmoothed) << "i=" << i;
        EXPECT_EQ(st.threshold, cpu.threshold) << "i=" << i;
        if (i == 1) EXPECT_NE(st.tSmoothed, st.tRaw);                 // 发生了平滑
        if (i == 3) EXPECT_FLOAT_EQ(st.tSmoothed, st.tRaw);           // 亮背景跳变 → 直取
        if (i == 4) EXPECT_FLOAT_EQ(st.tRaw, 64.f);                     // 跳回暗线 → 直取（|64−180|≥40）
    }
    cudaGraphExecDestroy(exec); cudaGraphDestroy(graph);
}

// ============================================================
// 261206 分块局部阈值（设计 docs/plans/2026-12-06-分块局部阈值-design.md §9.1）
// ============================================================
namespace {
// 分块参考二值图：逐像素 定点和 sum > Tfield(x,y)·72900（field＝整数级阈值，行主序）
cv::Mat refBinaryField(const cv::Mat& gray, const std::vector<int>& field) {
    cv::Mat b(gray.size(), CV_8UC1);
    for (int y = 0; y < gray.rows; ++y)
        for (int x = 0; x < gray.cols; ++x)
            b.at<uint8_t>(y, x) = refBlurSum(gray, x, y) > (long long)field[(size_t)y * gray.cols + x] * 72900 ? 255 : 0;
    return b;
}
// 全图逐像素比。261206 起含最左两列/最上两行：此前第①步核在这里有无符号下标回绕（见 Step1BorderUsesReplicatedEdge），
// 旧用例因此只比内部（diffInterior）；修复后参考（复制边界语义）与核全图一致
int diffAll(const cv::Mat& a, const cv::Mat& b) {
    return cv::countNonZero(a != b);
}
} // namespace

TEST_F(LaserMarkingSepTest, TiledKeysJsonRoundtripAndDefaultOff) {
    EXPECT_EQ(params_.adaptive.gridX, 1);
    EXPECT_EQ(params_.adaptive.gridY, 1);
    EXPECT_FLOAT_EQ(params_.adaptive.marginCref, 0.f);
    params_.adaptive.gridX = 6; params_.adaptive.gridY = 5; params_.adaptive.marginCref = 150.f;
    const auto j = params_.toJson();
    EXPECT_EQ(j.at("adaptiveGridX"), 6);
    EXPECT_EQ(j.at("adaptiveGridY"), 5);
    EXPECT_FLOAT_EQ(j.at("adaptiveMarginCref").get<float>(), 150.f);
    const auto restored = LaserMarkingSeparationParams::fromJson(j);
    EXPECT_EQ(restored.adaptive.gridX, 6);
    EXPECT_EQ(restored.adaptive.gridY, 5);
    EXPECT_FLOAT_EQ(restored.adaptive.marginCref, 150.f);
    const auto old = LaserMarkingSeparationParams::fromJson(nlohmann::json{{"threshold", 150}});   // 旧 config：三键缺省
    EXPECT_EQ(old.adaptive.gridX, 1); EXPECT_EQ(old.adaptive.gridY, 1); EXPECT_FLOAT_EQ(old.adaptive.marginCref, 0.f);
    EXPECT_THROW(LaserMarkingSeparationParams::fromJson(nlohmann::json{{"adaptiveGridX", 0}}), std::invalid_argument);
    LaserMarkingSeparationCUDA sep(params_);
    LaserMarkingSeparationParams bad = params_; bad.adaptive.gridX = 17; bad.adaptive.gridY = 17;
    EXPECT_THROW(sep.SetParams(bad), std::invalid_argument);
}

// 1×1（缺省）走现役路径：cref 不生效、逐位等于现状；非分块模式没有分块诊断
TEST_F(LaserMarkingSepTest, GridOneByOneIsLegacyPathAndIgnoresCref) {
    const cv::Mat g = laserScene(88, 255);
    LaserMarkingSeparationParams p0; p0.threshold = 150;
    LaserMarkingSeparationParams p1 = p0; p1.adaptive.marginCref = 150.f;
    LaserMarkingSeparationCUDA sep0(p0), sep1(p1);
    cv::cuda::Stream stream;
    EXPECT_EQ(cv::countNonZero(runSep(sep0, g, stream) != runSep(sep1, g, stream)), 0);
    std::vector<int> tileT; int nX = 0, nY = 0;
    EXPECT_FALSE(sep1.ReadAdaptiveTileThresholds(tileT, nX, nY));
    AdaptiveThresholdStats st;
    EXPECT_TRUE(sep1.ReadAdaptiveThresholdDiag(st));
}

TEST_F(LaserMarkingSepTest, TiledForcedTEqualsFixedPath) {
    const cv::Mat g = laserScene(4, 120);
    LaserMarkingSeparationParams pf; pf.threshold = 150; pf.adaptive.enabled = false;
    LaserMarkingSeparationCUDA sepF(pf);
    cv::cuda::Stream stream;
    const cv::Mat bf = runSep(sepF, g, stream);
    LaserMarkingSeparationParams pa; pa.threshold = 150; pa.adaptive.gridX = 3; pa.adaptive.gridY = 2; pa.adaptive.emaAlpha = 1.f;
    pa.adaptive.tMin = 150.f; pa.adaptive.cap = 150.f; pa.adaptive.margin = 0.f; pa.adaptive.marginHigh = 0.f;
    LaserMarkingSeparationCUDA sepA(pa);
    const cv::Mat ba = runSep(sepA, g, stream);   // 261206 勘误：诊断口读「最近一帧」各块阈值——未出帧/未 warmup 返回 false，须先出帧再读
    std::vector<int> tileT; int nX = 0, nY = 0;
    EXPECT_TRUE(sepA.ReadAdaptiveTileThresholds(tileT, nX, nY));
    ASSERT_EQ(tileT.size(), (size_t)(nX * nY));
    for (int t : tileT) EXPECT_EQ(t, 150);
    EXPECT_EQ(diffAll(ba, bf), 0);
}

// 分块 GPU ≡ CPU 孪生：各块 T 与二值图（全图）逐像素一致；GpuMat 直输路径同值
TEST_F(LaserMarkingSepTest, TiledGpuMatchesCpuTwin) {
    struct Case { int w, h; uint8_t bg, lv; int stride, gx, gy; float cref; };
    const Case cases[] = {
        {320, 240, 4, 120, 2, 6, 5, 0.f}, {320, 240, 4, 200, 1, 2, 2, 150.f}, {321, 241, 88, 255, 2, 3, 2, 150.f},
        {100, 60, 30, 180, 4, 4, 3, 150.f}, {64, 64, 0, 90, 2, 8, 8, 150.f}, {240, 320, 120, 255, 2, 16, 16, 0.f},
    };
    for (const auto& c : cases) {
        cv::Mat g(c.h, c.w, CV_8UC1, cv::Scalar(c.bg));
        cv::rectangle(g, cv::Rect(c.w / 4, 0, 5, c.h), cv::Scalar(c.lv), -1);
        cv::rectangle(g, cv::Rect(2 * c.w / 4, 0, 5, c.h), cv::Scalar(c.lv), -1);
        cv::circle(g, cv::Point(c.w / 2, c.h / 2), std::max(3, std::min(17, c.h / 4)), cv::Scalar(c.lv), -1);
        LaserMarkingSeparationParams p; p.threshold = 150; p.adaptive.enabled = true;
        p.adaptive.stride = c.stride; p.adaptive.emaAlpha = 1.f;
        p.adaptive.gridX = c.gx; p.adaptive.gridY = c.gy; p.adaptive.marginCref = c.cref;
        LaserMarkingSeparationCUDA sep(p);
        cv::cuda::Stream stream;
        const cv::Mat bin = runSep(sep, g, stream);
        std::vector<int> tileT; int nX = 0, nY = 0;
        ASSERT_TRUE(sep.ReadAdaptiveTileThresholds(tileT, nX, nY)) << "w=" << c.w;
        std::vector<int> field((size_t)c.w * c.h);
        AdaptiveThresholdState hs;
        const auto cpu = computeAdaptiveThresholdFieldHost(g.ptr<uint8_t>(), c.w, c.h, (int)g.step, p.adaptive, hs, field.data());
        ASSERT_EQ(nX, cpu.nX); ASSERT_EQ(nY, cpu.nY);
        ASSERT_EQ(tileT.size(), cpu.Tq.size());
        // 261206 勘误：诊断口返回钳到 255 的生效阈值（同二值化核、同 ReadAdaptiveThresholdDiag）；CPU 孪生 Tq 不钳（P85+35 可超 255）
        for (size_t t = 0; t < tileT.size(); ++t) EXPECT_EQ(tileT[t], std::min(255, (cpu.Tq[t] + 8) >> 4)) << "w=" << c.w << " tile=" << t;
        EXPECT_EQ(diffAll(bin, refBinaryField(g, field)), 0) << "w=" << c.w << " stride=" << c.stride;
        cv::cuda::GpuMat dGray; dGray.upload(g, stream);
        auto r = sep.Execute(dGray, stream);
        stream.waitForCompletion();
        ASSERT_TRUE(r.success) << r.message;
        cv::Mat bin2; r.d_step1_binary->download(bin2, stream); stream.waitForCompletion();
        EXPECT_EQ(diffAll(bin2, refBinaryField(g, field)), 0) << "GpuMat path w=" << c.w;
    }
}

// 行为用例：暗区暗点（峰值 90）＋小面积亮块（背景 150，内含亮线）
//   全局：暗圆点占 1.4%、暗背景 83.8% → 85% 分位落在圆点灰度 → 背景上沿项 90+35=125 > 90 → 暗点整点丢；
//         亮块 150 > 125 → 背景漏成前景，把里面的线吃掉
//   分块 2×2＋cref=150：暗块阈值落到 40.5（圆点处插值后 57）→ 暗点保留；亮块阈值 185~210 > 150 → 不漏，线保住
//   （预期已用 Python 精确参考＋产线级联仿真核对）
TEST_F(LaserMarkingSepTest, TiledRescuesDimMarkerAndStopsBrightLeak) {
    cv::Mat g(256, 256, CV_8UC1, cv::Scalar(4));
    cv::circle(g, cv::Point(80, 128), 17, cv::Scalar(90), -1);
    cv::rectangle(g, cv::Rect(200, 10, 40, 236), cv::Scalar(150), -1);
    cv::rectangle(g, cv::Rect(215, 10, 5, 236), cv::Scalar(255), -1);
    auto run = [&](const LaserMarkingSeparationParams& p, cv::Mat& bin, cv::Mat& laser, cv::Mat& mark) {
        LaserMarkingSeparationCUDA sep(p);
        cv::cuda::Stream stream;
        auto r = sep.Execute(g, stream);
        stream.waitForCompletion();
        ASSERT_TRUE(r.success) << r.message;
        r.d_step1_binary->download(bin, stream);
        r.d_laserMask->download(laser, stream);
        r.d_markingPointMask->download(mark, stream);
        stream.waitForCompletion();
    };
    LaserMarkingSeparationParams pg; pg.adaptive.emaAlpha = 1.f;                 // 全局（缺省 1×1）
    LaserMarkingSeparationParams pt = pg; pt.adaptive.gridX = 2; pt.adaptive.gridY = 2; pt.adaptive.marginCref = 150.f;
    cv::Mat binG, laserG, markG, binT, laserT, markT;
    run(pg, binG, laserG, markG);
    run(pt, binT, laserT, markT);
    EXPECT_EQ(binG.at<uint8_t>(128, 80), 0);        // 全局：暗点整点丢
    EXPECT_EQ(markG.at<uint8_t>(128, 80), 0);
    EXPECT_GT(binG.at<uint8_t>(100, 220), 0);       // 全局：亮块背景漏成前景
    EXPECT_EQ(laserG.at<uint8_t>(100, 217), 0);     //           里面的线被大块吃掉
    EXPECT_GT(markT.at<uint8_t>(128, 80), 0);       // 分块：暗点进标志点掩膜
    EXPECT_EQ(binT.at<uint8_t>(100, 220), 0);       // 分块：亮块不漏
    EXPECT_GT(laserT.at<uint8_t>(100, 217), 0);     //        线保住
}

// warmup 的全零图不得污染各块状态：首帧各块 T 与 CPU 孪生（全新状态）一致
TEST_F(LaserMarkingSepTest, TiledWarmupDoesNotContaminateFirstFrame) {
    LaserMarkingSeparationParams p; p.adaptive.gridX = 3; p.adaptive.gridY = 2; p.adaptive.marginCref = 150.f;   // α=0.25
    LaserMarkingSeparationCUDA sep(p);
    sep.Warmup(240, 320);
    cv::cuda::Stream stream;
    const cv::Mat g = laserScene(4, 120);
    runSep(sep, g, stream);
    std::vector<int> tileT; int nX = 0, nY = 0;
    ASSERT_TRUE(sep.ReadAdaptiveTileThresholds(tileT, nX, nY));
    std::vector<int> field(g.total());
    AdaptiveThresholdState hs;
    const auto cpu = computeAdaptiveThresholdFieldHost(g.ptr<uint8_t>(), g.cols, g.rows, (int)g.step, p.adaptive, hs, field.data());
    ASSERT_EQ(tileT.size(), cpu.Tq.size());
    for (size_t t = 0; t < tileT.size(); ++t) EXPECT_EQ(tileT[t], (cpu.Tq[t] + 8) >> 4) << "tile=" << t;
}

// 07 大图路径：EmitPipelineBody 捕获一次、多帧重放——各块 EMA 在显存里跨帧演进，逐帧与 CPU 孪生一致
TEST_F(LaserMarkingSepTest, TiledBigGraphReplayKeepsTileEma) {
    LaserMarkingSeparationParams p; p.threshold = 150; p.adaptive.gridX = 2; p.adaptive.gridY = 2; p.adaptive.marginCref = 150.f;
    LaserMarkingSeparationCUDA sep(p);
    sep.Warmup(240, 320);
    cv::cuda::Stream stream;
    const cudaStream_t cs = cv::cuda::StreamAccessor::getStream(stream);
    const std::vector<cv::Mat> frames = {laserScene(4, 120), laserScene(4, 200), laserScene(120, 255), laserScene(4, 120)};
    std::vector<cv::cuda::GpuMat> d(frames.size());
    for (size_t i = 0; i < frames.size(); ++i) d[i].upload(frames[i], stream);
    stream.waitForCompletion();
    ASSERT_EQ(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal), cudaSuccess);
    sep.EmitPipelineBody(d[0], stream);
    cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(cudaStreamEndCapture(cs, &graph), cudaSuccess);
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), cudaSuccess);
    AdaptiveThresholdState ref;
    std::vector<int> field;                     // 最后一帧的参考阈值场（循环内赋值；循环后不要再推进 ref）
    for (size_t i = 0; i < frames.size(); ++i) {
        if (i > 0) d[i].copyTo(d[0], stream);
        ASSERT_EQ(cudaGraphLaunch(exec, cs), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(cs), cudaSuccess);
        std::vector<int> tileT; int nX = 0, nY = 0;
        ASSERT_TRUE(sep.ReadAdaptiveTileThresholds(tileT, nX, nY)) << "i=" << i;
        field.assign(frames[i].total(), 0);
        const auto cpu = computeAdaptiveThresholdFieldHost(frames[i].ptr<uint8_t>(), frames[i].cols, frames[i].rows,
                                                           (int)frames[i].step, p.adaptive, ref, field.data());
        ASSERT_EQ(tileT.size(), cpu.Tq.size()) << "i=" << i;
        for (size_t t = 0; t < tileT.size(); ++t) EXPECT_EQ(tileT[t], (cpu.Tq[t] + 8) >> 4) << "i=" << i << " tile=" << t;
    }
    cv::Mat bin; sep.MakeShell().d_step1_binary->download(bin, stream); stream.waitForCompletion();
    EXPECT_EQ(diffAll(bin, refBinaryField(frames.back(), field)), 0);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
}

// ============================================================
// 261206 实验·两尺度阈值（线峰项/余量权重用小块峰值；共用层用例见 core/common/tests/test_adaptive_threshold.cpp）
// ============================================================
TEST_F(LaserMarkingSepTest, TwoScaleKeysJsonRoundtripAndDefaultOff) {
    EXPECT_EQ(params_.adaptive.peakCell, 0);
    EXPECT_EQ(params_.adaptive.peakPermille, 990);
    EXPECT_EQ(params_.adaptive.peakProminence, 40);
    EXPECT_EQ(params_.adaptive.peakShadow, 60);
    const auto j0 = params_.toJson();
    EXPECT_EQ(j0.at("adaptivePeakCell"), 0);
    EXPECT_EQ(j0.at("adaptivePeakPermille"), 990);
    EXPECT_EQ(j0.at("adaptivePeakProminence"), 40);
    EXPECT_EQ(j0.at("adaptivePeakShadow"), 60);
    params_.adaptive.peakCell = 16; params_.adaptive.peakPermille = 999;
    params_.adaptive.peakProminence = 30; params_.adaptive.peakShadow = 45;
    const auto restored = LaserMarkingSeparationParams::fromJson(params_.toJson());
    EXPECT_EQ(restored.adaptive.peakCell, 16);
    EXPECT_EQ(restored.adaptive.peakPermille, 999);
    EXPECT_EQ(restored.adaptive.peakProminence, 30);
    EXPECT_EQ(restored.adaptive.peakShadow, 45);
    const auto old = LaserMarkingSeparationParams::fromJson(nlohmann::json{{"threshold", 150}});   // 旧 config：四键缺省
    EXPECT_EQ(old.adaptive.peakCell, 0); EXPECT_EQ(old.adaptive.peakPermille, 990);
    EXPECT_EQ(old.adaptive.peakProminence, 40); EXPECT_EQ(old.adaptive.peakShadow, 60);
    EXPECT_THROW(LaserMarkingSeparationParams::fromJson(nlohmann::json{{"adaptivePeakCell", 24}}), std::invalid_argument);
    EXPECT_THROW(LaserMarkingSeparationParams::fromJson(nlohmann::json{{"adaptivePeakPermille", 0}}), std::invalid_argument);
    LaserMarkingSeparationCUDA sep(params_);
    LaserMarkingSeparationParams bad = params_; bad.adaptive.peakProminence = 256;
    EXPECT_THROW(sep.SetParams(bad), std::invalid_argument);
}

// 关闭（缺省）：没有小块诊断；分块诊断照常（＝定稿 C 的行为）
TEST_F(LaserMarkingSepTest, TwoScaleOffHasNoCells) {
    LaserMarkingSeparationParams p; p.adaptive.gridX = 3; p.adaptive.gridY = 2; p.adaptive.marginCref = 150.f;
    LaserMarkingSeparationCUDA sep(p);
    cv::cuda::Stream stream;
    runSep(sep, laserScene(4, 120), stream);
    std::vector<int> cellT; int nX = 0, nY = 0;
    EXPECT_FALSE(sep.ReadAdaptiveCellThresholds(cellT, nX, nY));
    std::vector<int> tileT;
    EXPECT_TRUE(sep.ReadAdaptiveTileThresholds(tileT, nX, nY));
}

// 两尺度 GPU ≡ CPU 孪生：各小块 T 与二值图（全图）逐像素一致；GpuMat 直输路径同值；每例先 Warmup 再出帧（首帧、无时域状态：α=1）
//   261206 代码审查后补两例：{321,241}＝直方图线程块 11×8、x=10 整块在图外（小块边长 16 时曾被钳到末列小块、就地写出峰值 0，
//   与真块竞态——见 adaptive_threshold.h 的 atHistBlockIsSolo）；{322,242}＝末行/末列小块各多 1 个样本、跨两个线程块
//   （峰值核「先末列含角块、再末行不含角块」的块号映射）。右缘的亮条让末列小块确有降阈值动作，错与对才比得出来。
TEST_F(LaserMarkingSepTest, TwoScaleGpuMatchesCpuTwin) {
    struct Case { int w, h; uint8_t bg, lv; int stride, gx, gy, cell, pm; };
    const Case cases[] = {
        {320, 240, 4, 120, 2, 6, 5, 16, 990}, {320, 240, 4, 200, 2, 1, 1, 16, 999}, {321, 241, 88, 255, 2, 3, 2, 32, 990},
        {100, 60, 30, 180, 4, 4, 3, 16, 950}, {64, 64, 0, 90, 1, 2, 2, 16, 999}, {240, 320, 120, 255, 3, 2, 2, 48, 990},
        {321, 241, 20, 255, 2, 1, 1, 16, 990}, {322, 242, 20, 255, 2, 2, 2, 16, 990},
    };
    for (const auto& c : cases) {
        cv::Mat g(c.h, c.w, CV_8UC1, cv::Scalar(c.bg));
        cv::rectangle(g, cv::Rect(c.w / 4, 0, 5, c.h), cv::Scalar(c.lv), -1);
        cv::rectangle(g, cv::Rect(2 * c.w / 4, 0, 5, c.h), cv::Scalar(c.lv), -1);
        cv::rectangle(g, cv::Rect(c.w - 21, 0, 5, c.h), cv::Scalar(c.lv), -1);          // 右缘亮条：末列小块有降阈值动作
        cv::circle(g, cv::Point(c.w / 2, c.h / 2), std::max(3, std::min(17, c.h / 4)), cv::Scalar(c.lv), -1);
        LaserMarkingSeparationParams p; p.threshold = 150; p.adaptive.enabled = true;
        p.adaptive.stride = c.stride; p.adaptive.emaAlpha = 1.f;
        p.adaptive.gridX = c.gx; p.adaptive.gridY = c.gy; p.adaptive.marginCref = 150.f;
        p.adaptive.peakCell = c.cell; p.adaptive.peakPermille = c.pm;
        LaserMarkingSeparationCUDA sep(p);
        sep.Warmup(c.h, c.w);
        cv::cuda::Stream stream;
        const cv::Mat bin = runSep(sep, g, stream);
        std::vector<int> cellT; int nX = 0, nY = 0;
        ASSERT_TRUE(sep.ReadAdaptiveCellThresholds(cellT, nX, nY)) << "w=" << c.w;
        AdaptiveThresholdStats diag;
        EXPECT_FALSE(sep.ReadAdaptiveThresholdDiag(diag)) << "w=" << c.w;              // 两尺度下大块 1×1 也走分块路径：整帧诊断口须返回 false
        std::vector<int> field((size_t)c.w * c.h);
        AdaptiveThresholdState hs;
        const auto cpu = computeAdaptiveThresholdFieldHost(g.ptr<uint8_t>(), c.w, c.h, (int)g.step, p.adaptive, hs, field.data());
        ASSERT_EQ(nX, cpu.cNX); ASSERT_EQ(nY, cpu.cNY);
        ASSERT_EQ(cellT.size(), cpu.cq.size());
        for (size_t t = 0; t < cellT.size(); ++t) EXPECT_EQ(cellT[t], std::min(255, (cpu.cq[t] + 8) >> 4)) << "w=" << c.w << " cell=" << t;
        EXPECT_EQ(diffAll(bin, refBinaryField(g, field)), 0) << "w=" << c.w << " stride=" << c.stride;
        cv::cuda::GpuMat dGray; dGray.upload(g, stream);
        auto r = sep.Execute(dGray, stream);
        stream.waitForCompletion();
        ASSERT_TRUE(r.success) << r.message;
        cv::Mat bin2; r.d_step1_binary->download(bin2, stream); stream.waitForCompletion();
        EXPECT_EQ(diffAll(bin2, refBinaryField(g, field)), 0) << "GpuMat path w=" << c.w;
    }
}

// 行为用例（算子级）：一条亮线和一个暗圆点同在一个大块（1×1）里、相隔超过一个小块
//   单尺度：大块 P99.9 被亮线撑到 255 → 线峰项 0.45·255≈115 → 暗圆点（峰值 70）进不了标志点掩膜
//   两尺度（小块 16 个样本＝32px；缺省 P99/显著 40/阴影 60）：圆点所在的小块显著、不在阴影里 → 阈值落到下限 40 → 进标志点掩膜；
//                                                          亮线所在小块阈值不变 → 仍在激光掩膜
TEST_F(LaserMarkingSepTest, TwoScaleRescuesDimMarkerBesideBrightLine) {
    cv::Mat g(256, 512, CV_8UC1, cv::Scalar(10));
    cv::rectangle(g, cv::Rect(60, 0, 6, 256), cv::Scalar(255), -1);
    cv::circle(g, cv::Point(360, 128), 17, cv::Scalar(70), -1);
    auto run = [&](const LaserMarkingSeparationParams& p, cv::Mat& bin, cv::Mat& laser, cv::Mat& mark) {
        LaserMarkingSeparationCUDA sep(p);
        cv::cuda::Stream stream;
        auto r = sep.Execute(g, stream);
        stream.waitForCompletion();
        ASSERT_TRUE(r.success) << r.message;
        r.d_step1_binary->download(bin, stream);
        r.d_laserMask->download(laser, stream);
        r.d_markingPointMask->download(mark, stream);
        stream.waitForCompletion();
    };
    LaserMarkingSeparationParams p0; p0.adaptive.emaAlpha = 1.f; p0.adaptive.marginCref = 150.f;   // 单尺度（1×1＋cref）
    LaserMarkingSeparationParams p1 = p0; p1.adaptive.peakCell = 16;                              // 两尺度
    cv::Mat bin0, laser0, mark0, bin1, laser1, mark1;
    run(p0, bin0, laser0, mark0);
    run(p1, bin1, laser1, mark1);
    EXPECT_EQ(bin0.at<uint8_t>(128, 360), 0);       // 单尺度：暗圆点过不了阈
    EXPECT_EQ(mark0.at<uint8_t>(128, 360), 0);
    EXPECT_GT(bin1.at<uint8_t>(128, 360), 0);       // 两尺度：暗圆点过阈
    EXPECT_GT(mark1.at<uint8_t>(128, 360), 0);      //        进标志点掩膜
    EXPECT_GT(laser1.at<uint8_t>(128, 62), 0);      // 亮线仍在激光掩膜（两尺度）
    EXPECT_GT(laser0.at<uint8_t>(128, 62), 0);      // （单尺度）
    EXPECT_EQ(mark1.at<uint8_t>(128, 62), 0);       // 亮线不进标志点掩膜
    EXPECT_EQ(mark0.at<uint8_t>(128, 62), 0);
}

// 07 大图路径：两尺度下 EmitPipelineBody 捕获一次、多帧重放——各小块 EMA 在显存里跨帧演进，逐帧与 CPU 孪生一致
TEST_F(LaserMarkingSepTest, TwoScaleBigGraphReplayKeepsCellEma) {
    LaserMarkingSeparationParams p; p.threshold = 150; p.adaptive.gridX = 2; p.adaptive.gridY = 2;
    p.adaptive.marginCref = 150.f; p.adaptive.peakCell = 16;                                       // α=0.25
    LaserMarkingSeparationCUDA sep(p);
    sep.Warmup(240, 320);
    cv::cuda::Stream stream;
    const cudaStream_t cs = cv::cuda::StreamAccessor::getStream(stream);
    const std::vector<cv::Mat> frames = {laserScene(4, 120), laserScene(4, 200), laserScene(120, 255), laserScene(4, 120)};
    std::vector<cv::cuda::GpuMat> d(frames.size());
    for (size_t i = 0; i < frames.size(); ++i) d[i].upload(frames[i], stream);
    stream.waitForCompletion();
    ASSERT_EQ(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal), cudaSuccess);
    sep.EmitPipelineBody(d[0], stream);
    cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(cudaStreamEndCapture(cs, &graph), cudaSuccess);
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), cudaSuccess);
    AdaptiveThresholdState ref;
    std::vector<int> field;                     // 最后一帧的参考阈值场
    for (size_t i = 0; i < frames.size(); ++i) {
        if (i > 0) d[i].copyTo(d[0], stream);
        ASSERT_EQ(cudaGraphLaunch(exec, cs), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(cs), cudaSuccess);
        std::vector<int> cellT; int nX = 0, nY = 0;
        ASSERT_TRUE(sep.ReadAdaptiveCellThresholds(cellT, nX, nY)) << "i=" << i;
        field.assign(frames[i].total(), 0);
        const auto cpu = computeAdaptiveThresholdFieldHost(frames[i].ptr<uint8_t>(), frames[i].cols, frames[i].rows,
                                                           (int)frames[i].step, p.adaptive, ref, field.data());
        ASSERT_EQ(nX, cpu.cNX); ASSERT_EQ(nY, cpu.cNY);
        ASSERT_EQ(cellT.size(), cpu.cq.size()) << "i=" << i;
        for (size_t t = 0; t < cellT.size(); ++t) EXPECT_EQ(cellT[t], std::min(255, (cpu.cq[t] + 8) >> 4)) << "i=" << i << " cell=" << t;
    }
    cv::Mat bin; sep.MakeShell().d_step1_binary->download(bin, stream); stream.waitForCompletion();
    EXPECT_EQ(diffAll(bin, refBinaryField(frames.back(), field)), 0);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
}

// 换图像尺寸：小块网格变了 → 小块平滑状态回首帧（与全新实例逐位同），不残留上一尺寸的状态
//   （大块状态在尺寸变化时是否重置是既有挂账、由人定——本用例取两帧大块原始阈值相同的内容，只考核小块：
//    第一帧后各小块状态都是 67/68/70；第二帧暗圆点所在小块原始阈值 40，与之相差不到跳变门限 40 → 走平滑路径：
//    不重置会得到 60 上下，重置得到 40）
TEST_F(LaserMarkingSepTest, TwoScaleSizeChangeResetsCellState) {
    LaserMarkingSeparationParams p; p.threshold = 150; p.adaptive.marginCref = 150.f; p.adaptive.peakCell = 16;   // 1×1 大块，α=0.25
    cv::Mat a(240, 320, CV_8UC1, cv::Scalar(10));                   // 320×240 → 160×120 样本 → 小块 10×7
    cv::rectangle(a, cv::Rect(60, 0, 6, 240), cv::Scalar(150), -1);
    cv::Mat b(242, 322, CV_8UC1, cv::Scalar(10));                   // 322×242 → 161×121 样本 → 小块 10×7（末块各多 1 个样本）
    cv::rectangle(b, cv::Rect(60, 0, 6, 242), cv::Scalar(150), -1);
    cv::circle(b, cv::Point(260, 120), 15, cv::Scalar(80), -1);    // 暗圆点：占全帧 0.9%，不改整帧分位；所在小块 (8,3) 降阈值
    LaserMarkingSeparationCUDA sep(p);
    cv::cuda::Stream stream;
    runSep(sep, a, stream);
    runSep(sep, b, stream);
    std::vector<int> cellT; int nX = 0, nY = 0;
    ASSERT_TRUE(sep.ReadAdaptiveCellThresholds(cellT, nX, nY));
    ASSERT_EQ(nX, 10); ASSERT_EQ(nY, 7);
    LaserMarkingSeparationCUDA fresh(p);
    fresh.Warmup(242, 322);
    runSep(fresh, b, stream);
    std::vector<int> cellF; int fX = 0, fY = 0;
    ASSERT_TRUE(fresh.ReadAdaptiveCellThresholds(cellF, fX, fY));
    ASSERT_EQ(cellT.size(), cellF.size());
    for (size_t i = 0; i < cellT.size(); ++i) EXPECT_EQ(cellT[i], cellF[i]) << "cell=" << i;
    EXPECT_EQ(cellF[3 * 10 + 8], 40);                              // 区分力：全新实例在该小块确实降到下限
    EXPECT_GE(cellF[0], 67);                                       //             纯背景小块取大块阈值（线峰项 0.45·150=67.5）
}

// 换图像尺寸后块网格变了（块数不变、跨度不同）→ 各大块平滑状态回首帧，与全新实例逐位同（同 HostFieldTileStateResetsWhenGridChanges）
//   尺寸 A（256×256，背景 10）连出两帧后换尺寸 B（260×260，背景 30）：左列块原始阈值 54→66，差 12 < 跳变门限 40 →
//   沿用旧状态会平滑成 57；正确行为是直取 66
TEST_F(LaserMarkingSepTest, TiledSizeChangeResetsTileState) {
    LaserMarkingSeparationParams p; p.threshold = 150; p.adaptive.gridX = 2; p.adaptive.gridY = 2; p.adaptive.marginCref = 150.f;
    cv::Mat a(256, 256, CV_8UC1, cv::Scalar(10));
    cv::rectangle(a, cv::Rect(30, 0, 6, 256), cv::Scalar(120), -1);
    cv::Mat b(260, 260, CV_8UC1, cv::Scalar(30));
    cv::rectangle(b, cv::Rect(30, 0, 6, 260), cv::Scalar(120), -1);
    LaserMarkingSeparationCUDA sep(p);
    cv::cuda::Stream stream;
    runSep(sep, a, stream);
    runSep(sep, a, stream);
    runSep(sep, b, stream);
    std::vector<int> tileT; int nX = 0, nY = 0;
    ASSERT_TRUE(sep.ReadAdaptiveTileThresholds(tileT, nX, nY));
    LaserMarkingSeparationCUDA fresh(p);
    fresh.Warmup(260, 260);
    runSep(fresh, b, stream);
    std::vector<int> tileF; int fX = 0, fY = 0;
    ASSERT_TRUE(fresh.ReadAdaptiveTileThresholds(tileF, fX, fY));
    ASSERT_EQ(nX, 2); ASSERT_EQ(nY, 2);
    ASSERT_EQ(tileT.size(), 4u);
    for (size_t i = 0; i < tileT.size(); ++i) EXPECT_EQ(tileT[i], tileF[i]) << "tile=" << i;
    EXPECT_EQ(tileF[0], 66);                                       // 区分力：全新实例左列块直取 66
    EXPECT_EQ(tileF[2], 66);
}
#endif // WITH_CUDA_TESTS
