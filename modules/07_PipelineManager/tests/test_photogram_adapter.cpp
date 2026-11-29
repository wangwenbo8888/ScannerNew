// test_photogram_adapter.cpp —— Task 9 适配层门（TDD）
//
// 用例矩阵：
//   1. 注入假核心：start → 完成 → 结果回调收到 PhotogramResult → isRunning 复位
//   2. 取消：cancel 先置位 → run 快速失败；检测段逐图中止（真链最小目录 +
//      进度回调里置取消 → PhotogramCancelled 路径）
//   3. 事件上报：configure 接 EventBus → 假核心成功 → 1810 完成（Info）
//   4. 端到端最小目录（真链）：2 张空白 PNG → 检测 0 点 → 重建不成网 →
//      converged=false 失败路径（管线全链贯通、不抛、事件 1811、状态复位）
//   5. stop() 幂等；未 attach 时 start 拒绝
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "base/EventBus.h"
#include "pipelines/photogram/PhotogrammetryAdapter.h"

namespace fs = std::filesystem;

namespace {

/// 1×1 8bit 灰度 PNG 固定字节序列（检测自然 0 点；仅验证管线贯通）
void writeBlankPng(const fs::path& p) {
    static const unsigned char kPng1x1[] = {
        0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D,
        0x49, 0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
        0x08, 0x00, 0x00, 0x00, 0x00, 0x3A, 0x7E, 0x9B, 0x55, 0x00, 0x00, 0x00,
        0x0A, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9C, 0x63, 0x00, 0x01, 0x00, 0x00,
        0x05, 0x00, 0x01, 0x0D, 0x0A, 0x2D, 0xB4, 0x00, 0x00, 0x00, 0x00, 0x49,
        0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82};
    std::ofstream f(p, std::ios::binary);
    f.write(reinterpret_cast<const char*>(kPng1x1), sizeof(kPng1x1));
}

std::string makeBlankPhotoDir(const std::string& name) {
    const auto dir = fs::temp_directory_path() / name;
    fs::create_directories(dir);
    writeBlankPng(dir / "blank_a.png");
    writeBlankPng(dir / "blank_b.png");
    return dir.string();
}

/// 带双标尺的临时配置（缺档默认无标尺——适配层拒跑；测试自带注册表）
std::string makeBarConfig(const std::string& name) {
    const auto p = fs::temp_directory_path() / name;
    std::ofstream f(p, std::ios::binary);
    f << R"({"scaleBars": [
        {"idA": 139, "idB": 45, "distMm": 318.0},
        {"idA": 175, "idB": 152, "distMm": 265.0}
    ]})";
    return p.string();
}

}  // namespace

using Scanner::pipeline::PhotogrammetryAdapter;
using Scanner::pipeline::CancelToken;
using Scanner::pipeline::ProgressCb;

TEST(PhotogramAdapter, FakeCoreLifecycleAndResultSink) {
    PhotogrammetryAdapter a(PhotogrammetryAdapter::Config{
        makeBarConfig("jmw_photogram_bars_fake.json"), 6});
    std::atomic<int> gotResult{0};
    calib::PhotogramResult captured;

    a.setResultSink([&](const calib::PhotogramResult& r) {
        captured = r;
        gotResult.fetch_add(1);
    });
    // 假核心：报进度（判空——后台线程传空进度回调）→ 产出 converged 结果
    a.setTestCoreFn([](const calib::PhotogramConfig&, const std::string& dir,
                       const ProgressCb& cb, CancelToken&) {
        if (cb) cb(10, "阶段一");
        if (cb) cb(90, "阶段二");
        calib::PhotogramResult r;
        r.converged = true;
        r.rms2dPx = 0.42;
        (void)dir;
        return r;
    });
    a.attachPhotoDir("X:/虚拟目录");
    ASSERT_TRUE(a.start().success);
    for (int i = 0; i < 400 && gotResult.load() == 0; ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    a.stop();   // join
    ASSERT_EQ(gotResult.load(), 1) << "完成回调未触发";
    EXPECT_TRUE(captured.converged);
    EXPECT_DOUBLE_EQ(captured.rms2dPx, 0.42);
    EXPECT_FALSE(a.isRunning());
    a.stop();   // 幂等
}

TEST(PhotogramAdapter, StartWithoutDirRejected) {
    PhotogrammetryAdapter a;
    const auto res = a.start();
    EXPECT_FALSE(res.success);
}

TEST(PhotogramAdapter, CancelBeforeRunFailsFast) {
    PhotogrammetryAdapter a;
    CancelToken cancel;
    cancel.cancel();
    const auto res = a.run("X:/任意", ProgressCb{}, cancel);
    EXPECT_FALSE(res.success);
    EXPECT_FALSE(a.isRunning());
}

TEST(PhotogramAdapter, EndToEndMinimalDirFailsGracefully) {
    // 真链：2 张空白 PNG → 检测 0 点 → 重建不成网 → converged=false 失败路径
    const std::string dir = makeBlankPhotoDir("jmw_photogram_blank");
    PhotogrammetryAdapter a(PhotogrammetryAdapter::Config{
        makeBarConfig("jmw_photogram_bars.json"), 6});   // 缺省配置无标尺——自带注册表
    std::vector<int> percents;
    CancelToken cancel;
    const auto res = a.run(dir,
                           [&](int pct, const std::string&) { percents.push_back(pct); },
                           cancel);
    EXPECT_FALSE(res.success) << "空白照片不得收敛";
    EXPECT_FALSE(a.isRunning());
    EXPECT_FALSE(a.lastResult().converged);
    ASSERT_FALSE(percents.empty());
    EXPECT_EQ(percents.front(), 1);      // 配置段起点
    EXPECT_GE(percents.back(), 95);      // 走完上报链（失败也完整）
}

TEST(PhotogramAdapter, DetectCancelAbortsBatch) {
    // 检测段逐图中止：真链检测 + 检测进度回调里置取消 → 第 1 图后中止
    const std::string dir = makeBlankPhotoDir("jmw_photogram_cancel");
    PhotogrammetryAdapter a(PhotogrammetryAdapter::Config{
        makeBarConfig("jmw_photogram_bars.json"), 6});
    CancelToken cancel;
    int calls = 0;
    const auto res = a.run(dir,
                           [&](int, const std::string& stage) {
                               ++calls;
                               if (calls == 2) cancel.cancel();   // 检测头回调后
                               (void)stage;
                           },
                           cancel);
    EXPECT_FALSE(res.success);
    // 3 次回调＝[配置, 检测头, 第 1 图]——第 2 图不再处理
    EXPECT_EQ(calls, 3) << "检测第 1 图后即中止";
    EXPECT_FALSE(a.isRunning());
}

TEST(PhotogramAdapter, EventBusCompletionReporting) {
    // 事件上报：configure 接 EventBus → 假核心成功 → 1810 完成（Info）
    // 等完成事件再 stop（stop=cancel+join，先 stop 会以取消竞态收场）
    Scanner::infra::EventBus bus;
    std::mutex evtMtx;
    std::vector<Scanner::Event> events;
    const auto sub = bus.subscribeAll([&](const Scanner::Event& e) {
        if (e.sourceId != Scanner::pipeline::kPipelineEventSourceId) return;
        std::lock_guard<std::mutex> lk(evtMtx);
        events.push_back(e);
    });

    PhotogrammetryAdapter a(PhotogrammetryAdapter::Config{
        makeBarConfig("jmw_photogram_bars_evt.json"), 6});
    Scanner::pipeline::PipelineDeps deps;
    deps.eventBus = &bus;
    ASSERT_TRUE(a.configure(deps).success);
    a.setTestCoreFn([](const calib::PhotogramConfig&, const std::string&,
                       const ProgressCb&, CancelToken&) {
        calib::PhotogramResult r;
        r.converged = true;
        r.rms2dPx = 0.30;
        r.poses.resize(3);
        r.points.resize(2);
        return r;
    });
    a.attachPhotoDir("X:/虚拟");
    ASSERT_TRUE(a.start().success);
    for (int i = 0; i < 400; ++i) {
        {
            std::lock_guard<std::mutex> lk(evtMtx);
            if (!events.empty()) break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    a.stop();   // join
    {
        std::lock_guard<std::mutex> lk(evtMtx);
        ASSERT_FALSE(events.empty()) << "1810 完成事件未发布";
        EXPECT_EQ(events.front().param1,
                  static_cast<int64_t>(Scanner::FaultSeverity::Info))
            << "完成事件 Normal → Info";
        EXPECT_EQ(events.front().param2, PhotogrammetryAdapter::kEvtPhotogramDone);
    }
    bus.unsubscribe(sub);
}
