// ============================================================================
// test_tv_img_worker.cpp — TvImageWorker（后台算激光线主方向角的诊断工作器）单测
//
// 261207：方向角约 5 ms/帧、链线程帧周期 7.7 ms——必须离开链线程算，且提交侧永不
// 阻塞。钉死四条：
//   - 忙时丢旧留新：连推 50 帧，后台只多算最后 1 帧
//   - 提交永不阻塞：后台卡住时连推 1000 帧仍是微秒级
//   - 回调抛异常不杀线程（诊断件不得影响产线）
//   - stop 后提交为空操作；stop 幂等
// ============================================================================

#include <gtest/gtest.h>
#include <opencv2/core.hpp>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include "pipelines/scan/fivechain/fc_tv_img_worker.h"

using scr::fc::TvImageWorker;

namespace {

/// 等待条件成立（最多 timeout；返回是否成立）
template <class Pred>
bool waitUntil(Pred pred, int timeoutMs = 3000) {
    const auto t0 = std::chrono::steady_clock::now();
    while (!pred()) {
        if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(timeoutMs))
            return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
}

} // namespace

TEST(TvImageWorker, BusyWorkerKeepsOnlyTheNewestFrame) {
    std::atomic<int> calls{0};
    std::atomic<int> entered{0};                // 后台已进入第 0 帧的回调
    std::atomic<int> lastIdx{-1};
    std::mutex goM;
    std::condition_variable goCv;
    bool release = false;                       // goM 保护：第 0 帧算完前放行与否
    scr::fc::TvImageWorker w([&](int idx, uint64_t /*fid*/, const cv::Mat& /*roi*/) {
        if (idx == 0) {
            std::unique_lock<std::mutex> lk(goM);
            entered.store(1, std::memory_order_release);
            goCv.wait(lk, [&] { return release; });
        }
        lastIdx.store(idx, std::memory_order_release);
        calls.fetch_add(1, std::memory_order_acq_rel);
    });
    const cv::Mat img(64, 64, CV_8UC1, cv::Scalar(255));
    auto host = std::make_shared<int>(1);
    w.push(0, 10, host, img);
    ASSERT_TRUE(waitUntil([&] { return entered.load() == 1; })) << "worker should be busy on frame 0";
    EXPECT_EQ(calls.load(), 0);
    for (int i = 1; i <= 50; ++i) w.push(i, 10 + static_cast<uint64_t>(i), host, img);
    {
        std::lock_guard<std::mutex> lk(goM);
        release = true;
    }
    goCv.notify_all();
    ASSERT_TRUE(waitUntil([&] { return lastIdx.load() == 50; })) << "the newest pending frame must be processed";
    w.stop();
    EXPECT_EQ(calls.load(), 2) << "frame 0 + the newest (50); the 49 older ones were dropped";
}

TEST(TvImageWorker, PushNeverBlocksWhileTheWorkerIsBusy) {
    std::mutex goM;
    std::condition_variable goCv;
    bool release = false;                       // goM 保护
    std::atomic<int> started{0};
    scr::fc::TvImageWorker w([&](int, uint64_t, const cv::Mat&) {
        started.fetch_add(1);
        std::unique_lock<std::mutex> lk(goM);
        goCv.wait(lk, [&] { return release; });
    });
    const cv::Mat img(32, 32, CV_8UC1, cv::Scalar(0));
    auto host = std::make_shared<int>(1);
    w.push(0, 0, host, img);
    ASSERT_TRUE(waitUntil([&] { return started.load() == 1; }));
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 1; i <= 1000; ++i) w.push(i, 0, host, img);
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    {
        std::lock_guard<std::mutex> lk(goM);
        release = true;
    }
    goCv.notify_all();
    w.stop();
    EXPECT_LT(us, 20000.0) << "1000 pushes while busy took " << us << " us (must not wait for the worker)";
}

TEST(TvImageWorker, CallbackExceptionsDoNotKillTheThread) {
    std::atomic<int> calls{0};
    scr::fc::TvImageWorker w([&](int, uint64_t, const cv::Mat&) {
        calls.fetch_add(1);
        throw std::runtime_error("diag callback failure");
    });
    const cv::Mat img(16, 16, CV_8UC1, cv::Scalar(0));
    w.push(1, 0, nullptr, img);
    ASSERT_TRUE(waitUntil([&] { return calls.load() >= 1; }));
    w.push(2, 0, nullptr, img);
    EXPECT_TRUE(waitUntil([&] { return calls.load() >= 2; })) << "thread must survive a throwing callback";
    w.stop();
}

TEST(TvImageWorker, PushAfterStopIsANoOpAndStopIsIdempotent) {
    std::atomic<int> calls{0};
    scr::fc::TvImageWorker w([&](int, uint64_t, const cv::Mat&) { calls.fetch_add(1); });
    w.stop();
    w.stop();
    w.push(1, 0, nullptr, cv::Mat(16, 16, CV_8UC1, cv::Scalar(0)));
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    EXPECT_EQ(calls.load(), 0);
}
