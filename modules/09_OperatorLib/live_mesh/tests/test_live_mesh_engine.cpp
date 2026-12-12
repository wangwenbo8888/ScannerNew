// test_live_mesh_engine.cpp — 261212 实时三角面预览引擎（GPU/CPU + 异步直连）产线单测
#include <gtest/gtest.h>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

#include "live_mesh_api.h"

using namespace jmw::livemesh;

namespace {

// 生成半球表面点云（OpenCV 相机系 z > 0；半径 R=25mm，球心 (0, 0, 300)）
std::vector<float> makeHemisphereFrame(double radius, double cz, int nTheta, int nPhi) {
    std::vector<float> pts;
    pts.reserve(static_cast<size_t>(nTheta * nPhi) * 3);
    constexpr double kPi = 3.14159265358979323846;
    for (int it = 1; it < nTheta; ++it) {
        const double th = (0.45 * kPi) * static_cast<double>(it) / static_cast<double>(nTheta);
        const double st = std::sin(th), ct = std::cos(th);
        for (int ip = 0; ip < nPhi; ++ip) {
            const double ph = 2.0 * kPi * static_cast<double>(ip) / static_cast<double>(nPhi);
            const double x = radius * st * std::cos(ph);
            const double y = radius * st * std::sin(ph);
            const double z = cz - radius * ct;  // 面向相机（z=0）的半球冠
            pts.push_back(static_cast<float>(x));
            pts.push_back(static_cast<float>(y));
            pts.push_back(static_cast<float>(z));
        }
    }
    return pts;
}

}  // namespace

TEST(LiveMeshEngineTest, ParamsJsonRoundTripAndClamping) {
    LiveMeshParams p;
    p.enabled = true;
    p.engine = "cpu";
    p.gridMm = 0.75f;
    p.minGridMm = 0.30f;
    p.directGl = false;
    p.queueCapacity = 128;
    p.showBackdropPoints = false;

    const auto j = p.toJson();
    const auto q = LiveMeshParams::fromJson(j);
    EXPECT_TRUE(q.enabled);
    EXPECT_EQ(q.engine, "cpu");
    EXPECT_FLOAT_EQ(q.gridMm, 0.75f);
    EXPECT_FLOAT_EQ(q.minGridMm, 0.30f);
    EXPECT_FALSE(q.directGl);
    EXPECT_EQ(q.queueCapacity, 128);
    EXPECT_FALSE(q.showBackdropPoints);

    // 越界/非法值兜底
    const auto bad = LiveMeshParams::fromJson(
        nlohmann::json{{"engine", "invalid"}, {"gridMm", -1.0}, {"minGridMm", 0.0}, {"queueCapacity", 0}});
    EXPECT_EQ(bad.engine, "gpu");
    EXPECT_FLOAT_EQ(bad.gridMm, 0.5f);
    EXPECT_FLOAT_EQ(bad.minGridMm, 0.01f);
    EXPECT_EQ(bad.queueCapacity, 2);
}

TEST(LiveMeshEngineTest, GpuAndCpuMatchOnSynthHemisphere) {
    std::vector<std::vector<float>> frames;
    std::vector<std::array<double, 12>> poses;
    const auto base = makeHemisphereFrame(20.0, 300.0, 28, 72);
    for (int f = 0; f < 3; ++f) {
        frames.push_back(base);
        // 恒等旋转，微平移
        poses.push_back({1, 0, 0,  0, 1, 0,  0, 0, 1,  f * 0.2, 0.0, 0.0});
    }

    const auto rCpu = runLiveMeshSyncCheck(false, 1.0f, frames, poses);
    const auto rGpu = runLiveMeshSyncCheck(true, 1.0f, frames, poses);
    ASSERT_TRUE(rCpu.ok);
    ASSERT_TRUE(rGpu.ok);
    EXPECT_GT(rCpu.nt, 500);
    EXPECT_GT(rGpu.nt, 500);
    // GPU 与 CPU 在同一批卡片上的三角面数应高度一致（<2% 误差）
    const double relDiff = std::fabs(static_cast<double>(rGpu.nt - rCpu.nt)) /
                           static_cast<double>(std::max(1, rCpu.nt));
    EXPECT_LT(relDiff, 0.02) << "cpu=" << rCpu.nt << " gpu=" << rGpu.nt;
}

TEST(LiveMeshEngineTest, AsyncSessionProducesDirectHandleAndValidBbox) {
    LiveMeshParams p;
    p.enabled = true;
    p.engine = "gpu";
    p.gridMm = 1.0f;
    p.directGl = true;
    p.queueCapacity = 16;

    std::mutex mtx;
    std::condition_variable cv;
    std::shared_ptr<const LiveMeshUpdate> lastUpd;

    LiveMeshSession sess(p, [&](std::shared_ptr<const LiveMeshUpdate> u) {
        std::lock_guard<std::mutex> lk(mtx);
        lastUpd = std::move(u);
        cv.notify_all();
    });
    ASSERT_TRUE(sess.start());

    const auto pts = makeHemisphereFrame(20.0, 300.0, 28, 72);
    const double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const double T[3] = {0, 0, 0};
    sess.pushFrame(0, pts.data(), static_cast<int>(pts.size() / 3), R, T);

    {
        std::unique_lock<std::mutex> lk(mtx);
        ASSERT_TRUE(cv.wait_for(lk, std::chrono::seconds(15), [&] { return lastUpd != nullptr; }));
    }
    EXPECT_TRUE(sess.isGpuActive());
    EXPECT_TRUE(lastUpd->direct);
    EXPECT_NE(lastUpd->dVerts, nullptr);
    EXPECT_GT(lastUpd->nt, 500);
    EXPECT_EQ(lastUpd->nv, lastUpd->nt * 3);
    EXPECT_TRUE(lastUpd->bboxValid);
    EXPECT_GT(lastUpd->bbox[5], 270.0);  // OpenCV z 约在 [280, 300]

    // 验证退回 Host 模式后下发 verts/tris
    sess.requestHostFallback();
    const double T2[3] = {0.5, 0.0, 0.0};
    const long long prevGen = lastUpd->gen;
    sess.pushFrame(1, pts.data(), static_cast<int>(pts.size() / 3), R, T2);
    {
        std::unique_lock<std::mutex> lk(mtx);
        ASSERT_TRUE(cv.wait_for(lk, std::chrono::seconds(15),
                                [&] { return lastUpd && lastUpd->gen > prevGen; }));
    }
    EXPECT_FALSE(lastUpd->direct);
    EXPECT_GT(lastUpd->nt, 500);
    EXPECT_EQ(lastUpd->verts.size(), static_cast<size_t>(lastUpd->nv) * 3);
    EXPECT_EQ(lastUpd->tris.size(), static_cast<size_t>(lastUpd->nt) * 3);

    sess.stop();
}

TEST(LiveMeshEngineTest, GpuCompactionPreservesTrianglesOnRepeatedOverlap) {
    // 261212：连喂 12 帧重叠扫描并在中途触发 CompactTriSlotsKernel，验证紧缩不丢面且后续帧无缝续写
    std::vector<std::vector<float>> frames;
    std::vector<std::array<double, 12>> poses;
    const auto base = makeHemisphereFrame(20.0, 300.0, 28, 72);
    for (int f = 0; f < 12; ++f) {
        frames.push_back(base);
        poses.push_back({1, 0, 0,  0, 1, 0,  0, 0, 1,  (f % 4) * 0.25, (f / 4) * 0.2, 0.0});
    }
    const auto rCpu = runLiveMeshSyncCheck(false, 1.0f, frames, poses);
    const auto rGpu = runLiveMeshSyncCheck(true, 1.0f, frames, poses);
    ASSERT_TRUE(rCpu.ok);
    ASSERT_TRUE(rGpu.ok);
    EXPECT_GT(rGpu.nt, 500);
    const double relDiff = std::fabs(static_cast<double>(rGpu.nt - rCpu.nt)) /
                           static_cast<double>(std::max(1, rCpu.nt));
    EXPECT_LT(relDiff, 0.02) << "cpu=" << rCpu.nt << " gpu=" << rGpu.nt;
}

TEST(LiveMeshEngineTest, GpuBuilderProducesDenseMeshFromMultipleFrames) {
    LiveMeshGpuBuilder builder(1.0f);
    ASSERT_TRUE(builder.healthy()) << builder.lastError();
    const auto base = makeHemisphereFrame(20.0, 300.0, 28, 72);
    const double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    for (int f = 0; f < 5; ++f) {
        const double T[3] = {f * 0.25, 0.0, 0.0};
        ASSERT_TRUE(builder.feedFrame(base.data(), static_cast<int>(base.size() / 3), R, T));
    }
    EXPECT_EQ(builder.framesFed(), 5);
    std::vector<float> verts;
    std::vector<uint32_t> tris;
    ASSERT_TRUE(builder.finish(verts, tris));
    EXPECT_GT(verts.size() / 3, 200u);
    EXPECT_GT(tris.size() / 3, 500u);
}
