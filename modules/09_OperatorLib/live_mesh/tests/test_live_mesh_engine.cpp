// test_live_mesh_engine.cpp — 261212 实时三角面预览引擎（GPU/CPU + 异步直连）产线单测
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <map>
#include <mutex>
#include <random>
#include <set>
#include <string>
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

// 261212 诊断辅助：三角面集合的规范化（顶点位置量化到 0.01mm，面内三点按字典序，
// 面列表排序）——用于「增量更新 vs 从零重建」逐三角面对比。
using CanonTri = std::array<float, 9>;

CanonTri canonTri(const std::vector<float>& v, uint32_t a, uint32_t b, uint32_t c) {
    const uint32_t id[3] = {a, b, c};
    CanonTri p{};
    for (int k = 0; k < 3; ++k)
        for (int ch = 0; ch < 3; ++ch) {
            const size_t vi = static_cast<size_t>(id[k]);
            p[static_cast<size_t>(3 * k + ch)] =
                std::round(v[3 * vi + static_cast<size_t>(ch)] * 100.0f) / 100.0f;
        }
    // 三点按字典序排（面无向）
    for (int i = 0; i < 2; ++i)
        for (int k = 0; k < 2 - i; ++k) {
            auto x = p.begin() + 3 * k, y = p.begin() + 3 * (k + 1);
            if (std::lexicographical_compare(y, y + 3, x, x + 3))
                std::swap_ranges(x, x + 3, y);
        }
    return p;
}

std::vector<CanonTri> canonTris(const std::vector<float>& v, const std::vector<uint32_t>& t) {
    std::vector<CanonTri> out;
    out.reserve(t.size() / 3);
    for (size_t i = 0; i + 2 < t.size(); i += 3)
        out.push_back(canonTri(v, t[i], t[i + 1], t[i + 2]));
    std::sort(out.begin(), out.end());
    return out;
}

// a 中有、b 中没有的个数（两序列均已排序）
size_t setDiffSize(const std::vector<CanonTri>& a, const std::vector<CanonTri>& b) {
    size_t n = 0;
    for (auto it = a.begin(); it != a.end(); ++it)
        if (!std::binary_search(b.begin(), b.end(), *it)) ++n;
    return n;
}

// 261212 诊断辅助：在半球上取一族平行扫描线（平面 x = x_k，间距 spacing），
// 沿线点距 ptStep——模拟真实激光按帧逐线扫过（每条线一帧）。
std::vector<std::vector<float>> makeScanLines(double radius, double cz, double spacing,
                                              double ptStep) {
    std::vector<std::vector<float>> lines;
    constexpr double kPi = 3.14159265358979323846;
    const double rMax = radius * std::sin(0.45 * kPi);
    const double zMin = cz - radius * std::cos(0.45 * kPi);
    for (double x = -rMax + spacing * 0.5; x < rMax; x += spacing) {
        const double r = std::sqrt(std::max(0.0, radius * radius - x * x));
        if (r < 1e-6) continue;
        double cosa = (cz - zMin) / r;
        cosa = std::max(-1.0, std::min(1.0, cosa));
        const double amax = std::acos(cosa);
        const int n = std::max(2, static_cast<int>(2.0 * amax * r / ptStep) + 1);
        std::vector<float> pts;
        pts.reserve(static_cast<size_t>(n) * 3);
        for (int i = 0; i < n; ++i) {
            const double a = -amax + 2.0 * amax * i / (n - 1);
            pts.push_back(static_cast<float>(x));
            pts.push_back(static_cast<float>(r * std::sin(a)));
            pts.push_back(static_cast<float>(cz - r * std::cos(a)));
        }
        lines.push_back(std::move(pts));
    }
    return lines;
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
    EXPECT_TRUE(lastUpd->indexed);
    EXPECT_NE(lastUpd->dVerts, nullptr);
    EXPECT_NE(lastUpd->dTris, nullptr);
    EXPECT_GT(lastUpd->nt, 500);
    EXPECT_GT(lastUpd->nv, 500);
    EXPECT_LT(lastUpd->nv, lastUpd->nt * 3);   // 261213 索引直连去重顶点严格少于展开顶点汤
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

// 261212 真机报「预览网格总是出现孔洞／后面的三角形把前面的断开」。
// 复现口径：同一片区域带亚毫米抖动反复重扫（手持实扫就是这样），每遍抽取一次网格。
// 判据：重扫不应让已成的面流失——逐遍三角面数应稳定，且与 CPU 权威实现（同帧序列）
// 的差距保持在既有 2% 门内。若逐遍递减或远低于 CPU，即坐实「重扫删旧面」。
TEST(LiveMeshEngineTest, RescanWithJitterDoesNotLoseTriangles) {
    const float grid = 1.0f;
    const auto base = makeHemisphereFrame(20.0, 300.0, 28, 72);
    const int nPts = static_cast<int>(base.size() / 3);
    const int kFramesPerPass = 6;
    const int kPasses = 12;
    std::mt19937 rng(20261212u);
    std::uniform_real_distribution<double> jt(-0.15, 0.15);   // 位姿抖动（±0.15mm，手持实扫量级）
    std::uniform_real_distribution<double> np(-0.03, 0.03);   // 点噪声（±0.03mm）

    // 预生成全部帧（GPU 逐遍抽取 与 CPU/同步入口 必须吃完全相同的帧序列）
    std::vector<std::vector<float>> frames;
    std::vector<std::array<double, 12>> poses;
    for (int p = 0; p < kPasses; ++p) {
        for (int f = 0; f < kFramesPerPass; ++f) {
            const double T[3] = {f * 0.25 + jt(rng), jt(rng), jt(rng)};
            std::vector<float> xyz(base.size());
            for (int i = 0; i < nPts; ++i) {
                xyz[3 * i + 0] = static_cast<float>(base[3 * i + 0] + np(rng));
                xyz[3 * i + 1] = static_cast<float>(base[3 * i + 1] + np(rng));
                xyz[3 * i + 2] = static_cast<float>(base[3 * i + 2] + np(rng));
            }
            frames.push_back(std::move(xyz));
            poses.push_back({1, 0, 0, 0, 1, 0, 0, 0, 1, T[0], T[1], T[2]});
        }
    }

    // —— GPU 增量：一个引擎连吃全部帧，每遍抽取一次 ——
    LiveMeshGpuBuilder builder(grid);
    ASSERT_TRUE(builder.healthy()) << builder.lastError();
    std::vector<std::vector<float>> gpuV;
    std::vector<std::vector<uint32_t>> gpuT;
    size_t fi = 0;
    for (int p = 0; p < kPasses; ++p) {
        for (int f = 0; f < kFramesPerPass; ++f, ++fi) {
            const double* q = poses[fi].data();
            const double R[9] = {q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7], q[8]};
            const double T[3] = {q[9], q[10], q[11]};
            ASSERT_TRUE(builder.feedFrame(frames[fi].data(), nPts, R, T)) << builder.lastError();
        }
        std::vector<float> v;
        std::vector<uint32_t> t;
        ASSERT_TRUE(builder.finish(v, t)) << builder.lastError();
        gpuV.push_back(std::move(v));
        gpuT.push_back(std::move(t));
    }

    // —— CPU 权威：每遍都用「同样帧序列从零重建」（最新观测说了算的正确答案）——
    //    以及 GPU 从零重建（区分「增量更新出错」与「实现本身」）——
    std::vector<size_t> cpuN, gpuIncN, gpuFreshN;
    std::vector<std::vector<float>> cpuV;
    std::vector<std::vector<uint32_t>> cpuT;
    for (int p = 0; p < kPasses; ++p) {
        const size_t n = static_cast<size_t>((p + 1) * kFramesPerPass);
        std::vector<std::vector<float>> fr(frames.begin(), frames.begin() + n);
        std::vector<std::array<double, 12>> po(poses.begin(), poses.begin() + n);
        const auto rc = runLiveMeshSyncCheck(false, grid, fr, po);
        const auto rg = runLiveMeshSyncCheck(true, grid, fr, po);
        ASSERT_TRUE(rc.ok);
        ASSERT_TRUE(rg.ok);
        cpuN.push_back(static_cast<size_t>(rc.nt));
        gpuFreshN.push_back(static_cast<size_t>(rg.nt));
        gpuIncN.push_back(gpuT[static_cast<size_t>(p)].size() / 3);
        cpuV.push_back(rc.verts);
        cpuT.push_back(rc.tris);
    }
    fprintf(stderr, "[RescanJitter] 逐遍三角面数（格长 %.1fmm）\n  CPU 从零重建: ", grid);
    for (size_t n : cpuN) fprintf(stderr, "%zu ", n);
    fprintf(stderr, "\n  GPU 从零重建: ");
    for (size_t n : gpuFreshN) fprintf(stderr, "%zu ", n);
    fprintf(stderr, "\n  GPU 增量更新: ");
    for (size_t n : gpuIncN) fprintf(stderr, "%zu ", n);
    fprintf(stderr, "\n");

    // ① 每一遍：增量 GPU 必须与「同帧从零重建的 CPU」一致（计数 2% 门）
    for (size_t p = 0; p < cpuN.size(); ++p) {
        EXPECT_NEAR(static_cast<double>(gpuIncN[p]), static_cast<double>(cpuN[p]),
                    static_cast<double>(std::max<size_t>(1, cpuN[p])) * 0.02)
            << "第 " << p + 1 << " 遍：GPU 增量 " << gpuIncN[p] << " vs CPU " << cpuN[p]
            << "（增量更新丢了/多了面）";
    }
    // ② 末态逐三角面对比（顶点位置 0.01mm 量化后取集合）：互相缺失都须 <2%
    {
        const size_t last = cpuN.size() - 1;
        const auto a = canonTris(gpuV[last], gpuT[last]);
        const auto b = canonTris(cpuV[last], cpuT[last]);
        EXPECT_FALSE(a.empty());
        EXPECT_FALSE(b.empty());
        const size_t onlyGpu = setDiffSize(a, b);
        const size_t onlyCpu = setDiffSize(b, a);
        fprintf(stderr, "[RescanJitter] 末态逐三角面: GPU=%zu CPU=%zu 仅GPU有=%zu 仅CPU有=%zu\n",
                a.size(), b.size(), onlyGpu, onlyCpu);
        EXPECT_LT(onlyGpu, static_cast<size_t>(b.size() * 0.02 + 1));
        EXPECT_LT(onlyCpu, static_cast<size_t>(b.size() * 0.02 + 1));
    }
}

// 261212 采样间距探针（纯诊断打印）：真机趟实测「相邻处理帧之间扫仪移动 2.4mm，
// 84% 超过格长」——本探针量出构网引擎对「扫描线间距」的容忍度：
// 同一半球，按间距 s 取一族平行扫描线（沿线点距 0.2mm，每条线一帧），看能成多少面。
// 覆盖率 = 三角面数 / 密采（s=0.2mm）三角面数。
TEST(LiveMeshEngineTest, LineSpacingProbe) {
    const float grid = 1.0f;
    const double spacing[] = {0.2, 0.5, 1.0, 1.5, 2.0, 2.4, 3.0, 4.8};
    const double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const double T[3] = {0, 0, 0};
    double dense = 0.0;
    fprintf(stderr, "[LineSpacing] 格长 %.1fmm，半球 R=20mm，平行扫描线（沿线点距 0.2mm）\n", grid);
    fprintf(stderr, "[LineSpacing]   线间距(mm)  三角面数  覆盖率(对比密采)\n");
    for (double s : spacing) {
        LiveMeshGpuBuilder builder(grid);
        ASSERT_TRUE(builder.healthy()) << builder.lastError();
        for (const auto& line : makeScanLines(20.0, 300.0, s, 0.2)) {
            ASSERT_TRUE(builder.feedFrame(line.data(), static_cast<int>(line.size() / 3), R, T))
                << builder.lastError();
        }
        std::vector<float> v;
        std::vector<uint32_t> t;
        ASSERT_TRUE(builder.finish(v, t)) << builder.lastError();
        const double nt = static_cast<double>(t.size() / 3);
        if (s <= 0.2) dense = nt;
        fprintf(stderr, "[LineSpacing]   %8.1f  %9.0f  %8.1f%%\n", s, nt,
                dense > 0 ? 100.0 * nt / dense : 0.0);
    }
    EXPECT_GT(dense, 500.0);   // 密采必须能成面，否则探针本身无效
}

// 261212 诊断探针：验证两个关键假设——
//   (A) 单遍密采一块 40x40mm 平板，仅改变相机视角（0°/20°/40°/60°/正反方向），
//       看三角面是否因视线法向/w符号问题出现大片孔洞；
//   (B) 先从 0° 密采成一整张完整平板，再从不同视角（+35°/-35°）稀疏或半区重扫，
//       看“后面扫的”会不会把“前面已成的面片”打穿断开。
TEST(LiveMeshEngineTest, ViewAngleAndRescanProbe) {
    const float grid = 1.0f;
    // 40x40mm 平板 z=300.3mm（点距 0.25mm，161x161=25921 点）
    std::vector<float> planeWorld;
    for (int iy = -80; iy <= 80; ++iy)
        for (int ix = -80; ix <= 80; ++ix) {
            planeWorld.push_back(ix * 0.25f);
            planeWorld.push_back(iy * 0.25f);
            planeWorld.push_back(300.3f);
        }
    auto makeView = [&](double tiltXDeg, double tiltYDeg, bool flipZ,
                        double zNoise, int xStride) {
        const double ax = tiltXDeg * 3.14159265358979323846 / 180.0;
        const double ay = tiltYDeg * 3.14159265358979323846 / 180.0;
        const double dist = 300.0;
        // 相机位置在 (dist*sin(ay), dist*sin(ax), 300.3 ± dist*cos)
        const double cx = dist * std::sin(ay);
        const double cy = dist * std::sin(ax);
        const double cz = 300.3 + (flipZ ? +dist : -dist) * std::cos(ay) * std::cos(ax);
        // 用单位 R、把点转到相机系 = world - T，这样 world = R*cam + T 精确还原平板
        std::array<double, 12> pose = {1, 0, 0, 0, 1, 0, 0, 0, 1, cx, cy, cz};
        std::vector<float> cam;
        for (int iy = -80; iy <= 80; ++iy)
            for (int ix = -80; ix <= 80; ix += xStride) {
                cam.push_back(static_cast<float>(ix * 0.25 - cx));
                cam.push_back(static_cast<float>(iy * 0.25 - cy));
                cam.push_back(static_cast<float>(300.3 + zNoise - cz));
            }
        return std::make_pair(std::move(cam), pose);
    };

    fprintf(stderr, "[ViewAngle] (A) 40x40mm 平板(期望 ~3200~3362 三角面) 单遍密采，改变相机视角:\n");
    const std::pair<double, double> angles[] = {
        {0, 0}, {0, 20}, {0, 40}, {0, 60}, {30, 30}, {45, 45}};
    auto zRms = [](const std::vector<float>& v, double zRef, double& maxErr) {
        maxErr = 0.0;
        if (v.empty()) return 0.0;
        double s2 = 0.0;
        const size_t n = v.size() / 3;
        for (size_t i = 0; i < n; ++i) {
            const double e = std::fabs(static_cast<double>(v[3 * i + 2]) - zRef);
            if (e > maxErr) maxErr = e;
            s2 += e * e;
        }
        return std::sqrt(s2 / static_cast<double>(n));
    };
    for (auto [tx, ty] : angles) {
        for (bool flip : {false, true}) {
            auto [cam, pose] = makeView(tx, ty, flip, 0.0, 1);
            LiveMeshGpuBuilder b(grid);
            ASSERT_TRUE(b.healthy());
            const double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
            const double T[3] = {pose[9], pose[10], pose[11]};
            ASSERT_TRUE(b.feedFrame(cam.data(), static_cast<int>(cam.size() / 3), R, T));
            std::vector<float> v; std::vector<uint32_t> t;
            ASSERT_TRUE(b.finish(v, t));
            double maxE = 0.0;
            const double rms = zRms(v, 300.3, maxE);
            fprintf(stderr, "  tilt=(%2.0f,%2.0f) flipZ=%d -> tris=%zu zRms=%.3fmm zMax=%.3fmm\n",
                    tx, ty, flip ? 1 : 0, t.size() / 3, rms, maxE);
            EXPECT_GE(t.size() / 3, 3100u)
                << "tilt=(" << tx << "," << ty << ") flipZ=" << flip << " 单遍密采丢失过多面";
            EXPECT_LT(rms, 0.55) << "平板顶点偏离真实平面过大";
        }
    }

    fprintf(stderr, "[ViewAngle] (B) 先 0° 密采成完整面片，再换视角重扫（有/无 0.3mm 误差，整片/稀疏线）:\n");
    struct Case { const char* name; double tx, ty; double zErr; int stride; };
    const Case cases[] = {
        {"+35° 整片 0误差",   0,  35,  0.0, 1},
        {"+35° 整片 +0.3mm",  0,  35,  0.3, 1},
        {"+35° 隔2mm稀疏线 0误差", 0, 35, 0.0, 8},
        {"+35° 隔2mm稀疏线 +0.3mm", 0, 35, 0.3, 8},
        {"(40°,40°) 隔2mm稀疏线 +0.4mm", 40, 40, 0.4, 8},
        {"0° 隔2mm稀疏线 +0.6mm(跨格)", 0, 0, 0.6, 8},
    };
    const double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    for (const auto& c : cases) {
        LiveMeshGpuBuilder b(grid);
        ASSERT_TRUE(b.healthy());
        auto [cam0, pose0] = makeView(0, 0, false, 0.0, 1);
        const double T0[3] = {pose0[9], pose0[10], pose0[11]};
        ASSERT_TRUE(b.feedFrame(cam0.data(), static_cast<int>(cam0.size() / 3), R, T0));
        std::vector<float> v0; std::vector<uint32_t> t0;
        ASSERT_TRUE(b.finish(v0, t0));

        auto [cam1, pose1] = makeView(c.tx, c.ty, false, c.zErr, c.stride);
        const double T1[3] = {pose1[9], pose1[10], pose1[11]};
        ASSERT_TRUE(b.feedFrame(cam1.data(), static_cast<int>(cam1.size() / 3), R, T1));
        std::vector<float> v1; std::vector<uint32_t> t1;
        ASSERT_TRUE(b.finish(v1, t1));
        double maxE = 0.0;
        const double rms = zRms(v1, 300.3, maxE);
        fprintf(stderr, "  %-30s: 重扫前=%zu -> 重扫后=%zu (变化 %+lld) zRms=%.3fmm\n",
                c.name, t0.size() / 3, t1.size() / 3,
                static_cast<long long>(t1.size() / 3) - static_cast<long long>(t0.size() / 3), rms);
        EXPECT_GE(static_cast<double>(t1.size() / 3), static_cast<double>(t0.size() / 3) * 0.98)
            << c.name << " 换视角重扫打穿了已有面片";
    }
}

// 261212 小孔拓扑诊断：统计闭合网格内部的“边界边”（仅被 1 个三角面共享的边），
// 排除外轮廓最大边界环后，其余连通边界环即为肉眼可见的“内部小孔”。
TEST(LiveMeshEngineTest, InspectInternalHolesOnDenseSurfaces) {
    auto countHoles = [](const std::vector<float>& v, const std::vector<uint32_t>& t,
                         const char* label) {
        // 顶点量化合并（0.01mm）后统计无向边出现次数
        std::map<std::array<int, 3>, int> vmap;
        std::vector<int> vid(v.size() / 3);
        for (size_t i = 0; i < vid.size(); ++i) {
            std::array<int, 3> q = {
                static_cast<int>(std::llround(v[3 * i + 0] * 100.0)),
                static_cast<int>(std::llround(v[3 * i + 1] * 100.0)),
                static_cast<int>(std::llround(v[3 * i + 2] * 100.0))};
            auto [it, ins] = vmap.emplace(q, static_cast<int>(vmap.size()));
            vid[i] = it->second;
        }
        std::map<std::pair<int, int>, int> edgeCnt;
        for (size_t i = 0; i + 2 < t.size(); i += 3) {
            int a = vid[t[i]], b = vid[t[i + 1]], c = vid[t[i + 2]];
            if (a == b || b == c || c == a) continue;
            auto addE = [&](int u, int w) {
                if (u > w) std::swap(u, w);
                ++edgeCnt[{u, w}];
            };
            addE(a, b); addE(b, c); addE(c, a);
        }
        // 收集所有边界边（出现次数 == 1），按连通分量统计孔数与大小
        std::map<int, std::vector<int>> adj;
        size_t boundaryEdges = 0, nonManifoldEdges = 0;
        for (const auto& [e, cnt] : edgeCnt) {
            if (cnt == 1) {
                ++boundaryEdges;
                adj[e.first].push_back(e.second);
                adj[e.second].push_back(e.first);
            } else if (cnt > 2) {
                ++nonManifoldEdges;
            }
        }
        std::vector<std::pair<size_t, std::array<double, 3>>> comps;
        std::vector<std::array<double, 3>> vpos(vmap.size());
        for (const auto& [q, id] : vmap) {
            vpos[id] = {q[0] * 0.01, q[1] * 0.01, q[2] * 0.01};
        }
        std::set<int> vis;
        for (const auto& [u, _] : adj) {
            if (vis.count(u)) continue;
            std::vector<int> q = {u};
            vis.insert(u);
            size_t degSum = 0;
            double sx = 0, sy = 0, sz = 0;
            for (size_t qi = 0; qi < q.size(); ++qi) {
                int x = q[qi];
                degSum += adj[x].size();
                sx += vpos[x][0]; sy += vpos[x][1]; sz += vpos[x][2];
                for (int y : adj[x]) {
                    if (vis.insert(y).second) q.push_back(y);
                }
            }
            const double inv = 1.0 / static_cast<double>(q.size());
            comps.push_back({degSum / 2, {sx * inv, sy * inv, sz * inv}});
        }
        std::sort(comps.begin(), comps.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        // 最大环是外轮廓，其余为内部小孔
        const size_t nHoles = comps.size() > 1 ? comps.size() - 1 : 0;
        size_t holeEdges = 0;
        for (size_t k = 1; k < comps.size(); ++k) holeEdges += comps[k].first;
        fprintf(stderr,
                "[HoleCheck] %-26s tris=%5zu bndEdges=%4zu nonManif=%3zu | "
                "外轮廓边=%zu | 内部小孔=%zu 个(总边=%zu)",
                label, t.size() / 3, boundaryEdges, nonManifoldEdges,
                comps.empty() ? 0 : comps[0].first, nHoles, holeEdges);
        if (nHoles > 0) {
            fprintf(stderr, " 前3孔:");
            for (size_t k = 1; k < std::min<size_t>(comps.size(), 4); ++k) {
                const auto& c = comps[k].second;
                const double rxy = std::hypot(c[0], c[1]);
                fprintf(stderr, " [e=%zu r=%.1f z=%.1f]", comps[k].first, rxy, c[2]);
            }
        }
        fprintf(stderr, "\n");
    };

    const float grid = 1.0f;
    const double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    // 1. 密采半球 (R=20mm)：分别测试不同视角方向
    {
        const auto pts = makeHemisphereFrame(20.0, 300.0, 80, 180);
        LiveMeshGpuBuilder b(grid);
        ASSERT_TRUE(b.healthy());
        const double T[3] = {0, 0, 0};
        ASSERT_TRUE(b.feedFrame(pts.data(), static_cast<int>(pts.size() / 3), R, T));
        std::vector<float> v; std::vector<uint32_t> t;
        ASSERT_TRUE(b.finish(v, t));
        countHoles(v, t, "密采半球 R=20mm(单帧)");
    }
    // 1b. 同一个平行线 s=0.5mm，合并为 1 帧 vs 逐线 80 帧
    {
        const auto lines = makeScanLines(20.0, 300.0, 0.5, 0.2);
        std::vector<float> merged;
        for (const auto& l : lines) merged.insert(merged.end(), l.begin(), l.end());
        LiveMeshGpuBuilder b(grid);
        ASSERT_TRUE(b.healthy());
        const double T[3] = {0, 0, 0};
        ASSERT_TRUE(b.feedFrame(merged.data(), static_cast<int>(merged.size() / 3), R, T));
        std::vector<float> v; std::vector<uint32_t> t;
        ASSERT_TRUE(b.finish(v, t));
        countHoles(v, t, "半球平行线s=0.5(合并1帧)");
    }
    // 2. 45° 倾斜平板（真实表面倾斜，相机正看 Z）
    for (double deg : {0.0, 25.0, 45.0, 60.0}) {
        const double rad = deg * 3.14159265358979323846 / 180.0;
        std::vector<float> pts;
        for (int iy = -80; iy <= 80; ++iy)
            for (int ix = -80; ix <= 80; ++ix) {
                const double u = ix * 0.25, w = iy * 0.25;
                pts.push_back(static_cast<float>(u * std::cos(rad)));
                pts.push_back(static_cast<float>(w));
                pts.push_back(static_cast<float>(300.3 + u * std::sin(rad)));
            }
        LiveMeshGpuBuilder b(grid);
        ASSERT_TRUE(b.healthy());
        const double T[3] = {0, 0, 0};
        ASSERT_TRUE(b.feedFrame(pts.data(), static_cast<int>(pts.size() / 3), R, T));
        std::vector<float> v; std::vector<uint32_t> t;
        ASSERT_TRUE(b.finish(v, t));
        char buf[64];
        std::snprintf(buf, sizeof(buf), "密采斜平板 %.0f°", deg);
        countHoles(v, t, buf);
    }
    // 3. 平行扫描线（间距 1.0 / 1.5 / 2.0mm）在半球上
    for (double s : {0.5, 1.0, 1.5, 2.0}) {
        LiveMeshGpuBuilder b(grid);
        ASSERT_TRUE(b.healthy());
        const double T[3] = {0, 0, 0};
        for (const auto& line : makeScanLines(20.0, 300.0, s, 0.2)) {
            ASSERT_TRUE(b.feedFrame(line.data(), static_cast<int>(line.size() / 3), R, T));
        }
        std::vector<float> v; std::vector<uint32_t> t;
        ASSERT_TRUE(b.finish(v, t));
        char buf[64];
        std::snprintf(buf, sizeof(buf), "半球平行线 s=%.1fmm", s);
        countHoles(v, t, buf);
    }
}

// 261212 续采删除定案回归：删除左半边后继续扫描右半边，左半边旧三角面不得蹦回；
// 重扫左半边则应正常重新长出新三角面。
TEST(LiveMeshEngineTest, EraseRegionsRemovesDeletedHalfAndAllowsRescan) {
    LiveMeshParams p;
    p.enabled = true;
    p.engine = "gpu";
    p.gridMm = 1.0f;
    p.directGl = false;  // Host 模式便于直接检查顶点分布

    std::mutex m;
    std::condition_variable cv;
    std::shared_ptr<const LiveMeshUpdate> latest;
    long long seenGen = 0;

    LiveMeshSession sess(p, [&](std::shared_ptr<const LiveMeshUpdate> u) {
        std::lock_guard<std::mutex> lk(m);
        latest = std::move(u);
        seenGen = latest ? latest->gen : seenGen;
        cv.notify_all();
    });
    ASSERT_TRUE(sess.start());

    auto waitNextGen = [&](long long prevGen) {
        std::unique_lock<std::mutex> lk(m);
        cv.wait_for(lk, std::chrono::seconds(5), [&] { return seenGen > prevGen; });
        return latest;
    };

    // 1) 扫满整块 40x40mm 平板
    std::vector<float> fullPts, leftPts, rightPts;
    for (int iy = -80; iy <= 80; ++iy) {
        for (int ix = -80; ix <= 80; ++ix) {
            const float x = ix * 0.25f, y = iy * 0.25f, z = 300.3f;
            fullPts.push_back(x); fullPts.push_back(y); fullPts.push_back(z);
            if (x < 0.0f) { leftPts.push_back(x); leftPts.push_back(y); leftPts.push_back(z); }
            else          { rightPts.push_back(x); rightPts.push_back(y); rightPts.push_back(z); }
        }
    }
    const double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const double T[3] = {0, 0, 0};

    long long g0 = seenGen;
    sess.pushFrame(1, fullPts.data(), static_cast<int>(fullPts.size() / 3), R, T);
    auto uFull = waitNextGen(g0);
    ASSERT_TRUE(uFull != nullptr);
    EXPECT_GE(uFull->nt, 3000) << "初始应满面 ~3362";

    // 2) 模拟暂停删除左半边 → M 键续采删除定案
    const size_t erased = sess.eraseRegions(leftPts.data(), leftPts.size() / 3, 0.75f);
    EXPECT_GT(erased, 500u);
    const long long ntAfterErase = sess.lastTriangles();
    EXPECT_LT(ntAfterErase, 2000) << "删左半边后三角面应掉到约一半";

    // 3) 续采只扫右半边：左半边旧三角面不得突然蹦回来
    g0 = seenGen;
    sess.pushFrame(2, rightPts.data(), static_cast<int>(rightPts.size() / 3), R, T);
    auto uRight = waitNextGen(g0);
    ASSERT_TRUE(uRight != nullptr);
    EXPECT_LT(uRight->nt, 2000) << "续采右半边后左半边旧面蹦回来了！nt=" << uRight->nt;

    // 4) 重扫左半边：被清空的区域应重新长出三角面
    g0 = seenGen;
    sess.pushFrame(3, leftPts.data(), static_cast<int>(leftPts.size() / 3), R, T);
    auto uRescan = waitNextGen(g0);
    ASSERT_TRUE(uRescan != nullptr);
    EXPECT_GE(uRescan->nt, 3000) << "重扫左半边未能重新长出三角面！nt=" << uRescan->nt;

    sess.stop();
}

// 261213 0.1mm 稀疏孤立点不虚高 4 倍碎面验证：
// 稀疏点（间距 0.35mm > 0.1mm 格长）不得凭空裹出 4× 三角面；扫密后正常连成满面。
TEST(LiveMeshEngineTest, SparseSubVoxelPointsDoNotInflate4xTriangles) {
    const float grid = 0.1f;
    const double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const double T[3] = {0, 0, 0};

    // 1) 稀疏点阵：30x30 = 900 点，间距 0.35mm（> 3× 格长）
    std::vector<float> sparse;
    for (int iy = 0; iy < 30; ++iy)
        for (int ix = 0; ix < 30; ++ix) {
            sparse.push_back(ix * 0.35f + 0.05f);
            sparse.push_back(iy * 0.35f + 0.05f);
            sparse.push_back(300.05f);
        }
    {
        LiveMeshGpuBuilder b(grid);
        ASSERT_TRUE(b.healthy());
        ASSERT_TRUE(b.feedFrame(sparse.data(), static_cast<int>(sparse.size() / 3), R, T));
        std::vector<float> v; std::vector<uint32_t> t;
        (void)b.finish(v, t);
        const size_t nPts = sparse.size() / 3;
        const size_t nt = t.size() / 3;
        fprintf(stderr, "[Sparse0.1mm] 稀疏 %zu 点 -> 三角面=%zu (倍率=%.2fx)\n",
                nPts, nt, static_cast<double>(nt) / static_cast<double>(nPts));
        EXPECT_LE(nt, nPts) << "0.1mm 稀疏孤立点不应再裹出数倍碎三角面";
    }

    // 2) 同一区域扫密（间距 0.05mm，0.1mm 格内有足够邻点支撑）：应正常成满面（~2× 格面积）
    std::vector<float> dense;
    for (int iy = 0; iy <= 60; ++iy)
        for (int ix = 0; ix <= 60; ++ix) {
            dense.push_back(ix * 0.05f);
            dense.push_back(iy * 0.05f);
            dense.push_back(300.05f);
        }
    {
        LiveMeshGpuBuilder b(grid);
        ASSERT_TRUE(b.healthy());
        ASSERT_TRUE(b.feedFrame(dense.data(), static_cast<int>(dense.size() / 3), R, T));
        std::vector<float> v; std::vector<uint32_t> t;
        ASSERT_TRUE(b.finish(v, t));
        const size_t nt = t.size() / 3;
        fprintf(stderr, "[Dense0.1mm] 3x3mm 扫密(期望 ~1800~1922 面) -> 三角面=%zu\n", nt);
        EXPECT_GE(nt, 1700u) << "0.1mm 真正扫密后应正常连成满面";
    }
}

// 261213 方案 A 验证①：1.0mm 粗分辨率下，单帧单条错线（每 1mm 格砸进 7~8 点）在 minHitFrames=2
// 下不得凝成噪声团，而两帧一致命中的真表面正常满面导出。
TEST(LiveMeshEngineTest, MinHitFramesBlocksSingleFrameCoarseNoiseClump) {
    const float grid = 1.0f;
    const double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const double T[3] = {0, 0, 0};

    // 单帧 1.0mm 粗栅格里的致密噪点团（模拟 1 帧错配激光线：0.13mm 间距每 1mm 格砸 ~8 点）
    std::vector<float> clump;
    for (float y = 5.0f; y <= 15.0f; y += 0.25f)
        for (float x = 5.0f; x <= 15.0f; x += 0.13f) {
            clump.push_back(x);
            clump.push_back(y);
            clump.push_back(295.3f);   // 浮在表面前方的噪声团
        }
    // 真表面（另一区域，2 帧稳定扫到）
    std::vector<float> surf;
    for (float y = 25.0f; y <= 40.0f; y += 0.5f)
        for (float x = 5.0f; x <= 20.0f; x += 0.5f) {
            surf.push_back(x);
            surf.push_back(y);
            surf.push_back(300.3f);
        }

    // 对照：minHitFrames=1 时，单帧噪点团会直接凝出上百个三角面
    {
        LiveMeshGpuBuilder b1(grid, /*minHitFrames=*/1, /*carveSteps=*/0);
        ASSERT_TRUE(b1.healthy());
        ASSERT_TRUE(b1.feedFrame(clump.data(), static_cast<int>(clump.size() / 3), R, T));
        std::vector<float> v; std::vector<uint32_t> t;
        ASSERT_TRUE(b1.finish(v, t));
        EXPECT_GT(t.size() / 3, 100u) << "基线 minHitFrames=1 应复现单帧噪点成团";
    }

    // 启用 minHitFrames=2：单帧噪点团 0 面，2 帧真表面正常满面
    {
        LiveMeshGpuBuilder b2(grid, /*minHitFrames=*/2, /*carveSteps=*/0);
        ASSERT_TRUE(b2.healthy());
        ASSERT_TRUE(b2.feedFrame(clump.data(), static_cast<int>(clump.size() / 3), R, T));
        ASSERT_TRUE(b2.feedFrame(surf.data(), static_cast<int>(surf.size() / 3), R, T));
        ASSERT_TRUE(b2.feedFrame(surf.data(), static_cast<int>(surf.size() / 3), R, T));
        std::vector<float> v; std::vector<uint32_t> t;
        ASSERT_TRUE(b2.finish(v, t));
        size_t noiseTris = 0, surfTris = 0;
        for (size_t i = 0; i + 2 < t.size(); i += 3) {
            const float zc = (v[t[i] * 3 + 2] + v[t[i + 1] * 3 + 2] + v[t[i + 2] * 3 + 2]) / 3.0f;
            if (zc < 297.5f) ++noiseTris;
            else ++surfTris;
        }
        fprintf(stderr, "[MinHitFrames] 1.0mm 单帧噪点面=%zu (期望 0)｜2帧真表面=%zu\n",
                noiseTris, surfTris);
        EXPECT_EQ(noiseTris, 0u) << "minHitFrames=2 必须完全挡住单帧噪点团";
        EXPECT_GT(surfTris, 350u) << "2 帧一致命中的真表面应正常满面";
    }
}

// 261213 方案 A 验证②：视线自由空间雕刻——先用 2 帧在真表面前方 3.0mm 处种一团浮噪面，
// 再用 6 帧扫其后方的真表面（z=300mm），浮噪团应被自动雕刻驱逐，且真表面 0 孔洞完好。
TEST(LiveMeshEngineTest, FreeSpaceCarvingErasesFloatingNoiseClumpInFrontOfSurface) {
    const float grid = 0.5f;
    const double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const double T[3] = {0, 0, 0};

    // 浮在真表面前方 3.0mm（z=297.0）的 6×6mm 噪声团（x,y ∈ [7,13]）
    std::vector<float> noise;
    for (float y = 7.0f; y <= 13.0f; y += 0.25f)
        for (float x = 7.0f; x <= 13.0f; x += 0.25f) {
            noise.push_back(x);
            noise.push_back(y);
            noise.push_back(297.1f);
        }
    // 后方真表面（z=300.1，x,y ∈ [0,20]）
    std::vector<float> surf;
    for (float y = 0.0f; y <= 20.0f; y += 0.25f)
        for (float x = 0.0f; x <= 20.0f; x += 0.25f) {
            surf.push_back(x);
            surf.push_back(y);
            surf.push_back(300.1f);
        }

    // 1) 先种 2 帧浮噪，确认确实长出噪声三角面
    LiveMeshGpuBuilder b(grid, /*minHitFrames=*/2, /*carveSteps=*/8);
    ASSERT_TRUE(b.healthy());
    ASSERT_TRUE(b.feedFrame(noise.data(), static_cast<int>(noise.size() / 3), R, T));
    ASSERT_TRUE(b.feedFrame(noise.data(), static_cast<int>(noise.size() / 3), R, T));
    std::vector<float> v0; std::vector<uint32_t> t0;
    ASSERT_TRUE(b.finish(v0, t0));
    const size_t initialNoiseTris = t0.size() / 3;
    ASSERT_GT(initialNoiseTris, 200u) << "2 帧浮噪应先长出噪点面以便验证雕刻清除";

    // 2) 再扫 6 帧后方真表面（第 1 帧达 minHit=1，第 2..6 帧为已确认真表面、每帧穿透浮噪，
    //    carveHits 达 5 >= 2*2=4 → 浮噪体素被雕刻驱逐）
    for (int f = 0; f < 6; ++f) {
        ASSERT_TRUE(b.feedFrame(surf.data(), static_cast<int>(surf.size() / 3), R, T));
    }
    std::vector<float> v1; std::vector<uint32_t> t1;
    ASSERT_TRUE(b.finish(v1, t1));
    size_t remainNoise = 0, surfTris = 0;
    for (size_t i = 0; i + 2 < t1.size(); i += 3) {
        const float zc = (v1[t1[i] * 3 + 2] + v1[t1[i + 1] * 3 + 2] + v1[t1[i + 2] * 3 + 2]) / 3.0f;
        if (zc < 298.5f) ++remainNoise;
        else ++surfTris;
    }
    fprintf(stderr, "[FreeSpaceCarve] 初始浮噪=%zu -> 雕刻后残留=%zu｜后方真表面=%zu\n",
            initialNoiseTris, remainNoise, surfTris);
    EXPECT_LT(remainNoise, initialNoiseTris / 10) << "表面前方浮噪团应被视线自由空间雕刻清除 90%+";
    EXPECT_GE(surfTris, 3000u) << "后方真表面 20x20mm 应保持完整满面（~3200），无孔洞损伤";
}
