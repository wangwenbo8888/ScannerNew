// test_zg_orig_fusion.cpp — Z6 原版 PointFusion 复刻引擎（ZGOrigFusion）产线单测
#include <gtest/gtest.h>
#include <cmath>
#include <vector>

#include "zfo/zfo_api.h"
#include "zfo/zfo_inputs.h"

using namespace zfo;

namespace {

// 构造有序扫描线点云（原版 ZGOrigFusion 阶段 2 依赖点沿扫描线顺序相邻）
std::vector<Pnf> makeOrderedPlane(float zMm, int lines, int ptsPerLine,
                                  float lineStep, float ptStep) {
    std::vector<Pnf> out;
    out.reserve(static_cast<size_t>(lines * ptsPerLine));
    for (int l = 0; l < lines; ++l) {
        const float y = (l - lines / 2) * lineStep;
        for (int i = 0; i < ptsPerLine; ++i) {
            const float x = (i - ptsPerLine / 2) * ptStep;
            Pnf p{};
            p.x = x; p.y = y; p.z = zMm;
            p.nx = 0.0f; p.ny = 0.0f; p.nz = 0.0f;
            p.status = 0x0101u;  // byte0!=0 有效
            out.push_back(p);
        }
    }
    return out;
}

void makePose(double tx, double ty, double tz, double pose[16]) {
    for (int i = 0; i < 16; ++i) pose[i] = 0.0;
    pose[0] = 1.0; pose[5] = 1.0; pose[10] = 1.0; pose[15] = 1.0;
    pose[3] = tx; pose[7] = ty; pose[11] = tz;
}

}  // namespace

TEST(ZgOrigFusionTest, ConfigJsonRoundTrip) {
    OrigFusionConfig c;
    c.grid = 0.5;
    c.threads = 8;
    c.neighborDist = 2.5f;
    c.radiusFactor = 3.0f;
    c.keyframeDivisor = 12;
    c.keyframeAngleDeg = 0.1f;
    c.allocAllBlocks = true;
    c.simdMode = 2;
    c.windowScale = 3.0f;
    c.recRegularize = true;
    c.recTuning.avgRadiusCells = 1;
    c.recTuning.smoothIters = 2;

    const auto j = c.toJson();
    const auto q = OrigFusionConfig::fromJson(j);
    EXPECT_DOUBLE_EQ(q.grid, 0.5);
    EXPECT_EQ(q.threads, 8);
    EXPECT_FLOAT_EQ(q.neighborDist, 2.5f);
    EXPECT_FLOAT_EQ(q.radiusFactor, 3.0f);
    EXPECT_EQ(q.keyframeDivisor, 12);
    EXPECT_FLOAT_EQ(q.keyframeAngleDeg, 0.1f);
    EXPECT_FLOAT_EQ(q.windowScale, 3.0f);
    EXPECT_TRUE(q.recRegularize);
    EXPECT_EQ(q.recTuning.avgRadiusCells, 1);
    EXPECT_EQ(q.recTuning.smoothIters, 2);
}

TEST(ZgOrigFusionTest, ReplayFramesAndReconstructProducesMesh) {
    OrigFusionConfig cfg;
    cfg.grid = 1.0;
    cfg.threads = 4;
    cfg.windowScale = 2.0f;
    cfg.recRegularize = true;
    ZGOrigFusion eng(cfg);

    // 灌入 6 帧略有平移的平面扫描（注意原版滞后 1 帧积分，所以灌 ≥3 帧）
    int ran = 0;
    for (int f = 0; f < 6; ++f) {
        auto pts = makeOrderedPlane(-300.0f, 24, 32, 0.9f, 0.8f);
        double pose[16];
        makePose(f * 1.5, 0.0, 0.0, pose);
        if (eng.InsertFrames(pts.data(), static_cast<int>(pts.size()), pose)) ++ran;
    }
    EXPECT_GE(ran, 5);

    MeshOut mesh;
    std::string err;
    ASSERT_TRUE(eng.Reconstruct(mesh, &err)) << err;
    EXPECT_GT(mesh.v.size() / 3, 50u);
    EXPECT_GT(mesh.tri.size() / 3, 50u);

    eng.ClearAll();
    EXPECT_EQ(eng.frameCount(), 0);
}

// 261212 P17：乱序点云经 OrderAlongScanLines 串线后，Z6 完整构出三角面（不串线会丢 98%）
TEST(ZgOrigFusionTest, ShuffledPointsOrderedAlongScanLinesProducesMesh) {
    auto ordered = makeOrderedPlane(-300.0f, 24, 32, 0.9f, 0.8f);
    // 故意按列打乱点序（模拟产线按列存储的档案，相邻点跨线 >10mm）
    const size_t n = ordered.size();
    std::vector<float> shuffledXyz(n * 3);
    for (size_t i = 0; i < n; ++i) {
        const size_t srcIdx = (i * 37) % n;  // gcd(37, 768) == 1，打散相邻关系
        shuffledXyz[3 * i + 0] = ordered[srcIdx].x;
        shuffledXyz[3 * i + 1] = ordered[srcIdx].y;
        shuffledXyz[3 * i + 2] = ordered[srcIdx].z;
    }
    std::vector<int> ord;
    OrderAlongScanLines(shuffledXyz.data(), static_cast<int>(n), ord, 1.5f);
    ASSERT_EQ(ord.size(), n);

    OrigFusionConfig cfg;
    cfg.grid = 1.0;
    cfg.threads = 4;
    cfg.windowScale = 2.0f;
    cfg.recRegularize = true;
    ZGOrigFusion eng(cfg);
    for (int f = 0; f < 6; ++f) {
        std::vector<Pnf> pts(n);
        for (size_t k = 0; k < n; ++k) {
            const size_t oi = static_cast<size_t>(ord[k]);
            pts[k] = {shuffledXyz[3 * oi], shuffledXyz[3 * oi + 1], shuffledXyz[3 * oi + 2],
                      0.f, 0.f, 0.f, 0x0101u};
        }
        double pose[16];
        makePose(f * 1.5, 0.0, 0.0, pose);
        eng.InsertFrames(pts.data(), static_cast<int>(n), pose);
    }
    MeshOut mesh;
    std::string err;
    ASSERT_TRUE(eng.Reconstruct(mesh, &err)) << err;
    EXPECT_GT(mesh.tri.size() / 3, 50u);
}
