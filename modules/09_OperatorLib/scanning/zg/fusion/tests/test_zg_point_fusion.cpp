// test_zg_point_fusion.cpp — Z4 ZG 在线 TSDF 融合算子（CPU + GPU）产线单测
#include <gtest/gtest.h>
#include <cmath>
#include <vector>

#include "vf/vf_api.h"

namespace {

// 生成传感器系平面扫描帧（z = -300mm，x/y 均匀点阵）
std::vector<float> makePlaneFrame(float zMm, int nx, int ny, float step) {
    std::vector<float> pts;
    pts.reserve(static_cast<size_t>(nx * ny) * 3);
    for (int j = 0; j < ny; ++j) {
        const float y = (j - ny / 2) * step;
        for (int i = 0; i < nx; ++i) {
            const float x = (i - nx / 2) * step;
            pts.push_back(x);
            pts.push_back(y);
            pts.push_back(zMm);
        }
    }
    return pts;
}

void makeTranslationPose(double tx, double ty, double tz, double pose[16]) {
    for (int i = 0; i < 16; ++i) pose[i] = 0.0;
    pose[0] = 1.0; pose[5] = 1.0; pose[10] = 1.0; pose[15] = 1.0;
    pose[3] = tx; pose[7] = ty; pose[11] = tz;
}

void runFusionSmoke(const std::string& engineName) {
    ZGAPI_PointFusion pf;
    vfm::Options opt;
    opt.grid_size = 1.0f;
    opt.engine = engineName;
    opt.avg_fuse = true;
    opt.per_frame_vote = true;
    pf.Initialize(opt);

    const auto pts = makePlaneFrame(-300.0f, 30, 30, 1.0f);
    const int n = static_cast<int>(pts.size() / 3);
    int totalFused = 0;
    for (int f = 0; f < 4; ++f) {
        double pose[16];
        makeTranslationPose(f * 2.0, 0.0, 0.0, pose);
        totalFused += pf.InsertFrames(pts.data(), n, pose);
    }
    EXPECT_GT(totalFused, 0);

    const int nTris = pf.Reconstruct(nullptr);
    EXPECT_GT(nTris, 50) << "engine=" << engineName;
    EXPECT_GT(pf.GetVerticesNum(), 30);
    EXPECT_NE(pf.GetVertexs(), nullptr);
    EXPECT_NE(pf.GetTriangleIndices(), nullptr);

    pf.ClearAll();
    EXPECT_EQ(pf.Reconstruct(nullptr), 0);
}

}  // namespace

TEST(ZgPointFusionTest, CpuEngineFusesAndReconstructs) {
    runFusionSmoke("cpu");
}

TEST(ZgPointFusionTest, GpuEngineFusesAndReconstructs) {
    runFusionSmoke("gpu");
}
