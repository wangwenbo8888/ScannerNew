// test_zg_pipeline_gates.cpp — 261212 移植项（BA 后逐帧体检 + ZG 网格写出）单测
#include <gtest/gtest.h>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <vector>

#include "pipelines/globaloptim/gba_frame_health.h"
#include "pipelines/globaloptim/zg_mesh_ply.h"

using namespace Scanner::pipeline;

namespace {

Scanner::Pose identityPose(double tx = 0.0, double ty = 0.0, double tz = 0.0) {
    Scanner::Pose p{};
    p.R[0] = 1.0; p.R[4] = 1.0; p.R[8] = 1.0;
    p.t[0] = tx; p.t[1] = ty; p.t[2] = tz;
    return p;
}

}  // namespace

TEST(ZgPipelineGatesTest, BaFrameHealthDisabledIsNoop) {
    std::vector<FrameObs> obs(2);
    std::vector<Scanner::Pose> poses = {identityPose(), identityPose()};
    std::vector<calib::GlobalMarker> gba(1);
    gba[0].globalId = 0; gba[0].X = cv::Point3d(10, 20, 300);

    GbaFrameHealthConfig cfg;
    cfg.enabled = false;
    const auto r = evaluateGbaFrameHealth(obs, poses, gba, cfg);
    EXPECT_EQ(r.quarantinedCount, 0u);
    ASSERT_EQ(r.quarantined.size(), 2u);
    EXPECT_EQ(r.quarantined[0], 0u);
    EXPECT_EQ(r.quarantined[1], 0u);
}

TEST(ZgPipelineGatesTest, BaFrameHealthQuarantinesHighResidAndLowObs) {
    // 3 帧：
    //   帧0：3 个观测，残差 0.05mm -> 通过
    //   帧1：3 个观测，残差 0.60mm (>0.2mm) -> 隔离
    //   帧2：只有 1 个观测 (<2) -> 隔离
    std::vector<calib::GlobalMarker> gba(3);
    for (int i = 0; i < 3; ++i) {
        gba[i].globalId = i;
        gba[i].X = cv::Point3d(i * 100.0, 0.0, 300.0);
    }

    std::vector<FrameObs> obs(3);
    std::vector<Scanner::Pose> poses = {identityPose(), identityPose(), identityPose()};
    for (int i = 0; i < 3; ++i) {
        MarkerObs m0{}; m0.globalId = i;
        m0.xyz[0] = gba[i].X.x + 0.05; m0.xyz[1] = 0.0; m0.xyz[2] = 300.0;
        obs[0].markerObs.push_back(m0);

        MarkerObs m1{}; m1.globalId = i;
        m1.xyz[0] = gba[i].X.x + 0.60; m1.xyz[1] = 0.0; m1.xyz[2] = 300.0;
        obs[1].markerObs.push_back(m1);
    }
    MarkerObs m2{}; m2.globalId = 0;
    m2.xyz[0] = 0.0; m2.xyz[1] = 0.0; m2.xyz[2] = 300.0;
    obs[2].markerObs.push_back(m2);

    GbaFrameHealthConfig cfg;
    cfg.enabled = true;
    cfg.replayResidMm = 0.2;
    cfg.replayMinObs = 2;
    cfg.maxQuarantineFrac = 0.0;  // 本用例测纯阈值，不触发率帽

    const auto r = evaluateGbaFrameHealth(obs, poses, gba, cfg);
    EXPECT_EQ(r.evaluatedFrames, 3u);
    EXPECT_EQ(r.quarantinedCount, 2u);
    EXPECT_FALSE(r.trippedFailsafe);
    ASSERT_EQ(r.quarantined.size(), 3u);
    EXPECT_EQ(r.quarantined[0], 0u);
    EXPECT_EQ(r.quarantined[1], 1u);
    EXPECT_EQ(r.quarantined[2], 1u);
    EXPECT_GT(r.rmse3dMm, 0.2);

    // 故障安全率帽：2/3 = 66.7% > 50% → 自动撤销全量隔离，防止误杀整趟点云
    cfg.maxQuarantineFrac = 0.5;
    const auto rSafe = evaluateGbaFrameHealth(obs, poses, gba, cfg);
    EXPECT_TRUE(rSafe.trippedFailsafe);
    EXPECT_EQ(rSafe.rawQuarantinedCount, 2u);
    EXPECT_EQ(rSafe.quarantinedCount, 0u);

    // replayMinObs=0 时，少观测/无观测帧不被误杀，只精准隔离高残差帧（1/3 < 50%）
    cfg.replayMinObs = 0;
    const auto rZeroMin = evaluateGbaFrameHealth(obs, poses, gba, cfg);
    EXPECT_FALSE(rZeroMin.trippedFailsafe);
    EXPECT_EQ(rZeroMin.quarantinedCount, 1u);
    EXPECT_EQ(rZeroMin.quarantined[0], 0u);
    EXPECT_EQ(rZeroMin.quarantined[1], 1u);
    EXPECT_EQ(rZeroMin.quarantined[2], 0u);
}

TEST(ZgPipelineGatesTest, WriteZgMeshBinaryPlyMirrorsZAndReversesWinding) {
    const auto tmp = std::filesystem::temp_directory_path() / "test_zg_mesh_ply_out.ply";
    std::error_code ec;
    std::filesystem::remove(tmp, ec);

    const float verts[9] = {0.0f, 0.0f, -300.0f,  10.0f, 0.0f, -300.0f,  0.0f, 10.0f, -300.0f};
    const uint32_t tris[3] = {0, 1, 2};
    ASSERT_TRUE(writeZgMeshBinaryPly(tmp.string(), verts, 3, tris, 1, true));
    ASSERT_TRUE(std::filesystem::exists(tmp));

    std::ifstream f(tmp, std::ios::binary);
    std::string line;
    while (std::getline(f, line)) {
        if (line == "end_header") break;
    }
    float rv[9]{};
    f.read(reinterpret_cast<char*>(rv), sizeof(rv));
    EXPECT_FLOAT_EQ(rv[2], 300.0f);
    EXPECT_FLOAT_EQ(rv[5], 300.0f);
    EXPECT_FLOAT_EQ(rv[8], 300.0f);
    uint8_t n = 0;
    int32_t idx[3]{};
    f.read(reinterpret_cast<char*>(&n), 1);
    f.read(reinterpret_cast<char*>(idx), sizeof(idx));
    EXPECT_EQ(n, 3u);
    EXPECT_EQ(idx[0], 0);
    EXPECT_EQ(idx[1], 2);
    EXPECT_EQ(idx[2], 1);

    std::filesystem::remove(tmp, ec);
}
