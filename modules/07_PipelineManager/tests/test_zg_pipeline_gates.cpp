// test_zg_pipeline_gates.cpp — 261212 移植项（BA 后逐帧体检 + ZG 网格写出）单测
#include <gtest/gtest.h>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <vector>

#include "pipelines/globaloptim/gba_frame_health.h"
#include "pipelines/globaloptim/final_mesh_ply.h"
#include "pipelines/scan/fivechain/fc_line_continuity.h"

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

// 261227 融合构网退役至两条线：落盘助手只剩「OpenCV 世界系直出」一种（原给 Z6 用的镜像 z、翻绕序分支已删）
TEST(ZgPipelineGatesTest, WriteFinalMeshBinaryPlyKeepsOpenCvCoordinatesAndWinding) {
    const auto tmp = std::filesystem::temp_directory_path() / "test_final_mesh_ply_out.ply";
    std::error_code ec;
    std::filesystem::remove(tmp, ec);
    const float verts[9] = {0.0f, 0.0f, 300.0f,  10.0f, 0.0f, 300.0f,  0.0f, 10.0f, 300.0f};
    const uint32_t tris[3] = {0, 1, 2};
    ASSERT_TRUE(writeFinalMeshBinaryPly(tmp.string(), verts, 3, tris, 1));
    ASSERT_TRUE(std::filesystem::exists(tmp));
    std::ifstream f(tmp, std::ios::binary);
    std::string line;
    while (std::getline(f, line)) {
        if (line == "end_header") break;
    }
    float rv[9]{};
    f.read(reinterpret_cast<char*>(rv), sizeof(rv));
    for (int i = 0; i < 9; ++i) EXPECT_FLOAT_EQ(rv[i], verts[i]) << "坐标原样落盘（第 " << i << " 个数）";
    uint8_t n = 0;
    int32_t idx[3]{};
    f.read(reinterpret_cast<char*>(&n), 1);
    f.read(reinterpret_cast<char*>(idx), sizeof(idx));
    EXPECT_EQ(n, 3u);
    EXPECT_EQ(idx[0], 0);
    EXPECT_EQ(idx[1], 1);
    EXPECT_EQ(idx[2], 2);
    std::filesystem::remove(tmp, ec);
}

// 261213 选项 2 回归：沿单条激光线 3D 连续性切段门——
// 1) 在多条线按行交错排布下，同时完整保留 40mm 高度差的桌面段与工件顶面段（不像单平面门误杀立体工件）；
// 2) 100% 精准剔除台阶单目遮挡错配（3~5 点、跳变 +6~+36mm）与孤立反光短碎段。
TEST(ZgPipelineGatesTest, LineContinuityKeeps3DStepWorkpieceAndKillsOcclusionFragments) {
    using namespace Scanner::pipeline::fc;
    std::vector<float> xyz;
    std::vector<int> ids;
    auto pushPt = [&](int lid, float x, float y, float z) {
        ids.push_back(lid);
        xyz.push_back(x); xyz.push_back(y); xyz.push_back(z);
    };

    // 按行交错写入 2 条激光线（lid=10, lid=11）：
    //   · 行 0..19：桌面段（z=400mm，间距 0.3mm，每条线 20 点 → 保留）
    //   · 行 20..23：台阶遮挡错配段（z=435mm 跳变 +35mm，每条线仅 4 点 → 必须全剔）
    //   · 行 24..43：高出桌面 40mm 的金属工件顶面（z=360mm，间距 0.3mm，每条线 20 点 → 必须全留）
    //   · 行 44..46：反光短碎段（z=367mm 跳变 +7mm，仅 3 点 → 必须全剔）
    for (int row = 0; row < 47; ++row) {
        for (int lid : {10, 11}) {
            const float x = (lid == 10) ? -20.0f : 20.0f;
            const float y = row * 0.3f;
            float z = 400.0f;
            if (row >= 20 && row <= 23) z = 435.0f;       // 遮挡错配 +35mm（4 点）
            else if (row >= 24 && row <= 43) z = 360.0f;  // 真实工件顶面（高 40mm，20 点）
            else if (row >= 44) z = 367.0f;               // 反光短碎段 +7mm（3 点）
            pushPt(lid, x, y, z);
        }
    }

    const int n0 = static_cast<int>(ids.size());  // 47 * 2 = 94
    const auto r = filterLineContinuity3D(xyz.data(), ids.data(), n0, /*jumpMm=*/3.5f, /*minRunPts=*/8);
    EXPECT_EQ(r.runsTotal, 8);   // 2 线 × 4 段
    EXPECT_EQ(r.runsKept, 4);    // 仅桌面 2 段 + 工件顶面 2 段保留
    EXPECT_EQ(r.kept, 80);       // (20 + 20) * 2
    EXPECT_EQ(r.pruned, 14);     // (4 + 3) * 2

    int keptTable = 0, keptTop = 0, keptBad = 0;
    for (int i = 0; i < r.kept; ++i) {
        const float z = xyz[3 * i + 2];
        if (std::fabs(z - 400.0f) < 0.1f) ++keptTable;
        else if (std::fabs(z - 360.0f) < 0.1f) ++keptTop;
        else ++keptBad;
    }
    EXPECT_EQ(keptTable, 40) << "桌面段应 100% 保留";
    EXPECT_EQ(keptTop, 40) << "高出桌面 40mm 的真实立体工件顶面应 100% 保留";
    EXPECT_EQ(keptBad, 0) << "遮挡错配与反光短碎段应 0 残留";
}
