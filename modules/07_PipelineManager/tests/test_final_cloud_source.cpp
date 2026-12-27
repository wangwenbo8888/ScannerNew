// ============================================================================
// test_final_cloud_source.cpp — 终版点云来源与两级回退判定（纯逻辑）
// 261227 融合构网退役至两条线：回退由三级收成两级（MC 顶点 → 保留会话层快照）；
// legacy 的数据 TSDF 重放与 Z6 构网顶点两级随实现删除。
// 设计：docs/plans/2026-12-27-融合构网退役至两条线-design.md §3.2
// 视线法线 computeViewNormals 的用例在 test_globaloptim（ViewNormalsPointToNearestCamera）
// ============================================================================
#include "pipelines/pointcloud_final_source.h"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

#include <string>

using Scanner::pipeline::FinalCloudChoice;
using Scanner::pipeline::FinalCloudSource;
using Scanner::pipeline::chooseFinalCloud;
using Scanner::pipeline::finalCloudSourceName;

// 只剩两种来源，名字各异（日志与 02 据此区分）
TEST(PointcloudFinalSourceTest, OnlyTwoSourcesWithDistinctNames) {
    EXPECT_STREQ(finalCloudSourceName(FinalCloudSource::None), "未替换（保留会话层快照）");
    EXPECT_STREQ(finalCloudSourceName(FinalCloudSource::McVertices), "MC 顶点");
    EXPECT_STRNE(finalCloudSourceName(FinalCloudSource::None), finalCloudSourceName(FinalCloudSource::McVertices));
}

// ①：MC 网格顶点成形 → 来源＝McVertices，点＝顶点，法线＝视线法线（与显示的是同一张网格）
TEST(PointcloudFinalSourceTest, ChoosesMcVerticesWithViewNormals) {
    const std::vector<float> verts = {0, 0, 300, 10, 0, 300, 0, 10, 300};
    const std::vector<double> cams = {0, 0, 0, 5, 0, 0};
    auto c = chooseFinalCloud(true, verts, cams);
    EXPECT_EQ(c.source, FinalCloudSource::McVertices);
    EXPECT_EQ(c.xyz, verts);
    EXPECT_TRUE(c.reason.empty());
    ASSERT_EQ(c.nrm.size(), verts.size());
    for (size_t i = 0; i + 2 < verts.size(); i += 3) {
        const cv::Vec3f n(c.nrm[i], c.nrm[i + 1], c.nrm[i + 2]);
        const cv::Vec3f p(verts[i], verts[i + 1], verts[i + 2]);
        EXPECT_NEAR(cv::norm(n), 1.0f, 1e-5f) << "点 " << i / 3;
        EXPECT_GT(n.dot(-p), 0.0f) << "朝相机侧（点 " << i / 3 << "）";
    }
}

// ②：主选不成形 → 来源＝None（02 保留会话层快照），点与法线皆空，原因按口径写、供日志与 1609 事件带出
TEST(PointcloudFinalSourceTest, FallsBackToSnapshotWithReason) {
    const std::vector<double> cams = {0, 0, 0};
    auto expectNone = [](const FinalCloudChoice& c, const char* why) {
        EXPECT_EQ(c.source, FinalCloudSource::None);
        EXPECT_TRUE(c.xyz.empty());
        EXPECT_TRUE(c.nrm.empty());
        EXPECT_EQ(c.reason, why);
    };
    expectNone(chooseFinalCloud(false, {}, cams), "收工 TSDF＋MC 表未建成或有失败帧");              // 表未建成／有失败帧
    expectNone(chooseFinalCloud(true, {}, cams), "MC 顶点：抽壳无产出");                             // 抽壳无产出
    expectNone(chooseFinalCloud(true, {1, 2}, cams), "MC 顶点点数据不成形");                          // 长度不成 3 的倍数
    expectNone(chooseFinalCloud(true, {0, 0, 300, 1, 0, 300, 0, 1, 300}, {}),
               "MC 顶点无采集光心");                                                                 // 顶点成形但没有光心
}
