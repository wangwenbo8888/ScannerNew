// ============================================================================
// test_final_cloud_source.cpp — 终版点云来源与三级回退判定（纯逻辑；三期全切 §6.2／§6.3）
// 视线法线 computeViewNormals 的用例在 test_globaloptim（ViewNormalsPointToNearestCamera）
// ============================================================================
#include "pipelines/pointcloud_final_source.h"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

using Scanner::pipeline::FinalCloudChoice;
using Scanner::pipeline::FinalCloudSource;
using Scanner::pipeline::chooseFinalCloud;
using Scanner::pipeline::finalCloudSourceName;

TEST(PointcloudFinalSourceTest, SourceNamesAreDistinct) {
    EXPECT_STRNE(finalCloudSourceName(FinalCloudSource::None), finalCloudSourceName(FinalCloudSource::TsdfReplay));
    EXPECT_STRNE(finalCloudSourceName(FinalCloudSource::Z6Vertices), finalCloudSourceName(FinalCloudSource::TsdfReplay));
}

// ①：数据 TSDF 重放成形 → 来源＝TsdfReplay，点＝重放点，法线＝视线法线（指向最近采集光心）
TEST(PointcloudFinalSourceTest, ChoosePrefersTsdfReplay) {
    const std::vector<float> tsdf = {0, 0, 300, 10, 0, 300, 0, 10, 300};
    const std::vector<double> cams = {0, 0, 0, 5, 0, 0};
    auto c = chooseFinalCloud(true, tsdf, cams, {1, 2, 3, 4, 5, 6, 7, 8, 9}, {0, 1, 2}, {0, 0, 0});
    EXPECT_EQ(c.source, FinalCloudSource::TsdfReplay);
    EXPECT_EQ(c.xyz, tsdf) << "Z6 顶点再好也不抢：主选成形即取主选";
    EXPECT_TRUE(c.reason.empty());
    ASSERT_EQ(c.nrm.size(), tsdf.size());
    for (size_t i = 0; i + 2 < tsdf.size(); i += 3) {
        const cv::Vec3f n(c.nrm[i], c.nrm[i + 1], c.nrm[i + 2]);
        const cv::Vec3f p(tsdf[i], tsdf[i + 1], tsdf[i + 2]);
        EXPECT_NEAR(cv::norm(n), 1.0f, 1e-5f) << "点 " << i / 3;
        EXPECT_GT(n.dot(-p), 0.0f) << "朝相机侧（点 " << i / 3 << "）";
    }
}

// ②：重放不可用（有失败帧／表未建成／提取为空）→ 来源＝Z6 顶点，法线＝视线法线，带原因
TEST(PointcloudFinalSourceTest, ChooseFallsBackToZ6Vertices) {
    const std::vector<float> v = {0, 0, 300, 2, 0, 300, 0, 2, 300};
    const std::vector<double> cams = {0, 0, 0};
    const auto c1 = chooseFinalCloud(false, {}, cams, v, {0, 1, 2}, cams);   // 有失败帧
    const auto c2 = chooseFinalCloud(true, {}, cams, v, {0, 1, 2}, cams);    // 提取为空
    for (const auto* c : {&c1, &c2}) {
        EXPECT_EQ(c->source, FinalCloudSource::Z6Vertices);
        EXPECT_EQ(c->xyz, v);
        ASSERT_EQ(c->nrm.size(), v.size());
        EXPECT_FALSE(c->reason.empty()) << "回退必须留原因（02 与日志要带）";
        for (size_t i = 0; i + 2 < v.size(); i += 3)
            EXPECT_NEAR(cv::norm(cv::Vec3f(c->nrm[i], c->nrm[i + 1], c->nrm[i + 2])), 1.0f, 1e-5f);
    }
}

// ③：两级都不成形 → 来源＝None：点与法线皆空（02 据此保留会话层快照）、原因非空
TEST(PointcloudFinalSourceTest, ChooseKeepsSnapshotWhenAllStagesFail) {
    const std::vector<double> cams = {0, 0, 0};
    auto expectNone = [](const FinalCloudChoice& c) {
        EXPECT_EQ(c.source, FinalCloudSource::None);
        EXPECT_TRUE(c.xyz.empty());
        EXPECT_TRUE(c.nrm.empty());
        EXPECT_FALSE(c.reason.empty());
    };
    expectNone(chooseFinalCloud(false, {}, cams, {}, {}, cams));                        // 两级皆空
    expectNone(chooseFinalCloud(true, {}, cams, {0, 0, 0, 1, 0, 0}, {0, 1, 0}, cams));  // Z6 不足 3 顶点
    expectNone(chooseFinalCloud(true, {}, cams, {0, 0, 0, 1, 0, 0, 0, 1, 0}, {0, 1, 7}, cams));  // 索引越界
    expectNone(chooseFinalCloud(true, {}, cams, {0, 0, 0, 1, 0, 0, 0, 1, 0}, {0, 1, 2}, {}));    // Z6 成形但无光心
    expectNone(chooseFinalCloud(true, {1, 2}, cams, {}, {}, cams));                     // 重放点长度不成 3 的倍数
    // 重放成形但无采集光心 → ① 不成立，落到 ②
    EXPECT_EQ(chooseFinalCloud(true, {0, 0, 300, 1, 0, 300, 0, 1, 300}, {}, {0, 0, 300, 1, 0, 300, 0, 1, 300}, {0, 1, 2}, cams).source,
              FinalCloudSource::Z6Vertices);
}
