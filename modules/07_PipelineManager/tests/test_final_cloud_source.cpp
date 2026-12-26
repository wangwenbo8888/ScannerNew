// ============================================================================
// test_final_cloud_source.cpp — 终版点云来源与三级回退判定（纯逻辑；三期全切 §6.2／§6.3；
// 261226 收工「TSDF 接 MC」再修订：主选来源由入参说明——mc 模式＝MC 顶点、legacy＝数据 TSDF 重放）
// 设计：docs/plans/2026-12-26-收工TSDF接MC出点云-design.md §6.3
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

TEST(PointcloudFinalSourceTest, SourceNamesAreDistinct) {
    EXPECT_STRNE(finalCloudSourceName(FinalCloudSource::None), finalCloudSourceName(FinalCloudSource::TsdfReplay));
    EXPECT_STRNE(finalCloudSourceName(FinalCloudSource::Z6Vertices), finalCloudSourceName(FinalCloudSource::TsdfReplay));
    EXPECT_STRNE(finalCloudSourceName(FinalCloudSource::McVertices), finalCloudSourceName(FinalCloudSource::TsdfReplay));
    EXPECT_STRNE(finalCloudSourceName(FinalCloudSource::McVertices), finalCloudSourceName(FinalCloudSource::Z6Vertices));
}

// ============================ legacy 模式（主选＝数据 TSDF 重放）============================

// ①：数据 TSDF 重放成形 → 来源＝TsdfReplay，点＝重放点，法线＝视线法线（指向最近采集光心）
TEST(PointcloudFinalSourceTest, ChoosePrefersTsdfReplay) {
    const std::vector<float> tsdf = {0, 0, 300, 10, 0, 300, 0, 10, 300};
    const std::vector<double> cams = {0, 0, 0, 5, 0, 0};
    auto c = chooseFinalCloud(true, tsdf, cams, FinalCloudSource::TsdfReplay, {1, 2, 3, 4, 5, 6, 7, 8, 9}, {0, 1, 2}, {0, 0, 0});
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
    const auto c1 = chooseFinalCloud(false, {}, cams, FinalCloudSource::TsdfReplay, v, {0, 1, 2}, cams);   // 有失败帧
    const auto c2 = chooseFinalCloud(true, {}, cams, FinalCloudSource::TsdfReplay, v, {0, 1, 2}, cams);    // 提取为空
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
    expectNone(chooseFinalCloud(false, {}, cams, FinalCloudSource::TsdfReplay, {}, {}, cams));                        // 两级皆空
    expectNone(chooseFinalCloud(true, {}, cams, FinalCloudSource::TsdfReplay, {0, 0, 0, 1, 0, 0}, {0, 1, 0}, cams));  // Z6 不足 3 顶点
    expectNone(chooseFinalCloud(true, {}, cams, FinalCloudSource::TsdfReplay, {0, 0, 0, 1, 0, 0, 0, 1, 0}, {0, 1, 7}, cams));  // 索引越界
    expectNone(chooseFinalCloud(true, {}, cams, FinalCloudSource::TsdfReplay, {0, 0, 0, 1, 0, 0, 0, 1, 0}, {0, 1, 2}, {}));    // Z6 成形但无光心
    expectNone(chooseFinalCloud(true, {1, 2}, cams, FinalCloudSource::TsdfReplay, {}, {}, cams));                     // 重放点长度不成 3 的倍数
    // 重放成形但无采集光心 → ① 不成立，落到 ②
    EXPECT_EQ(chooseFinalCloud(true, {0, 0, 300, 1, 0, 300, 0, 1, 300}, {}, FinalCloudSource::TsdfReplay,
                               {0, 0, 300, 1, 0, 300, 0, 1, 300}, {0, 1, 2}, cams).source,
              FinalCloudSource::Z6Vertices);
}

// ============================ mc 模式（主选＝MC 顶点；261226 收工「TSDF 接 MC」）============================

// ①：MC 网格顶点成形 → 来源＝McVertices，点＝顶点，法线＝视线法线（与显示的是同一张网格）
TEST(PointcloudFinalSourceTest, McModeNamesSourceMcVertices) {
    const std::vector<float> verts = {0, 0, 300, 10, 0, 300, 0, 10, 300};
    const std::vector<double> cams = {0, 0, 0, 5, 0, 0};
    auto c = chooseFinalCloud(true, verts, cams, FinalCloudSource::McVertices, {}, {}, {});
    EXPECT_EQ(c.source, FinalCloudSource::McVertices);
    EXPECT_EQ(c.xyz, verts);
    EXPECT_TRUE(c.reason.empty());
    ASSERT_EQ(c.nrm.size(), verts.size());
    for (size_t i = 0; i + 2 < verts.size(); i += 3) {
        const cv::Vec3f n(c.nrm[i], c.nrm[i + 1], c.nrm[i + 2]);
        EXPECT_NEAR(cv::norm(n), 1.0f, 1e-5f) << "点 " << i / 3;
        EXPECT_LT(n[2], 0.f) << "朝相机（相机在 z=0 一侧，点在 z=300）";
    }
}

// ②③：mc 模式下收工不构 Z6（调用方给空入参）——主选不成形直接到 None，原因按 mc 口径写
TEST(PointcloudFinalSourceTest, McModeSkipsZ6AndReportsReason) {
    const std::vector<double> cams = {0, 0, 0};
    // 表未建成／有失败帧
    auto a = chooseFinalCloud(false, {}, cams, FinalCloudSource::McVertices, {}, {}, {});
    EXPECT_EQ(a.source, FinalCloudSource::None);
    EXPECT_EQ(a.reason, "收工 TSDF＋MC 表未建成或有失败帧；Z6 构网无产出、不成形或无采集光心");
    EXPECT_TRUE(a.xyz.empty());
    EXPECT_TRUE(a.nrm.empty());
    // 表建成但抽壳无产出
    auto b = chooseFinalCloud(true, {}, cams, FinalCloudSource::McVertices, {}, {}, {});
    EXPECT_EQ(b.source, FinalCloudSource::None);
    EXPECT_EQ(b.reason, "MC 顶点：抽壳无产出；Z6 构网无产出、不成形或无采集光心");
    // 顶点成形但无采集光心（不该发生；守一口）
    auto d = chooseFinalCloud(true, {0, 0, 300, 1, 0, 300, 0, 1, 300}, {}, FinalCloudSource::McVertices, {}, {}, {});
    EXPECT_EQ(d.source, FinalCloudSource::None);
    EXPECT_NE(d.reason.find("无采集光心"), std::string::npos) << d.reason;
}

// 回退链保留 Z6 一级（人工裁定）：主选＝MC 而调用方仍给了成形的 Z6 网格与光心时，纯函数照常回退
//（07 的 mc 模式不会这样调用——这里只锁住「回退一级仍在」的契约）
TEST(PointcloudFinalSourceTest, McModeKeepsZ6FallbackLevel) {
    const std::vector<float> v = {0, 0, 300, 2, 0, 300, 0, 2, 300};
    const std::vector<double> cams = {0, 0, 0};
    const auto c = chooseFinalCloud(true, {}, cams, FinalCloudSource::McVertices, v, {0, 1, 2}, cams);
    EXPECT_EQ(c.source, FinalCloudSource::Z6Vertices);
    EXPECT_EQ(c.xyz, v);
    EXPECT_FALSE(c.reason.empty());
}
