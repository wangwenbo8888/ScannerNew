// ============================================================================
// test_fc_live_tsdf_push.cpp — 数据 TSDF 快照 → UI 块（纯逻辑）单测
// 二期步骤 2；设计 docs/plans/2026-12-20-点云融合切换TSDF-二期-design.md §6.4
// ============================================================================
#include "pipelines/scan/fivechain/fc_live_tsdf_push.h"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>
#include <chrono>
#include <vector>

namespace fc = Scanner::pipeline::fc;

// 6 点、已删位置 x≈3：滤掉 1 点 → 5 点；上限 3 → 步长 2；法线三元组逐点对齐、已删点不上屏
TEST(FcLiveTsdfPush, ComposeFiltersDeletedAndStrides) {
    std::vector<float> xyz = {1,0,0,  2,0,0,  3,0,0,  4,0,0,  5,0,0,  6,0,0};
    std::vector<float> nrm = {0,0,-1, 0,0,-1, 0,0,-1, 0,0,-1, 0,0,-1, 0,0,-1};
    auto deleted = fc::FcDeletedPositions::build({cv::Point3f(3.f, 0.f, 0.f)}, 0.5f);
    std::vector<float> outXyz, outNrm;
    const auto st = fc::composeTsdfPush(xyz, nrm, deleted.get(), 3, outXyz, outNrm);
    EXPECT_EQ(st.keptBeforeStride, 5u) << "6 点滤掉 1 个已删";
    EXPECT_EQ(st.stride, 2u) << "5 点上限 3 → 步长 2";
    ASSERT_EQ(outXyz.size() % 3, 0u);
    EXPECT_EQ(outNrm.size(), outXyz.size()) << "法线＝三元组、逐点对齐";
    EXPECT_EQ(outXyz.size() / 3, 3u) << "按下标 0,2,4 抽稀（3 已被滤掉）";
    for (size_t i = 0; i < outXyz.size(); i += 3) {
        EXPECT_NE(outXyz[i], 3.f) << "已删点不上屏";
        EXPECT_FLOAT_EQ(outNrm[i + 2], -1.f);
    }
}

// 空过滤：全部保留、步长 1、输出与输入逐位相同
TEST(FcLiveTsdfPush, NullFilterKeepsAll) {
    std::vector<float> xyz = {1,0,0,  2,0,0}, nrm = {0,0,-1, 0,0,-1};
    std::vector<float> outXyz, outNrm;
    const auto st = fc::composeTsdfPush(xyz, nrm, nullptr, 4000000, outXyz, outNrm);
    EXPECT_EQ(st.keptBeforeStride, 2u);
    EXPECT_EQ(st.stride, 1u);
    EXPECT_EQ(outXyz, xyz);
    EXPECT_EQ(outNrm, nrm);
}

// 空的已删位置集等同不过滤（索引为空时 isDeleted 恒 false）
TEST(FcLiveTsdfPush, EmptyDeletedIndexKeepsAll) {
    std::vector<float> xyz = {1,0,0,  2,0,0}, nrm = {0,0,-1, 0,0,-1};
    auto deleted = fc::FcDeletedPositions::build({}, 0.5f);
    std::vector<float> outXyz, outNrm;
    const auto st = fc::composeTsdfPush(xyz, nrm, deleted.get(), 4000000, outXyz, outNrm);
    EXPECT_EQ(st.keptBeforeStride, 2u);
    EXPECT_EQ(outXyz, xyz);
}

// 法线与点数不齐时按较小者取（不越界）
TEST(FcLiveTsdfPush, MismatchedNormalsUseMinCount) {
    std::vector<float> xyz = {1,0,0,  2,0,0,  3,0,0}, nrm = {0,0,-1, 0,0,-1};   // 法线只有 2 组
    std::vector<float> outXyz, outNrm;
    const auto st = fc::composeTsdfPush(xyz, nrm, nullptr, 4000000, outXyz, outNrm);
    EXPECT_EQ(st.keptBeforeStride, 2u);
    EXPECT_EQ(outXyz.size(), 6u);
}

// 提取节流判定（261222：点云层隐藏时的「只计数」与全量快照共用同一口径）：
// 从未提取过 → 立即到期；未满间隔 → 不到期；满间隔 → 到期
TEST(FcLiveTsdfPush, ExtractThrottleDue) {
    const auto t0 = std::chrono::steady_clock::now();
    EXPECT_TRUE(fc::tsdfExtractDue(t0, std::chrono::steady_clock::time_point{}, 200)) << "首次立即到期";
    EXPECT_FALSE(fc::tsdfExtractDue(t0 + std::chrono::milliseconds(199), t0, 200)) << "未满间隔不到期";
    EXPECT_TRUE(fc::tsdfExtractDue(t0 + std::chrono::milliseconds(200), t0, 200)) << "满间隔到期";
    EXPECT_TRUE(fc::tsdfExtractDue(t0 + std::chrono::milliseconds(1000), t0, 200));
}
