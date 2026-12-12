// ============================================================================
// test_lasso_region_delete.cpp — 圈选按区域补删未上屏点：隐藏点批次账本（纯逻辑）
// 无 Qt／无 OpenCV／无 OSG；可单测。
//
// 261206 人工选 A：三维视图显示减负会把超过 displayMaxPoints 的点隔一隐藏（真机趟 3：
// 融合云 161.7 万只显示一半），圈选删不到被藏起来的点；关闭会话后视图全额重载，这些点
// 冒出来＝「删除的点又回来」。做法：圈选时把圈内全量点（含未上屏）按「动作号」成批
// 登记，随视图撤销历史一起交仓库真删；撤销某次圈选时同批隐藏点一起恢复。
// ============================================================================
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "LassoRegionDelete.h"

namespace lr = Scanner::app::lasso_region;

// 登记：按下标从全量点里拷出位置；越界下标忽略；空下标不登记
TEST(LassoRegionDelete, RegisterCopiesPositionsByIndex) {
    const std::vector<float> full = {1.f, 2.f, 3.f,  10.f, 20.f, 30.f,  100.f, 200.f, 300.f};
    std::vector<lr::HiddenBatch> batches;
    lr::registerBatch(batches, 7u, full, {2, 0, 99});
    ASSERT_EQ(batches.size(), 1u);
    EXPECT_EQ(batches[0].actionSeq, 7u);
    EXPECT_EQ(batches[0].positions, (std::vector<float>{100.f, 200.f, 300.f, 1.f, 2.f, 3.f}))
        << "越界下标 99 忽略";
    lr::registerBatch(batches, 8u, full, {});
    EXPECT_EQ(batches.size(), 1u) << "圈内无全量点（空下标）不登记";
}

// 撤销收敛：动作号已不在撤销账本里的批次整批作废；保留的保持原序；返回作废数
TEST(LassoRegionDelete, PruneDropsBatchesOfUndoneActions) {
    std::vector<lr::HiddenBatch> batches;
    lr::registerBatch(batches, 1u, {0.f, 0.f, 0.f,  1.f, 1.f, 1.f}, {0, 1});
    lr::registerBatch(batches, 2u, {0.f, 0.f, 0.f,  2.f, 2.f, 2.f}, {1});
    lr::registerBatch(batches, 3u, {3.f, 3.f, 3.f}, {0});
    ASSERT_EQ(batches.size(), 3u);
    EXPECT_EQ(lr::pruneBatches(batches, {1, 3}), 1u) << "动作 2 被撤销";
    ASSERT_EQ(batches.size(), 2u);
    EXPECT_EQ(batches[0].actionSeq, 1u);
    EXPECT_EQ(batches[1].actionSeq, 3u);
    EXPECT_EQ(lr::pruneBatches(batches, {}), 2u) << "撤销账本清空（关闭会话）＝全部作废";
    EXPECT_TRUE(batches.empty());
    EXPECT_EQ(lr::pruneBatches(batches, {5}), 0u);
}

// 交仓库的已删位置集＝视图已删位置 ∪ 仍有效的批次位置（顺序：视图在前、批次按登记序）
TEST(LassoRegionDelete, UnionViewAndAliveBatches) {
    std::vector<lr::HiddenBatch> batches;
    lr::registerBatch(batches, 1u, {7.f, 7.f, 7.f}, {0});
    lr::registerBatch(batches, 2u, {8.f, 8.f, 8.f}, {0});
    lr::pruneBatches(batches, {2});
    const std::vector<float> view = {1.f, 1.f, 1.f,  2.f, 2.f, 2.f};
    const auto u = lr::unionDeletedPositions(view, batches);
    EXPECT_EQ(u, (std::vector<float>{1.f, 1.f, 1.f, 2.f, 2.f, 2.f, 8.f, 8.f, 8.f}));
    EXPECT_EQ(lr::unionDeletedPositions({}, batches), (std::vector<float>{8.f, 8.f, 8.f}))
        << "视图撤销历史为空（隐藏点先于显示点登记的瞬间）也成立";
    EXPECT_TRUE(lr::unionDeletedPositions(view, {}).empty() == false);
    EXPECT_TRUE(lr::unionDeletedPositions({}, {}).empty());
}

// 位置个数工具：交错 3n → 点数
TEST(LassoRegionDelete, PointCount) {
    EXPECT_EQ(lr::pointCount({}), 0u);
    EXPECT_EQ(lr::pointCount({1.f, 2.f, 3.f, 4.f, 5.f, 6.f}), 2u);
}

// 261212 直接位置批次（纯三角面编辑期隐藏三角面顶点同步入账，撤销同批作废）
TEST(LassoRegionDelete, RegisterPositionBatchAndUndoPrune) {
    std::vector<lr::HiddenBatch> batches;
    lr::registerPositionBatch(batches, 10u, {});
    EXPECT_TRUE(batches.empty());
    lr::registerPositionBatch(batches, 10u, {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 99.f});  // 尾零头裁齐
    ASSERT_EQ(batches.size(), 1u);
    EXPECT_EQ(batches[0].actionSeq, 10u);
    EXPECT_EQ(batches[0].positions.size(), 6u);
    const auto u = lr::unionDeletedPositions({}, batches);
    EXPECT_EQ(u, (std::vector<float>{1.f, 2.f, 3.f, 4.f, 5.f, 6.f}));
    EXPECT_EQ(lr::pruneBatches(batches, {}), 1u);
    EXPECT_TRUE(batches.empty());
}
