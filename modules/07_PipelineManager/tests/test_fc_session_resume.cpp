// ============================================================================
// test_fc_session_resume.cpp — 会话内续采（fc_session_resume.h 纯逻辑，261206）
// 覆盖：配置读取（缺省关／解析／坏类型按缺省）／观测帧号会话内唯一（采集重启后设备
//       帧号从头重复）／已删位置索引（容差内判已删、跨格界查邻格、空集、非有限坐标不入）
//       ／全量推送 UI 抽稀步长（按滤掉已删点之后的点数算）
// 无 CUDA／无设备：纯逻辑 gtest（每文件一 exe，仿本目录其它测试）
// ============================================================================
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>

#include "pipelines/scan/fivechain/fc_session_resume.h"

namespace fc = Scanner::pipeline::fc;

// ============================================================================
// 配置：config session_resume.keepChainAlive——缺省关＝原行为（M 停采即停链）
// ============================================================================

// 1：缺省关；节存在且 keepChainAlive=true 才开；节缺失／不是对象／键类型不对一律按缺省
TEST(FcSessionResume, ConfigDefaultsOffAndParses) {
    const auto d = fc::fcSessionResumeOf(nlohmann::json::object());
    EXPECT_FALSE(d.keepChainAlive);
    EXPECT_TRUE(fc::fcSessionResumeOf(nlohmann::json{
        {"session_resume", {{"keepChainAlive", true}}}}).keepChainAlive);
    EXPECT_FALSE(fc::fcSessionResumeOf(nlohmann::json{
        {"session_resume", {{"keepChainAlive", false}}}}).keepChainAlive);
    EXPECT_FALSE(fc::fcSessionResumeOf(nlohmann::json{{"session_resume", 3}}).keepChainAlive);
    EXPECT_FALSE(fc::fcSessionResumeOf(nlohmann::json{
        {"session_resume", {{"keepChainAlive", "yes"}}}}).keepChainAlive);
}

// ============================================================================
// 观测帧号：会话内唯一且单调。设备帧号重启采集后从头重复（真机趟 3：3283 帧只有 2383
// 个不重复号）——帧号回退时把基数抬到「上一段最大帧号＋1」
// ============================================================================

// 2：没有重启的会话里与设备帧号逐个相同（含设备端跳号）
TEST(FcSessionFrameIds, UnchangedWithoutRestart) {
    fc::FcSessionFrameIds ids;
    for (const uint64_t d : {0u, 1u, 2u, 5u, 6u, 100u})
        EXPECT_EQ(ids.of(d), d) << "设备帧号 " << d;
    EXPECT_EQ(ids.restarts(), 0u);
}

// 3：采集重启后设备帧号从头重复——抬基数续号，全程唯一且单调；多次重启同样；
//    同一号重发（不大于上一号）也按重启处理，不出重复
TEST(FcSessionFrameIds, RestartKeepsIdsUniqueAndMonotonic) {
    fc::FcSessionFrameIds ids;
    for (uint64_t d = 0; d < 10; ++d) ids.of(d);            // 0..9
    EXPECT_EQ(ids.of(0u), 10u) << "重启第一帧接在上一段之后";
    EXPECT_EQ(ids.of(1u), 11u);
    EXPECT_EQ(ids.of(1u), 13u) << "同号重发：抬基数，不与上一号重复";
    EXPECT_EQ(ids.of(0u), 14u) << "再一次重启";
    EXPECT_EQ(ids.of(2u), 16u);
    EXPECT_EQ(ids.restarts(), 3u);

    fc::FcSessionFrameIds ids2;
    std::vector<uint64_t> got;
    for (int run = 0; run < 4; ++run)
        for (uint64_t d = 0; d < 7; ++d) got.push_back(ids2.of(d));
    EXPECT_EQ(ids2.restarts(), 3u);
    ASSERT_EQ(got.size(), 28u);
    EXPECT_TRUE(std::is_sorted(got.begin(), got.end())) << "全程单调";
    EXPECT_EQ(std::adjacent_find(got.begin(), got.end()), got.end()) << "全程无重复";
}

// ============================================================================
// 已删位置索引：实时推送的显示侧过滤（仓库侧另有同款过滤）。查询点与任一已删位置距离
// ≤ 容差即判已删；1mm 格哈希，贴格界时查邻格
// ============================================================================

// 4：空集不删任何点；容差内判已删、容差外保留；非有限的已删位置不入
TEST(FcDeletedPositions, ToleranceAndEmpty) {
    const auto none = fc::FcDeletedPositions::build({}, 0.5f);
    ASSERT_NE(none, nullptr);
    EXPECT_TRUE(none->empty());
    EXPECT_FALSE(none->isDeleted(1.f, 2.f, 3.f));

    const auto ex = fc::FcDeletedPositions::build(
        {cv::Point3f(10.f, 20.f, 30.f), cv::Point3f(std::nanf(""), 0.f, 0.f)}, 0.5f);
    ASSERT_NE(ex, nullptr);
    EXPECT_FALSE(ex->empty());
    EXPECT_EQ(ex->size(), 1u) << "非有限的已删位置不入";
    EXPECT_FLOAT_EQ(ex->tolMm(), 0.5f);
    EXPECT_TRUE(ex->isDeleted(10.f, 20.f, 30.f)) << "原位置（全量推送原样重发）";
    EXPECT_TRUE(ex->isDeleted(10.3f, 20.f, 30.f)) << "0.3mm 内";
    EXPECT_TRUE(ex->isDeleted(10.5f, 20.f, 30.f)) << "恰 0.5mm";
    EXPECT_TRUE(ex->isDeleted(10.25f, 20.25f, 30.25f)) << "三轴各 0.25（0.43mm）";
    EXPECT_FALSE(ex->isDeleted(10.3f, 20.3f, 30.3f)) << "0.52mm 超出容差";
    EXPECT_FALSE(ex->isDeleted(10.51f, 20.f, 30.f)) << "0.51mm 超出容差";
    EXPECT_FALSE(ex->isDeleted(10.f, 20.f, 31.f)) << "1mm 外";
    EXPECT_FALSE(ex->isDeleted(-100.f, 0.f, 0.f));
}

// 5：贴格界——格界另一侧容差内的点也判已删（与仓库 27 邻域同口径）；负坐标同样
TEST(FcDeletedPositions, NearCellBoundaryChecksNeighbors) {
    const auto ex = fc::FcDeletedPositions::build({cv::Point3f(10.f, 10.f, 10.f)}, 0.5f);
    ASSERT_NE(ex, nullptr);
    EXPECT_TRUE(ex->isDeleted(9.8f, 10.f, 10.f)) << "格界另一侧 0.2mm";
    EXPECT_TRUE(ex->isDeleted(9.8f, 9.8f, 9.8f)) << "三个邻格交角 0.35mm";
    EXPECT_FALSE(ex->isDeleted(9.4f, 10.f, 10.f)) << "0.6mm 超出容差";
    EXPECT_FALSE(ex->isDeleted(11.2f, 10.f, 10.f)) << "另一方向 1.2mm";

    const auto ex2 = fc::FcDeletedPositions::build({cv::Point3f(-10.f, -10.f, -10.f)}, 0.5f);
    ASSERT_NE(ex2, nullptr);
    EXPECT_TRUE(ex2->isDeleted(-9.8f, -10.f, -10.f)) << "负坐标格界";
    EXPECT_FALSE(ex2->isDeleted(-9.3f, -10.f, -10.f));
}

// ============================================================================
// 全量推送的 UI 抽稀步长（261211）。步长按「滤掉已删点之后要上屏的点数」算——按滤除
// 前的融合云总数算，会把没删的点也隔一藏一：暂停期间已删的点还在融合算子里（续采定案
// 时才移除）。真机 261211 20:25 趟：融合云 2,447,111 含已删 1,141,810，UI 只收到
// 652,570＝未删 1,305,301 的一半；关会话后重载全额，藏着的一半冒出来＝「全局优化后
// 又有噪点」（当时看到并删掉的只是一半）
// ============================================================================

// 6：可见点数不超上限＝不抽稀（哪怕滤除前的总数超上限）；超了按步长抽稀；上限非正＝不抽稀
TEST(FcUiPushStride, CountsVisiblePointsNotPreFilterTotal) {
    constexpr size_t kCap = 2000000;
    EXPECT_EQ(fc::fcUiPushStride(2447111 - 1141810, kCap), 1u) << "真机趟：可见 130.5 万 ≤ 200 万";
    EXPECT_EQ(fc::fcUiPushStride(2447111, kCap), 2u) << "没有删除时：总数超限照旧隔一抽一";
    EXPECT_EQ(fc::fcUiPushStride(kCap, kCap), 1u);
    EXPECT_EQ(fc::fcUiPushStride(kCap + 1, kCap), 2u);
    EXPECT_EQ(fc::fcUiPushStride(2 * kCap + 1, kCap), 3u);
    EXPECT_EQ(fc::fcUiPushStride(0, kCap), 1u);
    EXPECT_EQ(fc::fcUiPushStride(5000000, 0), 1u) << "上限非正＝不抽稀";
}
