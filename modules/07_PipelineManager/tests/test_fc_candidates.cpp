// ============================================================================
// test_fc_candidates.cpp — 标志点地图准入（fc_map_admission.h 纯函数）
// 261205 晚：自 FiveChainAdapter.cpp 原样抽出的判定逻辑，行为固化用例（重构不得改变行为；
// 另以 399 帧回放对拍 0 行不同为准）。覆盖：身份判定四分支／帧间跟踪路径新点候选确认
//（首见只当候选、二次一致才发号、转正后条目留池）／重定位路径首见即发号（不看不动池）／
// 候选半径外不累计／拿不准带不计候选／并入不动池／阈值参数／池超员清理（含已知问题固化）
// 无 CUDA／无设备：纯逻辑 gtest（每文件一 exe，仿本目录其它测试）
// ============================================================================
#include <gtest/gtest.h>

#include <vector>

#include <opencv2/core.hpp>

#include "pipelines/scan/fivechain/fc_map_admission.h"

namespace fc = Scanner::pipeline::fc;
using fc::FcAdmit;
using fc::FcAdmitResult;
using fc::FcCandidate;

namespace {

const cv::Vec3d kN(0.0, 0.0, -1.0);
constexpr double kMerge = 10.0;

// 261205 19:31 真机趟全局优化终版的 20 个真标志点（世界系 mm，artifacts/scan_markers_gba.art）
// ——工件实测布局；最近的两个真点相距 43.6mm
const cv::Point3d kReal20[] = {
    {-4.56, 72.67, 489.01},      // gid 0
    {-78.63, -187.21, 525.03},   // gid 1
    {-60.83, 22.54, 514.63},     // gid 2
    {83.62, 88.39, 446.84},      // gid 3
    {150.99, 69.79, 408.41},     // gid 4
    {115.55, -162.63, 442.33},   // gid 5
    {56.96, 32.19, 470.44},      // gid 6
    {-131.13, 43.36, 507.91},    // gid 7
    {-170.94, -193.38, 517.60},  // gid 8
    {-156.88, -19.13, 522.33},   // gid 9
    {-193.81, -116.17, 527.88},  // gid 10
    {55.00, -198.86, 481.88},    // gid 11
    {-214.56, -36.03, 518.36},   // gid 12
    {107.49, -42.35, 446.43},    // gid 13
    {-14.87, -253.66, 500.75},   // gid 14
    {19.87, -283.71, 495.25},    // gid 15
    {92.97, -267.32, 451.25},    // gid 16
    {100.44, -307.43, 466.64},   // gid 17
    {44.35, -323.92, 487.89},    // gid 18
    {156.97, -283.79, 444.12},   // gid 19
};
// 该趟被误发号的点（gid 20）：全程只被观测 1 帧，离最近的真点 gid5 49.4mm
const cv::Point3d kFieldFalse(153.12, -145.53, 469.50);
// 一个离所有真点都远的位置（≥46mm），当「新出现的真标志点」
const cv::Point3d kNewFar(150.0, -60.0, 450.0);

std::vector<cv::Point3d> realMap() {
    return {std::begin(kReal20), std::end(kReal20)};
}

} // namespace

// ---------------------------------------------------------------------------
// 身份判定（只看位置）——自 FiveChainAdapter.cpp 原样迁入，行为逐分支钉住
// ---------------------------------------------------------------------------

TEST(FcMapAdmission, IdentityEmptyMapIsNew) {
    double d1 = -1, d2 = -1;
    EXPECT_EQ(fc::fcMapIdentity({}, cv::Point3d(1, 2, 300), kMerge, d1, d2), -1);
}

TEST(FcMapAdmission, IdentityFarFromAllIsNew) {
    double d1 = -1, d2 = -1;
    EXPECT_EQ(fc::fcMapIdentity({cv::Point3d(0, 0, 500)}, cv::Point3d(25, 0, 500), kMerge, d1, d2), -1);
    EXPECT_DOUBLE_EQ(d1, 25.0);
}

TEST(FcMapAdmission, IdentityNearAndClearlyNearestMerges) {
    const std::vector<cv::Point3d> map{{0, 0, 500}, {30, 0, 500}};
    double d1 = -1, d2 = -1;
    EXPECT_EQ(fc::fcMapIdentity(map, cv::Point3d(5, 0, 500), kMerge, d1, d2), 0);
    EXPECT_DOUBLE_EQ(d1, 5.0);
    EXPECT_DOUBLE_EQ(d2, 25.0);
}

TEST(FcMapAdmission, IdentityAmbiguousBandOrTwoEquidistant) {
    const std::vector<cv::Point3d> map{{0, 0, 500}, {30, 0, 500}};
    double d1 = -1, d2 = -1;
    EXPECT_EQ(fc::fcMapIdentity(map, cv::Point3d(15, 0, 500), kMerge, d1, d2), -2);   // 两门之间＋等距
    EXPECT_EQ(fc::fcMapIdentity({cv::Point3d(0, 0, 500)}, cv::Point3d(19.9, 0, 500), kMerge, d1, d2), -2);
    EXPECT_EQ(fc::fcMapIdentity({cv::Point3d(0, 0, 500)}, cv::Point3d(20.0, 0, 500), kMerge, d1, d2), -1);
}

// ---------------------------------------------------------------------------
// 帧间跟踪路径：新点候选确认（promoteN≥2）
// ---------------------------------------------------------------------------

// 首次看到离所有地图点都远的检出：只当候选，不发号
TEST(FcMapAdmission, FirstSightingBecomesCandidate) {
    const auto map = realMap();
    std::vector<FcCandidate> pool;
    const FcAdmitResult r = fc::fcAdmitObservation(map, kNewFar, kN, pool, kMerge, 2, 100);
    EXPECT_EQ(r.action, FcAdmit::Candidate);
    EXPECT_EQ(r.count, 1);
    ASSERT_EQ(pool.size(), 1u);
    EXPECT_DOUBLE_EQ(cv::norm(pool[0].position - kNewFar), 0.0);
    EXPECT_EQ(pool[0].count, 1);
    EXPECT_EQ(pool[0].firstFrame, 100);
}

// 第二次在候选半径内看到：发新号。原有行为：转正后条目留在池里（count=2）
TEST(FcMapAdmission, SecondConsistentSightingMints) {
    const auto map = realMap();
    std::vector<FcCandidate> pool;
    ASSERT_EQ(fc::fcAdmitObservation(map, kNewFar, kN, pool, kMerge, 2, 100).action, FcAdmit::Candidate);
    const FcAdmitResult r = fc::fcAdmitObservation(map, kNewFar + cv::Point3d(1.0, -0.5, 0.5), kN, pool,
                                                   kMerge, 2, 101);
    EXPECT_EQ(r.action, FcAdmit::Mint);
    EXPECT_EQ(r.count, 2);
    EXPECT_EQ(r.firstFrame, 100);
    ASSERT_EQ(pool.size(), 1u) << "原有行为：转正后的条目不清出池";
    EXPECT_EQ(pool[0].count, 2);
}

// —— 261205 真机趟：帧间跟踪路径的真点（gid=5）首帧地图 4 点 → 第 47 帧首见、第 48 帧再见到转正 ——
TEST(FcMapAdmission, FieldRealMarkerStillMintsOnSecondSighting) {
    std::vector<cv::Point3d> map(std::begin(kReal20), std::begin(kReal20) + 4);
    std::vector<FcCandidate> pool;
    const cv::Point3d p = kReal20[5];
    EXPECT_EQ(fc::fcAdmitObservation(map, p, kN, pool, kMerge, 2, 47).action, FcAdmit::Candidate);
    const FcAdmitResult r = fc::fcAdmitObservation(map, p + cv::Point3d(0.8, 0.3, -0.4), kN, pool,
                                                   kMerge, 2, 48);
    EXPECT_EQ(r.action, FcAdmit::Mint);
}

// 两次观测相差超过候选半径（2mm）：不算同一个候选，各自只有 1 次——不发号
TEST(FcMapAdmission, SightingsBeyondCandidateRadiusDoNotAccumulate) {
    const auto map = realMap();
    std::vector<FcCandidate> pool;
    for (int k = 0; k < 3; ++k) {
        const FcAdmitResult r = fc::fcAdmitObservation(map, kNewFar + cv::Point3d(2.5 * k, 0, 0), kN, pool,
                                                       kMerge, 2, 100 + k);
        EXPECT_EQ(r.action, FcAdmit::Candidate) << "k=" << k;
        EXPECT_EQ(r.count, 1) << "k=" << k;
    }
    EXPECT_EQ(pool.size(), 3u);
}

// 拿不准带（10~20mm）的观测：不入图、不计候选——反复出现也不会「攒够次数」发号
TEST(FcMapAdmission, AmbiguousBandNeverBecomesCandidate) {
    const std::vector<cv::Point3d> map{{0, 0, 500}};
    std::vector<FcCandidate> pool;
    for (long long f = 0; f < 10; ++f)
        EXPECT_EQ(fc::fcAdmitObservation(map, cv::Point3d(15, 0, 500), kN, pool, kMerge, 2, f).action,
                  FcAdmit::Ambiguous);
    EXPECT_TRUE(pool.empty());
}

// 靠近已有地图点：并入，不动候选池（原有行为：同位置的候选也不清出）
TEST(FcMapAdmission, NearExistingMergesWithoutTouchingPool) {
    std::vector<cv::Point3d> map{{0, 0, 500}, {200, 0, 500}};
    std::vector<FcCandidate> pool;
    const cv::Point3d p(100, 0, 500);
    ASSERT_EQ(fc::fcAdmitObservation(map, p, kN, pool, kMerge, 2, 1).action, FcAdmit::Candidate);
    map.push_back(p + cv::Point3d(0, 6, 0));      // 别处发号，新地图点离候选 6mm
    const FcAdmitResult r = fc::fcAdmitObservation(map, p, kN, pool, kMerge, 2, 2);
    EXPECT_EQ(r.action, FcAdmit::MergeExisting);
    EXPECT_EQ(r.mapIndex, 2);
    EXPECT_EQ(pool.size(), 1u) << "原有行为：并入既有点时不清候选";
}

// 阈值参数：3 次才转正；环境变量口径（缺省 2、最小 2）
TEST(FcMapAdmission, HigherThresholdNeedsMoreSightings) {
    const auto map = realMap();
    std::vector<FcCandidate> pool;
    EXPECT_EQ(fc::fcAdmitObservation(map, kNewFar, kN, pool, kMerge, 3, 1).action, FcAdmit::Candidate);
    EXPECT_EQ(fc::fcAdmitObservation(map, kNewFar, kN, pool, kMerge, 3, 2).action, FcAdmit::Candidate);
    const FcAdmitResult r = fc::fcAdmitObservation(map, kNewFar, kN, pool, kMerge, 3, 3);
    EXPECT_EQ(r.action, FcAdmit::Mint);
    EXPECT_EQ(r.count, 3);
    EXPECT_GE(fc::fcPromoteThreshold(), 2);
    EXPECT_LT(fc::fcPromoteThreshold(), 100);
}

// ---------------------------------------------------------------------------
// 重定位路径：首见即发号（promoteN=1）——不看、不动候选池
// ---------------------------------------------------------------------------

TEST(FcMapAdmission, ImmediatePolicyMintsOnFirstSighting) {
    const auto map = realMap();
    std::vector<FcCandidate> pool;
    const FcAdmitResult r = fc::fcAdmitObservation(map, kNewFar, kN, pool, kMerge, 1, 5616);
    EXPECT_EQ(r.action, FcAdmit::Mint);
    EXPECT_EQ(r.count, 1);
    EXPECT_EQ(r.firstFrame, 5616);
    EXPECT_TRUE(pool.empty());
}

// —— 261205 真机趟的误匹配点（只被观测 1 帧）在实时链里仍会被重定位路径首见即发号——
//    这是现有实时行为（发号即时、不设候选）；它不进终版靠的是全局优化输入门
//    （见 test_scan_obsaccum.cpp MinObsGateDropsFieldFalseMarker）。本用例把这条边界钉住。
TEST(FcMapAdmission, FieldFalseMarkerIsMintedLiveButOnlyOnce) {
    const auto map = realMap();
    std::vector<FcCandidate> pool;
    double d1 = 0, d2 = 0;
    EXPECT_EQ(fc::fcMapIdentity(map, kFieldFalse, kMerge, d1, d2), -1);
    EXPECT_NEAR(d1, 49.4, 0.2);
    const FcAdmitResult r = fc::fcAdmitObservation(map, kFieldFalse, kN, pool, kMerge, 1, 5616);
    EXPECT_EQ(r.action, FcAdmit::Mint) << "实时链：首见即发号（原有行为）";
    EXPECT_TRUE(pool.empty());
    // 池里已有同位置的候选（帧间跟踪路径先看到过一次）也不动
    std::vector<FcCandidate> pool2;
    ASSERT_EQ(fc::fcAdmitObservation(map, kFieldFalse, kN, pool2, kMerge, 2, 5615).action, FcAdmit::Candidate);
    EXPECT_EQ(fc::fcAdmitObservation(map, kFieldFalse, kN, pool2, kMerge, 1, 5616).action, FcAdmit::Mint);
    EXPECT_EQ(pool2.size(), 1u);
}

// ---------------------------------------------------------------------------
// 候选池超员清理
// ---------------------------------------------------------------------------

TEST(FcMapAdmission, PoolOverCapacityDropsSingleSightings) {
    const auto map = realMap();
    std::vector<FcCandidate> pool;
    for (int k = 0; k < 4; ++k)
        fc::fcAdmitObservation(map, cv::Point3d(150.0, -60.0 - 5.0 * k, 450.0), kN, pool, kMerge, 2, 100);
    ASSERT_EQ(pool.size(), 4u);
    fc::fcExpireCandidates(pool);
    EXPECT_EQ(pool.size(), 4u) << "不超过 4 条不清";
    fc::fcAdmitObservation(map, cv::Point3d(150.0, -85.0, 450.0), kN, pool, kMerge, 2, 101);
    ASSERT_EQ(pool.size(), 5u);
    fc::fcExpireCandidates(pool);
    EXPECT_TRUE(pool.empty());
}

// 已知问题固化（只报告未改，见 fc_map_admission.h 文件头）：转正条目常驻池里；常驻条目够多时，
// 新候选在当次清理里就被清掉——帧间跟踪路径的新点此后实际无法再攒够次数
TEST(FcMapAdmission, CleanupKeepsPromotedEntriesAndMayDropFreshCandidate) {
    const auto map = realMap();
    std::vector<FcCandidate> pool;
    fc::fcAdmitObservation(map, kNewFar, kN, pool, kMerge, 2, 1);
    ASSERT_EQ(fc::fcAdmitObservation(map, kNewFar, kN, pool, kMerge, 2, 2).action, FcAdmit::Mint);
    for (int k = 0; k < 3; ++k)
        fc::fcAdmitObservation(map, cv::Point3d(150.0, -60.0 - 5.0 * (k + 1), 450.0), kN, pool, kMerge, 2, 10 + k);
    ASSERT_EQ(pool.size(), 4u);
    // 第 5 条＝新候选（只见过 1 次）→ 超员清理：只见过 1 次的全清，转正条目保留
    fc::fcAdmitObservation(map, cv::Point3d(150.0, -80.0, 450.0), kN, pool, kMerge, 2, 20);
    ASSERT_EQ(pool.size(), 5u);
    fc::fcExpireCandidates(pool);
    ASSERT_EQ(pool.size(), 1u);
    EXPECT_EQ(pool[0].count, 2) << "转正条目常驻（已知问题）";
}
