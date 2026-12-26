// ============================================================================
// test_laser_cloud_tsdf_cuda.cpp — 数据 TSDF 算子单测（二期步骤 2）
// 设计：docs/plans/2026-12-20-点云融合切换TSDF-二期-design.md §6
// 计划：docs/plans/2026-12-21-点云融合切换TSDF-二期步骤2-plan.md
// CUDA 不可用时整文件不编译（WITH_CUDA_TESTS＝BUILD_CUDA 的 0/1 值，故用 #if 判值）。
// ============================================================================
#include "laser_cloud_tsdf_cuda.h"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>
#include <opencv2/core/cuda.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#if WITH_CUDA_TESTS
namespace {
using namespace calib;

// 平面放 z=300.3（相机在原点、朝 +z 看）：角点层 300（相机侧，w=−0.3）／301（w=+0.7）都有非零距离，
// 零交叉点落在层间——用例 5 据此校验法线符号：朝外＝朝相机＝−z＝w 减小方向
constexpr float kPlaneZ = 300.3f;

LaserCloudTsdfCUDAParams smallParams(float grid = 1.0f) {
    LaserCloudTsdfCUDAParams p;
    p.voxelSize = grid;
    p.slotCount = 1u << 16;            // 65,536 槽，测试用小表
    p.minHitFrames = 1;
    p.maxSurfacePoints = 1u << 20;
    return p;
}
// 相机系平面网格（x,y∈[-6,6]，间距 step），位姿＝单位 → 世界系＝相机系
std::vector<cv::Point3f> planePts(double step) {
    std::vector<cv::Point3f> pts;
    for (double y = -6.0; y <= 6.0; y += step)
        for (double x = -6.0; x <= 6.0; x += step)
            pts.emplace_back(static_cast<float>(x), static_cast<float>(y), kPlaneZ);
    return pts;
}
// 大平面：x,y∈[0,40)，间距 1（降档/表满用例）
std::vector<cv::Point3f> bigPlanePts() {
    std::vector<cv::Point3f> pts;
    for (int y = 0; y < 40; ++y)
        for (int x = 0; x < 40; ++x)
            pts.emplace_back(static_cast<float>(x), static_cast<float>(y), kPlaneZ);
    return pts;
}
cv::cuda::GpuMat toGpu(const std::vector<cv::Point3f>& pts) {
    cv::Mat h(1, static_cast<int>(pts.size()), CV_32FC3, const_cast<cv::Point3f*>(pts.data()));
    return cv::cuda::GpuMat(h);
}
LaserCloudTsdfCudaResult feed(LaserCloudTsdfCuda& op, const std::vector<cv::Point3f>& pts,
                              const cv::Vec3d& t = cv::Vec3d(0, 0, 0)) {
    cv::cuda::Stream s;
    auto r = op.ExecuteDeferred(toGpu(pts), cv::Matx33d::eye(), t, s);
    EXPECT_TRUE(r.success) << r.message;
    auto f = op.Finish();
    EXPECT_TRUE(f.success) << f.message;
    return f;
}
} // namespace

// ============================================================
// Task 1：积分
// ============================================================

// 1) 单帧积分：占槽 >0 且 ≤ 点数×8；同批点第二遍不新增槽（全部命中已有角点）
TEST(LaserCloudTsdfCuda, IntegrateCountsSlots) {
    LaserCloudTsdfCuda op(smallParams());
    const auto pts = planePts(1.0);
    feed(op, pts);
    const size_t n = op.GetSlotCountInUse();
    EXPECT_GT(n, 0u);
    EXPECT_LE(n, pts.size() * 8);
    EXPECT_EQ(n, 14u * 14u * 2u) << "整数格点上的平面：每点写所在格的两个角（dx=0 权重 1、dx=1 权重 0.05）→ 角点 x,y∈{-6..7}、z∈{300,301}";
    feed(op, pts);
    EXPECT_EQ(op.GetSlotCountInUse(), n) << "同一批点第二遍：槽全部命中已有角点";
}

// 2) Finish 无在飞帧 → 失败且消息非空；空输入 Deferred 失败
TEST(LaserCloudTsdfCuda, FinishWithoutPendingFails) {
    LaserCloudTsdfCuda op(smallParams());
    auto f = op.Finish();
    EXPECT_FALSE(f.success);
    EXPECT_FALSE(f.message.empty());
    cv::cuda::Stream s;
    cv::cuda::GpuMat empty;
    auto r = op.ExecuteDeferred(empty, cv::Matx33d::eye(), cv::Vec3d(0, 0, 0), s);
    EXPECT_FALSE(r.success);
}

// 3) 位姿生效：同一点云平移 (100.5,0,0) 再喂 → 槽数约翻倍（世界坐标不同的角点）
TEST(LaserCloudTsdfCuda, PoseMovesPoints) {
    LaserCloudTsdfCuda op(smallParams());
    const auto pts = planePts(2.0);
    feed(op, pts);
    const size_t n1 = op.GetSlotCountInUse();
    feed(op, pts, cv::Vec3d(100.5, 0, 0));
    EXPECT_GT(op.GetSlotCountInUse(), n1 * 1.5);
}

// 4) 参数校验与 JSON 往返
TEST(LaserCloudTsdfCuda, ParamsValidateAndJson) {
    LaserCloudTsdfCUDAParams p;
    auto q = LaserCloudTsdfCUDAParams::fromJson(p.toJson());
    EXPECT_FLOAT_EQ(q.voxelSize, p.voxelSize);
    EXPECT_EQ(q.slotCount, p.slotCount);
    EXPECT_DOUBLE_EQ(q.regridLoad, p.regridLoad);
    EXPECT_FLOAT_EQ(q.maxVoxelSize, p.maxVoxelSize);
    p.voxelSize = 0.f;
    EXPECT_THROW(p.validate(), std::invalid_argument);
    p = LaserCloudTsdfCUDAParams{}; p.slotCount = 1000;   // 非 2 的幂
    EXPECT_THROW(p.validate(), std::invalid_argument);
    p = LaserCloudTsdfCUDAParams{}; p.regridLoad = 1.5;
    EXPECT_THROW(p.validate(), std::invalid_argument);
    p = LaserCloudTsdfCUDAParams{}; p.maxVoxelSize = 0.1f;   // < voxelSize
    EXPECT_THROW(p.validate(), std::invalid_argument);
}

// ============================================================
// Task 2：提取＋下载
// ============================================================

// 5) 平面提取：点落在 z≈300.3（±格长/2），法线≈−z（朝相机）且单位长
TEST(LaserCloudTsdfCuda, ExtractPlanePointsAndNormals) {
    LaserCloudTsdfCuda op(smallParams(1.0f));
    feed(op, planePts(0.5));
    std::vector<float> xyz, nrm;
    auto st = op.extractAndDownload(xyz, &nrm, cv::cuda::Stream());
    ASSERT_TRUE(st.success) << st.message;
    ASSERT_FALSE(xyz.empty());
    ASSERT_EQ(nrm.size(), xyz.size());
    EXPECT_EQ(op.surfacePointCount(), xyz.size() / 3);
    for (size_t i = 0; i < xyz.size(); i += 3) {
        EXPECT_NEAR(xyz[i + 2], kPlaneZ, 0.5f) << "z=" << xyz[i + 2];
        EXPECT_LT(nrm[i + 2], -0.95f) << "法线朝相机（−z）";
        EXPECT_NEAR(std::sqrt(nrm[i] * nrm[i] + nrm[i + 1] * nrm[i + 1] + nrm[i + 2] * nrm[i + 2]), 1.f, 1e-3);
    }
}

// 6) minHitFrames：单帧不出点；同一平面喂 3 帧后出点
TEST(LaserCloudTsdfCuda, MinHitFramesGatesSingleFrame) {
    LaserCloudTsdfCUDAParams p = smallParams(1.0f); p.minHitFrames = 3;
    LaserCloudTsdfCuda op(p);
    feed(op, planePts(1.0));
    std::vector<float> xyz;
    EXPECT_TRUE(op.extractAndDownload(xyz, nullptr, cv::cuda::Stream()).success);
    EXPECT_TRUE(xyz.empty()) << "单帧：hitFrames=1 < 3 不导出";
    feed(op, planePts(1.0)); feed(op, planePts(1.0));
    EXPECT_TRUE(op.extractAndDownload(xyz, nullptr, cv::cuda::Stream()).success);
    EXPECT_FALSE(xyz.empty()) << "三帧后导出";
}

// 7) 帧序无关：分两帧喂（先左半后右半 vs 反序）→ 排序点集容差 1e-2 内相同
TEST(LaserCloudTsdfCuda, FrameOrderIndependent) {
    auto run = [](bool reverse) {
        LaserCloudTsdfCuda op(smallParams(0.5f));
        std::vector<cv::Point3f> a, b;
        for (const auto& q : planePts(1.0)) (q.x < 0.f ? a : b).push_back(q);
        if (reverse) { feed(op, b); feed(op, a); } else { feed(op, a); feed(op, b); }
        std::vector<float> xyz;
        EXPECT_TRUE(op.extractAndDownload(xyz, nullptr, cv::cuda::Stream()).success);
        std::vector<std::array<float, 3>> pts;
        for (size_t i = 0; i < xyz.size(); i += 3) pts.push_back({xyz[i], xyz[i + 1], xyz[i + 2]});
        std::sort(pts.begin(), pts.end());
        return pts;
    };
    const auto p1 = run(false), p2 = run(true);
    ASSERT_EQ(p1.size(), p2.size());
    for (size_t i = 0; i < p1.size(); ++i)
        for (int k = 0; k < 3; ++k) EXPECT_NEAR(p1[i][k], p2[i][k], 1e-2f) << "点 " << i << " 轴 " << k;
}

// ============================================================
// Task 3：区域擦除＋自适应降档
// ============================================================

// 8) 区域擦除：擦掉 x∈[-5.5,-0.5] 的一条带后，提取结果里带内没有点；再喂同位置可重起——且重起后
//    必须重新提取得出带内的点（261226 补强：只数槽数不够——重扫把同键活槽重建在墓碑之后，
//    提取查找必须能越过墓碑，否则擦除过的区域在本会话里永远出不了表面点）
TEST(LaserCloudTsdfCuda, EraseRegionsThenRescan) {
    LaserCloudTsdfCuda op(smallParams(1.0f));
    feed(op, planePts(0.5));
    auto inBandOf = [](const std::vector<float>& xyz) {
        size_t n = 0;
        for (size_t i = 0; i < xyz.size(); i += 3)
            if (xyz[i] > -5.5f && xyz[i] < -0.5f) ++n;
        return n;
    };
    std::vector<float> xyz0;
    ASSERT_TRUE(op.extractAndDownload(xyz0, nullptr, cv::cuda::Stream()).success);
    const size_t band0 = inBandOf(xyz0);
    ASSERT_GT(band0, 0u) << "前提：擦除前带内有表面点";
    // 区域＝带内整片位置（与产线「圈选删除一片表面」同形）：带上每个角点的 ±z 邻层也在擦除范围内——
    // 重扫后新活槽的各个邻角都排在墓碑之后，提取查找必须能越过墓碑才找得到
    //（只擦一列时邻层未擦、零交叉仍可成——261226 首版补强就是这样漏掉变异的）
    std::vector<float> region;
    for (double y = -6.0; y <= 6.0; y += 0.5)
        for (double x = -5.5; x <= -0.5; x += 0.5)
            region.insert(region.end(), {static_cast<float>(x), static_cast<float>(y), kPlaneZ});
    const size_t removed = op.eraseRegions(region, 4.0f, cv::cuda::Stream());
    EXPECT_GT(removed, 0u);
    std::vector<float> xyz;
    ASSERT_TRUE(op.extractAndDownload(xyz, nullptr, cv::cuda::Stream()).success);
    ASSERT_FALSE(xyz.empty());
    for (size_t i = 0; i < xyz.size(); i += 3)
        EXPECT_TRUE(xyz[i] <= -5.5f || xyz[i] >= -0.5f) << "被擦带内不该有点：x=" << xyz[i];
    const size_t before = op.GetSlotCountInUse();
    feed(op, planePts(0.5));
    EXPECT_GT(op.GetSlotCountInUse(), before) << "擦掉的格被重扫后重起";
    // 07 门控用例 PauseResumeKeepsChainAlive 的离线对应：「删除定案→重扫，被删区域长不出来」
    std::vector<float> xyz2;
    ASSERT_TRUE(op.extractAndDownload(xyz2, nullptr, cv::cuda::Stream()).success);
    EXPECT_GE(inBandOf(xyz2), band0 / 2) << "重扫后被擦带内应重新出表面点（擦除前 " << band0 << " 个）";
    EXPECT_GE(xyz2.size(), xyz.size()) << "重扫后表面点不少于擦除后";
}

// 9) 自适应降档：小表＋高负载 → Finish 触发格长×2、占用回落、降档后仍能提取同一平面
TEST(LaserCloudTsdfCuda, AdaptiveRegridDoublesGrid) {
    LaserCloudTsdfCUDAParams p = smallParams(1.0f);
    p.slotCount = 1u << 12; p.regridLoad = 0.3; p.maxVoxelSize = 4.0f;   // 4096 槽，30% 即降档
    LaserCloudTsdfCuda op(p);
    cv::cuda::Stream s;
    auto r = op.ExecuteDeferred(toGpu(bigPlanePts()), cv::Matx33d::eye(), cv::Vec3d(0, 0, 0), s);
    ASSERT_TRUE(r.success) << r.message;
    auto f = op.Finish();
    ASSERT_TRUE(f.success) << f.message;
    EXPECT_TRUE(f.regridHappened) << "占用 " << f.slotCountInUse << " 应超阈值";
    EXPECT_GE(f.voxelSizeAfter, 1.9f);
    EXPECT_LT(op.GetSlotCountInUse(), static_cast<size_t>(p.slotCount * p.regridLoad)) << "降档后占用回落";
    std::vector<float> xyz;
    ASSERT_TRUE(op.extractAndDownload(xyz, nullptr, s).success);
    ASSERT_FALSE(xyz.empty()) << "降档后仍能提取同一平面（合并式降档：贴格点层的平面不丢）";
    for (size_t i = 0; i < xyz.size(); i += 3) EXPECT_NEAR(xyz[i + 2], kPlaneZ, 1.0f);
}

// 10) 到降档上限后表满：不再新建，tableFull 标志置位
TEST(LaserCloudTsdfCuda, TableFullAtMaxGrid) {
    LaserCloudTsdfCUDAParams p = smallParams(1.0f);
    p.slotCount = 1u << 12; p.regridLoad = 0.3; p.maxVoxelSize = 2.0f;
    LaserCloudTsdfCuda op(p);
    for (int k = 0; k < 40; ++k) {                   // 不断平移铺开：远超容量
        const auto f = feed(op, bigPlanePts(), cv::Vec3d(7.3 * k, 0, 0));
        if (k > 30) {
            EXPECT_TRUE(f.tableFull) << "k=" << k << " inUse=" << op.GetSlotCountInUse();
            EXPECT_LE(op.GetSlotCountInUse(), p.slotCount);
        }
    }
    EXPECT_GE(op.GetVoxelSize(), 1.9f);
}

// 11) 只计数提取（261222 真机发现：扫描中点云层隐藏时节流提取被捷径挡住，点数读数冻结在首次快照——
//     补一条只回读计数、不下载点的路径）：计数＝全量提取的点数；擦除后同步减少；Clear 后为 0
TEST(LaserCloudTsdfCuda, ExtractSurfaceCountMatchesFullExtraction) {
    LaserCloudTsdfCuda op(smallParams(1.0f));
    feed(op, planePts(0.5));
    size_t n = 0;
    ASSERT_TRUE(op.extractSurfaceCount(n, cv::cuda::Stream()).success) << "只计数提取";
    std::vector<float> xyz;
    ASSERT_TRUE(op.extractAndDownload(xyz, nullptr, cv::cuda::Stream()).success);
    ASSERT_FALSE(xyz.empty());
    EXPECT_EQ(n, xyz.size() / 3) << "只计数＝全量提取的点数";
    EXPECT_EQ(op.surfacePointCount(), n);
    std::vector<float> region;                       // x=-3 的一列位置（同用例 8）
    for (double y = -6.0; y <= 6.0; y += 0.5) region.insert(region.end(), {-3.f, static_cast<float>(y), kPlaneZ});
    EXPECT_GT(op.eraseRegions(region, 4.0f, cv::cuda::Stream()), 0u);
    size_t n2 = 0;
    ASSERT_TRUE(op.extractSurfaceCount(n2, cv::cuda::Stream()).success);
    EXPECT_LT(n2, n) << "擦除后计数减少";
    op.Clear();
    size_t n3 = 123;
    ASSERT_TRUE(op.extractSurfaceCount(n3, cv::cuda::Stream()).success);
    EXPECT_EQ(n3, 0u) << "清表后计数为 0";
}
#endif  // WITH_CUDA_TESTS
