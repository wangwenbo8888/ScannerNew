// ============================================================================
// test_globaloptim.cpp — D 全局优化对象（GBA+重融合成对 / 降级兜底 / 冻结推送）
//
// 合成小场景思路复用 calib_synthetic.h（真值位姿 + 共视 marker 观测 + 已知累积
// 漂移注入 R_init）。真算子路径真跑：GBA/Ceres（CPU）+ MarkerCloudFuseCPU（CPU）；
// 激光重放与 GBA 失败路径用注入假实现（ILaserReplayFuse 工厂 / GbaFn）——免 GPU
// 数据语义依赖、免故障真造（同 test_scan_fuseconsumer 注入式风格）。
// 事件断言走真 EventBus（EventBusEventSink 发布 FaultOccurred，param2=事件码——统一契约 2026-09-20）。
// 8 LaserReplayFailDegrades（I1）：假工厂部分帧 fuse 返回 false → quality=Degraded、
//   sink 收 1609 恰一次、run 返回 degraded 而非 fail。
// ============================================================================
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <filesystem>
#include <vector>

#include <opencv2/core.hpp>

#include "base/EventBus.h"
#include "pipelines/globaloptim/GlobalOptimObject.h"
#include "pipelines/pointcloud_final_source.h"   // 261220 终版点云来源（纯逻辑）
#include "pipelines/globaloptim/gba_pose_gate.h"
#include "pipelines/globaloptim/tsdf_grid_budget.h"   // 261220 收工定档（纯逻辑）
#include "pipelines/globaloptim/replay_count_frames.h"   // 261226 重放投喂判定结果＋数格枚举（纯逻辑）
#include "pipelines/globaloptim/laser_edit_exclusion.h"   // 激光编辑排除（按来源帧）
#include "pipelines/globaloptim/laser_pose_consistency.h"   // 激光重放位姿一致性门（体素膨胀）
#include "pipelines/globaloptim/marker_live_summary.h"      // 实时位姿下按 id 汇总标志点
#include "pipelines/scan/FrameObsAccumulator.h"
#include "pipelines/scan/ScanTypes.h"
#include "scanning/global_optim/global_ba_cpu.h"
#include "live_mesh/live_mesh_api.h"   // 261220 终版点云来源集成用例（GPU 构网器可用性探测）

using namespace Scanner::pipeline;
using Scanner::infra::EventBus;

namespace {

// ============================================================================
// 合成小场景：帧 0 恒等锚，帧 i 真值位姿 = 绕 z 轴 i×0.4° + 平移；
// 初值注入随帧累积漂移（额外旋转 i×driftDeg + 平移 i×driftMm）。
// GT 点手工布点：分量小数居体素中部（默认 0.5mm 栅格）、彼此远离 >5mm
// ——重融合去重计数对拍稳定（无噪观测收敛后同点同体素）。
// ============================================================================
struct ScanScene {
    std::vector<cv::Point3d> pts;          // GT 全局点（全帧共视前 ptsPerFrame 个）
    std::vector<cv::Matx33d> Rgt, Rinit;   // 真值位姿 / 带漂移初值
    std::vector<cv::Vec3d> tgt, tinit;
    int nFrames = 0, ptsPerFrame = 0;
};

cv::Matx33d rotZ(double deg) {
    const double a = deg * CV_PI / 180.0;
    return cv::Matx33d(std::cos(a), -std::sin(a), 0, std::sin(a), std::cos(a), 0, 0, 0, 1);
}

ScanScene makeScanScene(int nFrames, int ptsPerFrame, double driftDeg, double driftMm) {
    static const std::vector<cv::Point3d> kPool = {
        {10.3, -20.7, 35.1}, {45.9, 12.2, -8.4}, {-33.6, 55.8, 22.9}, {4.7, 4.1, 60.3},
        {-58.2, -41.3, -15.7}, {27.4, 68.6, 44.8}, {72.1, -63.5, 5.6}, {-12.8, 25.4, -42.9}};
    ScanScene s;
    s.nFrames = nFrames;
    s.ptsPerFrame = ptsPerFrame;
    s.pts.assign(kPool.begin(), kPool.begin() + ptsPerFrame);
    for (int i = 0; i < nFrames; ++i) {
        const cv::Matx33d R = rotZ(i * 0.4);                 // 真值：每帧 0.4°
        const cv::Vec3d t(i * 0.6, i * 0.2, 0.0);
        s.Rgt.push_back(R);
        s.tgt.push_back(t);
        s.Rinit.push_back(rotZ(i * driftDeg) * R);           // 累积漂移：i×driftDeg
        s.tinit.push_back(t + cv::Vec3d(i * driftMm, 0.1 * i, 0.0));
    }
    return s;
}

/// 观测压栈：markerObs = Rgtᵀ(P − tgt)（无噪真值投影）；R_init/t_init 注入漂移初值。
/// laserPerFrame 可选（下标=帧号）。
void pushObs(FrameObsAccumulator& acc, const ScanScene& s,
             const std::vector<std::vector<float>>& laserPerFrame = {}) {
    for (int i = 0; i < s.nFrames; ++i) {
        FrameObs fo;
        fo.frameId = static_cast<uint64_t>(i);
        const auto& Rg = s.Rgt[i];             // 观测生成：真值位姿
        const auto& tg = s.tgt[i];
        for (int r = 0; r < 3; ++r)            // 初值：带漂移
            for (int c = 0; c < 3; ++c) fo.R_init[3 * r + c] = s.Rinit[i](r, c);
        for (int k = 0; k < 3; ++k) fo.t_init[k] = s.tinit[i](k);
        for (int k = 0; k < s.ptsPerFrame; ++k) {
            const cv::Vec3d X(s.pts[k].x, s.pts[k].y, s.pts[k].z);
            const cv::Vec3d local = Rg.t() * (X - tg);
            MarkerObs mo;
            mo.xyz[0] = local(0); mo.xyz[1] = local(1); mo.xyz[2] = local(2);
            mo.globalId = k;
            fo.markerObs.push_back(mo);
        }
        std::vector<float> laser;
        if (i < static_cast<int>(laserPerFrame.size())) laser = laserPerFrame[i];
        acc.push(std::move(fo), laser);
    }
}

/// 对某 globalId 的全部观测 local x 加偏置（模拟该点观测系统性偏差）
void biasPointObs(FrameObsAccumulator& acc, int globalId, double bias) {
    auto snap = acc.snapshot();
    acc.clear();
    for (auto& fo : snap.obs)
        for (auto& mo : fo.markerObs)
            if (mo.globalId == globalId) mo.xyz[0] += bias;
    for (size_t i = 0; i < snap.obs.size(); ++i) {
        std::vector<float> laser;
        if (snap.obs[i].laserCacheSlot != FrameObs::kNoLaserSlot)
            laser = snap.laserFrames[snap.obs[i].laserCacheSlot];
        acc.push(std::move(snap.obs[i]), laser);
    }
}

double relAngleDeg(const cv::Matx33d& A, const cv::Matx33d& B) {   // 相对旋转角
    const cv::Matx33d D = A * B.t();
    double c = (D(0, 0) + D(1, 1) + D(2, 2) - 1.0) * 0.5;
    c = std::max(-1.0, std::min(1.0, c));
    return std::acos(c) * 180.0 / CV_PI;
}

cv::Matx33d toMatx(const Scanner::Pose& p) {
    return cv::Matx33d(p.R[0], p.R[1], p.R[2], p.R[3], p.R[4], p.R[5], p.R[6], p.R[7], p.R[8]);
}

// ============================================================================
// 261220 终版点云来源（纯逻辑；设计 docs/plans/2026-12-20-点云融合切换TSDF-design.md §5）
// ============================================================================

// 视线法线（261220 真机验证后定稿）：TSDF 点的法线＝指向最近采集光心的单位向量——不依赖表面估计，
// 天然平滑、永远在朝外一侧。后处理拿这份法线给 PCA 法线定符号：离线用真实 558 万点实测，视线法线
// 做参考输出仅 0.33% 背向相机，而按面绕向估计的表面法线做参考 19%（Z6 网格在 0.3 mm 尺度绕向混乱）。
TEST(PointcloudFinalSourceTest, ViewNormalsPointToNearestCamera) {
    const std::vector<float> v = {0, 0, 0,  100, 0, 0,  50, 50, 50};
    const auto n = computeViewNormals(v, {0, 0, 10,  100, 0, -10});
    ASSERT_EQ(n.size(), 9u);
    // 点 0 → 光心 (0,0,10)；点 1 → (100,0,−10)；点 2 (50,50,50)：到 (0,0,10) 81.2 < 到 (100,0,−10) 92.2 → 取前者
    const double ex[3][3] = {{0, 0, 10}, {0, 0, -10}, {-50, -50, -40}};
    for (int k = 0; k < 3; ++k) {
        const double l = std::sqrt(ex[k][0] * ex[k][0] + ex[k][1] * ex[k][1] + ex[k][2] * ex[k][2]);
        EXPECT_NEAR(n[3 * k + 0], ex[k][0] / l, 1e-6);
        EXPECT_NEAR(n[3 * k + 1], ex[k][1] / l, 1e-6);
        EXPECT_NEAR(n[3 * k + 2], ex[k][2] / l, 1e-6);
    }
    // 光心与点重合（零向量）→ 该点法线为 0；点 (1,0,0) 到光心原点 → (−1,0,0)；无光心 → 空
    const auto n2 = computeViewNormals({0, 0, 0,  1, 0, 0}, {0, 0, 0});
    ASSERT_EQ(n2.size(), 6u);
    EXPECT_EQ(n2[0] + n2[1] + n2[2], 0.0f);
    EXPECT_NEAR(n2[3], -1.0f, 1e-6);
    EXPECT_NEAR(n2[4] + n2[5], 0.0f, 1e-6);
    EXPECT_TRUE(computeViewNormals(v, {}).empty());
}

// ============================================================================
// 261220 收工定档（纯逻辑；设计 docs/plans/2026-12-20-点云融合切换TSDF-二期-design.md §5）
// ============================================================================

// 相机系 z=300 的平面网格，位姿＝单位（世界系＝相机系）；点落在 step 的整数倍上
static std::vector<TsdfCountFrame> makeGridFrames(double x0, double x1, double y0, double y1,
                                                  double step) {
    static std::vector<float> pts;   // 静态：TsdfCountFrame 不持有内存，指针须在函数返回后仍有效
    pts.clear();
    for (double y = y0; y < y1; y += step)
        for (double x = x0; x < x1; x += step)
            pts.insert(pts.end(), {static_cast<float>(x), static_cast<float>(y), 300.0f});
    TsdfCountFrame f;
    f.xyz = pts.data();
    f.n = static_cast<int>(pts.size() / 3);
    return {f};
}

// 槽数口径＝Z6 ingestFrame：每点写所在格 8 个角，角点去重。
// 点在 [0,10)×[0,10) 的 0.5 mm 格点上：0.5 mm 格 → 角点 x,y∈{0..20}（21 个）、z∈{600,601} → 21×21×2=882；
// 1.0 mm 格 → 奇数格点落在格中心、角点 x,y∈{0..10}（11 个）、z∈{300,301} → 11×11×2=242
TEST(TsdfGridBudgetTest, CountMatchesPlaneAnalytic) {
    const auto frames = makeGridFrames(0.0, 10.0, 0.0, 10.0, 0.5);
    EXPECT_EQ(frames[0].n, 400);
    EXPECT_EQ(countTsdfSlots(frames, 0.5, 5000LL), 882LL);
    EXPECT_EQ(countTsdfSlots(frames, 1.0, 5000LL), 242LL);
    EXPECT_EQ(countTsdfSlots({}, 0.5, 5000LL), 0LL) << "空输入";
    EXPECT_EQ(countTsdfSlots(frames, 0.0, 5000LL), 0LL) << "非法格长";
}

// 越过 abortAbove 即返回（返回值 > abortAbove；具体数值无意义）
TEST(TsdfGridBudgetTest, AbortReturnsOverBudget) {
    const auto frames = makeGridFrames(0.0, 200.0, 0.0, 200.0, 0.5);   // 160,000 点
    EXPECT_GT(countTsdfSlots(frames, 0.5, 1000LL), 1000LL);
}

// 从细到粗逐档数，取第一个装得下预算的
TEST(TsdfGridBudgetTest, ChoosePicksFinestFeasible) {
    const auto frames = makeGridFrames(0.0, 10.0, 0.0, 10.0, 0.5);
    TsdfGridBudgetConfig cfg;
    cfg.budgetSlots = 500;                  // 0.5 mm→882 超预算；1.0 mm→242 可行
    std::vector<TsdfGridCandidate> trace;
    const double g = chooseTsdfGrid(0.5, frames, cfg, &trace);
    EXPECT_DOUBLE_EQ(g, 1.0);
    ASSERT_EQ(trace.size(), 2u);
    EXPECT_EQ(trace[0].factor, 1);
    EXPECT_TRUE(trace[0].overBudget);
    EXPECT_EQ(trace[1].factor, 2);
    EXPECT_FALSE(trace[1].overBudget);
    EXPECT_EQ(trace[1].slots, 242LL);
}

// 永不细于请求格长；预算充裕只数一档；全部超预算取最粗候选
TEST(TsdfGridBudgetTest, NeverFinerThanRequestedAndAllOverTakesCoarsest) {
    const auto frames = makeGridFrames(0.0, 10.0, 0.0, 10.0, 0.5);
    TsdfGridBudgetConfig cfg;
    std::vector<TsdfGridCandidate> trace;
    cfg.budgetSlots = 5000;                 // 充裕：0.5 mm 的 882 已可行
    EXPECT_DOUBLE_EQ(chooseTsdfGrid(0.5, frames, cfg, &trace), 0.5);
    ASSERT_EQ(trace.size(), 1u);
    cfg.budgetSlots = 10;
    cfg.maxFactor = 3;                      // 0.5／1.0／1.5 mm 全部 >10 → 取最粗 1.5
    EXPECT_DOUBLE_EQ(chooseTsdfGrid(0.5, frames, cfg, &trace), 1.5);
    ASSERT_EQ(trace.size(), 3u);
    for (const auto& c : trace) EXPECT_TRUE(c.overBudget);
}

// 空输入／非法请求格长原样返回；候选倍数表升序且截到 maxFactor
TEST(TsdfGridBudgetTest, EmptyInputKeepsRequestedGridAndFactorsOrdered) {
    TsdfGridBudgetConfig cfg;
    std::vector<TsdfGridCandidate> trace;
    EXPECT_DOUBLE_EQ(chooseTsdfGrid(0.3, {}, cfg, &trace), 0.3);
    EXPECT_TRUE(trace.empty());
    EXPECT_DOUBLE_EQ(chooseTsdfGrid(0.0, {}, cfg), 0.0);
    EXPECT_EQ(tsdfGridFactors(8), (std::vector<int>{1, 2, 3, 4, 5, 6, 8}));
    EXPECT_EQ(tsdfGridFactors(3), (std::vector<int>{1, 2, 3}));
    EXPECT_EQ(tsdfGridFactors(0), (std::vector<int>{1}));
}

// 261226 收工「TSDF 接 MC」：带内体系数——槽数估算＝窄带计数×bandFactor 与预算比（07 的 mc 模式传 2.5）。
// 同一批帧、预算 1000：bandFactor=1 → 0.5mm 的 882 可行（倍数 1）；bandFactor=2.5 → 882×2.5 超预算，
// 1.0mm 的 242×2.5=605 可行（倍数 2）；bandFactor<=0 视同 1（与原行为逐项相同）
TEST(TsdfGridBudgetTest, BandFactorScalesNarrowCountAgainstBudget) {
    TsdfGridBudgetConfig cfg;
    cfg.budgetSlots = 1000;
    std::vector<TsdfGridCandidate> trace;
    cfg.bandFactor = 1.0;
    EXPECT_DOUBLE_EQ(chooseTsdfGrid(0.5, makeGridFrames(0.0, 10.0, 0.0, 10.0, 0.5), cfg, &trace), 0.5);
    ASSERT_EQ(trace.size(), 1u);
    EXPECT_FALSE(trace[0].overBudget);
    EXPECT_EQ(trace[0].slots, 882LL) << "bandFactor=1：计数与原行为相同";

    cfg.bandFactor = 2.5;
    trace.clear();
    EXPECT_DOUBLE_EQ(chooseTsdfGrid(0.5, makeGridFrames(0.0, 10.0, 0.0, 10.0, 0.5), cfg, &trace), 1.0);
    ASSERT_EQ(trace.size(), 2u);
    EXPECT_TRUE(trace[0].overBudget) << "窄带 882×2.5=2205 > 1000";
    EXPECT_FALSE(trace[1].overBudget) << "窄带 242×2.5=605 ≤ 1000";
    EXPECT_EQ(trace[1].slots, 242LL) << "slots 仍是窄带计数（带宽折算只在判预算时乘）";

    for (double bad : {0.0, -1.0}) {
        cfg.bandFactor = bad;
        trace.clear();
        EXPECT_DOUBLE_EQ(chooseTsdfGrid(0.5, makeGridFrames(0.0, 10.0, 0.0, 10.0, 0.5), cfg, &trace), 0.5)
            << "bandFactor=" << bad << " 视同 1";
    }
}

// 261226 真机第 3 趟：有未定案圈选删除时，数格只数到 1 帧（实放 959 帧）——数格循环把 prep 写在循环外，
// 「整帧被删空」的标志从第一帧起一直带着，后面全被当成空帧。本用例锁住「标志不跨帧残留」：
// 序列＝未删／整帧被删空／未删／跳过／部分被删／跳过／未删 → 必须数到 4 帧（0、2、4、6）
TEST(ReplayCountFramesTest, FlagsDoNotLeakAcrossFrames) {
    using Scanner::pipeline::ReplayFramePrep;
    using Scanner::pipeline::ReplayFrameSkip;
    using Scanner::pipeline::forEachCountedFrame;
    const std::vector<float> raw = {1, 2, 3, 4, 5, 6};     // 未删帧：2 个点
    const std::vector<float> kept = {7, 8, 9};             // 过滤后的帧：1 个点
    size_t cur = 0;
    auto prepFn = [&](size_t i, ReplayFramePrep& p) -> ReplayFrameSkip {
        cur = i;
        p.R = nullptr;
        switch (i) {
            case 1: p.xyz = &kept; p.editDropped = true; p.editDroppedCount = 9; p.editEmpty = true; break;
            case 3:
            case 5: return ReplayFrameSkip::Gated;
            case 4: p.xyz = &kept; p.editDropped = true; p.editDroppedCount = 3; break;
            default: p.xyz = &raw; break;
        }
        return ReplayFrameSkip::None;
    };
    std::vector<size_t> frames;
    size_t pts = 0;
    forEachCountedFrame(7, prepFn, [&](const ReplayFramePrep& p) {
        frames.push_back(cur);
        EXPECT_FALSE(p.editEmpty) << "被删空的帧不该交给 store";
        pts += p.xyz->size() / 3;
    });
    EXPECT_EQ(frames, (std::vector<size_t>{0, 2, 4, 6}));
    EXPECT_EQ(pts, 7u) << "2＋2＋1＋2 个点";
}

// —— 假场景推送：记录冻结序列与修正点云句柄 ——
struct FakeSceneFeed : ISceneFeed {
    std::vector<bool> freezes;
    int cloudPushes = 0;
    std::vector<CloudViewHandle> handles;

    void pushPostureView(const Scanner::Pose&, int, const std::vector<uint8_t>&) override {}
    void pushCloudSnapshot(CloudViewHandle cloud) override {
        ++cloudPushes;
        handles.push_back(cloud);
    }
    void notifyFreeze(bool frozen) override { freezes.push_back(frozen); }
};

// —— 假点云仓库：计数 + 记录 tag ——
struct FakeCloudRepo : ICloudRepoWriter {
    int writes = 0;
    std::string lastTag;
    bool write(const std::string& tag) override {
        ++writes;
        lastTag = tag;
        return true;
    }
};

#ifdef JMW_BUILD_CUDA
// —— 假激光重放：工厂每次新建实例、写进共享日志（记录 xyz/R/T，不触 GPU）；
//    failOn=第 N 次（1 基）fuse 返回 false（0=全成功）——I1 部分帧失败注入 ——
struct FakeLaserReplay : ILaserReplayFuse {
    struct Call {
        std::vector<float> xyz;
        double R[9] = {};
        double T[3] = {};
    };
    std::shared_ptr<std::vector<Call>> log;          // 多实例共享（工厂每 run 新建）
    uint64_t failOn = 0;
    uint64_t seen = 0;
    std::vector<float> outXyz;   // extract 交出的「重放点」（useFed=false 时生效）
    bool useFed = true;          // 缺省：假装重放成功——把喂过的原料点原样交出（注入缝用例据此「终版成形、质量 Normal」）
    explicit FakeLaserReplay(std::shared_ptr<std::vector<Call>> l,
                             uint64_t fail = 0)
        : log(std::move(l)), failOn(fail) {}

    bool fuse(const std::vector<float>& xyz, const double R[9], const double T[3]) override {
        ++seen;
        Call c;
        c.xyz = xyz;
        for (int i = 0; i < 9; ++i) c.R[i] = R[i];
        for (int i = 0; i < 3; ++i) c.T[i] = T[i];
        log->push_back(std::move(c));
        return seen != failOn;
    }
    bool extract(std::vector<float>& xyz) override {
        xyz = outXyz;
        if (useFed) {
            xyz.clear();
            for (const auto& c : *log) xyz.insert(xyz.end(), c.xyz.begin(), c.xyz.end());
        }
        return !xyz.empty();
    }
    // 261226 收工「TSDF 接 MC」：mc 模式下编排只调 extractMesh（顶点＝终版点云，同一张网格给显示通道）。
    // 假实现把「重放点」当网格顶点交出；三角留空（显示通道要顶点与三角都有才推，假实现不测显示）
    bool extractMesh(std::vector<float>& verts, std::vector<uint32_t>& tris) override {
        tris.clear();
        if (!extract(verts)) {
            verts.clear();
            return false;
        }
        return true;
    }
};

std::unique_ptr<ILaserReplayFuse> makeFakeLaserReplay(
    const std::shared_ptr<std::vector<FakeLaserReplay::Call>>& log,
    uint64_t failOn = 0) {
    return std::unique_ptr<ILaserReplayFuse>(new FakeLaserReplay(log, failOn));
}
#endif

/// 事件采集：订阅 FaultOccurred，记录 param2（事件码——统一契约 2026-09-20）
struct EventCollector {
    EventBus bus;
    std::vector<int64_t> codes;
    Scanner::infra::SubscriberId sub = 0;

    EventCollector() {
        sub = bus.subscribe(Scanner::EventType::FaultOccurred, [this](const Scanner::Event& e) {
            codes.push_back(e.param2);
        });
    }
    ~EventCollector() { bus.unsubscribe(sub); }
    bool hasCode(int32_t code) const {
        return std::find(codes.begin(), codes.end(), static_cast<int64_t>(code)) != codes.end();
    }
    size_t countOf(int32_t code) const {
        return static_cast<size_t>(std::count(codes.begin(), codes.end(),
                                              static_cast<int64_t>(code)));
    }
};

} // namespace

// ============================================================================
// 1：核心数值——3 帧场景（真值位姿 + 全共视 4 marker + 累积漂移注入 R_init）→
//    run 后修正位姿角差 < 初值角差（对拍真值）；重融合 marker 数 == 去重后点数
// ============================================================================
TEST(GlobalOptimObjectTest, GbaCorrectsDriftAndRefuses) {
    const ScanScene scene = makeScanScene(3, 4, 1.5 /*driftDeg/帧*/, 0.8 /*driftMm/帧*/);
    FrameObsAccumulator acc(1 << 20);
    pushObs(acc, scene);

    GlobalOptimObject obj;
    FakeSceneFeed sf;
    FakeCloudRepo repo;
    EventCollector ev;
    PipelineDeps deps;
    deps.eventBus = &ev.bus;
    deps.sceneFeed = &sf;
    deps.cloudRepo = &repo;
    ASSERT_TRUE(obj.configure(deps).success);

    int lastPct = -1;
    ProgressCb cb = [&](int p, const std::string&) { lastPct = std::max(lastPct, p); };
    CancelToken cancel;
    auto res = obj.run(acc, cb, cancel);
    ASSERT_TRUE(res.success) << res.message;

    const auto& out = obj.output();
    EXPECT_TRUE(out.gbaSuccess);
    EXPECT_EQ(out.frameCount, 3u);
    EXPECT_EQ(lastPct, 100);                       // 进度走到终点
    ASSERT_EQ(out.poses.size(), 3u);
    for (int i = 1; i < 3; ++i) {                  // 帧 0 恒等锚（无漂移，跳过）
        const double initAng = relAngleDeg(scene.Rinit[i], scene.Rgt[i]);
        const double corrAng = relAngleDeg(toMatx(out.poses[i]), scene.Rgt[i]);
        EXPECT_GT(initAng, 1.0) << "漂移确已注入（帧 " << i << "）";
        EXPECT_LT(corrAng, initAng) << "修正应优于初值（帧 " << i << "）";
        EXPECT_LT(corrAng, 0.2) << "无噪场景应收敛到真值附近（帧 " << i << "）";
    }
    // GBA 输出点云重融合 marker 数 == 去重后 marker 数（4 点全共视 → 4）
    EXPECT_EQ(out.markerCloud.size(), 4u);
    EXPECT_EQ(out.quality, Scanner::QualityFlag::Normal);
}

// ============================================================================
// 2：软先验锚定（T24 语义端到端）——1 点高精度先验（真值位置）+ 该点观测一致
//    偏置 0.03mm → 有先验：优化后几乎不动（<0.01mm）；无先验对照：随偏置漂走
// ============================================================================
TEST(GlobalOptimObjectTest, ExistingPriorAnchors) {
    const ScanScene scene = makeScanScene(3, 5, 1.0, 0.5);

    // 有先验
    FrameObsAccumulator acc(1 << 20);
    pushObs(acc, scene);
    biasPointObs(acc, 2, 0.03);

    GlobalOptimObject withPrior;
    FakeSceneFeed sf;
    FakeCloudRepo repo;
    PipelineDeps deps;
    deps.sceneFeed = &sf;
    deps.cloudRepo = &repo;
    ASSERT_TRUE(withPrior.configure(deps).success);
    withPrior.setExistingPrior({2}, {scene.pts[2].x, scene.pts[2].y, scene.pts[2].z},
                               {} /*σ 空=09 默认 0.001*/);
    CancelToken cancel;
    auto res = withPrior.run(acc, nullptr, cancel);
    ASSERT_TRUE(res.success) << res.message;

    double priorDist = -1.0;
    for (const auto& m : withPrior.output().gbaMarkers)
        if (m.globalId == 2)
            priorDist = cv::norm(m.X - scene.pts[2]);
    ASSERT_GE(priorDist, 0.0) << "先验点应在 GBA 输出中";
    EXPECT_LT(priorDist, 0.01) << "先验点几乎不动（距真值 " << priorDist << "mm）";

    // 无先验对照（同一偏置数据）：点随偏置漂走
    GlobalOptimObject noPrior;
    ASSERT_TRUE(noPrior.configure(deps).success);
    auto res2 = noPrior.run(acc, nullptr, cancel);
    ASSERT_TRUE(res2.success) << res2.message;
    double ctrlDist = -1.0;
    for (const auto& m : noPrior.output().gbaMarkers)
        if (m.globalId == 2)
            ctrlDist = cv::norm(m.X - scene.pts[2]);
    ASSERT_GE(ctrlDist, 0.0);
    EXPECT_GT(ctrlDist, 0.02) << "无先验时点应随偏置漂走（距真值 " << ctrlDist << "mm）";
    EXPECT_LT(priorDist, ctrlDist);
}

#ifdef JMW_BUILD_CUDA
// ============================================================================
// 3：激光未降级 → 全帧重放——2 帧激光 slot + 假 LaserFuse 工厂注入 →
//    重放调用次数 = 帧数、xyz 逐帧一致、位姿为修正后（≠初值且收敛）
// ============================================================================
TEST(GlobalOptimObjectTest, LaserNotDegradedReplay) {
    const ScanScene scene = makeScanScene(2, 4, 1.5, 0.8);
    const std::vector<std::vector<float>> laser = {{1, 2, 3, 4, 5, 6},
                                                   {7, 8, 9, 10, 11, 12}};
    FrameObsAccumulator acc(1 << 20);
    pushObs(acc, scene, laser);
    ASSERT_FALSE(acc.degradedLaser());

    GlobalOptimObject obj;
    FakeSceneFeed sf;
    FakeCloudRepo repo;
    PipelineDeps deps;
    deps.sceneFeed = &sf;
    deps.cloudRepo = &repo;
    ASSERT_TRUE(obj.configure(deps).success);
    auto log = std::make_shared<std::vector<FakeLaserReplay::Call>>();
    obj.attachTestLaserFuseFactory([log] { return makeFakeLaserReplay(log); });

    CancelToken cancel;
    auto res = obj.run(acc, nullptr, cancel);
    ASSERT_TRUE(res.success) << res.message;
    EXPECT_EQ(res.qualityFlag, Scanner::QualityFlag::Normal);

    const auto& out = obj.output();
    EXPECT_TRUE(out.laserReplayed);
    ASSERT_EQ(log->size(), 2u);                     // 重放调用次数 = 帧数
    EXPECT_EQ(out.laserNrmFinal.size(), out.laserXyzFinal.size()) << "终版法线由框架算（视线法线），与点逐点对齐";
    for (int i = 0; i < 2; ++i) {
        EXPECT_EQ((*log)[i].xyz, laser[i]);         // host 激光逐帧一致
        for (int k = 0; k < 9; ++k)
            EXPECT_DOUBLE_EQ((*log)[i].R[k], out.poses[i].R[k]);       // 修正位姿
        for (int k = 0; k < 3; ++k)
            EXPECT_DOUBLE_EQ((*log)[i].T[k], out.poses[i].t[k]);
    }
    // "修正后"而非初值：帧 1 位姿与初值有实质差异，且对拍真值更近
    bool differs = false;
    for (int k = 0; k < 9; ++k)
        if (out.poses[1].R[k] != scene.Rinit[1](k / 3, k % 3)) differs = true;
    EXPECT_TRUE(differs);
    EXPECT_LT(relAngleDeg(toMatx(out.poses[1]), scene.Rgt[1]),
              relAngleDeg(scene.Rinit[1], scene.Rgt[1]));
}
#endif

#ifdef JMW_BUILD_CUDA
// ============================================================================
// 4：激光缓存降级 → 不重放激光——obs.degradedLaser()==true →
//    假工厂 0 次调用、quality=Degraded、run 返回 degraded
// ============================================================================
TEST(GlobalOptimObjectTest, LaserDegradedSkipsReplay) {
    const ScanScene scene = makeScanScene(2, 4, 1.0, 0.5);
    FrameObsAccumulator acc(12);                   // 预算 12B：仅容 1 帧 3 点激光
    pushObs(acc, scene, {{1, 2, 3}, {4, 5, 6}});   // 第 2 帧超限 → 降级
    ASSERT_TRUE(acc.degradedLaser());

    GlobalOptimObject obj;
    FakeSceneFeed sf;
    FakeCloudRepo repo;
    EventCollector ev;
    PipelineDeps deps;
    deps.eventBus = &ev.bus;
    deps.sceneFeed = &sf;
    deps.cloudRepo = &repo;
    ASSERT_TRUE(obj.configure(deps).success);
    auto log = std::make_shared<std::vector<FakeLaserReplay::Call>>();
    obj.attachTestLaserFuseFactory([log] { return makeFakeLaserReplay(log); });

    CancelToken cancel;
    auto res = obj.run(acc, nullptr, cancel);
    EXPECT_TRUE(res.success);                      // 降级非失败
    EXPECT_TRUE(res.isDegraded());

    const auto& out = obj.output();
    EXPECT_TRUE(out.laserDegraded);
    EXPECT_FALSE(out.laserReplayed);
    EXPECT_EQ(out.quality, Scanner::QualityFlag::Degraded);
    EXPECT_TRUE(log->empty());                     // 不重放激光
    EXPECT_TRUE(ev.hasCode(1608));                 // 激光未重放降级上报
}
#endif

// ============================================================================
// 5：GBA 失败兜底——注入失败 GbaFn → 沿初值位姿重融合、Fault(1605) 上报、
//    run 返回 degraded（非 fail）
// ============================================================================
TEST(GlobalOptimObjectTest, GbaFailFallback) {
    const ScanScene scene = makeScanScene(2, 4, 1.0, 0.5);
    FrameObsAccumulator acc(1 << 20);
    pushObs(acc, scene);

    GlobalOptimObject obj;
    FakeSceneFeed sf;
    FakeCloudRepo repo;
    EventCollector ev;
    PipelineDeps deps;
    deps.eventBus = &ev.bus;
    deps.sceneFeed = &sf;
    deps.cloudRepo = &repo;
    ASSERT_TRUE(obj.configure(deps).success);
    obj.attachTestGba([](const calib::GlobalBAInput&, const calib::GlobalBAParams&) {
        calib::GlobalBAResult r;
        r.success = false;
        r.message = "synthetic gba failure";
        return r;
    });

    CancelToken cancel;
    auto res = obj.run(acc, nullptr, cancel);
    EXPECT_TRUE(res.success) << "兜底路径应为 degraded 非 fail";
    EXPECT_TRUE(res.isDegraded());

    const auto& out = obj.output();
    EXPECT_FALSE(out.gbaSuccess);
    ASSERT_EQ(out.poses.size(), 2u);
    for (int i = 0; i < 2; ++i)                    // 位姿 = 初值（逐元素一致）
        for (int k = 0; k < 9; ++k)
            EXPECT_DOUBLE_EQ(out.poses[i].R[k], scene.Rinit[i](k / 3, k % 3));
    // 标志点按 id 汇总：初值位姿下每个 id 一个点（261211 起 GBA 失败不再体素重放——原
    // 「漂移初值下同点观测散落异体素」的重放结果作废；逐 id 与匿名不入的细测见
    // GbaFailSummarizesMarkersPerIdAndSkipsAnonymous）
    EXPECT_EQ(out.markerCloud.size(), 4u);
    EXPECT_EQ(out.quality, Scanner::QualityFlag::Degraded);
    EXPECT_TRUE(ev.hasCode(1605));                 // GBA 失败 Fault 上报
    EXPECT_EQ(sf.freezes, (std::vector<bool>{true, false}));   // 冻结/解冻成对
}

// ============================================================================
// 261211：GBA 失败兜底——标志点同样按 id 汇总，匿名观测不入云。
// 背景：真机 17:39 趟跟踪整趟失败 → GBA 无有效观测 → 原 5mm 体素重放把 755 帧的
// 逐帧观测（含链断匿名观测、位姿全是首帧的死位姿）摊进云：747 个「标志点」而首帧
// 只有 4 个。261206 只把「验收门拒绝」改成按 id 汇总；本用例锁住「GBA 失败」同口径。
// ============================================================================
TEST(GlobalOptimObjectTest, GbaFailSummarizesMarkersPerIdAndSkipsAnonymous) {
    FrameObsAccumulator acc(1 << 20);
    const double X[3][3] = {{0.0, 0.0, 400.0}, {60.0, 0.0, 400.0}, {0.0, 60.0, 400.0}};
    for (int i = 0; i < 3; ++i) {
        FrameObs fo;
        fo.frameId = static_cast<uint64_t>(i);
        for (int k = 0; k < 9; ++k) fo.R_init[k] = (k % 4 == 0) ? 1.0 : 0.0;   // 初值位姿＝单位
        for (int k = 0; k < 3; ++k) fo.t_init[k] = 0.0;
        for (int k = 0; k < 3; ++k) {
            MarkerObs mo;
            mo.xyz[0] = X[k][0] + 0.02 * i;
            mo.xyz[1] = X[k][1] - 0.01 * i;
            mo.xyz[2] = X[k][2];
            mo.globalId = k;
            fo.markerObs.push_back(mo);
        }
        for (int a = 0; a < 2; ++a) {                // 链断匿名观测：离带编号点 >100mm
            MarkerObs mo;
            mo.xyz[0] = 500.0 + 10.0 * a;
            mo.xyz[1] = 0.0;
            mo.xyz[2] = 400.0;
            mo.globalId = -1;
            fo.markerObs.push_back(mo);
        }
        acc.push(std::move(fo), {});
    }

    GlobalOptimObject obj;
    FakeSceneFeed sf;
    FakeCloudRepo repo;
    EventCollector ev;
    PipelineDeps deps;
    deps.eventBus = &ev.bus;
    deps.sceneFeed = &sf;
    deps.cloudRepo = &repo;
    ASSERT_TRUE(obj.configure(deps).success);
    obj.attachTestGba([](const calib::GlobalBAInput&, const calib::GlobalBAParams&) {
        calib::GlobalBAResult r;
        r.success = false;
        r.message = "synthetic gba failure";
        return r;
    });

    CancelToken cancel;
    auto res = obj.run(acc, nullptr, cancel);
    ASSERT_TRUE(res.success) << res.message;
    EXPECT_TRUE(res.isDegraded());

    const auto& out = obj.output();
    ASSERT_FALSE(out.gbaSuccess);
    ASSERT_EQ(out.markerCloud.size(), 3u) << "id 0/1/2 各一个；匿名观测不入云";
    for (const auto& p : out.markerCloud)
        EXPECT_LT(p.x, 400.0) << "匿名观测的位置（x≥500）不应出现在终版云";
    EXPECT_TRUE(ev.hasCode(1605));
}

// ============================================================================
// 6：冻结序列与点云入库——notifyFreeze(true→false)；cloudRepo.write 恰一次
// ============================================================================
TEST(GlobalOptimObjectTest, FreezeAndRepoTouched) {
    const ScanScene scene = makeScanScene(2, 4, 1.0, 0.5);
    FrameObsAccumulator acc(1 << 20);
    pushObs(acc, scene);

    GlobalOptimObject obj;
    FakeSceneFeed sf;
    FakeCloudRepo repo;
    PipelineDeps deps;
    deps.sceneFeed = &sf;
    deps.cloudRepo = &repo;
    ASSERT_TRUE(obj.configure(deps).success);

    CancelToken cancel;
    ASSERT_TRUE(obj.run(acc, nullptr, cancel).success);

    EXPECT_EQ(sf.freezes, (std::vector<bool>{true, false}));   // 冻结→解冻
    EXPECT_EQ(repo.writes, 1);                                 // 入库恰一次
    EXPECT_NE(repo.lastTag.find("globaloptim"), std::string::npos);
    ASSERT_EQ(sf.cloudPushes, 1);                              // 修正点云推送一次
    EXPECT_EQ(sf.handles[0].hostMarker,
              static_cast<const void*>(&obj.output().markerCloud));
}

// ============================================================================
// 7：取消尊重——GBA 完成后置取消 → 安全退出（不崩/不推送/不入库/解冻恢复）
// ============================================================================
TEST(GlobalOptimObjectTest, CancelRespected) {
    const ScanScene scene = makeScanScene(2, 4, 1.0, 0.5);
    const std::vector<std::vector<float>> laser = {{1, 2, 3, 4, 5, 6},
                                                   {7, 8, 9, 10, 11, 12}};
    FrameObsAccumulator acc(1 << 20);
    pushObs(acc, scene, laser);

    GlobalOptimObject obj;
    FakeSceneFeed sf;
    FakeCloudRepo repo;
    PipelineDeps deps;
    deps.sceneFeed = &sf;
    deps.cloudRepo = &repo;
    ASSERT_TRUE(obj.configure(deps).success);
#ifdef JMW_BUILD_CUDA
    auto log = std::make_shared<std::vector<FakeLaserReplay::Call>>();
    obj.attachTestLaserFuseFactory([log] { return makeFakeLaserReplay(log); });
#endif
    CancelToken cancel;
    obj.attachTestGba([&](const calib::GlobalBAInput& in, const calib::GlobalBAParams& p) {
        calib::GlobalBundleAdjustmentCPU op(p);
        auto r = op.Execute(in);
        cancel.cancel();                           // GBA 完成后置取消（检查点触发）
        return r;
    });

    auto res = obj.run(acc, nullptr, cancel);
    EXPECT_FALSE(res.isFault());                   // 安全退出非崩非 Fault
    EXPECT_TRUE(res.isDegraded());

    const auto& out = obj.output();
    EXPECT_TRUE(out.cancelled);
    EXPECT_TRUE(out.markerCloud.empty());          // 未做重融合
    EXPECT_FALSE(out.laserReplayed);
#ifdef JMW_BUILD_CUDA
    EXPECT_TRUE(log->empty());                     // 激光未重放
#endif
    EXPECT_EQ(repo.writes, 0);                     // 未入库
    EXPECT_EQ(sf.cloudPushes, 0);                  // 未推送修正点云
    EXPECT_EQ(sf.freezes, (std::vector<bool>{true, false}));   // 解冻恢复
}

#ifdef JMW_BUILD_CUDA
// ============================================================================
// 8（I1）：激光重放融合失败聚合降级——假工厂第 2 帧返回 false（部分帧失败）→
//    quality=Degraded、sink 收 1609（恰一次）、run 返回 degraded 而非 fail
// ============================================================================
TEST(GlobalOptimObjectTest, LaserReplayFailDegrades) {
    const ScanScene scene = makeScanScene(2, 4, 1.0, 0.5);
    const std::vector<std::vector<float>> laser = {{1, 2, 3, 4, 5, 6},
                                                   {7, 8, 9, 10, 11, 12}};
    FrameObsAccumulator acc(1 << 20);
    pushObs(acc, scene, laser);
    ASSERT_FALSE(acc.degradedLaser());

    GlobalOptimObject obj;
    FakeSceneFeed sf;
    FakeCloudRepo repo;
    EventCollector ev;
    PipelineDeps deps;
    deps.eventBus = &ev.bus;
    deps.sceneFeed = &sf;
    deps.cloudRepo = &repo;
    ASSERT_TRUE(obj.configure(deps).success);
    auto log = std::make_shared<std::vector<FakeLaserReplay::Call>>();
    obj.attachTestLaserFuseFactory([log] { return makeFakeLaserReplay(log, 2); });   // 第 2 帧失败

    CancelToken cancel;
    auto res = obj.run(acc, nullptr, cancel);
    EXPECT_TRUE(res.success) << "部分帧失败应降级非 fail";
    EXPECT_TRUE(res.isDegraded());

    const auto& out = obj.output();
    EXPECT_EQ(out.quality, Scanner::QualityFlag::Degraded);
    EXPECT_TRUE(ev.hasCode(1609));                 // 激光重放失败降级上报
    EXPECT_EQ(ev.countOf(1609), 1u);               // 恰一次（非逐帧刷屏）
    ASSERT_EQ(log->size(), 2u);                    // 两帧都调用了（失败不中断重放）
    EXPECT_TRUE(out.laserReplayed);                // 重放整体已执行（部分失败如实聚合）
}
#endif

// ============================================================================
// 261206 全局优化验收门：实时位姿每次重定位都对齐标志点地图，优化只应做小修正（趟 2
// 最终位姿变化最大 0.3°/2.4mm、趟 3 最大 3.8°/15.9mm）——**最终用于重放**的位姿修正量
// 离谱即劣解，宁可放弃优化也不能拿去重放。原始解（建模前）里观测点少的帧常跑偏，由
// 既有的「位姿修正多项式建模」鲁棒拟合剔除，不是验收对象（见用例 16）
// ============================================================================

/// 假 GBA：前 nSmall 帧小修正（smallDeg），其余帧转 grossDeg（劣解形态）；平移都挪 0.3mm
calib::GlobalBAResult fakeGbaRotating(const calib::GlobalBAInput& in, size_t nSmall,
                                      double smallDeg, double grossDeg) {
    calib::GlobalBAResult r;
    r.success = true;
    for (size_t i = 0; i < in.frames.size(); ++i) {
        calib::FramePose p;
        p.frameId = in.frames[i].frameId;
        const cv::Matx33d R = rotZ(i < nSmall ? smallDeg : grossDeg) * in.frames[i].R_init;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) p.R(a, b) = R(a, b);
        p.t = in.frames[i].t_init + cv::Vec3d(0.3, 0.0, 0.0);
        r.optimizedPoses.push_back(p);
    }
    return r;
}

// 9：劣解——假 GBA 把 4/6 帧转 20°（67% > 10%）→ 拒绝：位姿＝初值、质量 Degraded、
//    上报 1611（劣解拒绝）且不报 1605（Fault——守门回退不是系统故障）
TEST(GlobalOptimObjectTest, PoseGateRejectsGrossCorrection) {
    const ScanScene scene = makeScanScene(6, 4, 1.0, 0.5);
    FrameObsAccumulator acc(1 << 20);
    pushObs(acc, scene);

    GlobalOptimObject obj;
    FakeSceneFeed sf;
    FakeCloudRepo repo;
    EventCollector ev;
    PipelineDeps deps;
    deps.eventBus = &ev.bus;
    deps.sceneFeed = &sf;
    deps.cloudRepo = &repo;
    ASSERT_TRUE(obj.configure(deps).success);
    obj.attachTestGba([](const calib::GlobalBAInput& in, const calib::GlobalBAParams&) {
        return fakeGbaRotating(in, 2, 0.2, 20.0);
    });

    CancelToken cancel;
    auto res = obj.run(acc, nullptr, cancel);
    EXPECT_TRUE(res.success) << "守门回退应为 degraded 非 fail";
    EXPECT_TRUE(res.isDegraded());
    const auto& out = obj.output();
    EXPECT_FALSE(out.gbaSuccess);
    ASSERT_EQ(out.poses.size(), 6u);
    for (size_t i = 0; i < 6; ++i)                    // 位姿 = 初值（逐元素一致）
        for (int k = 0; k < 9; ++k)
            EXPECT_DOUBLE_EQ(out.poses[i].R[k], scene.Rinit[i](k / 3, k % 3));
    EXPECT_EQ(out.markerCloud.size(), 4u);            // 验收门拒绝：标志点按 id 汇总，一点一个
    EXPECT_EQ(out.quality, Scanner::QualityFlag::Degraded);
    EXPECT_TRUE(ev.hasCode(1611));                    // 劣解拒绝上报
    EXPECT_FALSE(ev.hasCode(1605)) << "守门回退不是 Fault";
    EXPECT_EQ(sf.freezes, (std::vector<bool>{true, false}));
}

// 10：正常小修正（全部帧转 0.5°）→ 放行：位姿＝优化解、质量 Normal、无 1611
TEST(GlobalOptimObjectTest, PoseGatePassesSmallCorrection) {
    const ScanScene scene = makeScanScene(6, 4, 1.0, 0.5);
    FrameObsAccumulator acc(1 << 20);
    pushObs(acc, scene);

    GlobalOptimObject obj;
    FakeSceneFeed sf;
    FakeCloudRepo repo;
    EventCollector ev;
    PipelineDeps deps;
    deps.eventBus = &ev.bus;
    deps.sceneFeed = &sf;
    deps.cloudRepo = &repo;
    ASSERT_TRUE(obj.configure(deps).success);
    obj.attachTestGba([](const calib::GlobalBAInput& in, const calib::GlobalBAParams&) {
        return fakeGbaRotating(in, 100, 0.5, 20.0);
    });

    CancelToken cancel;
    auto res = obj.run(acc, nullptr, cancel);
    ASSERT_TRUE(res.success) << res.message;
    EXPECT_FALSE(res.isDegraded());
    const auto& out = obj.output();
    EXPECT_TRUE(out.gbaSuccess);
    ASSERT_EQ(out.poses.size(), 6u);
    for (size_t i = 0; i < 6; ++i) {                  // 位姿 = 优化解（≠初值，恰转 0.5°）
        EXPECT_GT(relAngleDeg(toMatx(out.poses[i]), scene.Rinit[i]), 0.4);
        EXPECT_LT(relAngleDeg(toMatx(out.poses[i]), rotZ(0.5) * scene.Rinit[i]), 1e-6);
    }
    EXPECT_EQ(out.quality, Scanner::QualityFlag::Normal);
    EXPECT_FALSE(ev.hasCode(1611));
}

// 11：开关可关——maxExceedFrac<0 时劣解照旧放行（原行为），便于对照与回退
TEST(GlobalOptimObjectTest, PoseGateDisabledPassesGrossCorrection) {
    const ScanScene scene = makeScanScene(6, 4, 1.0, 0.5);
    FrameObsAccumulator acc(1 << 20);
    pushObs(acc, scene);

    GlobalOptimObject::Config cfg;
    cfg.poseGate.maxExceedFrac = -1.0;
    GlobalOptimObject obj(cfg);
    FakeSceneFeed sf;
    FakeCloudRepo repo;
    EventCollector ev;
    PipelineDeps deps;
    deps.eventBus = &ev.bus;
    deps.sceneFeed = &sf;
    deps.cloudRepo = &repo;
    ASSERT_TRUE(obj.configure(deps).success);
    obj.attachTestGba([](const calib::GlobalBAInput& in, const calib::GlobalBAParams&) {
        return fakeGbaRotating(in, 2, 0.2, 20.0);
    });

    CancelToken cancel;
    auto res = obj.run(acc, nullptr, cancel);
    ASSERT_TRUE(res.success) << res.message;
    const auto& out = obj.output();
    EXPECT_TRUE(out.gbaSuccess) << "验收门关闭：劣解照旧放行（原行为）";
    ASSERT_EQ(out.poses.size(), 6u);
    for (size_t i = 2; i < 6; ++i)
        EXPECT_LT(relAngleDeg(toMatx(out.poses[i]), rotZ(20.0) * scene.Rinit[i]), 1e-6);
    EXPECT_FALSE(ev.hasCode(1611));
}

// 12：验收门纯函数——超限帧计数、占比判定、无解帧不计、单项不限、关闭
TEST(GbaPoseGateTest, CountsExceedingFramesAndRejectsByFraction) {
    std::vector<FrameObs> obs(10);
    std::vector<calib::FramePose> opt;
    auto setPose = [&](int i, double deg, double shiftMm) {
        opt[i].frameId = obs[i].frameId;
        const cv::Matx33d R = rotZ(deg);
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) opt[i].R(a, b) = R(a, b);
        opt[i].t = cv::Vec3d(shiftMm, 0.0, 0.0);
    };
    obs.resize(10);
    opt.resize(10);
    for (int i = 0; i < 10; ++i) {
        obs[i].frameId = static_cast<uint64_t>(100 + i);   // frameId 与下标错位：须按 id 对齐
        setPose(i, 0.5, 0.0);
    }
    GbaPoseGateConfig cfg;                                // 缺省：10° / 50mm / 10%
    auto r = gbaPoseGate(opt, obs, cfg);
    EXPECT_EQ(r.solved, 10u);
    EXPECT_EQ(r.exceed, 0u);
    EXPECT_FALSE(r.reject);

    setPose(3, 20.0, 0.0);                                // 1/10=10%：恰不超上限
    r = gbaPoseGate(opt, obs, cfg);
    EXPECT_EQ(r.exceed, 1u);
    EXPECT_NEAR(r.exceedFrac, 0.10, 1e-12);
    EXPECT_NEAR(r.maxRotDeg, 20.0, 1e-9);
    EXPECT_FALSE(r.reject) << "恰好等于上限不拒绝";

    setPose(4, 0.5, 80.0);                                // 平移超限同样计入 → 2/10
    r = gbaPoseGate(opt, obs, cfg);
    EXPECT_EQ(r.exceed, 2u);
    EXPECT_NEAR(r.maxTransMm, 80.0, 1e-9);
    EXPECT_TRUE(r.reject);

    // 无解帧（优化输出缺这一帧）不计入分母
    auto opt2 = opt;
    opt2.erase(opt2.begin() + 3);
    r = gbaPoseGate(opt2, obs, cfg);
    EXPECT_EQ(r.solved, 9u);
    EXPECT_EQ(r.exceed, 1u);

    // 单项不限：旋转上限 0 → 只按平移判（20° 那帧不再计）
    GbaPoseGateConfig cfgRotOff;
    cfgRotOff.maxRotDeg = 0.0;
    r = gbaPoseGate(opt, obs, cfgRotOff);
    EXPECT_EQ(r.exceed, 1u);

    // 关闭
    GbaPoseGateConfig cfgOff;
    cfgOff.maxExceedFrac = -1.0;
    EXPECT_FALSE(gbaPoseGate(opt, obs, cfgOff).reject);

    // 空输入不崩、不拒
    const std::vector<calib::FramePose> noOpt;
    const std::vector<FrameObs> noObs;
    EXPECT_FALSE(gbaPoseGate(noOpt, noObs, cfg).reject);
    EXPECT_FALSE(gbaPoseGate(noOpt, obs, cfg).reject);
}

// 13：PGO 新口径与验收门阈值随 Config 传到 09 参数（缺省即开）
TEST(GlobalOptimObjectTest, ConfigCarriesPgoPolicyAndGateDefaults) {
    const auto p = GlobalOptimObject::baParamsOf(GlobalOptimObject::Config{});
    EXPECT_TRUE(p.enablePoseGraphPreopt);
    EXPECT_TRUE(p.pgoRequireConvergence) << "缺省：PGO 未收敛＝回退预优化初值";
    EXPECT_EQ(p.pgoMaxEdges, 100000) << "缺省：PGO 边数超 10 万即跳过";
    GlobalOptimObject::Config cfg;
    cfg.pgoRequireConvergence = false;
    cfg.pgoMaxEdges = 0;
    const auto p2 = GlobalOptimObject::baParamsOf(cfg);
    EXPECT_FALSE(p2.pgoRequireConvergence);
    EXPECT_EQ(p2.pgoMaxEdges, 0);
    const GbaPoseGateConfig g;                            // 缺省阈值
    EXPECT_DOUBLE_EQ(g.maxRotDeg, 10.0);
    EXPECT_DOUBLE_EQ(g.maxTransMm, 50.0);
    EXPECT_DOUBLE_EQ(g.maxExceedFrac, 0.10);
}

// 16：验收门判的是「最终位姿」而非原始解——原始解里少数帧跑偏（30 帧里 2 帧转 25°＝
//     6.7%，超过本例收紧到 5% 的上限）时，位姿修正多项式建模的鲁棒拟合会把这些锚点
//     当离群点剔掉，最终修正量仍然很小：应放行、优化位姿照用。若验收门判在原始解上，
//     这里会被误拒（gbaSuccess=false、上报 1611）
TEST(GlobalOptimObjectTest, PoseGateJudgesFinalPosesNotRawSolution) {
    const ScanScene scene = makeScanScene(30, 4, 1.0, 0.5);
    FrameObsAccumulator acc(1 << 20);
    pushObs(acc, scene);

    GlobalOptimObject::Config cfg;
    cfg.poseGate.maxExceedFrac = 0.05;                    // 2/30=6.7% 的原始超限会被「判原始解」误拒
    GlobalOptimObject obj(cfg);
    FakeSceneFeed sf;
    FakeCloudRepo repo;
    EventCollector ev;
    PipelineDeps deps;
    deps.eventBus = &ev.bus;
    deps.sceneFeed = &sf;
    deps.cloudRepo = &repo;
    ASSERT_TRUE(obj.configure(deps).success);
    obj.attachTestGba([](const calib::GlobalBAInput& in, const calib::GlobalBAParams&) {
        calib::GlobalBAResult r;
        r.success = true;
        for (size_t i = 0; i < in.frames.size(); ++i) {
            calib::FramePose p;
            p.frameId = in.frames[i].frameId;
            const cv::Matx33d R = rotZ((i == 3 || i == 17) ? 25.0 : 0.2) * in.frames[i].R_init;
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) p.R(a, b) = R(a, b);
            p.t = in.frames[i].t_init + cv::Vec3d(0.3, 0.0, 0.0);
            r.optimizedPoses.push_back(p);
        }
        return r;
    });

    CancelToken cancel;
    const auto res = obj.run(acc, nullptr, cancel);
    ASSERT_TRUE(res.success) << res.message;
    const auto& out = obj.output();
    EXPECT_TRUE(out.gbaSuccess) << "原始解的 2 个跑偏帧已被多项式建模剔除，最终位姿不该被拒: "
                                << out.gbaMessage;
    EXPECT_FALSE(ev.hasCode(1611));
    ASSERT_EQ(out.poses.size(), 30u);
    for (size_t i = 0; i < 30; ++i)                       // 最终位姿＝小修正（含被剔的那两帧）
        EXPECT_LT(relAngleDeg(toMatx(out.poses[i]), scene.Rinit[i]), 1.5) << "帧 " << i;
}

// 17：帧号重复（会话中途续采后设备帧号从头计数——真机趟 3 的 3283 帧只有 2383 个不重复
//     帧号）：优化输出与观测快照长度相同＝按序配对；按号配对会把帧配错对象
TEST(GbaPoseGateTest, PairsByIndexWhenFrameIdsRepeat) {
    std::vector<FrameObs> obs(4);
    std::vector<calib::FramePose> opt(4);
    for (int i = 0; i < 4; ++i) {
        obs[i].frameId = 1;                               // 全部同号
        opt[i].frameId = 1;
        const cv::Matx33d R = rotZ(i == 2 ? 20.0 : 0.5);
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) opt[i].R(a, b) = R(a, b);
        opt[i].t = cv::Vec3d(0.0, 0.0, 0.0);
    }
    GbaPoseGateConfig cfg;
    cfg.maxExceedFrac = 0.30;                            // 本例只有 4 帧：1/4＝25% 不拒、2/4＝50% 拒
    const auto r = gbaPoseGate(opt, obs, cfg);
    EXPECT_EQ(r.solved, 4u);
    EXPECT_EQ(r.exceed, 1u) << "按序配对：恰第 2 帧超限（按号配对会 4 帧全对到末帧）";
    EXPECT_FALSE(r.reject);
    // gbaPoseGatePoses（out_.poses 的 double[9]/double[3] 形态）同口径
    std::vector<Scanner::Pose> poses(4);
    for (int i = 0; i < 4; ++i) {
        poses[i].frameId = 1;
        for (int k = 0; k < 9; ++k) poses[i].R[k] = opt[i].R(k / 3, k % 3);
        for (int k = 0; k < 3; ++k) poses[i].t[k] = opt[i].t[k];
    }
    const auto r2 = gbaPoseGatePoses(poses, obs, cfg);
    EXPECT_EQ(r2.solved, 4u);
    EXPECT_EQ(r2.exceed, 1u);
    EXPECT_FALSE(r2.reject);
    poses[3].t[0] = 80.0;
    EXPECT_TRUE(gbaPoseGatePoses(poses, obs, cfg).reject) << "2/4 超限";
    poses.pop_back();
    EXPECT_EQ(gbaPoseGatePoses(poses, obs, cfg).solved, 0u) << "长度不同＝不可按序配对：不判";
}

// ============================================================================
// 261206 激光编辑排除（按来源帧原料点）。真机趟 3：扫描中圈选删掉 28.5 万点，关闭会话后
// 只拦住 4.5 万——原「终版云按位置 0.5mm 剔除」追不上全局优化的位姿修正。
// 三期全切（261226）修订 3：账本只留「已删位置（带容差）＋定案时的帧序号」，重放按实时位姿与
// 优化后位姿各判一次；原「整格排除」由「容差取到体素对角线」替代（见 laserEditTolMm）。
// ============================================================================

// 14：体素格键（位姿一致性门数格用）：floor(g/voxel)，三轴各 21 位
TEST(LaserEditExclusionTest, CellKeyQuantizesLikeVoxelFloor) {
    EXPECT_EQ(LaserEditExclusion::cellKey(0.0, 0.0, 0.0, 2.0), 0ull);
    EXPECT_EQ(LaserEditExclusion::cellKey(0.49, 0.0, 0.0, 2.0), 0ull);          // 仍在第 0 格
    EXPECT_EQ(LaserEditExclusion::cellKey(0.50, 0.0, 0.0, 2.0), 1ull << 42);
    EXPECT_EQ(LaserEditExclusion::cellKey(-0.01, 0.0, 0.0, 2.0), 0x1FFFFFull << 42);   // 负向 floor
    EXPECT_EQ(LaserEditExclusion::cellKey(0.0, 0.50, 0.0, 2.0), 1ull << 21);
    EXPECT_EQ(LaserEditExclusion::cellKey(0.0, 0.0, 0.50, 2.0), 1ull);
}

// 登记容差：原容差与体素对角线的较大者（0.5mm 格 → 0.866；1.0mm 格 → 1.732）
TEST(LaserEditExclusionTest, TolMmTakesVoxelDiagonal) {
    EXPECT_NEAR(laserEditTolMm(0.5f, 0.5), 0.866f, 1e-3f);
    EXPECT_NEAR(laserEditTolMm(0.5f, 1.0), 1.732f, 1e-3f);
    EXPECT_FLOAT_EQ(laserEditTolMm(2.0f, 0.5), 2.0f) << "原容差更大时保持原容差";
    EXPECT_FLOAT_EQ(laserEditTolMm(0.5f, 0.0), 0.5f) << "体素非正＝原容差";
}

// ============================================================================
// 261206 激光删除账（带定案水位；LaserEditLedger）：续采时把已删区域从融合算子里真正移除，
// 此前的删除就此定案——关闭会话的重放只对「定案之前的帧」排除这些位置附近的原料点；
// 定案之后重扫到同一位置的点是新的，不排除。水位＝定案时的观测帧数（帧的观测序号 < 水位
// 才排除）；kAllFrames＝对所有帧（关闭会话时未定案的删除）
// ============================================================================

// 24a：只对观测序号 < 水位的帧排除；容差内排除、容差外不误伤；同一位置再次定案各组独立；
//     kAllFrames＝对所有帧；空集／容差非正＝不登记
TEST(LaserEditLedgerTest, WatermarkScopesExclusionToEarlierFrames) {
    const double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const double t[3] = {100.0, 50.0, 300.0};
    const cv::Point3f rep(110.20f, 55.30f, 360.40f);   // 被删显示点（世界位置）

    LaserEditLedger empty;
    EXPECT_TRUE(empty.empty());
    EXPECT_FALSE(empty.excluded(10.20f, 5.30f, 60.40f, R, t, 0));

    LaserEditLedger led;
    led.add({rep}, 40, 0.5f);
    ASSERT_EQ(led.positionCount(), 1u);
    EXPECT_EQ(led.groupCount(), 1u);
    EXPECT_TRUE(led.excluded(10.20f, 5.30f, 60.40f, R, t, 39)) << "定案之前的帧：排除";
    EXPECT_FALSE(led.excluded(10.20f, 5.30f, 60.40f, R, t, 40)) << "定案之后的帧（重扫的新点）：不排除";
    // 容差 0.5mm（与仓库同口径）：被删位置边界外侧容差内的点也排除——否则删除区域边缘会留毛边
    EXPECT_TRUE(led.excluded(9.90f, 5.30f, 60.40f, R, t, 39)) << "0.3mm：容差内";
    EXPECT_FALSE(led.excluded(9.60f, 5.30f, 60.40f, R, t, 39)) << "0.6mm：容差外";

    led.add({rep}, 100, 0.5f);                            // 同一位置再次定案：各组独立判
    EXPECT_EQ(led.positionCount(), 2u);
    EXPECT_TRUE(led.excluded(10.20f, 5.30f, 60.40f, R, t, 99));
    EXPECT_FALSE(led.excluded(10.20f, 5.30f, 60.40f, R, t, 100));

    LaserEditLedger all;
    all.add({rep}, LaserEditLedger::kAllFrames, 0.5f);
    ASSERT_FALSE(all.empty());
    EXPECT_TRUE(all.excluded(10.20f, 5.30f, 60.40f, R, t, LaserEditLedger::kAllFrames - 1))
        << "kAllFrames＝对所有帧";
    LaserEditLedger none1, none2;
    none1.add({}, 40, 0.5f);
    EXPECT_TRUE(none1.empty()) << "空集＝不登记";
    none2.add({rep}, 40, 0.f);
    EXPECT_TRUE(none2.empty()) << "容差非正＝不登记";
}

// 24b：filterDualPose——按帧序号过滤一帧原料（交错 xyz），保留点按原序追加（两种位姿相同即单次判定）
TEST(LaserEditLedgerTest, FilterKeepsOrderAndHonorsWatermark) {
    const double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const double t[3] = {0, 0, 0};
    LaserEditLedger led;
    led.add({cv::Point3f(10.20f, 5.30f, 60.40f)}, 40, 0.5f);
    const std::vector<float> xyz = {10.20f, 5.30f, 60.40f,     // 被删位置
                                    20.25f, 20.25f, 20.25f,     // 别处
                                    10.21f, 5.31f, 60.41f};     // 被删位置旁（容差内）
    std::vector<float> kept;
    EXPECT_EQ(led.filterDualPose(xyz, R, t, R, t, 39, kept), 1u);
    ASSERT_EQ(kept.size(), 3u);
    EXPECT_FLOAT_EQ(kept[0], 20.25f);
    kept.clear();
    EXPECT_EQ(led.filterDualPose(xyz, R, t, R, t, 40, kept), 3u) << "定案之后的帧：全保留";
    EXPECT_EQ(kept.size(), 9u);
}

// 24c（三期全切修订 3）：容差取到体素对角线——同格其余原料点离显示点最远可达格对角线，
//     必须一并排除（原「整格排除」的职责；261211 真机：漏网的并入点在重放时把已删的格重新填上，
//     终版离面点里 4,729 个由此而来）；对角线之外不误伤；水位照常生效
TEST(LaserEditLedgerTest, DiagonalToleranceCoversSameVoxelRawPoints) {
    const double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const double t[3] = {100.0, 50.0, 300.0};
    // 被删显示点贴着格子的一个角：世界 (110.01, 55.01, 360.01)，格 = [110,110.5)³（0.5mm 格）
    const cv::Point3f rep(110.01f, 55.01f, 360.01f);
    LaserEditLedger led;
    led.add({rep}, 40, laserEditTolMm(0.5f, 0.5));      // 容差 0.866mm
    // 同格对角的原料点：世界 (110.49, 55.49, 360.49)，距显示点 0.83mm——0.5mm 容差之外、对角线之内
    const float qm[3] = {10.49f, 5.49f, 60.49f};
    EXPECT_TRUE(led.excluded(qm[0], qm[1], qm[2], R, t, 39)) << "同格对角点：对角线容差内";
    EXPECT_FALSE(led.excluded(qm[0], qm[1], qm[2], R, t, 40)) << "定案之后的帧：重扫的新点不排除";
    // 距显示点 1.14mm 的点：对角线之外——不误伤
    EXPECT_FALSE(led.excluded(8.99f, 5.49f, 60.49f, R, t, 39)) << "对角线之外：不误伤";
    // 整帧过滤保序
    const std::vector<float> xyz = {qm[0], qm[1], qm[2],
                                    8.99f, 5.49f, 60.49f,
                                    20.25f, 20.25f, 20.25f};
    std::vector<float> kept;
    EXPECT_EQ(led.filterDualPose(xyz, R, t, R, t, 39, kept), 2u);
    ASSERT_EQ(kept.size(), 6u);
    EXPECT_FLOAT_EQ(kept[0], 8.99f);
    EXPECT_FLOAT_EQ(kept[3], 20.25f);
    kept.clear();
    EXPECT_EQ(led.filterDualPose(xyz, R, t, R, t, 40, kept), 3u) << "定案之后的帧：全保留";
}

// 261212 双位姿排除：实时位姿未命中但优化位姿挪进已删区的漏网点须拦截，
// 且续采定案之后的新帧（obsIdx >= maxObs）必须全量放行不误伤
TEST(LaserEditLedgerTest, FilterDualPoseBlocksOptShiftedIntoDeletedAndPreservesRescan) {
    const double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const double tInit[3] = {100.0, 50.0, 300.0};
    const double tOpt[3]  = {102.0, 50.0, 300.0};  // GBA 修正 +2mm
    // 被删位置在世界 (112.2, 55.2, 360.2)，1.0mm 格长 → 容差 1.732mm
    LaserEditLedger led;
    led.add({cv::Point3f(112.2f, 55.2f, 360.2f)}, 40, laserEditTolMm(0.5f, 1.0));
    led.preparePrefilter();
    // 原料点 q=(10.2, 5.2, 60.2)：实时位姿落在 (110.2, 55.2, 360.2)，离已删位置 2.0mm——不在容差内，
    // 但优化后位姿挪到 (112.2, 55.2, 360.2) 落进已删区；另放一远点 (30.0, 5.2, 60.2) 应保留
    const std::vector<float> xyz = {10.2f, 5.2f, 60.2f,  30.0f, 5.2f, 60.2f};
    std::vector<float> kept;
    EXPECT_EQ(led.filterDualPose(xyz, R, tInit, R, tOpt, 39, kept), 1u)
        << "定案前帧：优化位姿挪进已删区的漏网点应被拦截";
    ASSERT_EQ(kept.size(), 3u);
    EXPECT_FLOAT_EQ(kept[0], 30.0f);

    kept.clear();
    EXPECT_EQ(led.filterDualPose(xyz, R, tInit, R, tOpt, 40, kept), 2u)
        << "定案后续采新帧：不受旧删除影响，全部保留";
}

// ============================================================================
// 261211 激光删除账预筛（粗格位图，只做否定）。真机 18:41 趟数据实测（1464 万个原料点）：
// 只查容差 1.9s，再加整格判定 2.6s，带预筛 1.0s。被删位置只占点云的很小一部分——先用
// 2mm 粗格位图判「离任一已删位置是否可能 <0.87mm」，不可能的两种判定都不必查（同趟离线
// 估算：位图置位 1.2%，未被容差排除的原料点里 96% 可跳过）。位置按 0.87mm（≥容差 0.5mm
// 与 0.5mm 格对角线）膨胀置位：预筛只放行、不排除
// ============================================================================

// 25a：位图只做否定——已删位置处与膨胀裕量内一律「可能近」；远处、包围盒外、NaN「不可能」；
//     空集＝不预筛（一律可能近）；非有限的已删位置不入
TEST(LaserEditPrefilterTest, OnlyNegatesNeverAffirms) {
    const float nanv = std::numeric_limits<float>::quiet_NaN();
    const auto none = LaserEditPrefilter::build({}, 0.87);
    EXPECT_TRUE(none.empty());
    EXPECT_TRUE(none.maybeNear(0.0, 0.0, 0.0)) << "没有预筛＝一律可能近";

    const auto pf = LaserEditPrefilter::build(
        {cv::Point3f(110.2f, 55.3f, 360.4f), cv::Point3f(200.0f, 80.0f, 400.0f),
         cv::Point3f(nanv, 1.f, 2.f), cv::Point3f(1.f, nanv, 2.f)},
        0.87);
    ASSERT_FALSE(pf.empty());
    EXPECT_TRUE(pf.maybeNear(110.2, 55.3, 360.4)) << "已删位置本身";
    EXPECT_TRUE(pf.maybeNear(110.2 + 0.86, 55.3 + 0.10, 360.4 - 0.05)) << "裕量内（整格最远 0.87mm）";
    EXPECT_TRUE(pf.maybeNear(110.2 - 0.86, 55.3 - 0.10, 360.4 + 0.05));
    EXPECT_TRUE(pf.maybeNear(200.0, 80.0 + 0.5, 400.0 - 0.5)) << "另一处已删位置旁";
    EXPECT_FALSE(pf.maybeNear(110.2 + 3.0, 55.3, 360.4)) << "离最近的已删位置 3mm";
    EXPECT_FALSE(pf.maybeNear(0.0, 0.0, 0.0)) << "包围盒外";
    EXPECT_FALSE(pf.maybeNear(500.0, 500.0, 500.0)) << "包围盒外（远）";
    EXPECT_FALSE(pf.maybeNear(nanv, 0.0, 0.0)) << "NaN 查询：不可能近";
}

// 25b：建了预筛的删除账与没建的逐点判定完全相同（预筛只加速、不改结果）；用例本身要有
//     排除也有保留
TEST(LaserEditLedgerTest, PrefilterSpeedsUpWithoutChangingVerdicts) {
    const double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const double t[3] = {0.0, 0.0, 0.0};
    // 确定性伪随机
    uint32_t s = 20261211u;
    auto u01 = [&s]() {
        s = s * 1664525u + 1013904223u;
        return static_cast<double>(s >> 8) * (1.0 / 16777216.0);
    };
    std::vector<cv::Point3f> near, far;       // 两组：密集小块 + 大范围散布
    for (int i = 0; i < 3000; ++i)
        near.emplace_back(static_cast<float>(10.0 + 6.0 * u01()),
                          static_cast<float>(20.0 + 6.0 * u01()),
                          static_cast<float>(50.0 + 6.0 * u01()));
    for (int i = 0; i < 2000; ++i)
        far.emplace_back(static_cast<float>(-300.0 + 600.0 * u01()),
                         static_cast<float>(-300.0 + 600.0 * u01()),
                         static_cast<float>(-300.0 + 600.0 * u01()));
    LaserEditLedger led;
    led.add(near, 40, 0.87f);
    led.add(far, 100, 0.87f);
    LaserEditLedger plain = led;              // 不建预筛
    led.preparePrefilter();
    ASSERT_TRUE(led.prefilter);
    ASSERT_FALSE(led.prefilter->empty());

    // 查询：一半贴着已删位置（±1mm，覆盖容差内／整格内／邻格），一半全域随机
    std::vector<cv::Point3f> queries;
    for (int i = 0; i < 12000; ++i) {
        const auto& q = (i % 2 == 0) ? near[i % near.size()] : far[i % far.size()];
        queries.emplace_back(static_cast<float>(q.x + 2.0 * u01() - 1.0),
                             static_cast<float>(q.y + 2.0 * u01() - 1.0),
                             static_cast<float>(q.z + 2.0 * u01() - 1.0));
    }
    for (int i = 0; i < 12000; ++i)
        queries.emplace_back(static_cast<float>(-320.0 + 640.0 * u01()),
                             static_cast<float>(-320.0 + 640.0 * u01()),
                             static_cast<float>(-320.0 + 640.0 * u01()));
    size_t nExcl = 0, nKept = 0, nSkipped = 0;
    const uint64_t obsList[] = {0, 39, 40, 99, 100};
    for (const auto& q : queries) {
        for (const uint64_t obs : obsList) {
            const bool a = plain.excluded(q.x, q.y, q.z, R, t, obs);
            const bool b = led.excluded(q.x, q.y, q.z, R, t, obs);
            ASSERT_EQ(a, b) << "预筛改了判定：q=(" << q.x << "," << q.y << "," << q.z << ") obs=" << obs;
            a ? ++nExcl : ++nKept;
        }
        if (!led.prefilter->maybeNear(q.x, q.y, q.z)) ++nSkipped;
    }
    EXPECT_GT(nExcl, 1000u) << "用例要真有排除";
    EXPECT_GT(nKept, 1000u) << "用例要真有保留";
    EXPECT_GT(nSkipped, queries.size() / 4) << "用例要真有可跳过的";

    // 建过预筛后再登记：预筛作废（新位置不在位图里），须重调 preparePrefilter
    led.add({cv::Point3f(900.25f, 900.25f, 900.25f)}, LaserEditLedger::kAllFrames);
    EXPECT_FALSE(led.prefilter) << "add 之后旧预筛作废";
    led.preparePrefilter();
    ASSERT_TRUE(led.prefilter);
    EXPECT_TRUE(led.prefilter->maybeNear(900.25, 900.25, 900.25)) << "重调后新位置入位图";
}

// ============================================================================
// 261206 激光重放位姿一致性门（体素膨胀）。真机趟 4（15:06）：同一批 780 万原料点，按实时
// 位姿融合得 186 万点、按全局优化位姿融合得 392 万点（+111%，离线复算与真机计数一致）
// ——修正位姿每 10 帧变化 0.4~1.2mm，把同一个面上的点摊进两倍多的体素格＝人工报「全局
// 优化后蹦出来很多点、位置也不对」。幅度验收门（10°/50mm）拦不住（该趟最大 7.45°/
// 34.7mm）。本门直接量「同一批原料点在修正位姿下占据的体素格数」相对实时位姿的膨胀率：
// 超过上限＝位姿修正在帧间不自洽，放弃优化位姿（沿实时位姿重放＝扫描中看到的点云）。
// ============================================================================

// n 个伪随机散布点（面上一片区域；线性同余，确定性）：各帧共用同一批点。真实数据的点在
// 体素内的相位是散布的——位姿修正让各帧错开时格数才会成倍增长。（等间距点阵不行：整帧
// 平移整数个体素后各帧的点正好彼此重合，格数几乎不变。）
std::vector<float> makeScatterPoints(int n, uint32_t seed = 12345u) {
    std::vector<float> xyz(3 * static_cast<size_t>(n));
    uint32_t s = seed;
    auto u01 = [&s]() {
        s = s * 1664525u + 1013904223u;
        return static_cast<float>(s >> 8) * (1.0f / 16777216.0f);
    };
    for (int k = 0; k < n; ++k) {
        xyz[3 * k] = 10.0f + 50.0f * u01();
        xyz[3 * k + 1] = 20.0f + 60.0f * u01();
        xyz[3 * k + 2] = 50.0f + 4.0f * u01();
    }
    return xyz;
}

// nf 帧共用同一批相机系原料点；实时位姿与修正位姿都取恒等（调用方再改 R1/t1）
std::vector<LaserVoxelFrame> makeCoincidentFrames(int nf, const std::vector<float>& xyz) {
    std::vector<LaserVoxelFrame> fr(nf);
    for (LaserVoxelFrame& f : fr) {
        std::fill(std::begin(f.R0), std::end(f.R0), 0.0);
        std::fill(std::begin(f.R1), std::end(f.R1), 0.0);
        f.R0[0] = f.R0[4] = f.R0[8] = f.R1[0] = f.R1[4] = f.R1[8] = 1.0;
        std::fill(std::begin(f.t0), std::end(f.t0), 0.0);
        std::fill(std::begin(f.t1), std::end(f.t1), 0.0);
        f.xyz = &xyz;
    }
    return fr;
}

// 20：位姿相同 → 两版格数相等、膨胀率 1、不拒绝
TEST(LaserPoseVoxelGateTest, IdenticalPosesGiveNoInflation) {
    const auto xyz = makeScatterPoints(20000);
    const auto fr = makeCoincidentFrames(8, xyz);
    LaserPoseVoxelGateConfig cfg;
    cfg.enabled = true;
    const auto rep = laserPoseVoxelGate(fr, 0.5, cfg);
    ASSERT_TRUE(rep.inflation.valid);
    EXPECT_EQ(rep.inflation.frames, 8u);
    EXPECT_EQ(rep.inflation.points, 160000u);
    EXPECT_GE(rep.inflation.voxLive, 16000u) << "随机散布点：格数≈点数（少量同格）";
    EXPECT_EQ(rep.inflation.voxOpt, rep.inflation.voxLive);
    EXPECT_DOUBLE_EQ(rep.inflation.ratio, 1.0);
    EXPECT_FALSE(rep.reject);
}

// 21：全帧同一个刚体变换（整片点云一起转 7°、平移 37/−12/6.5mm）→ 格数只在栅格重新对齐的
//     舍入内变化（±2%），不拒绝——门量的是帧间自洽，不是修正幅度
TEST(LaserPoseVoxelGateTest, GlobalRigidChangeIsNotInflation) {
    const auto xyz = makeScatterPoints(40000);
    auto fr = makeCoincidentFrames(6, xyz);
    const cv::Matx33d A = rotZ(7.0);
    for (LaserVoxelFrame& f : fr) {
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) f.R1[3 * r + c] = A(r, c);
        f.t1[0] = 37.3;
        f.t1[1] = -12.1;
        f.t1[2] = 6.5;
    }
    LaserPoseVoxelGateConfig cfg;
    cfg.enabled = true;
    const auto rep = laserPoseVoxelGate(fr, 0.5, cfg);
    ASSERT_TRUE(rep.inflation.valid);
    EXPECT_NEAR(rep.inflation.ratio, 1.0, 0.02);
    EXPECT_FALSE(rep.reject);
}

// 22：修正量逐帧递增（第 i 帧沿 x 挪 0.35·i mm）→ 各帧的点彼此错开，格数成倍膨胀（8 帧
//     约 3.8 倍）→ 拒绝；门关（缺省）＝不拒绝；上限放宽到 600% 也不拒绝
TEST(LaserPoseVoxelGateTest, FrameToFrameDriftInflatesAndRejects) {
    const auto xyz = makeScatterPoints(20000);
    auto fr = makeCoincidentFrames(8, xyz);
    for (size_t i = 0; i < fr.size(); ++i) fr[i].t1[0] = 0.35 * static_cast<double>(i);
    LaserPoseVoxelGateConfig cfg;
    cfg.enabled = true;
    const auto rep = laserPoseVoxelGate(fr, 0.5, cfg);
    ASSERT_TRUE(rep.inflation.valid);
    EXPECT_GE(rep.inflation.voxOpt, 3u * rep.inflation.voxLive);
    EXPECT_TRUE(rep.reject);
    cfg.enabled = false;
    EXPECT_FALSE(laserPoseVoxelGate(fr, 0.5, cfg).reject);
    cfg.enabled = true;
    cfg.maxInflate = 6.0;
    EXPECT_FALSE(laserPoseVoxelGate(fr, 0.5, cfg).reject);
}

// 23：原料点不足（少于 minPoints）→ 不判定（valid=false、不拒绝）；无激光帧同理
TEST(LaserPoseVoxelGateTest, TooFewPointsIsNotJudged) {
    const auto xyz = makeScatterPoints(1000);
    auto fr = makeCoincidentFrames(4, xyz);
    for (size_t i = 0; i < fr.size(); ++i) fr[i].t1[0] = 0.35 * static_cast<double>(i);
    LaserPoseVoxelGateConfig cfg;
    cfg.enabled = true;
    const auto rep = laserPoseVoxelGate(fr, 0.5, cfg);
    EXPECT_FALSE(rep.inflation.valid);
    EXPECT_FALSE(rep.reject);
    const auto none = laserPoseVoxelGate({}, 0.5, cfg);
    EXPECT_FALSE(none.inflation.valid);
    EXPECT_FALSE(none.reject);
}

// ============================================================================
// 261206 实时位姿下按 id 汇总标志点（marker_live_summary.h）：验收门拒绝优化位姿后的
// 标志点终版云。对象级接线见用例 28
// ============================================================================

/// 一帧观测：位姿＝恒等旋转＋平移 (tx,0,0)
FrameObs liveFrame(uint64_t id, double tx, std::vector<MarkerObs> obs) {
    FrameObs fo;
    fo.frameId = id;
    fo.t_init[0] = tx;
    fo.markerObs = std::move(obs);
    return fo;
}

MarkerObs liveObs(int gid, double x, double y, double z) {
    MarkerObs mo;
    mo.xyz[0] = x; mo.xyz[1] = y; mo.xyz[2] = z;
    mo.globalId = gid;
    return mo;
}

// 24：每个 id 一个点＝各轴中位数，按各帧实时位姿变换；匿名观测与非有限坐标不入；
//     spread＝观测到中位点距离的中位数；观测多的 id 在前
TEST(LiveMarkerSummaryTest, PerIdMedianWithLivePoses) {
    std::vector<FrameObs> fr;
    // id 7：帧 0（t=0）三条＋帧 1（t=10）两条 → 世界 x = {10, 10.4, 9.6, 20, 20.2}，中位 10.4
    fr.push_back(liveFrame(0, 0.0, {liveObs(7, 10.0, 0, 0), liveObs(7, 10.4, 0.5, 0),
                                    liveObs(7, 9.6, 0, 0), liveObs(-1, 500, 500, 500)}));
    fr.push_back(liveFrame(1, 10.0, {liveObs(7, 10.0, 0, 0), liveObs(7, 10.2, 0, 0),
                                     liveObs(7, std::numeric_limits<double>::quiet_NaN(), 0, 0)}));
    fr.push_back(liveFrame(2, 0.0, {liveObs(3, -4.0, 2.0, 6.0)}));     // id 3：仅一条
    const auto live = summarizeMarkersWithLivePoses(fr);
    ASSERT_EQ(live.size(), 2u);
    ASSERT_EQ(live[0].globalId, 7) << "观测多的在前";
    EXPECT_EQ(live[0].obsCount, 5u) << "匿名观测与非有限坐标不计";
    EXPECT_DOUBLE_EQ(live[0].X[0], 10.4);
    EXPECT_DOUBLE_EQ(live[0].X[1], 0.0);
    EXPECT_DOUBLE_EQ(live[0].X[2], 0.0);
    // 到中位点 (10.4,0,0) 的距离 {0.4, 0.5, 0.8, 9.6, 9.8} → 中位 0.8
    EXPECT_NEAR(live[0].spreadMm, 0.8, 1e-12);
    ASSERT_EQ(live[1].globalId, 3);
    EXPECT_EQ(live[1].obsCount, 1u);
    EXPECT_DOUBLE_EQ(live[1].X[0], -4.0);
    EXPECT_DOUBLE_EQ(live[1].X[1], 2.0);
    EXPECT_DOUBLE_EQ(live[1].X[2], 6.0);
    EXPECT_DOUBLE_EQ(live[1].spreadMm, 0.0);
}

// 25：观测数相同按 id 升序；帧间位姿不同（旋转＋平移）各按各的；偶数条取中间两个平均；
//     无带编号观测＝空
TEST(LiveMarkerSummaryTest, TiesByIdPerFramePoseAndEmpty) {
    FrameObs a, b;
    a.frameId = 0;                                    // 绕 z 转 90°，t=(1,2,3)
    a.R_init[0] = 0; a.R_init[1] = -1; a.R_init[3] = 1; a.R_init[4] = 0;
    a.t_init[0] = 1; a.t_init[1] = 2; a.t_init[2] = 3;
    a.markerObs = {liveObs(9, 1, 0, 0), liveObs(4, 1, 0, 0)};        // 世界 (1,3,3)
    b.frameId = 1;                                    // 恒等
    b.markerObs = {liveObs(9, 1, 0, 0), liveObs(4, 3, 0, 0)};        // 世界 (1,0,0)、(3,0,0)
    const auto live = summarizeMarkersWithLivePoses({a, b});
    ASSERT_EQ(live.size(), 2u);
    ASSERT_EQ(live[0].globalId, 4) << "观测数相同：id 小的在前";
    ASSERT_EQ(live[1].globalId, 9);
    EXPECT_DOUBLE_EQ(live[0].X[0], 2.0);              // {1, 3} → 2
    EXPECT_DOUBLE_EQ(live[0].X[1], 1.5);              // {3, 0} → 1.5
    EXPECT_DOUBLE_EQ(live[0].X[2], 1.5);
    EXPECT_DOUBLE_EQ(live[1].X[0], 1.0);
    EXPECT_DOUBLE_EQ(live[1].X[1], 1.5);
    EXPECT_DOUBLE_EQ(live[1].X[2], 1.5);
    EXPECT_TRUE(summarizeMarkersWithLivePoses({}).empty());
    FrameObs anon;
    anon.markerObs = {liveObs(-1, 1, 2, 3)};
    EXPECT_TRUE(summarizeMarkersWithLivePoses({anon}).empty()) << "只有匿名观测＝空";
}

#ifdef JMW_BUILD_CUDA
// 15：激光重放按来源帧排除——被删融合点＝帧 1 第 2 个原料点按实时位姿的世界位置 → 重放
//     收到的帧 1 原料不含它（其余保序）、帧 0 原样；未设排除集时逐帧原料原样
TEST(GlobalOptimObjectTest, LaserReplayExcludesDeletedVoxelSources) {
    const ScanScene scene = makeScanScene(2, 4, 1.5, 0.8);
    const std::vector<std::vector<float>> laser = {{1, 2, 3, 4, 5, 6},
                                                   {7, 8, 9, 10, 11, 12, 13, 14, 15}};
    FrameObsAccumulator acc(1 << 20);
    pushObs(acc, scene, laser);
    ASSERT_FALSE(acc.degradedLaser());

    // 对照：未设排除集 → 原料原样
    {
        GlobalOptimObject plain;
        FakeSceneFeed sf;
        FakeCloudRepo repo;
        PipelineDeps deps;
        deps.sceneFeed = &sf;
        deps.cloudRepo = &repo;
        ASSERT_TRUE(plain.configure(deps).success);
        auto log = std::make_shared<std::vector<FakeLaserReplay::Call>>();
        plain.attachTestLaserFuseFactory([log] { return makeFakeLaserReplay(log); });
        CancelToken cancel;
        ASSERT_TRUE(plain.run(acc, nullptr, cancel).success);
        ASSERT_EQ(log->size(), 2u);
        EXPECT_EQ((*log)[1].xyz, laser[1]);
    }

    GlobalOptimObject obj;
    FakeSceneFeed sf;
    FakeCloudRepo repo;
    PipelineDeps deps;
    deps.sceneFeed = &sf;
    deps.cloudRepo = &repo;
    ASSERT_TRUE(obj.configure(deps).success);
    auto log = std::make_shared<std::vector<FakeLaserReplay::Call>>();
    obj.attachTestLaserFuseFactory([log] { return makeFakeLaserReplay(log); });
    // 被删融合点＝帧 1 第 2 个原料点 (10,11,12) 按实时位姿（R_init/t_init）的世界位置
    const cv::Vec3d w = cv::Matx33d(scene.Rinit[1]) * cv::Vec3d(10, 11, 12) + scene.tinit[1];
    obj.setLaserEditExclusions({cv::Point3f(static_cast<float>(w[0]), static_cast<float>(w[1]),
                                            static_cast<float>(w[2]))});

    CancelToken cancel;
    const auto res = obj.run(acc, nullptr, cancel);
    ASSERT_TRUE(res.success) << res.message;
    const auto& out = obj.output();
    EXPECT_TRUE(out.laserReplayed);
    EXPECT_TRUE(out.gbaSuccess) << "小修正场景：验收门放行，优化位姿照用";
    ASSERT_EQ(log->size(), 2u);
    EXPECT_EQ((*log)[0].xyz, laser[0]) << "帧 0 不受影响";
    ASSERT_EQ((*log)[1].xyz.size(), 6u) << "帧 1：3 个原料点去掉 1 个";
    EXPECT_FLOAT_EQ((*log)[1].xyz[0], 7.f);
    EXPECT_FLOAT_EQ((*log)[1].xyz[2], 9.f);
    EXPECT_FLOAT_EQ((*log)[1].xyz[3], 13.f);
    EXPECT_FLOAT_EQ((*log)[1].xyz[5], 15.f);
}

// ============================================================================
// 261206 一致性门接线（人工「可以，按建议」）：40 帧共用同一批随机散布世界点（原料点按各帧
// 实时位姿反算到相机系）→ 实时位姿下各帧的点重合（格数≈点数）；假 GBA 的「修正」若让各帧
// 的点彼此错开，格数就成倍膨胀
// ============================================================================

/// s.nFrames 帧共用 nPts 个世界点（随机散布，同 makeScatterPoints）；返回各帧相机系原料点
std::vector<std::vector<float>> coincidentLaser(const ScanScene& s, int nPts) {
    const auto world = makeScatterPoints(nPts);
    std::vector<std::vector<float>> laser(s.nFrames);
    for (int i = 0; i < s.nFrames; ++i) {
        for (int k = 0; k < nPts; ++k) {
            const cv::Vec3d P(world[3 * k], world[3 * k + 1], world[3 * k + 2]);
            const cv::Vec3d q = cv::Matx33d(s.Rinit[i]).t() * (P - s.tinit[i]);
            laser[i].push_back(static_cast<float>(q[0]));
            laser[i].push_back(static_cast<float>(q[1]));
            laser[i].push_back(static_cast<float>(q[2]));
        }
    }
    return laser;
}

/// 假 GBA：mode 0＝第 i 帧沿世界 x 挪 0.35·i mm（帧间递增；40 帧最大 13.65mm——幅度门放行）；
///         mode 1＝全帧同一刚体变换（世界系绕 z 转 0.5° 再平移 (2,0,0)）
calib::GlobalBAResult fakeGbaWorldShift(const calib::GlobalBAInput& in, int mode) {
    calib::GlobalBAResult r;
    r.success = true;
    const cv::Matx33d A = rotZ(0.5);
    for (size_t i = 0; i < in.frames.size(); ++i) {
        calib::FramePose p;
        p.frameId = in.frames[i].frameId;
        if (mode == 0) {
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) p.R(a, b) = in.frames[i].R_init(a, b);
            p.t = in.frames[i].t_init + cv::Vec3d(0.35 * static_cast<double>(i), 0.0, 0.0);
        } else {
            const cv::Matx33d Rp = A * in.frames[i].R_init;
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) p.R(a, b) = Rp(a, b);
            p.t = A * in.frames[i].t_init + cv::Vec3d(2.0, 0.0, 0.0);
        }
        r.optimizedPoses.push_back(p);
    }
    return r;
}

// 25：一致性门开＋帧间递增的修正 → 拒绝：位姿＝初值、gbaSuccess=false、Degraded、1611；
//     重放收到的每帧位姿都是实时位姿（终版＝扫描中看到的点云）
TEST(GlobalOptimObjectTest, VoxelGateRejectsCorrectionThatInflatesCloud) {
    const ScanScene scene = makeScanScene(40, 4, 1.0, 0.5);
    FrameObsAccumulator acc(16 << 20);
    pushObs(acc, scene, coincidentLaser(scene, 20000));
    ASSERT_FALSE(acc.degradedLaser());

    GlobalOptimObject::Config cfg;
    cfg.laserPoseVoxelGate = true;
    cfg.laserVoxelSizeMm = 0.5f;
    GlobalOptimObject obj(cfg);
    FakeSceneFeed sf;
    FakeCloudRepo repo;
    EventCollector ev;
    PipelineDeps deps;
    deps.eventBus = &ev.bus;
    deps.sceneFeed = &sf;
    deps.cloudRepo = &repo;
    ASSERT_TRUE(obj.configure(deps).success);
    obj.attachTestGba([](const calib::GlobalBAInput& in, const calib::GlobalBAParams&) {
        return fakeGbaWorldShift(in, 0);
    });
    auto log = std::make_shared<std::vector<FakeLaserReplay::Call>>();
    obj.attachTestLaserFuseFactory([log] { return makeFakeLaserReplay(log); });

    CancelToken cancel;
    const auto res = obj.run(acc, nullptr, cancel);
    EXPECT_TRUE(res.success) << res.message;
    EXPECT_TRUE(res.isDegraded());
    const auto& out = obj.output();
    EXPECT_FALSE(out.gbaSuccess);
    EXPECT_EQ(out.quality, Scanner::QualityFlag::Degraded);
    EXPECT_NE(out.gbaMessage.find("膨胀"), std::string::npos) << out.gbaMessage;
    ASSERT_EQ(out.poses.size(), 40u);
    for (size_t i = 0; i < 40; ++i) {
        for (int k = 0; k < 9; ++k)
            EXPECT_DOUBLE_EQ(out.poses[i].R[k], scene.Rinit[i](k / 3, k % 3));
        for (int k = 0; k < 3; ++k) EXPECT_DOUBLE_EQ(out.poses[i].t[k], scene.tinit[i][k]);
    }
    EXPECT_TRUE(ev.hasCode(1611));
    EXPECT_FALSE(ev.hasCode(1605));
    ASSERT_EQ(log->size(), 40u);
    for (size_t i = 0; i < 40; ++i)
        for (int k = 0; k < 3; ++k)
            EXPECT_DOUBLE_EQ((*log)[i].T[k], scene.tinit[i][k]) << "重放用实时位姿，帧 " << i;
}

// 26：一致性门关（缺省）——同样的修正照用：gbaSuccess=true、位姿＝优化解、Normal、无 1611
TEST(GlobalOptimObjectTest, VoxelGateOffByDefaultKeepsOptimizedPoses) {
    const ScanScene scene = makeScanScene(40, 4, 1.0, 0.5);
    FrameObsAccumulator acc(16 << 20);
    pushObs(acc, scene, coincidentLaser(scene, 20000));
    ASSERT_FALSE(acc.degradedLaser());

    GlobalOptimObject obj;                                   // 缺省配置：门关
    FakeSceneFeed sf;
    FakeCloudRepo repo;
    EventCollector ev;
    PipelineDeps deps;
    deps.eventBus = &ev.bus;
    deps.sceneFeed = &sf;
    deps.cloudRepo = &repo;
    ASSERT_TRUE(obj.configure(deps).success);
    obj.attachTestGba([](const calib::GlobalBAInput& in, const calib::GlobalBAParams&) {
        return fakeGbaWorldShift(in, 0);
    });
    auto log = std::make_shared<std::vector<FakeLaserReplay::Call>>();
    obj.attachTestLaserFuseFactory([log] { return makeFakeLaserReplay(log); });

    CancelToken cancel;
    const auto res = obj.run(acc, nullptr, cancel);
    ASSERT_TRUE(res.success) << res.message;
    EXPECT_FALSE(res.isDegraded());
    const auto& out = obj.output();
    EXPECT_TRUE(out.gbaSuccess);
    EXPECT_EQ(out.quality, Scanner::QualityFlag::Normal);
    EXPECT_FALSE(ev.hasCode(1611));
    ASSERT_EQ(out.poses.size(), 40u);
    for (size_t i = 0; i < 40; ++i) {
        for (int k = 0; k < 3; ++k)
            EXPECT_NEAR(out.poses[i].t[k], scene.tinit[i][k] + (k == 0 ? 0.35 * i : 0.0), 1e-6)
                << "帧 " << i;
    }
    ASSERT_EQ(log->size(), 40u);
    for (size_t i = 0; i < 40; ++i)
        EXPECT_NEAR((*log)[i].T[0], scene.tinit[i][0] + 0.35 * i, 1e-6) << "重放用优化位姿";
}

// 27：一致性门开＋全帧同一刚体变换（格数不膨胀）→ 放行：位姿＝优化解、Normal、无 1611
TEST(GlobalOptimObjectTest, VoxelGatePassesRigidCorrection) {
    const ScanScene scene = makeScanScene(40, 4, 1.0, 0.5);
    FrameObsAccumulator acc(16 << 20);
    pushObs(acc, scene, coincidentLaser(scene, 20000));
    ASSERT_FALSE(acc.degradedLaser());

    GlobalOptimObject::Config cfg;
    cfg.laserPoseVoxelGate = true;
    cfg.laserVoxelSizeMm = 0.5f;
    GlobalOptimObject obj(cfg);
    FakeSceneFeed sf;
    FakeCloudRepo repo;
    EventCollector ev;
    PipelineDeps deps;
    deps.eventBus = &ev.bus;
    deps.sceneFeed = &sf;
    deps.cloudRepo = &repo;
    ASSERT_TRUE(obj.configure(deps).success);
    obj.attachTestGba([](const calib::GlobalBAInput& in, const calib::GlobalBAParams&) {
        return fakeGbaWorldShift(in, 1);
    });
    auto log = std::make_shared<std::vector<FakeLaserReplay::Call>>();
    obj.attachTestLaserFuseFactory([log] { return makeFakeLaserReplay(log); });

    CancelToken cancel;
    const auto res = obj.run(acc, nullptr, cancel);
    ASSERT_TRUE(res.success) << res.message;
    EXPECT_FALSE(res.isDegraded());
    const auto& out = obj.output();
    EXPECT_TRUE(out.gbaSuccess);
    EXPECT_EQ(out.quality, Scanner::QualityFlag::Normal);
    EXPECT_FALSE(ev.hasCode(1611));
    const cv::Matx33d A = rotZ(0.5);
    ASSERT_EQ(out.poses.size(), 40u);
    for (size_t i = 0; i < 40; ++i) {
        // 建模环节对恒定修正做多项式拟合带 1e-6° 量级的数值噪声——容差取 1e-4°
        EXPECT_LT(relAngleDeg(toMatx(out.poses[i]), A * scene.Rinit[i]), 1e-4) << "帧 " << i;
        for (int k = 0; k < 3; ++k)
            EXPECT_NEAR(out.poses[i].t[k], (A * scene.tinit[i] + cv::Vec3d(2.0, 0.0, 0.0))[k],
                        1e-6) << "帧 " << i;
    }
}

// ============================================================================
// 261206 被拒绝的优化位姿下，标志点终版云＝实时位姿逐 id 汇总。原口径走「GBA 失败兜底」
// 的 5mm 体素重放：把配准失败帧的匿名观测（globalId<0、位姿过期）一并摊进云——真机趟 4
// 得 378 点、趟 3 得 940 点，而真标志点只有 20 个。这份云经「末次快照落库」成为下一会话
// 的续扫基准，净化后超过 150 点即被判「脏账、零种子起步」——补片接不上
// ============================================================================

// 28：门拒绝 → 每个 id 恰一个点＝实时位姿下该 id 全部观测世界坐标的中位数（观测带 20%
//     的 26mm 粗差仍稳）；链断观测不入；已剔除 id 不回来
TEST(GlobalOptimObjectTest, RejectedPosesSummarizeMarkersPerId) {
    ScanScene scene = makeScanScene(40, 4, 0.0, 0.0);
    for (int i = 0; i < scene.nFrames; ++i) scene.tinit[i] = scene.tgt[i];   // 初值＝真值
    const auto laser = coincidentLaser(scene, 20000);
    FrameObsAccumulator acc(16 << 20);
    for (int i = 0; i < scene.nFrames; ++i) {
        FrameObs fo;
        fo.frameId = static_cast<uint64_t>(i);
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) fo.R_init[3 * r + c] = scene.Rinit[i](r, c);
        for (int k = 0; k < 3; ++k) fo.t_init[k] = scene.tinit[i][k];
        for (int k = 0; k < 4; ++k) {
            const cv::Vec3d X(scene.pts[k].x, scene.pts[k].y, scene.pts[k].z);
            cv::Vec3d local = scene.Rgt[i].t() * (X - scene.tgt[i]);
            if (i % 5 == 4)
                local += cv::Vec3d(15.0, -15.0, 15.0);    // 8/40 帧粗差（过期位姿）
            else
                local += cv::Vec3d(0.02 * (i % 3 - 1), -0.03 * (i % 2), 0.01 * (i % 5 - 2));
            MarkerObs mo;
            mo.xyz[0] = local(0); mo.xyz[1] = local(1); mo.xyz[2] = local(2);
            mo.globalId = k;
            fo.markerObs.push_back(mo);
        }
        if (i % 7 == 3) {                                // 链断观测：离所有真值点 >100mm
            const cv::Vec3d local =
                scene.Rgt[i].t() * (cv::Vec3d(80.0, 80.0, 80.0) - scene.tgt[i]);
            MarkerObs mo;
            mo.xyz[0] = local(0); mo.xyz[1] = local(1); mo.xyz[2] = local(2);
            mo.globalId = -1;
            fo.markerObs.push_back(mo);
        }
        acc.push(std::move(fo), laser[i]);
    }
    acc.excludeMarkerObs({1}, true);                     // 用户删除了 id=1 的标志点

    GlobalOptimObject::Config cfg;
    cfg.laserPoseVoxelGate = true;
    cfg.laserVoxelSizeMm = 0.5f;
    GlobalOptimObject obj(cfg);
    FakeSceneFeed sf;
    FakeCloudRepo repo;
    EventCollector ev;
    PipelineDeps deps;
    deps.eventBus = &ev.bus;
    deps.sceneFeed = &sf;
    deps.cloudRepo = &repo;
    ASSERT_TRUE(obj.configure(deps).success);
    obj.attachTestGba([](const calib::GlobalBAInput& in, const calib::GlobalBAParams&) {
        return fakeGbaWorldShift(in, 0);
    });
    auto log = std::make_shared<std::vector<FakeLaserReplay::Call>>();
    obj.attachTestLaserFuseFactory([log] { return makeFakeLaserReplay(log); });

    CancelToken cancel;
    const auto res = obj.run(acc, nullptr, cancel);
    ASSERT_TRUE(res.success) << res.message;
    const auto& out = obj.output();
    ASSERT_FALSE(out.gbaSuccess) << "一致性门应拒绝";
    ASSERT_TRUE(out.gbaMarkers.empty());
    ASSERT_EQ(out.markerCloud.size(), 3u) << "id 0/2/3 各一个；id 1 已剔除；链断观测不入";
    const int expect[3] = {0, 2, 3};
    bool seen[3] = {false, false, false};
    for (const auto& p : out.markerCloud) {
        int hit = -1;
        for (int a = 0; a < 3 && hit < 0; ++a) {
            const double dx = p.x - scene.pts[expect[a]].x;
            const double dy = p.y - scene.pts[expect[a]].y;
            const double dz = p.z - scene.pts[expect[a]].z;
            if (std::sqrt(dx * dx + dy * dy + dz * dz) < 0.06) hit = a;
        }
        ASSERT_GE(hit, 0) << "终版标志点不在任何未剔除的真值点 0.06mm 内: (" << p.x << ", "
                          << p.y << ", " << p.z << ")";
        EXPECT_FALSE(seen[hit]) << "同一个标志点出现两次";
        seen[hit] = true;
    }
}

#ifdef JMW_BUILD_CUDA
// 29：激光重放按「删除账」的定案水位排除（续采时定案的删除）：被删融合点 W 所在格只对
//     观测序号 < 水位的帧排除——帧 0、1（水位 2）原料里没有 W，帧 2（续采后重扫）照常有
TEST(GlobalOptimObjectTest, LaserReplayHonorsSealedLedgerWatermark) {
    const ScanScene scene = makeScanScene(3, 4, 1.0, 0.5);
    const cv::Vec3d W(10.20, 5.30, 60.40), V(80.25, -40.25, 30.25);   // W＝被删融合点；V＝别处
    std::vector<std::vector<float>> laser(3);
    for (int i = 0; i < 3; ++i)                         // 各帧相机系原料：W 与 V 按实时位姿反算
        for (const cv::Vec3d& P : {W, V}) {
            const cv::Vec3d q = cv::Matx33d(scene.Rinit[i]).t() * (P - scene.tinit[i]);
            laser[i].push_back(static_cast<float>(q[0]));
            laser[i].push_back(static_cast<float>(q[1]));
            laser[i].push_back(static_cast<float>(q[2]));
        }
    FrameObsAccumulator acc(1 << 20);
    pushObs(acc, scene, laser);
    ASSERT_FALSE(acc.degradedLaser());

    LaserEditLedger ledger;
    ledger.add({cv::Point3f(static_cast<float>(W[0]), static_cast<float>(W[1]),
                            static_cast<float>(W[2]))}, 2, 0.5f);

    GlobalOptimObject::Config cfg29;                    // 与账本同体素（生产口径：02 两侧同源）
    cfg29.laserVoxelSizeMm = 0.5f;
    GlobalOptimObject obj(cfg29);
    FakeSceneFeed sf;
    FakeCloudRepo repo;
    PipelineDeps deps;
    deps.sceneFeed = &sf;
    deps.cloudRepo = &repo;
    ASSERT_TRUE(obj.configure(deps).success);
    auto log = std::make_shared<std::vector<FakeLaserReplay::Call>>();
    obj.attachTestLaserFuseFactory([log] { return makeFakeLaserReplay(log); });
    obj.setLaserEditLedger(ledger);

    CancelToken cancel;
    ASSERT_TRUE(obj.run(acc, nullptr, cancel).success);
    ASSERT_EQ(log->size(), 3u);
    for (int i = 0; i < 3; ++i) {
        const std::vector<float> onlyV(laser[i].begin() + 3, laser[i].end());
        if (i < 2)
            EXPECT_EQ((*log)[i].xyz, onlyV) << "定案之前的帧 " << i << "：W 不参与重放";
        else
            EXPECT_EQ((*log)[i].xyz, laser[i]) << "定案之后重扫的帧 " << i << "：W 照常参与";
    }
}
#endif

// ============================================================================
// 261206 激光重放带法线（人工「带上法线」）。人工报「全局优化后激光点的光照没有了」：
// 扫描中的激光走 loadLaserPoints（视线法线头灯着色）；关闭会话后视图从仓库重载，走的是
// 不带着色的快照路径，且重放终版云没有法线。现让重放为每个融合点给出法线，定义与扫描中
// 一致：法线＝「点位置 − 采集它的那一帧的相机光心」方向（融合点＝体素格内首个原料点，
// 其光心即该帧位姿的 t，取修正后位姿）。

// ============================================================================
// 261220 终版点云来源＝TSDF 构网顶点（设计 docs/plans/2026-12-20-点云融合切换TSDF-design.md §5；
// 需 GPU 构网器，无 GPU 的机器自动跳过——汇报时须写明 SKIPPED 数）
// ============================================================================
static bool gpuFinalMeshAvailable() {
    static const bool ok = [] {
        jmw::livemesh::LiveMeshGpuBuilder probe(0.5f, 1, 0);
        return probe.healthy();
    }();
    return ok;
}

// 相机系 z=300mm 的平面网格（x,y∈[-6,6]，间距 step）——两帧同面，足够 InstantMesh 出网格
static std::vector<std::vector<float>> makePlaneFrames(double step) {
    std::vector<std::vector<float>> frames(2);
    for (int f = 0; f < 2; ++f) {
        for (double y = -6.0; y <= 6.0; y += step)
            for (double x = -6.0; x <= 6.0; x += step)
                frames[f].insert(frames[f].end(),
                                 {static_cast<float>(x), static_cast<float>(y), 300.0f});
    }
    return frames;
}

// 假 GBA：位姿＝初值（本组用例的初值即真值）
static void attachIdentityGba(GlobalOptimObject& obj) {
    obj.attachTestGba([](const calib::GlobalBAInput& in, const calib::GlobalBAParams&) {
        calib::GlobalBAResult r;
        r.success = true;
        for (const auto& f : in.frames) {
            calib::FramePose p;
            p.frameId = f.frameId;
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) p.R(a, b) = f.R_init(a, b);
            p.t = f.t_init;
            r.optimizedPoses.push_back(p);
        }
        return r;
    });
}

// 22（三期全切改写）：三级回退都不成形——数据 TSDF 提取为空（注入缝模拟）、Z6 对孤立点构不出网格
//     （261226 实测：5 个孤立点在数据 TSDF 里也会出 3 个零星表面点——「孤立点不成面」不成立，
//      所以「数据 TSDF 交白卷」这一级只能注入模拟）
//     → 来源＝未替换：点与法线皆空、质量 Degraded（02 据此保留会话层快照）
TEST(GlobalOptimObjectTest, FinalCloudKeepsSnapshotWhenNothingForms) {
    if (!gpuFinalMeshAvailable()) GTEST_SKIP() << "本机无可用 GPU 构网器";
    const ScanScene scene = makeScanScene(2, 4, 1.5, 0.8);
    std::vector<std::vector<float>> laser(1);
    laser[0] = {10.0f, 5.0f, 300.0f, 20.0f, -8.0f, 320.0f, -30.0f, 12.0f, 340.0f,
                45.5f, 30.25f, 310.0f, -60.0f, -45.0f, 330.0f};   // 5 个孤立点：不成面
    FrameObsAccumulator acc(1 << 20);
    pushObs(acc, scene, laser);
    ASSERT_FALSE(acc.degradedLaser());

    GlobalOptimObject::Config cfg;
    cfg.laserVoxelSizeMm = 0.5f;
    cfg.finalSourceLegacy = true;      // 261226 收工「TSDF 接 MC」：本用例验证 legacy 路径（Z6 收工重放仍构网）
    cfg.zgOrigFusionEnabled = true;
    cfg.zgOrigFusionUseGpu = true;
    cfg.zgOrigFusionCfg.grid = 0.5;
    cfg.zgOrigFusionOutPath =
        (std::filesystem::temp_directory_path() / "test_globaloptim_fallback_mesh.ply").string();
    GlobalOptimObject obj(cfg);
    FakeSceneFeed sf;
    FakeCloudRepo repo;
    PipelineDeps deps;
    deps.sceneFeed = &sf;
    deps.cloudRepo = &repo;
    EventCollector ev;
    deps.eventBus = &ev.bus;
    ASSERT_TRUE(obj.configure(deps).success);
    attachIdentityGba(obj);
    obj.attachTestLaserFuseFactory([] {
        auto* f = new FakeLaserReplay(std::make_shared<std::vector<FakeLaserReplay::Call>>());
        f->useFed = false;      // 提取为空
        return std::unique_ptr<ILaserReplayFuse>(f);
    });
    CancelToken cancel;
    const auto res = obj.run(acc, nullptr, cancel);
    ASSERT_TRUE(res.success) << res.message;
    const auto& out = obj.output();
    ASSERT_TRUE(out.laserReplayed);
    EXPECT_TRUE(out.zgOrigVertsOcv.empty()) << "前提：孤立点构不出网格";
    EXPECT_TRUE(ev.hasCode(1609)) << "未替换时复用 1609 上报一次（不新增事件码）";
    EXPECT_EQ(out.finalCloudSource, FinalCloudSource::None);
    EXPECT_FALSE(out.finalCloudReason.empty());
    EXPECT_TRUE(out.laserXyzFinal.empty()) << "未替换：02 保留会话层快照";
    EXPECT_TRUE(out.laserNrmFinal.empty());
    EXPECT_EQ(out.quality, Scanner::QualityFlag::Degraded);
}

// 24：收工定档——预算装不下请求格长时，重放表（与 Z6）拿到更粗格长，终版点云仍由数据 TSDF 重放出
//     平面 x,y∈[-6,6] 间距 0.25：0.5 mm 槽数 >1000（约 1,400），1.0 mm 槽数约 392
TEST(GlobalOptimObjectTest, FinalTsdfGridAutoFitCoarsensWhenOverBudget) {
    if (!gpuFinalMeshAvailable()) GTEST_SKIP() << "本机无可用 GPU 构网器";
    struct RunOut { double gridMm; size_t points; FinalCloudSource src; };
    auto runWith = [&](bool autoFit, long long budget) {
        const ScanScene scene = makeScanScene(2, 4, 0.0, 0.0);
        FrameObsAccumulator acc(1 << 20);
        pushObs(acc, scene, makePlaneFrames(0.25));
        GlobalOptimObject::Config cfg;
        cfg.laserVoxelSizeMm = 0.5f;
        cfg.zgOrigFusionEnabled = true;
        cfg.zgOrigFusionUseGpu = true;
        cfg.zgOrigFusionCfg.grid = 0.5;
        cfg.zgOrigFusionAutoFitGrid = autoFit;
        cfg.zgOrigFusionGridBudgetSlots = budget;
        cfg.finalSourceLegacy = true;  // 261226 收工「TSDF 接 MC」：legacy 路径（数据 TSDF 重放出终版点云）
        cfg.zgOrigFusionOutPath =
            (std::filesystem::temp_directory_path() / "test_globaloptim_autofit_mesh.ply").string();
        GlobalOptimObject obj(cfg);
        FakeSceneFeed sf;
        FakeCloudRepo repo;
        PipelineDeps deps;
        deps.sceneFeed = &sf;
        deps.cloudRepo = &repo;
        EXPECT_TRUE(obj.configure(deps).success);
        attachIdentityGba(obj);
        CancelToken cancel;
        EXPECT_TRUE(obj.run(acc, nullptr, cancel).success);
        RunOut out;
        out.gridMm = obj.output().finalTsdfGridMm;
        out.points = obj.output().laserXyzFinal.size() / 3;
        out.src = obj.output().finalCloudSource;
        std::error_code ec;
        std::filesystem::remove(cfg.zgOrigFusionOutPath, ec);
        return out;
    };
    const RunOut ref = runWith(false, 45000000LL);     // 定档关：按请求格长 0.5 建
    EXPECT_DOUBLE_EQ(ref.gridMm, 0.5);
    EXPECT_EQ(ref.src, FinalCloudSource::TsdfReplay) << "终版由数据 TSDF 重放出";

    const RunOut fit = runWith(true, 45000000LL);      // 定档开但预算充裕：保持 0.5
    EXPECT_DOUBLE_EQ(fit.gridMm, 0.5);
    EXPECT_EQ(fit.points, ref.points);
    EXPECT_EQ(fit.src, FinalCloudSource::TsdfReplay);

    const RunOut coarse = runWith(true, 1000);         // 预算 1000：0.5 装不下 → 1.0
    EXPECT_DOUBLE_EQ(coarse.gridMm, 1.0);
    EXPECT_EQ(coarse.src, FinalCloudSource::TsdfReplay) << "定档后终版仍由数据 TSDF 重放出，格长随定档变粗";
    EXPECT_LT(coarse.points, ref.points) << "格长更粗 → 表面点更少";
    EXPECT_GT(coarse.points, 0u);
}

// 261226 三期全切：终版点云＝收工重放里数据 TSDF 重放表的零交叉表面点（真适配器，CUDA）
// 18：两帧同一平面（相机系 z=300，间距 0.25）——点落在平面上；法线＝框架算的视线法线；
//     Z6 关时重放表取请求格长、不出任何网格产物
TEST(GlobalOptimObjectTest, TsdfReplayExtractsSurfaceWithViewNormals) {
    if (!gpuFinalMeshAvailable()) GTEST_SKIP() << "本机无可用 GPU";
    const ScanScene scene = makeScanScene(2, 4, 0.0, 0.0);
    FrameObsAccumulator acc(1 << 20);
    pushObs(acc, scene, makePlaneFrames(0.25));
    ASSERT_FALSE(acc.degradedLaser());

    GlobalOptimObject::Config cfg;
    cfg.laserVoxelSizeMm = 0.5f;
    cfg.zgOrigFusionCfg.grid = 0.5;                 // Z6 关：重放表取请求格长
    cfg.finalSourceLegacy = true;                   // 261226 收工「TSDF 接 MC」：legacy 路径（数据 TSDF 重放出终版点云）
    GlobalOptimObject obj(cfg);
    FakeSceneFeed sf;
    FakeCloudRepo repo;
    PipelineDeps deps;
    deps.sceneFeed = &sf;
    deps.cloudRepo = &repo;
    ASSERT_TRUE(obj.configure(deps).success);
    attachIdentityGba(obj);

    CancelToken cancel;
    const auto res = obj.run(acc, nullptr, cancel);
    ASSERT_TRUE(res.success) << res.message;
    const auto& out = obj.output();
    ASSERT_TRUE(out.laserReplayed);
    EXPECT_EQ(out.finalCloudSource, FinalCloudSource::TsdfReplay) << out.finalCloudReason;
    EXPECT_DOUBLE_EQ(out.finalTsdfGridMm, 0.5);
    ASSERT_GE(out.laserXyzFinal.size() / 3, 100u) << "平面 12×12mm／0.5mm 格：表面点应在数百量级";
    ASSERT_EQ(out.laserNrmFinal.size(), out.laserXyzFinal.size());
    for (size_t i = 0; i + 2 < out.laserXyzFinal.size(); i += 3) {
        const cv::Vec3f p(out.laserXyzFinal[i], out.laserXyzFinal[i + 1], out.laserXyzFinal[i + 2]);
        const cv::Vec3f n(out.laserNrmFinal[i], out.laserNrmFinal[i + 1], out.laserNrmFinal[i + 2]);
        EXPECT_NEAR(p[2], 300.0f, 0.3f) << "表面点落在平面上（半格内；点 " << i / 3 << "）";
        EXPECT_NEAR(cv::norm(n), 1.0f, 1e-4f) << "单位法线（点 " << i / 3 << "）";
        EXPECT_GT(n.dot(-p), 0.9f * cv::norm(p)) << "朝相机侧（点 " << i / 3 << "）";
    }
    EXPECT_TRUE(out.zgOrigVertsOcv.empty()) << "Z6 关：不出网格产物";
    EXPECT_FALSE(out.zgOrigMeshGenerated);
}

// 30：三级回退链（经逐帧注入缝）——① 假重放交出点 → 数据 TSDF 重放；② 交不出点、Z6 构网成形 →
//     Z6 顶点（逐位）；③ 交不出点、Z6 关 → 未替换（点与法线皆空）
TEST(GlobalOptimObjectTest, FinalCloudChainTsdfReplayThenZ6ThenSnapshot) {
    if (!gpuFinalMeshAvailable()) GTEST_SKIP() << "本机无可用 GPU 构网器（第②级需要）";
    const ScanScene scene = makeScanScene(2, 4, 0.0, 0.0);
    const auto laser = makePlaneFrames(0.25);
    struct RunOut { FinalCloudSource src; std::vector<float> xyz, nrm, z6; };
    auto runWith = [&](bool z6On, std::vector<float> fakeOut) {
        FrameObsAccumulator acc(1 << 20);
        pushObs(acc, scene, laser);
        GlobalOptimObject::Config cfg;
        cfg.laserVoxelSizeMm = 0.5f;
        cfg.zgOrigFusionEnabled = z6On;
        cfg.zgOrigFusionUseGpu = z6On;
        cfg.finalSourceLegacy = true;               // 261226 收工「TSDF 接 MC」：三级链的 Z6 一级只在 legacy 模式可达
        cfg.zgOrigFusionCfg.grid = 0.5;
        cfg.zgOrigFusionOutPath =
            (std::filesystem::temp_directory_path() / "test_globaloptim_chain_mesh.ply").string();
        GlobalOptimObject obj(cfg);
        FakeSceneFeed sf;
        FakeCloudRepo repo;
        PipelineDeps deps;
        deps.sceneFeed = &sf;
        deps.cloudRepo = &repo;
        EXPECT_TRUE(obj.configure(deps).success);
        attachIdentityGba(obj);
        obj.attachTestLaserFuseFactory([fakeOut] {
            auto* f = new FakeLaserReplay(std::make_shared<std::vector<FakeLaserReplay::Call>>());
            f->outXyz = fakeOut;
            f->useFed = false;   // 本用例要自己控制「交不交得出点」
            return std::unique_ptr<ILaserReplayFuse>(f);
        });
        CancelToken cancel;
        EXPECT_TRUE(obj.run(acc, nullptr, cancel).success);
        RunOut o;
        o.src = obj.output().finalCloudSource;
        o.xyz = obj.output().laserXyzFinal;
        o.nrm = obj.output().laserNrmFinal;
        o.z6 = obj.output().zgOrigVertsOcv;
        std::error_code ec;
        std::filesystem::remove(cfg.zgOrigFusionOutPath, ec);
        return o;
    };
    // ① 假重放交出 3 个点 → 主选成形即取主选，法线＝视线法线（光心 (0,0,0)／(0.6,0.2,0)）
    const std::vector<float> three = {0, 0, 300, 10, 0, 300, 0, 10, 300};
    const RunOut a = runWith(false, three);
    EXPECT_EQ(a.src, FinalCloudSource::TsdfReplay);
    EXPECT_EQ(a.xyz, three);
    ASSERT_EQ(a.nrm.size(), three.size());
    for (size_t i = 0; i + 2 < a.nrm.size(); i += 3) {
        const cv::Vec3f n(a.nrm[i], a.nrm[i + 1], a.nrm[i + 2]);
        const cv::Vec3f p(a.xyz[i], a.xyz[i + 1], a.xyz[i + 2]);
        EXPECT_NEAR(cv::norm(n), 1.0f, 1e-5f);
        EXPECT_GT(n.dot(-p), 0.99f * cv::norm(p)) << "朝最近光心（点 " << i / 3 << "）";
    }
    // ② 交不出点、Z6 构网成形 → Z6 顶点（逐位），法线与点对齐
    const RunOut b = runWith(true, {});
    EXPECT_EQ(b.src, FinalCloudSource::Z6Vertices);
    ASSERT_FALSE(b.z6.empty()) << "前提：平面构得出网格";
    EXPECT_EQ(b.xyz, b.z6) << "回退取 Z6 构网顶点（逐位）";
    EXPECT_EQ(b.nrm.size(), b.xyz.size());
    // ③ 交不出点、Z6 关 → 未替换
    const RunOut c = runWith(false, {});
    EXPECT_EQ(c.src, FinalCloudSource::None);
    EXPECT_TRUE(c.xyz.empty());
    EXPECT_TRUE(c.nrm.empty());
}

// ============================================================================
// 261226 收工「TSDF 接 MC」（设计 docs/plans/2026-12-26-收工TSDF接MC出点云-design.md §6）：
// 缺省（mc 模式）＝带截断带 TSDF＋经典 Marching Cubes 出网格，顶点为终版点云；Z6 收工重放让位。
// 旧行为的用例（22／24／18／30）显式设 finalSourceLegacy=true，守着回退开关那条路径。
// ============================================================================

// 缺省值＝人工裁定：mc 模式、minHitFrames 2、带内体系数 1.5（261226 真机实测定）、落盘 artifacts/tsdf_mc_mesh.ply；
// 降档兜底阈值 0.9（不是算子缺省 0.6——见 GlobalOptimObject::Config 注）
TEST(GlobalOptimObjectTest, ConfigDefaultsForShellMc) {
    GlobalOptimObject::Config cfg;
    EXPECT_FALSE(cfg.finalSourceLegacy);
    EXPECT_TRUE(cfg.shellMcEnabled);
    EXPECT_FLOAT_EQ(cfg.shellMcTruncFactor, 2.0f);
    EXPECT_FLOAT_EQ(cfg.shellMcLateralFactor, 1.5f);
    EXPECT_EQ(cfg.shellMcMinHitFrames, 2);
    EXPECT_FLOAT_EQ(cfg.shellMcMinWeight, 0.25f);
    EXPECT_DOUBLE_EQ(cfg.shellMcRegridLoad, 0.90);
    EXPECT_FLOAT_EQ(cfg.shellMcCornerRayGateDot, -0.5f);
    EXPECT_DOUBLE_EQ(cfg.tsdfBandFactor, 1.5) << "261226 真机实测：在用槽／带内估算≈0.61，2.5→1.5";
    EXPECT_EQ(cfg.shellMcOutPath, "artifacts/tsdf_mc_mesh.ply");
}

// 31：mc 模式（真适配器，CUDA）——两帧同一平面（相机系 z=300，间距 0.25）：终版点云＝MC 网格顶点，
//     法线＝框架算的视线法线；显示通道拿到的是同一张网格（顶点与终版点云逐点相同——只抽一次壳）；
//     zg_orig_fusion.enabled=true 的含义＝收工落盘 MC 网格（路径取 tsdf_shell_mc.outPath）
TEST(GlobalOptimObjectTest, McModeFinalCloudIsMeshVertices) {
    if (!gpuFinalMeshAvailable()) GTEST_SKIP() << "本机无可用 GPU";
    const ScanScene scene = makeScanScene(2, 4, 0.0, 0.0);
    FrameObsAccumulator acc(1 << 20);
    pushObs(acc, scene, makePlaneFrames(0.25));
    ASSERT_FALSE(acc.degradedLaser());

    GlobalOptimObject::Config cfg;
    cfg.laserVoxelSizeMm = 0.5f;
    cfg.zgOrigFusionCfg.grid = 0.5;
    cfg.zgOrigFusionEnabled = true;                 // mc 模式下＝收工落盘 MC 网格
    cfg.shellMcOutPath =
        (std::filesystem::temp_directory_path() / "test_globaloptim_mc_mesh.ply").string();
    GlobalOptimObject obj(cfg);
    FakeSceneFeed sf;
    FakeCloudRepo repo;
    PipelineDeps deps;
    deps.sceneFeed = &sf;
    deps.cloudRepo = &repo;
    ASSERT_TRUE(obj.configure(deps).success);
    attachIdentityGba(obj);

    CancelToken cancel;
    const auto res = obj.run(acc, nullptr, cancel);
    ASSERT_TRUE(res.success) << res.message;
    const auto& out = obj.output();
    ASSERT_TRUE(out.laserReplayed);
    ASSERT_EQ(out.finalCloudSource, FinalCloudSource::McVertices) << out.finalCloudReason;
    EXPECT_TRUE(out.finalCloudReason.empty());
    EXPECT_DOUBLE_EQ(out.finalTsdfGridMm, 0.5) << "小件：0.5 mm 请求原样采用";
    ASSERT_GE(out.laserXyzFinal.size() / 3, 100u) << "平面 24×24mm／0.5mm 格：顶点应在数百量级";
    ASSERT_EQ(out.laserNrmFinal.size(), out.laserXyzFinal.size());
    for (size_t i = 0; i + 2 < out.laserXyzFinal.size(); i += 3) {
        const cv::Vec3f p(out.laserXyzFinal[i], out.laserXyzFinal[i + 1], out.laserXyzFinal[i + 2]);
        const cv::Vec3f n(out.laserNrmFinal[i], out.laserNrmFinal[i + 1], out.laserNrmFinal[i + 2]);
        EXPECT_NEAR(p[2], 300.0f, 0.3f) << "顶点落在平面上（半格内；点 " << i / 3 << "）";
        EXPECT_NEAR(cv::norm(n), 1.0f, 1e-4f) << "单位法线（点 " << i / 3 << "）";
        EXPECT_GT(n.dot(-p), 0.9f * cv::norm(p)) << "朝相机侧（点 " << i / 3 << "）";
        EXPECT_LE(std::fabs(p[0]), 6.5f) << "不外推：顶点不超出数据范围";
        EXPECT_LE(std::fabs(p[1]), 6.5f) << "不外推：顶点不超出数据范围";
    }
    // 显示通道＝同一张网格
    EXPECT_EQ(out.zgOrigMeshVerts, out.laserXyzFinal.size() / 3);
    EXPECT_EQ(out.zgOrigVertsOcv, out.laserXyzFinal) << "显示的顶点与终版点云逐点相同";
    ASSERT_FALSE(out.zgOrigTrisOcv.empty());
    EXPECT_EQ(out.zgOrigMeshTris, out.zgOrigTrisOcv.size() / 3);
    for (uint32_t v : out.zgOrigTrisOcv) EXPECT_LT(v, out.zgOrigMeshVerts) << "三角索引不越界";
    // 落盘：MC 网格写到 tsdf_shell_mc.outPath
    EXPECT_TRUE(out.zgOrigMeshGenerated);
    EXPECT_EQ(out.zgOrigMeshPath, cfg.shellMcOutPath);
    {
        std::error_code ec;
        const auto sz = std::filesystem::file_size(cfg.shellMcOutPath, ec);
        EXPECT_FALSE(ec) << "落盘文件存在";
        EXPECT_GT(sz, 0u);
        std::filesystem::remove(cfg.shellMcOutPath, ec);
    }
    EXPECT_EQ(out.quality, Scanner::QualityFlag::Normal);
}

// 32：mc 模式下 Z6 收工重放让位（逐帧注入缝，免 GPU）——① 假重放交出顶点 → 来源＝McVertices；
//     ② 交不出 → 未替换：即使 Z6 开着也不构 Z6（legacy 模式下同一批点 Z6 构得出网格，见用例 30 ②）
TEST(GlobalOptimObjectTest, McModeChainNeverBuildsZ6) {
    const ScanScene scene = makeScanScene(2, 4, 0.0, 0.0);
    const auto laser = makePlaneFrames(0.25);
    struct RunOut {
        FinalCloudSource src; std::string reason;
        std::vector<float> xyz, z6; std::vector<uint32_t> z6t; bool meshGenerated;
    };
    auto runWith = [&](std::vector<float> fakeOut) {
        FrameObsAccumulator acc(1 << 20);
        pushObs(acc, scene, laser);
        GlobalOptimObject::Config cfg;
        cfg.laserVoxelSizeMm = 0.5f;
        cfg.zgOrigFusionEnabled = true;             // Z6 开：mc 模式下也不该构
        cfg.zgOrigFusionUseGpu = true;
        cfg.zgOrigFusionCfg.grid = 0.5;
        GlobalOptimObject obj(cfg);
        FakeSceneFeed sf;
        FakeCloudRepo repo;
        PipelineDeps deps;
        deps.sceneFeed = &sf;
        deps.cloudRepo = &repo;
        EXPECT_TRUE(obj.configure(deps).success);
        attachIdentityGba(obj);
        obj.attachTestLaserFuseFactory([fakeOut] {
            auto* f = new FakeLaserReplay(std::make_shared<std::vector<FakeLaserReplay::Call>>());
            f->outXyz = fakeOut;
            f->useFed = false;                      // 本用例自己控制「交不交得出网格顶点」
            return std::unique_ptr<ILaserReplayFuse>(f);
        });
        CancelToken cancel;
        EXPECT_TRUE(obj.run(acc, nullptr, cancel).success);
        RunOut o;
        const auto& out = obj.output();
        o.src = out.finalCloudSource;
        o.reason = out.finalCloudReason;
        o.xyz = out.laserXyzFinal;
        o.z6 = out.zgOrigVertsOcv;
        o.z6t = out.zgOrigTrisOcv;
        o.meshGenerated = out.zgOrigMeshGenerated;
        return o;
    };
    // ① 假重放交出 3 个顶点 → 主选成形即取主选（来源记 McVertices），原因空
    const std::vector<float> three = {0, 0, 300, 10, 0, 300, 0, 10, 300};
    const RunOut a = runWith(three);
    EXPECT_EQ(a.src, FinalCloudSource::McVertices);
    EXPECT_EQ(a.xyz, three);
    EXPECT_TRUE(a.reason.empty());
    // ② 交不出 → 未替换；Z6 开着也不构网（让位）
    const RunOut b = runWith({});
    EXPECT_EQ(b.src, FinalCloudSource::None);
    EXPECT_TRUE(b.xyz.empty());
    EXPECT_NE(b.reason.find("抽壳无产出"), std::string::npos) << b.reason;
    EXPECT_TRUE(b.z6.empty()) << "mc 模式：Z6 收工重放让位";
    EXPECT_TRUE(b.z6t.empty());
    EXPECT_FALSE(b.meshGenerated);
}

// 33：mc 模式关掉收工 TSDF＋MC（config tsdf_shell_mc.enabled=false）→ 不建表，终版走回退链
//     （保留会话层快照、质量 Degraded、1609 一次），原因写明「已关闭」；Z6 开着也不接管
TEST(GlobalOptimObjectTest, McModeDisabledFallsBackToSnapshot) {
    const ScanScene scene = makeScanScene(2, 4, 0.0, 0.0);
    FrameObsAccumulator acc(1 << 20);
    pushObs(acc, scene, makePlaneFrames(0.25));
    ASSERT_FALSE(acc.degradedLaser());
    GlobalOptimObject::Config cfg;
    cfg.laserVoxelSizeMm = 0.5f;
    cfg.zgOrigFusionCfg.grid = 0.5;
    cfg.zgOrigFusionEnabled = true;                 // Z6 开：mc 模式下不接管
    cfg.zgOrigFusionUseGpu = true;
    cfg.shellMcEnabled = false;
    GlobalOptimObject obj(cfg);
    FakeSceneFeed sf;
    FakeCloudRepo repo;
    PipelineDeps deps;
    deps.sceneFeed = &sf;
    deps.cloudRepo = &repo;
    EventCollector ev;
    deps.eventBus = &ev.bus;
    ASSERT_TRUE(obj.configure(deps).success);
    attachIdentityGba(obj);
    CancelToken cancel;
    const auto res = obj.run(acc, nullptr, cancel);
    ASSERT_TRUE(res.success) << res.message;
    const auto& out = obj.output();
    ASSERT_TRUE(out.laserReplayed);
    EXPECT_EQ(out.finalCloudSource, FinalCloudSource::None);
    EXPECT_NE(out.finalCloudReason.find("已关闭"), std::string::npos) << out.finalCloudReason;
    EXPECT_TRUE(out.laserXyzFinal.empty()) << "未替换：02 保留会话层快照";
    EXPECT_TRUE(out.laserNrmFinal.empty());
    EXPECT_TRUE(out.zgOrigVertsOcv.empty()) << "Z6 让位：mc 模式下不构 Z6";
    EXPECT_FALSE(out.zgOrigMeshGenerated);
    EXPECT_EQ(out.quality, Scanner::QualityFlag::Degraded);
    EXPECT_TRUE(ev.hasCode(1609)) << "未替换时复用 1609 上报一次";
}
#endif
