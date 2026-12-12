// zfo_api.cpp — 【261130 原版复刻引擎 ZFO】总装实现。各步对应原版地址见 zfo_api.h 与各模块文件头。
#include "zfo/zfo_api.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>

#include "zfo/zfo_stages.h"

namespace zfo {

namespace {
constexpr double kPi = 3.141592653589793;
}

float ZGOrigFusion::DeriveCoef(double g) {
    // 审核报告 §2.7：模式 O[0]∈{0,2}：g>0.2 取 max(2−g, O[0xB4]=0.7)；否则 clamp(0.5533·g^−0.611, 0.7, 4.5)
    if (g > 0.2) return static_cast<float>(std::max(2.0 - g, 0.7));
    const double c = 0.5533 * std::pow(g, -0.611);
    return static_cast<float>(std::min(4.5, std::max(0.7, c)));
}

float ZGOrigFusion::DeriveWIn(double g) {
    // 审核报告 §2.7（D＝clamp(O[0xB0],0,100)；本引擎不暴露该选项，按默认 50）：
    //   0.3≤g：min(1, 2·D·0.01·g)＝min(1, g)；
    //   g<0.3：V/2，V＝D²·(0.0004g−0.0004g²−0.0001)＋D·(0.0466g²−0.051g＋0.0236)＋clamp(−0.015·ln(·)−0.0151, 0, 0.1)。
    // 对数的自变量被反编译器省略；该项落在 [0, 0.1]，对结果的影响 ≤0.05。这里取 0（＝原版值的下界），多项式部分照公式
    // （D＝50 时即 1.33g²−1.55g＋0.93）。产线格子 0.5 不走这一支。（261201 更正：此前写成「g 的一半」，与公式不符。）
    if (g >= 0.3) return static_cast<float>(std::min(1.0, std::max(0.0, g)));
    const double D = 50.0;
    const double v = D * D * (0.0004 * g - 0.0004 * g * g - 0.0001) + D * (0.0466 * g * g - 0.051 * g + 0.0236);
    return static_cast<float>(std::min(1.0, std::max(0.0, 0.5 * v)));
}

ZGOrigFusion::ZGOrigFusion(const OrigFusionConfig& cfg)
    : cfg_(cfg), hash_(1200000u, !cfg.allocAllBlocks) {
    threads_ = cfg.threads > 0 ? cfg.threads : int(std::thread::hardware_concurrency());
    if (threads_ <= 0) threads_ = 1;
    grid_ = static_cast<float>(std::max(cfg.grid, 0.05));                 // EXE：SetGrid(max(g, 0.05))
    coef_ = DeriveCoef(grid_);
    wIn_ = DeriveWIn(grid_);
    o18sq_ = cfg.neighborDist * cfg.neighborDist;                        // Impl+0x14＝O[0x18]²
    winR2_ = (grid_ * grid_) * 0.75f;                                    // Impl+0x1C
    invO34_ = static_cast<float>(1.0 / static_cast<double>(cfg.opt34));  // 线程记录 +0x38
    invGrid_ = static_cast<float>(1.0 / static_cast<double>(grid_));     // 参数对象 +0x1C
    wparam_ = wIn_;                                                      // Impl+0x0C 初值＝Impl+0x10
    ClearAll();
}

ZGOrigFusion::~ZGOrigFusion() = default;

void ZGOrigFusion::ClearAll() {
    frameCount_ = 0;
    firstFrame_ = true;
    lastRan_ = false;
    wparam_ = wIn_;
    radius2_ = 0.0f;
    s2Mean_ = 0.0f;
    cur_ = Pose{};
    prev_ = Pose{};
    cam_[0] = cam_[1] = cam_[2] = 0.0f;
    lastRecs_.clear();
    prevRecs_.clear();
    lastCounts_.clear();
    prevCounts_.clear();
    prevIndex_.clear();
    lastStats_ = IntegrateStats{};
    store_.Clear();
    hash_.Reset();
    pool_.Reset();                                           // 【261201】新会话：积分池回到初态
}

void ZGOrigFusion::Stage4(int n) {
    // 参数对象【0x1807EA930】
    SplatParams P = MakeSplatParams(grid_, coef_, wparam_, radius2_, o18sq_, cfg_.opt34, n, cfg_.windowScale);
    const std::vector<Range> parts = Partition(n, threads_);
    lastRecs_.clear();
    lastCounts_.assign(size_t(threads_), 0);
    std::vector<Obs> all;
    std::vector<CornerRecord> corners;
    for (int t = 0; t < threads_; ++t) {
        const Range& r = parts[size_t(t)];
        if (r.chunk <= 0) continue;
        const std::vector<SegmentRecord> segs = SplatSegments(world_.data() + r.begin, T3_.data() + 3 * r.begin, S_.data(),
                                                              bufZ_.data() + r.begin, bufR2_.data() + r.begin, r.begin, r.chunk, n, P);
        ContextPipeline pipe(P);
        for (const SegmentRecord& sg : segs) {
            corners = SplatCorners(sg, P);
            pipe.AddSegment(sg, corners);
        }
        pipe.Finish();
        const std::vector<Obs>& recs = pipe.records();
        lastCounts_[size_t(t)] = int32_t(recs.size());
        all.insert(all.end(), recs.begin(), recs.end());
    }
    lastRecs_.swap(all);
    (void)invGrid_;
}

bool ZGOrigFusion::InsertFrames(Pnf* pts, int n, const double pose16[16]) {
    if (n <= 0 || !pts) { ++frameCount_; lastRan_ = false; return false; }
    // ---- 前处理（变换前的传感器系点）【0x1807AE250】----
    wparam_ = PreprocessWparam(pts, n, wIn_, wparam_);
    Pose cur;
    std::memcpy(cur.m, pose16, sizeof(cur.m));
    cur_ = cur;
    // ---- 关键帧门【0x1807F6D63～E14】----
    const bool gate = KeyframeGate(cur, prev_, grid_, cfg_.keyframeDivisor, cfg_.keyframeAngleDeg);
    ++frameCount_;
    lastRan_ = gate;
    bool haveJob = false;                                   // 线程 B 的作业块是否有效（首帧为空）
    if (gate) {
        // ---- 阶段 1～3 ----
        bufZ_.resize(size_t(n));
        bufR2_.resize(size_t(n));
        Stage1Transform(pts, n, cur, cfg_.focal, cfg_.camW, cfg_.camH, bufZ_.data(), bufR2_.data());
        world_.assign(pts, pts + n);
        const std::vector<Range> parts = Partition(n, threads_);
        T_.assign(size_t(3) * n, 0.0f);
        S_.assign(size_t(n), 0.0f);
        std::vector<Stage2Result> partials;
        for (const Range& r : parts)
            partials.push_back(Stage2Neighbours(world_.data() + r.begin, r.begin, r.chunk, n, o18sq_, T_.data() + 3 * r.begin, S_.data() + r.begin));
        radius2_ = Stage2Reduce(partials, cfg_.radiusFactor, &s2Mean_);
        T3_.assign(size_t(3) * n, 0.0f);
        for (const Range& r : parts) Stage3Smooth(T_.data(), S_.data(), r.begin, r.chunk, n, T3_.data() + 3 * r.begin);
        // ---- 阶段 4：铺开＋上下文（每线程一条流水线）----
        Stage4(n);
        // ---- 显卡作业的处理器版：本帧账本的块分配与 h_index【0x1807EABF0】----
        std::vector<uint64_t> vox(lastRecs_.size());
        for (size_t i = 0; i < lastRecs_.size(); ++i) vox[i] = lastRecs_[i].voxel;
        std::vector<int32_t> hIndex(vox.size(), -2);
        hash_.ProcessFrame(vox.data(), int(vox.size()), hIndex.data());
        // ---- 线程 B：积分上一帧的记录【0x1807F6550 填作业块 → 0x1807EAED0】----
        if (!firstFrame_ && !prevRecs_.empty()) {
            IntegrateParams P;
            P.grid = grid_;
            P.threads = threads_;
            P.simdMode = cfg_.simdMode;
            P.schedule = 2;
            // 相机位置＝Impl+0x40F0/4110/4130＝上一次过门帧位姿的平移（此刻 +0x40D8 还是上一帧的）
            cam_[0] = static_cast<float>(prev_.t(0));
            cam_[1] = static_cast<float>(prev_.t(1));
            cam_[2] = static_cast<float>(prev_.t(2));
            for (int a = 0; a < 3; ++a) P.cam[a] = cam_[a];
            lastStats_ = IntegrateFrame(store_, prevRecs_.data(), prevCounts_.data(), threads_, prevIndex_.data(), P, pool_);
        }
        prevRecs_ = lastRecs_;
        prevCounts_ = lastCounts_;
        prevIndex_ = hIndex;
        haveJob = true;
        prev_ = cur;                                        // 位姿存为「上一次」（过门的帧才更新）
    }
    const bool ret = haveJob;                               // Impl+0x7F41：作业块有效＝1（首帧为未初始化内存，这里定义为首帧 true）
    if (firstFrame_) firstFrame_ = false;
    return ret;
}

bool ZGOrigFusion::Reconstruct(MeshOut& mesh, std::string* err) {
    ReconstructParams P;
    P.grid = grid_;
    P.r2 = winR2_;
    P.opt2 = cfg_.opt2;
    P.threads = threads_;
    P.regularize = cfg_.recRegularize;      // 【261201 构网侧调参】默认 true＝原版 EXE 收工口径
    P.tuning = cfg_.recTuning;              // 全默认＝原版常数，结果逐位不变
    return zfo::Reconstruct(store_, P, mesh, err);
}

}  // namespace zfo
