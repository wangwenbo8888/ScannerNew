// ============================================================================
// GlobalOptimObject.cpp — D 全局优化对象实现
//
// 步骤编排（设计方案 §4.4，细节见 GlobalOptimObject.h 文件头）：
//   freeze → 装配 GBA 输入（软先验合并）→ GBA → marker/laser 重融合重放 →
//   入库 + 完成事件 → 解冻推送。GBA 失败=Fault 上报+初值兜底（Degraded）；
//   激光缓存降级=不重放（Degraded 近似）；取消=检查点安全退出。
// ============================================================================
#include "pipelines/globaloptim/GlobalOptimObject.h"
#include "pipelines/globaloptim/marker_live_summary.h"
#include "pipelines/globaloptim/zg_mesh_ply.h"
#include "pipelines/globaloptim/tsdf_grid_budget.h"   // 261220 收工定档
#include "zg/zg_types.h"
#include "zfo/zfo_inputs.h"   // 261212 P17：Z6 喂帧前按扫描线串点（否则 98% 点被阶段 2 判无邻点丢弃）   // 被拒绝的优化位姿下标志点按 id 汇总
#include <cuda_runtime.h>   // cudaMemcpy（终版激光 host 下载）

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <opencv2/core.hpp>
#include <opencv2/calib3d.hpp>   // 261031 位姿修正平滑（Rodrigues）
#include <spdlog/spdlog.h>
#include "jmw_logging.h"

#include "core/marker/marker_cloud_fuse_cpu/marker_cloud_fuse_cpu.h"
#include "pipelines/scan/vram_budget.h"          // 261226 三期全切：重放表按显存预算选容量
#include "scanning/global_optim/global_ba_cpu.h"

#ifdef JMW_BUILD_CUDA
#include <opencv2/core/cuda.hpp>
#include "scanning/fusion/laser_cloud_tsdf_cuda/laser_cloud_tsdf_cuda.h"   // 261226 三期全切：重放消费者＝数据 TSDF
#include "scanning/fusion/tsdf_shell_mc_cuda/tsdf_shell_mc_cuda.h"       // 261226 收工「TSDF 接 MC」：带截断带 TSDF＋经典 MC
#endif
#ifdef JMW_BUILD_CUDA
#include "live_mesh_api.h"
#endif

namespace Scanner::pipeline {
namespace {

// 事件码（07 D 全局优化族；16xx=C 扫描族内顺延）
constexpr int32_t kEvtGbaFail = 1605;        // GBA 失败（Fault；沿初值兜底）
constexpr int32_t kEvtDone = 1606;           // D 完成（Normal/Degraded 按 out_.quality）
constexpr int32_t kEvtRepoWriteFail = 1607;  // 点云入库失败（Fault）
constexpr int32_t kEvtLaserNoReplay = 1608;  // 激光缓存降级：未重放（Degraded 近似）
constexpr int32_t kEvtLaserReplayFail = 1609; // 激光重放融合部分帧失败（Degraded，每 run 一次）
// 261206 GBA 劣解拒绝（Degraded；位姿修正量超限或激光重放位姿一致性门不过，守门回退：
// 沿用实时位姿重融合/重放）。码取 1611：1610 已被 10 FaultHandler 留作「看门狗 lane 卡死」
// 诊断件——FaultOccurred 不分级别不分源，param2==1610 即当场抓全线程栈转储（lane1610）；
// 劣解拒绝若用 1610，每次守门回退都会白落一个转储
constexpr int32_t kEvtGbaRejected = 1611;

cv::Matx33d matxFromArr9(const double* a) {
    return cv::Matx33d(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8]);
}
cv::Vec3d vec3FromArr3(const double* a) { return cv::Vec3d(a[0], a[1], a[2]); }

const char* qualityName(Scanner::QualityFlag q) {
    switch (q) {
        case Scanner::QualityFlag::Normal:   return "Normal";
        case Scanner::QualityFlag::Degraded: return "Degraded";
        case Scanner::QualityFlag::Warning:  return "Warning";
        case Scanner::QualityFlag::Fault:    return "Fault";
    }
    return "?";
}

#ifdef JMW_BUILD_CUDA
/// 生产激光重放适配器：host xyz → GpuMat 上传 → 新 LaserCloudFuseCuda 融合
/// （每次 run 新实例=重放语义；法线不随重放重估计——沿 C 线法线语义，如实注明）。
/// 返回 false=本帧失败/异常（空/畸形输入、上传异常、融合失败——调用方聚合降级）
/// 261226 三期全切：数据 TSDF 重放消费者（同日稍后收工「TSDF 接 MC」上线：本类只在 legacy 模式使用，
/// 即 config global_optim.finalSource=legacy；mc 模式见下方 ShellMcReplayFuse）。持一张 LaserCloudTsdfCuda 重放表（与 Z6 同格长、关闭降档）；
/// fuse：host→GpuMat 上传＋ExecuteDeferred＋Finish（同步流）；extract：零交叉表面点 host 下载。
/// 降档关闭＝maxVoxelSize 设成等于格长（算子 validate 要求 maxVoxelSize ≥ voxelSize）。
/// 算子附带的梯度法线不下载——终版法线由框架的 computeViewNormals 算（设计 §6.2）
class TsdfReplayFuse final : public ILaserReplayFuse {
public:
    TsdfReplayFuse(float voxelSizeMm, size_t slotCount, size_t maxSurfacePoints, int minHitFrames)
        : table_([voxelSizeMm, slotCount, maxSurfacePoints, minHitFrames] {
              calib::LaserCloudTsdfCUDAParams p;
              p.voxelSize = voxelSizeMm;
              p.slotCount = slotCount;
              p.minHitFrames = minHitFrames;
              // 关闭降档：降档上限＝格长（finish 里「格长 < 上限」不成立即不降）。regridLoad 保持算子缺省
              //——validate 要求它在 (0,1) 开区间，不能设 1.0
              p.maxVoxelSize = voxelSizeMm;
              p.maxSurfacePoints = maxSurfacePoints;
              return p;
          }()) {}

    bool fuse(const std::vector<float>& xyz, const double R[9], const double T[3]) override {
        if (xyz.empty() || xyz.size() % 3 != 0) return false;
        try {
            cv::Mat host(1, static_cast<int>(xyz.size() / 3), CV_32FC3,
                         const_cast<float*>(xyz.data()));   // 视图（upload 只读）
            cv::cuda::GpuMat dev;
            dev.upload(host);                               // host→device（默认流同步）
            auto r = table_.ExecuteDeferred(dev, matxFromArr9(R), vec3FromArr3(T), cv::cuda::Stream::Null());
            if (r.success) r = table_.Finish();             // 同步流、读计数（表满标志在此）
            if (!r.success) {
                JMW_LOG_WARN("07-GlobalOptim", "[GlobalOptim] 数据 TSDF 重放融合失败: {}", r.message);
                return false;
            }
            if (r.tableFull && !fullWarned_) {
                fullWarned_ = true;
                JMW_LOG_WARN("07-GlobalOptim",
                    "[GlobalOptim] 数据 TSDF 重放表已满（格长 {}mm，占用 {} 槽）——终版可能截断",
                    r.voxelSizeAfter, r.slotCountInUse);
            }
            return true;
        } catch (const std::exception& e) {
            JMW_LOG_WARN("07-GlobalOptim", "[GlobalOptim] 数据 TSDF 重放上传/融合异常: {}", e.what());
            return false;
        } catch (...) {
            JMW_LOG_WARN("07-GlobalOptim", "[GlobalOptim] 数据 TSDF 重放上传/融合未知异常");
            return false;
        }
    }

    bool extract(std::vector<float>& xyzInterleaved) override {
        xyzInterleaved.clear();
        try {
            return table_.extractAndDownload(xyzInterleaved, nullptr, cv::cuda::Stream::Null()).success
                   && !xyzInterleaved.empty();
        } catch (...) {
            xyzInterleaved.clear();
            return false;
        }
    }

    size_t slotsInUse() const noexcept { return table_.GetSlotCountInUse(); }

private:
    calib::LaserCloudTsdfCuda table_;
    bool fullWarned_ = false;
};

// 261226 收工「TSDF 接 MC」（设计 docs/plans/2026-12-26-收工TSDF接MC出点云-design.md §6.1）：
// 带截断带 TSDF＋经典 Marching Cubes 的重放适配器（同一个逐帧接口）——mc 模式（缺省）的重放消费者。
//   extractMesh ＝ 网格（收工只抽这一次：顶点即终版点云，法线由框架的 computeViewNormals 算；三角推
//                 3D 视图显示，zg_orig_fusion.enabled 时另落盘）
//   extract     ＝ 同一张网格的顶点（编排不再调用；接口要求保留）
// fuse 与 TsdfReplayFuse::fuse 同构：host 视图 → GpuMat 上传 → ExecuteDeferred → Finish（同步流）。
// 降档兜底开着（见 shellMcParamsFor）：估算偏小时表将满 → 格长×2，网格完整但变粗。
class ShellMcReplayFuse final : public ILaserReplayFuse {
public:
    explicit ShellMcReplayFuse(const calib::TsdfShellMcCudaParams& p) : table_(p) {}

    bool fuse(const std::vector<float>& xyz, const double R[9], const double T[3]) override {
        if (xyz.empty() || xyz.size() % 3 != 0) return false;
        try {
            cv::Mat host(1, static_cast<int>(xyz.size() / 3), CV_32FC3,
                         const_cast<float*>(xyz.data()));   // 视图（upload 只读）
            cv::cuda::GpuMat dev;
            dev.upload(host);                               // host→device（默认流同步）
            auto r = table_.ExecuteDeferred(dev, matxFromArr9(R), vec3FromArr3(T), cv::cuda::Stream::Null());
            if (r.success) r = table_.Finish();             // 同步流、读计数（表满标志在此）
            if (!r.success) {
                JMW_LOG_WARN("07-GlobalOptim", "[GlobalOptim] 收工 TSDF＋MC 融合失败: {}", r.message);
                return false;
            }
            if (r.tableFull && !fullWarned_) {
                fullWarned_ = true;
                JMW_LOG_WARN("07-GlobalOptim",
                    "[GlobalOptim] 收工 TSDF＋MC 表已满（格长 {}mm，占用 {} 槽）——网格可能不完整",
                    r.voxelSizeAfter, r.slotCountInUse);
            }
            return true;
        } catch (const std::exception& e) {
            JMW_LOG_WARN("07-GlobalOptim", "[GlobalOptim] 收工 TSDF＋MC 上传/融合异常: {}", e.what());
            return false;
        } catch (...) {
            JMW_LOG_WARN("07-GlobalOptim", "[GlobalOptim] 收工 TSDF＋MC 上传/融合未知异常");
            return false;
        }
    }

    bool extract(std::vector<float>& xyzInterleaved) override {
        std::vector<float> v;
        std::vector<uint32_t> t;
        if (!extractMesh(v, t)) return false;
        xyzInterleaved = std::move(v);
        return true;
    }

    bool extractMesh(std::vector<float>& verts, std::vector<uint32_t>& tris) override {
        verts.clear();
        tris.clear();
        try {
            const auto st = table_.extractMesh(verts, nullptr, tris, cv::cuda::Stream::Null());
            if (st.success && !verts.empty() && !tris.empty()) {
                if (table_.truncated())
                    JMW_LOG_WARN("07-GlobalOptim",
                        "[GlobalOptim] 收工 TSDF＋MC 输出缓冲溢出（顶点上限 {} 三角上限 {}）——超出部分已丢弃，"
                        "网格有空洞；可调小 zg_orig_fusion.gridBudgetSlots 或调大显存", table_.GetParams().maxVertices,
                        table_.GetParams().maxTriangles);
                return true;
            }
            return false;
        } catch (...) {
            verts.clear();
            tris.clear();
            return false;
        }
    }

    size_t slotsInUse() const noexcept { return table_.GetSlotCountInUse(); }
    float   voxelSize()  const noexcept { return table_.GetVoxelSize(); }

private:
    calib::TsdfShellMcCuda table_;
    bool fullWarned_ = false;
};

/// mc 模式的重放表参数：格长＝收工定档；表容量与输出缓冲取自显存预算（McVramFit，见 vram_budget.h）。
/// 降档兜底（人工裁定「容量不够靠降档」）：threshold 取 shellMcRegridLoad（缺省 0.9——表容量是
///「≥1.25×估算数的最小 2 的幂」，装得下的扫描表负载天然可到 80%，阈值低了会把装得下的扫描白白降档变粗）；
/// 降档上限＝收工定档的最粗候选（请求格长×gridMaxFactor），再粗不如截断后由人工看日志调预算。
calib::TsdfShellMcCudaParams shellMcParamsFor(const GlobalOptimObject::Config& cfg, double gridMm,
                                               const McVramFit& fit) {
    calib::TsdfShellMcCudaParams p;
    p.voxelSize = static_cast<float>(gridMm);
    p.slotCount = fit.slotCount;
    const double coarsest = cfg.zgOrigFusionCfg.grid * static_cast<double>(std::max(1, cfg.zgOrigFusionGridMaxFactor));
    p.maxVoxelSize = static_cast<float>(std::max(gridMm, coarsest));
    p.truncFactor = cfg.shellMcTruncFactor;
    p.lateralFactor = cfg.shellMcLateralFactor;
    p.minHitFrames = cfg.shellMcMinHitFrames;
    p.minWeight = cfg.shellMcMinWeight;
    p.regridLoad = cfg.shellMcRegridLoad;
    p.cornerRayGateDot = cfg.shellMcCornerRayGateDot;
    p.maxVertices = fit.maxVertices;
    p.maxTriangles = fit.maxTriangles;
    return p;
}

// 三级回退的第 2 级（Z6 构网顶点）在 mc 模式下入参给空——收工不构 Z6，恒不命中（人工裁定 3）
const std::vector<float> kNoFloats;
const std::vector<uint32_t> kNoUInt32s;
const std::vector<double> kNoDoubles;
#endif

} // namespace

// ============================================================================
// 构造 / 装配
// ============================================================================
GlobalOptimObject::GlobalOptimObject(Config cfg) : cfg_(cfg) {}

GlobalOptimObject::~GlobalOptimObject() { stop(); }

void GlobalOptimObject::setExistingPrior(std::vector<int> globalIds,
                                         std::vector<double> xyz3n,
                                         std::vector<double> sigma) {
    priorIds_ = std::move(globalIds);
    priorXyz_ = std::move(xyz3n);
    priorSigma_ = std::move(sigma);
}

Scanner::Result GlobalOptimObject::configure(const PipelineDeps& deps) {
    if (running_.load())
        return Scanner::Result::fail("GlobalOptimObject::configure: 运行中不可配置");
    cloudRepo_ = deps.cloudRepo;    // run 尾自动写（06 点云仓库适配由 02 接线）
    sceneFeed_ = deps.sceneFeed;    // 冻结/解冻 + 修正点云推送
    sink_ = std::make_unique<EventBusEventSink>(deps.eventBus);   // nullptr 安全
    configured_ = true;
    return Scanner::Result::ok("global optim configured");
}

void GlobalOptimObject::attachTestGba(GbaFn fn) { gbaFn_ = std::move(fn); }

#ifdef JMW_BUILD_CUDA
void GlobalOptimObject::attachTestLaserFuseFactory(LaserReplayFuseFactory f) {
    laserFactory_ = std::move(f);
}
#endif

calib::GlobalBAParams GlobalOptimObject::gbaParams() const {
    calib::GlobalBAParams p = baParamsOf(cfg_);   // 261206：公共映射（含 PGO 预优化口径）
    // 261103 坏帧剔除 3→2（env JMW_FC_MINPT 可调回 3）：白板 26 真点实测丢
    // 3——晚生 id 的观测集中在弱帧（<3 点被整帧剔除＝51/399 帧），帧被剔→
    // 观测全灭→点被丢。2 点帧＋位姿软先验＝可解（先验正则化）；防劣解＝
    // 下游位姿多项式平滑＋chi2 剔除兜底
    {
        int minPt = 2;
        if (const char* e = std::getenv("JMW_FC_MINPT")) minPt = std::max(2, atoi(e));
        p.minPointsPerFrame = minPt;
    }
    return p;
}

calib::GlobalBAParams GlobalOptimObject::baParamsOf(const Config& cfg) {
    calib::GlobalBAParams p;        // 09 默认（软先验 σ 默认亦 09 默认 0.001）
    p.maxIterations = cfg.maxIterations;
    p.tolerance = cfg.tolerance;
    p.enablePoseGraphPreopt = cfg.enablePoseGraphPreopt;
    p.useSoftPrior = cfg.useSoftPrior;
    p.defaultPriorSigma = cfg.defaultPriorSigma;
    p.sigmaObserved = cfg.sigmaObserved;
    p.maxSolveSecondsPerPhase = cfg.maxSolveSecondsPerPhase;   // 261004 加固透传
    // 261206 PGO 预优化口径（真机趟 3：PGO 39.7 万边超时未收敛、白等 107s，半成品位姿
    // 被当作批量优化起点）：未收敛＝回退预优化初值；边数超限直接跳过预优化
    p.pgoRequireConvergence = cfg.pgoRequireConvergence;
    p.pgoMaxEdges = cfg.pgoMaxEdges;
    if (const char* e = std::getenv("JMW_FC_GB_PGO_CONV"))
        p.pgoRequireConvergence = std::atoi(e) != 0;
    if (const char* e = std::getenv("JMW_FC_GB_PGO_EDGES"))
        p.pgoMaxEdges = std::max(0, std::atoi(e));
    return p;
}

GbaPoseGateConfig GlobalOptimObject::gateConfigOf(const Config& cfg) {
    GbaPoseGateConfig g = cfg.poseGate;
    if (const char* e = std::getenv("JMW_FC_GB_GATE_ROT")) g.maxRotDeg = std::atof(e);
    if (const char* e = std::getenv("JMW_FC_GB_GATE_TRANS")) g.maxTransMm = std::atof(e);
    if (const char* e = std::getenv("JMW_FC_GB_GATE_FRAC")) g.maxExceedFrac = std::atof(e);
    return g;
}

LaserPoseVoxelGateConfig GlobalOptimObject::laserVoxelGateConfigOf(const Config& cfg) {
    LaserPoseVoxelGateConfig g;
    g.enabled = cfg.laserPoseVoxelGate;
    g.maxInflate = cfg.laserPoseVoxelInflateMax;
    if (const char* e = std::getenv("JMW_FC_GB_LVOX")) g.enabled = std::atoi(e) != 0;
    if (const char* e = std::getenv("JMW_FC_GB_LVOX_MAX")) g.maxInflate = std::atof(e);
    return g;
}

const GlobalOptimOutput& GlobalOptimObject::output() const { return out_; }

// ============================================================================
// run — 阻塞批算（步骤见文件头）
// ============================================================================
Scanner::Result GlobalOptimObject::run(FrameObsAccumulator& obs, const ProgressCb& cb,
                                       CancelToken& cancel) {
    if (!configured_)
        return Scanner::Result::fail("GlobalOptimObject::run: 须先 configure");
    std::lock_guard<std::mutex> lock(runMutex_);
    if (running_.load())
        return Scanner::Result::fail("global optim already running");
    return runLocked(obs, cb, cancel);
}

Scanner::Result GlobalOptimObject::runLocked(FrameObsAccumulator& obsAcc,
                                             const ProgressCb& cb, CancelToken& cancel) {
    running_.store(true);
    struct RunningGuard {
        std::atomic<bool>& flag;
        ~RunningGuard() { flag.store(false); }
    } runningGuard{running_};

    out_ = GlobalOptimOutput{};
    if (cb) cb(0, "global optim start");

    // —— 观测快照（空观测快速失败，不动渲染冻结）——
    const auto snap = obsAcc.snapshot();
    out_.frameCount = snap.obs.size();
    if (snap.obs.empty())
        return Scanner::Result::fail("GlobalOptimObject::run: 逐帧观测为空（无扫描数据）");

    // 批算输入快照（一次性——重放/降级排查的输入依据）
    JMW_LOG_INFO("07-GlobalOptim",
        "[GlobalOptim] 启动: 观测帧={} 激光缓存帧={} 缓存字节={} 已降级={} 先验点={}",
        snap.obs.size(), snap.laserFrames.size(), obsAcc.laserBytesUsed(),
        obsAcc.degradedLaser(), priorIds_.size());

    // —— 步骤 1：冻结渲染（批处理期间 display 保持末帧）——
    if (sceneFeed_) sceneFeed_->notifyFreeze(true);
    struct UnfreezeGuard {                       // 异常/取消/失败路径保证解冻
        ISceneFeed* sf;
        bool dismissed = false;
        ~UnfreezeGuard() {
            if (sf && !dismissed) sf->notifyFreeze(false);
        }
    } unfreeze{sceneFeed_};

    Scanner::QualityFlag quality = Scanner::QualityFlag::Normal;

    // —— 步骤 2：装配 GlobalBAInput + 软先验合并 ——
    if (cb) cb(10, "装配 GBA 输入");
    calib::GlobalBAInput in;
    // 261030 关键帧子采样：GBA 在 >~6K 帧病态（Ceres numeric factorization
    // 失败——15025 帧会话 fail(fallback) 无重放实证）。超限只解关键帧（每
    // stride 帧取一，含首尾），非关键帧位姿在步骤 4 前由「关键帧修正 ∘
    // 初始相对位姿」传递（C_k·T_init_i——标准关键帧位姿图手法）
    const size_t kfCap = cfg_.gbaKeyframeCap > 0
        ? static_cast<size_t>(cfg_.gbaKeyframeCap) : SIZE_MAX;
    const size_t nObsAll = snap.obs.size();
    const size_t kfStride = nObsAll > kfCap ? (nObsAll + kfCap - 1) / kfCap : 1;
    if (kfStride > 1)
        JMW_LOG_WARN("07-GlobalOptim",
            "[GlobalOptim] 关键帧子采样: 观测 {} 帧 > 上限 {} → stride={}（解 {} 关键帧，"
            "非关键帧位姿按 C_k·T_init_i 传递）",
            nObsAll, kfCap, kfStride, (nObsAll + kfStride - 1) / kfStride);
    in.frames.reserve(nObsAll / kfStride + 1);
    std::unordered_set<int> obsHpIds;
    for (size_t i = 0; i < nObsAll; i += kfStride) {
        const auto& fo = snap.obs[i];
        calib::GlobalBAFrame f;
        f.frameId = fo.frameId;
        f.R_init = matxFromArr9(fo.R_init);
        f.t_init = vec3FromArr3(fo.t_init);
        f.markerObs.reserve(fo.markerObs.size());
        for (const auto& mo : fo.markerObs) {
            f.markerObs.push_back({cv::Point3d(mo.xyz[0], mo.xyz[1], mo.xyz[2]), mo.globalId});
            if (mo.isHighPrecision) obsHpIds.insert(mo.globalId);
        }
        in.frames.push_back(std::move(f));
    }
    // 软先验：02 注入集（有位置/σ，σ 空=09 默认）为准；obs 高精度但缺先验位置的
    // id 无法加残差（无 X_existing）→ warn 跳过（09 侧对畸形 id 亦鲁棒忽略）
    in.highPrecisionGlobalIds = priorIds_;
    in.X_existing = priorXyz_;
    in.priorSigma = priorSigma_;
    for (int id : obsHpIds)
        if (std::find(priorIds_.begin(), priorIds_.end(), id) == priorIds_.end())
            JMW_LOG_WARN("07-GlobalOptim", "[GlobalOptim] 高精度观测 id={} 无先验位置（setExistingPrior 未注入），"
                         "不加软先验", id);

    // —— 步骤 3：GBA 批算（位姿参数化在算子内：R_init/t_init 直喂，内部转四元数）——
    if (cb) cb(20, "GBA 批算");
    calib::GlobalBAResult gba;
    // 261004：标点会话跳过批算（Config.skipBatchSolve——根因见字段注释：4888 帧
    // 稠密闭环边使 PGO 单迭代分钟级，时间上限只在迭代间生效拦不住）。跳过＝
    // 直接走 !gba.success 降级路径（初值位姿＋marker 重融合），不报 Fault 只
    // WARN（有意为之，非故障）；质量如实标 Degraded
    if (cfg_.skipBatchSolve) {
        gba.success = false;
        gba.message = "标点会话跳过批算（初值位姿重融合）";
        JMW_LOG_WARN("07-GlobalOptim", "[GlobalOptim] {}", gba.message);
    } else
    try {
        // 261004 加固：把 run() 的 CancelToken 接进 Ceres 迭代回调——取消从
        // 「GBA 后检查点才可见」提前到「一次迭代内可见」（秒级打断）。此前
        // Solve() 黑盒不可打断：真机 2020 帧会话卡 5 分钟+，用户关程序后
        // AppContext 析构 join 收尾线程 → 整个进程挂死在优化器里被 Task 杀。
        // 打断后 Ceres 以 USER_FAILURE 终止 → 下方 gba.success=false → 沿初值
        // 兜底，随后的取消检查点（原 261004 前已有的「GBA 后检查点」）干净退出。
        calib::GlobalBAParams gp = gbaParams();
        gp.cancelRequested = [&cancel]() { return cancel.cancelled(); };
        // 261017 批算进度：算子逐迭代回调 [0,1] → 映射 20%~48%（此后 marker/激光
        // 重放/入库占 50-100%）——百秒级 Ceres 黑盒期进度条不再停在 20%
        gp.progressCb = [cb](double f) {
            if (cb) cb(20 + static_cast<int>(28.0 * f), "GBA 批算");
        };
        if (gbaFn_) {
            gba = gbaFn_(in, gp);
        } else {
            calib::GlobalBundleAdjustmentCPU op(gp);
            gba = op.Execute(in);
        }
    } catch (const std::exception& e) {
        gba.success = false;
        gba.message = std::string("GBA 异常: ") + e.what();
    } catch (...) {
        gba.success = false;
        gba.message = "GBA 未知异常";
    }
    // 261206 诊断留痕：原始解（多项式建模前）的位姿修正量。观测点少的帧在优化里约束不足，
    // 原始解里常有跑偏的，由下方「位姿修正多项式建模」的鲁棒拟合剔除——这里只记录，
    // 不作判定（判定的对象是最终用于重融合/重放的位姿，见建模之后的验收门）
    if (gba.success) {
        const GbaPoseGateConfig gc = gateConfigOf(cfg_);
        const GbaPoseGateReport raw = gbaPoseGate(gba.optimizedPoses, snap.obs, gc);
        JMW_LOG_INFO("07-GlobalOptim",
            "[GlobalOptim] 原始解位姿修正量（多项式建模前）: 有解帧={} 超限帧={}（占 {:.1f}%）｜"
            "最大旋转 {:.2f}°｜最大平移 {:.2f}mm",
            raw.solved, raw.exceed, 100.0 * raw.exceedFrac, raw.maxRotDeg, raw.maxTransMm);
    }
    out_.gbaSuccess = gba.success;
    out_.gbaMessage = gba.success ? std::string() : gba.message;
    out_.gbaStats = gba.statistics;
    out_.gbaMarkers = std::move(gba.optimizedMarkers);

    if (!gba.success) {
        // 261017 开发期日志补全：失败原因第一时间落日志（原只进事件不上日志——
        // 真机「优化后点数不变」排障时全靠翻代码猜）
        JMW_LOG_WARN("07-GlobalOptim",
            "[GlobalOptim] GBA 批算失败（迭代={} 初RMSE={:.4f} 末RMSE={:.4f} 输入帧={}）: {}",
            gba.statistics.ceresIterations, gba.statistics.initialRMSE,
            gba.statistics.finalRMSE, snap.obs.size(), gba.message);
        // 设计 §4.4 降级路径：Fault 上报 + 沿初值位姿重融合兜底
        // （skipBatchSolve 有意跳过＝非故障，仅 WARN 不报 Fault——261004）
        quality = Scanner::QualityFlag::Degraded;
        if (sink_ && !cfg_.skipBatchSolve)
            sink_->report(Scanner::QualityFlag::Fault, kEvtGbaFail,
                          "GBA 失败: " + gba.message + " —— 沿初值位姿重融合兜底");
    }
    // 261206 PGO 过程留痕（09 统计透传）：是否求解/收敛/弃用/跳过＋迭代数与边数
    if (gba.statistics.pgoEdges > 0 || gba.statistics.pgoSkipped)
        JMW_LOG_INFO("07-GlobalOptim",
            "[GlobalOptim] PGO 预优化: 边={} 迭代={} 收敛={} 弃用={} 跳过={}（pgoRequireConvergence={} pgoMaxEdges={}）",
            gba.statistics.pgoEdges, gba.statistics.pgoIterations,
            gba.statistics.pgoConverged ? 1 : 0, gba.statistics.pgoReverted ? 1 : 0,
            gba.statistics.pgoSkipped ? 1 : 0, cfg_.pgoRequireConvergence, cfg_.pgoMaxEdges);

    // —— 取消检查点（GBA 后）：安全退出（解冻恢复、不重融合/不推送/不入库）——
    if (cancel.cancelled()) {
        out_.cancelled = true;
        out_.quality = Scanner::QualityFlag::Degraded;
        return Scanner::Result::degraded("GlobalOptim 已取消（GBA 后检查点），未做重融合");
    }

    // —— 位姿数组（GBA 修正 / 失败初值兜底；序=观测快照序，按 frameId 对齐）——
    std::unordered_map<uint64_t, const calib::FramePose*> poseById;
    if (gba.success)
        for (const auto& p : gba.optimizedPoses) poseById[p.frameId] = &p;
    // 261030 信任帧判定＋修正传递全覆盖：无标志点观测（<2 个）的帧不被
    // GBA 约束——解算器留其坏初值 → 位姿链 60-100mm 跳变簇＝终版 35% 稠密
    // 错位块根因（22:16 会话实测）。
    // 261031 六轮升级：零阶保持（最近前置信任帧修正）→ 前后信任帧修正
    // 线性插值——PLY 体检实测离群 8.55%（均值 +41mm，X/Y 全板面＝整帧错位）
    // 与不信任帧占比 13% 同量级：零阶保持段内修正失配几十 mm。修正 C_k=
    // T_opt_k·T_init_k⁻¹ 是慢变量，段内线性插值（旋转向量小量直插）
    std::vector<int> trustedIdx;          // 信任帧索引（升序）
    trustedIdx.reserve(snap.obs.size());
    if (gba.success)
        for (size_t i = 0; i < snap.obs.size(); ++i) {
            int obsN = 0;
            for (const auto& mo : snap.obs[i].markerObs)
                if (mo.globalId >= 0) ++obsN;
            if (obsN >= 2) trustedIdx.push_back(static_cast<int>(i));
        }
    // 信任帧修正表（rvec＋t，供插值）——只收「有 GBA 解」的信任帧
    //（GBA 坏帧剔除阈值=3 与信任阈值=2 不齐——恰 2 个关联点的帧会被 GBA
    // 剔除而缺解，这里过滤掉，防单帧缺解污染整表）
    std::vector<cv::Vec3d> trustedRvec, trustedTc;
    if (gba.success) {
        trustedRvec.reserve(trustedIdx.size());
        trustedTc.reserve(trustedIdx.size());
        std::vector<int> solvedIdx;
        solvedIdx.reserve(trustedIdx.size());
        for (size_t k = 0; k < trustedIdx.size(); ++k) {
            const auto& fo = snap.obs[static_cast<size_t>(trustedIdx[k])];
            auto it = poseById.find(fo.frameId);
            if (it == poseById.end()) continue;
            const cv::Matx33d Rok(it->second->R);
            const cv::Vec3d tok(it->second->t);
            const cv::Matx33d Rik(fo.R_init);
            const cv::Vec3d tik(fo.t_init);
            const cv::Matx33d Rc = Rok * Rik.t();
            const cv::Vec3d tc = tok - Rc * tik;
            cv::Matx31d rv;
            cv::Rodrigues(cv::Mat(Rc), rv);
            solvedIdx.push_back(trustedIdx[k]);
            trustedRvec.push_back(cv::Vec3d(rv.val));
            trustedTc.push_back(tc);
        }
        trustedIdx = std::move(solvedIdx);
    }
    // 二分：≤i 的最大信任帧序号（-1 无）与 >i 的最小信任帧序号（size 无）
    auto prevTrustedPos = [&](size_t i) -> long {
        long lo = 0, hi = static_cast<long>(trustedIdx.size()) - 1, ans = -1;
        while (lo <= hi) {
            const long mid = (lo + hi) / 2;
            if (trustedIdx[static_cast<size_t>(mid)] <= static_cast<long>(i)) {
                ans = mid; lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }
        return ans;
    };
    out_.poses.resize(snap.obs.size());
    for (size_t i = 0; i < snap.obs.size(); ++i) {
        auto& pose = out_.poses[i];
        pose.frameId = snap.obs[i].frameId;
        const calib::FramePose* fp = nullptr;
        int obsN = 0;
        for (const auto& mo : snap.obs[i].markerObs)
            if (mo.globalId >= 0) ++obsN;
        const bool trusted = gba.success && obsN >= 2;
        if (trusted) {
            auto it = poseById.find(snap.obs[i].frameId);
            if (it != poseById.end()) fp = it->second;
        }
        if (fp) {
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) pose.R[3 * r + c] = fp->R(r, c);
            for (int k = 0; k < 3; ++k) pose.t[k] = fp->t(k);
        } else if (gba.success && !trustedIdx.empty()) {
            // 不信任帧（观测 <2 或缺解）：前后信任帧修正线性插值
            // pose_i = C̃_i · T_init_i（rvec/tc 小量直插；首尾段单侧延伸）
            const long p = prevTrustedPos(i);
            const long q = (p + 1 < static_cast<long>(trustedIdx.size()))
                               ? p + 1
                               : (p >= 0 ? p : -1);
            cv::Vec3d rvI, tcI;
            bool done = false;
            if (p >= 0 && q >= 0 && q != p) {
                const double alpha =
                    static_cast<double>(static_cast<long>(i) - trustedIdx[static_cast<size_t>(p)]) /
                    static_cast<double>(trustedIdx[static_cast<size_t>(q)] -
                                        trustedIdx[static_cast<size_t>(p)]);
                rvI = trustedRvec[static_cast<size_t>(p)] +
                      alpha * (trustedRvec[static_cast<size_t>(q)] -
                               trustedRvec[static_cast<size_t>(p)]);
                tcI = trustedTc[static_cast<size_t>(p)] +
                      alpha * (trustedTc[static_cast<size_t>(q)] -
                               trustedTc[static_cast<size_t>(p)]);
                done = true;
            } else if (p >= 0) {                     // 尾段（含 q 越界回退 p）
                rvI = trustedRvec[static_cast<size_t>(p)];
                tcI = trustedTc[static_cast<size_t>(p)];
                done = true;
            } else if (q >= 0) {                     // 首段
                rvI = trustedRvec[static_cast<size_t>(q)];
                tcI = trustedTc[static_cast<size_t>(q)];
                done = true;
            }
            if (done) {
                cv::Matx33d Rcs;
                cv::Rodrigues(cv::Mat(rvI), Rcs);
                const cv::Matx33d Rii(snap.obs[i].R_init);
                const cv::Vec3d tii(snap.obs[i].t_init);
                const cv::Matx33d Ri = Rcs * Rii;
                const cv::Vec3d ti = Rcs * tii + tcI;
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c) pose.R[3 * r + c] = Ri(r, c);
                for (int qq = 0; qq < 3; ++qq) pose.t[qq] = ti(qq);
            }
            if (!done) {                               // 无信任锚=初值兜底
                for (int q2 = 0; q2 < 9; ++q2) pose.R[q2] = snap.obs[i].R_init[q2];
                for (int q2 = 0; q2 < 3; ++q2) pose.t[q2] = snap.obs[i].t_init[q2];
            }
        } else {                                   // 兜底：无修正可用=初值
            for (int k = 0; k < 9; ++k) pose.R[k] = snap.obs[i].R_init[k];
            for (int k = 0; k < 3; ++k) pose.t[k] = snap.obs[i].t_init[k];
        }
    }

    // —— 261031 位姿修正量时间建模（治 GBA 激光散点·七轮：滑窗中位→多项式）——
    // 用户定性（关键）：扫描期位姿不准但连续→激光规则；GBA 后均值准但逐帧
    // 抖（欠定过拟合吸标志点噪声，末RMSE 0.005）→激光散。激光重建需要
    // 「稳」。修正量本质＝漂移（时间慢变量）→ 6 分量（平移 t×3＋旋转向量
    // ×3）各在信任帧上做鲁棒 deg 阶多项式拟合，全帧取值重建位姿——
    // ~350 锚点 vs 4 自由度＝噪声抑制 ~9×，且连续解析式天然覆盖不信任帧。
    // env JMW_FC_GBDEG=<deg>（默认 3；0=关；1=线性）
    if (gba.success && snap.obs.size() > 8) {
        const int deg = [] {
            const char* e = std::getenv("JMW_FC_GBDEG");
            return e ? std::atoi(e) : 3;
        }();
        if (deg > 0 && deg <= 5 && trustedIdx.size() >= 20) {
            const size_t n = out_.poses.size();
            // C_i（相对 init 的修正）
            std::vector<cv::Matx33d> Rc(n), Ri(n);
            std::vector<cv::Vec3d> tc(n), ti(n);
            for (size_t i = 0; i < n; ++i) {
                Ri[i] = cv::Matx33d(snap.obs[i].R_init);
                ti[i] = cv::Vec3d(snap.obs[i].t_init);
                Rc[i] = cv::Matx33d(out_.poses[i].R) * Ri[i].t();
                tc[i] = cv::Vec3d(out_.poses[i].t) - Rc[i] * ti[i];
            }
            // 鲁棒多项式拟合：Vandermonde 正则方程（微岭）＋高斯消元＋
            // IRLS 一轮剔 |r|>2.5σ（离群锚点二道防线）
            const size_t K = static_cast<size_t>(deg) + 1;
            std::vector<cv::Vec3d> rvec(n);
            for (size_t i = 0; i < n; ++i) {
                cv::Matx31d rv;
                cv::Rodrigues(cv::Mat(Rc[i]), rv);
                rvec[i] = cv::Vec3d(rv.val);
            }
            auto tx = [&](size_t i) {
                return n > 1
                           ? static_cast<double>(i) / static_cast<double>(n - 1)
                           : 0.0;
            };
            auto fitComponent = [&](const std::vector<double>& y) {
                std::vector<double> coef(K, 0.0);
                std::vector<size_t> use;
                for (size_t k = 0; k < trustedIdx.size(); ++k)
                    use.push_back(static_cast<size_t>(trustedIdx[k]));
                for (int pass = 0; pass < 2 && use.size() > K; ++pass) {
                    double A[6][6] = {{0}}, b[6] = {0};
                    for (size_t q = 0; q < use.size(); ++q) {
                        const double x = tx(use[q]);
                        double xp[6];
                        xp[0] = 1.0;
                        for (size_t d = 1; d < K; ++d) xp[d] = xp[d - 1] * x;
                        const double yv = y[use[q]];
                        for (size_t r = 0; r < K; ++r) {
                            b[r] += xp[r] * yv;
                            for (size_t c = 0; c < K; ++c) A[r][c] += xp[r] * xp[c];
                        }
                    }
                    for (size_t d = 0; d < K; ++d) A[d][d] += 1e-9;
                    std::vector<double> rhs(b, b + K);
                    for (size_t col = 0; col < K; ++col) {
                        size_t piv = col;
                        for (size_t r = col + 1; r < K; ++r)
                            if (std::fabs(A[r][col]) > std::fabs(A[piv][col]))
                                piv = r;
                        if (std::fabs(A[piv][col]) < 1e-12) return coef;
                        if (piv != col) {
                            for (size_t c = 0; c < K; ++c)
                                std::swap(A[col][c], A[piv][c]);
                            std::swap(rhs[col], rhs[piv]);
                        }
                        for (size_t r = col + 1; r < K; ++r) {
                            const double fac = A[r][col] / A[col][col];
                            for (size_t c = col; c < K; ++c) A[r][c] -= fac * A[col][c];
                            rhs[r] -= fac * rhs[col];
                        }
                    }
                    for (size_t r = K; r-- > 0;) {
                        for (size_t c = r + 1; c < K; ++c)
                            rhs[r] -= A[r][c] * rhs[c];
                        rhs[r] /= A[r][r];
                    }
                    coef = rhs;
                    if (pass == 0) {
                        double s2 = 0;
                        std::vector<double> res(use.size());
                        for (size_t q = 0; q < use.size(); ++q) {
                            const double x = tx(use[q]);
                            double v = 0, p = 1;
                            for (size_t d = 0; d < K; ++d) {
                                v += coef[d] * p;
                                p *= x;
                            }
                            res[q] = y[use[q]] - v;
                            s2 += res[q] * res[q];
                        }
                        const double sd = std::sqrt(s2 / use.size());
                        std::vector<size_t> keep;
                        for (size_t q = 0; q < use.size(); ++q)
                            if (std::fabs(res[q]) <= 2.5 * sd) keep.push_back(use[q]);
                        if (keep.size() > K) use = std::move(keep);
                    }
                }
                return coef;
            };
            auto evalPoly = [&](const std::vector<double>& coef, size_t i) {
                const double x = tx(i);
                double v = 0, p = 1;
                for (size_t d = 0; d < coef.size(); ++d) {
                    v += coef[d] * p;
                    p *= x;
                }
                return v;
            };
            {
                std::vector<std::vector<double>> coefT(3), coefR(3);
                for (int c = 0; c < 3; ++c) {
                    std::vector<double> y(n), yr(n);
                    for (size_t i = 0; i < n; ++i) {
                        y[i] = tc[i][c];
                        yr[i] = rvec[i][c];
                    }
                    coefT[static_cast<size_t>(c)] = fitComponent(y);
                    coefR[static_cast<size_t>(c)] = fitComponent(yr);
                }
                for (size_t i = 0; i < n; ++i) {
                    for (int c = 0; c < 3; ++c) {
                        tc[i][c] = evalPoly(coefT[static_cast<size_t>(c)], i);
                        rvec[i][c] = evalPoly(coefR[static_cast<size_t>(c)], i);
                    }
                }
            }
            for (size_t i = 0; i < n; ++i) {
                cv::Matx33d Rcs;
                cv::Rodrigues(cv::Mat(rvec[i]), Rcs);
                const cv::Matx33d Rp = Rcs * Ri[i];
                const cv::Vec3d tp = Rcs * ti[i] + tc[i];
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        out_.poses[i].R[3 * r + c] = Rp(r, c);
                for (int q = 0; q < 3; ++q) out_.poses[i].t[q] = tp(q);
            }
            JMW_LOG_INFO("07-GlobalOptim",
                "[GlobalOptim] 位姿修正多项式建模: 帧数={} 阶={} 信任锚={}（6 分量"
                "鲁棒拟合全帧取值；JMW_FC_GBDEG 可调/0 关）", n, deg,
                trustedIdx.size());
        }
    }

    // —— 261206 位姿修正量验收门：判定对象＝**最终**用于重融合/重放的位姿（建模之后）。
    // 实时位姿每次重定位都对齐标志点地图，全局优化只应做小修正；最终修正量离谱＝劣解
    // ——放弃优化位姿与优化标志点，位姿回到初值，下方步骤 4a/4b 即沿「GBA 失败」同一条
    // 兜底路径（激光按实时位姿重放；标志点按 id 汇总，见步骤 4a）。质量 Degraded、事件 1611
    //（守门回退不是系统故障，不报 Fault）。maxExceedFrac<0＝关闭
    // 放弃优化位姿的统一回退（下面两道验收门共用）：位姿回到初值，步骤 4a/4b 即沿
    //「GBA 失败」同一条兜底路径（激光按实时位姿重放）
    bool posesRejected = false;      // 261206：本次 run 是否发生过验收门拒绝（步骤 4a 分流）
    auto rejectPoses = [&](const std::string& why) {
        posesRejected = true;
        gba.success = false;
        gba.message = why;
        out_.gbaSuccess = false;
        out_.gbaMessage = gba.message;
        out_.gbaMarkers.clear();
        for (size_t i = 0; i < snap.obs.size(); ++i) {
            for (int k = 0; k < 9; ++k) out_.poses[i].R[k] = snap.obs[i].R_init[k];
            for (int k = 0; k < 3; ++k) out_.poses[i].t[k] = snap.obs[i].t_init[k];
        }
        JMW_LOG_WARN("07-GlobalOptim",
            "[GlobalOptim] {} —— 放弃优化位姿，沿用实时位姿重融合/重放", gba.message);
        quality = Scanner::QualityFlag::Degraded;
        if (sink_)
            sink_->report(Scanner::QualityFlag::Degraded, kEvtGbaRejected,
                          "GBA 劣解拒绝: " + gba.message + " —— 沿用实时位姿重融合/重放");
    };
    if (gba.success) {
        const GbaPoseGateConfig gc = gateConfigOf(cfg_);
        const GbaPoseGateReport gate = gbaPoseGatePoses(out_.poses, snap.obs, gc);
        JMW_LOG_INFO("07-GlobalOptim",
            "[GlobalOptim] 位姿修正量验收门（最终位姿）: 有解帧={} 超限帧={}（占 {:.1f}%，"
            "上限 {:.0f}%）｜最大旋转 {:.2f}°（上限 {}）｜最大平移 {:.2f}mm（上限 {}）",
            gate.solved, gate.exceed, 100.0 * gate.exceedFrac, 100.0 * gc.maxExceedFrac,
            gate.maxRotDeg, gc.maxRotDeg, gate.maxTransMm, gc.maxTransMm);
        if (gate.reject) {
            rejectPoses("GBA 劣解拒绝：位姿修正量超限（超限帧占 "
                        + std::to_string(static_cast<long>(100.0 * gate.exceedFrac + 0.5))
                        + "%，最大旋转 "
                        + std::to_string(static_cast<long>(gate.maxRotDeg + 0.5))
                        + "°，最大平移 "
                        + std::to_string(static_cast<long>(gate.maxTransMm + 0.5)) + "mm）");
        }
    }

    // —— 261206 激光重放位姿一致性门（体素膨胀；人工「可以，按建议」）。真机趟 4：同一批
    // 780 万原料点按实时位姿融合 186 万点、按优化位姿 392 万点（+111%）——修正位姿每 10 帧
    // 变化 0.4~1.2mm，同一表面上的点被摊进两倍多的体素格＝「全局优化后蹦出来很多点、位置
    // 也不对」；上面的幅度门（10°/50mm）拦不住（最大 7.45°/34.7mm）。这里直接量「修正位姿
    // vs 实时位姿下、同一批参与重放的原料点占据的体素格数」：正确的修正只会让点更重合
    //（格数不变或变少），帧间不自洽的修正才让格数膨胀。超过上限＝位姿修正不可信，放弃
    // 优化位姿（与上面同一条回退路径：激光按实时位姿重放＝扫描中看到的点云，法线照常）
    if (gba.success) {
        const LaserPoseVoxelGateConfig lc = laserVoxelGateConfigOf(cfg_);
        if (lc.enabled) {
            std::vector<LaserVoxelFrame> frames;
            for (size_t i = 0; i < snap.obs.size(); ++i) {
                const FrameObs& fo = snap.obs[i];
                if (fo.laserCacheSlot == FrameObs::kNoLaserSlot || fo.laserFuse == 0) continue;
                if (fo.laserCacheSlot >= snap.laserFrames.size()) continue;
                LaserVoxelFrame f;
                for (int k = 0; k < 9; ++k) {
                    f.R0[k] = fo.R_init[k];
                    f.R1[k] = out_.poses[i].R[k];
                }
                for (int k = 0; k < 3; ++k) {
                    f.t0[k] = fo.t_init[k];
                    f.t1[k] = out_.poses[i].t[k];
                }
                f.xyz = &snap.laserFrames[fo.laserCacheSlot];
                frames.push_back(f);
            }
            const LaserPoseVoxelGateReport vg =
                laserPoseVoxelGate(frames, cfg_.laserVoxelSizeMm, lc);
            if (vg.inflation.frames > 0) {
                if (vg.inflation.valid)
                    JMW_LOG_INFO("07-GlobalOptim",
                        "[GlobalOptim] 激光重放位姿一致性（体素膨胀）: 帧={} 原料点={}｜融合格数 "
                        "实时位姿={} 修正位姿={}（膨胀 {:.1f}%，上限 {:.0f}%）",
                        vg.inflation.frames, vg.inflation.points, vg.inflation.voxLive,
                        vg.inflation.voxOpt, 100.0 * (vg.inflation.ratio - 1.0),
                        100.0 * lc.maxInflate);
                else
                    JMW_LOG_INFO("07-GlobalOptim",
                        "[GlobalOptim] 激光重放位姿一致性（体素膨胀）: 帧={} 原料点={} 少于 {}"
                        "——不判定",
                        vg.inflation.frames, vg.inflation.points, lc.minPoints);
            }
            if (vg.reject) {
                rejectPoses("GBA 劣解拒绝：位姿修正在帧间不自洽（同一批激光原料点的融合格数"
                            "膨胀 "
                            + std::to_string(
                                  static_cast<long>(100.0 * (vg.inflation.ratio - 1.0) + 0.5))
                            + "%）");
            }
        }
    }

    // —— 步骤 4a：marker 终版云——GBA 成功直接采用 BA 最优解（261017：原一律体素
    // 重放——重放无 id 概念，同一标志点逐帧观测散布跨体素边界即分裂＋链断观测
    // （globalId<0）入云，真机 30 真实点重放出 52；optimizedMarkers 是逐 globalId
    // 的 BA 最优位置，直接就是答案）。仅 GBA 失败（或解空）兜底走 5mm 体素重放
    // （沿初值位姿，与 C 线同参）。
    // 261206 验收门拒绝的位姿不走 5mm 重放，改按 id 汇总（见 marker_live_summary.h）：
    // 重放会把配准失败帧的匿名观测（globalId<0、位姿过期）一并摊进云——真机趟 4 得
    // 378 点、趟 3 得 940 点，而真标志点只有 20 个；这份云经「末次快照落库」成为下一
    // 会话的续扫基准，净化后超过 150 点即被判「脏账、零种子起步」——补片接不上
    // 261211：GBA 失败（或解空）也按 id 汇总——原 5mm 体素重放把逐帧观测连同链断匿名观测
    //（位姿全是首帧的死位姿）摊进云：真机 17:39 趟 755 帧只成功 1 帧，兜底得 747 点而
    // 首帧只有 4 个。与激光重放同在初值（实时）位姿系。env JMW_FC_GBAFAIL_REPLAY=1
    // 回到旧重放（对照臂；重放代码保留不动）
    static const bool sGbaFailReplay = [] {
        const char* e = std::getenv("JMW_FC_GBAFAIL_REPLAY");
        return e != nullptr && e[0] == '1';
    }();
    const bool gbaSolved = gba.success && !out_.gbaMarkers.empty();
    const bool liveSummary = posesRejected || (!gbaSolved && !sGbaFailReplay);
    const char* liveWhy = posesRejected ? "验收门拒绝后的兜底"
                                        : "GBA 失败兜底（261211 起同口径，不再体素重放）";
    if (cb) cb(50, liveSummary ? "marker 实时位姿逐 id 汇总"
                               : gbaSolved ? "marker BA 最优解" : "marker 重融合兜底");
    size_t markerFuseFails = 0;
    if (liveSummary) {
        const auto live = summarizeMarkersWithLivePoses(snap.obs);
        out_.markerCloud.clear();
        out_.markerCloud.reserve(live.size());
        for (const auto& m : live) {
            calib::MarkerCloudPoint p;
            p.x = static_cast<float>(m.X[0]);
            p.y = static_cast<float>(m.X[1]);
            p.z = static_cast<float>(m.X[2]);
            out_.markerCloud.push_back(p);
        }
        size_t anonObs = 0;
        for (const auto& fo : snap.obs)
            for (const auto& mo : fo.markerObs)
                if (mo.globalId < 0) ++anonObs;
        double spreadP50 = 0.0, spreadMax = 0.0;
        {
            std::vector<double> sp;
            sp.reserve(live.size());
            for (const auto& m : live) sp.push_back(m.spreadMm);
            if (!sp.empty()) {
                std::sort(sp.begin(), sp.end());
                spreadP50 = sp[sp.size() / 2];
                spreadMax = sp.back();
            }
        }
        JMW_LOG_INFO("07-GlobalOptim",
            "[GlobalOptim] marker 终版云=实时位姿逐 id 汇总 {} 点（观测 {} 条；观测到中位点距离 "
            "中位 {:.3f}mm 最大 {:.3f}mm；链断匿名观测 {} 条不入）——{}，"
            "与终版激光同在实时位姿系",
            live.size(),
            std::accumulate(live.begin(), live.end(), size_t{0},
                            [](size_t s, const LiveMarkerPoint& m) { return s + m.obsCount; }),
            spreadP50, spreadMax, anonObs, liveWhy);
        if (live.empty())
            JMW_LOG_WARN("07-GlobalOptim",
                "[GlobalOptim] {}且无带编号的标志点观测——终版标志点云为空", liveWhy);
    } else if (gbaSolved) {
        // 按共视数降序拷贝：链断重锚的重复 id 中观测多者（id 可信）先入列——
        // 后续近距合并保留先到者，即保留可信 id 的 BA 位置
        auto byCovis = out_.gbaMarkers;
        std::sort(byCovis.begin(), byCovis.end(),
                  [](const calib::GlobalMarker& a, const calib::GlobalMarker& b) {
                      return a.covisCount > b.covisCount;
                  });
        out_.markerCloud.clear();
        out_.markerCloud.reserve(byCovis.size());
        for (const auto& m : byCovis) {
            calib::MarkerCloudPoint p;
            p.x = static_cast<float>(m.X.x);
            p.y = static_cast<float>(m.X.y);
            p.z = static_cast<float>(m.X.z);
            out_.markerCloud.push_back(p);
        }
        JMW_LOG_INFO("07-GlobalOptim",
            "[GlobalOptim] marker 终版云=GBA 最优解 {} 点（免体素重放；id 数≠物理点数——"
            "链断重锚的重复 id 仍待近距合并）",
            out_.markerCloud.size());
    } else {
        if (gba.success)
            JMW_LOG_WARN("07-GlobalOptim",
                "[GlobalOptim] GBA 成功但 optimizedMarkers 空——回退体素重放");
    {
        calib::MarkerCloudFuseCPUParams mfp;
        mfp.voxelSize = 5.0f;   // 261017 与 C 线对齐（ScanPipeline 会话装配同值）——原默认
                                // 构造 0.5mm：重放时同一标志点的逐帧观测（亚毫米噪声）
                                // 各自成点 → 全局优化后 marker 数爆涨为观测量级
        calib::MarkerCloudFuseCPU mFuse{mfp};  // 新实例=重放语义（参数与 C 线一致）
        for (size_t i = 0; i < snap.obs.size(); ++i) {
            if (cancel.cancelled()) break;         // 帧间检查点
            if (cb && (i % 128) == 0)              // 261017 逐段进度（50→68%）
                cb(50 + static_cast<int>(18.0 * static_cast<double>(i) /
                                         static_cast<double>(snap.obs.size())),
                   "marker 重融合兜底");
            const auto& fo = snap.obs[i];
            if (fo.markerObs.empty()) continue;
            std::vector<calib::MarkerFuseInput> pts(fo.markerObs.size());
            for (size_t k = 0; k < fo.markerObs.size(); ++k) {
                pts[k].x = static_cast<float>(fo.markerObs[k].xyz[0]);
                pts[k].y = static_cast<float>(fo.markerObs[k].xyz[1]);
                pts[k].z = static_cast<float>(fo.markerObs[k].xyz[2]);
                // 法线缺省 (0,0,1)、半径 0：obs 未携带法线/半径（重融合仅位置，如实注明）
            }
            // 帧级兜异常（260927 真机实证：GBA 降级初值位姿下 marker 变换坐标
            // 可越体素 21 位界→Execute 抛异常炸掉整个终局遍——弹窗永卡 50%）：
            // 逐帧 catch 计入 markerFuseFails 降级续跑（与激光重放同口径）
            try {
                auto r = mFuse.Execute(pts, matxFromArr9(out_.poses[i].R),
                                       vec3FromArr3(out_.poses[i].t));
                if (!r.success) {
                    ++markerFuseFails;
                    JMW_LOG_WARN("07-GlobalOptim", "[GlobalOptim] marker 重放融合失败 frameId={}: {}",
                                 fo.frameId, r.message);
                }
            } catch (const std::exception& e) {
                ++markerFuseFails;
                JMW_LOG_WARN("07-GlobalOptim",
                    "[GlobalOptim] marker 重放融合异常 frameId={}: {}（计降级续跑）",
                    fo.frameId, e.what());
            } catch (...) {
                ++markerFuseFails;
                JMW_LOG_WARN("07-GlobalOptim",
                    "[GlobalOptim] marker 重放融合未知异常 frameId={}（计降级续跑）", fo.frameId);
            }
        }
        out_.markerCloud = mFuse.GetFusedPoints();
    }
    }   // ← else（GBA 失败兜底体素重放）结束
    if (markerFuseFails > 0) quality = Scanner::QualityFlag::Degraded;

    // —— 261017 终版云近距合并：链断重锚的重复 id（同一物理点两个 globalId，BA
    // 后位置几乎重合——RMSE 0.013mm 级）在此归一。阈值 10mm << 标志点间距 30mm
    // 安全；GBA 路径已按共视数降序＝可信 id 位置先入列被保留。真机对账：30 物理
    // 点此前显示 34（+4 幽灵 id）即此因。合并对数落日志（幽灵点/误检对账依据：
    // 若合并后仍 >物理点数，余量为误检假点——须上游检测质量解决）
    {
        constexpr float kMergeRadiusMm = 10.0f;
        const float r2 = kMergeRadiusMm * kMergeRadiusMm;
        std::vector<calib::MarkerCloudPoint> kept;
        kept.reserve(out_.markerCloud.size());
        size_t mergedCnt = 0;
        for (const auto& p : out_.markerCloud) {
            bool dup = false;
            for (const auto& q : kept) {
                const float dx = p.x - q.x, dy = p.y - q.y, dz = p.z - q.z;
                if (dx * dx + dy * dy + dz * dz < r2) { dup = true; break; }
            }
            if (dup) ++mergedCnt; else kept.push_back(p);
        }
        if (mergedCnt > 0) {
            JMW_LOG_INFO("07-GlobalOptim",
                "[GlobalOptim] 终版云近距合并：{} 点并入邻点（阈值 {}mm）→ 保留 {} 点",
                mergedCnt, kMergeRadiusMm, kept.size());
            out_.markerCloud = std::move(kept);
        }
    }

    if (cancel.cancelled()) {
        out_.cancelled = true;
        out_.quality = Scanner::QualityFlag::Degraded;
        return Scanner::Result::degraded("GlobalOptim 已取消（marker 重融合帧间检查点），"
                                         "部分结果可用");
    }

    // —— 步骤 4b：激光重融合重放（未降级才重放；JMW_BUILD_CUDA 守卫）——
#ifdef JMW_BUILD_CUDA
    bool anyLaser = false;
    for (const auto& fo : snap.obs)
        if (fo.laserCacheSlot != FrameObs::kNoLaserSlot) { anyLaser = true; break; }
    if (anyLaser) {
        if (obsAcc.degradedLaser()) {
            // 近似路径：无激光修正重融合——沿 C 线初值融合结果不重算激光（简化，如实注明）
            // 261017 开发期日志补全：降级跳过时把账面数字落日志（原只有事件码）
            JMW_LOG_WARN("07-GlobalOptim",
                "[GlobalOptim] 激光缓存已降级：缓存字节={} 缓存帧={} ——跳过激光修正重融合"
                "（沿初值融合结果不重算；预算见 ScanWorkflow laserCacheBudgetMB）",
                obsAcc.laserBytesUsed(), snap.laserFrames.size());
            out_.laserDegraded = true;
            quality = Scanner::QualityFlag::Degraded;
            if (sink_)
                sink_->report(Scanner::QualityFlag::Degraded, kEvtLaserNoReplay,
                              "激光帧缓存降级：无激光修正重融合（沿初值融合结果不重算）");
        } else {
            if (cb) cb(70, "laser 重融合重放");
            if (laserFactory_) replayLaser_ = laserFactory_();   // 真表要等收工定档出格长后再建（见下）
            size_t laserFuseFails = 0;              // 融合失败/异常帧聚合（I1）
            size_t laserGatedBySource = 0;          // 261031 八轮：hold/skip 门拦截帧
            // 261031 逐帧 DUAL-Z 对齐/门控（治 GBA 激光散点）：激光缓存与优化
            // 位姿分属两套标定口径（P2_tx0 vs 原始 P2），逐帧深度差 obs.laserDzMm
            // 实测（1~10mm 位置依赖）。|dz|≤门限 → 位姿平移加相机系 Z 补偿
            // （t += R·[0,0,dz]，行主序 R 同 fuse 内核）逐帧对齐两链；超限 →
            // 丢帧（散点源）；NaN（无标志点/无激光/旧档）→ 不修正保底。
            // env JMW_FC_GBZ=0 关闭；JMW_FC_GBZ_GATE_MM=门限（默认 15mm）
            // 261031 逐帧 DUAL-Z 对齐/门控——三轮实测后默认关：dz 场＝常数
            // ~+1.6mm ＋ σ4.6mm 逐帧测量噪声（corr(dz,帧序/Z/X/Y) 全 |r|<0.3，
            // 位置结构不可分）——逐帧补偿＝逐帧注入噪声（实测点数 +15% 散开）。
            // 保留机制供后续标志点观测质量提升后复评：env JMW_FC_GBZ=1 开启；
            // JMW_FC_GBZ_GATE_MM=门限（默认 15mm）
            const bool dzAlign = [] {
                const char* e = std::getenv("JMW_FC_GBZ");
                return e && std::atoi(e) != 0;
            }();
            const double dzGateMm = [] {
                const char* e = std::getenv("JMW_FC_GBZ_GATE_MM");
                return e ? std::atof(e) : 15.0;
            }();
            size_t laserDzAligned = 0, laserDzDropped = 0, laserDzNoData = 0;
            // dz 时间窗平滑（±2 帧中位）＋近邻插值兜底（261031 二轮）：压制
            // 单帧标志点噪声（mkN 小→dz 抖动，399 帧实测单点帧偏 10.6mm）与
            // mkN<2 缺测帧——平滑后仍 NaN 且 ±5 帧内无有效值→放弃该帧修正
            std::vector<float> dzSm(snap.obs.size(),
                                    std::numeric_limits<float>::quiet_NaN());
            if (dzAlign) {
                for (size_t i = 0; i < snap.obs.size(); ++i) {
                    const float raw = snap.obs[i].laserDzMm;
                    if (!std::isfinite(raw)) continue;
                    float w[5];
                    int wn = 0;
                    for (int d = -2; d <= 2; ++d) {
                        const auto j = static_cast<long>(i) + d;
                        if (j < 0 || j >= static_cast<long>(snap.obs.size())) continue;
                        const float v = snap.obs[static_cast<size_t>(j)].laserDzMm;
                        if (std::isfinite(v)) w[wn++] = v;
                    }
                    std::sort(w, w + wn);
                    dzSm[i] = w[wn / 2];
                }
                for (size_t i = 0; i < dzSm.size(); ++i) {
                    if (std::isfinite(dzSm[i])) continue;
                    long L = -1, R = -1;
                    for (long d = 1; d <= 5; ++d) {
                        if (i >= static_cast<size_t>(d) &&
                            std::isfinite(dzSm[i - static_cast<size_t>(d)])) {
                            L = static_cast<long>(i) - d;
                            break;
                        }
                    }
                    for (long d = 1; d <= 5; ++d) {
                        if (i + static_cast<size_t>(d) < dzSm.size() &&
                            std::isfinite(dzSm[i + static_cast<size_t>(d)])) {
                            R = static_cast<long>(i) + d;
                            break;
                        }
                    }
                    if (L >= 0 && R >= 0)
                        dzSm[i] = dzSm[static_cast<size_t>(L)] +
                                  (dzSm[static_cast<size_t>(R)] -
                                   dzSm[static_cast<size_t>(L)]) *
                                      static_cast<float>(static_cast<long>(i) - L) /
                                      static_cast<float>(R - L);
                    else if (L >= 0)
                        dzSm[i] = dzSm[static_cast<size_t>(L)];
                    else if (R >= 0)
                        dzSm[i] = dzSm[static_cast<size_t>(R)];
                }
            }
            // 261206 激光编辑排除（按来源帧）：已删位置附近的原料点不参与重放（详见 laser_edit_exclusion.h）。
            // 续采时已定案的删除带帧水位，只对定案之前的帧排除（定案之后重扫到同一位置的点是新的）；
            // 未定案的删除对全部帧生效。
            LaserEditLedger editLedger;
            if (hasLaserEditLedger_) editLedger = laserEditLedger_;
            // 未定案集的容差取到重放体素的对角线（三期全切修订 3）
            editLedger.add(laserEditExclusions_, LaserEditLedger::kAllFrames,
                           laserEditTolMm(0.5f, cfg_.laserVoxelSizeMm));
            const bool hasEditExcl = !editLedger.empty();
            // 261211 预筛：粗格位图先筛掉离一切已删位置都远的原料点，逐组查表（容差＋整格）
            // 只留给近处的——真机 18:41 趟数据实测：排除判定 1.9s → 1.0s（整格判定不增耗时）
            if (hasEditExcl) editLedger.preparePrefilter();
            const size_t editPosCount = laserEditExclusions_.size();
            size_t editDroppedPts = 0, editDroppedFrames = 0, editEmptyFrames = 0;
            std::vector<float> keptXyz;
            // 261212 BA 后逐帧体检（operators.global_ba.replayFrameHealthGate，默认关）：
            // 对 GBA 有效时的每帧按优化位姿＋全局标志点算一遍三维残差，残差超门或观测不足的帧不进重放
            GbaFrameHealthResult healthRes;
            if (cfg_.frameHealth.enabled && gba.success && !out_.gbaMarkers.empty()) {
                healthRes = evaluateGbaFrameHealth(snap.obs, out_.poses, out_.gbaMarkers, cfg_.frameHealth);
                out_.healthQuarantinedFrames = healthRes.quarantinedCount;
                if (healthRes.trippedFailsafe) {
                    JMW_LOG_WARN("07-GlobalOptim",
                        "[GlobalOptim] BA 后逐帧体检触发故障安全率帽: 拟隔离 {}/{} 帧超上限 {:.0f}% "
                        "（RMS>{:.2f}mm 或观测<{}，总体 RMSE={:.4f}mm）→ 自动撤销隔离，保留全部帧重放",
                        healthRes.rawQuarantinedCount, healthRes.evaluatedFrames,
                        100.0 * cfg_.frameHealth.maxQuarantineFrac,
                        cfg_.frameHealth.replayResidMm, cfg_.frameHealth.replayMinObs,
                        healthRes.rmse3dMm);
                } else {
                    JMW_LOG_INFO("07-GlobalOptim",
                        "[GlobalOptim] BA 后逐帧体检: 隔离 {}/{} 帧（RMS>{:.2f}mm 或观测<{}，总体 RMSE={:.4f}mm）",
                        healthRes.quarantinedCount, healthRes.evaluatedFrames,
                        cfg_.frameHealth.replayResidMm, cfg_.frameHealth.replayMinObs,
                        healthRes.rmse3dMm);
                }
            }
            // 261220 收工定档：数格 pass 与重放 pass 共用同一套「本帧投不投、投哪些点」判定——
            // 只判定、不过账（数格 pass 不能污染重放 pass 的统计量）。改投喂规则只改这一处。
            struct ReplayFramePrep {
                const std::vector<float>* xyz = nullptr;   // 将投喂的点（可能指向 keptXyz）
                const double* R = nullptr;
                double t[3] = {0.0, 0.0, 0.0};
                bool dzApplied = false;                     // 本帧做了 dz 对齐
                bool dzNoData = false;                      // 开了 dz 对齐但本帧无可用 dz
                bool editDropped = false;                   // 有原料点被删除账本过滤掉
                size_t editDroppedCount = 0;
                bool editEmpty = false;                     // 整帧原料都在被删格里
            };
            enum class ReplayFrameSkip : uint8_t { None, Quarantined, NoSlot, Gated, DzDropped };
            auto prepReplayFrame = [&](size_t i, ReplayFramePrep& p) -> ReplayFrameSkip {
                if (i < healthRes.quarantined.size() && healthRes.quarantined[i]) {
                    return ReplayFrameSkip::Quarantined;     // 261212 BA 后逐帧体检隔离帧
                }
                const size_t slot = snap.obs[i].laserCacheSlot;
                if (slot == FrameObs::kNoLaserSlot || slot >= snap.laserFrames.size()) {
                    return ReplayFrameSkip::NoSlot;         // 本帧无激光（A 帧/空帧）；防御
                }
                // 261031 八轮：live 融合门镜像——hold/skip 帧（位姿过期）live 从不融合；重放同门跳过
                //（此前无门全回灌＝GBA 后散点根因）
                if (snap.obs[i].laserFuse == 0) return ReplayFrameSkip::Gated;
                if (i >= out_.poses.size()) return ReplayFrameSkip::NoSlot;   // 防御：无优化位姿
                p.t[0] = out_.poses[i].t[0];
                p.t[1] = out_.poses[i].t[1];
                p.t[2] = out_.poses[i].t[2];
                if (dzAlign) {
                    const float dz = dzSm[i];
                    if (std::isfinite(dz)) {
                        if (std::fabs(dz) > dzGateMm) {
                            return ReplayFrameSkip::DzDropped;   // 双链错位超限＝该帧激光不可信
                        }
                        const double* R = out_.poses[i].R;
                        p.t[0] += R[2] * dz;      // R·[0,0,dz]（列 3）
                        p.t[1] += R[5] * dz;
                        p.t[2] += R[8] * dz;
                        p.dzApplied = true;
                    } else {
                        p.dzNoData = true;
                    }
                }
                p.R = out_.poses[i].R;
                p.xyz = &snap.laserFrames[slot];
                if (hasEditExcl) {
                    keptXyz.clear();
                    // 261212 双位姿排除（实时位姿 + 优化后位姿兜底，均受定案水位保护）：
                    // 彻底拦截经 GBA 位姿微调后挪回已删区域的漏网点进入终局点云与 Z6 终局网格
                    const size_t before = p.xyz->size() / 3;
                    const size_t kept = editLedger.filterDualPose(
                        *p.xyz, snap.obs[i].R_init, snap.obs[i].t_init,
                        p.R, p.t, static_cast<uint64_t>(i), keptXyz);
                    if (kept < before) {
                        p.editDropped = true;
                        p.editDroppedCount = before - kept;
                        p.xyz = &keptXyz;
                        if (kept == 0) p.editEmpty = true;
                    }
                }
                return ReplayFrameSkip::None;
            };
            // 261212 Z6 原版融合复刻重放构网（operators.zg_orig_fusion.enabled，默认关）
            std::unique_ptr<zfo::ZGOrigFusion> zgOrigEng;
#ifdef JMW_BUILD_CUDA
            std::unique_ptr<jmw::livemesh::LiveMeshGpuBuilder> gpuFinalMesh;
#endif
            std::vector<zfo::Pnf> zgOrigPnfBuf;
            size_t zgOrigFedFrames = 0;
            size_t zgOrigEligibleSeen = 0;
            size_t zgOrigStride = 1;
            // 261226 三期全切：Z6 GPU 构网器的顶点留作终版点云的回退（第 2 级，见下方 chooseFinalCloud）
            std::vector<float> tsdfFinalVerts;
            std::vector<uint32_t> tsdfFinalTris;
            std::vector<double> tsdfCamCenters;   // 3*K：各已灌 Z6 帧实际使用的光心（回退顶点的视线法线用）
            double gridUse = cfg_.zgOrigFusionCfg.grid;     // 重放表与 Z6 的格长：收工定档的结果；定档关／Z6 走 CPU＝请求格长
            std::vector<TsdfGridCandidate> trace;            // 定档候选（取该格长的估算槽数定重放表容量）
            std::vector<double> tsdfReplayCamCenters;       // 3*K：实际喂给重放表的各帧光心（终版视线法线用）
            size_t replayFedFrames = 0;                     // 重放消费者成功吃进的帧数（mc 模式日志用）
            double mcEstSlots = 0.0;                        // mc 模式：该格长的带内估算槽数（窄带估算×bandFactor；日志用）
            // 261226 收工「TSDF 接 MC」（设计 §6）：缺省（mc）＝带截断带 TSDF＋经典 MC、Z6 收工重放让位；
            // global_optim.finalSource=legacy 回到本设计之前的行为。mc 模式下即使 zg_orig_fusion.enabled=false
            // 也要定档与建表（终版点云必须出自 MC）；enabled 只管落盘
            const bool mcMode = !cfg_.finalSourceLegacy;
            if (cfg_.zgOrigFusionEnabled || mcMode) {
#ifdef JMW_BUILD_CUDA
                // Z6 走 GPU 后端，或 Z6 关但终版点云要 TSDF（Z6 开且 cpu 后端时不抢它的后端→终版走回退）；
                // mc 模式进这里只为定档——Z6 构网器在下方不建
                if (cfg_.zgOrigFusionUseGpu || mcMode) {
                    // 261220 收工定档（设计 docs/plans/2026-12-20-点云融合切换TSDF-二期-design.md §5）：
                    // 按将投喂的同一批帧数各候选格长的 TSDF 槽数，取装得下预算的最细格长。Z6 表到 85%
                    // 容量会静默停建——0.1 mm 档扫大物体时终版点云会静默丢掉后扫的区域。
                    // 只对 GPU 构网器生效（CPU 复刻件走自己的抽帧上限）。
                    if (cfg_.zgOrigFusionAutoFitGrid) {
                        // 枚举将投喂的帧（与重放同门）。被删除账本过滤过的帧，其点在共用缓冲
                        // keptXyz 里会被下一帧覆盖 → 拷一份稳定存储再记指针。
                        std::vector<TsdfCountFrame> countFrames;
                        std::vector<std::vector<float>> keptStore;
                        countFrames.reserve(snap.obs.size());
                        size_t countPts = 0;
                        ReplayFramePrep prep;
                        for (size_t i = 0; i < snap.obs.size(); ++i) {
                            if (prepReplayFrame(i, prep) != ReplayFrameSkip::None) continue;
                            if (prep.xyz->empty() || prep.editEmpty) continue;
                            TsdfCountFrame cf;
                            if (prep.xyz == &keptXyz) {
                                keptStore.push_back(*prep.xyz);
                                cf.xyz = keptStore.back().data();
                            } else {
                                cf.xyz = prep.xyz->data();
                            }
                            cf.n = static_cast<int>(prep.xyz->size() / 3);
                            std::copy(prep.R, prep.R + 9, cf.R);
                            std::copy(prep.t, prep.t + 3, cf.t);
                            countPts += static_cast<size_t>(cf.n);
                            countFrames.push_back(cf);
                        }
                        TsdfGridBudgetConfig bc;
                        bc.budgetSlots = std::max<long long>(1LL, cfg_.zgOrigFusionGridBudgetSlots);
                        bc.maxFactor = cfg_.zgOrigFusionGridMaxFactor;
                        if (mcMode) bc.bandFactor = cfg_.tsdfBandFactor;   // 261226：带内体素数≈窄带的 bandFactor 倍
                        if (mcMode) {
                            // mc 模式每槽的显存口径是数据 TSDF 的好几倍（表＋MC 输出缓冲，见 vram_budget.h）：
                            // 槽数预算取「配置预算」与「显存预算换算值」的小者，定档一次到位
                            size_t vFreeB = 0, vTotalB = 0;
                            if (cudaMemGetInfo(&vFreeB, &vTotalB) == cudaSuccess) {
                                const long long vramSlots = mcSlotBudgetFromVram(vFreeB, vTotalB);
                                if (vramSlots < bc.budgetSlots) {
                                    JMW_LOG_WARN("07-GlobalOptim",
                                        "[GlobalOptim] 收工 TSDF＋MC：显存预算内的带内槽数 {} 万 < 配置预算 {} 万"
                                        "（空闲 {}/{} MB）——按显存预算定档",
                                        vramSlots / 10000, bc.budgetSlots / 10000, vFreeB >> 20, vTotalB >> 20);
                                    bc.budgetSlots = std::max<long long>(1LL, vramSlots);
                                }
                            } else {
                                cudaGetLastError();                  // 取不到显存：按配置预算定档，建表时再按预算拦
                            }
                        }
                        const auto tc0 = std::chrono::steady_clock::now();
                        gridUse = chooseTsdfGrid(cfg_.zgOrigFusionCfg.grid, countFrames, bc, &trace);
                        out_.finalTsdfGridMm = gridUse;
                        const double countMs = std::chrono::duration<double, std::milli>(
                                                   std::chrono::steady_clock::now() - tc0).count();
                        std::string cand;
                        for (const auto& c : trace) {
                            char b[96];
                            if (c.slots < 10000LL)                       // 小数字直读（"0.0万"不可读）
                                std::snprintf(b, sizeof(b), " %.2fmm %s(%lld槽)", c.gridMm,
                                              c.overBudget ? "溢出" : "可行", c.slots);
                            else if (c.slots < 1000000LL)
                                std::snprintf(b, sizeof(b), " %.2fmm %s(%.1f万)", c.gridMm,
                                              c.overBudget ? "溢出" : "可行", c.slots / 10000.0);
                            else
                                std::snprintf(b, sizeof(b), " %.2fmm %s(%lld万)", c.gridMm,
                                              c.overBudget ? "溢出" : "可行", c.slots / 10000);
                            cand += b;
                        }
                        JMW_LOG_INFO("07-GlobalOptim",
                            "[GlobalOptim] 终局构网格长定档: 请求 {:.2f}mm → 采用 {:.2f}mm｜候选{}｜"
                            "点={} 帧={} 数格耗时 {:.0f}ms",
                            cfg_.zgOrigFusionCfg.grid, gridUse, cand, countPts, countFrames.size(),
                            countMs);
                        if (!trace.empty() && trace.back().overBudget) {
                            JMW_LOG_WARN("07-GlobalOptim",
                                "[GlobalOptim] 终局构网格长定档：最粗候选 {:.2f}mm 仍超预算（{} 万槽）——"
                                "{}",
                                gridUse, trace.back().slots / 10000,
                                mcMode ? "收工 TSDF＋MC 表可能重放中表满（可调大 zg_orig_fusion.gridMaxFactor／gridBudgetSlots）"
                                       : "Z6 表可能在重放中静默截断；可调大 zg_orig_fusion.gridMaxFactor／gridBudgetSlots");
                        }
                    }
                    if (!mcMode) {   // 261226 收工「TSDF 接 MC」：Z6 收工重放让位——mc 模式下不建 GPU 构网器
                    try {
                        auto gb = std::make_unique<jmw::livemesh::LiveMeshGpuBuilder>(
                            static_cast<float>(gridUse),
                            cfg_.zgOrigFusionMinHitFrames,
                            cfg_.zgOrigFusionCarveSteps);
                        if (gb->healthy()) {
                            gpuFinalMesh = std::move(gb);
                            JMW_LOG_INFO("07-GlobalOptim",
                                "[GlobalOptim] Z6 GPU 全量帧终局构网已启用: grid={}mm minHitFrames={} carveSteps={} (stride=1 零抽帧) out={}",
                                gridUse, cfg_.zgOrigFusionMinHitFrames,
                                cfg_.zgOrigFusionCarveSteps, cfg_.zgOrigFusionOutPath);
                        } else {
                            JMW_LOG_WARN("07-GlobalOptim",
                                "[GlobalOptim] GPU 终局构网初始化失败（回退 CPU Z6）: {}",
                                gb->lastError());
                        }
                    } catch (const std::exception& e) {
                        JMW_LOG_WARN("07-GlobalOptim",
                            "[GlobalOptim] GPU 终局构网构造异常（回退 CPU Z6）: {}", e.what());
                    }
                    }
                }
#endif
                // 未走 GPU 后端时，走原 CPU ZGOrigFusion（超 maxFrames 时均匀抽帧防耗时数十分钟）
                bool useCpuZ6 = true;
#ifdef JMW_BUILD_CUDA
                if (gpuFinalMesh || mcMode) useCpuZ6 = false;   // mc 模式：Z6 收工重放让位（GPU／CPU 后端都不建）
#endif
                // 261220：Z6 关（只为终版点云构网）时不建 CPU 复刻件
                if (useCpuZ6 && cfg_.zgOrigFusionEnabled && !mcMode) {
                    if (cfg_.zgOrigFusionMaxFrames > 0) {
                        size_t elig = 0;
                        for (size_t i = 0; i < snap.obs.size(); ++i) {
                            if (i < healthRes.quarantined.size() && healthRes.quarantined[i]) continue;
                            const size_t sl = snap.obs[i].laserCacheSlot;
                            if (sl == FrameObs::kNoLaserSlot || sl >= snap.laserFrames.size()) continue;
                            if (snap.obs[i].laserFuse == 0) continue;
                            ++elig;
                        }
                        const size_t cap = static_cast<size_t>(cfg_.zgOrigFusionMaxFrames);
                        if (elig > cap) zgOrigStride = (elig + cap - 1) / cap;
                    }
                    try {
                        zgOrigEng = std::make_unique<zfo::ZGOrigFusion>(cfg_.zgOrigFusionCfg);
                        JMW_LOG_INFO("07-GlobalOptim",
                            "[GlobalOptim] Z6 原版融合复刻（ZGOrigFusion）已启用: grid={}mm windowScale={} "
                            "threads={} stride={} (maxFrames={}) out={}",
                            cfg_.zgOrigFusionCfg.grid, cfg_.zgOrigFusionCfg.windowScale,
                            cfg_.zgOrigFusionCfg.threads, zgOrigStride, cfg_.zgOrigFusionMaxFrames,
                            cfg_.zgOrigFusionOutPath);
                    } catch (const std::exception& e) {
                        JMW_LOG_WARN("07-GlobalOptim",
                            "[GlobalOptim] ZGOrigFusion 构造失败（跳过）: {}", e.what());
                        zgOrigEng.reset();
                    }
                }
            }
            out_.finalTsdfGridMm = gridUse;
            std::string replayTableDesc;                  // 已建重放表的描述（日志用；空＝测试注入或未建成）
            std::string replayTableWhy;                   // 重放表没建成的原因（显存不足／开关关闭／构造失败；带给 02 的回退原因）
            if (!replayLaser_) {
                double estSlots = 0.0;                    // 该格长的估算槽数（定档 trace；未定档＝未知）
                for (const auto& c : trace)
                    if (std::fabs(c.gridMm - gridUse) < 1e-9) estSlots = static_cast<double>(c.slots);
                if (mcMode && estSlots > 0.0)
                    estSlots *= std::max(1.0, cfg_.tsdfBandFactor);   // 261226：带截断带的体素数≈窄带的 bandFactor 倍
                mcEstSlots = estSlots;
                if (estSlots > 0.95 * static_cast<double>(kMaxTsdfSlots))
                    JMW_LOG_WARN("07-GlobalOptim",
                        mcMode ? "[GlobalOptim] 收工 TSDF＋MC 表将满：格长 {:.2f}mm 带内估算 {} 槽 > 2^26 的 95%——网格可能不完整"
                               : "[GlobalOptim] 数据 TSDF 重放表将满：格长 {:.2f}mm 估算 {} 槽 > 2^26 的 95%——终版可能截断",
                        gridUse, estSlots);
                size_t freeB = 0, totalB = 0;
                TsdfVramFit fit;
                McVramFit mcFit;                          // 261226 收工「TSDF 接 MC」：表容量＋MC 输出缓冲
                auto budgetWhy = [&]() {
                    return std::string(mcMode ? "显存预算内建不起收工 TSDF＋MC 表（空闲 "
                                              : "显存预算内建不起重放表（空闲 ")
                           + std::to_string(freeB >> 20) + "/" + std::to_string(totalB >> 20) + " MB）";
                };
                std::string why;                          // 第 1 级不可用的原因
                bool withinBudget = false;
                if (mcMode && !cfg_.shellMcEnabled) {
                    why = "收工 TSDF＋MC 已关闭（config tsdf_shell_mc.enabled=false）";
                } else if (cudaMemGetInfo(&freeB, &totalB) != cudaSuccess) {
                    cudaGetLastError();
                    why = budgetWhy();
                } else {
                    withinBudget = mcMode
                        ? chooseMcCapacityWithinBudget(estSlots, freeB, totalB, mcFit)
                        : chooseTsdfCapacityWithinBudget(tsdfSlotsForEstimated(estSlots),
                                                         cfg_.tsdfMaxSurfacePoints, freeB, totalB, fit);
                    if (!withinBudget) why = budgetWhy();
                }
                if (withinBudget) {
                    try {
                        if (mcMode) {
                            // 261226 收工「TSDF 接 MC」：带截断带 TSDF＋经典 MC 的重放表
                            replayLaser_ = std::make_unique<ShellMcReplayFuse>(shellMcParamsFor(cfg_, gridUse, mcFit));
                            replayTableDesc = std::to_string(mcFit.slotCount) + " 槽（带内估算 "
                                              + std::to_string(static_cast<long long>(estSlots)) + "，顶点上限 "
                                              + std::to_string(mcFit.maxVertices) + "，三角上限 "
                                              + std::to_string(mcFit.maxTriangles) + "）";
                        } else {
                            replayLaser_ = std::make_unique<TsdfReplayFuse>(
                                gridUse, fit.slotCount, fit.maxSurfacePoints, cfg_.tsdfMinHitFrames);
                            replayTableDesc = std::to_string(fit.slotCount) + " 槽（估算 "
                                              + std::to_string(static_cast<long long>(estSlots)) + "，提取缓冲 "
                                              + std::to_string(fit.maxSurfacePoints) + "）";
                        }
                    } catch (const std::exception& e) {
                        why = std::string(mcMode ? "收工 TSDF＋MC 表构造失败：" : "重放表构造失败：") + e.what();
                    }
                }
                if (replayLaser_ && mcMode)
                    JMW_LOG_INFO("07-GlobalOptim", "[GlobalOptim] 收工 TSDF＋MC 表已建: 格长 {:.2f}mm 容量 {}",
                                 gridUse, replayTableDesc);
                else if (replayLaser_)
                    JMW_LOG_INFO("07-GlobalOptim", "[GlobalOptim] 数据 TSDF 重放表已建: 格长 {:.2f}mm 容量 {}",
                                 gridUse, replayTableDesc);
                else if (mcMode)
                    JMW_LOG_WARN("07-GlobalOptim", "[GlobalOptim] {}——终版走回退链（保留会话层快照）", why);
                else
                    JMW_LOG_WARN("07-GlobalOptim", "[GlobalOptim] {}——终版走回退链（Z6 构网顶点／保留会话层快照）", why);
                replayTableWhy = why;                     // 空表＝建成；否则随终版回退原因带给 02
            }

            for (size_t i = 0; i < snap.obs.size(); ++i) {
                if (cancel.cancelled()) break;     // 帧间检查点
                if (cb && (i % 64) == 0)           // 261017 逐段进度（70→84%）
                    cb(70 + static_cast<int>(14.0 * static_cast<double>(i) /
                                             static_cast<double>(snap.obs.size())),
                       "laser 重融合重放");
                ReplayFramePrep prep;
                switch (prepReplayFrame(i, prep)) {
                    case ReplayFrameSkip::Quarantined:
                    case ReplayFrameSkip::NoSlot:
                        continue;
                    case ReplayFrameSkip::Gated:
                        ++laserGatedBySource;
                        continue;
                    case ReplayFrameSkip::DzDropped:
                        ++laserDzDropped;
                        continue;
                    case ReplayFrameSkip::None:
                        break;
                }
                if (prep.dzApplied) ++laserDzAligned;
                if (prep.dzNoData) ++laserDzNoData;
                if (prep.editDropped) {
                    editDroppedPts += prep.editDroppedCount;
                    ++editDroppedFrames;
                    if (prep.editEmpty) {
                        ++editEmptyFrames;
                        continue;                  // 整帧原料都在被删格里：无事可做
                    }
                }
                // 帧级兜异常（同 marker 重放口径——260927：异常帧计失败降级，不炸终局遍）
                const std::vector<float>* xyzIn = prep.xyz;
                const double* R = prep.R;
                const double* tUse = prep.t;
                const size_t slot = snap.obs[i].laserCacheSlot;   // 仅下方异常日志用
                try {
                    if (replayLaser_) {   // 表未建成：不计逐帧失败，由回退链交代
                        if (replayLaser_->fuse(*xyzIn, R, tUse)) {
                            tsdfReplayCamCenters.push_back(tUse[0]);
                            tsdfReplayCamCenters.push_back(tUse[1]);
                            tsdfReplayCamCenters.push_back(tUse[2]);
                            ++replayFedFrames;
                        } else {
                            ++laserFuseFails;
                        }
                    }
                } catch (const std::exception& e) {
                    ++laserFuseFails;
                    JMW_LOG_WARN("07-GlobalOptim",
                        "[GlobalOptim] 激光重放融合异常 frameId={}（slot={}）: {}（计失败续跑）",
                        snap.obs[i].frameId, slot, e.what());
                } catch (...) {
                    ++laserFuseFails;
                    JMW_LOG_WARN("07-GlobalOptim",
                        "[GlobalOptim] 激光重放融合未知异常（slot={}，计失败续跑）", slot);
                }
#ifdef JMW_BUILD_CUDA
                // 261212 GPU 全量帧终局构网：100% 喂入优化后位姿＋已排除删除点的帧（不抽 1/46）
                if (gpuFinalMesh && !xyzIn->empty()) {
                    const int np = static_cast<int>(xyzIn->size() / 3);
                    if (gpuFinalMesh->feedFrame(xyzIn->data(), np, R, tUse)) {
                        ++zgOrigFedFrames;
                        tsdfCamCenters.push_back(tUse[0]);
                        tsdfCamCenters.push_back(tUse[1]);
                        tsdfCamCenters.push_back(tUse[2]);
                    }
                }
#endif
                // 261212 Z6 原版融合复刻同步灌帧（OpenCV → ZG 坐标共轭，z 取反；
                // P17 根修：按扫描线串点 OrderAlongScanLines 后再灌入，满足阶段 2 ≤2mm 相邻点契约）
                if (zgOrigEng && !xyzIn->empty() && ((zgOrigEligibleSeen++ % zgOrigStride) == 0)) {
                    const size_t np = xyzIn->size() / 3;
                    const float* src = xyzIn->data();
                    std::vector<float> xyzZg(np * 3);
                    for (size_t qi = 0; qi < np; ++qi) {
                        xyzZg[3 * qi + 0] = src[3 * qi + 0];
                        xyzZg[3 * qi + 1] = src[3 * qi + 1];
                        xyzZg[3 * qi + 2] = -src[3 * qi + 2];
                    }
                    std::vector<int> scanOrder;
                    zfo::OrderAlongScanLines(xyzZg.data(), static_cast<int>(np), scanOrder, 1.5f);
                    zgOrigPnfBuf.resize(np);
                    for (size_t qi = 0; qi < np; ++qi) {
                        const size_t oi = static_cast<size_t>(scanOrder[qi]);
                        auto& pf = zgOrigPnfBuf[qi];
                        pf.x = xyzZg[3 * oi + 0];
                        pf.y = xyzZg[3 * oi + 1];
                        pf.z = xyzZg[3 * oi + 2];
                        pf.nx = 0.0f; pf.ny = 0.0f; pf.nz = 0.0f;
                        pf.status = 0x0101u;
                    }
                    double Rz[9], tz[3];
                    zg::conjugatePoseToZg(out_.poses[i].R, tUse, Rz, tz);
                    const double pose16[16] = {
                        Rz[0], Rz[1], Rz[2], tz[0],
                        Rz[3], Rz[4], Rz[5], tz[1],
                        Rz[6], Rz[7], Rz[8], tz[2],
                        0.0,   0.0,   0.0,   1.0
                    };
                    if (zgOrigEng->InsertFrames(zgOrigPnfBuf.data(), static_cast<int>(np), pose16)) {
                        ++zgOrigFedFrames;
                    }
                }
            }
#ifdef JMW_BUILD_CUDA
            // 261212 GPU 全量帧终局网格提取与导出（OpenCV 世界系直出，零抽帧）
            if (gpuFinalMesh && !cancel.cancelled() && zgOrigFedFrames > 0) {
                if (cb) cb(88, "GPU 全量终局构网");
                std::vector<float> gv;
                std::vector<uint32_t> gt;
                if (gpuFinalMesh->finish(gv, gt) && !gv.empty() && !gt.empty()) {
                    const size_t nv = gv.size() / 3;
                    const size_t nt = gt.size() / 3;
                    // 261220 顶点/三角留给终版点云选源（与 Z6 开关无关）
                    tsdfFinalVerts = gv;
                    tsdfFinalTris = gt;
                    if (cfg_.zgOrigFusionEnabled) {
                        const bool wrOk = writeZgMeshBinaryPly(
                            cfg_.zgOrigFusionOutPath, gv.data(), nv, gt.data(), nt, false);
                        out_.zgOrigMeshGenerated = wrOk;
                        out_.zgOrigMeshPath = cfg_.zgOrigFusionOutPath;
                        out_.zgOrigMeshVerts = nv;
                        out_.zgOrigMeshTris = nt;
                        out_.zgOrigVertsOcv = std::move(gv);
                        out_.zgOrigTrisOcv = std::move(gt);
                        JMW_LOG_INFO("07-GlobalOptim",
                            "[GlobalOptim] Z6 GPU 全量帧终局构网完成: 帧={} (stride=1) 顶点={} 三角={} 导出{}({})",
                            zgOrigFedFrames, nv, nt, wrOk ? "成功" : "失败", cfg_.zgOrigFusionOutPath);
                    }
                } else {
                    JMW_LOG_WARN("07-GlobalOptim",
                        "[GlobalOptim] Z6 GPU 全量帧终局构网未产网格: 帧={} err={}",
                        zgOrigFedFrames, gpuFinalMesh->lastError());
                }
            }
#endif
            // 261212 Z6 原版融合复刻构网与 PLY 导出
            if (zgOrigEng && !cancel.cancelled() && zgOrigFedFrames > 0) {
                if (cb) cb(88, "Z6 原版复刻构网");
                zfo::MeshOut zmesh;
                std::string zerr;
                if (zgOrigEng->Reconstruct(zmesh, &zerr) && !zmesh.v.empty() && !zmesh.tri.empty()) {
                    const size_t nv = zmesh.v.size() / 3;
                    const size_t nt = zmesh.tri.size() / 3;
                    const bool wrOk = writeZgMeshBinaryPly(
                        cfg_.zgOrigFusionOutPath, zmesh.v.data(), nv,
                        zmesh.tri.data(), nt, true);
                    out_.zgOrigMeshGenerated = wrOk;
                    out_.zgOrigMeshPath = cfg_.zgOrigFusionOutPath;
                    out_.zgOrigMeshVerts = nv;
                    out_.zgOrigMeshTris = nt;
                    // 同步保留 OpenCV 世界系网格副本供关闭会话后直接推送 3D 视图显示
                    out_.zgOrigVertsOcv.resize(nv * 3);
                    for (size_t vi = 0; vi < nv; ++vi) {
                        out_.zgOrigVertsOcv[vi * 3 + 0] = zmesh.v[vi * 3 + 0];
                        out_.zgOrigVertsOcv[vi * 3 + 1] = zmesh.v[vi * 3 + 1];
                        out_.zgOrigVertsOcv[vi * 3 + 2] = -zmesh.v[vi * 3 + 2];
                    }
                    out_.zgOrigTrisOcv.resize(nt * 3);
                    for (size_t ti = 0; ti < nt; ++ti) {
                        out_.zgOrigTrisOcv[ti * 3 + 0] = zmesh.tri[ti * 3 + 0];
                        out_.zgOrigTrisOcv[ti * 3 + 1] = zmesh.tri[ti * 3 + 2];
                        out_.zgOrigTrisOcv[ti * 3 + 2] = zmesh.tri[ti * 3 + 1];
                    }
                    JMW_LOG_INFO("07-GlobalOptim",
                        "[GlobalOptim] Z6 原版融合复刻构网完成: 帧={} 顶点={} 三角={} 导出{}({})",
                        zgOrigFedFrames, nv, nt, wrOk ? "成功" : "失败", cfg_.zgOrigFusionOutPath);
                } else {
                    JMW_LOG_WARN("07-GlobalOptim",
                        "[GlobalOptim] Z6 原版融合复刻构网未产网格: 帧={} err={}",
                        zgOrigFedFrames, zerr);
                }
            }
            if (hasEditExcl)
                JMW_LOG_WARN("07-GlobalOptim",
                    "[GlobalOptim] 激光重放按来源排除已删点: 未定案 {} 个位置＋已定案 {} 组（{} 个位置，定案之前/全部帧按位置容差判）→ "
                    "不参与重放的原料点 {}（涉及 {} 帧，其中整帧 {} 帧）",
                    editPosCount, editLedger.groupCount(), editLedger.positionCount(),
                    editDroppedPts, editDroppedFrames, editEmptyFrames);
            if (dzAlign) {
                JMW_LOG_INFO("07-GlobalOptim",
                    "[GlobalOptim] 激光重放 DUAL-Z 对齐: 对齐={} 丢弃={} 无数据={} "
                    "门限={:.1f}mm（{}）",
                    laserDzAligned, laserDzDropped, laserDzNoData, dzGateMm,
                    laserDzAligned + laserDzDropped + laserDzNoData > 0
                        ? "逐帧补偿两链口径"
                        : "本会话无激光帧");
            }
            if (laserGatedBySource > 0)
                JMW_LOG_INFO("07-GlobalOptim",
                    "[GlobalOptim] 激光重放融合门: 拦截 hold/skip 位姿过期帧 {} "
                    "（与 live 融合同门——261031 八轮散点根治）", laserGatedBySource);
            if (!cancel.cancelled()) {
                out_.laserReplayed = true;
                std::vector<float> tsdfReplayXyz;
                // 261226 收工「TSDF 接 MC」（设计 §6.3／§6.4）：mc 模式只抽壳一次——网格给显示通道（字段名沿用
                // zgOrig*，只改注释与日志）与落盘（zg_orig_fusion.enabled 的含义＝收工落盘 MC 网格）；
                // 顶点即终版点云（与显示的是同一张网格，不为取点再跑一遍 MC）
                if (mcMode && replayLaser_ && laserFuseFails == 0) {
                    if (cb) cb(88, "TSDF＋MC 抽壳");
                    if (replayLaser_->extractMesh(out_.zgOrigVertsOcv, out_.zgOrigTrisOcv)) {
                        const size_t nv = out_.zgOrigVertsOcv.size() / 3, nt = out_.zgOrigTrisOcv.size() / 3;
                        out_.zgOrigMeshVerts = nv;
                        out_.zgOrigMeshTris = nt;
                        tsdfReplayXyz = out_.zgOrigVertsOcv;       // 终版点云＝这张网格的顶点
                        if (cfg_.zgOrigFusionEnabled) {
                            const bool wrOk = writeZgMeshBinaryPly(
                                cfg_.shellMcOutPath, out_.zgOrigVertsOcv.data(), nv,
                                out_.zgOrigTrisOcv.data(), nt, false);
                            out_.zgOrigMeshGenerated = wrOk;
                            out_.zgOrigMeshPath = cfg_.shellMcOutPath;
                            JMW_LOG_INFO("07-GlobalOptim", "[GlobalOptim] 收工 TSDF＋MC 网格落盘{}({})",
                                         wrOk ? "成功" : "失败", cfg_.shellMcOutPath);
                        }
                        const auto* mcFuse = dynamic_cast<const ShellMcReplayFuse*>(replayLaser_.get());
                        JMW_LOG_INFO("07-GlobalOptim",
                            "[GlobalOptim] 收工 TSDF＋MC: 定档 {:.2f}mm → 成网 {:.2f}mm｜顶点={} 三角={}｜重放帧={}｜"
                            "在用槽={}（带内估算 {}）",
                            gridUse, mcFuse ? mcFuse->voxelSize() : static_cast<float>(gridUse), nv, nt, replayFedFrames,
                            mcFuse ? mcFuse->slotsInUse() : 0, static_cast<long long>(mcEstSlots));
                    } else {
                        out_.zgOrigVertsOcv.clear();
                        out_.zgOrigTrisOcv.clear();
                        out_.zgOrigMeshVerts = 0;
                        out_.zgOrigMeshTris = 0;
                        JMW_LOG_WARN("07-GlobalOptim", "[GlobalOptim] 收工 TSDF＋MC 抽壳失败或为空");
                    }
                }
                if (!mcMode && replayLaser_) {
                    if (cb) cb(85, "终版激光提取");
                    if (!replayLaser_->extract(tsdfReplayXyz)) {
                        JMW_LOG_WARN("07-GlobalOptim", "[GlobalOptim] 数据 TSDF 重放提取失败或为空");
                        tsdfReplayXyz.clear();
                    }
                }
                // 三级回退（设计 §6.3；纯判定 chooseFinalCloud）：① mc 模式＝MC 顶点／legacy＝数据 TSDF 重放
                // → ② Z6 构网顶点（mc 模式下收工不构 Z6——入参给空，恒不命中）→ ③ 未替换
                const bool z6Fallback = !mcMode;
                FinalCloudChoice pick = chooseFinalCloud(
                    replayLaser_ && laserFuseFails == 0, std::move(tsdfReplayXyz), tsdfReplayCamCenters,
                    mcMode ? FinalCloudSource::McVertices : FinalCloudSource::TsdfReplay,
                    z6Fallback ? tsdfFinalVerts : kNoFloats,
                    z6Fallback ? tsdfFinalTris : kNoUInt32s,
                    z6Fallback ? tsdfCamCenters : kNoDoubles);
                out_.finalCloudSource = pick.source;
                out_.finalCloudReason = pick.reason;
                // 261226：重放表没建成时（显存不足／开关关闭／构造失败），把具体原因并进回退原因——
                // 02 的「激光终版未替换」日志与 1609 事件据此说清是哪一种，而不只是「表未建成」
                if (pick.source == FinalCloudSource::None && !replayLaser_ && !replayTableWhy.empty())
                    out_.finalCloudReason = replayTableWhy + "；" + pick.reason;
                out_.laserXyzFinal = std::move(pick.xyz);
                out_.laserNrmFinal = std::move(pick.nrm);
                switch (pick.source) {
                    case FinalCloudSource::McVertices: {
                        const auto* mcFuse = dynamic_cast<const ShellMcReplayFuse*>(replayLaser_.get());
                        JMW_LOG_INFO("07-GlobalOptim",
                            "[GlobalOptim] 终版点云来源=MC 顶点: 点={} 法线={}｜定档 {:.2f}mm → 成网 {:.2f}mm｜在用 {} 槽"
                            "（带内估算 {}——实测量／估算量供修正 tsdfBandFactor）",
                            out_.laserXyzFinal.size() / 3, out_.laserNrmFinal.size() / 3, gridUse,
                            mcFuse ? mcFuse->voxelSize() : static_cast<float>(gridUse),
                            mcFuse ? mcFuse->slotsInUse() : 0, static_cast<long long>(mcEstSlots));
                        break;
                    }
                    case FinalCloudSource::TsdfReplay: {
                        const auto* t = dynamic_cast<const TsdfReplayFuse*>(replayLaser_.get());
                        JMW_LOG_INFO("07-GlobalOptim",
                            "[GlobalOptim] 终版点云来源=数据 TSDF 重放: 点={} 法线={} 格长={:.2f}mm｜重放表={}｜在用 {} 槽",
                            out_.laserXyzFinal.size() / 3, out_.laserNrmFinal.size() / 3, gridUse,
                            replayTableDesc.empty() ? "测试注入" : replayTableDesc,
                            t ? t->slotsInUse() : 0);
                        break;
                    }
                    case FinalCloudSource::Z6Vertices:
                        JMW_LOG_WARN("07-GlobalOptim",
                            "[GlobalOptim] 终版点云来源=Z6 构网顶点（回退；{}）: 点={}",
                            pick.reason, out_.laserXyzFinal.size() / 3);
                        break;
                    default:
                        quality = Scanner::QualityFlag::Degraded;
                        JMW_LOG_WARN("07-GlobalOptim",
                            "[GlobalOptim] 终版点云三级回退均未成形（{}）——保留会话层快照，质量降级", pick.reason);
                        if (sink_ && laserFuseFails == 0)
                            sink_->report(Scanner::QualityFlag::Degraded, kEvtLaserReplayFail,
                                          "终版点云未替换（保留会话层快照）：" + out_.finalCloudReason);
                }
            }
            if (laserFuseFails > 0) {
                // 部分帧融合失败：修正后激光点云可能不全 → Degraded（每 run 上报一次，
                // 失败不中断重放——后续帧照常尝试）
                quality = Scanner::QualityFlag::Degraded;
                if (sink_)
                    sink_->report(Scanner::QualityFlag::Degraded, kEvtLaserReplayFail,
                                  "激光重放融合部分失败 " + std::to_string(laserFuseFails) +
                                      "/" + std::to_string(snap.obs.size()) +
                                      " 帧（修正后激光点云可能不全）");
            }
        }
    }
#endif

    if (cancel.cancelled()) {
        out_.cancelled = true;
        out_.quality = Scanner::QualityFlag::Degraded;
        return Scanner::Result::degraded("GlobalOptim 已取消（激光重放帧间检查点），"
                                         "部分结果可用");
    }

    // —— 步骤 5：点云入库（句柄 tag 形态交接）+ 完成事件 ——
    if (cb) cb(90, "点云入库");
    if (cloudRepo_) {
        const std::string tag = std::string("globaloptim|frames=") +
                                std::to_string(out_.frameCount) + "|markers=" +
                                std::to_string(out_.markerCloud.size()) + "|laserReplayed=" +
                                (out_.laserReplayed ? "1" : "0") + "|quality=" + qualityName(quality);
        bool wrote = false;
        std::string writeErr;
        try {
            wrote = cloudRepo_->write(tag);
        } catch (const std::exception& e) {
            writeErr = e.what();
        } catch (...) {
            writeErr = "unknown exception";
        }
        if (!wrote && sink_)
            sink_->report(Scanner::QualityFlag::Fault, kEvtRepoWriteFail,
                          "点云入库失败" + (writeErr.empty() ? std::string() : ": " + writeErr));
    }
    out_.quality = quality;
    if (sink_)
        sink_->reportCompletion(quality, kEvtDone,
                                std::string("scan final | GBA ") +
                                    (out_.gbaSuccess ? "ok" : "fail(fallback)") +
                                    " | frames=" + std::to_string(out_.frameCount) +
                                    " markers=" + std::to_string(out_.markerCloud.size()) +
                                    " laserReplayed=" + (out_.laserReplayed ? "1" : "0"));

    // —— 步骤 6：解冻 + 推送修正点云 ——
    if (sceneFeed_) {
        sceneFeed_->notifyFreeze(false);
        unfreeze.dismissed = true;
        CloudViewHandle h;
        h.hostMarker = &out_.markerCloud;   // 稳定存储（out_ 成员，存活至下次 run）
        h.deviceLaser = nullptr;
        sceneFeed_->pushCloudSnapshot(h);
    } else {
        unfreeze.dismissed = true;          // sceneFeed 空 → 从未冻结（guard 空指针安全）
    }

    // 批算结果汇总（一次性——质量定责的最终账本：GBA 成败/迭代/RMSE/重放/降级）
    JMW_LOG_INFO("07-GlobalOptim",
        "[GlobalOptim] 完成: GBA={} 迭代={} 初RMSE={:.4f} 末RMSE={:.4f} 帧数={} "
        "marker云={} 激光重放={} 激光降级={} 取消={} 质量={}",
        out_.gbaSuccess, out_.gbaStats.ceresIterations,
        out_.gbaStats.initialRMSE, out_.gbaStats.finalRMSE, out_.frameCount,
        out_.markerCloud.size(), out_.laserReplayed, out_.laserDegraded,
        out_.cancelled, qualityName(quality));

    if (cb) cb(100, "global optim done");
    return quality == Scanner::QualityFlag::Normal
               ? Scanner::Result::ok("global optim done")
               : Scanner::Result::degraded("global optim done (degraded)");
}

// ============================================================================
// IPipelineObject 适配：start=后台 run（attachObs 观测源）；stop=cancel+join
// ============================================================================
void GlobalOptimObject::attachObs(FrameObsAccumulator& obs) { attachedObs_ = &obs; }

Scanner::Result GlobalOptimObject::start() {
    std::lock_guard<std::mutex> lock(runMutex_);
    if (running_.load())
        return Scanner::Result::fail("global optim already running");
    if (!configured_)
        return Scanner::Result::fail("GlobalOptimObject::start: 须先 configure");
    if (!attachedObs_)
        return Scanner::Result::fail("GlobalOptimObject::start: 须先 attachObs(...)");
    if (worker_.joinable()) worker_.join();

    auto token = std::make_shared<CancelToken>();
    cancelToken_ = token;                    // 管道持有；worker 捕获共享保活
    FrameObsAccumulator* obs = attachedObs_;
    running_.store(true);                    // 先置位（runLocked 的 guard 负责清位）
    try {
        worker_ = std::thread([this, token, obs] { runLocked(*obs, nullptr, *token); });
    } catch (...) {                          // 线程构造失败：复位标志/令牌，不留卡死态
        running_.store(false);
        cancelToken_.reset();
        return Scanner::Result::fail("global optim failed to start worker thread");
    }
    return Scanner::Result::ok("global optim started (background run)");
}

void GlobalOptimObject::stop() {
    // 锁内取令牌共享引用再 cancel：与 start() 重建令牌互斥（消 UAF 窗口，同 B 模式）
    std::shared_ptr<CancelToken> token;
    {
        std::lock_guard<std::mutex> lock(runMutex_);
        token = cancelToken_;
    }
    if (token) token->cancel();
    std::thread local;
    {
        std::lock_guard<std::mutex> lock(runMutex_);
        local = std::move(worker_);
    }
    if (local.joinable()) local.join();
}

bool GlobalOptimObject::isRunning() const { return running_.load(); }

} // namespace Scanner::pipeline
