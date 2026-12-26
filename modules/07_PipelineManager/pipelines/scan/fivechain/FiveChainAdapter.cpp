// FiveChainAdapter.cpp — 适配层实现（自持算子宿主＋07 桥）＋FcHarnessCompat 方法实现
#include "FiveChainAdapter.h"
#include "harness.h"

#include "pipelines/ISceneFeed.h"
#include "ICloudWarehouse.h"
#include "scanning/preprocess/mask_separation/laser_markingpoint_mask_separation_cuda.h"
#include "scanning/fusion/laser_cloud_fuse_cuda/laser_cloud_fuse_cuda.h"
#include "core/marker/marker_cloud_fuse_cpu/marker_cloud_fuse_cpu.h"
#include "sched/IFrameSource.h"
#include "SlotRing.h"
#include "EnhancedFrame.h"
#include "fc_executor.h"
#include "fc_session_resume.h"   // 261206 会话内续采：会话帧号／已删位置索引／配置
#include "fc_live_tsdf_push.h"   // 261221 二期步骤 2：数据 TSDF 快照 → UI 块（纯逻辑）
#include "fc_tv_image.h"         // 261207 T/V 管号诊断：激光线主方向角（图像判管号的独立估计）
#include "fc_tv_img_worker.h"    // 261207 同上：后台算方向角的工作器（不占链线程）
#include "live_mesh_api.h"       // 261212 自 zg_chain 沙盒移植：实时三角面预览引擎

#include <cuda_runtime.h>
#include <opencv2/core/cuda_stream_accessor.hpp>
#include <opencv2/cudaarithm.hpp>    // cv::cuda::sum（激光掩膜内容检查）
#include <opencv2/imgcodecs.hpp>    // 诊断帧转储
#include <chrono>
#include <cstdio>
#include <fstream>
#include <filesystem>
#include <array>
#include <algorithm>

#include <spdlog/spdlog.h>
#include "jmw_logging.h"
#include "ccl_cpu.h"

namespace Scanner::pipeline {

namespace {
// 261103 地图 EMA 系数：库位置/法线按 α 慢融合成「历史累积地图」——原
// 「最新观测整覆盖」＝滚动快照，flow 绝对锚定拿到的地图位置逐位等于上帧
// 累积坐标（锚定空转——261031 复核实测 MK 统计逐位不变的机制根源）。
// env JMW_FC_MAPEMA=α（默认 0.1；1.0＝旧覆盖语义 A/B）
const double kMapEma = [] {
    const char* e = getenv("JMW_FC_MAPEMA");
    return e ? atof(e) : 0.1;
}();

// 261205 地图身份统一口径（人工裁定「只根据位置判断是否是同一个标志点」「统一」）：是不是
// 同一个地图点只看位置——不看标志点来源、法线不参与、两条写图路径（兜底配准／帧间跟踪
// 收编）同一规则。背景：从严门控真机趟地图 181 点 vs 工件 20 个真标志点——发号记录全是
// 「超出 2mm 合并半径」，重复点离已有地图点 2.0~7.6mm（各帧位姿误差）；原「法线同向」门
// 对新校验补收的标志点（无真实法线）必拒。半径可配：config fivechain_operators.json 的
// map_identity.mergeRadiusMm（缺省 10mm）；新建下限＝2×半径。
// 261205 晚：身份判定 fcMapIdentity 与「新点候选确认」一起迁入 fc_map_admission.h——纯函数、
// 可单测，帧间跟踪收编与重定位（fuse）两条写图路径共用同一实现（此前 fuse 路径对新点当帧
// 立即发号，单帧误检出因此入图）。此处保留原名可见，调用点与注释口径不用改。
using fc::fcMapIdentity;

/// 读配置里的地图身份合并半径（mm）；缺省或非法（≤0／非有限）回退 fc::kFcMapMergeDefaultMm
double fcMapMergeMmOf(const nlohmann::json& ops) {
    double r = fc::kFcMapMergeDefaultMm;
    if (ops.contains("map_identity") && ops.at("map_identity").is_object()) {
        const auto& m = ops.at("map_identity");
        if (m.contains("mergeRadiusMm") && m.at("mergeRadiusMm").is_number())
            r = m.at("mergeRadiusMm").get<double>();
    }
    if (!std::isfinite(r) || r <= 0.0) r = fc::kFcMapMergeDefaultMm;
    return r;
}

/// 发号／候选留痕开关（261205；开发阶段诊断常开，env JMW_FC_MINTLOG=0 关）
bool fcMintLogOn() {
    static const bool on = [] {
        const char* e = getenv("JMW_FC_MINTLOG");
        return !(e != nullptr && e[0] == '0');
    }();
    return on;
}

/// 261205 误匹配归因证据：离地图很远的新候选首见／发号时，把该检出的左右目椭圆证据写进日志
///（像素矩心·长短轴·内点／边缘点、行差、视差、常规校验拒因）。背景：该趟假点 gid=20 的出生帧
/// 无逐对明细、帧图像也未转储，图像层面成因无法确证——此后同类事件可直接从日志核对形态。
/// 椭圆证据取自 p.ellL/p.ellR（椭圆拟合全表；下标＝左右目椭圆编号）
void fcLogSightingEvidence(const char* tag, const calib::MarkerReconstructResult& m,
                           const scr::CycleProductsCompat& p, int holdStreak, size_t poolSize,
                           long long frame) {
    if (!fcMintLogOn()) return;
    auto ell = [](const std::vector<calib::EllipseFitCPUResult>& v, int idx) -> std::string {
        if (idx < 0 || idx >= static_cast<int>(v.size())) return std::string("-");
        const auto& e = v[static_cast<size_t>(idx)];
        return fmt::format("u={:.1f} v={:.1f} a={:.1f}/{:.1f}px in={}/{}",
                           e.centerX, e.centerY, e.majorAxis, e.minorAxis,
                           e.inlierCount, e.totalPointCount);
    };
    auto center = [](const std::vector<calib::EllipseFitCPUResult>& v, int idx,
                     double& u, double& vv) -> bool {
        if (idx < 0 || idx >= static_cast<int>(v.size())) return false;
        u = v[static_cast<size_t>(idx)].centerX;
        vv = v[static_cast<size_t>(idx)].centerY;
        return true;
    };
    std::string why = "-";
    for (const auto& dg : p.conic.diagnostics) {
        if (dg.leftIdx != m.leftEllipseIdx || dg.rightIdx != m.rightEllipseIdx) continue;
        why = fmt::format("{} 半径={:.2f}mm 残差={:.2f}px 轴比={:.3f}",
                          calib::ConicFailReasonName(dg.failReason),
                          dg.reconstructedRadiusMm, dg.reprojResidualPx, dg.sectionAxisRatio);
        break;
    }
    double uL = 0.0, vL = 0.0, uR = 0.0, vR = 0.0;
    const bool hasC = center(p.ellL, m.leftEllipseIdx, uL, vL)
                   && center(p.ellR, m.rightEllipseIdx, uR, vR);
    JMW_LOG_INFO("07-FiveChain",
        "[FC-EVID] {} f={} 来源={} 左目#{} {} ｜右目#{} {} ｜dv={:.1f}px du={:.1f}px "
        "｜xyz=({:.1f},{:.1f},{:.1f})mm ｜常规校验={} ｜hold连击={} 候选池={}",
        tag, frame, (m.message == "geom") ? "兜底补收" : "常规",
        m.leftEllipseIdx, ell(p.ellL, m.leftEllipseIdx),
        m.rightEllipseIdx, ell(p.ellR, m.rightEllipseIdx),
        hasC ? (vL - vR) : 0.0, hasC ? (uL - uR) : 0.0,
        m.centerX, m.centerY, m.centerZ, why, holdStreak, poolSize);
}
}   // namespace

FiveChainAdapter::FiveChainAdapter(const FiveChainConfig& cfg,
                                   FrameObsAccumulator& obs,
                                   Scanner::data::ICloudWarehouse* warehouse,
                                   ISceneFeed* sceneFeed,
                                   const nlohmann::json* opJson)
    : cfg_(cfg), obs_(obs), warehouse_(warehouse), sceneFeed_(sceneFeed),
      opJson_(opJson) {
    // 算子参数：opJson 非空＝沙盒对拍口径（同参对拍）；空＝算子默认（产线）
    calib::LaserMarkingSeparationParams sepParams;
    if (opJson != nullptr && opJson->contains("mask_separation")) {
        try {
            sepParams = calib::LaserMarkingSeparationParams::fromJson(
                (*opJson)["mask_separation"]);
        } catch (const std::exception& e) {
            JMW_LOG_WARN("07-FiveChain",
                "[FiveChainAdapter] mask_separation 参数解析失败（用默认）: {}", e.what());
        }
    }
    // 261103 集成重放：新分离算子（sep epoch 签名族）CUDA Graph 改为内部
    // 自管理——原 useCudaGraph 外部开关与 JMW_FC_SEPNOGRAPH 诊断开关退役
    //（CONT4 结论「图路径确定性无恙」仍有效，内部默认即图路径）
    sepL_ = std::make_unique<calib::LaserMarkingSeparationCUDA>(sepParams);
    sepR_ = std::make_unique<calib::LaserMarkingSeparationCUDA>(sepParams);
    // 261103 显示链路旋钮 JSON 化：operators.display_push（minIntervalMs/
    // fullEvery）——改配置重启生效；缺文件/缺节/坏值回默认 500/10
    if (opJson != nullptr && opJson->contains("display_push")) {
        try {
            const auto& dp = (*opJson)["display_push"];
            if (const int v = dp.value("minIntervalMs", 0); v > 0)
                renderMinIntervalMs_ = v;
            if (const int v = dp.value("fullEvery", 0); v > 0)
                renderFullEvery_ = v;
        } catch (...) { /* 坏值回默认 */ }
    }
    // 261103 FC-RSTAT 配置盲区补口：打印「生效值」（JSON 覆盖或默认 500/10
    // ——display_push 是否真加载一眼可见，当天吃过静默回默认的亏）
    JMW_LOG_INFO("07-FiveChain",
        "[FiveChainAdapter] display_push: minIntervalMs={} fullEvery={}",
        renderMinIntervalMs_, renderFullEvery_);
    calib::LaserCloudFuseCUDAParams fp;
    fp.voxelSize = static_cast<float>(cfg_.voxelSizeMm);
    // 261213 按分辨率自适应融合初始槽位与 +10M 步长（防 12GB 显卡 50M->70M 扩容瞬间 4.8GB 峰值触发换页卡死 131s）：
    //   0.1~0.25mm 精细档起步 30M 槽（1.2GB），>0.25mm 常规档起步 16M 槽（0.64GB），步长 10M 槽（+400MB/次）
    size_t effReserve = static_cast<size_t>(cfg_.voxelReserve);
    if (effReserve >= 50000000) {
        effReserve = (cfg_.voxelSizeMm <= 0.25) ? 30000000 : 16000000;
    }
    size_t effGrow = static_cast<size_t>(cfg_.voxelGrowSlots);
    if (effGrow > 10000000) effGrow = 10000000;
    fp.reserveVoxelCount = effReserve;
    fp.growSlotCount = effGrow;
    fp.saturationThreshold = cfg_.voxelSatThreshold;   // 261103 用户定档 3（原算子默认 5）
    fp.collectStatistics = true;
    fuse_ = std::make_unique<calib::LaserCloudFuseCuda>(fp);
    JMW_LOG_INFO("07-FiveChain",
        "[FiveChainAdapter] 构造: voxel={}mm reserve={}M grow={}M graySlots={} opJson={}",
        cfg_.voxelSizeMm, effReserve / 1000000, effGrow / 1000000, cfg_.graySlots,
        opJson != nullptr ? "沙盒对拍参" : "产线默认");
    // 261221 二期步骤 2：数据 TSDF（config pointcloud_fusion.liveCloud=tsdf）。构造期建表＝早于
    // LiveMesh 会话启动，预览的显存选档会把这张表算进去；构造失败（显存不足等）回退首点并告警。
    tsdfExtractMinIntervalMs_ = cfg_.tsdfExtractMinIntervalMs;
    if (cfg_.liveCloudTsdf) {
        try {
            calib::LaserCloudTsdfCUDAParams tp;
            tp.voxelSize = static_cast<float>(cfg_.voxelSizeMm);
            tp.slotCount = cfg_.tsdfSlots;
            tp.minHitFrames = cfg_.tsdfMinHitFrames;
            tp.regridLoad = cfg_.tsdfRegridLoad;
            tp.maxVoxelSize = std::max(cfg_.tsdfMaxGridMm, static_cast<float>(cfg_.voxelSizeMm));
            tsdf_ = std::make_unique<calib::LaserCloudTsdfCuda>(tp);
            JMW_LOG_INFO("07-FiveChain",
                "[FiveChainAdapter] 数据 TSDF 已启用: grid={}mm slots={} minHitFrames={} regridLoad={} maxGrid={}mm 提取≥{}ms",
                cfg_.voxelSizeMm, cfg_.tsdfSlots, cfg_.tsdfMinHitFrames, cfg_.tsdfRegridLoad,
                tp.maxVoxelSize, tsdfExtractMinIntervalMs_);
        } catch (const std::exception& e) {
            tsdf_.reset();
            JMW_LOG_WARN("07-FiveChain", "[FiveChainAdapter] 数据 TSDF 构造失败，回退首点：{}", e.what());
        }
    }
}

FiveChainAdapter::~FiveChainAdapter() {
    stopRealtime();
    stop();
}

unsigned FiveChainAdapter::fineRowModeWiring() const {
    if (!harness_) return 0;
    const auto& L = harness_->laserOps_;
    unsigned m = 0;
    if (L.flatRowL_) m |= 1u;
    if (L.flatRowR_) m |= 2u;
    if (L.flatRowL_ && L.flatRowR_
        && L.flatRowL_->GetParams().scanAxis == 1 && L.flatRowR_->GetParams().scanAxis == 1) m |= 4u;
    if (L.flatL_ && L.flatR_
        && L.flatL_->GetParams().scanAxis == 0 && L.flatR_->GetParams().scanAxis == 0) m |= 8u;
    return m;
}

Scanner::Result FiveChainAdapter::start() {
    if (active_.load()) return Scanner::Result::fail("五链适配器已激活");
    active_.store(true);
    return Scanner::Result::ok("fivechain adapter started");
}

void FiveChainAdapter::stop() {
    if (!active_.exchange(false)) return;
    JMW_LOG_INFO("07-FiveChain", "[FiveChainAdapter] 停止");
}

void FiveChainAdapter::ensureGrayLanes(int slots) {
    if (static_cast<int>(grayLanesL_.size()) >= slots) return;
    grayLanesL_.resize(static_cast<size_t>(slots));
    grayLanesR_.resize(static_cast<size_t>(slots));
}

void FiveChainAdapter::onFrameDone(uint64_t frameId, const double R[9], const double T[3],
                                   const std::vector<MarkerObs>& markers,
                                   const std::vector<float>& laserXyz) {
    FrameObs fo;
    fo.frameId = frameId;
    for (int i = 0; i < 9; ++i) fo.R_init[i] = R[i];
    for (int i = 0; i < 3; ++i) fo.t_init[i] = T[i];
    fo.markerObs = markers;
    obs_.push(std::move(fo), laserXyz);
}

// ============================================================================
// FcHarnessCompat 方法实现（从沙盒 harness.cpp 提取的算法体——逐段对应）
// ============================================================================

// ============================================================================
// 【G′·三合一大图】261103 自 fullgpu harness trySubmitBigGraph_ 移植——
// 1b 段（flat 延迟块＋undistort＋interp scan+link）单图捕获/发射。
// 暖机 2 帧（走常规路径保证缓冲面世）→第 3 帧 ThreadLocal 捕获→稳态签名
// 校验通过 graphLaunch（省 ~28 launch/帧）。epoch 签名（六实例＋几何）变化
// →毁图重捕。失败＝本帧走常规路径（大图臂整体放弃）。
// ============================================================================
bool FcHarnessCompat::trySubmitBigGraph_(LaserOps& L, scr::CycleProductsCompat& p,
                                         const cv::cuda::GpuMat& gL,
                                         const cv::cuda::GpuMat& gR,
                                         cv::cuda::Stream& ls) {
    cudaStream_t cs = cv::cuda::StreamAccessor::getStream(ls);
    if (cs == nullptr || bigGraph_.disabled) return false;

    // ① 首帧暖机——Warmup 预建全缓冲体（flat/undist/interp——大图捕获的
    //    前置，否则捕获窗内扩容＝图损坏）
    if (bigGraph_.warm == 0) {
        L.flatL_->Warmup(gL.rows, gL.cols);
        L.flatR_->Warmup(gR.rows, gR.cols);
        L.undistGL_->Warmup(calib::FlatCenterExtractor::kOutCap);
        L.undistGR_->Warmup(calib::FlatCenterExtractor::kOutCap);
        L.interpL_->Warmup(calib::FlatCenterExtractor::kOutCap);
        L.interpR_->Warmup(calib::FlatCenterExtractor::kOutCap);
    }

    // ② 参数面刷（每帧图外 memcpy——lane 灰度/lmask 指针变化后须维护）
    if (!L.flatL_->PrepareBigGraph(gL, *p.sepL.d_laserMask)
        || !L.flatR_->PrepareBigGraph(gR, *p.sepR.d_laserMask)) {
        bigGraph_.disabled = true;   // 永久闸（不可恢复）
        return false;
    }
    FrontBigGraph::Sig cur{};
    cur.epFlatL = L.flatL_->GetParamsEpoch();
    cur.epFlatR = L.flatR_->GetParamsEpoch();
    cur.epUndL = L.undistGL_->GetParamsEpoch();
    cur.epUndR = L.undistGR_->GetParamsEpoch();
    cur.epIntL = L.interpL_->GetParamsEpoch();
    cur.epIntR = L.interpR_->GetParamsEpoch();
    if (!L.flatL_->GraphDims(cur.rows, cur.cols, cur.nbands)) return false;

    // ③ 签名失效（SetParams/参数变化/缓冲重建——epoch 变）→毁图
    if (bigGraph_.sigValid
        && std::memcmp(&cur, &bigGraph_.sig, sizeof(cur)) != 0) {
        bigGraph_.destroy();
    }

    // ④ 稳态签名通过→graphLaunch（+28 launch/帧常规路径省）
    if (bigGraph_.exec && bigGraph_.sigValid) {
        if (cudaGraphLaunch(bigGraph_.exec, cs) == cudaSuccess) {
            L.interpL_->MarkBigInFlight(ls);
            L.interpR_->MarkBigInFlight(ls);
            p.stegerL = L.flatL_->MakeDeferredShell();
            p.stegerR = L.flatR_->MakeDeferredShell();
            p.undistCudaL = L.undistGL_->MakeCapacityShell();
            p.undistCudaR = L.undistGR_->MakeCapacityShell();
            p.undistCudaL.d_line_ids = p.stegerL.d_line_ids;
            p.undistCudaR.d_line_ids = p.stegerR.d_line_ids;
            p.interpL = L.interpL_->MakeBigShell();
            p.interpR = L.interpR_->MakeBigShell();
            return true;
        }
        cudaGetLastError();
        bigGraph_.destroy();
        bigGraph_.disabled = true;
        return false;
    }

    // ⑤ 暖机帧 0/1——常规同源发射（不捕获；缓冲面世保证）
    if (bigGraph_.warm < 2) {
        ++bigGraph_.warm;
        calib::StegerResult shellL = L.flatL_->MakeDeferredShell();
        calib::StegerResult shellR = L.flatR_->MakeDeferredShell();
        if (!L.flatL_->EmitGraphBody(ls) || !L.flatR_->EmitGraphBody(ls))
            return false;
        auto uL = L.undistGL_->EmitAtCapacity(*shellL.d_centerPoints, ls);
        auto uR = L.undistGR_->EmitAtCapacity(*shellR.d_centerPoints, ls);
        if (!uL.success || !uR.success) return false;
        calib::EpipolarInterpResult iL, iR;
        if (!L.interpL_->EmitDeferredBody(*uL.d_rectifiedPoints,
                                          L.flatL_->GetDeviceCountPtr(), ls, iL)
            || !L.interpR_->EmitDeferredBody(*uR.d_rectifiedPoints,
                                             L.flatR_->GetDeviceCountPtr(), ls, iR))
            return false;
        L.interpL_->MarkBigInFlight(ls);
        L.interpR_->MarkBigInFlight(ls);
        p.stegerL = std::move(shellL);
        p.stegerR = std::move(shellR);
        p.undistCudaL = std::move(uL);
        p.undistCudaR = std::move(uR);
        p.undistCudaL.d_line_ids = p.stegerL.d_line_ids;
        p.undistCudaR.d_line_ids = p.stegerR.d_line_ids;
        p.interpL = std::move(iL);
        p.interpR = std::move(iR);
        return true;
    }
    ++bigGraph_.warm;

    // ⑥ 暖机完 2 帧→捕获（mask_sep 屏障后——WDDM 排空防线）
    cudaStreamSynchronize(cs);
    cudaError_t cerr = cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal);
    bool bodyOk = (cerr == cudaSuccess);
    calib::StegerResult shellL, shellR;
    calib::UndistortPointsResult uL, uR;
    try {
        if (bodyOk) {
            bodyOk = L.flatL_->EmitGraphBody(ls) && L.flatR_->EmitGraphBody(ls);
            shellL = L.flatL_->MakeDeferredShell();
            shellR = L.flatR_->MakeDeferredShell();
        }
        if (bodyOk) {
            uL = L.undistGL_->EmitAtCapacity(*shellL.d_centerPoints, ls);
            uR = L.undistGR_->EmitAtCapacity(*shellR.d_centerPoints, ls);
            bodyOk = uL.success && uR.success;
        }
        if (bodyOk) {
            calib::EpipolarInterpResult iL, iR;
            bodyOk = L.interpL_->EmitDeferredBody(*uL.d_rectifiedPoints,
                                                  L.flatL_->GetDeviceCountPtr(), ls, iL)
                  && L.interpR_->EmitDeferredBody(*uR.d_rectifiedPoints,
                                                  L.flatR_->GetDeviceCountPtr(), ls, iR);
        }
    } catch (const std::exception& e) {
        bodyOk = false;
        JMW_LOG_WARN("07-FiveChain", "[1bBigGraph] 捕获窗异常（退回常规路径）: {}", e.what());
    } catch (...) {
        bodyOk = false;
    }
    // EndCapture 大关（任一失败→僵尸图销毁）
    cudaGraph_t g = nullptr;
    const cudaError_t eerr = (cerr == cudaSuccess) ? cudaStreamEndCapture(cs, &g) : cerr;
    if (!bodyOk || eerr != cudaSuccess || !g) {
        if (g) cudaGraphDestroy(g);
        cudaGetLastError();
        if (++bigGraph_.attempts > 8) bigGraph_.disabled = true;
        return false;
    }
    cudaGraphExec_t ge = nullptr;
    if (cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0) != cudaSuccess || !ge) {
        if (ge) cudaGraphExecDestroy(ge);
        cudaGraphDestroy(g);
        cudaGetLastError();
        if (++bigGraph_.attempts > 8) bigGraph_.disabled = true;
        return false;
    }
    bigGraph_.destroy();
    bigGraph_.graph = g;
    bigGraph_.exec = ge;
    bigGraph_.sig = cur;
    bigGraph_.sigValid = true;
    size_t nn = 0;
    cudaGraphGetNodes(g, nullptr, &nn);
    JMW_LOG_INFO("07-FiveChain", "[FrontBigGraph] 捕获成功（flat+undist+1B, nodes={}）", nn);
    if (cudaGraphLaunch(bigGraph_.exec, cs) == cudaSuccess) {
        L.interpL_->MarkBigInFlight(ls);
        L.interpR_->MarkBigInFlight(ls);
        p.stegerL = L.flatL_->MakeDeferredShell();
        p.stegerR = L.flatR_->MakeDeferredShell();
        p.undistCudaL = L.undistGL_->MakeCapacityShell();
        p.undistCudaR = L.undistGR_->MakeCapacityShell();
        p.undistCudaL.d_line_ids = p.stegerL.d_line_ids;
        p.undistCudaR.d_line_ids = p.stegerR.d_line_ids;
        p.interpL = L.interpL_->MakeBigShell();
        p.interpR = L.interpR_->MakeBigShell();
        return true;
    }
    cudaGetLastError();
    bigGraph_.destroy();
    bigGraph_.disabled = true;
    return false;
}

int FcHarnessCompat::submitLaserFront(LaserOps& L, scr::CycleProductsCompat& p,
                                        bool record, int tubeIdx, int laneIdx,
                                        cv::cuda::Stream& ls) {
    (void)tubeIdx; (void)record;
    ensureGrayLanes(laneIdx + 1);
    auto& gL = d_grayLanesL_[static_cast<size_t>(laneIdx)];
    auto& gR = d_grayLanesR_[static_cast<size_t>(laneIdx)];
    if (!p.sepL.d_laserMask || p.sepL.d_laserMask->empty()) {
        fail("steger_fast", p, "d_laserMask 为空（本帧激光线未分离出）");
        return 0;
    }
    // 261028 根修：标点模式激光掩膜非空但全零——入口拦截。
    // 261103 集成重放【G′ 同族修复】：cv::cuda::sum 无流重载走 legacy(NULL)
    // 流同步，与 1a sep 大图捕获窗互斥＝cudaErrorStreamCaptureUnsupported
    //（对拍首轮即崩实锤）。新代沙盒算子已硬化（空掩膜由 flat 0 线→下游
    // 逐级优雅跳过），本检查降级为诊断件：env JMW_FC_MASKCHECK=1 启用
    //（启用时与图捕获存在互斥风险——仅离线诊断用）
    static const bool sMaskCheck = [] {
        const char* e = getenv("JMW_FC_MASKCHECK");
        return e && atoi(e) != 0;
    }();
    if (sMaskCheck) {
        const cv::Scalar s = cv::cuda::sum(*p.sepL.d_laserMask);
        if (s[0] < 1.0) {
            fail("steger_fast", p, "laser mask 全零（标点模式/无激光帧）");
            return 0;
        }
    }
    try {
        timeBegin();
        bool deferred = false;
        // 【G′·三合一大图】261103 自 fullgpu 移植——暖机 2 帧→捕获→稳态
        // graphLaunch（省 ~28 launch/帧）；JMW_NOGRAPH/JMW_1BBIGGRAPH=0 关
        const bool bigOn = [] {
            const char* ng = getenv("JMW_NOGRAPH");
            if (ng != nullptr && ng[0] == '1') return false;
            const char* e = getenv("JMW_1BBIGGRAPH");
            return !(e != nullptr && e[0] == '0');
        }();
        // 261107 终版：D 精细（tubeIdx=3）＝flatRowL_/R_ 行模式质心（对齐
        // fc 标定终版 rms 0.0751 表）——双实例纯选路零切换（单实例 scanAxis
        // 切换＝OpenCV 异常实证）；细线帧 big graph（列模式捕获不受影响）。
        const bool fineTube = (tubeIdx == 3);
        const bool useZg = (extractorMode_ == "zg" && L.zgL_ && L.zgR_
                            && (!fineTube || (L.zgFineL_ && L.zgFineR_)));
        const bool useSteger = (extractorMode_ == "steger" && L.stegerL_ && L.stegerR_);
        bool bigDone = false;
        if (bigOn && !useZg && !useSteger && L.flatL_ && L.flatR_ && !fineTube)
            bigDone = trySubmitBigGraph_(L, p, gL, gR, ls);
        if (bigDone) {
            // 大图整段完成（flat+undist+interp）；壳已填——undistort/interp
            // 常规段整段跳过（沙盒同款）
            L.lastDeferredKind_ = 0;
            return 1;   // deferred 口径：仍走排水（FinishInterp 幂等——图路径
                        // 只落精确 N/延迟段排水语义同构）
        }
        bool zgDeferred = false;
        L.lastDeferredKind_ = 0;
        L.evTimingOk_ = false;
        L.lastGpuExtUs_ = L.lastGpuUndUs_ = L.lastGpuIntUs_ = -1;
        cudaStream_t rawLs = cv::cuda::StreamAccessor::getStream(ls);
        if (!L.evExt0_) {
            cudaEventCreate(&L.evExt0_);
            cudaEventCreate(&L.evExt1_);
            cudaEventCreate(&L.evUnd1_);
            cudaEventCreate(&L.evInt1_);
        }
        if (L.evExt0_) cudaEventRecord(L.evExt0_, rawLs);
        if (useZg) {
            auto& zL = (fineTube && L.zgFineL_) ? L.zgFineL_ : L.zgL_;
            auto& zR = (fineTube && L.zgFineR_) ? L.zgFineR_ : L.zgR_;
            // 261212 ZG 左右目双流并行：左目走 ls，右目走独立非阻塞流 zgStreamR_，
            // 事件前后汇合，下游去畸变/插值仍在 ls 上严格等两目完成（结果逐位不变）
            if (!L.evZgFork_) {
                cudaEventCreateWithFlags(&L.evZgFork_, cudaEventDisableTiming);
                cudaEventCreateWithFlags(&L.evZgJoin_, cudaEventDisableTiming);
            }
            cudaStream_t rawRs = cv::cuda::StreamAccessor::getStream(L.zgStreamR_);
            if (L.evZgFork_ && L.evZgJoin_) {
                cudaEventRecord(L.evZgFork_, rawLs);
                cudaStreamWaitEvent(rawRs, L.evZgFork_, 0);
                p.stegerL = zL->ExecuteDeferred(gL, *p.sepL.d_laserMask, ls);
                p.stegerR = zR->ExecuteDeferred(gR, *p.sepR.d_laserMask, L.zgStreamR_);
                cudaEventRecord(L.evZgJoin_, rawRs);
                cudaStreamWaitEvent(rawLs, L.evZgJoin_, 0);
            } else {
                p.stegerL = zL->ExecuteDeferred(gL, *p.sepL.d_laserMask, ls);
                p.stegerR = zR->ExecuteDeferred(gR, *p.sepR.d_laserMask, ls);
            }
            deferred = true;
            zgDeferred = true;
            L.lastDeferredKind_ = (fineTube && L.zgFineL_) ? 2 : 1;
            if (!p.stegerL.success || !p.stegerR.success) {
                fail("steger_fast", p, p.stegerL.message + " | " + p.stegerR.message);
                return 0;
            }
            if (!p.stegerL.d_centerPoints || !p.stegerR.d_centerPoints
                || !p.stegerL.d_line_ids || !p.stegerR.d_line_ids) {
                fail("undistort_cuda", p, "laser_extract_zg 延迟路径 0 中心点（护栏）");
                return 1;
            }
        } else if (!useSteger && L.flatL_ && L.flatR_) {
            // flat 路径（细线＝列模式 deferred；D 精细＝flatRow 行模式质心——
            // 261107 终版双实例选路：零切换零 SetParams）
            const bool useFlatRow = (fineTube && L.flatRowL_ && L.flatRowR_);
            auto& flL = useFlatRow ? L.flatRowL_ : L.flatL_;
            auto& flR = useFlatRow ? L.flatRowR_ : L.flatR_;
            p.stegerL = flL->ExecuteDeferred(gL, *p.sepL.d_laserMask, ls);
            p.stegerR = flR->ExecuteDeferred(gR, *p.sepR.d_laserMask, ls);
            deferred = true;
            L.lastDeferredKind_ = useFlatRow ? 3 : 0;
            if (!p.stegerL.success || !p.stegerR.success) {
                fail("steger_fast", p, p.stegerL.message + " | " + p.stegerR.message);
                return 0;
            }
            // 261027 零点护栏（延迟路径——标点模式激光掩膜空/近空时 flat 产
            // 0 点，d_line_ids 可能为 null → undistort 解引用崩溃真机实证）
            if (!p.stegerL.d_centerPoints || !p.stegerR.d_centerPoints
                || !p.stegerL.d_line_ids || !p.stegerR.d_line_ids) {
                fail("undistort_cuda", p, "steger 延迟路径 0 中心点（护护栏）");
                return deferred ? 1 : 0;   // 延迟：仍须排水（防在飞 GPU 工作悬挂）
            }
        } else if (L.stegerL_ && L.stegerR_) {
            // steger_fast legacy 路径（分眼实例）
            L.stegerL_->SetCollectHostPoints(false);
            L.stegerR_->SetCollectHostPoints(false);
            p.stegerL = L.stegerL_->Execute(gL, *p.sepL.d_laserMask, ls,
                                            calib::GroupMode::Flat);
            p.stegerR = L.stegerR_->Execute(gR, *p.sepR.d_laserMask, ls,
                                            calib::GroupMode::Flat);
            if (!p.stegerL.success || !p.stegerR.success) {
                fail("steger_fast", p, p.stegerL.message + " | " + p.stegerR.message);
                return 0;
            }
            // 零点护栏（防 undistort 空解引用）
            if (!p.stegerL.d_centerPoints || !p.stegerR.d_centerPoints
                || p.stegerL.d_centerPoints->empty() || p.stegerR.d_centerPoints->empty()) {
                fail("undistort_cuda", p, "steger 0 中心点");
                return 0;
            }
        } else {
            fail("steger_fast", p, "LaserOps 未装配（flat/steger 均空）");
            return 0;
        }
        if (L.evExt1_) cudaEventRecord(L.evExt1_, rawLs);

        // undistort（延迟模式＝容量宽视图；legacy＝精确视图）
        // 双实例（沙盒 undistCudaL_/R_ 语义）：实时＝每帧温补快照 SetParams；
        // 离线对拍（metaValid=false）＝构造期沙盒标定参直用
        timeBegin();
        if (L.undistGL_ && L.undistGR_) {
            if (p.metaValid) {
                const bool snapChanged = !L.undistSnapValid_
                    || std::memcmp(L.undistSnapR1_.val, p.snapR1.val, sizeof(p.snapR1.val)) != 0
                    || std::memcmp(L.undistSnapR2_.val, p.snapR2.val, sizeof(p.snapR2.val)) != 0
                    || std::memcmp(L.undistSnapP1_.val, p.snapP1.val, sizeof(p.snapP1.val)) != 0
                    || std::memcmp(L.undistSnapP2_.val, p.snapP2.val, sizeof(p.snapP2.val)) != 0;
                if (snapChanged) {
                    calib::UndistortPointsParams ul, ur;
                    ul.cameraMatrix = K1_;  ul.distCoeffs = D1_;
                    ul.R = cv::Mat(p.snapR1); ul.P = cv::Mat(p.snapP1);
                    ur.cameraMatrix = K2_;  ur.distCoeffs = D2_;
                    ur.R = cv::Mat(p.snapR2);
                    // 右目 P(0,3)=-B·f 平移项置零（沙盒 L387-391 口径：v3/recon
                    // 消费"右目自身列坐标"约定——保留则 x 偏 -17.1 万像素 v3 全排除）
                    ur.P = cv::Mat(p.snapP2).clone();
                    if (ur.P.rows > 0 && ur.P.cols > 3)
                        ur.P.at<double>(0, 3) = 0.0;
                    L.undistGL_->SetParams(ul);
                    L.undistGR_->SetParams(ur);
                    L.undistSnapR1_ = p.snapR1;
                    L.undistSnapR2_ = p.snapR2;
                    L.undistSnapP1_ = p.snapP1;
                    L.undistSnapP2_ = p.snapP2;
                    L.undistSnapValid_ = true;
                }
            }
            p.undistCudaL = L.undistGL_->Execute(*p.stegerL.d_centerPoints,
                                                 *p.stegerL.d_line_ids, ls);
            p.undistCudaR = L.undistGR_->Execute(*p.stegerR.d_centerPoints,
                                                 *p.stegerR.d_line_ids, ls);
        }
        if (!p.undistCudaL.success || !p.undistCudaR.success) {
            fail("undistort_cuda", p,
                 p.undistCudaL.message + " | " + p.undistCudaR.message);
            return deferred ? 1 : 0;
        }
        if (L.evUnd1_) cudaEventRecord(L.evUnd1_, rawLs);

        // interp（延迟模式＝flat/zg 分眼设备计数驱动；legacy＝直接）
        timeBegin();
        if (deferred && zgDeferred && L.zgL_ && L.zgR_) {
            auto& zL = (fineTube && L.zgFineL_) ? L.zgFineL_ : L.zgL_;
            auto& zR = (fineTube && L.zgFineR_) ? L.zgFineR_ : L.zgR_;
            p.interpL = L.interpL_->ExecuteDeferred(
                *p.undistCudaL.d_rectifiedPoints, *p.undistCudaL.d_line_ids,
                zL->GetDeviceCountPtr(), ls);
            p.interpR = L.interpR_->ExecuteDeferred(
                *p.undistCudaR.d_rectifiedPoints, *p.undistCudaR.d_line_ids,
                zR->GetDeviceCountPtr(), ls);
            if (!p.interpL.success || !p.interpR.success) {
                fail("epipolar_interp_dual", p,
                     p.interpL.message + " | " + p.interpR.message);
                return 1;
            }
            if (L.evInt1_) {
                cudaEventRecord(L.evInt1_, rawLs);
                L.evTimingOk_ = true;
            }
            return 1;
        } else if (deferred && L.flatL_ && L.flatR_) {
            auto& flL = (fineTube && L.flatRowL_) ? L.flatRowL_ : L.flatL_;
            auto& flR = (fineTube && L.flatRowR_) ? L.flatRowR_ : L.flatR_;
            p.interpL = L.interpL_->ExecuteDeferred(
                *p.undistCudaL.d_rectifiedPoints, *p.undistCudaL.d_line_ids,
                flL->GetDeviceCountPtr(), ls);
            p.interpR = L.interpR_->ExecuteDeferred(
                *p.undistCudaR.d_rectifiedPoints, *p.undistCudaR.d_line_ids,
                flR->GetDeviceCountPtr(), ls);
            if (!p.interpL.success || !p.interpR.success) {
                fail("epipolar_interp_dual", p,
                     p.interpL.message + " | " + p.interpR.message);
                return 1;   // 已提交——排水
            }
            if (L.evInt1_) {
                cudaEventRecord(L.evInt1_, rawLs);
                L.evTimingOk_ = true;
            }
        } else if (L.interpL_ && L.interpR_) {
            p.interpL = L.interpL_->Execute(*p.undistCudaL.d_rectifiedPoints,
                                            *p.undistCudaL.d_line_ids, ls);
            p.interpR = L.interpR_->Execute(*p.undistCudaR.d_rectifiedPoints,
                                            *p.undistCudaR.d_line_ids, ls);
            if (!p.interpL.success || !p.interpR.success) {
                fail("epipolar_interp_dual", p,
                     p.interpL.message + " | " + p.interpR.message);
                return 0;
            }
        }
        return deferred ? 1 : 2;
    } catch (const std::exception& e) {
        fail("steger_fast", p, e.what());
        return 0;
    }
}

void FcHarnessCompat::finishLaserFront(LaserOps& L, scr::CycleProductsCompat& p,
                                        bool record, int kind) {
    (void)record;
    if (kind == 0) return;
    try {
    if (L.evTimingOk_ && L.evExt0_ && L.evExt1_ && L.evUnd1_ && L.evInt1_) {
        float ms1 = -1.f, ms2 = -1.f, ms3 = -1.f;
        if (cudaEventElapsedTime(&ms1, L.evExt0_, L.evExt1_) == cudaSuccess)
            L.lastGpuExtUs_ = static_cast<long long>(ms1 * 1000.0f);
        if (cudaEventElapsedTime(&ms2, L.evExt1_, L.evUnd1_) == cudaSuccess)
            L.lastGpuUndUs_ = static_cast<long long>(ms2 * 1000.0f);
        if (cudaEventElapsedTime(&ms3, L.evUnd1_, L.evInt1_) == cudaSuccess)
            L.lastGpuIntUs_ = static_cast<long long>(ms3 * 1000.0f);
        L.evTimingOk_ = false;
    }
    const bool deferred = (kind == 1);
    if (deferred) {
        if (L.lastDeferredKind_ == 1 && L.zgL_ && L.zgR_) {
            L.zgL_->FinishDeferred(p.stegerL);
            L.zgR_->FinishDeferred(p.stegerR);
        } else if (L.lastDeferredKind_ == 2 && L.zgFineL_ && L.zgFineR_) {
            L.zgFineL_->FinishDeferred(p.stegerL);
            L.zgFineR_->FinishDeferred(p.stegerR);
        } else if (L.lastDeferredKind_ == 3 && L.flatRowL_ && L.flatRowR_) {
            L.flatRowL_->FinishDeferred(p.stegerL);
            L.flatRowR_->FinishDeferred(p.stegerR);
        } else if (L.flatL_ && L.flatR_) {
            L.flatL_->FinishDeferred(p.stegerL);
            L.flatR_->FinishDeferred(p.stegerR);
        }
        if (!p.stegerL.success || !p.stegerR.success) {
            fail("steger_fast", p, p.stegerL.message + " | " + p.stegerR.message);
        }
    }
    // 零点检查（261031 补 d_line_ids——棋盘格扫描崩溃实证：d_centerPoints 可
    // 非 null 但 d_line_ids null 时 interp/undistort 下游在 null+8 崩溃）
    if (p.stegerL.success && p.stegerR.success
        && (!p.stegerL.d_centerPoints || !p.stegerR.d_centerPoints
            || !p.stegerL.d_line_ids || !p.stegerR.d_line_ids
            || p.stegerL.d_centerPoints->empty() || p.stegerR.d_centerPoints->empty())) {
        fail("undistort_cuda", p, "steger 0 中心点（延迟段排水后）");
        return;
    }
    if (deferred && p.undistCudaL.success && p.undistCudaR.success
        && p.interpL.success && p.interpR.success && L.interpL_ && L.interpR_) {
        L.interpL_->FinishInterp(p.interpL);
        L.interpR_->FinishInterp(p.interpR);
        if (!p.interpL.success || !p.interpR.success) {
            fail("epipolar_interp_dual", p,
                 p.interpL.message + " | " + p.interpR.message);
        }
    }
    } catch (const std::exception& e) {
        fail("steger_fast", p, std::string("finishLaserFront 异常: ") + e.what());
    } catch (...) {
        fail("steger_fast", p, "finishLaserFront 未知异常");
    }
}

void FcHarnessCompat::runMarkerChainRuns(scr::CycleProductsCompat& p, bool record,
                                          std::unique_ptr<MarkerOps>& ops,
                                          const std::vector<int>& runsL, int nL,
                                          const std::vector<int>& runsR, int nR,
                                          int cols, int rows) {
    // 沙盒 harness.cpp runMarkerChainRuns + runMarkerChainCore 全量（RLE 行程→
    // CPU CCL→标志点链→conic 一步重建）
    (void)record;
    if (!ops) return;
    try {
        // CCL 门限＝harness 成员（沙盒 config ccl 节默认 800/30000/0——对拍同参）
        // 261103 勘误：22:12 会话实证本 RLE 路径在线可用（det=9 conic=2149）——
        // 曾试绕 RLE 直载掩膜，因分离缓冲跨帧复用引入脏读，已回滚
        p.cclL = scr::runCclCpuFromRuns(runsL, nL, cols, rows,
                                        cclMinArea_, cclMaxArea_, cclTopX_);
        p.cclR = scr::runCclCpuFromRuns(runsR, nR, cols, rows,
                                        cclMinArea_, cclMaxArea_, cclTopX_);
        // 261102 在线排障打点（每 30 帧）：RLE 行程数 / CCL 组件数 / 门槛——
        // n=0→GPU RLE 编码空；n>0 而 comps=0→组件面积全低于 minArea
        {
            static std::atomic<long> sRleDiag_{0};
            const long fn = sRleDiag_.fetch_add(1, std::memory_order_relaxed);
            if (fn % 30 == 0) {
                JMW_LOG_WARN("07-FiveChain",
                    "[fc:rlediag] n={}|{} comps={}|{} minArea={} maxArea={} topX={}",
                    nL, nR, p.cclL.components.size(), p.cclR.components.size(),
                    cclMinArea_, cclMaxArea_, cclTopX_);
            }
        }
        if (!p.cclL.success || !p.cclR.success) {
            fail("ccl", p, "runCclCpuFromRuns 失败");
            diagCclFail_.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        diagRoisL_.fetch_add(static_cast<long>(p.cclL.components.size()),
                             std::memory_order_relaxed);
    } catch (const std::exception& e) {
        fail("ccl", p, e.what());
        diagCclFail_.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    runMarkerChainCore(p, ops);
}

namespace {
// ── 261205 从严门控（人工裁决：「宁可错杀，不能放一个错误进来」——扫描仪产品不容误匹配）。
//    背景：下午真机飞点根因＝激光亮斑被认成标志点——长轴下限 15→10 放进小亮斑；几何一致
//    校验只查同行/大小/视差半径，一串相似亮斑错配一对也能过。离线 200 帧实证内点率
//    （落在拟合椭圆上的边缘点／该连通域全部边缘点）：真标志点 ≥0.71，亮斑串（光点＋连线段
//    同属一个连通域）≤0.57。
constexpr double kFcStrictMinInlierRatio = 0.65;   // 从严门①：两目椭圆内点率下限
constexpr double kFcGeomDepthRatioMin = 0.6;       // 从严门③：补收点深度／同帧圆性来源深度中位
constexpr double kFcGeomDepthRatioMax = 1.5;       // （坏趟远点实测为锚深的 1.55~2.17 倍）

/// 从严门①单目判定：椭圆存在、拟合成功、边缘点数已知且内点率达标（无从判定＝不通过）
bool fcStrictInlierOk(const std::vector<calib::EllipseFitCPUResult>& es, int idx) {
    if (idx < 0 || idx >= static_cast<int>(es.size())) return false;
    const auto& e = es[static_cast<size_t>(idx)];
    return e.success && e.totalPointCount > 0
        && static_cast<double>(e.inlierCount) >= kFcStrictMinInlierRatio * e.totalPointCount;
}
} // namespace

void FcHarnessCompat::runMarkerChainCore(scr::CycleProductsCompat& p,
                                           std::unique_ptr<MarkerOps>& ops) {
    auto keepRoi = [&](const auto& c) -> bool {
        if (!cclRoiPreFilter_) return true;
        const int w = c.boundingBoxWidth;
        const int h = c.boundingBoxHeight;
        if (w < cclRoiMinExtent_ || h < cclRoiMinExtent_) return false;
        if (w > cclRoiMaxExtent_ || h > cclRoiMaxExtent_) return false;
        const int mx = (w > h) ? w : h;
        const int mn = (w < h) ? w : h;
        if (mn <= 0 || static_cast<double>(mx) > cclRoiMaxAspect_ * static_cast<double>(mn))
            return false;
        return true;
    };
    std::vector<cv::Rect> roisL, roisR;
    roisL.reserve(p.cclL.components.size());
    roisR.reserve(p.cclR.components.size());
    for (const auto& c : p.cclL.components) {
        if (!keepRoi(c)) continue;
        roisL.emplace_back(c.boundingBoxX, c.boundingBoxY,
                           c.boundingBoxWidth, c.boundingBoxHeight);
    }
    for (const auto& c : p.cclR.components) {
        if (!keepRoi(c)) continue;
        roisR.emplace_back(c.boundingBoxX, c.boundingBoxY,
                           c.boundingBoxWidth, c.boundingBoxHeight);
    }
    if (roisL.empty() || roisR.empty()) {
        fail("image_split", p, "ccl 无组件");
        return;
    }
    // 261025 实时链：帧温快照注入（生产口径——ScanChains L853-857/L333-346 同源；
    // 沙盒对拍路径 metaValid=false 用 harness 构造期标定）
    // 【261115 修复】metaValid=false（回放/无帧温）补构造期标定注入——原实现仅
    // metaValid 分支有注入，离线路径 R1/P1/Q 全程为空 → undistort_cpu 输出垃圾
    // → 标志点链 det 崩（det 9→1）。真机帧温链路通不受影响；回放自 261025
    // 重构起必崩。现恢复「metaValid=false 用构造期标定」的设计原意。
    if (p.metaValid) {
        const cv::Mat R1(p.snapR1), R2(p.snapR2), P1(p.snapP1), P2(p.snapP2);
        if (ops->undist) ops->undist->SetRectifyMatrices(R1, R2, P1, P2, p.snapQ);
        if (ops->conic) {
            // 矫正系 K/C2 由标定档派生：K1=P1 左 3×3；K2=P2 左 3×3；C2=−K2⁻¹·t2
            cv::Matx33d cK1 = cv::Matx33d::eye(), cK2 = cv::Matx33d::eye();
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) {
                    cK1(r, c) = p.snapP1(r, c);
                    cK2(r, c) = p.snapP2(r, c);
                }
            const cv::Vec3d cT2(p.snapP2(0, 3), p.snapP2(1, 3), p.snapP2(2, 3));
            const cv::Vec3d cC2 = -(cK2.inv() * cT2);
            ops->conic->SetProjectionMatrices(cK1, cK2, cC2);
        }
    } else if (!calib_.P1.empty()) {
        // 构造期标定（rig/离线装配期注入的名义温档）
        const auto& cb = calib_;
        if (ops->undist)
            ops->undist->SetRectifyMatrices(cb.R1, cb.R2, cb.P1, cb.P2, cb.Q);
        if (ops->conic && !cb.P2.empty()) {
            cv::Matx33d cK1 = cv::Matx33d::eye(), cK2 = cv::Matx33d::eye();
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) {
                    cK1(r, c) = cb.P1.at<double>(r, c);
                    cK2(r, c) = cb.P2.at<double>(r, c);
                }
            const cv::Vec3d cT2(cb.P2.at<double>(0, 3), cb.P2.at<double>(1, 3),
                                cb.P2.at<double>(2, 3));
            const cv::Vec3d cC2 = -(cK2.inv() * cT2);
            ops->conic->SetProjectionMatrices(cK1, cK2, cC2);
        }
    }
    // 后续链：split→zernike→merge→undist→ellipse→match→conic（沙盒 runMarkerChainCore 全量）
    try {
        p.splitL = ops->split->Execute(p.frameGrayL, roisL);
        p.splitR = ops->split->Execute(p.frameGrayR, roisR);
        if (!p.splitL.success || !p.splitR.success) {
            fail("image_split", p, p.splitL.message + " | " + p.splitR.message);
            return;
        }
    } catch (const std::exception& e) {
        fail("image_split", p, e.what());
        return;
    }

    // zernike edge
    try {
        p.zernL.clear();
        for (const auto& img : p.splitL.splitImages) p.zernL.push_back(ops->zernike->Execute(img));
        p.zernR.clear();
        for (const auto& img : p.splitR.splitImages) p.zernR.push_back(ops->zernike->Execute(img));
        bool ok = !p.zernL.empty() && !p.zernR.empty();
        for (const auto& z : p.zernL) ok = ok && z.success;
        for (const auto& z : p.zernR) ok = ok && z.success;
        if (!ok) { fail("zernike_edge", p, "亚像素提取失败"); return; }
    } catch (const std::exception& e) {
        fail("zernike_edge", p, e.what());
        return;
    }

    // merge
    try {
        std::vector<std::vector<calib::EdgePoint>> epL, epR;
        epL.reserve(p.zernL.size()); epR.reserve(p.zernR.size());
        for (const auto& z : p.zernL) epL.push_back(z.edgePoints);
        for (const auto& z : p.zernR) epR.push_back(z.edgePoints);
        p.mergeL = ops->merge->Execute(epL, roisL);
        p.mergeR = ops->merge->Execute(epR, roisR);
        if (!p.mergeL.success || !p.mergeR.success) {
            fail("image_merge", p, p.mergeL.message + " | " + p.mergeR.message);
            return;
        }
    } catch (const std::exception& e) {
        fail("image_merge", p, e.what());
        return;
    }

    // undistort CPU
    try {
        p.undistCpu = ops->undist->Execute(p.mergeL.mergedEdgePoints,
                                            p.mergeR.mergedEdgePoints,
                                            p.mergeL.groupIds, p.mergeR.groupIds);
        if (!p.undistCpu.success) {
            fail("undistort_cpu", p, p.undistCpu.message);
            return;
        }
    } catch (const std::exception& e) {
        fail("undistort_cpu", p, e.what());
        return;
    }

    // ellipse fit（按组拟合）
    try {
        const auto g1 = p.undistCpu.splitRectifiedPoints1ByGroup();
        const auto g2 = p.undistCpu.splitRectifiedPoints2ByGroup();
        p.ellL.clear(); p.ellR.clear();
        for (size_t i = 0; i < g1.size(); ++i) {
            if (g1[i].size() < 5) continue;
            auto r = ops->ellipse->Execute(g1[i]);
            r.groupId = static_cast<int>(i);
            p.ellL.push_back(std::move(r));
        }
        for (size_t i = 0; i < g2.size(); ++i) {
            if (g2[i].size() < 5) continue;
            auto r = ops->ellipse->Execute(g2[i]);
            r.groupId = static_cast<int>(i);
            p.ellR.push_back(std::move(r));
        }
        int okL = 0, okR = 0;
        for (const auto& e : p.ellL) okL += e.success ? 1 : 0;
        for (const auto& e : p.ellR) okR += e.success ? 1 : 0;
        p.markersDetected = std::min(okL, okR);
        if (p.markersDetected == 0) {
            fail("ellipse_fit", p, "椭圆拟合成功数不足 L=" + std::to_string(okL) + " R=" + std::to_string(okR));
            return;
        }
    } catch (const std::exception& e) {
        fail("ellipse_fit", p, e.what());
        return;
    }

    // marker match
    try {
        p.mm = ops->match->Execute(calib::extractEllipseCenters(p.ellL),
                                   calib::extractEllipseCenters(p.ellR));
        if (!p.mm.success) {
            fail("marker_match", p, p.mm.message);
            return;
        }
    } catch (const std::exception& e) {
        fail("marker_match", p, e.what());
        return;
    }

    // conic reconstruct（一步重建）
    try {
        // 261205 种子对下标口径修正：extractEllipseCenters 只收拟合成功项，marker_match 的
        // centerMatches 按「仅成功项」编号；而 conic 以 p.ellL/p.ellR 全表下标取种子——原码
        // 直接透传导致种子对错位（人工标注实证：配对实际靠 conic 的 60px 行差预筛窗，匹配
        // 这一步等于没起作用）。此处换算回全表下标（非成功项＝−1）再交给 conic。
        std::vector<int> cmFull(p.ellL.size(), -1);
        {
            std::vector<int> idxL, idxR;
            for (size_t k = 0; k < p.ellL.size(); ++k)
                if (p.ellL[k].success) idxL.push_back(static_cast<int>(k));
            for (size_t k = 0; k < p.ellR.size(); ++k)
                if (p.ellR[k].success) idxR.push_back(static_cast<int>(k));
            const auto& cm = p.mm.centerMatches;
            for (size_t k = 0; k < cm.size() && k < idxL.size(); ++k) {
                if (cm[k] < 0 || cm[k] >= static_cast<int>(idxR.size())) continue;
                cmFull[static_cast<size_t>(idxL[k])] = idxR[static_cast<size_t>(cm[k])];
            }
        }
        p.conic = ops->conic->Execute(p.ellL, p.ellR, cmFull);
        // ── 261205 从严门①：retryRoundOnShapeFail=true 时，凡有效标志点两目椭圆内点率须
        //    ≥ kFcStrictMinInlierRatio。补做出来的椭圆与第一遍成功的椭圆算子不标记、无从
        //    区分，而圆性检验拦不住亮斑（261205 坏趟 978 个远点里 640 个过了圆性检验）——
        //    对全部有效点统一加门（现行配置认的真标志点实测最低 0.71，不受影响）。
        //    缺省（补做关）不进此分支＝行为逐位不变。宁可错杀。──
        if (cfg_.opParams("ellipse_fit").value("retryRoundOnShapeFail", false)) {
            static std::atomic<bool> sStrictAnnounced{false};
            if (!sStrictAnnounced.exchange(true))
                JMW_LOG_INFO("07-FiveChain",
                    "[FC-STRICT] 从严门①生效（补做开）：有效标志点两目内点率须 ≥{:.2f}",
                    kFcStrictMinInlierRatio);
            size_t gated = 0;
            for (auto& m : p.conic.markers) {
                if (!m.validCircle) continue;
                if (fcStrictInlierOk(p.ellL, m.leftEllipseIdx)
                    && fcStrictInlierOk(p.ellR, m.rightEllipseIdx))
                    continue;
                m.validCircle = false;
                m.validPlane = false;
                m.message = "gated: strictInlier";
                ++gated;
            }
            if (gated > 0) {
                p.conic.statistics.validCount -= std::min(gated, p.conic.statistics.validCount);
                p.conic.statistics.rejectedCount += gated;
                static std::atomic<long> sStrictGated{0};   // 会话级累计（每 100 个出一条，留痕可查）
                const long g = static_cast<long>(gated);
                const long tg = sStrictGated.fetch_add(g, std::memory_order_relaxed) + g;
                if (tg / 100 != (tg - g) / 100)
                    JMW_LOG_INFO("07-FiveChain", "[FC-STRICT] 从严门①内点率不足拦截累计 {}", tg);
            }
        }
        p.markersValid = static_cast<int>(p.conic.statistics.validCount);
        diagConicValid_.fetch_add(p.markersValid, std::memory_order_relaxed);
    } catch (const std::exception& e) {
        fail("conic_reconstruct", p, e.what());
        return;
    }

    // ── 261205 几何一致校验（conic 被拒种子对的兜底；config conic_reconstruct.geomFallback
    //    =true 开，缺省关＝行为不变）。人工标注 5 帧实证：34 对真配对 conic 仅过 10 对
    //    （NotCircle/NoRealRoot），被拒对中心行差更大（0.80 vs 0.32px）——锥面相交对近圆
    //    椭圆的朝向噪声与中心行差敏感；而标志点位置本就由椭圆中心 Q 三角化给出（261031），
    //    不依赖锥面相交。本兜底不换位置算法、不动配准 ≥4 门槛，只换「收不收」的判据：
    //    ①两目中心行差 ≤ kGeomDvMaxPx；②两目面积等效半径由视差反推都与标称半径一致
    //    （±radiusToleranceRatio，与 conic 半径闸同口径）——错配（视差偏离 >20% 或行差
    //    >1.5px）被①②拒。法线取视线方向（n·C<0，与 conic 定向同口径）。──
    if (cfg_.opParams("conic_reconstruct").value("geomFallback", false) && p.conic.success
        && !calib_.Q.empty()) {
        constexpr double kGeomDvMaxPx = 1.5;   // 真配对行差中位 0.6px；匹配窗半宽 3px 的一半
        constexpr double kGeomSizeDiff = 0.15;  // 同一标志点两目面积等效直径相对差上限（实测 0.93）
        const auto& cp = ops->conic->GetParams();
        const double fx = calib_.P1.at<double>(0, 0);
        const double tx = calib_.P2.at<double>(0, 3);
        // ── 261205 从严门控（人工裁决「宁可错杀，不能放一个错误进来」），叠加在上面的判据之上：
        //    ① 两目椭圆内点率 ≥ kFcStrictMinInlierRatio；② 左右目椭圆一对一（已被有效标志点
        //    占用的椭圆不得再被补收占用）；③ 必须有锚——同帧存在圆性来源的有效标志点，且补收
        //    点深度在锚深度中位的 [kFcGeomDepthRatioMin, kFcGeomDepthRatioMax] 倍内；无锚帧不
        //    补收。离线 200 帧实证：已知 7 个激光亮斑样本（内点率 ≤0.57）全拦。──
        std::vector<char> hasValid(p.ellL.size(), 0);
        std::vector<char> usedR(p.ellR.size(), 0);
        std::vector<double> zAnchor;
        for (const auto& m : p.conic.markers) {
            if (!m.validCircle) continue;
            if (m.leftEllipseIdx >= 0 && m.leftEllipseIdx < static_cast<int>(hasValid.size()))
                hasValid[static_cast<size_t>(m.leftEllipseIdx)] = 1;
            if (m.rightEllipseIdx >= 0 && m.rightEllipseIdx < static_cast<int>(usedR.size()))
                usedR[static_cast<size_t>(m.rightEllipseIdx)] = 1;
            if (m.message != "geom") zAnchor.push_back(m.centerZ);
        }
        std::sort(zAnchor.begin(), zAnchor.end());
        const double zMed = zAnchor.empty() ? 0.0 : zAnchor[zAnchor.size() / 2];
        const bool anchored = !zAnchor.empty();
        static std::atomic<bool> sGeomAnnounced{false};
        if (!sGeomAnnounced.exchange(true))
            JMW_LOG_INFO("07-FiveChain",
                "[FC-GEOM] 几何一致校验兜底启用·从严门控：两目内点率≥{:.2f}／左右目椭圆一对一／"
                "须有锚（同帧圆性有效点）且深度在锚深度 {:.1f}~{:.1f} 倍内，无锚不补收",
                kFcStrictMinInlierRatio, kFcGeomDepthRatioMin, kFcGeomDepthRatioMax);
        static std::atomic<long> sGeomNoAnchor{0};   // 无锚帧累计（每 500 帧出一条，留痕可查）
        if (!anchored) {
            const long tn = sGeomNoAnchor.fetch_add(1, std::memory_order_relaxed) + 1;
            if (tn % 500 == 0)
                JMW_LOG_INFO("07-FiveChain",
                    "[FC-GEOM] 几何一致校验兜底：无锚帧累计 {}（圆性有效点为 0，按设计不补收）", tn);
        }
        if (fx > 0.0 && tx < 0.0 && anchored) {
            const double B = -tx / fx;
            const double tol = cp.radiusToleranceRatio * cp.nominalRadiusMm;
            // 配对不依赖 marker_match 的 centerMatches——它按「仅成功项」编号（extractEllipseCenters
            // 只收成功项），与 p.ellR 全表下标不同口径；这里直接按行差找右目候选并要求唯一
            std::vector<int> okR;
            for (size_t j = 0; j < p.ellR.size(); ++j)
                if (p.ellR[j].success) okR.push_back(static_cast<int>(j));
            int added = 0;
            long rejInlier = 0, rejBand = 0;   // 从严门拦截计数（诊断留痕）
            for (size_t i = 0; i < p.ellL.size(); ++i) {
                if (hasValid[i]) continue;
                const auto& eL = p.ellL[i];
                if (!eL.success) continue;
                if (!fcStrictInlierOk(p.ellL, static_cast<int>(i))) { ++rejInlier; continue; }   // 从严门①
                int match = -1;
                for (const int j : okR) {
                    if (usedR[static_cast<size_t>(j)]) continue;   // 从严门②
                    if (!fcStrictInlierOk(p.ellR, j)) continue;     // 从严门①
                    const auto& eR = p.ellR[static_cast<size_t>(j)];
                    const double du = eL.centerX - eR.centerX;
                    const double dv = eL.centerY - eR.centerY;
                    if (!(du > 0.0) || !(std::abs(dv) <= kGeomDvMaxPx)) continue;
                    const double sL = std::sqrt(eL.majorAxis * eL.minorAxis);
                    const double sR = std::sqrt(eR.majorAxis * eR.minorAxis);
                    if (!(std::abs(sL - sR) <= kGeomSizeDiff * std::max(sL, sR))) continue;   // 同一标志点两目视大小一致
                    const double rL = 0.5 * sL * B / du;
                    const double rR = 0.5 * sR * B / du;
                    if (!(std::abs(rL - cp.nominalRadiusMm) <= tol)
                        || !(std::abs(rR - cp.nominalRadiusMm) <= tol)) continue;
                    if (match >= 0) { match = -2; break; }   // 多于一个候选＝歧义，不收
                    match = j;
                }
                if (match < 0) continue;
                const int j = match;
                const auto& eR = p.ellR[static_cast<size_t>(j)];
                const double du = eL.centerX - eR.centerX;
                const double rL = 0.5 * std::sqrt(eL.majorAxis * eL.minorAxis) * B / du;
                const double rR = 0.5 * std::sqrt(eR.majorAxis * eR.minorAxis) * B / du;
                // Q 三角化（与 261031 Q 基准块同式；这里先填位置，供该块 30mm 合理性门比对）
                const cv::Matx44d& Qm = calib_.Q;
                const double uL = eL.centerX, vL = eL.centerY;
                const double X = Qm(0,0)*uL + Qm(0,1)*vL + Qm(0,2)*du + Qm(0,3);
                const double Y = Qm(1,0)*uL + Qm(1,1)*vL + Qm(1,2)*du + Qm(1,3);
                const double Z = Qm(2,0)*uL + Qm(2,1)*vL + Qm(2,2)*du + Qm(2,3);
                const double W = Qm(3,0)*uL + Qm(3,1)*vL + Qm(3,2)*du + Qm(3,3);
                if (!(std::abs(W) > 1e-12)) continue;
                const double qX = X / W, qY = Y / W, qZ = Z / W;
                if (!std::isfinite(qX) || !std::isfinite(qY) || !std::isfinite(qZ)) continue;
                if (!(qZ >= cp.depthMinMm && qZ <= cp.depthMaxMm)) continue;
                if (!(qZ >= kFcGeomDepthRatioMin * zMed && qZ <= kFcGeomDepthRatioMax * zMed)) {
                    ++rejBand;   // 从严门③：深度须在锚深度带内
                    continue;
                }
                const double cn = std::sqrt(qX * qX + qY * qY + qZ * qZ);
                if (!(cn > 0.0)) continue;
                const double nx = -qX / cn, ny = -qY / cn, nz = -qZ / cn;   // 视线法线，n·C<0
                calib::MarkerReconstructResult mk;
                mk.leftEllipseIdx = static_cast<int>(i);
                mk.rightEllipseIdx = j;
                mk.centerX = qX;
                mk.centerY = qY;
                mk.centerZ = qZ;
                mk.normalX = nx;
                mk.normalY = ny;
                mk.normalZ = nz;
                mk.validPlane = true;
                mk.validCircle = true;
                mk.circleFit.centerX = qX;
                mk.circleFit.centerY = qY;
                mk.circleFit.centerZ = qZ;
                mk.circleFit.radius = 0.5 * (rL + rR);
                mk.planeFit.nx = nx;
                mk.planeFit.ny = ny;
                mk.planeFit.nz = nz;
                mk.planeFit.d = -(nx * qX + ny * qY + nz * qZ);
                mk.planeFit.centroidX = qX;
                mk.planeFit.centroidY = qY;
                mk.planeFit.centroidZ = qZ;
                mk.message = "geom";
                p.conic.markers.push_back(std::move(mk));
                usedR[static_cast<size_t>(j)] = 1;   // 从严门②
                ++added;
            }
            if (rejInlier > 0 || rejBand > 0) {
                static std::atomic<long> sGeomRejI{0}, sGeomRejB{0};   // 会话级累计（各每 100 个出一条）
                const long ti = sGeomRejI.fetch_add(rejInlier, std::memory_order_relaxed) + rejInlier;
                const long tb = sGeomRejB.fetch_add(rejBand, std::memory_order_relaxed) + rejBand;
                if (ti / 100 != (ti - rejInlier) / 100 || tb / 100 != (tb - rejBand) / 100)
                    JMW_LOG_INFO("07-FiveChain",
                        "[FC-GEOM] 从严门拦截累计：内点率不足 {}／深度带外 {}", ti, tb);
            }
            if (added > 0) {
                p.markersValid += added;
                p.conic.statistics.validCount += static_cast<size_t>(added);
                diagConicValid_.fetch_add(added, std::memory_order_relaxed);
                static std::atomic<long> sGeomAdded{0};   // 会话级累计（每 500 个出一条，留痕可查）
                const long tot = sGeomAdded.fetch_add(added, std::memory_order_relaxed) + added;
                if (tot / 500 != (tot - added) / 500)
                    JMW_LOG_INFO("07-FiveChain", "[FC-GEOM] 几何一致校验兜底累计 {} 个标志点", tot);
            }
        }
    }

    // ── 261031 Q 基准三角化（DUAL-Z 根治）：conic 锥面相交与激光 Q 三角化
    //    同源标定不同数学路径 → 系统性 ~2.3mm 深度偏差。将配对的椭圆中心
    //    用 Q 矩阵直接三角化（与激光 ReconstructInto 同路径），替换锥面相交
    //    的位置输出。validCircle/validPlane 质量门保留（conic 筛选仍有效），
    //    仅替换 centerX/Y/Z。法线保留 conic 值（用于配准/融合方向参考）。
    //    env JMW_FC_QBASIS=0 可回退锥面相交（对照用）。
    {
        static const bool sQBasis = [] {
            const char* e = getenv("JMW_FC_QBASIS");
            return e ? atoi(e) != 0 : true;   // 默认开
        }();
        // 【261120·崩溃根因修复】Q 空守卫：camera_calib.json 缺失（名义标定未
        // 注入）时 calib_.Q 为空 Mat——原码直接绑 const Matx44d& 触发隐式转换
        //（mat.inl.hpp:1151 内联断言 data&&4×4）在标志点链线程 CV_Error 未捕获
        // →整进程崩（真机 261120 实证：面片扫描开扫 ~130ms 首个有效标志点帧）。
        // 缺 Q＝跳过 Q 基准三角化，位置保留 conic 锥面相交值（与 JMW_FC_QBASIS=0
        // 同语义）；一次性 WARN 留痕
        if (sQBasis && p.markersValid > 0 && !calib_.Q.empty()) {
            const cv::Matx44d& Qm = calib_.Q;
            int replaced = 0;
            int skipped = 0;
            for (auto& m : p.conic.markers) {
                if (!m.validCircle || !m.validPlane) { ++skipped; continue; }
                if (m.leftEllipseIdx < 0 || m.rightEllipseIdx < 0) { ++skipped; continue; }
                if (m.leftEllipseIdx >= static_cast<int>(p.ellL.size())
                    || m.rightEllipseIdx >= static_cast<int>(p.ellR.size())) { ++skipped; continue; }
                const auto& eL = p.ellL[static_cast<size_t>(m.leftEllipseIdx)];
                const auto& eR = p.ellR[static_cast<size_t>(m.rightEllipseIdx)];
                if (!eL.success || !eR.success) { ++skipped; continue; }
                // Q 三角化（矫正坐标系——与激光 ReconstructInto 同式）
                const double uL = eL.centerX, vL = eL.centerY;
                const double uR = eR.centerX;
                const double d = uL - uR;
                if (std::abs(d) < 1e-9) { ++skipped; continue; }
                const double X = Qm(0,0)*uL + Qm(0,1)*vL + Qm(0,2)*d + Qm(0,3);
                const double Y = Qm(1,0)*uL + Qm(1,1)*vL + Qm(1,2)*d + Qm(1,3);
                const double Z = Qm(2,0)*uL + Qm(2,1)*vL + Qm(2,2)*d + Qm(2,3);
                const double W = Qm(3,0)*uL + Qm(3,1)*vL + Qm(3,2)*d + Qm(3,3);
                if (std::abs(W) < 1e-12) { ++skipped; continue; }
                const double qX = X / W, qY = Y / W, qZ = Z / W;
                if (!std::isfinite(qX) || !std::isfinite(qY) || !std::isfinite(qZ)) { ++skipped; continue; }
                // 合理性门：Q 结果与锥面结果差 >30mm ＝异常——保留锥面值
                const double dx = qX - m.centerX, dy = qY - m.centerY, dz = qZ - m.centerZ;
                if (dx*dx + dy*dy + dz*dz > 900.0) { ++skipped; continue; }
                // 首帧诊断（Q vs 锥面）
                if (replaced == 0 && diagConicValid_.load() < 50) {
                    fprintf(stderr,
                        "[Q-BASIS] cone=(%.1f,%.1f,%.1f) Q=(%.1f,%.1f,%.1f) "
                        "uL=%.1f d=%.1f\n",
                        m.centerX, m.centerY, m.centerZ, qX, qY, qZ, uL, d);
                }
                m.centerX = qX;
                m.centerY = qY;
                m.centerZ = qZ;
                ++replaced;
            }
            if (diagConicValid_.load() < 50)
                fprintf(stderr, "[Q-BASIS] replaced=%d skipped=%d\n", replaced, skipped);
        } else if (sQBasis && p.markersValid > 0 && calib_.Q.empty()) {
            // 【261120】缺 Q 一次性留痕（多车道首帧竞态最多重复三条——可容忍）
            static std::atomic<bool> sQWarned{false};
            if (!sQWarned.exchange(true)) {
                JMW_LOG_WARN("07-FiveChain",
                    "[Q-BASIS] calib_.Q 为空（camera_calib.json 缺失/名义标定未注入）"
                    "——Q 基准三角化跳过，标志点位置保留 conic 锥面值");
            }
        }
    }
    // ── 261031 标志点-激光坐标系对齐（B 方案：经验 Z 校正；四轮定常数）──
    // 根因：激光链 undistGR 用 P2_tx0（tx 置零）vs 标志点链 undistCpu 用原始
    // P2 → 两条链在不同坐标系 → GBA 拟合标志点坐标系的位姿 → 激光重放被拉偏。
    // 校正：DUAL-Z 实测两链系统偏差给标志点 Z 补偿。261031 三轮全序列拟合
    // （348 帧）：MKZ=3.2 时残差 dz 均值 +1.6mm（过矫）→ 3.2−1.6=1.6。
    // （四轮验证：4.8 实测把 f=0 探针 0.9→2.5 恶化，方向确认）
    // env JMW_FC_MKZ=<mm> 可调（默认 1.6）
    {
        static const double sMkZ = [] {
            const char* e = getenv("JMW_FC_MKZ");
            return e ? atof(e) : 1.6;
        }();
        if (sMkZ != 0.0) {
            for (auto& m : p.conic.markers) {
                if (!m.validCircle) continue;
                m.centerZ += sMkZ;
            }
        }
    }

    // 逐级诊断计数（split/ellipse/match 成功帧）
    if (p.splitL.success && p.splitR.success)
        diagSplit_.fetch_add(1, std::memory_order_relaxed);
    if (p.markersDetected > 0)
        diagEllipse_.fetch_add(1, std::memory_order_relaxed);
    diagMatchPairs_.fetch_add(static_cast<long>(p.mm.centerMatches.size()),
                              std::memory_order_relaxed);
}

// ============================================================================
// 配准（三级降级：光流 → frame_fuse 兜底【matched≥门 且 rmse<门】→ 沿用）
// —— 沙盒 harness.cpp L1269-1548 全量对齐（261025 对拍补全）
// ============================================================================
namespace {
/// 规则网格板检测（沙盒 L276-302）：最近邻距离变异系数 < cvTol 判网格
/// （平移对称＝原理性不可分辨——裁决硬拒）
bool fcDetectRegularGrid(const std::vector<cv::Point3d>& pts, double cvTol = 0.012) {
    const size_t n = pts.size();
    if (n < 8) return false;
    std::vector<double> nn(n);
    for (size_t i = 0; i < n; ++i) {
        double best = std::numeric_limits<double>::max();
        for (size_t j = 0; j < n; ++j) {
            if (i == j) continue;
            const double dx = pts[i].x - pts[j].x;
            const double dy = pts[i].y - pts[j].y;
            const double dz = pts[i].z - pts[j].z;
            const double d = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (d < best) best = d;
        }
        if (best <= 0.0) return true;   // 重合点＝病态网格
        nn[i] = best;
    }
    double mean = 0.0;
    for (double v : nn) mean += v;
    mean /= static_cast<double>(n);
    if (mean <= 0.0) return false;
    double var = 0.0;
    for (double v : nn) var += (v - mean) * (v - mean);
    var /= static_cast<double>(n);
    const double cv = std::sqrt(var) / mean;
    return cv < cvTol;
}
} // namespace

// ============================================================================
// 【261205 配准连贯性诊断】纯观测件——类型/线程契约见 harness.h RegFuseDiag。
// 码表名同时是 [FC-REGDIAG]/[FC-REGSUM] 的字段值（分析脚本按名归并）：
//   mk（标志点链断链级）  nomask=链未跑（掩膜缺/读帧墓碑/RLE 溢出） ccl split zernike
//                         merge undist ellipse0=无椭圆 match=双目失败 pair0=零配对
//                         conic0=有配对全被拒 ok=有有效点
//   gate（光流）          adopt=采纳 opfail=算子失败 few=匹配数<采纳门(首帧2/后续4)
//                         jump=跳变门 drift=漂移门
//   loss（光流主流失门）  dist=帧间位移≥匹配门 normal=法线夹角≥门 gid=上帧点无编号
//                         lib=编号-地图守卫(>2×匹配门)
//   blk（兜底拦截门）     ok nopre=无上帧状态或地图空 normopp=法线双峰 throttle=节流
//                         未跑 sel=子集<3 opfail few=匹配<fuseMinMatched rmse=残差≥门
//                         jump=跳变门 exc=异常
// ============================================================================
namespace {

template <class T, size_t N> constexpr size_t fcArrLen(const T (&)[N]) { return N; }

// env JMW_FC_REGDIAG：0=关；1（缺省）=非成功帧/迁移帧限频 ≥200ms；2=逐帧不限频
int fcRegDiagLevel() {
    static const int lv = [] {
        const char* e = getenv("JMW_FC_REGDIAG");
        return e ? atoi(e) : 1;
    }();
    return lv;
}

constexpr const char* kFcRegSrcName[] = {"first", "flow", "fuse", "hold", "skip"};
constexpr const char* kFcRdMkName[] = {"nomask", "ccl", "split", "zernike", "merge", "undist",
                                       "ellipse0", "match", "pair0", "conic0", "ok"};
constexpr const char* kFcRdFlowName[] = {"none", "adopt", "opfail", "few", "jump", "drift",
                                         "resume"};
constexpr const char* kFcRdLossName[] = {"none", "dist", "normal", "gid", "lib"};
constexpr const char* kFcRdFuseName[] = {"ok", "nopre", "normopp", "throttle", "sel",
                                         "opfail", "few", "rmse", "jump", "exc"};
constexpr const char* kFcRdDtName[FcHarnessCompat::kRdDtBinN] =
    {"lt10", "10-20", "20-40", "40-80", "80-160", "ge160"};
static_assert(fcArrLen(kFcRegSrcName) == 5, "src 表");
static_assert(fcArrLen(kFcRdMkName) == FcHarnessCompat::kRdMkStageCount, "mk 表与枚举不同步");
static_assert(fcArrLen(kFcRdFlowName) == FcHarnessCompat::kRdFlowGateCount, "flow 表与枚举不同步");
static_assert(fcArrLen(kFcRdLossName) == FcHarnessCompat::kRdLossCount, "loss 表与枚举不同步");
static_assert(fcArrLen(kFcRdFuseName) == FcHarnessCompat::kRdFuseBlockCount, "fuse 表与枚举不同步");

// regSource → rdSrc_ 下标（kFcRegSrcName 同序；非上述四类一律记 skip）
int fcRegSrcCode(const std::string& s) {
    if (s == "first") return 0;
    if (s == "flow") return 1;
    if (s == "fuse") return 2;
    if (s == "hold") return 3;
    return 4;
}

int fcRegHistIdx(int v) {
    if (v < 0) return 0;
    return v >= FcHarnessCompat::kRdHistN ? FcHarnessCompat::kRdHistN - 1 : v;
}

int fcRegDtBin(float ms) {
    if (ms < 10.f) return 0;
    if (ms < 20.f) return 1;
    if (ms < 40.f) return 2;
    if (ms < 80.f) return 3;
    if (ms < 160.f) return 4;
    return 5;
}

// 图像亮度/饱和度抽样（16px 网格≈9.3k 像素/图——逐帧全图 mean/countNonZero 在
// reg 线程太贵）。CV_8UC1 宿主 Mat（桥裁剪 clone / 直通浅拷视图均适用）。
// 饱和口径＝像素值≥250 的占比%（与 261205 现场「左相机 35% 饱和」分析同式）。
void fcRegImgStat(const cv::Mat& img, float& mean, float& sat) {
    mean = -1.f;
    sat = -1.f;
    if (img.empty() || img.type() != CV_8UC1) return;
    constexpr int kStep = 16;
    double sum = 0.0;
    long n = 0, s = 0;
    for (int y = 0; y < img.rows; y += kStep) {
        const uchar* row = img.ptr<uchar>(y);
        for (int x = 0; x < img.cols; x += kStep) {
            const int v = row[x];
            sum += v;
            ++n;
            if (v >= 250) ++s;
        }
    }
    if (n == 0) return;
    mean = static_cast<float>(sum / static_cast<double>(n));
    sat = static_cast<float>(100.0 * static_cast<double>(s) / static_cast<double>(n));
}

// —— [FC-REGSUM] 会话累计快照（reg 线程只加；collector 快照差分出窗口）——
struct FcRegSumSnap {
    long src[5];
    long mk[FcHarnessCompat::kRdMkStageCount];
    long flowGate[FcHarnessCompat::kRdFlowGateCount];
    long flowLoss[FcHarnessCompat::kRdLossCount];
    long fuse[FcHarnessCompat::kRdFuseBlockCount];
    long det[FcHarnessCompat::kRdHistN];
    long valid[FcHarnessCompat::kRdHistN];
    long dt[FcHarnessCompat::kRdDtBinN];
    long calls, meanLx10, satFrames;
};
template <size_t N>
void fcRdLoad(const std::atomic<long> (&a)[N], long (&o)[N]) {
    for (size_t k = 0; k < N; ++k) o[k] = a[k].load(std::memory_order_relaxed);
}
void fcRdLoad(FcHarnessCompat& h, FcRegSumSnap& s) {
    fcRdLoad(h.rdSrc_, s.src);
    fcRdLoad(h.rdMk_, s.mk);
    fcRdLoad(h.rdFlowGate_, s.flowGate);
    fcRdLoad(h.rdFlowLoss_, s.flowLoss);
    fcRdLoad(h.rdFuseBlock_, s.fuse);
    fcRdLoad(h.rdDet_, s.det);
    fcRdLoad(h.rdValid_, s.valid);
    fcRdLoad(h.rdDt_, s.dt);
    s.calls = h.rdCalls_.load(std::memory_order_relaxed);
    s.meanLx10 = h.rdMeanLx10_.load(std::memory_order_relaxed);
    s.satFrames = h.rdSatFrames_.load(std::memory_order_relaxed);
}

// collector 线程侧窗口量（激光点去向/云增量/桥跳帧——reg 线程同帧看不到，只能
// 在 collector 记：E 段在配准之后才产出，reg 线程的 laserPoints3D 尚为 0）
struct FcRegSumWin {
    long long frames = 0;
    long long laserRecon = 0, laserFused = 0, laserDropped = 0, laserOkZero = 0;
    long long cloudPrev = 0, skipPrev = 0, servedPrev = 0;   // long long：点数/帧数会话累计可超 2^31
    void reset() { frames = laserRecon = laserFused = laserDropped = laserOkZero = 0; }
};

std::string fcRegSumLine(const FcRegSumSnap& cur, const FcRegSumSnap& prev, double winS,
                         const FcRegSumWin& w, long long cloud, long long skip,
                         long long served, bool final) {
    auto d = [](long a, long b) { return a - b; };
    std::string s;
    s.reserve(768);
    const long regN = d(cur.calls, prev.calls);
    s += fmt::format("[FC-REGSUM]{} win={:.2f}s frames={} reg={} fps={:.0f}",
                     final ? "(final)" : "", winS > 0.0 ? winS : 1e-3, w.frames, regN,
                     winS > 0.0 ? static_cast<double>(regN) / winS : 0.0);
    s += " | dtms";
    for (int k = 0; k < FcHarnessCompat::kRdDtBinN; ++k)
        s += fmt::format(" {}={}", kFcRdDtName[k], d(cur.dt[k], prev.dt[k]));
    s += fmt::format(" | bridge skip=+{} served=+{}", skip - w.skipPrev, served - w.servedPrev);
    auto arr = [&](const char* title, const char* const* names, const long* a, const long* b,
                   int n, int from) {
        s += std::string(" | ") + title;
        for (int k = from; k < n; ++k) s += fmt::format(" {}={}", names[k], a[k] - b[k]);
    };
    arr("src", kFcRegSrcName, cur.src, prev.src, 5, 0);
    arr("mk", kFcRdMkName, cur.mk, prev.mk, FcHarnessCompat::kRdMkStageCount, 0);
    // det/valid 直方并桶：0 / 1-3 / 4-5 / 6-8 / 9+
    auto grp = [&](const long* a, const long* b, long (&o)[5]) {
        long t[FcHarnessCompat::kRdHistN];
        for (int k = 0; k < FcHarnessCompat::kRdHistN; ++k) t[k] = a[k] - b[k];
        o[0] = t[0];
        o[1] = t[1] + t[2] + t[3];
        o[2] = t[4] + t[5];
        o[3] = t[6] + t[7] + t[8];
        o[4] = 0;
        for (int k = 9; k < FcHarnessCompat::kRdHistN; ++k) o[4] += t[k];
    };
    static const char* const kGrp[5] = {"0", "1-3", "4-5", "6-8", "9plus"};
    long g[5];
    auto grpStr = [&](const char* title, const long (&o)[5]) {
        s += std::string(" | ") + title;
        for (int k = 0; k < 5; ++k) s += fmt::format(" {}={}", kGrp[k], o[k]);
    };
    grp(cur.det, prev.det, g);
    grpStr("det", g);
    grp(cur.valid, prev.valid, g);
    grpStr("valid", g);
    arr("gate", kFcRdFlowName, cur.flowGate, prev.flowGate, FcHarnessCompat::kRdFlowGateCount, 1);
    arr("loss", kFcRdLossName, cur.flowLoss, prev.flowLoss, FcHarnessCompat::kRdLossCount, 1);
    arr("fuseblk", kFcRdFuseName, cur.fuse, prev.fuse, FcHarnessCompat::kRdFuseBlockCount, 0);
    s += fmt::format(" | laser recon={} fused={} dropped={} okZero={}",
                     w.laserRecon, w.laserFused, w.laserDropped, w.laserOkZero);
    s += fmt::format(" | cloud +{}={}", cloud - w.cloudPrev, cloud);
    if (regN > 0) {
        s += fmt::format(" | img Lmean={:.1f} satFrames={:.0f}%",
                         static_cast<double>(d(cur.meanLx10, prev.meanLx10)) / (10.0 * regN),
                         100.0 * static_cast<double>(d(cur.satFrames, prev.satFrames))
                             / static_cast<double>(regN));
    } else {
        s += " | img Lmean=- satFrames=-";
    }
    return s;
}

void fcRegSumLog(FcHarnessCompat& h, FcRegSumSnap& prev, FcRegSumWin& w,
                 std::chrono::steady_clock::time_point tPrev, long long cloud, long long skip,
                 long long served, bool final) {
    FcRegSumSnap cur;
    fcRdLoad(h, cur);
    const double winS = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - tPrev).count();
    const std::string line = fcRegSumLine(cur, prev, winS, w, cloud, skip, served, final);
    JMW_LOG_INFO("07-FiveChain", "{}", line);
    prev = cur;
    w.reset();
    w.cloudPrev = cloud;
    w.skipPrev = skip;
    w.servedPrev = served;
}

// 兜底单路出线串：实跑＝sel/m/c(原始对应数)/rmse/拦截门；未实跑＝拦截门（0=无记录→"-"）
std::string fcRdPathStr(int tried, int sel, int m, int corr, float r, int blk) {
    if (tried) return fmt::format("sel={} m={} c={} r={:.2f} blk={}", sel, m, corr, r,
                                  kFcRdFuseName[blk]);
    return blk != 0 ? fmt::format("blk={}", kFcRdFuseName[blk]) : std::string("-");
}

} // namespace

// ---------------------------------------------------------------------------
// runRegistrationImpl — 原沙盒 runRegistration 函数体（261025 对拍补全）。
// 【261205 配准连贯性诊断】只插入 regFuseDiag_ 观测赋值——门限判定、分支结构、
// 采纳逻辑逐字未动；逐帧日志/窗口计数在包装 runRegistration → regDiagEnd。
// ---------------------------------------------------------------------------
void FcHarnessCompat::runRegistrationPass(scr::CycleProductsCompat& p, bool record) {
    (void)record;
    // 基线：先置上帧 R/T（hold 路径即保留此值）
    if (!prevState_.empty()) {
        for (int i = 0; i < 9; ++i) p.R[i] = prevState_.R.val[i];
        for (int i = 0; i < 3; ++i) p.T[i] = prevState_.T.val[i];
    }

    if (!p.conic.success || p.markersValid == 0) {
        p.regSource = "skip";
        diagRegSkip_.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    // 规则网格板检测（硬拒锁存直至会话结束）
    if (!gridBoardRejected_) {
        std::vector<cv::Point3d> probe;
        for (const auto& m : p.conic.markers) {
            if (m.validCircle) probe.emplace_back(m.centerX, m.centerY, m.centerZ);
        }
        if (fcDetectRegularGrid(probe)) {
            gridBoardRejected_ = true;
            JMW_LOG_WARN("07-FiveChain",
                "[fivechain] 规则阵列标记点板：平移对称不可分辨，配准拒绝");
        }
    }
    if (gridBoardRejected_) {
        fail("registration", p, "规则阵列标记点板：配准拒绝");
        p.regSource = "hold";
        return;
    }

    try {
        // 有效圆（validCircle）center/normal → 光流（成功语义 matched≥3）
        std::vector<cv::Point3d> centers;
        std::vector<cv::Vec3d> normals;
        for (const auto& m : p.conic.markers) {
            if (!m.validCircle) continue;
            centers.emplace_back(m.centerX, m.centerY, m.centerZ);
            normals.emplace_back(m.normalX, m.normalY, m.normalZ);
        }
        // 261103 绝对锚定：光流配准带全局地图解算（4 参重载）——关联仍用
        // 上帧匹配（防错配），SVD 目标改用地图绝对坐标（防漂移）。原 3 参
        // 重载传空地图 → 算子走「上帧 R/T 累积坐标」分支＝纯航位推算，
        // 每帧误差累加：400 帧可测漂移（标志点云翘曲），数万帧线性发散。
        // 守卫：地图空自动回退老分支（早期帧）；地图条目与上帧变换位置差
        // >4mm 拒配对 → matched<3 走 fuse 兜底（同为绝对解）。
        // env JMW_FC_FLOWLIB=0 回退旧行为（A/B 对拍）
        static const bool sFlowLib = [] {
            const char* e = getenv("JMW_FC_FLOWLIB");
            return !e || atoi(e) != 0;
        }();
        p.regFlow = sFlowLib
            ? flowOp_->Execute(centers, normals, prevState_, globalSet_)
            : flowOp_->Execute(centers, normals, prevState_);
        // 261026 精度对拍探针（JMW_RTDBG=1）：R/T 17 位打印——与沙盒 harness
        // L1312-1323 同款同格式（regLoop 处理序＝两边同基準，逐行可比）
        if (getenv("JMW_RTDBG") && p.regFlow.success) {
            fprintf(stderr, "[RTDBG] matched=%d rmse=%.17g",
                    static_cast<int>(p.regFlow.getMatchedCount()),
                    p.regFlow.statistics.rmse);
            for (int i = 0; i < 9; ++i)
                fprintf(stderr, " R%d=%.17g", i, p.regFlow.R.val[i]);
            for (int i = 0; i < 3; ++i)
                fprintf(stderr, " T%d=%.17g", i, p.regFlow.T.val[i]);
            fprintf(stderr, "\n");
        }
        p.flowMatchedDiag = static_cast<int>(p.regFlow.getMatchedCount());
        p.flowRmseDiag = p.regFlow.statistics.rmse;
        p.flowMessageDiag = p.regFlow.message;
        // 误差趋势门：超"开局基线中位×倍率"判失败（专抓温漂/斜视角全体慢变）
        const double driftRatio = cfg_.runtime.flowRmseDriftRatio;
        bool driftRejected = false;
        if (driftRatio > 0.0 && p.regFlow.success) {
            if (flowRmseBaselineMed_ < 0.0) {
                flowRmseBaseline_.push_back(p.regFlow.statistics.rmse);
                if (flowRmseBaseline_.size() >= 50) {
                    auto s = flowRmseBaseline_;
                    std::sort(s.begin(), s.end());
                    flowRmseBaselineMed_ = s[s.size() / 2];
                }
            } else if (p.regFlow.statistics.rmse > driftRatio * flowRmseBaselineMed_) {
                driftRejected = true;
                regFuseDiag_.flowGate = kRdFlowDrift;   // 261205 诊断
                p.flowMessageDiag += " [drift-gate: rmse>"
                                     + std::to_string(driftRatio * flowRmseBaselineMed_)
                                     + " = " + std::to_string(driftRatio) + "x baseline]";
            }
        }
        // 【261115 用户定档】帧融合门 3→4：本帧与地图匹配到的标志点 ≥4 才采纳
        // 光流位姿并融进全局点云（<4 走 relock/frame_fuse/hold）——与 fuse 兜底
        // 门 runtime.fuseMinMatched=4、首帧建系门 ≥4 全链统一口径。
        // 【261115b 启动加速】首帧（prevState 空）降到 ≥2——2 点建的 R/T 方向差，
        // 但让 prevState 不为空（fuse 兜底可开始工作），下一帧 fuse 修正位姿。
        // 首帧 R/T 质量低，激光融合可能歪一帧（~3000 点，可忽略——fuse 修正后
        // 后续帧全部正常）。
        const bool isFirstFrame = prevState_.rawPositions.empty();
        const int flowGate = isFirstFrame ? 2 : 4;
        const bool flowOk = !driftRejected && p.regFlow.success
                            && static_cast<int>(p.regFlow.getMatchedCount()) >= flowGate;
        // 261030 运动合理性门（飞点-sheet 根治）：帧间平移/旋转跳变超物理界限
        // ＝光流劣解（真机位姿增量实测 P95=16.1mm/最大 28.9mm 每帧＝55fps 下
        // 1.6m/s 不可能——劣解整帧平面被甩离＝"成片飞点"）。拒采纳 → 走既有
        // frame_fuse 兜底/hold。阈值 env JMW_FC_JUMPMM（默认 15mm，0=关）＋
        // 旋转 8°（快扫保守界）。
        // 【261125 低帧率自适应】阈值按「上次配准成功→本帧」墙钟间隔缩放（基准
        // 55fps=18.2ms）：15mm 门按 55fps 实测标定，collector 掉速（WDDM 排程
        // 停顿实测 4.6Hz=232ms/帧）时帧间真实位移等比放大——固定门把全部正常
        // 运动误判劣解＝86/90 帧 hold 死锁→激光点零融合（261121 14:46 会话
        // 「扫描后只显示标志点」根因）。跳变量＝本帧对 prevState（上次成功
        // 采纳位姿）的增量，按累积墙钟时间缩放语义自洽；上限 kMaxScale=15
        //（225mm/25°）防深 hold 期门失效——深 hold 恢复本就由 fuse 绝对锚定
        // 路径兜底（261115 超时恢复模式）。
        bool flowOkGated = flowOk;
        if (flowOkGated && !prevState_.empty()) {
            static const double sJumpMm = [] {
                const char* e = getenv("JMW_FC_JUMPMM");
                return e ? atof(e) : 15.0;
            }();
            double gateScale = 1.0;
            if (lastRegSuccessTime_.time_since_epoch().count() > 0) {
                const double elMs = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - lastRegSuccessTime_).count();
                constexpr double kNominalFrameMs = 1000.0 / 55.0;   // 门标定基准
                constexpr double kMaxScale = 15.0;
                gateScale = std::min(std::max(elMs / kNominalFrameMs, 1.0), kMaxScale);
            }
            const double jumpGateMm = sJumpMm * gateScale;
            const double angGateDeg = std::min(8.0 * gateScale, 25.0);
            const cv::Vec3d dt(p.regFlow.T.val[0] - prevState_.T.val[0],
                               p.regFlow.T.val[1] - prevState_.T.val[1],
                               p.regFlow.T.val[2] - prevState_.T.val[2]);
            const double jumpMm = cv::norm(dt);
            // 旋转增量角：R_δ = R_cand·R_prevᵀ
            const cv::Matx33d Rc(p.regFlow.R.val);
            const cv::Matx33d Rp(prevState_.R.val);
            const cv::Matx33d Rd = Rc * Rp.t();
            const double tr = Rd(0, 0) + Rd(1, 1) + Rd(2, 2);
            const double angDeg = std::acos(std::min(1.0, std::max(-1.0,
                (tr - 1.0) / 2.0))) * 180.0 / CV_PI;
            if ((sJumpMm > 0 && jumpMm > jumpGateMm) || angDeg > angGateDeg) {
                flowOkGated = false;
                regFuseDiag_.flowGate = kRdFlowJump;     // 261205 诊断
                p.flowMessageDiag += " [jump-gate: dT=" + std::to_string(jumpMm)
                                   + "mm ang=" + std::to_string(angDeg)
                                   + "deg gate=" + std::to_string(jumpGateMm) + "mm]";
                diagRegHold_.fetch_add(1, std::memory_order_relaxed);
            }
        }
        // 261206 续采后首帧起跳过帧间光流（config session_resume.keepChainAlive）：暂停期间
        // 设备可能被移动，上帧状态（prevState_）已过期——只认对地图的绝对配准（下方 fuse
        // 兜底，≥fuseMinMatched 点），成功一次后恢复光流（见 fuseOk 分支）。首帧口径
        //（prevState 空时 ≥2 点、无跳变门）不适用于续采：融合云里已有百万级的点，
        // 一帧歪掉就抹不掉
        if (flowOkGated && relockPending_.load(std::memory_order_acquire)) {
            flowOkGated = false;
            regFuseDiag_.flowGate = kRdFlowResume;     // 261206 诊断
            p.flowMessageDiag += " [resume-relock: 续采后只认地图配准]";
        }
        if (flowOkGated) {
            p.regSource = prevState_.empty() ? "first" : "flow";
            regFuseDiag_.flowGate = kRdFlowAdopt;        // 261205 诊断
            p.regMatched = static_cast<int>(p.regFlow.getMatchedCount());
            adoptRegistration(p.regFlow, p);
            lastRegSuccessTime_ = std::chrono::steady_clock::now();
        } else if (!prevState_.empty() && !globalSet_.empty()) {
            // —— frame_fuse 兜底：快路径视野捞点 → 慢路径三角索引全库投票 ——
            // 【261115 超时恢复模式】连续 hold 超 3 秒 → 进入恢复模式：
            // 重置 holdStreak（恢复快路径+每帧慢路径），大幅提升 fuse 命中率。
            // 恢复模式期间跳过光流（prevState 已过期不可靠），fuse 成功后
            // 自然退出（holdStreak 归零+prev 刷新→光流恢复）。
            static constexpr auto kFuseRecoveryTimeout = std::chrono::seconds(3);
            if (lastRegSuccessTime_.time_since_epoch().count() > 0
                && std::chrono::steady_clock::now() - lastRegSuccessTime_
                       > kFuseRecoveryTimeout
                && holdStreak_ > 15) {
                if (holdStreak_ <= 15 + 10) {   // 只打一次日志（进入恢复模式时）
                    JMW_LOG_WARN("07-FiveChain",
                        "[fivechain] 配准超时恢复: holdStreak={}（{:.1f}s 无成功配准）"
                        "——重置 streak，fuse 快+慢路径全开",
                        holdStreak_,
                        std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - lastRegSuccessTime_).count());
                }
                holdStreak_ = 0;   // 重置 → 快路径恢复 + 慢路径每帧尝试
            }
            calib::MarkerPointSet cur;
            std::string curSrc;   // 261206 诊断：逐点来源（c＝过圆性检验／g＝几何一致校验补收）
            for (const auto& m : p.conic.markers) {
                if (!m.validCircle) continue;
                cur.positions.emplace_back(m.centerX, m.centerY, m.centerZ);
                cur.normals.emplace_back(m.normalX, m.normalY, m.normalZ);
                curSrc.push_back(m.message == "geom" ? 'g' : 'c');
            }
            // 261206 断档急切重定位（config tracking_recovery.relockEveryFrame）：本帧有效标志点
            // 已够配准门槛（≥fuseMinMatched）就不受 hold 连击节流——快/慢路径每帧都试。原先
            // 连击 >15 后快路径停手、慢路径每 3 帧一次；21:11 真机趟诊断帧里 66 帧「想试却被
            // 节流」。验收门（matched≥4／rmse／跳变）不变——只改「试不试」，不改「收不收」。
            const bool eagerRelock = recovery_.relockEveryFrame
                && static_cast<int>(cur.positions.size()) >= cfg_.runtime.fuseMinMatched;
            // 法线合理性门：双峰法线（正反混合）拒走兜底（折中解不如拒绝）
            lastNormalOpposeRatio_ = checkNormalPlausibility(cur.normals);
            regFuseDiag_.normOpp = static_cast<float>(lastNormalOpposeRatio_ * 100.0);   // 261205 诊断
            if (lastNormalOpposeRatio_ > 0.25) {
                regFuseDiag_.fuseBlock = kRdFuseNormOpp;   // 261205 诊断
                JMW_LOG_WARN("07-FiveChain",
                    "[fivechain] 法线双峰（反对占比 {:.1f}%>25%）——拒走兜底",
                    lastNormalOpposeRatio_ * 100.0);
                p.regSource = "hold";
            } else {
                p.usedFrameFuse = true;
                // 子集尺寸与算子上限解绑（防误配）
                const int libMax = std::max(6, std::min(64,
                    std::min(fuseParams_.triangleMaxPoints,
                             cfg_.runtime.fuseSubsetMax)));
                std::vector<int> sel;
                if (holdStreak_ <= 15 || eagerRelock) {
                    sel = cullByView(cur, libMax);
                    if (sel.size() >= 3) {
                        p.regFuse = fuseExecute(cur, sel);
                        // 261205 诊断：快路径实跑结果（只读）
                        regFuseDiag_.fastTried = 1;
                        regFuseDiag_.fastSel = static_cast<int>(sel.size());
                        regFuseDiag_.fastMatched = static_cast<int>(p.regFuse.matchedCount);
                        regFuseDiag_.fastCorr = static_cast<int>(p.regFuse.totalCorrespondences);
                        regFuseDiag_.fastRmse = static_cast<float>(p.regFuse.rmse);
                    } else {
                        regFuseDiag_.fastBlock = kRdFuseSel;
                    }
                } else {
                    regFuseDiag_.fastBlock = kRdFuseThrottle;   // 快路径停手（hold 连击 >15）
                }
                std::string fuseMsgs;   // 261206 诊断：各路径算子原话（快路径结果可能被慢路径覆盖）
                if (!p.regFuse.success) fuseMsgs = "fast: " + p.regFuse.message;
                bool fuseOk = acceptFuse(p.regFuse);
                bool fromSlow = false;      // 本帧胜出解是否来自慢路径
                std::vector<int> sel2;      // 慢路径子集（胜出时译下标）
                const bool slowPathTurn = holdStreak_ <= 15 || (holdStreak_ % 3) == 0 || eagerRelock;
                // 261205 诊断：快路径拦截门（acceptFuse 三条件同序拆解——只读）
                if (!fuseOk && regFuseDiag_.fastTried != 0) {
                    regFuseDiag_.fastBlock = !p.regFuse.success ? kRdFuseOpFail
                        : (static_cast<int>(p.regFuse.matchedCount) < cfg_.runtime.fuseMinMatched
                               ? kRdFuseFew : kRdFuseRmse);
                }
                if (!slowPathTurn) regFuseDiag_.slowBlock = kRdFuseThrottle;   // 非慢路径轮次
                if (!fuseOk && slowPathTurn) {
                    // 索引重建节流（≥5 帧才重建；旧索引仍可查）
                    if (libIndexVersion_ != libVersion_
                        && (lastIndexRebuildCycle_ < 0
                            || cycleCount_ - lastIndexRebuildCycle_ >= 5)) {
                        if (!libIndex_) libIndex_ = std::make_unique<scr::TriangleLibraryIndex>();
                        libIndex_->rebuild(globalSet_.positions, globalSet_.normals);
                        libIndexVersion_ = libVersion_;
                        lastIndexRebuildCycle_ = cycleCount_;
                    }
                    if (libIndex_ && !libIndex_->empty()) {
                        sel2 = libIndex_->query(cur.positions, libMax);
                        if (sel2.size() >= 3 && sel2 != sel) {
                            p.regFuse = fuseExecute(cur, sel2);
                            fromSlow = true;
                            // 261205 诊断：慢路径实跑结果（只读）
                            regFuseDiag_.slowTried = 1;
                            regFuseDiag_.slowSel = static_cast<int>(sel2.size());
                            regFuseDiag_.slowMatched = static_cast<int>(p.regFuse.matchedCount);
                            regFuseDiag_.slowCorr = static_cast<int>(p.regFuse.totalCorrespondences);
                            regFuseDiag_.slowRmse = static_cast<float>(p.regFuse.rmse);
                            fuseOk = acceptFuse(p.regFuse);
                            if (!fuseOk) {
                                regFuseDiag_.slowBlock = !p.regFuse.success ? kRdFuseOpFail
                                    : (static_cast<int>(p.regFuse.matchedCount)
                                           < cfg_.runtime.fuseMinMatched
                                           ? kRdFuseFew : kRdFuseRmse);
                            }
                        } else {
                            regFuseDiag_.slowBlock = kRdFuseSel;   // 查询子集不足/与快路径同子集
                        }
                    } else {
                        regFuseDiag_.slowBlock = kRdFuseSel;       // 三角索引空
                    }
                }
                p.fuseSlowPath = fromSlow && fuseOk;
                // 跳变门：大跳且支持不足且未经慢路径复核 → 拒
                if (fuseOk) {
                    const cv::Matx33d dR = cv::Matx33d(p.regFuse.R) * cv::Matx33d(prevState_.R).t();
                    const double tr = dR(0, 0) + dR(1, 1) + dR(2, 2);
                    const double dAng = std::acos(std::min(1.0,
                        std::max(-1.0, (tr - 1.0) * 0.5))) * 180.0 / CV_PI;
                    const double dTmm = cv::norm(cv::Vec3d(p.regFuse.T) - cv::Vec3d(prevState_.T));
                    if ((dTmm > 500.0 || dAng > 60.0)
                        && p.regFuse.matchedCount < 7 && !fromSlow) {
                        fuseOk = false;
                        p.regFuse.message = "jump gate: 大跳且支持不足且未经慢路径复核，判 hold";
                        regFuseDiag_.fuseBlock = kRdFuseJump;   // 261205 诊断
                    }
                }
                // 261205 诊断：帧级兜底拦截门——成功=ok；否则取「最后实跑路径」的
                // 单路门；两路都没实跑则取首个非零单路门（都没有＝节流）
                regFuseDiag_.fuseBlock = fuseOk ? static_cast<int>(kRdFuseOk)
                    : (regFuseDiag_.slowTried != 0 ? regFuseDiag_.slowBlock
                       : (regFuseDiag_.fastTried != 0 ? regFuseDiag_.fastBlock
                          : (regFuseDiag_.slowBlock != 0 ? regFuseDiag_.slowBlock
                             : (regFuseDiag_.fastBlock != 0 ? regFuseDiag_.fastBlock
                                : static_cast<int>(kRdFuseThrottle)))));
                // 261206 诊断：地图重定位的算子原话进 [FC-REGDIAG]（此前只有拦截门代码，
                //「刚够 4 个地图点时 37% 失败」的机制无从从日志判定）
                lastFuseMsg_ = p.regFuse.message;
                if (lastFuseMsg_.size() > 90) lastFuseMsg_.resize(90);
                // 261206 诊断落盘（config tracking_recovery.fuseFailDump）：有效点够门槛却重定位
                // 失败 → 把算子的输入（当前点＋地图子集，位置/法线/来源）与输出写盘，供离线
                // 精确复现（地图点坐标是逐步慢融合更新的，事后从日志重建不到 1mm 级）
                if (!fuseOk && recovery_.fuseFailDump > 0 && fuseFailDumps_ < recovery_.fuseFailDump
                    && static_cast<int>(cur.positions.size()) >= cfg_.runtime.fuseMinMatched) {
                    if (!p.regFuse.success)
                        fuseMsgs += (fuseMsgs.empty() ? "" : " | ") + std::string("last: ")
                                  + p.regFuse.message;
                    dumpFuseFail_(p, cur, curSrc, sel, sel2, fuseMsgs);
                }
                if (fuseOk) {
                    p.regSource = "fuse";
                    p.regMatched = static_cast<int>(p.regFuse.matchedCount);
                    for (int i = 0; i < 9; ++i) p.R[i] = p.regFuse.R.val[i];
                    for (int i = 0; i < 3; ++i) p.T[i] = p.regFuse.T.val[i];
                    lastRegSuccessTime_ = std::chrono::steady_clock::now();
                    // 261206 续采重定位：对地图配准成功一次 → 恢复帧间光流
                    if (relockPending_.exchange(false, std::memory_order_acq_rel)) {
                        resumeRelockFrames_.fetch_add(1, std::memory_order_relaxed);
                        JMW_LOG_WARN("07-FiveChain",
                            "[fivechain] 续采重定位成功: matched={} rmse={:.4f}（快/慢路径={}）"
                            "——恢复帧间光流",
                            p.regFuse.matchedCount, p.regFuse.rmse, fromSlow ? "慢" : "快");
                    }
                    // 子集局部下标 → 库下标（快/慢路径按胜出来源译码）
                    const bool slowWon = fromSlow && !sel2.empty();
                    const std::vector<int>& usedSel = slowWon ? sel2 : sel;
                    std::vector<int> libIdxOfPair(usedSel.size(), -1);
                    for (size_t j = 0; j < usedSel.size(); ++j)
                        libIdxOfPair[j] = usedSel[j];
                    std::vector<int> gidByIndex(globalSet_.positions.size(), -1);
                    for (const auto& kv : globalIndexById_)   // 261205 更正：本表是「地图下标→编号」，
                        if (kv.second < gidByIndex.size()) gidByIndex[kv.second] = kv.first;   // 原写反，仅因号与下标恰好相等未出错
                    prevState_.rawPositions.clear();
                    prevState_.rawNormals.clear();
                    prevState_.globalIds.clear();
                    prevState_.R = p.regFuse.R;
                    prevState_.T = p.regFuse.T;
                    // 261205 地图身份合并半径（config map_identity.mergeRadiusMm，缺省 10mm）
                    const double mapMergeMm = fcMapMergeMmOf(cfg_.operators);
                    const long long frameNo =   // 发号留痕用（单调帧号）
                        static_cast<long long>(cycleCount_.load(std::memory_order_relaxed));
                    static std::atomic<bool> sMapIdAnnounced{false};
                    if (!sMapIdAnnounced.exchange(true))
                        JMW_LOG_INFO("07-FiveChain",
                            "[FC-MAPID] 地图身份只看位置（不看来源/法线）：合并半径 {:.1f}mm"
                            "（config map_identity.mergeRadiusMm），新建下限 {:.1f}mm",
                            mapMergeMm, 2.0 * mapMergeMm);
                    int gi = 0;
                    p.fuseMarkerGids.clear();
                    p.fuseMarkerGids.reserve(p.conic.markers.size());
                    for (const auto& m : p.conic.markers) {
                        if (!m.validCircle) continue;
                        int gid = -1;
                        for (const auto& co : p.regFuse.correspondences)
                            if (co.first == gi
                                && co.second >= 0
                                && co.second < static_cast<int>(libIdxOfPair.size())) {
                                const int libIdx = libIdxOfPair[static_cast<size_t>(co.second)];
                                if (libIdx >= 0 && libIdx < static_cast<int>(gidByIndex.size())
                                    && gidByIndex[libIdx] >= 0)
                                    gid = gidByIndex[libIdx];
                                break;
                            }
                        const cv::Point3d c(m.centerX, m.centerY, m.centerZ);
                        const cv::Vec3d n(m.normalX, m.normalY, m.normalZ);
                        const auto& Rf = p.regFuse.R;
                        const auto& Tf = p.regFuse.T;
                        const cv::Point3d gpos(Rf(0,0)*c.x + Rf(0,1)*c.y + Rf(0,2)*c.z + Tf(0),
                                               Rf(1,0)*c.x + Rf(1,1)*c.y + Rf(1,2)*c.z + Tf(1),
                                               Rf(2,0)*c.x + Rf(2,1)*c.y + Rf(2,2)*c.z + Tf(2));
                        const cv::Vec3d gnorm(Rf(0,0)*n(0) + Rf(0,1)*n(1) + Rf(0,2)*n(2),
                                              Rf(1,0)*n(0) + Rf(1,1)*n(1) + Rf(1,2)*n(2),
                                              Rf(2,0)*n(0) + Rf(2,1)*n(1) + Rf(2,2)*n(2));
                        if (gid < 0) {
                            // 未匹配点：261205 统一口径——只按位置判身份并入旧号／离所有地图点都远
                            // 即发新号／拿不准不入图（fc_map_admission.h，与帧间跟踪收编同一函数；
                            // 本路径取「首见即发号」，不看、不动候选池）。原「2mm 合并半径＋有向
                            // 法线门」废止（法线门对新校验补收的标志点必拒 → 同一标志点重复发号：
                            // 真机地图 181 点 vs 工件 20 个真标志点）。
                            // 261205 晚注：本路径首见即发号意味着只闪现一帧的误检出也会实时入图
                            //（真机趟 gid=20，离最近真点 49.7mm）。曾试过改为先当候选、二次复观测才
                            // 发号：399 帧回放实测定位成功帧 303→266（前沿只被扫到一帧的真点晚一帧
                            // 入图 → 临界帧丢定位 → 级联），与「扫描要连贯」冲突，撤销。改在全局
                            // 优化输入处设门：FrameObsAccumulator::setMinObsPerMarker（全程被观测
                            // <2 帧的标志点不进终版／导出／续扫基准），实时定位行为不变。
                            const fc::FcAdmitResult adm = fc::fcAdmitObservation(
                                globalSet_.positions, gpos, gnorm, candidates_, mapMergeMm, 1, frameNo);
                            if (adm.action == fc::FcAdmit::MergeExisting
                                && adm.mapIndex < static_cast<int>(gidByIndex.size())
                                && gidByIndex[adm.mapIndex] >= 0) {
                                gid = gidByIndex[adm.mapIndex];   // 同一个标志点：并入旧号
                            } else if (adm.action == fc::FcAdmit::Mint) {
                                gid = nextGid_++;          // 新标志点：发新号
                                if (fcMintLogOn()) {
                                    JMW_LOG_INFO("07-FiveChain",
                                        "[FC-MINT] 路径=fuse 新号 gid={} xyz=({:.1f},{:.1f},{:.1f}) 离最近地图点 {:.1f}mm"
                                        "｜首见即发号 帧 {}",
                                        gid, gpos.x, gpos.y, gpos.z, adm.d1, frameNo);
                                    fcLogSightingEvidence("fuse-发号", m, p, holdStreak_,
                                                          candidates_.size(), frameNo);
                                }
                            } else {
                                // 拿不准（两门之间／同时靠近两个地图点）：本帧不入图、不发号；
                                // 留在帧间状态里（无编号），下一帧再判
                                p.fuseMarkerGids.push_back(-1);
                                prevState_.rawPositions.push_back(c);
                                prevState_.rawNormals.push_back(n);
                                prevState_.globalIds.push_back(-1);
                                ++gi;
                                continue;
                            }
                        }
                        p.fuseMarkerGids.push_back(gid);   // 261103 fuse 帧观测入链旁路
                        // 写库体检：非有限值不入库（NaN 毒点致索引静默弃组）
                        const bool finiteOk = std::isfinite(gpos.x) && std::isfinite(gpos.y)
                            && std::isfinite(gpos.z) && std::isfinite(gnorm(0))
                            && std::isfinite(gnorm(1)) && std::isfinite(gnorm(2));
                        if (!finiteOk) {
                            JMW_LOG_WARN("07-FiveChain",
                                "[fivechain] frame_fuse: 写库拒绝非有限值点（gid={} 跳过）", gid);
                            prevState_.rawPositions.push_back(c);
                            prevState_.rawNormals.push_back(n);
                            prevState_.globalIds.push_back(gid);
                            ++gi;
                            continue;
                        }
                        const auto it = globalIndexById_.find(gid);
                        if (it == globalIndexById_.end()) {
                            globalIndexById_[gid] = globalSet_.positions.size();
                            globalSet_.positions.push_back(gpos);
                            globalSet_.normals.push_back(gnorm);
                        } else {
                            // 261103 EMA 慢融合（同 adoptRegistration 口径）
                            auto& gp = globalSet_.positions[it->second];
                            gp.x += kMapEma * (gpos.x - gp.x);
                            gp.y += kMapEma * (gpos.y - gp.y);
                            gp.z += kMapEma * (gpos.z - gp.z);
                            auto& gn = globalSet_.normals[it->second];
                            gn = gn + kMapEma * (gnorm - gn);
                            const double gnLen = cv::norm(gn);
                            if (gnLen > 1e-12) gn /= gnLen;
                        }
                        prevState_.rawPositions.push_back(c);
                        prevState_.rawNormals.push_back(n);
                        prevState_.globalIds.push_back(gid);
                        ++gi;
                    }
                    ++libVersion_;   // 库已写 → 索引脏
                } else {
                    p.regSource = "hold";
                }
            }   // 法线合理性通过分支闭合
        } else {
            p.regSource = "hold";
            regFuseDiag_.fuseBlock = kRdFuseNoPre;   // 261205 诊断：prevState 空或地图空
        }
        // hold 连击记账（捞点半径自适应＋停手门）；非 hold 即清零
        if (p.regSource == "hold") ++holdStreak_;
        else holdStreak_ = 0;
        // 诊断计数
        if (p.regSource == "first") diagRegFirst_.fetch_add(1, std::memory_order_relaxed);
        else if (p.regSource == "flow") diagRegFlow_.fetch_add(1, std::memory_order_relaxed);
        else if (p.regSource == "fuse") diagRegFuse_.fetch_add(1, std::memory_order_relaxed);
        else if (p.regSource == "hold") diagRegHold_.fetch_add(1, std::memory_order_relaxed);
    } catch (const std::exception& e) {
        fail("registration", p, e.what());
        p.regSource = "hold";
        diagRegHold_.fetch_add(1, std::memory_order_relaxed);
        regFuseDiag_.fuseBlock = kRdFuseExc;   // 261205 诊断
    }
    // hold/skip：保留基线上帧 R/T（prevState 停在上一次成功帧）
}

// ---------------------------------------------------------------------------
// 261211 弱地图重锚（config tracking_recovery.weakMapReanchor，缺省关）
// 真机 17:39 趟：首帧只锁进 4 个标志点，之后一个点对不上就重定位失败（需 ≥4 个对应、
// 地图只有 4 个），地图长大又要先配准成功——755 帧只成功 1 帧、激光零融合、全局优化
// 失败。runRegistrationPass 判 hold 后询问判定（fc_weak_map_reanchor.h）：条件满足
// 则清空地图状态，当前帧重走一遍 pass（＝首帧建图，新世界系）；重建不成立原样还原。
// 下游各线程见 p.reanchored 只动自己的状态（融合线程丢断档缓存、收割线程清标志点云与
// 逐帧观测）——帧按序流经各级，重锚帧到达时此前各帧已处理完。
// ---------------------------------------------------------------------------
std::string FcHarnessCompat::weakMapReanchorReason(const scr::CycleProductsCompat& p) const {
    fc::FcWeakMapReanchorInput in;
    in.firstPoseTaken = diagRegFirst_.load(std::memory_order_relaxed) > 0;
    in.secondsSinceLastSuccess = lastRegSuccessTime_.time_since_epoch().count() > 0
        ? std::chrono::duration<double>(
              std::chrono::steady_clock::now() - lastRegSuccessTime_).count()
        : 0.0;
    in.mapSize = static_cast<int>(globalSet_.positions.size());
    in.curValidPts = p.markersValid;
    in.fusedLaserPts = voxelFuseOp_ ? voxelFuseOp_->GetFusedPointCount() : 0;
    return fc::fcWeakMapReanchorReason(recovery_, in);
}

void FcHarnessCompat::runRegistrationImpl(scr::CycleProductsCompat& p, bool record) {
    runRegistrationPass(p, record);
    if (p.regSource != "hold") return;
    const std::string why = weakMapReanchorReason(p);
    if (why.empty()) return;
    // 旧状态快照（弱地图只有几个点，拷贝廉价）：当前帧建图不成立时原样还原
    const calib::GlobalMarkerSet oldSet = globalSet_;
    const std::map<int, size_t> oldById = globalIndexById_;
    const calib::PrevFrameState oldPrev = prevState_;
    const std::vector<fc::FcCandidate> oldCand = candidates_;
    const int oldHoldStreak = holdStreak_;
    const size_t oldLibVersion = libVersion_;
    std::unique_ptr<scr::TriangleLibraryIndex> oldIndex = std::move(libIndex_);
    globalSet_ = calib::GlobalMarkerSet{};
    globalIndexById_.clear();
    prevState_ = calib::PrevFrameState{};
    candidates_.clear();
    holdStreak_ = 0;
    ++libVersion_;   // 库已变 → 索引脏
    runRegistrationPass(p, record);
    if (p.regSource == "first") {
        p.reanchored = true;
        diagRegReanchor_.fetch_add(1, std::memory_order_relaxed);
        JMW_LOG_WARN("07-FiveChain",
            "[FC-REANCHOR] {} → 以本帧重建地图：新地图 {} 点（新世界系；旧地图的逐帧观测、"
            "断档缓存与标志点显示云随本帧作废）",
            why, globalSet_.positions.size());
        return;
    }
    globalSet_ = oldSet;
    globalIndexById_ = oldById;
    prevState_ = oldPrev;
    candidates_ = oldCand;
    holdStreak_ = oldHoldStreak;
    libVersion_ = oldLibVersion;
    libIndex_ = std::move(oldIndex);
    JMW_LOG_WARN("07-FiveChain",
        "[FC-REANCHOR] 条件满足但本帧建图未成立（{}）——保持原地图", why);
}

// ---------------------------------------------------------------------------
// 【261205 配准连贯性诊断】包装层——见 harness.h RegFuseDiag。纯观测：本层只读
// 产物/状态，唯一写入是 regFuseDiag_ 与 rd* 计数（诊断自有量）。
// ---------------------------------------------------------------------------
void FcHarnessCompat::runRegistration(scr::CycleProductsCompat& p, bool record) {
    const int lv = fcRegDiagLevel();
    if (lv <= 0) {
        runRegistrationImpl(p, record);
        return;
    }
    if (!regCfgLogged_) {          // [FC-REGCFG] 每会话一条：生效门限
        regCfgLogged_ = true;
        regDiagLogConfig();
    }
    const auto t0 = std::chrono::steady_clock::now();
    regDiagBegin(p, t0);
    // 上帧状态快照：impl 采纳后会重建 prevState_，探针要的是「配准前」的上帧
    calib::PrevFrameState prevSnap;
    if (!prevState_.empty()) prevSnap = prevState_;
    runRegistrationImpl(p, record);
    regDiagEnd(p, t0, prevSnap);
}

// ---------------------------------------------------------------------------
// 261206 断档补帧回执（融合线程）：这一帧已按插值位姿补融合 → 观测累加器改记插值位姿并
// 计入激光重放（关闭会话时全局优化把它当不信任帧，位姿由前后信任帧的修正插值得到）
// ---------------------------------------------------------------------------
void FcHarnessCompat::noteGapFilled(uint64_t frameId, const cv::Matx33d& R, const cv::Vec3d& T) {
    if (adapter_ != nullptr) adapter_->obs().markGapFilled(frameId, R.val, T.val);
}

// ---------------------------------------------------------------------------
// 261206 诊断落盘：地图重定位失败现场（config tracking_recovery.fuseFailDump，缺省 0＝不落）
// 背景：21:11 真机趟「视野里恰好 4 个点在地图里」时重定位成功率仅 63%，日志只有拦截门
// 代码、没有失败机制；地图点坐标是逐步慢融合更新的，事后从日志重建不到 1mm 级——只能在
// 失败当场把算子的输入输出原样记下来，离线用同一算子精确复现。
// 文本格式（diagnostics/fc_fuse_fail/fuse_<帧号>.txt）：
//   frame/params/msg 头行 → CUR n 行「x y z nx ny nz 来源(c|g)」（当前帧有效点，设备系）
//   → LIB n 行「地图下标 编号 x y z nx ny nz」（本次喂给算子的地图子集现值，世界系）
// ---------------------------------------------------------------------------
void FcHarnessCompat::dumpFuseFail_(const scr::CycleProductsCompat& p,
                                    const calib::MarkerPointSet& cur,
                                    const std::string& curSrc,
                                    const std::vector<int>& sel,
                                    const std::vector<int>& sel2,
                                    const std::string& msgs) {
    ++fuseFailDumps_;
    try {
        namespace fs = std::filesystem;
        const fs::path dir = fs::path("diagnostics") / "fc_fuse_fail";
        fs::create_directories(dir);
        char name[64] = {0};
        std::snprintf(name, sizeof(name), "fuse_%06lld.txt",
                      static_cast<long long>(cycleCount_.load(std::memory_order_relaxed)));
        std::ofstream out((dir / name).string(), std::ios::trunc);
        if (!out) {
            JMW_LOG_WARN("07-FiveChain", "[FC-FUSEFAILDUMP] 落盘失败（目录不可写）：{}", dir.string());
            return;
        }
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "frame %lld holdStreak %d mapSize %d minMatched %d lastMatched %d lastCorr %d "
                      "lastRmse %.4f lastSuccess %d\n",
                      static_cast<long long>(cycleCount_.load(std::memory_order_relaxed)), holdStreak_,
                      static_cast<int>(globalSet_.positions.size()), cfg_.runtime.fuseMinMatched,
                      static_cast<int>(p.regFuse.matchedCount),
                      static_cast<int>(p.regFuse.totalCorrespondences), p.regFuse.rmse,
                      p.regFuse.success ? 1 : 0);
        out << "# JMWFCFUSEFAIL 1\n"
               "# 261206 地图重定位失败现场（离线精确复现原料）——CUR 当前帧有效点（设备系；末列 "
               "c 过圆性检验／g 几何一致校验补收）｜LIB 喂给算子的地图子集现值（世界系）\n"
            << buf << "msg " << msgs << "\n";
        std::snprintf(buf, sizeof(buf),
                      "params matchMode %d triGateMm %.4f triGateRatio %.6f triNormalDeg %.1f "
                      "sideTolMm %.4f sideTolRatio %.6f maxRmseMm %.3f fastSel %d slowSel %d\n",
                      fuseParams_.matchMode, fuseParams_.triangleVerifyGateMm,
                      fuseParams_.triangleVerifyGateRatio, fuseParams_.triangleNormalMaxAngleDeg,
                      fuseParams_.triangleSideTolMm, fuseParams_.triangleSideTolRatio,
                      cfg_.runtime.fuseMaxRmseMm, static_cast<int>(sel.size()),
                      static_cast<int>(sel2.size()));
        out << buf;
        out << "fastSel";
        for (int k : sel) out << ' ' << k;
        out << "\nslowSel";
        for (int k : sel2) out << ' ' << k;
        out << "\n";
        out << "CUR " << cur.positions.size() << "\n";
        for (size_t k = 0; k < cur.positions.size(); ++k) {
            std::snprintf(buf, sizeof(buf), "%.4f %.4f %.4f %.5f %.5f %.5f %c\n",
                          cur.positions[k].x, cur.positions[k].y, cur.positions[k].z,
                          cur.normals[k](0), cur.normals[k](1), cur.normals[k](2),
                          k < curSrc.size() ? curSrc[k] : 'c');
            out << buf;
        }
        std::vector<int> libIdx;
        for (int k : sel)
            if (k >= 0 && k < static_cast<int>(globalSet_.positions.size())) libIdx.push_back(k);
        for (int k : sel2)
            if (k >= 0 && k < static_cast<int>(globalSet_.positions.size())) libIdx.push_back(k);
        std::sort(libIdx.begin(), libIdx.end());
        libIdx.erase(std::unique(libIdx.begin(), libIdx.end()), libIdx.end());
        std::vector<int> gidOfLib(globalSet_.positions.size(), -1);   // 地图下标 → 编号
        for (const auto& kv : globalIndexById_)
            if (kv.second < gidOfLib.size()) gidOfLib[kv.second] = kv.first;
        out << "LIB " << libIdx.size() << "\n";
        for (int k : libIdx) {
            const auto& q = globalSet_.positions[static_cast<size_t>(k)];
            const auto& n = globalSet_.normals[static_cast<size_t>(k)];
            std::snprintf(buf, sizeof(buf), "%d %d %.4f %.4f %.4f %.5f %.5f %.5f\n", k,
                          gidOfLib[static_cast<size_t>(k)], q.x, q.y, q.z, n(0), n(1), n(2));
            out << buf;
        }
        out.close();
        JMW_LOG_INFO("07-FiveChain",
            "[FC-FUSEFAILDUMP] 重定位失败现场已落盘 {}/{}：diagnostics/fc_fuse_fail/{}（有效点 {} "
            "地图 {} msg={}）", fuseFailDumps_, recovery_.fuseFailDump, name, cur.positions.size(),
            globalSet_.positions.size(), msgs);
    } catch (const std::exception& e) {
        JMW_LOG_WARN("07-FiveChain", "[FC-FUSEFAILDUMP] 落盘异常（忽略，不影响配准）：{}", e.what());
    } catch (...) {
        JMW_LOG_WARN("07-FiveChain", "[FC-FUSEFAILDUMP] 落盘未知异常（忽略，不影响配准）");
    }
}

void FcHarnessCompat::regDiagLogConfig() {
    const auto& fp = flowOp_->GetParams();
    const double jumpMm = [] {
        const char* e = getenv("JMW_FC_JUMPMM");
        return e ? atof(e) : 15.0;
    }();
    const int promote = fc::fcPromoteThreshold();   // 与两条写图路径同一口径
    double conicR = -1.0, conicTol = -1.0, conicResid = -1.0;
    if (!markerLanes_.empty() && markerLanes_.front() && markerLanes_.front()->conic) {
        const auto& cp = markerLanes_.front()->conic->GetParams();
        conicR = cp.nominalRadiusMm;
        conicTol = cp.radiusToleranceRatio;
        conicResid = cp.maxReprojResidualPx;
    }
    const int libMax = std::max(6, std::min(64, std::min(fuseParams_.triangleMaxPoints,
                                                         cfg_.runtime.fuseSubsetMax)));
    JMW_LOG_WARN("07-FiveChain",
        "[FC-REGCFG] flow matchDist={}mm normalAng={}deg minMatched={} firstMin=4 "
        "firstSearch={}mm rmseGate={} normalWeight={} | gates flowAdopt first=2 next=4 "
        "jump={}mm/8deg(scale<=15) drift={}x | fuse minMatched={} maxRmse={}mm mode={} "
        "triGate={}mm triNormal={}deg subsetMax={} libMax={} fast<=15streak slowEvery3 "
        "recovery=3s | marker cclMinArea={} cclMaxArea={} conicR={}mm radiusTol={} "
        "maxResid={}px | holdSkip={} promote={} mapEma={} diagLevel={}",
        fp.matchDistThresh, fp.normalAngleThresh, fp.minMatchedPoints,
        fp.matchDistThresh * fp.firstFrameSearchScale, fp.rmseMaxGate,
        fp.useNormalWeight ? 1 : 0, jumpMm, cfg_.runtime.flowRmseDriftRatio,
        cfg_.runtime.fuseMinMatched, cfg_.runtime.fuseMaxRmseMm, fuseParams_.matchMode,
        fuseParams_.triangleVerifyGateMm, fuseParams_.triangleNormalMaxAngleDeg,
        cfg_.runtime.fuseSubsetMax, libMax, cclMinArea_, cclMaxArea_, conicR, conicTol,
        conicResid, cfg_.fivechain.holdSkip, promote, kMapEma, fcRegDiagLevel());
}

void FcHarnessCompat::regDiagBegin(scr::CycleProductsCompat& p,
                                   std::chrono::steady_clock::time_point t0) {
    RegFuseDiag& d = regFuseDiag_;
    d = RegFuseDiag{};
    // —— 标志点链逐级（自本帧产物读取——链在 marker 车道已跑完）——
    d.cclL = static_cast<int>(p.cclL.components.size());
    d.cclR = static_cast<int>(p.cclR.components.size());
    d.splitL = static_cast<int>(p.splitL.splitImages.size());
    d.splitR = static_cast<int>(p.splitR.splitImages.size());
    d.zernL = static_cast<int>(p.zernL.size());
    d.zernR = static_cast<int>(p.zernR.size());
    d.mergeL = p.mergeL.groupCount;
    d.mergeR = p.mergeR.groupCount;
    d.undL = p.undistCpu.groupCount1;
    d.undR = p.undistCpu.groupCount2;
    d.ellL = static_cast<int>(p.ellL.size());
    d.ellR = static_cast<int>(p.ellR.size());
    for (const auto& e : p.ellL) {
        d.ellOkL += e.success ? 1 : 0;
        d.ellInL += e.inlierCount;
        d.ellTotL += e.totalPointCount;
    }
    for (const auto& e : p.ellR) {
        d.ellOkR += e.success ? 1 : 0;
        d.ellInR += e.inlierCount;
        d.ellTotR += e.totalPointCount;
    }
    d.pairs = static_cast<int>(p.mm.centerMatches.size());
    d.det = p.markersDetected;
    d.valid = p.markersValid;
    for (size_t r = 1; r < calib::kFailReasonCount; ++r)
        d.conicFail[r] = static_cast<int>(p.conic.statistics.failReasonHistogram[r]);
    for (const auto& dg : p.conic.diagnostics) d.conicComp += dg.droppedByCompetition ? 1 : 0;
    // —— 断链级（runMarkerChainRuns/Core 的 fail/return 次序同序判定）——
    bool zernOk = !p.zernL.empty() && !p.zernR.empty();
    for (const auto& z : p.zernL) zernOk = zernOk && z.success;
    for (const auto& z : p.zernR) zernOk = zernOk && z.success;
    if (!p.sepL.d_markingPointMask)
        d.mkStage = kRdMkNoMask;        // markerLoop 未投喂链（掩膜缺/读帧墓碑/RLE 溢出）
    else if (!p.cclL.success || !p.cclR.success || p.cclL.components.empty()
             || p.cclR.components.empty())
        d.mkStage = kRdMkCcl;
    else if (!p.splitL.success || !p.splitR.success)
        d.mkStage = kRdMkSplit;
    else if (!zernOk)
        d.mkStage = kRdMkZernike;
    else if (!p.mergeL.success || !p.mergeR.success)
        d.mkStage = kRdMkMerge;
    else if (!p.undistCpu.success)
        d.mkStage = kRdMkUndist;
    else if (d.det == 0)
        d.mkStage = kRdMkEllipse0;
    else if (!p.mm.success)
        d.mkStage = kRdMkMatch;
    else if (d.pairs == 0)
        d.mkStage = kRdMkPair0;
    else if (d.valid == 0)
        d.mkStage = kRdMkConic0;
    else
        d.mkStage = kRdMkOk;
    // —— 图像亮度/饱和（抽样）——
    fcRegImgStat(p.frameGrayL, d.meanL, d.satL);
    fcRegImgStat(p.frameGrayR, d.meanR, d.satR);
    // —— 时序 ——
    if (regDiagLastCall_.time_since_epoch().count() > 0)
        d.dtMs = static_cast<float>(std::chrono::duration<double, std::milli>(
            t0 - regDiagLastCall_).count());
    regDiagLastCall_ = t0;
    if (lastRegSuccessTime_.time_since_epoch().count() > 0)
        d.sinceOkMs = static_cast<float>(std::chrono::duration<double, std::milli>(
            t0 - lastRegSuccessTime_).count());
    // gap：上次配准成功以来的 fc 帧数（会话尚未成功过＝自会话首帧起）
    d.frameGap = static_cast<int>(cycleCount_.load(std::memory_order_relaxed) - regDiagOkCycle_);
    d.fid = p.metaFrameId;
    if (p.metaFrameId > 0 && regDiagLastFid_ > 0)
        d.fidGap = static_cast<int>(p.metaFrameId - regDiagLastFid_);
    regDiagLastFid_ = p.metaFrameId;
}

// 光流四门探针——按算子 fuseSubsequentFrame 的门限/次序镜像重算（只读 prevState
// 快照与本帧有效圆；算子实例/状态不触碰）：
//   门1 距离  |cur−prev| < matchDistThresh（相机系直比——不补偿帧间运动）
//   门2 法线  夹角 < normalAngleThresh（|cos|，算子 normalAngleDeg 同式）
//   门1+2 候选按距升序贪心一对一（算子同款）
//   门3 编号  上帧点 globalId ≥ 0（候选池未转正＝-1）
//   门4 地图  算子口径＝globalSet_[gid]（gid 直接作下标）与 R_prev·p_prev+T_prev
//             距离 ≤ 2×matchDistThresh；gLibMap 另按 07 的 gid→下标反查表口径计
//             （gLibMap>gLib 即编号与地图下标错位的直接证据）
void FcHarnessCompat::regDiagFlowProbe(const calib::PrevFrameState& prev,
                                       const std::vector<cv::Point3d>& cur,
                                       const std::vector<cv::Vec3d>& curN) {
    RegFuseDiag& d = regFuseDiag_;
    const calib::MarkerOpticalFlowFuseCPUParams& prm = flowOp_->GetParams();
    const size_t N = cur.size();
    const size_t M = prev.rawPositions.size();
    d.curN = static_cast<int>(N);
    d.prevN = static_cast<int>(M);
    d.prevGidN = 0;
    for (int g : prev.globalIds) d.prevGidN += g >= 0 ? 1 : 0;
    if (N == 0 || M == 0 || N * M > 65536) return;   // 点数过大（标定板级）不计探针
    auto norm = [](const cv::Vec3d& n0) {
        cv::Vec3d n = n0;
        const double len = std::sqrt(n.dot(n));
        if (len > 1e-12) n /= len;
        else n = cv::Vec3d(0, 0, 1);          // 算子 normalizeNormal 同式（退化→z 轴）
        return n;
    };
    std::vector<cv::Vec3d> pn(M), cn(N);
    for (size_t j = 0; j < M; ++j) pn[j] = norm(prev.rawNormals[j]);
    for (size_t i = 0; i < N; ++i) cn[i] = norm(curN[i]);
    struct Cand { int i, j; float dist; };
    std::vector<Cand> c1, c12;
    std::vector<float> dmin(N, 1e30f);        // 每当前点「最近上帧点距」（不过任何门）
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < M; ++j) {
            const double dx = cur[i].x - prev.rawPositions[j].x;
            const double dy = cur[i].y - prev.rawPositions[j].y;
            const double dz = cur[i].z - prev.rawPositions[j].z;
            const double dist = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (dist < dmin[i]) dmin[i] = static_cast<float>(dist);
            if (dist >= prm.matchDistThresh) continue;           // 门1
            c1.push_back({static_cast<int>(i), static_cast<int>(j), static_cast<float>(dist)});
            const double cosA = std::min(1.0, std::abs(cn[i].dot(pn[j])));
            if (std::acos(cosA) * 180.0 / CV_PI >= prm.normalAngleThresh) continue;   // 门2
            c12.push_back({static_cast<int>(i), static_cast<int>(j), static_cast<float>(dist)});
        }
    }
    std::vector<float> ds = dmin;
    std::sort(ds.begin(), ds.end());
    d.nearMin = ds[0];
    d.nearMed = ds[N / 2];
    d.nearMax = ds[N - 1];
    // 延续点（最近上帧点距 <50mm——排除新进/离开画面的标志点）的最近距中位：
    // 帧间位移量级（光流门1＝2mm）。新进点离任何上帧点都是几十 mm，会把整体中位拉偏。
    std::vector<float> cont;
    for (float v : ds)
        if (v < 50.f) cont.push_back(v);
    if (!cont.empty()) d.nearCont = cont[cont.size() / 2];
    for (float v : dmin) {
        d.nearLt2 += v < 2.f ? 1 : 0;
        d.nearLt4 += v < 4.f ? 1 : 0;
        d.nearLt8 += v < 8.f ? 1 : 0;
    }
    auto greedy = [&](std::vector<Cand>& c) {
        std::sort(c.begin(), c.end(),
                  [](const Cand& a, const Cand& b) { return a.dist < b.dist; });
        std::vector<char> ui(N, 0), uj(M, 0);
        std::vector<std::pair<int, int>> out;
        for (const auto& x : c) {
            if (ui[static_cast<size_t>(x.i)] || uj[static_cast<size_t>(x.j)]) continue;
            ui[static_cast<size_t>(x.i)] = uj[static_cast<size_t>(x.j)] = 1;
            out.emplace_back(x.i, x.j);
        }
        return out;
    };
    const auto p1 = greedy(c1);
    const auto p12 = greedy(c12);
    d.gDist = static_cast<int>(p1.size());
    d.gNorm = static_cast<int>(p12.size());
    // 门3 编号 / 门4 地图守卫（算子 fuseSubsequentFrame 同序）
    const bool useLib = !globalSet_.empty();
    auto toGlobal = [&](int j) {
        const cv::Matx33d& R = prev.R;
        const cv::Point3d& q = prev.rawPositions[static_cast<size_t>(j)];
        return cv::Point3d(R(0, 0) * q.x + R(0, 1) * q.y + R(0, 2) * q.z + prev.T(0),
                           R(1, 0) * q.x + R(1, 1) * q.y + R(1, 2) * q.z + prev.T(1),
                           R(2, 0) * q.x + R(2, 1) * q.y + R(2, 2) * q.z + prev.T(2));
    };
    auto far = [&](const cv::Point3d& a, const cv::Point3d& b) {
        const double dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
        return std::sqrt(dx * dx + dy * dy + dz * dz) > 2.0 * prm.matchDistThresh;
    };
    for (const auto& pr : p12) {
        const int j = pr.second;
        const int gid = j < static_cast<int>(prev.globalIds.size()) ? prev.globalIds[static_cast<size_t>(j)] : -1;
        if (gid < 0) continue;                                   // 门3
        ++d.gGid;
        if (!useLib) {                                           // 无地图（历史口径）
            ++d.gLib;
            ++d.gLibMap;
            continue;
        }
        const cv::Point3d pg = toGlobal(j);
        if (gid < static_cast<int>(globalSet_.positions.size())
            && !far(globalSet_.positions[static_cast<size_t>(gid)], pg))
            ++d.gLib;                                            // 门4（算子口径）
        const auto it = globalIndexById_.find(gid);              // 门4（反查表口径）
        if (it != globalIndexById_.end()
            && it->second < globalSet_.positions.size()
            && !far(globalSet_.positions[it->second], pg))
            ++d.gLibMap;
    }
    // 主流失门＝累计配对数跌幅最大者（距离→法线→编号→地图）
    const int drops[4] = {static_cast<int>(N) - d.gDist, d.gDist - d.gNorm,
                          d.gNorm - d.gGid, d.gGid - d.gLib};
    int best = 0;
    for (int k = 1; k < 4; ++k)
        if (drops[k] > drops[best]) best = k;
    d.flowLoss = drops[best] > 0 ? kRdLossDist + best : kRdLossNone;
    d.probeOn = true;
}

void FcHarnessCompat::regDiagEnd(scr::CycleProductsCompat& p,
                                 std::chrono::steady_clock::time_point t0,
                                 const calib::PrevFrameState& prevSnap) {
    (void)t0;
    RegFuseDiag& d = regFuseDiag_;
    const int lv = fcRegDiagLevel();
    const int srcCode = fcRegSrcCode(p.regSource);
    const bool ok = srcCode <= 2;                    // first/flow/fuse
    // —— 光流归因：impl 已标 adopt/jump/drift；其余＝算子失败 or 匹配数<采纳门 ——
    d.opSuccess = p.regFlow.success ? 1 : 0;
    d.opMatched = static_cast<int>(p.regFlow.getMatchedCount());
    d.opRmse = static_cast<float>(p.regFlow.statistics.rmse);
    if (d.flowGate == kRdFlowNone && srcCode != 4)
        d.flowGate = p.regFlow.success ? kRdFlowFew : kRdFlowOpFail;
    // —— 四门探针：仅光流未采纳且有上帧状态 ——
    if (d.flowGate >= kRdFlowOpFail && !prevSnap.empty()) {
        std::vector<cv::Point3d> cur;
        std::vector<cv::Vec3d> curN;
        cur.reserve(p.conic.markers.size());
        curN.reserve(p.conic.markers.size());
        for (const auto& m : p.conic.markers) {
            if (!m.validCircle) continue;
            cur.emplace_back(m.centerX, m.centerY, m.centerZ);
            curN.emplace_back(m.normalX, m.normalY, m.normalZ);
        }
        if (!cur.empty()) regDiagFlowProbe(prevSnap, cur, curN);
    }
    d.holdStreak = holdStreak_;
    d.libSize = static_cast<int>(globalSet_.positions.size());
    // —— 会话累计（collector 窗口差分）——
    constexpr std::memory_order rl = std::memory_order_relaxed;
    rdSrc_[srcCode].fetch_add(1, rl);
    rdMk_[d.mkStage].fetch_add(1, rl);
    if (d.flowGate != kRdFlowNone) rdFlowGate_[d.flowGate].fetch_add(1, rl);
    if (d.probeOn) rdFlowLoss_[d.flowLoss].fetch_add(1, rl);
    // 兜底拦截门只计「确实评估过兜底」的帧（兜底分支进入/法线双峰拒/无前提/异常）
    if (p.usedFrameFuse || d.fuseBlock == kRdFuseNoPre || d.fuseBlock == kRdFuseExc
        || d.fuseBlock == kRdFuseNormOpp)
        rdFuseBlock_[d.fuseBlock].fetch_add(1, rl);
    rdDet_[fcRegHistIdx(d.det)].fetch_add(1, rl);
    rdValid_[fcRegHistIdx(d.valid)].fetch_add(1, rl);
    for (size_t r = 1; r < calib::kFailReasonCount; ++r)
        if (d.conicFail[r] > 0) rdConicFail_[r].fetch_add(d.conicFail[r], rl);
    if (d.conicComp > 0) rdConicComp_.fetch_add(d.conicComp, rl);
    if (d.dtMs >= 0.f) rdDt_[fcRegDtBin(d.dtMs)].fetch_add(1, rl);
    if (d.meanL >= 0.f) rdMeanLx10_.fetch_add(static_cast<long>(d.meanL * 10.0 + 0.5), rl);
    if (d.satL >= 30.f) rdSatFrames_.fetch_add(1, rl);
    rdCalls_.fetch_add(1, rl);
    if (ok) regDiagOkCycle_ = cycleCount_.load(rl);
    // —— [FC-REGDIAG] 出线：缺省仅非成功帧/迁移帧且 ≥200ms；level 2 逐帧 ——
    const auto now = std::chrono::steady_clock::now();
    const bool logged = regDiagLastLog_.time_since_epoch().count() > 0;
    const bool want = lv >= 2 || !ok || srcCode != regDiagLastSrc_ || !logged
                      || now - regDiagLastLog_ >= std::chrono::seconds(2);
    const bool due = lv >= 2 || !logged
                     || now - regDiagLastLog_ >= std::chrono::milliseconds(200);
    regDiagLastSrc_ = srcCode;
    if (!(want && due)) return;

    std::string fs;
    for (size_t r = 1; r < calib::kFailReasonCount; ++r) {
        if (d.conicFail[r] <= 0) continue;
        if (!fs.empty()) fs += ' ';
        fs += fmt::format("{}:{}", calib::ConicFailReasonName(static_cast<calib::ConicFailReason>(r)),
                          d.conicFail[r]);
    }
    std::string s;
    s.reserve(900);
    s += fmt::format("[FC-REGDIAG] f={} dt={:.1f}ms sinceOk={:.0f}ms gap={} src={} mk={} fid={}(+{})",
                     cycleCount_.load(rl), d.dtMs, d.sinceOkMs, d.frameGap, p.regSource,
                     kFcRdMkName[d.mkStage], d.fid, d.fidGap);
    s += fmt::format(" | mk ccl={}|{} split={}|{} zern={}|{} merge={}|{} und={}|{} "
                     "ell={}/{}|{}/{} inlier={}/{}|{}/{} pair={} det={} valid={} fail[{}] comp={}",
                     d.cclL, d.cclR, d.splitL, d.splitR, d.zernL, d.zernR, d.mergeL, d.mergeR,
                     d.undL, d.undR, d.ellOkL, d.ellL, d.ellOkR, d.ellR, d.ellInL, d.ellTotL,
                     d.ellInR, d.ellTotR, d.pairs, d.det, d.valid, fs, d.conicComp);
    s += fmt::format(" | img L={:.0f}/s{:.0f}% R={:.0f}/s{:.0f}%",
                     d.meanL, d.satL, d.meanR, d.satR);
    s += fmt::format(" | flow op={} m={} m0={} rmse={:.2f} gate={}", d.opSuccess, d.opMatched,
                     static_cast<int>(p.regFlow.statistics.matchedCount), d.opRmse,
                     kFcRdFlowName[d.flowGate]);
    if (d.probeOn) {
        s += fmt::format(" | probe N={} prev={}({}gid) near<2={} <4={} <8={} "
                         "dmin={:.1f}/{:.1f}/{:.1f} cont={:.1f} pair dist={} norm={} gid={} lib={} "
                         "libMap={} loss={}",
                         d.curN, d.prevN, d.prevGidN, d.nearLt2, d.nearLt4, d.nearLt8,
                         d.nearMin, d.nearMed, d.nearMax, d.nearCont, d.gDist, d.gNorm, d.gGid,
                         d.gLib, d.gLibMap, kFcRdLossName[d.flowLoss]);
    }
    if (p.usedFrameFuse || d.fuseBlock == kRdFuseNoPre || d.fuseBlock == kRdFuseExc
        || d.fuseBlock == kRdFuseNormOpp) {
        s += fmt::format(" | fuse opp={:.0f} fast[{}] slow[{}] blk={} msg={}", d.normOpp,
                         fcRdPathStr(d.fastTried, d.fastSel, d.fastMatched, d.fastCorr, d.fastRmse,
                                     d.fastBlock),
                         fcRdPathStr(d.slowTried, d.slowSel, d.slowMatched, d.slowCorr, d.slowRmse,
                                     d.slowBlock),
                         kFcRdFuseName[d.fuseBlock], lastFuseMsg_);   // 261206 算子原话
    }
    s += fmt::format(" | lib={} streak={}", d.libSize, d.holdStreak);
    JMW_LOG_INFO("07-FiveChain", "{}", s);
    regDiagLastLog_ = now;

    // 261205 人工口径「不用存图像，直接 log 里写明」：逐对拒因明细（随 [FC-REGDIAG]
    // 限频出线）——有配对但有效点<4 的帧，逐对写：拒因/重建半径/重投影残差/截面轴比
    // ＋左右椭圆 矩心·长短轴·内点·边缘点 ＋ 左右矩心差（视差/行差）＋有效对的 XYZ。
    // 用途：定位「检出 4~9 个、过校验只有 1~3 个」到底卡在哪一度量。
    if (d.pairs > 0 && d.valid < 4) {
        int k = 0;
        for (const auto& dg : p.conic.diagnostics) {
            if (k >= 10) break;
            ++k;
            const auto* eL = dg.leftIdx >= 0 && dg.leftIdx < static_cast<int>(p.ellL.size())
                                 ? &p.ellL[static_cast<size_t>(dg.leftIdx)] : nullptr;
            const auto* eR = dg.rightIdx >= 0 && dg.rightIdx < static_cast<int>(p.ellR.size())
                                 ? &p.ellR[static_cast<size_t>(dg.rightIdx)] : nullptr;
            bool hasXyz = false;
            cv::Point3d xyz(0.0, 0.0, 0.0);
            for (const auto& m : p.conic.markers) {
                if (m.validCircle && m.leftEllipseIdx == dg.leftIdx
                    && m.rightEllipseIdx == dg.rightIdx) {
                    xyz = cv::Point3d(m.centerX, m.centerY, m.centerZ);
                    hasXyz = true;
                    break;
                }
            }
            auto ell = [](const calib::EllipseFitCPUResult* e) -> std::string {
                return e ? fmt::format("u={:.1f} v={:.1f} a={:.1f}/{:.1f}px in={}/{}",
                                       e->centerX, e->centerY, e->majorAxis, e->minorAxis,
                                       e->inlierCount, e->totalPointCount)
                         : std::string("-");
            };
            JMW_LOG_INFO("07-FiveChain",
                "[FC-PAIR] f={} #{} L{}-R{} {} r={:.2f}mm resid={:.2f}px axisRatio={:.3f} "
                "sol={} comp={} | L {} | R {} | du={:.1f} dv={:.1f}{}",
                cycleCount_.load(rl), k, dg.leftIdx, dg.rightIdx,
                calib::ConicFailReasonName(dg.failReason), dg.reconstructedRadiusMm,
                dg.reprojResidualPx, dg.sectionAxisRatio, dg.solutionCount,
                dg.droppedByCompetition ? 1 : 0, ell(eL), ell(eR),
                (eL && eR) ? eL->centerX - eR->centerX : 0.0,
                (eL && eR) ? eL->centerY - eR->centerY : 0.0,
                hasXyz ? fmt::format(" | xyz=({:.1f},{:.1f},{:.1f})", xyz.x, xyz.y, xyz.z)
                       : std::string(""));
        }
    }
}

// ---------------------------------------------------------------------------
// adoptRegistration — 收编光流成功结果：置 R/T、重建 prevState（含新点发号
// 入图/查重/候选池）、维护全局地图（沙盒 L1556-1666 对齐）
// ---------------------------------------------------------------------------
void FcHarnessCompat::adoptRegistration(calib::MarkerOpticalFlowFuseCPUResult& res,
                                        scr::CycleProductsCompat& p) {
    for (int i = 0; i < 9; ++i) p.R[i] = res.R.val[i];
    for (int i = 0; i < 3; ++i) p.T[i] = res.T.val[i];
    prevState_.rawPositions.clear();
    prevState_.rawNormals.clear();
    prevState_.globalIds.clear();
    prevState_.R = res.R;
    prevState_.T = res.T;
    // 发号查重用：地图下标 → 编号反查表
    std::vector<int> gidByIndex(globalSet_.positions.size(), -1);
    for (const auto& kv : globalIndexById_)
        if (kv.second < gidByIndex.size()) gidByIndex[kv.second] = kv.first;
    // 261205 地图身份合并半径（config map_identity.mergeRadiusMm，缺省 10mm）
    const double mapMergeMm = fcMapMergeMmOf(cfg_.operators);
    for (auto& m : res.markers) {
        // 新点发号前查重：按位置判身份（261205 统一口径，见下；原「查重半径＋法线同向门」废止）
        if (m.globalId < 0) {
            // 261205 地图身份统一口径：只看位置（不看来源/法线）＋新点候选确认——判定逻辑在
            // fc::fcAdmitObservation（自本函数原样抽出的纯函数，行为不变；重定位 fuse 路径用它的
            // 「首见即发号」模式）。
            // 候选期：新点连续 N 次重观测位置一致才转正入图（防瞬态假点）。261103 阈值 3→2
            //（env JMW_FC_PROMOTE 可调）：白板 26 真点实测丢 3——检出枯竭期（断档段）边缘真点
            // 仅被复观测 1-2 次，门槛 3 ＝永远转不了正→无 globalId→不进 GBA 观测链→「优化后
            // 少 3 个」。降 2 后：2mm 内两次一致复现即真；假阳性兜底＝GBA chi2 剔除＋近距合并。
            const fc::FcAdmitResult adm = fc::fcAdmitObservation(
                globalSet_.positions, m.transformedPosition, m.transformedNormal, candidates_,
                mapMergeMm, fc::fcPromoteThreshold(),
                static_cast<long long>(cycleCount_.load(std::memory_order_relaxed)));
            if (adm.action == fc::FcAdmit::MergeExisting
                && adm.mapIndex < static_cast<int>(gidByIndex.size())
                && gidByIndex[adm.mapIndex] >= 0) {
                m.globalId = gidByIndex[adm.mapIndex];   // 同一个标志点：并入旧号
            } else if (adm.action == fc::FcAdmit::Mint) {
                m.globalId = nextGid_++;
                if (fcMintLogOn())
                    JMW_LOG_INFO("07-FiveChain",
                        "[FC-MINT] 路径=flow/first 新号 gid={} xyz=({:.1f},{:.1f},{:.1f}) 离最近地图点 {:.1f}mm"
                        "｜候选第 {} 次观测（首见帧 {}，发号帧 {}）",
                        m.globalId, m.transformedPosition.x, m.transformedPosition.y,
                        m.transformedPosition.z, adm.d1, adm.count, adm.firstFrame,
                        cycleCount_.load(std::memory_order_relaxed));
            } else if (adm.action == fc::FcAdmit::Candidate && adm.count == 1) {
                m.globalId = -1;   // 候选首见——prevState 记录但入图
                if (fcMintLogOn())
                    JMW_LOG_INFO("07-FiveChain",
                        "[FC-EVID] flow-新候选 f={} xyz=({:.1f},{:.1f},{:.1f}) 离最近地图点 {:.1f}mm",
                        cycleCount_.load(std::memory_order_relaxed), m.transformedPosition.x,
                        m.transformedPosition.y, m.transformedPosition.z, adm.d1);
            } else {
                m.globalId = -1;   // 候选中（未攒够次数）或拿不准（两门之间）——prevState 记录但入图
            }
        } else {
            nextGid_ = std::max(nextGid_, m.globalId + 1);
        }
        prevState_.rawPositions.push_back(m.rawPosition);
        prevState_.rawNormals.push_back(m.rawNormal);
        prevState_.globalIds.push_back(m.globalId);
        // 写库体检：非有限值不入图
        const auto& tp = m.transformedPosition;
        const auto& tn = m.transformedNormal;
        const bool finiteOk = std::isfinite(tp.x) && std::isfinite(tp.y)
            && std::isfinite(tp.z) && std::isfinite(tn(0)) && std::isfinite(tn(1))
            && std::isfinite(tn(2));
        if (!finiteOk) {
            JMW_LOG_WARN("07-FiveChain",
                "[fivechain] adoptRegistration: 写库拒绝非有限值点（gid={} 跳过入图）",
                m.globalId);
            continue;
        }
        // 地图维护：新号追加、旧号最新覆盖；候选（-1）不入图
        if (m.globalId < 0) continue;
        const auto it = globalIndexById_.find(m.globalId);
        if (it == globalIndexById_.end()) {
            globalIndexById_[m.globalId] = globalSet_.positions.size();
            globalSet_.positions.push_back(m.transformedPosition);
            globalSet_.normals.push_back(m.transformedNormal);
        } else {
            // 261103 EMA 慢融合：库＝历史累积地图（不再被最新帧整覆盖——
            // 滚动快照使绝对锚定空转；见 kMapEma 注释）
            auto& gp = globalSet_.positions[it->second];
            gp.x += kMapEma * (tp.x - gp.x);
            gp.y += kMapEma * (tp.y - gp.y);
            gp.z += kMapEma * (tp.z - gp.z);
            auto& gn = globalSet_.normals[it->second];
            gn = gn + kMapEma * (tn - gn);
            const double gnLen = cv::norm(gn);
            if (gnLen > 1e-12) gn /= gnLen;
        }
    }
    ++libVersion_;   // 库已写 → 三角索引脏
    // 候选池过期清理：超 30 帧未转正（count<2）视为瞬态误检丢弃（原有行为：池超员时清掉只被看到 1 次的）
    fc::fcExpireCandidates(candidates_);
}

// ---------------------------------------------------------------------------
// frame_fuse 兜底三助手（沙盒 L1672-1726 对齐）
// ---------------------------------------------------------------------------
std::vector<int> FcHarnessCompat::cullByView(const calib::MarkerPointSet& cur,
                                             int maxCount) const {
    std::vector<int> out;
    if (cur.empty() || globalSet_.positions.empty() || maxCount < 3) return out;
    cv::Vec3d c(0, 0, 0);
    for (const auto& q : cur.positions)
        c += cv::Vec3d(q.x, q.y, q.z);
    c /= static_cast<double>(cur.size());
    // 库点经上帧 R/T 逆变换到当前帧系；半径自适应 150+30×hold 连击（封顶 600）
    const double radius = std::min(600.0, 150.0 + 30.0 * static_cast<double>(holdStreak_));
    std::vector<std::pair<double, int>> byDist;
    byDist.reserve(globalSet_.positions.size());
    const auto& Rp = prevState_.R;
    const auto& Tp = prevState_.T;
    for (size_t i = 0; i < globalSet_.positions.size(); ++i) {
        const auto& g = globalSet_.positions[i];
        const double gx = g.x - Tp(0), gy = g.y - Tp(1), gz = g.z - Tp(2);
        const cv::Vec3d pc(Rp(0, 0) * gx + Rp(1, 0) * gy + Rp(2, 0) * gz,
                           Rp(0, 1) * gx + Rp(1, 1) * gy + Rp(2, 1) * gz,
                           Rp(0, 2) * gx + Rp(1, 2) * gy + Rp(2, 2) * gz);
        byDist.emplace_back(cv::norm(pc - c), static_cast<int>(i));
    }
    std::sort(byDist.begin(), byDist.end());
    for (const auto& kv : byDist) {
        if (static_cast<int>(out.size()) >= maxCount) break;
        if (kv.first <= radius) out.push_back(kv.second);
    }
    if (out.size() < 3) {   // 半径内不足：退取全库最近（终审兜底）
        out.clear();
        for (size_t i = 0; i < byDist.size() && static_cast<int>(out.size()) < maxCount; ++i)
            out.push_back(byDist[i].second);
    }
    std::sort(out.begin(), out.end());   // 库下标序＝确定性
    return out;
}

calib::FrameFuseCPUResult FcHarnessCompat::fuseExecute(
    const calib::MarkerPointSet& cur, const std::vector<int>& libIdx) const {
    calib::MarkerPointSet gms;   // 子集装配（契约：绝不传全库）
    gms.positions.reserve(libIdx.size());
    gms.normals.reserve(libIdx.size());
    for (int li : libIdx) {
        gms.positions.push_back(globalSet_.positions[static_cast<size_t>(li)]);
        gms.normals.push_back(globalSet_.normals[static_cast<size_t>(li)]);
    }
    return fuseOp_->Execute(cur, gms);
}

bool FcHarnessCompat::acceptFuse(const calib::FrameFuseCPUResult& r) const {
    return r.success
           && static_cast<int>(r.matchedCount) >= cfg_.runtime.fuseMinMatched
           && r.rmse < cfg_.runtime.fuseMaxRmseMm;
}

double FcHarnessCompat::checkNormalPlausibility(
    const std::vector<cv::Vec3d>& normals) const {
    if (normals.size() < 4) return 0.0;
    cv::Vec3d median(0, 0, 0);
    for (const auto& n : normals) median += n;
    const double len = std::sqrt(median.dot(median));
    if (len < 1e-12) return 1.0;   // 全互相抵消＝极端双峰
    median /= len;
    int oppose = 0;
    for (const auto& n : normals)
        if (n.dot(median) < 0.0) ++oppose;
    return static_cast<double>(oppose) / static_cast<double>(normals.size());
}

bool FcHarnessCompat::mergeNormalCompatible(const cv::Vec3d& a,
                                            const cv::Vec3d& b) const {
    const double minCos = std::cos(
        fuseParams_.triangleNormalMaxAngleDeg * CV_PI / 180.0);
    return a.dot(b) >= minCos;
}

// ============================================================================
// 261025 实时链（Phase 2 收尾）——SlotRing→五链执行器→obs/仓库/渲染
// ============================================================================
namespace {

/// tubeIdx（0=T左斜 1=V右斜 2=C深孔 3=D精细）：
/// 面片交叉 T/V/C/D 交替按帧号取模（启用管数从 N10 推断，暂用帧号取模）；
/// 精细/深孔单管恒 0（ScanChains 同源口径）
int deriveTubeIdx(const Scanner::data::EnhancedFrame& f) {
    if (f.scanMode == Scanner::ScanMode::FineScan)
        return 3;   // D 管
    if (f.scanMode == Scanner::ScanMode::DeepHoleScan)
        return 2;   // C 管
    // 面片交叉：tvKnown 显式标记 或 帧号取模
    if (f.tvKnown) return f.tvLeftSkew ? 0 : 1;
    return static_cast<int>(f.frameId % 4);   // 0=T 1=V 2=C 3=D（四管 N 路取模）
}

/// 261207 T/V 管号诊断（只记录、不改行为；JMW_FC_TVDIAG=1 开）：在后台线程里对入链帧
/// 左图裁剪区算激光线主方向角并记日志——T/V 两管的线方向近似镜像（T≈−60°、V≈+46°），
/// 是不依赖温表／时间戳／交付计数的第三个独立估计。
void logTvImageOrientation(int idx, uint64_t fid, const cv::Mat& roi) {
    const auto t0 = std::chrono::steady_clock::now();
    const scr::fc::TvImageOrientation o = scr::fc::tvLineOrientation(roi);   // 全限定：本文件的 fc:: 指向 Scanner::pipeline::fc
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();
    JMW_LOG_INFO("07-FiveChain",
                 "[T/V诊断] img idx={} fid={} theta={:.1f} coh={:.3f} npx={} ms={:.1f}",
                 idx, fid, o.thetaDeg, o.coherence, o.brightPx, ms);
}

} // namespace

// ---------------------------------------------------------------------------
// RtBridge — SlotRing（Overwrite 抓最新面孔）→ fc FrameSourceCompat 桥
// ---------------------------------------------------------------------------
struct FiveChainAdapter::RtBridge {
    static constexpr size_t kRing = 128;   // > maxInflight(56)+通道深(<16)——帧宿主安全界

    explicit RtBridge(Scanner::data::SlotRing<Scanner::data::EnhancedFrame>& r,
                      size_t dropThreshold)
        : imgWorker(&logTvImageOrientation, &scr::fc::setTvImgThreadProps),
          grab(r, dropThreshold) {}
    ~RtBridge() { imgWorker.stop(); }   // 先停诊断线程，再拆成员（261207）

    // 261207 T/V 管号诊断：后台算入链帧左图的激光线主方向角（只记录；JMW_FC_TVDIAG=1
    // 时 readFrame 提交）。忙时丢旧留新，永不占链线程。
    scr::fc::TvImageWorker imgWorker;
    std::atomic<uint32_t> tvImgDiagErr_{0};   // 该诊断提交失败的告警次数（只告警一次）

    sched::GrabLatestSource<Scanner::data::EnhancedFrame> grab;
    std::atomic<bool> stopped{false};
    uint64_t counter = 0;                       // grabLatest 读游标（本桥单读者）
    std::atomic<uint64_t> skippedTotal{0};      // 过载丢帧累计（诊断）
    std::atomic<uint64_t> servedFrames{0};      // 实际服务帧数
    // 261007 per-tube 路由诊断（readerLoop 单线程写；stopRealtime 汇总读）
    std::atomic<long> tubeFrames_[4]{0, 0, 0, 0};
    std::atomic<int> lastTube_{-1};
    // 261206 会话内暂停（链保活，config session_resume.keepChainAlive）：true＝取到帧即
    // 丢弃不入链（暂停期设备仍在出帧时），链空转等续采；pausedDropped＝暂停期丢弃帧数
    std::atomic<bool> paused{false};
    std::atomic<uint64_t> pausedDropped{0};
    // 261206 入链帧数（readFrame 决定不入弃、即入链处计数）：与收割线程「已收割帧数」相等
    // ＝链内已排空——暂停补全量推送的判据。读帧线程等帧时手里始终握着一个作业，「在飞
    // 作业数归零」在暂停期永远等不到，不能用
    std::atomic<uint64_t> taken{0};
    // 261206 观测帧号（会话内唯一——reader 线程单写；采集重启后设备帧号从头重复）
    fc::FcSessionFrameIds sessionIds;

    // 逐 fc-idx 元数据＋帧宿主（shared_ptr 保活 frameGray 浅拷贝——Overwrite 环
    // 槽位复用后老帧数据仍存活至在飞结束）
    struct Slot {
        std::atomic<int> seq{-1};               // fc idx（release 写/acquire 读）
        int tubeIdx = true;
        Scanner::data::CalibSnapshot snap;      // Matx 定长——平凡可拷
        double temperature = 0.0;
        std::shared_ptr<const Scanner::data::EnhancedFrame> keep;   // 帧宿主
    };
    std::array<Slot, kRing> ring{};

    std::shared_ptr<const Scanner::data::EnhancedFrame> cur;   // L/R 对服务缓存
    cv::Mat cropL_, cropR_;                                    // 裁剪产物宿主（在飞帧消费）

    int algoW_ = 0, algoH_ = 0;        // 算法几何（0=直通不裁剪）
    // 分眼裁剪原点。优先级：分眼 env（JMW_FC_CROPL_X/Y、JMW_FC_CROPR_X/Y）
    // ＞双眼统一（JMW_FC_CROP_X/Y）＞本默认。
    // 261030 默认＝ConicCropSolve 实证值（conic 有效性为目标——激光目标解出的
    // L=(180,119)R=(180,68) 线上 conic 反归零＝目标脱节）：yL=yR=102 时 conic
    // 2→10、激光 2535→9058（3 帧累计）；x 用居中推定 (2048-1688)/2=180。
    // env -1 回居中；换机/重标定后须重解（JMW_FC_CONICROP 转储重扫）
    int cropXL_ = -1, cropYL_ = 102, cropXR_ = -1, cropYR_ = 102;
    std::atomic<uint64_t> cropFrames_{0};   // 裁剪帧计数（诊断）

    scr::FrameSourceCompat src;

    /// 诊断帧转储（env JMW_FC_DUMPFRAMES=N——前 N 帧 L/R 原图落盘
    /// diagnostics/fc_frames/，裁剪前 2048×1536——离线原点求解器原料）
    int dumpMax_ = 0;
    int dumpCount_ = 0;
    // 261205 抽样转储：每 dumpStride_ 帧存 1 张（config fc_dump.json "stride"，缺省 1＝逐帧）——
    // 整趟覆盖（误匹配归因需高亮度时段的帧），单张 PNG 编码开销摊薄
    int dumpStride_ = 1;
    int dumpSeen_ = 0;
    bool useSnapshotCalib_ = true;     // false＝名义温档口径（快照注入关闭）

    void maybeDump() {
        if (dumpCount_ >= dumpMax_ || !cur) return;
        if (dumpStride_ > 1 && (dumpSeen_++ % dumpStride_) != 0) return;
        try {
            namespace fsd = std::filesystem;
            const fsd::path dir = "diagnostics/fc_frames";
            fsd::create_directories(dir);
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%06d", dumpCount_);
            cv::imwrite((dir / ("L_" + std::string(buf) + ".png")).string(), cur->grayL);
            cv::imwrite((dir / ("R_" + std::string(buf) + ".png")).string(), cur->grayR);
            ++dumpCount_;
        } catch (...) { /* 诊断件失败静默 */ }
    }

    /// 算法几何在原图上的裁剪区——与 cropToAlgo 同一判定：
    /// 裁剪关闭／尺寸已符／采集小于算法几何 ＝ 不裁剪，返回整幅。
    /// ⚠ 直通帧不能再套分眼偏移（261208 真机回归）：相机 ROI 设成算法几何 1688×1400 时帧原样
    /// 入链，诊断取区若仍加缺省纵向偏移 102 → 矩形越界 → cv::Exception 落在链线程无人接 → 进程中止。
    cv::Rect algoRoi(const cv::Mat& src, bool left) const {
        if (algoW_ <= 0 || algoH_ <= 0
            || (src.cols == algoW_ && src.rows == algoH_)
            || src.cols < algoW_ || src.rows < algoH_) {
            return cv::Rect(0, 0, src.cols, src.rows);
        }
        int x0 = (src.cols - algoW_) / 2, y0 = (src.rows - algoH_) / 2;
        const int fx = left ? cropXL_ : cropXR_;
        const int fy = left ? cropYL_ : cropYR_;
        if (fx >= 0) x0 = fx;
        if (fy >= 0) y0 = fy;
        return cv::Rect(x0, y0, algoW_, algoH_);
    }

    /// 居中裁剪到算法几何（与标定表几何一致——K/P/Q/激光表全 1688×1400）。
    /// 尺寸已符/裁剪关闭＝直通（浅拷）；不符＝居中 ROI 深拷（子矩阵连续性保算子安全）
    void cropToAlgo(const cv::Mat& src, cv::Mat& dst, bool left) {
        if (algoW_ <= 0 || algoH_ <= 0
            || (src.cols == algoW_ && src.rows == algoH_)) {
            dst = src;
            return;
        }
        if (src.cols < algoW_ || src.rows < algoH_) {
            dst = cv::Mat();       // 采集小于算法几何＝配置错——交上层零帧告警
            return;
        }
        dst = src(algoRoi(src, left)).clone();
    }

    void wire() {
        src.cycles.fs = &src;
        if (const char* e = getenv("JMW_FC_DUMPFRAMES")) dumpMax_ = atoi(e);
        // 261031 config 转储开关（config/fc_dump.json {"count":N}——env 易丢；
        // 0/缺文件=关。N 帧 L/R 原图落 diagnostics/fc_frames/，硬件一致性
        // 验证/离线分析素材口）
        if (dumpMax_ == 0) {
            namespace fsd2 = std::filesystem;
            std::error_code dec;
            const fsd2::path p = fsd2::path("config") / "fc_dump.json";
            if (fsd2::exists(p, dec)) {
                try {
                    std::ifstream f(p);
                    nlohmann::json j;
                    f >> j;
                    dumpMax_ = j.value("count", 0);
                    dumpStride_ = std::max(1, j.value("stride", 1));
                    if (dumpMax_ > 0)
                        JMW_LOG_WARN("07-FiveChain",
                            "[FiveChainAdapter] 帧转储开启: {} 帧（每 {} 帧存 1 张）→ diagnostics/fc_frames",
                            dumpMax_, dumpStride_);
                } catch (...) { /* 开关件失败静默 */ }
            }
        }
        src.cycleAt = [this](size_t i) -> scr::FrameCycleInfo {
            scr::FrameCycleInfo ci;
            ci.laserIdx = static_cast<int>(i);   // 桥语义：laserIdx 槽位复用透传 fc idx
            const Slot& s = ring[i % kRing];
            if (s.seq.load(std::memory_order_acquire) == static_cast<int>(i))
                ci.tubeIdx = s.tubeIdx;          // chain1/1b 读取时已填（通道序保证）
            return ci;
        };
        src.readFrame = [this](int idx, bool left, cv::Mat& out, std::string& err) -> bool {
            if (left) {
                std::shared_ptr<const Scanner::data::EnhancedFrame> f;
                size_t skippedLast = 0;   // 本次取帧链跳过的帧数（261207 诊断 served 行）
                for (;;) {
                    if (stopped.load(std::memory_order_acquire)) {
                        err = "rt bridge stopped";
                        return false;            // 墓碑：排水终止
                    }
                    size_t skippedNow = 0;
                    f = grab.grabLatest(counter, skippedNow);
                    if (f) {
                        skippedTotal.fetch_add(skippedNow, std::memory_order_relaxed);
                        skippedLast = skippedNow;
                        // 261206 暂停（链保活）：取到的帧丢弃不入链——续采之前的帧一律不要
                        if (paused.load(std::memory_order_acquire)) {
                            f.reset();
                            pausedDropped.fetch_add(1, std::memory_order_relaxed);
                        } else {
                            taken.fetch_add(1, std::memory_order_relaxed);
                            break;
                        }
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                }
                cur = std::move(f);
                maybeDump();   // 诊断：裁剪前原图转储（env JMW_FC_DUMPFRAMES）
                // 元数据＋帧宿主落槽（release 序——cycleAt/chain 消费方 acquire）
                Slot& s = ring[static_cast<size_t>(idx) % kRing];
                s.keep = cur;
                s.tubeIdx = deriveTubeIdx(*cur);
                // 261206 T/V 管号诊断（只记录、不改行为；JMW_FC_TVDIAG=1 开）：每个入链帧的
                // fc 帧序号／左相机帧号／原始管号——与 ch2 的匹配诊断行按 idx 对齐。
                // 261207 补：sk＝本次取帧链跳过的帧数、nsk＝累计（链过载丢帧的逐帧口径）
                static const bool tvDiag = [] {
                    const char* e = getenv("JMW_FC_TVDIAG");
                    return e != nullptr && e[0] == '1';
                }();
                if (tvDiag)
                    JMW_LOG_INFO("07-FiveChain", "[T/V诊断] served idx={} fid={} raw={} sk={} nsk={}",
                                 idx, cur->frameId, s.tubeIdx, skippedLast,
                                 skippedTotal.load(std::memory_order_relaxed));
                // 261007 per-tube 路由诊断：帧计数＋管切换实时日志
                {
                    const int ti = (s.tubeIdx >= 0 && s.tubeIdx < 4) ? s.tubeIdx : 0;
                    tubeFrames_[static_cast<size_t>(ti)]
                        .fetch_add(1, std::memory_order_relaxed);
                    if (ti != lastTube_.exchange(ti, std::memory_order_relaxed)) {
                        JMW_LOG_INFO("07-FiveChain",
                            "[RtBridge] 激光管切换→tube{}（{}帧累计 t0/t1/t2/t3={}/{}/{}/{}）",
                            ti, servedFrames.load(),
                            tubeFrames_[0].load(), tubeFrames_[1].load(),
                            tubeFrames_[2].load(), tubeFrames_[3].load());
                    }
                }
                s.snap = cur->snapshot;
                s.temperature = cur->temperature;
                s.seq.store(idx, std::memory_order_release);
                servedFrames.fetch_add(1, std::memory_order_relaxed);
                // 居中裁剪到算法几何（标定表 1688×1400——采集 2048×1536 差异收口）
                cropToAlgo(cur->grayL, cropL_, /*left=*/true);
                cropToAlgo(cur->grayR, cropR_, /*left=*/false);
                if (cropL_.empty() || cropR_.empty()) {
                    err = "rt bridge: 采集尺寸小于算法几何 ("
                          + std::to_string(cur->grayL.cols) + "x"
                          + std::to_string(cur->grayL.rows) + " < "
                          + std::to_string(algoW_) + "x" + std::to_string(algoH_) + ")";
                    return false;
                }
                if (!(cropL_.data == cur->grayL.data))
                    cropFrames_.fetch_add(1, std::memory_order_relaxed);
                // 261207 T/V 管号诊断：左图裁剪区交后台线程算激光线主方向角（第三个独立
                // 估计；只记录）。零拷贝——只传视图＋帧宿主；后台忙则丢旧留新，绝不拖链线程。
                // 诊断件不得影响产线：任何异常只告警一次，后续静默放弃（261208 真机回归——此处
                // 曾因裁剪区越界抛 cv::Exception 把进程带崩）
                if (tvDiag && !cropL_.empty() && cur->grayL.type() == CV_8UC1) {
                    try {
                        imgWorker.push(idx, cur->frameId, cur,
                                       cur->grayL(algoRoi(cur->grayL, /*left=*/true)));
                    } catch (const std::exception& e) {
                        if (tvImgDiagErr_.fetch_add(1, std::memory_order_relaxed) == 0)
                            JMW_LOG_WARN("07-FiveChain",
                                         "[T/V诊断] 图像方向角诊断提交失败，该诊断停用（仅告警一次）: {}",
                                         e.what());
                    } catch (...) {
                        if (tvImgDiagErr_.fetch_add(1, std::memory_order_relaxed) == 0)
                            JMW_LOG_WARN("07-FiveChain",
                                         "[T/V诊断] 图像方向角诊断提交失败，该诊断停用（仅告警一次）");
                    }
                }
            }
            if (!cur) { err = "rt bridge: R before L"; return false; }
            out = left ? cropL_ : cropR_;      // 裁剪后视图（宿主＝桥成员，在飞安全）
            return true;
        };
    }
};

// ---------------------------------------------------------------------------
// attachCalib — 标定注入（ScanPipeline configure 期）
// ---------------------------------------------------------------------------
void FiveChainAdapter::attachCalib(const cv::Mat& K1, const cv::Mat& D1,
                                   const cv::Mat& K2, const cv::Mat& D2,
                                   int imageWidth, int imageHeight,
                                   std::shared_ptr<const calib::LaserPlaneMapTempTable> laserTable,
                                   std::shared_ptr<const calib::LaserPlaneMapTempTable> laserTable2) {
    rtK1_ = K1.clone(); rtD1_ = D1.clone();
    rtK2_ = K2.clone(); rtD2_ = D2.clone();
    rtW_ = imageWidth; rtH_ = imageHeight;
    rtLaserTable_ = std::move(laserTable);
    rtLaserTable2_ = std::move(laserTable2);   // 261007 交叉扫描 V 管（空=单表回退）
}

void FiveChainAdapter::setTubeTable(int tubeIdx,
                                     std::shared_ptr<const calib::LaserPlaneMapTempTable> table) {
    // 存到成员，startRealtime 时转入 harness 对应表位
    switch (tubeIdx) {
        case 2: rtLaserTableC_ = std::move(table); break;
        case 3: rtLaserTableD_ = std::move(table); break;
        default: break;
    }
}

// ---------------------------------------------------------------------------
// loadTestData — 测试数据回放模式（<帧目录>——raw 优先/PNG 回退）
// 失败返回 fail（startRealtime 中止——拒绝静默回退在线数据）
// ---------------------------------------------------------------------------
Scanner::Result FiveChainAdapter::loadTestData(const std::string& dir) {
    namespace fsd = std::filesystem;
    std::vector<cv::Mat> framesL, framesR;
    std::vector<int> ids;
    const fsd::path base(dir);

    // ── 261029 优先读 raw 二进制（与离线回放完全一致——消除 PNG 解码差异）──
    const fsd::path metaPath = base / "meta.json";
    std::error_code ecRaw;
    if (fsd::exists(metaPath, ecRaw)) {
        std::ifstream mf(metaPath);
        if (mf) {
            nlohmann::json meta; mf >> meta;
            const int rw = meta.at("width").get<int>();
            const int rh = meta.at("height").get<int>();
            for (int id : meta.at("frames").get<std::vector<int>>()) ids.push_back(id);
            std::sort(ids.begin(), ids.end());
            if (!ids.empty() && rw > 0 && rh > 0) {
                const size_t fb = static_cast<size_t>(rw) * rh;
                const size_t total = fb * ids.size();
                // 限制 50 帧（内存）
                // 261031 帧上限改 env 可调（JMW_FC_TESTN，默认 399 全量——原硬编码 50）
    {
        int maxN = 399;
        if (const char* e = getenv("JMW_FC_TESTN")) maxN = atoi(e);
        if (maxN > 0 && ids.size() > static_cast<size_t>(maxN))
            ids.resize(static_cast<size_t>(maxN));
    }
                std::vector<unsigned char> bufL, bufR;
                {
                    std::ifstream fl(base / "left.bin", std::ios::binary);
                    std::ifstream fr(base / "right.bin", std::ios::binary);
                    if (fl && fr) {
                        bufL.resize(fb * ids.size());
                        bufR.resize(fb * ids.size());
                        fl.read(reinterpret_cast<char*>(bufL.data()), bufL.size());
                        fr.read(reinterpret_cast<char*>(bufR.data()), bufR.size());
                    }
                }
                if (!bufL.empty()) {
                    for (size_t i = 0; i < ids.size(); ++i) {
                        framesL.push_back(cv::Mat(rh, rw, CV_8UC1,
                            bufL.data() + i * fb).clone());
                        framesR.push_back(cv::Mat(rh, rw, CV_8UC1,
                            bufR.data() + i * fb).clone());
                    }
                    JMW_LOG_WARN("07-FiveChain",
                        "[FiveChainAdapter] 测试数据 raw 二进制模式: {} 帧 × {}×{}（离线一致口径）",
                        ids.size(), rw, rh);
                }
            }
        }
    }

    // PNG 回退（raw 不可用时）
    if (framesL.empty()) {
        const bool sameDirFmt = fsd::exists(base / "L_000000.png");
        for (int i = 0;; ++i) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%06d", i);
            fsd::path pl, pr;
            if (sameDirFmt) {
                pl = base / ("L_" + std::string(buf) + ".png");
                pr = base / ("R_" + std::string(buf) + ".png");
            } else {
                pl = base / "left" / (std::string(buf) + ".png");
                pr = base / "right" / (std::string(buf) + ".png");
            }
            std::error_code ec;
            if (!fsd::exists(pl, ec) || !fsd::exists(pr, ec)) break;
            cv::Mat l = cv::imread(pl.string(), cv::IMREAD_GRAYSCALE);
            cv::Mat r = cv::imread(pr.string(), cv::IMREAD_GRAYSCALE);
            if (l.empty() || r.empty()) break;
            framesL.push_back(std::move(l));
            framesR.push_back(std::move(r));
            ids.push_back(i);
            if (static_cast<int>(framesL.size()) >= 50) break;
        }
    }
    const int n = static_cast<int>(framesL.size());
    if (n == 0) {
        JMW_LOG_ERROR("07-FiveChain", "[FiveChainAdapter] 测试数据加载失败: {}", dir);
        return Scanner::Result::fail("测试数据加载失败（0 帧）: " + dir);
    }
    JMW_LOG_INFO("07-FiveChain",
        "[FiveChainAdapter] 测试数据回放: {} 帧 × {}×{}（{}）",
        n, framesL[0].cols, framesL[0].rows, dir);

    // （名义标定装载已前移至 startRealtime ①b ensureStereoNominalFromConfig——
    // 须先于 harness calib_/undistG 装配生效，此处不再重复加载）

    // 覆写桥的 readFrame——从内存数组直读，尺寸已符＝裁剪直通
    // 261029 像素校验（首帧 sum+首 4 像素值——与离线对拍定位差异）
    if (n > 0) {
        cv::Scalar sL = cv::sum(framesL[0]);
        cv::Scalar sR = cv::sum(framesR[0]);
        const uchar* pL = framesL[0].ptr<uchar>();
        const uchar* pR = framesR[0].ptr<uchar>();
        JMW_LOG_WARN("07-FiveChain",
            "[FC-PIXEL] L: sum={:.0f} [0]={} [1]={} [2]={} [3]={} {}×{} continuous={}",
            sL[0], (int)pL[0], (int)pL[1], (int)pL[2], (int)pL[3],
            framesL[0].cols, framesL[0].rows, framesL[0].isContinuous());
        JMW_LOG_WARN("07-FiveChain",
            "[FC-PIXEL] R: sum={:.0f} [0]={} [1]={} [2]={} [3]={}",
            sR[0], (int)pR[0], (int)pR[1], (int)pR[2], (int)pR[3]);
    }
    bridge_->algoW_ = framesL[0].cols;
    bridge_->algoH_ = framesL[0].rows;
    // 261029 单遍播放（游标 0..n-1 顺序；播完＝帧源尽——执行器自然收尾）。
    // 不循环：循环回放同一组帧多遍累积，配准链 R/T 每遍演化＋末帧→首帧跳变
    // 破坏光流，同一物理标志点带偏移重复入融合云→体素边界分裂成两两靠近的
    // 副本（真机会话帧不重复，无此形态）。重跑＝重新点模式键 arm（全新会话）
    auto cur = std::make_shared<int>(0);
    bridge_->src.readFrame = [this, framesL, framesR, n, cur](int idx, bool left,
                                                              cv::Mat& out,
                                                              std::string& e) -> bool {
        if (left) {
            // 261029 帧门（app 注入 isCapturing——与在线帧流同语义：模式键只
            // arm，M 键启停控制回放；门未开＝读帧阻塞等待（在线桥等环帧同
            // 款），停机令即退。门关再开＝本遍续播（同在线 M 暂停/续采语义）
            if (cfg_.testFrameGate) {
                while (!cfg_.testFrameGate()) {
                    if (bridge_->stopped.load(std::memory_order_acquire)) {
                        e = "test replay stopped (gate closed)";
                        return false;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
            }
            if (*cur >= n) {
                JMW_LOG_WARN("07-FiveChain",
                    "[FiveChainAdapter] 测试回放单遍完成（{} 帧）——帧源已尽；"
                    "重跑＝重新点模式键 arm（全新会话）", n);
                return false;   // 帧源尽：执行器排水收尾（离线回放同款终态）
            }
            ++(*cur);
        }
        const int fi = *cur - 1;
        if (fi < 0) return false;                    // 防御：右先于左（不发生）
        out = (left ? framesL : framesR)[static_cast<size_t>(fi)];
        return true;
    };
    // 元数据：frameId=序号，tvKnown 交替（模拟 T/V 管）
    bridge_->src.cycleAt = [this, n](size_t i) {
        scr::FrameCycleInfo ci;
        ci.laserIdx = static_cast<int>(i % static_cast<size_t>(n));
        ci.tubeIdx = (i % 2) == 1;
        return ci;
    };
    // 快照注入关闭（测试数据用名义标定）
    bridge_->useSnapshotCalib_ = false;
    // 测试模式强制融合（跳过配准门控——验证激光链用）
    if (harness_) {
        harness_->cfg_.runtime.fuseOnHold = true;
        // 直打 stderr 确认生效
        fprintf(stderr, "[FC-TEST] fuseOnHold=%d (forced)\n",
                static_cast<int>(harness_->cfg_.runtime.fuseOnHold));
    }
    // onFrameMeta：填 frameId，metaValid=false
    if (harness_) {
        harness_->onFrameMeta = [this, n](int idx, scr::CycleProductsCompat& p) {
            p.metaFrameId = static_cast<uint64_t>(idx % n);
            p.metaValid = false;
        };
    }
    return Scanner::Result::ok("测试数据回放 " + std::to_string(n) + " 帧");
}

// ---------------------------------------------------------------------------
// startRealtime — 桥＋harness 装配（激光链算子/温表/配准算子）＋执行器＋收割线程
// ---------------------------------------------------------------------------
void FiveChainAdapter::attachStereoNominal(const cv::Mat& R1, const cv::Mat& R2,
                                           const cv::Mat& P1, const cv::Mat& P2,
                                           const cv::Mat& Q, const cv::Mat& K1c,
                                           const cv::Mat& K2c, const cv::Mat& D1,
                                           const cv::Mat& D2, const cv::Mat& Rext,
                                           const cv::Mat& Tcomp) {
    snR1_ = R1.clone(); snR2_ = R2.clone(); snP1_ = P1.clone(); snP2_ = P2.clone();
    snQ_ = Q.clone(); snK1c_ = K1c.clone(); snK2c_ = K2c.clone();
    snD1_ = D1.clone(); snD2_ = D2.clone();
    snRext_ = Rext.clone(); snTcomp_ = Tcomp.clone();
    hasStereoNominal_ = true;
}

// ---------------------------------------------------------------------------
// ensureStereoNominalFromConfig — config/camera_calib.json 就近 22.5℃ 温档
// → attachStereoNominal。测试数据模式前置件（快照注入关闭后名义标定为唯一
// 标定源）；任何失败返回 false（调用方 fail-fast）
// ---------------------------------------------------------------------------
bool FiveChainAdapter::ensureStereoNominalFromConfig() {
    namespace fsd = std::filesystem;
    const fsd::path calibPath = fsd::path("config") / "camera_calib.json";
    std::error_code cec;
    if (!fsd::exists(calibPath, cec)) {
        JMW_LOG_ERROR("07-FiveChain",
            "[FiveChainAdapter] 名义标定缺失: {}", calibPath.string());
        return false;
    }
    try {
        std::ifstream cf(calibPath.string());
        nlohmann::json j;
        cf >> j;
        const auto& table = j.at("stereoRectifyTempTable").at("table");
        const nlohmann::json* tier = nullptr;
        double bestT = 0;
        for (const auto& t : table) {
            if (!t.contains("temperature")) continue;
            const double tv = t.at("temperature").get<double>();
            if (tier == nullptr
                || std::abs(tv - 22.5) < std::abs(bestT - 22.5) - 1e-12) {
                tier = &t; bestT = tv;
            }
        }
        if (tier == nullptr) {
            JMW_LOG_ERROR("07-FiveChain",
                "[FiveChainAdapter] 名义标定无温档（stereoRectifyTempTable.table 空）");
            return false;
        }
        auto tierM = [tier](const char* field, int r, int c) {
            cv::Mat m(r, c, CV_64F);
            const auto& arr = tier->at(field);
            for (int i = 0; i < r; ++i)
                for (int k = 0; k < c; ++k)
                    m.at<double>(i, k) = arr.at(i).at(k).get<double>();
            return m;
        };
        auto mj3 = [&j](const char* section, const char* side,
                        const char* field, int r, int c) {
            cv::Mat m(r, c, CV_64F);
            const auto& arr = j.at(section).at(side).at(field);
            for (int i = 0; i < r; ++i)
                for (int k = 0; k < c; ++k)
                    m.at<double>(i, k) = arr.at(i).at(k).get<double>();
            return m;
        };
        auto mj2 = [&j](const char* section, const char* field, int r, int c) {
            cv::Mat m(r, c, CV_64F);
            const auto& arr = j.at(section).at(field);
            for (int i = 0; i < r; ++i)
                for (int k = 0; k < c; ++k)
                    m.at<double>(i, k) = arr.at(i).at(k).get<double>();
            return m;
        };
        attachStereoNominal(
            tierM("R1", 3, 3), tierM("R2", 3, 3),
            tierM("P1", 3, 4), tierM("P2", 3, 4), tierM("Q", 4, 4),
            tierM("compensatedCameraMatrixL", 3, 3),
            tierM("compensatedCameraMatrixR", 3, 3),
            mj3("intrinsic", "left", "dist_coeffs", 1, 5),
            mj3("intrinsic", "right", "dist_coeffs", 1, 5),
            mj2("extrinsic", "R", 3, 3), mj2("extrinsic", "T", 3, 1));
        JMW_LOG_WARN("07-FiveChain",
            "[FiveChainAdapter] 名义标定直接加载: tier={:.1f}℃ "
            "K1c.fx={:.1f}（确定性保证）",
            bestT, tierM("compensatedCameraMatrixL", 3, 3).at<double>(0, 0));
        return true;
    } catch (const std::exception& e) {
        JMW_LOG_ERROR("07-FiveChain",
            "[FiveChainAdapter] 名义标定加载异常: {}", e.what());
        return false;
    }
}

Scanner::Result FiveChainAdapter::startRealtime(
    Scanner::data::SlotRing<Scanner::data::EnhancedFrame>& ring, size_t dropThreshold) {
    if (rtActive_.load()) return Scanner::Result::fail("五链实时链已在运行");
    if (rtK1_.empty() || rtK2_.empty())
        return Scanner::Result::fail("五链实时链: 标定未注入（先 attachCalib）");
    if (!rtLaserTable_) {
        // 【261120·用户口径】缺激光温表（CMTT sidecar 未部署＋档表无 mapData）
        // 不再拦会话——默认 22.5℃ 名义温继续（下方双空保底同步 25.0→22.5）；
        // 激光段逐帧检表跳过（fc_executor 注入点守卫），标志点链不受影响。
        // 恢复激光全链＝部署 config/curve_map_temp_table.bin（CMTT 标定产物）
        JMW_LOG_WARN("07-FiveChain",
            "[FiveChainAdapter] 激光温表为空——默认 22.5℃ 名义温继续"
            "（激光匹配段逐帧跳过；部署 CMTT sidecar 恢复全链）");
    }
    // 261205 启停互斥：等上一次 stopRealtime（可能在另一线程）停完再起——防新会话
    // 起在旧会话停机途中（旧 harness/执行器仍在拆）
    std::lock_guard<std::mutex> startLock(stopMtx_);
    if (rtActive_.exchange(true)) return Scanner::Result::fail("五链实时链并发启动");

    try {
        // ① 桥（算法几何：默认标定表几何 1688×1400；env JMW_FC_W/H 覆盖，0=直通；
        //    原点默认居中推定，JMW_FC_CROP_X/Y 定点——离线求解器 JMW_FC_SOLVE 定标）
        bridge_ = std::make_unique<RtBridge>(ring, dropThreshold);
        // 261206 会话内续采状态复位（新会话；harness 为新建，其续采状态自带缺省）
        collectorIdle_.store(true, std::memory_order_release);
        collectorProcessed_.store(0, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(liveDeletedMtx_);
            liveDeleted_.reset();
            liveDeletedPositions_.clear();
            liveDeletedBeforeCount_ = 0;
            liveDeletedDirty_ = false;
            ++liveDeletedGen_;
            sealedEdits_ = LaserEditLedger{};
        }
        {
            int aw = cfg_.algoWidth, ah = cfg_.algoHeight;
            if (const char* e = getenv("JMW_FC_W")) aw = atoi(e);
            if (const char* e = getenv("JMW_FC_H")) ah = atoi(e);
            bridge_->algoW_ = aw;
            bridge_->algoH_ = ah;
            if (const char* e = getenv("JMW_FC_CROP_X")) { bridge_->cropXL_ = atoi(e); bridge_->cropXR_ = atoi(e); }
            if (const char* e = getenv("JMW_FC_CROP_Y")) { bridge_->cropYL_ = atoi(e); bridge_->cropYR_ = atoi(e); }
            if (const char* e = getenv("JMW_FC_CROPL_X")) bridge_->cropXL_ = atoi(e);
            if (const char* e = getenv("JMW_FC_CROPL_Y")) bridge_->cropYL_ = atoi(e);
            if (const char* e = getenv("JMW_FC_CROPR_X")) bridge_->cropXR_ = atoi(e);
            if (const char* e = getenv("JMW_FC_CROPR_Y")) bridge_->cropYR_ = atoi(e);
        }
        bridge_->wire();

        // ①b 测试数据回放解析（261029：config/fc_testdata.json 为正源，env
        // JMW_FC_TESTDATA 优先覆盖）——先于 ②③：测试模式需名义标定先行注入
        // （harness calib_/undistG 构造依赖 hasStereoNominal_）；帧源覆写在 ⑤b
        bool testMode = false;
        std::string tdDir, tdSrc;
        if (const char* e = getenv("JMW_FC_TESTDATA")) {
            tdDir = e;
            tdSrc = "env JMW_FC_TESTDATA";
        } else {
            namespace fsd = std::filesystem;
            std::error_code tec;
            const fsd::path tdCfgPath = fsd::path("config") / "fc_testdata.json";
            if (fsd::exists(tdCfgPath, tec)) {
                try {
                    std::ifstream tf(tdCfgPath.string());
                    nlohmann::json tj;
                    tf >> tj;
                    if (tj.value("enabled", false)) {
                        tdDir = tj.value("dir", std::string());
                        tdSrc = tdCfgPath.string();
                    }
                } catch (const std::exception& e) {
                    throw std::runtime_error(
                        std::string("fc_testdata.json 解析失败: ") + e.what());
                }
            }
        }
        if (!tdDir.empty()) {
            testMode = true;
            if (!hasStereoNominal_ && !ensureStereoNominalFromConfig())
                throw std::runtime_error(
                    "测试数据模式需名义温档标定（config/camera_calib.json）"
                    "——加载失败，拒绝静默回退在线数据");
            JMW_LOG_WARN("07-FiveChain",
                "[FiveChainAdapter] 测试数据回放模式（源={}）: {}", tdSrc, tdDir);
        } else if (!tdSrc.empty()) {
            throw std::runtime_error(
                "fc_testdata.json enabled=true 但 dir 为空——拒绝静默回退在线数据");
        }

        // ② harness（算子宿主）——产线口径装配
        harness_ = new FcHarnessCompat(*this, bridge_->src);
        harness_->cfg_.fivechain = cfg_;
        harness_->cfg.fivechain = cfg_;                    // 双名兼容
        if (opJson_ != nullptr)
            harness_->cfg_.operators = *opJson_;           // 算子参数源全链应用（v3/flow/fuse/标志点链）
        // 261206 定位断档的恢复与补帧配置（config tracking_recovery；缺省全关＝行为逐位不变）。
        // 执行器（fuseLoop）稍后自同一份 cfg_.operators 读；这里先读出来打印生效值
        harness_->recovery_ = fc::fcTrackingRecoveryOf(harness_->cfg_.operators);
        recoveryStats_ = RecoveryStats{};         // 每会话重新计
        {
            const auto& rc = harness_->recovery_;
            JMW_LOG_WARN("07-FiveChain",
                "[FC-RECOVERY] 断档恢复配置（config tracking_recovery）：急切重定位={}｜断档补帧={}（上限 {} 帧；"
                "运动门：两端旋转 <{}° 且平移 <{}mm 才补，0＝不限）｜"
                "激光重放原料={}｜重定位失败落盘={} 份",
                rc.relockEveryFrame ? "开" : "关", rc.gapFill ? "开" : "关", rc.gapFillMaxFrames,
                rc.gapFillMaxRotDeg, rc.gapFillMaxTransMm,
                rc.laserReplay ? "开" : "关", rc.fuseFailDump);
        }
        // 261102 补接线：operators.ccl → RLE 路径 CCL 门限（FcHarnessCompat
        // 原硬编码 800 且从不读配置——在线标志点组件 ~400-600px 被全滤成 0
        // 的根因）；缺省/无节点保持 800 沙盒对拍口径
        if (opJson_ != nullptr && opJson_->contains("ccl")) {
            try {
                const auto& cc = (*opJson_)["ccl"];
                harness_->cclMinArea_ = cc.value("minArea", harness_->cclMinArea_);
                harness_->cclMaxArea_ = cc.value("maxArea", harness_->cclMaxArea_);
                harness_->cclTopX_    = cc.value("topXCount", harness_->cclTopX_);
                harness_->cclRoiPreFilter_ = cc.value("roiPreFilter", harness_->cclRoiPreFilter_);
                harness_->cclRoiMinExtent_ = std::max(1, cc.value("roiMinExtentPx", harness_->cclRoiMinExtent_));
                harness_->cclRoiMaxExtent_ = std::max(harness_->cclRoiMinExtent_, cc.value("roiMaxExtentPx", harness_->cclRoiMaxExtent_));
                harness_->cclRoiMaxAspect_ = std::max(1.0, cc.value("roiMaxAspect", harness_->cclRoiMaxAspect_));
                JMW_LOG_WARN("07-FiveChain",
                    "[FiveChainAdapter] ccl 门限接线: minArea={} maxArea={} topX={} "
                    "roiPreFilter={}([{}..{}]px aspect<={:.1f})",
                    harness_->cclMinArea_, harness_->cclMaxArea_, harness_->cclTopX_,
                    harness_->cclRoiPreFilter_ ? "开" : "关",
                    harness_->cclRoiMinExtent_, harness_->cclRoiMaxExtent_,
                    harness_->cclRoiMaxAspect_);
            } catch (const std::exception& e) {
                JMW_LOG_WARN("07-FiveChain",
                    "[FiveChainAdapter] ccl 参数解析失败（沿用默认 800）: {}", e.what());
            }
        }
        if (getenv("JMW_FC_FUSE_ON_HOLD") != nullptr)
            harness_->cfg_.runtime.fuseOnHold = true;   // 诊断：hold 帧强制融合（无标志点验激光链）
        // 【261115 修复·标定注入空守卫】注入源（attachCalib/ScanPipeline）有效才
        // 覆盖；空则保持既有值（rig/测试装配期注入的表、K/D、图像宽高、名义温
        // 不再被清空）。原实现无条件覆盖：CMTT 未部署或离线对拍（rtLaserTable_
        // 空、rtW_=0）时，激光表被清空＋图像宽高归零＋名义温顶成 25.0 → 两链
        // 齐崩（回放 det=9→1、匹配 1123 万→53 万；真机无 CMTT 部署同源）。
        if (rtLaserTable_) {
            harness_->cfg_.runtime.nominalTemperature = rtLaserTable_->referenceTemperature;
            harness_->tableOdd_ = rtLaserTable_;               // T 管（左斜）表
            // 261007 交叉扫描：tableEven_ 独立装 V 管（右斜）表——缺第二表时回退单表
            harness_->tableEven_ = rtLaserTable2_ ? rtLaserTable2_ : rtLaserTable_;
            harness_->tableC_ = rtLaserTableC_ ? rtLaserTableC_ : rtLaserTable_;   // C 深孔（缺→回退）
            harness_->tableD_ = rtLaserTableD_ ? rtLaserTableD_ : rtLaserTable_;   // D 精细（缺→回退）
        } else if (!harness_->tableOdd_) {
            // 双空（无注入且装配期也没表）保底【261120·用户口径】25.0→22.5——
            // 与 fcLaserTableTemp_ 固定 22.5/CMTT tempBase 22.5 同口径
            harness_->cfg_.runtime.nominalTemperature = 22.5;
        }
        if (!rtK1_.empty()) {
            harness_->K1_ = rtK1_; harness_->D1_ = rtD1_;
            harness_->K2_ = rtK2_; harness_->D2_ = rtD2_;
        }
        // 标定几何口径：K/P/Q/激光表全 1688×1400——undistCpu 边界检查等用算法
        // 几何（非采集几何；采集 2048×1536 已在桥居中裁剪）
        const int injW = bridge_ ? bridge_->algoW_ : 0;
        const int injH = bridge_ ? bridge_->algoH_ : 0;
        if (injW > 0 && injH > 0) {
            harness_->imageWidth_ = injW;
            harness_->imageHeight_ = injH;
        } else if (rtW_ > 0 && rtH_ > 0
                   && harness_->imageWidth_ <= 0) {   // 注入缺位才用 rt 几何
            harness_->imageWidth_ = rtW_;
            harness_->imageHeight_ = rtH_;
        }
        harness_->sepLaserL_ = sepL_.get();
        harness_->sepLaserR_ = sepR_.get();
        harness_->voxelFuseOp_ = fuse_.get();
    harness_->tsdfOp_ = tsdf_.get();          // 261221 数据 TSDF（空＝首点模式）；每次启动重接
        if (hasStereoNominal_) {
            // 261027 名义温档标定（config/camera_calib.json——与产表/离线验证
            // 同源）：harness 构造期标定注入（快照缺失帧的兜底基线）
            harness_->calib_.R1 = snR1_;  harness_->calib_.R2 = snR2_;
            harness_->calib_.P1 = snP1_;  harness_->calib_.P2 = snP2_;
            harness_->calib_.Q = snQ_;
            harness_->calib_.K1c = snK1c_; harness_->calib_.K2c = snK2c_;
            harness_->calib_.D1 = snD1_;  harness_->calib_.D2 = snD2_;
            harness_->calib_.Rext = snRext_; harness_->calib_.Tcomp = snTcomp_;
            // 261109 用户指令：逐帧温补快照注入默认开（实测温度查表→流水线重建；
            // readerLoop 已接线 onFrameMeta——此前该钩子从未被调用，metaValid 恒
            // false＝重建恒走名义温档的根因）。JMW_FC_SNAPCAL=0 回退名义口径。
            // 留痕：261027 实证「快照路径 conic 0/4666」系在钩子未接线的环境下
            // 取得，该结论待重验——真机观察 conic 计数，异常即 env 关回退
            const char* scal = std::getenv("JMW_FC_SNAPCAL");
            bridge_->useSnapshotCalib_ = !(scal != nullptr && scal[0] == '0');
            JMW_LOG_INFO("07-FiveChain",
                "[FiveChainAdapter] 立体标定：名义温档 22.5℃ 构造期注入；逐帧温补"
                "快照注入={}（JMW_FC_SNAPCAL=0 可关）",
                bridge_->useSnapshotCalib_ ? "开" : "关");
        }
        harness_->prodProfile_ = true;                     // 产线：跳过沙盒记账
        harness_->onFrameMeta = [this](int idx, scr::CycleProductsCompat& p) {
            // reader 线程回调——cur 即本帧（L/R 已读，executor 读后即调）
            const auto& f = bridge_->cur;
            if (!f) return;
            // 261206 观测帧号取会话内唯一值：采集重启后设备帧号从头重复，按帧号查表的
            // 逻辑（断档补帧标记、全局优化按号取位姿）会配错；没有重启的会话里与设备帧号相同
            p.metaFrameId = bridge_->sessionIds.of(f->frameId);
            p.snapR1 = f->snapshot.R1; p.snapR2 = f->snapshot.R2;
            p.snapP1 = f->snapshot.P1; p.snapP2 = f->snapshot.P2;
            p.snapQ = cv::Mat(f->snapshot.Q);              // Mat(Matx) 深拷（16 double）
            p.temperature = f->temperature;
            // metaValid＝快照标定注入开关（名义温档口径下 false——undistG/
            // undistCpu/conic 全用 harness 构造期标定；frameId 照常透传）
            p.metaValid = bridge_->useSnapshotCalib_;
            (void)idx;
        };

        // ③ 激光链前段算子（沙盒 makeLaserOps 产线版：分眼实例＋默认参数＋
        // 强制 Scan 模式；undist 双实例——每帧 SetParams 温补快照）
        // 261028 标点模式：laserEnabled=false 时不创建任何激光算子——
        // submitLaserFront 走"LaserOps 未装配"分支直接返回 0（零 GPU 提交）
        auto& L = harness_->laserOps_;
        if (cfg_.laserEnabled) {
            const auto stg = calib::StegerParams::fromJson(
                harness_->cfg_.opParams("steger_fast"));
            L.stegerL_ = std::make_unique<calib::StegerExtractorFast>(stg);
            L.stegerR_ = std::make_unique<calib::StegerExtractorFast>(stg);
            // 261107 双组前段参数：宽带组（D 精细）从 *_fine 节读（缺省
            // 继承基础组）；fc_executor 723/submitLaserFront 组变切换
            harness_->stgBase_ = stg;
            harness_->stgFine_ = stg;
            try {
                if (opJson_ && opJson_->contains("steger_fast_fine"))
                    harness_->stgFine_ = calib::StegerParams::fromJson(
                        (*opJson_)["steger_fast_fine"]);
            } catch (const std::exception& e) {
                JMW_LOG_WARN("07-FiveChain",
                    "[FiveChainAdapter] steger_fast_fine 解析失败（继承基础）: {}",
                    e.what());
            }
            try {
                harness_->sepBase_ = calib::LaserMarkingSeparationParams::fromJson(
                    opJson_ ? (*opJson_)["mask_separation"]
                            : nlohmann::json::object());
                harness_->sepFine_ = harness_->sepBase_;
                if (opJson_ && opJson_->contains("mask_separation_fine"))
                    harness_->sepFine_ =
                        calib::LaserMarkingSeparationParams::fromJson(
                            (*opJson_)["mask_separation_fine"]);
            } catch (const std::exception& e) {
                JMW_LOG_WARN("07-FiveChain",
                    "[FiveChainAdapter] mask 双组解析失败（用默认）: {}", e.what());
            }
            harness_->frontParamGroup_.store(-1, std::memory_order_relaxed);
            const auto fp = calib::FlatCenterParams::fromJson(
                harness_->cfg_.opParams("flat_center"));
            L.flatL_ = std::make_unique<calib::FlatCenterExtractor>(fp);
            L.flatR_ = std::make_unique<calib::FlatCenterExtractor>(fp);
            // 261107 flat 双组：D 精细宽带（30~100px 斑点带）放宽平台平坦度
            harness_->flatBase_ = fp;
            harness_->flatFine_ = fp;
            try {
                if (opJson_ && opJson_->contains("flat_center_fine")) {
                    harness_->flatFine_ = calib::FlatCenterParams::fromJson(
                        (*opJson_)["flat_center_fine"]);
                    // 行模式专用实例（恒 scanAxis 由 flatFine_ 携带——纯选路）
                    auto& LOp = harness_->laserOps_;
                    LOp.flatRowL_ =
                        std::make_unique<calib::FlatCenterExtractor>(harness_->flatFine_);
                    LOp.flatRowR_ =
                        std::make_unique<calib::FlatCenterExtractor>(harness_->flatFine_);
                }
            } catch (const std::exception& e) {
                JMW_LOG_WARN("07-FiveChain",
                    "[FiveChainAdapter] flat_center_fine 解析失败（继承基础）: {}",
                    e.what());
            }
            // 261212 激光中心提取器选路（operators.laser_extractor.mode："flat"|"zg"|"steger"，
            // 缺省 "flat"＝现役零回归；可选 env JMW_EXTRACTOR 临时覆盖）
            std::string extMode = "flat";
            if (opJson_ && opJson_->contains("laser_extractor") && (*opJson_)["laser_extractor"].is_object()) {
                extMode = (*opJson_)["laser_extractor"].value("mode", std::string("flat"));
            }
            if (const char* envExt = std::getenv("JMW_EXTRACTOR")) {
                if (envExt[0] != '\0') extMode = envExt;
            }
            if (extMode != "flat" && extMode != "zg" && extMode != "steger") {
                JMW_LOG_WARN("07-FiveChain",
                    "[FiveChainAdapter] laser_extractor.mode='{}' 无效，回退 flat", extMode);
                extMode = "flat";
            }
            harness_->extractorMode_ = extMode;
            if (extMode == "zg") {
                try {
                    const auto zp = calib::ZgLaserParams::fromJson(
                        harness_->cfg_.opParams("laser_extract_zg"));
                    L.zgL_ = std::make_unique<calib::ZgLaserExtractor>(zp);
                    L.zgR_ = std::make_unique<calib::ZgLaserExtractor>(zp);
                    if (opJson_ && opJson_->contains("laser_extract_zg_fine")) {
                        const auto zpf = calib::ZgLaserParams::fromJson(
                            (*opJson_)["laser_extract_zg_fine"]);
                        L.zgFineL_ = std::make_unique<calib::ZgLaserExtractor>(zpf);
                        L.zgFineR_ = std::make_unique<calib::ZgLaserExtractor>(zpf);
                    }
                    JMW_LOG_INFO("07-FiveChain",
                        "[FiveChainAdapter] 激光中心提取器=zg（laser_extract_zg: useMask={} "
                        "plateauMaxEq={} wideSat={} lowThr={} minChain={} fineZg={}）",
                        zp.useMask, zp.plateauMaxEq, zp.wideSaturation,
                        zp.lowThreshold, zp.minChainPoints, (L.zgFineL_ != nullptr));
                } catch (const std::exception& e) {
                    JMW_LOG_WARN("07-FiveChain",
                        "[FiveChainAdapter] laser_extract_zg 构造失败，回退 flat: {}", e.what());
                    harness_->extractorMode_ = "flat";
                }
            } else {
                JMW_LOG_INFO("07-FiveChain",
                    "[FiveChainAdapter] 激光中心提取器={}", harness_->extractorMode_);
            }
        try {
            calib::UndistortPointsParams ul, ur;
            if (hasStereoNominal_) {
                // 名义温档直用式（离线对拍同构——微测变体 a/c 验证过）
                ul.cameraMatrix = snK1c_; ul.distCoeffs = snD1_;
                ul.R = snR1_; ul.P = snP1_.clone();
                ur.cameraMatrix = snK2c_; ur.distCoeffs = snD2_;
                ur.R = snR2_; ur.P = snP2_.clone();
                ur.P.at<double>(0, 3) = 0.0;         // 右目 P 平移置零（沙盒口径）
            } else {
                // 快照口径占位（仅过校验——每帧 SetParams 覆写）
                ul.cameraMatrix = rtK1_; ul.distCoeffs = rtD1_;
                ul.R = cv::Mat::eye(3, 3, CV_64F);
                ul.P = cv::Mat::zeros(3, 4, CV_64F);
                rtK1_.copyTo(ul.P(cv::Rect(0, 0, 3, 3)));
                ur.cameraMatrix = rtK2_; ur.distCoeffs = rtD2_;
                ur.R = cv::Mat::eye(3, 3, CV_64F);
                ur.P = cv::Mat::zeros(3, 4, CV_64F);
                rtK2_.copyTo(ur.P(cv::Rect(0, 0, 3, 3)));
            }
            L.undistGL_ = std::make_unique<calib::UndistortPointsCuda>(ul);
        } catch (const std::exception& e) {
            JMW_LOG_ERROR("07-FiveChain", "[FiveChainAdapter] undistGL 构造失败: 失败: {}", e.what());
            throw;
        }
        try {
            calib::UndistortPointsParams ur;
            if (hasStereoNominal_) {
                ur.cameraMatrix = snK2c_; ur.distCoeffs = snD2_;
                ur.R = snR2_; ur.P = snP2_.clone();
                ur.P.at<double>(0, 3) = 0.0;         // 右目 P 平移置零（沙盒口径）
            } else {
                ur.cameraMatrix = rtK2_; ur.distCoeffs = rtD2_;
                ur.R = cv::Mat::eye(3, 3, CV_64F);
                ur.P = cv::Mat::zeros(3, 4, CV_64F);
                rtK2_.copyTo(ur.P(cv::Rect(0, 0, 3, 3)));
            }
            L.undistGR_ = std::make_unique<calib::UndistortPointsCuda>(ur);
        } catch (const std::exception& e) {
            JMW_LOG_ERROR("07-FiveChain", "[FiveChainAdapter] undistGR 构造失败: 失败: {}", e.what());
            throw;
        }
        calib::EpipolarInterpDualParams ip = calib::EpipolarInterpDualParams::fromJson(
            harness_->cfg_.opParams("epipolar_interp_dual"));
        ip.mode = calib::InterpMode::Scan;                 // 沙盒口径：强制扫描模式
        L.interpL_ = std::make_unique<calib::EpipolarInterpDualCuda>(ip);

        L.interpR_ = std::make_unique<calib::EpipolarInterpDualCuda>(ip);
        } else {
            JMW_LOG_INFO("07-FiveChain",
                "[FiveChainAdapter] 标点模式：激光链算子未创建（零 GPU 提交防崩溃）");
        }

        // ④ 配准算子（生产调参口径——ScanChains L261-264 同源）＋兜底算子
        // （frame_fuse 默认参——断链自愈；operators json 有 frame_fuse 节时用之）
        calib::MarkerOpticalFlowFuseCPUParams ofp;
        ofp.normalAngleThresh = 45.0;
        ofp.useNormalWeight = true;
        harness_->flowOp_ = std::make_unique<calib::MarkerOpticalFlowFuseCPU>(ofp);
        harness_->fuseParams_ = calib::FrameFuseCPUParams::fromJson(
            harness_->cfg_.opParams("frame_fuse"));
        harness_->fuseOp_ = std::make_unique<calib::FrameFuseCPU>(
            harness_->fuseParams_);

        // ⑤b 测试数据回放模式（①b 已解析并确保标定）——覆写帧源（内存直读）
        if (testMode) {
            const Scanner::Result tdr = loadTestData(tdDir);
            if (!tdr.success) throw std::runtime_error(tdr.message);
        }

        // ⑤ 执行器（INT_MAX＝无界实时会话——reader 由桥停信号终止）
        //    前置预热（沙盒靠 serialHead 3 帧串行预热，07 直起执行器须显式）：
        //    a) sep Warmup——首 Execute CUDA Graph 捕获路径内部缓冲预分配
        //    b) 灰度环全槽预分配——捕获窗（Global 禁令）内上传线程懒分配会崩
        {
            const int fw = bridge_->algoW_ > 0 ? bridge_->algoW_ : rtW_;
            const int fh = bridge_->algoH_ > 0 ? bridge_->algoH_ : rtH_;
            sepL_->Warmup(fh, fw);
            sepR_->Warmup(fh, fw);
            harness_->preallocGrayLanes(cfg_.graySlots, fh, fw);
        }
        // 【probe v2】抽检装配（config/fc_dump.json probe 段——与帧转储 count
        // 同文件）：产出线程快照制接线——执行器构造期注入（线程构造尾启动，
        // 事后置指针有竞态）；默认关＝传 nullptr，全钩子短路零开销
        frameProbe_.configure(jmw::probe::ProbeConfig::load());
        // 【S-2】跨会话标志复位：adapter 复用（第二次 startRealtime）时
        // rtStarted_/dirEnsured_ 残留会使 rt.csv 不截断（旧会话数据混入）、
        // 目录状态错乱——每会话装配期归零
        frameProbe_.beginSession();
        jmw::probe::FrameProbe* probePtr =
            frameProbe_.enabled() ? &frameProbe_ : nullptr;
        if (probePtr != nullptr)
            JMW_LOG_WARN("07-FiveChain",
                "[FiveChainAdapter] fc_probe 抽检开启: {} 帧命中 → {}"
                "（快照制——建议帧号避开前 3 帧图捕获暖机窗）",
                frameProbe_.frameCount(), frameProbe_.dir());
        executor_ = std::make_unique<scr::fc::FiveChainExecutor>(*harness_, 0, 0x7fffffff,
                                                                probePtr);

        // 261212 自 zg_chain 沙盒移植：实时三角面预览旁路（config operators.live_mesh_preview）
        if (opJson_ && opJson_->contains("live_mesh_preview")
            && (*opJson_)["live_mesh_preview"].is_object()) {
            auto lmParams = jmw::livemesh::LiveMeshParams::fromJson(
                (*opJson_)["live_mesh_preview"]);
            // 261212 绑定界面点云分辨率档（0.25/0.5/1.0mm）× previewGridScale（仅放大预览格长，
            // 让单遍扫描立刻大片成面；底层融合与终版构网精度不变）
            if (lmParams.followUiResolution && cfg_.voxelSizeMm >= 0.01 && cfg_.voxelSizeMm <= 20.0) {
                const float rawGrid = static_cast<float>(cfg_.voxelSizeMm) * lmParams.previewGridScale;
                lmParams.gridMm = std::clamp(rawGrid, lmParams.minGridMm, 20.0f);
            }
            if (lmParams.enabled && sceneFeed_) {
                liveMeshDevLock_ = std::make_shared<std::mutex>();
                liveMeshDevAlive_ = std::make_shared<std::atomic<bool>>(true);
                auto devLock = liveMeshDevLock_;
                auto devAlive = liveMeshDevAlive_;
                const bool showBackdrop = lmParams.showBackdropPoints;
                liveMeshShowBackdrop_ = showBackdrop;
                ISceneFeed* feed = sceneFeed_;
                auto lastLog = std::make_shared<std::chrono::steady_clock::time_point>(
                    std::chrono::steady_clock::now() - std::chrono::seconds(5));
                liveMeshSession_ = std::make_unique<jmw::livemesh::LiveMeshSession>(
                    lmParams,
                    [this, feed, devLock, devAlive, showBackdrop, lastLog](
                        std::shared_ptr<const jmw::livemesh::LiveMeshUpdate> upd) {
                        if (!upd || !feed || !devAlive->load(std::memory_order_acquire)) return;
                        const auto now = std::chrono::steady_clock::now();
                        if (now - *lastLog >= std::chrono::seconds(2)) {
                            *lastLog = now;
                            const std::string gerr = liveMeshSession_ ? liveMeshSession_->lastGpuError() : "";
                            JMW_LOG_INFO("07-FiveChain",
                                "[LiveMesh] 推送三角面: gen={} tris={} nv={} gpu={} direct={} "
                                "fed={} dropped={}{}",
                                upd->gen, upd->nt, upd->nv,
                                liveMeshSession_ ? liveMeshSession_->isGpuActive() : false,
                                upd->direct,
                                liveMeshSession_ ? liveMeshSession_->framesFed() : 0,
                                liveMeshSession_ ? liveMeshSession_->framesDropped() : 0,
                                gerr.empty() ? "" : (" gpuErr=" + gerr));
                        }
                        LiveMeshHandle h;
                        h.direct = upd->direct;
                        h.indexed = upd->indexed;
                        h.dVerts = upd->dVerts;
                        h.dTris = upd->dTris;
                        h.nv = upd->nv;
                        h.nt = upd->nt;
                        h.gen = upd->gen;
                        h.bboxValid = upd->bboxValid;
                        for (int k = 0; k < 6; ++k) h.bbox[k] = upd->bbox[k];
                        h.showBackdropPoints = showBackdrop;
                        h.deviceLock = devLock;
                        h.deviceAlive = devAlive;
                        if (!upd->direct) {
                            h.verts = std::shared_ptr<const std::vector<float>>(upd, &upd->verts);
                            h.tris = std::shared_ptr<const std::vector<uint32_t>>(upd, &upd->tris);
                        } else {
                            // 直连失败回调：通知构网线程从下一帧起退回 Host 拷贝老路
                            h.onDirectFailed = [this, devAlive] {
                                if (devAlive->load(std::memory_order_acquire) && liveMeshSession_) {
                                    liveMeshSession_->requestHostFallback();
                                }
                            };
                        }
                        feed->pushLiveMesh(std::move(h));
                    });
                liveMeshSession_->setDeviceMutex(devLock);
                liveMeshSession_->start();
                executor_->setLiveMeshSink(
                    [this](int frameIdx, const float* xyzCam, int nPts,
                           const double R[9], const double T[3]) {
                        if (liveMeshSession_)
                            liveMeshSession_->pushFrame(frameIdx, xyzCam, nPts, R, T);
                    });
                JMW_LOG_INFO("07-FiveChain",
                    "[FiveChainAdapter] 实时三角面预览（live_mesh_preview）已启动: "
                    "engine={} grid={}mm (followUi={} baseVoxel={}mm × scale={} minGrid={}mm) "
                    "directGl={} queue={} showBackdrop={} minHitFrames={} carveSteps={}",
                    lmParams.engine, lmParams.gridMm, lmParams.followUiResolution,
                    cfg_.voxelSizeMm, lmParams.previewGridScale, lmParams.minGridMm,
                    lmParams.directGl, lmParams.queueCapacity, lmParams.showBackdropPoints,
                    lmParams.minHitFrames, lmParams.carveSteps);
            }
        }

        // 261028 修复：fuseOnHold 在执行器构造后强制设置（loadTestData 在执行器
        // 前设置但 fuseLoop 读到 false——引用/时序问题；此处直接改 harness 成员，
        // fuseLoop 每次迭代重新读取，保证生效）
        if (testMode) {
            harness_->cfg_.runtime.fuseOnHold = true;
            JMW_LOG_WARN("07-FiveChain",
                "[FiveChainAdapter] fuseOnHold 在执行器后强制=true（诊断确认修复）");
        }

        // ⑥ 收割线程
        // 261028 标志点融合算子（体素 5mm＋EMA——旧 lane MarkerFuseAdapter 同款）
        {
            calib::MarkerCloudFuseCPUParams mfp;
            mfp.voxelSize = 30.0f;  // 261031 15→30mm——399 帧长序列 R/T 漂移 ~20mm+
                              // 致同点跨 15mm 体素分裂（用户「同一物点很多像点」
                              // 实证）；30mm 容忍全程漂移，GBA 终版才出精细位
            mfp.saturationThreshold = 99;
            markerFuseOp_ = std::make_unique<calib::MarkerCloudFuseCPU>(mfp);
        }
        collector_ = std::thread([this] { collectorLoop(); });

        JMW_LOG_INFO("07-FiveChain",
            "[FiveChainAdapter] 实时链启动: voxel={}mm graySlots={} markerLanes={} "
            "maxInflight={} 温表={} 算法几何={}x{}（裁剪={}）",
            cfg_.voxelSizeMm, cfg_.graySlots, cfg_.markerLanes,
            cfg_.maxInflight > 0 ? cfg_.maxInflight : 56,
            (harness_->tableOdd_ && harness_->tableEven_
             && harness_->tableOdd_.get() != harness_->tableEven_.get())
                ? "双表(T/V分立)" : "单表(奇偶共表)",
            bridge_->algoW_ > 0 ? bridge_->algoW_ : rtW_,
            bridge_->algoH_ > 0 ? bridge_->algoH_ : rtH_,
            bridge_->algoW_ > 0 ? "居中裁剪" : "直通");
        return Scanner::Result::ok("fivechain realtime started");
    } catch (const std::exception& e) {
        rtActive_.store(false);
        if (collector_.joinable()) collector_.join();
        executor_.reset();
        delete harness_; harness_ = nullptr;
        bridge_.reset();
        return Scanner::Result::fail(std::string("五链实时链启动失败: ") + e.what());
    }
}

// ---------------------------------------------------------------------------
// collectorLoop — F 通道逐帧收割→obs 落账＋轻计数＋节流渲染推送
// ---------------------------------------------------------------------------
void FiveChainAdapter::collectorLoop() {
    int idx = 0;
    firstRegPushed_.store(false, std::memory_order_relaxed);   // 261115 首配准即推：会话复位
    size_t mkGated = 0;   // 261103 标志点累积门拦截计数（验证手段）
    // 261205 视线法线缓存：会话复位（融合点下标随新会话重新计数；账本随新 harness 归零）
    laserNrmPack_.clear();
    laserNrmStale_ = false;
    // 261205 [FC-REGSUM] 每秒窗口（激光点去向/融合云增量/桥跳帧——E 段在配准之后
    // 才产出，reg 线程同帧看不到，只能在本线程统计；harness 计数取快照差分）
    const bool regSumOn = fcRegDiagLevel() > 0 && harness_ != nullptr;
    FcRegSumSnap rsPrev{};
    FcRegSumWin rsWin;
    auto rsT0 = std::chrono::steady_clock::now();
    auto rsNext = rsT0 + std::chrono::seconds(1);
    if (regSumOn) {
        rsWin.cloudPrev = fuse_ ? static_cast<long long>(fuse_->GetFusedPointCount()) : 0;
        rsWin.skipPrev = bridge_ ? static_cast<long long>(bridge_->skippedTotal.load()) : 0;
        rsWin.servedPrev = bridge_ ? static_cast<long long>(bridge_->servedFrames.load()) : 0;
    }
    for (;;) {
        scr::CycleProductsCompat prod;
        std::string err;
        // 261206 暂停排水判据（pauseRealtime 读）：置位后即阻塞在 collect——此刻本线程
        // 不碰任何推送状态，暂停线程可安全地补一次全量推送
        collectorIdle_.store(true, std::memory_order_release);
        if (!executor_->collect(idx, prod, err)) break;    // F 关闭且空＝会话终
        collectorIdle_.store(false, std::memory_order_release);
        // 261206 暂停排水判据：已收割帧数（与桥的入链帧数 taken 相等＝链内已排空）
        collectorProcessed_.store(static_cast<uint64_t>(idx) + 1, std::memory_order_release);
        // 261211 弱地图重锚：本帧换了世界系（重锚前提＝融合云为空、旧地图只有首帧几个点）
        // ——旧世界系的标志点显示云与逐帧观测（含激光重放原料）作废。帧按序到达，此刻
        // 此前各帧已全部收割，清空是安全的；全局优化输入门设置不随 clear 复位
        if (prod.reanchored) {
            const size_t nOld = obs_.frameCount();
            calib::MarkerCloudFuseCPUParams mfpRa;
            mfpRa.voxelSize = 30.0f;
            mfpRa.saturationThreshold = 99;
            markerFuseOp_ = std::make_unique<calib::MarkerCloudFuseCPU>(mfpRa);
            obs_.clear();
            laserNrmPack_.clear();
            laserNrmStale_ = false;
            JMW_LOG_WARN("07-FiveChain",
                "[FC-REANCHOR] 收割线程：旧世界系标志点云与逐帧观测作废（{} 帧）——此后观测在新世界系",
                nOld);
        }
        // 261205 视线法线兜底：最近一帧配准位姿平移（collector 线程写读）
        lastPoseT_[0] = prod.T[0];
        lastPoseT_[1] = prod.T[1];
        lastPoseT_[2] = prod.T[2];
        harness_->diagLaserPts_.fetch_add(prod.laserPoints3D,
                                          std::memory_order_relaxed);
        // 261115 位姿通道：配准成功帧位姿直推 UI（第一人称视角跟随；SceneFeedAdapter 30ms 节流）
        // 261213 仅有效配准帧（first/flow/fuse）推送——未配准/hold/skip 帧不刷新位姿窗
        if (sceneFeed_ && (prod.regSource == "first" || prod.regSource == "flow" || prod.regSource == "fuse"))
            sceneFeed_->notifyScannerPose(prod.R, prod.T);
        // 261028 标志点融合（体素 5mm＋EMA 精化——替代简单去重）
        // 261103 孪生修复（同激光八轮门）：hold/skip 过期位姿帧的标志点不进
        // C 线累积/显示云——此前仅激光有门，标志点在配准断档期按冻结位姿
        // 整片错位累积＝标志点云「越到后面越乱」的来源（用户裁决：未配准帧
        // 的数据一并丢弃）
        const bool regOkMk = (cfg_.holdSkip != 0 || prod.regSource == "first"
                              || prod.regSource == "flow" || prod.regSource == "fuse");
        if (prod.conic.success && prod.markersValid > 0 && regOkMk) {
            std::vector<calib::MarkerFuseInput> mfi;
            mfi.reserve(prod.conic.markers.size());
            for (const auto& m : prod.conic.markers) {
                if (!m.validCircle) continue;
                calib::MarkerFuseInput in;
                in.x = static_cast<float>(m.centerX);
                in.y = static_cast<float>(m.centerY);
                in.z = static_cast<float>(m.centerZ);
                in.nx = static_cast<float>(m.normalX);
                in.ny = static_cast<float>(m.normalY);
                in.nz = static_cast<float>(m.normalZ);
                mfi.push_back(in);
            }
            if (!mfi.empty() && markerFuseOp_) {
                const cv::Matx33d Rm(prod.R);
                const cv::Vec3d Tv(prod.T[0], prod.T[1], prod.T[2]);
                markerFuseOp_->Execute(mfi, Rm, Tv);
            }
        } else if (prod.conic.success && prod.markersValid > 0) {
            ++mkGated;   // 有标志点但未配准（hold/skip）——拦截不入显示云
        }
        const uint64_t fid = prod.metaValid ? prod.metaFrameId
                                            : static_cast<uint64_t>(idx);

        // ① 观测落账（配准 R/T＋globalId 标志点观测——GBA 链）
        FrameObs fo;
        fo.frameId = fid;
        for (int i = 0; i < 9; ++i) fo.R_init[i] = prod.R[i];
        for (int i = 0; i < 3; ++i) fo.t_init[i] = prod.T[i];
        // 261031 八轮：live 融合门镜像（与 fc_executor fuseLoop 同判定式）——
        // hold/skip 帧位姿过期，live 不融合防拖影；重放须同门（此前无门，
        // 过期位姿帧全部回灌＝GBA 后 8.5% 散点离群的根因）
        fo.laserFuse =
            (cfg_.holdSkip != 0 || prod.regSource == "first"
             || prod.regSource == "flow" || prod.regSource == "fuse")
                ? 1
                : 0;
        if (prod.regFlow.success) {
            fo.markerObs.reserve(prod.regFlow.markers.size());
            for (const auto& m : prod.regFlow.markers) {
                if (m.globalId < 0) continue;
                MarkerObs mo;
                mo.xyz[0] = m.rawPosition.x;
                mo.xyz[1] = m.rawPosition.y;
                mo.xyz[2] = m.rawPosition.z;
                mo.globalId = m.globalId;
                fo.markerObs.push_back(mo);
            }
        } else if (prod.regSource == "fuse" && !prod.fuseMarkerGids.empty()) {
            // 261103 fuse 帧观测入链（此前只记匿名 -1——GBA 关联挂不上
            // fuse 转正的晚生 id＝「优化后少 3 点」根因）：fuseMarkerGids 按
            // conic validCircle 顺序携已解 id；fuse 位姿＝对地图绝对锚定解，
            // 观测质量不低于 flow
            fo.markerObs.reserve(prod.fuseMarkerGids.size());
            int vi = 0;
            for (const auto& m : prod.conic.markers) {
                if (!m.validCircle) continue;
                if (vi >= static_cast<int>(prod.fuseMarkerGids.size())) break;
                const int gid = prod.fuseMarkerGids[static_cast<size_t>(vi)];
                ++vi;
                if (gid < 0) continue;
                MarkerObs mo;
                mo.xyz[0] = m.centerX;
                mo.xyz[1] = m.centerY;
                mo.xyz[2] = m.centerZ;
                mo.globalId = gid;
                fo.markerObs.push_back(mo);
            }
        } else if (prod.conic.success && prod.markersValid > 0) {
            // 261028 配准失败时 conic 结果也落账（GBA 全局匹配不依赖逐帧
            // 光流——conic 有效圆 3D 位置就是观测，globalId=-1 待 GBA 关联）
            fo.markerObs.reserve(prod.conic.markers.size());
            for (const auto& m : prod.conic.markers) {
                if (!m.validCircle) continue;
                MarkerObs mo;
                mo.xyz[0] = m.centerX;
                mo.xyz[1] = m.centerY;
                mo.xyz[2] = m.centerZ;
                mo.globalId = -1;   // GBA 端全局关联
                fo.markerObs.push_back(mo);
            }
        }
        // 261031 逐帧双链深度差（DUAL-Z 常态化——GBA 激光重放逐帧对齐原料）：
        // 相机系 conic 标志点 Z 均值 − 激光 Z 中位（mm）。两链共用同一表面，
        // 该值即激光链（P2_tx0）与标志点链（原始 P2）标定口径错位的逐帧实测
        // （位置依赖 1~10mm——常量校正治不了；重放按此逐帧对齐或门控丢帧）。
        // 质量门槛 mkN≥2：单标志点帧的 Z 均值噪声大（399 帧实测 f=300 单点
        // 偏 10.6mm），留 NaN 由 GBA 侧时间窗插值兜底
        if (prod.conic.success && !prod.laserXyzHost.empty()) {
            double mkZ = 0;
            int mkN = 0;
            for (const auto& m : prod.conic.markers) {
                if (!m.validCircle) continue;
                mkZ += m.centerZ;
                ++mkN;
            }
            if (mkN >= 2) {
                const size_t n = prod.laserXyzHost.size() / 3;
                std::vector<float> lz(n);
                for (size_t k = 0; k < n; ++k)
                    lz[k] = prod.laserXyzHost[k * 3 + 2];
                std::nth_element(lz.begin(), lz.begin() + static_cast<std::ptrdiff_t>(n / 2),
                                 lz.end());
                fo.laserDzMm = static_cast<float>(mkZ / mkN - lz[n / 2]);
            }
        }
        // 261029 D 线激光重放原料入缓存：fuseLoop 已自 E 块拷出本帧设备系激光
        // 3D（laserXyzHost）——obs 累加器按预算缓存（laserCacheSlot 槽号回填；
        // GlobalOptimObject anyLaser 判据即非 kNoLaserSlot，GBA 后按优化位姿重融合）
        obs_.push(std::move(fo), std::move(prod.laserXyzHost));

        // ② 轻计数上报（UI 统计亚秒刷新）
        // 261221 二期步骤 2：liveCloud=tsdf 时点数＝数据 TSDF 最近一次快照的表面点数（首点云仍照常融合，供编辑/续采）
        if (sceneFeed_ && (idx % 8) == 0)
            sceneFeed_->notifyLaserCount(tsdf_ ? tsdf_->surfacePointCount() : fuse_->GetFusedPointCount());

        // 261205 人工指令「直接 log 里写明每帧检测到了多少标志点」：逐帧一行、不限频。
        // det＝左右目都拟出椭圆且配对成功的标志点数（含镜头反射等假斑）；valid＝其中
        // 通过三维校验（conic）的点数——配准门槛（≥4）用的是 valid
        JMW_LOG_INFO("07-FiveChain", "[FC-MK] f={} det={} valid={} regSrc={}",
                     idx, prod.markersDetected, prod.markersValid, prod.regSource);
        // 261206 诊断留痕：配准成功帧的位姿（设备系→世界系，与激光融合所用同值；每配准帧
        // 一行）。此前日志无位姿——逐帧观测文件被下一趟覆盖或走⑤重置不落盘时，配准序列
        // 无从复查（真机趟 1 噪点归因即卡在此）
        if (prod.regSource == "first" || prod.regSource == "flow" || prod.regSource == "fuse") {
            JMW_LOG_INFO("07-FiveChain",
                "[FC-POSE] f={} src={} R=[{:.6f},{:.6f},{:.6f},{:.6f},{:.6f},{:.6f},{:.6f},{:.6f},{:.6f}] "
                "t=[{:.4f},{:.4f},{:.4f}]",
                idx, prod.regSource,
                prod.R[0], prod.R[1], prod.R[2], prod.R[3], prod.R[4], prod.R[5], prod.R[6], prod.R[7], prod.R[8],
                prod.T[0], prod.T[1], prod.T[2]);
        }
        // 261205 误匹配归因：逐帧有效标志点明细——来源（c＝过 conic 圆性检验／g＝几何一致
        // 校验补收）＋左右目椭圆编号＋相机系 xyz(mm)。任一三维标志点可追到帧/目/来源
        if (prod.markersValid > 0 && !prod.conic.markers.empty()) {
            std::string s2 = fmt::format("[FC-MK2] f={} src={} n={} ", idx, prod.regSource, prod.markersValid);
            for (const auto& m : prod.conic.markers) {
                if (!m.validCircle) continue;
                s2 += fmt::format("{}{}/{}({:.0f},{:.0f},{:.0f}) ", m.message == "geom" ? "g" : "c",
                                  m.leftEllipseIdx, m.rightEllipseIdx,
                                  m.centerX, m.centerY, m.centerZ);
            }
            JMW_LOG_INFO("07-FiveChain", "{}", s2);
        }
        // 261028 逐帧 conic 诊断（前 200 帧——定位 conic 率随时间衰减）
        // 261115 全程化（用户报「扫到一半标志点匹配接不上、后扫点挂不上」——
        // 原 200 帧后零可见性，断链不可见）：①前 200 帧每 10 帧原样；②全程每
        // 200 帧补一条；③regSource 迁移即记 WARN（断链/恢复事件，1s 限频防
        // flow↔hold 抖动刷屏）。
        if (idx < 200 && (idx % 10) == 0) {
            JMW_LOG_INFO("07-FiveChain",
                "[FC-CONIC] f={} conic={} valid={} det={} match={} regSrc={}",
                idx, prod.conic.statistics.validCount, prod.markersValid,
                prod.markersDetected, prod.mm.centerMatches.size(),
                prod.regSource);
            // 帧 0 详细诊断：逐配对输出 fail reason
            if (idx == 0) {
                for (size_t d = 0; d < prod.conic.diagnostics.size() && d < 8; ++d) {
                    const auto& dg = prod.conic.diagnostics[d];
                    JMW_LOG_WARN("07-FiveChain",
                        "[FC-CONIC-D] L{}-R{} reason={} radius={:.2f}mm resid={:.3f}px",
                        dg.leftIdx, dg.rightIdx,
                        calib::ConicFailReasonName(dg.failReason),
                        dg.reconstructedRadiusMm, dg.reprojResidualPx);
                }
            }
        } else if ((idx % 200) == 0) {
            JMW_LOG_INFO("07-FiveChain",
                "[FC-CONIC] f={} conic={} valid={} det={} match={} regSrc={}",
                idx, prod.conic.statistics.validCount, prod.markersValid,
                prod.markersDetected, prod.mm.centerMatches.size(),
                prod.regSource);
        }
        {
            static std::string lastRegSrc;
            static std::chrono::steady_clock::time_point lastRegLog{};
            if (prod.regSource != lastRegSrc) {
                const auto nowT = std::chrono::steady_clock::now();
                if (nowT - lastRegLog >= std::chrono::seconds(1)) {
                    JMW_LOG_WARN("07-FiveChain",
                        "[FC-REGSRC] f={} {} -> {} (det={} match={} valid={})",
                        idx, lastRegSrc.empty() ? "(init)" : lastRegSrc.c_str(),
                        prod.regSource, prod.markersDetected,
                        prod.mm.centerMatches.size(),
                        prod.conic.statistics.validCount);
                    lastRegSrc = prod.regSource;
                    lastRegLog = nowT;
                }
            }
        }
        // 261031 双链深度探针（每 100 帧一次——标定一致性验收口）：同帧
        // conic 标志点 Z 均值 vs 激光 Z 中位——两链共用同一表面，系统偏差
        // ＝camera_calib（conic）与 CMTT（激光）标定口径错位（实测 ~3mm；
        // 重标定后此值应 <1mm）
        if ((idx % 100) == 0 && prod.conic.success && prod.markersValid > 0
            && !prod.laserXyzHost.empty()) {
            double mkZ = 0;
            int mkN = 0;
            for (const auto& m : prod.conic.markers) {
                if (!m.validCircle) continue;
                mkZ += m.centerZ;
                ++mkN;
            }
            if (mkN > 0) {
                std::vector<float> lz(prod.laserXyzHost.size() / 3);
                for (size_t k = 0; k < lz.size(); ++k)
                    lz[k] = prod.laserXyzHost[k * 3 + 2];
                std::sort(lz.begin(), lz.end());
                if (!lz.empty())
                    JMW_LOG_WARN("07-FiveChain",
                        "[DUAL-Z] f={} 标志点Z={:.1f}({}个) 激光Z={:.1f} "
                        "偏差={:.1f}mm（重标定后应<1mm）",
                        idx, mkZ / mkN, mkN, lz[lz.size() / 2],
                        mkZ / mkN - lz[lz.size() / 2]);
            }
        }

        // ③ 节流渲染推送（时间门 ≥3s——FuseConsumer 261018 口径）
        // 261115 首配准即推：首个配准成功帧（融合云已有货）立即全量上屏
        // ——省 3s 节流窗，「开扫后激光迟迟不显示」的显示层尾延收掉
        const bool regOkNow = (prod.regSource == "first" || prod.regSource == "flow"
                               || prod.regSource == "fuse");
        // 261205 [FC-REGSUM] 窗口累计＋每秒出线
        if (regSumOn) {
            ++rsWin.frames;
            rsWin.laserRecon += prod.laserPoints3D;
            if (cfg_.holdSkip == 0 && regOkNow) {   // 与 fuseLoop 融合判定同式（eCount>0 即本帧有点）
                rsWin.laserFused += prod.laserPoints3D;
                if (prod.laserPoints3D == 0) ++rsWin.laserOkZero;   // 配准成功但激光链零点
            } else {
                rsWin.laserDropped += prod.laserPoints3D;           // hold/skip 位姿过期帧的激光点。
                                                                           // 261206 注意：gapFill 开时这些点大多进
                                                                           // 断档缓存、跟踪恢复后补融合——本计数仍照记
                                                                           //（不含补帧），真实丢失＝dropped − [FC-GAPFILL]
                                                                           // 会话合计点数（真机趟 2：294 万中补回 224.5 万）
            }
            const auto nowS = std::chrono::steady_clock::now();
            if (nowS >= rsNext) {
                fcRegSumLog(*harness_, rsPrev, rsWin, rsT0,
                            fuse_ ? static_cast<long long>(fuse_->GetFusedPointCount()) : 0,
                            bridge_ ? static_cast<long long>(bridge_->skippedTotal.load()) : 0,
                            bridge_ ? static_cast<long long>(bridge_->servedFrames.load()) : 0,
                            /*final=*/false);
                rsT0 = nowS;
                rsNext = nowS + std::chrono::seconds(1);
            }
        }
        // 261213 暂停排水超时兜底：若 pauseRealtime 超时先返回，收割线程追上最后在飞帧时立刻补全量同步仓库
        const bool pauseDrainDone =
            pauseFullPushPending_.load(std::memory_order_acquire)
            && bridge_ && bridge_->paused.load(std::memory_order_acquire)
            && (static_cast<uint64_t>(idx) + 1 >= bridge_->taken.load(std::memory_order_acquire));
        if (pauseDrainDone && pauseFullPushPending_.exchange(false, std::memory_order_acq_rel)) {
            JMW_LOG_INFO("07-FiveChain",
                "[FiveChainAdapter] 暂停尾帧收割完毕，自动补发全量点云同步仓库（融合云 {} 点）",
                fuse_ ? fuse_->GetFusedPointCount() : 0);
            renderPushIfDue(/*forceFull=*/true);
        } else if (!firstRegPushed_ && regOkNow && fuse_
                              && fuse_->GetFusedPointCount() > 0) {
            firstRegPushed_ = true;
            JMW_LOG_INFO("07-FiveChain",
                "[FC-FIRSTPUSH] f={} 首配准成功即全量推送（融合云 {} 点）",
                idx, fuse_->GetFusedPointCount());
            renderPushIfDue(/*forceFull=*/true);
        } else {
            renderPushIfDue(/*forceFull=*/false);
        }
        ++idx;
    }
    // 261205 [FC-REGSUM] 末窗（不足 1s 的尾段）
    if (regSumOn && rsWin.frames > 0)
        fcRegSumLog(*harness_, rsPrev, rsWin, rsT0,
                    fuse_ ? static_cast<long long>(fuse_->GetFusedPointCount()) : 0,
                    bridge_ ? static_cast<long long>(bridge_->skippedTotal.load()) : 0,
                    bridge_ ? static_cast<long long>(bridge_->servedFrames.load()) : 0,
                    /*final=*/true);
    JMW_LOG_INFO("07-FiveChain", "[FiveChainAdapter] 收割线程退出: {} 帧处理", idx);
    if (mkGated > 0)
        JMW_LOG_INFO("07-FiveChain",
            "[FC-MKGATE] 标志点累积门: 拦截未配准帧 {}/{}（hold/skip 位姿过期"
            "标志点不进显示云——261103 孪生修复的验证口）", mkGated, idx);
    // 261029 终局全量推送：帧源尽（回放单遍完）/停机时 F 通道已排空——节流
    // 推送可能停在半途（短会话 <500ms 节流窗只推过首段），不补全量则扫描中
    // 显示缺末段（空隙）直到关会话 GBA 后才由全量快照补上
    renderPushIfDue(/*forceFull=*/true);
}

// ---------------------------------------------------------------------------
// 渲染推送（collector 调用；终局 stopRealtime forceFull=true）
// ---------------------------------------------------------------------------
namespace {
// 261103 FC-RSTAT 推送诊断计数器（审查 B 口径）：display_push 节流 30Hz
// （minIntervalMs=33）但日志实测仅 ~8.9Hz（p50 间隔 114ms）——逐类计数
// 定位「调用率不足 / 时间门异常 / 空推送 / 真推送」。单线程访问（collector
// 线程调用；stopRealtime 在 join 后终局调用），普通整型即可；匿名命名空间
// ＝.cpp-only，契约指纹不变可热换。
struct FcRenderStats {
    // —— 会话累计 ——
    uint64_t nCall = 0;     // renderPushIfDue 总调用（含门拦截/空推送）
    uint64_t nGate = 0;     // 时间门拦截（prev 有效且 now-prev<minIntervalMs）
    uint64_t nEmpty = 0;    // 过门后空推送 early-return（云空且无标志点）
    uint64_t nDel = 0;      // 实际完成推送（pushCloudSnapshot 调用后）
    double   dtSumMs = 0.0; // 实际推送间隔累计（非 forceFull 且 prev 非 epoch）
    uint64_t dtN = 0;       // 间隔样本数
    int64_t  dtMaxMs = 0;   // 会话最大间隔
    uint64_t d2hBytes = 0;  // 增量推送 D2H 累计字节（float×4）
    uint64_t fullBytes = 0; // 全量推送 D2H 累计字节（另计）
    size_t   lastPts = 0;   // 最近完成推送时融合云总点数
    // 261103 成簇归因：推送执行耗时（入口→完成）——若 avg ~30-45ms 即坐实
    //「cudaStreamSynchronize 等 WDDM GPU 排程把 collector 卡出 3 帧一簇」
    double   pushMsSum = 0.0;
    int64_t  pushMsMax = 0;
    uint64_t pushN = 0;
    // —— 聚合窗口快照（窗口增量＝累计−快照；出线即刷新）——
    std::chrono::steady_clock::time_point sessStart{};   // 首调用时刻（FINAL 用）
    std::chrono::steady_clock::time_point lastAgg{};     // 上次聚合线时刻
    uint64_t pCall = 0, pGate = 0, pEmpty = 0, pDel = 0;
    double   pDtSumMs = 0.0;
    uint64_t pDtN = 0, pD2h = 0, pFull = 0;
    int64_t  wDtMaxMs = 0;  // 窗口内最大间隔（出线即重置）
};
FcRenderStats g_fcRstat;

// FC-RSTAT 聚合线：final=false＝5s 窗口（增量+累计并列，dtAvg/dtMax/D2H
// 均窗口口径——D2H 速率含增量+全量全部下载字节，full＝窗口内全量字节数）；
// final=true＝会话终局累计口径
void fcRstatLog(FcRenderStats& s, std::chrono::steady_clock::time_point now,
                bool final) {
    const double elS = std::chrono::duration_cast<std::chrono::duration<double>>(
        now - (final ? s.sessStart : s.lastAgg)).count();
    if (final) {
        const double avgAll =
            s.dtN > 0 ? s.dtSumMs / static_cast<double>(s.dtN) : 0.0;
        const double kbS = elS > 0
            ? static_cast<double>(s.d2hBytes + s.fullBytes) / 1024.0 / elS : 0.0;
        const double pushAvg =
            s.pushN > 0 ? s.pushMsSum / static_cast<double>(s.pushN) : 0.0;
        JMW_LOG_INFO("07-FiveChain",
            "[FC-RSTAT-FINAL] 会话{:.1f}s: calls={} gate={} empty={} del={} | "
            "dtAvg={:.0f}ms dtMax={}ms | pushAvg={:.0f}ms pushMax={}ms | "
            "D2H={:.0f}KB/s full={:.2f}MB | fused={}pts",
            elS, s.nCall, s.nGate, s.nEmpty, s.nDel, avgAll, s.dtMaxMs,
            pushAvg, s.pushMsMax, kbS,
            static_cast<double>(s.fullBytes) / (1024.0 * 1024.0), s.lastPts);
        return;
    }
    const uint64_t dCall = s.nCall - s.pCall, dGate = s.nGate - s.pGate;
    const uint64_t dEmpty = s.nEmpty - s.pEmpty, dDel = s.nDel - s.pDel;
    const uint64_t dDtN = s.dtN - s.pDtN;
    const double avg = dDtN > 0 ? (s.dtSumMs - s.pDtSumMs) / dDtN : 0.0;
    const uint64_t dB = (s.d2hBytes - s.pD2h) + (s.fullBytes - s.pFull);
    const double kbS = elS > 0 ? static_cast<double>(dB) / 1024.0 / elS : 0.0;
    const double fullMB =
        static_cast<double>(s.fullBytes - s.pFull) / (1024.0 * 1024.0);
    JMW_LOG_INFO("07-FiveChain",
        "[FC-RSTAT] 窗口{:.1f}s: calls=+{}(Σ{}) gate=+{}(Σ{}) empty=+{}(Σ{}) "
        "del=+{}(Σ{}) | dtAvg={:.0f}ms dtMax={}ms | pushAvg={:.0f}ms pushMax={}ms | "
        "D2H={:.0f}KB/s full={:.2f}MB | fused={}pts",
        elS, dCall, s.nCall, dGate, s.nGate, dEmpty, s.nEmpty, dDel, s.nDel,
        avg, s.wDtMaxMs,
        s.pushN > 0 ? s.pushMsSum / static_cast<double>(s.pushN) : 0.0,
        s.pushMsMax, kbS, fullMB, s.lastPts);
    s.pCall = s.nCall; s.pGate = s.nGate; s.pEmpty = s.nEmpty; s.pDel = s.nDel;
    s.pDtSumMs = s.dtSumMs; s.pDtN = s.dtN;
    s.pD2h = s.d2hBytes; s.pFull = s.fullBytes;
    s.wDtMaxMs = 0;
    s.lastAgg = now;
}

// 5s 聚合触发（门拦截前查——即使推送被节流到低频，调用仍持续出线暴露
// renderPushIfDue 的真实调用率）
void fcRstatMaybeAgg(FcRenderStats& s, std::chrono::steady_clock::time_point now) {
    if (s.sessStart.time_since_epoch().count() == 0) {   // 首调用：只立时钟
        s.sessStart = now;
        s.lastAgg = now;
        return;
    }
    if (std::chrono::duration_cast<std::chrono::milliseconds>(
            now - s.lastAgg).count() < 5000)
        return;
    fcRstatLog(s, now, /*final=*/false);
}
}   // namespace

// ============================================================================
// 【261205 激光点视线法线（头灯着色原料）】人工定义：法线＝激光点与左相机光心
// 的连线（采集视线）。世界系视线＝normalize(q − T采集)（激光点在设备系以左相机
// 光心为原点，位姿旋转不改方向）。07 只产法线随显示推送下发；明暗在 03 算。
// ============================================================================
namespace {

// 着色开关（缺省开）：env JMW_LASER_SHADE=0 或运行目录存在空文件
// config/laser_shade_off.flag 即关（现场免环境变量）——03 侧同名开关同步关明暗
bool fcLaserShadeOn() {
    static const bool on = [] {
        if (const char* e = getenv("JMW_LASER_SHADE"); e != nullptr && e[0] == '0') return false;
        std::error_code ec;
        return !std::filesystem::exists(std::filesystem::path("config") / "laser_shade_off.flag", ec);
    }();
    return on;
}

// 单位向量打包：bit31=有效标志；[29:20]/[19:10]/[9:0]＝x/y/z 的 10bit 量化
//（n∈[-1,1] → q＝round((n+1)·511.5)∈[0,1023]；返回 0＝零长/非有限＝未知）
uint32_t fcPackNormal(double nx, double ny, double nz) {
    const double len = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (!(len > 1e-12) || !std::isfinite(len)) return 0u;
    auto q = [len](double v) {
        const double t = (v / len + 1.0) * 511.5 + 0.5;
        return t <= 0.0 ? 0 : (t >= 1023.0 ? 1023 : static_cast<uint32_t>(t));
    };
    return 0x80000000u | (q(nx) << 20) | (q(ny) << 10) | q(nz);
}

// 解包（fcPackNormal 逆变换）；0＝未知→(0,0,0)（显示端不着色）
void fcUnpackNormal(uint32_t p, float out[3]) {
    if ((p & 0x80000000u) == 0) {
        out[0] = out[1] = out[2] = 0.f;
        return;
    }
    auto f = [](uint32_t v) { return (2.0f * static_cast<float>(v) - 1023.0f) / 1023.0f; };
    out[0] = f((p >> 20) & 1023u);
    out[1] = f((p >> 10) & 1023u);
    out[2] = f(p & 1023u);
}

} // namespace

// 把本次下载段 [from, from+n) 的法线补进缓存（每点只算一次）。
// 采集光心取自 harness 融合线程记账 fusedCamLedger_（段末下标升序）。
void FiveChainAdapter::laserNormalsCacheUpdate(const std::vector<float>& xyz, size_t from,
                                               size_t total) {
    const size_t n = xyz.size() / 3;
    // 缓存必须是融合点下标的前缀：超出当前总数（融合云收缩/下标重排——编辑账本
    // 移除）整体作废；此时记账段的下标也随之失配，此后全按最近位姿兜底
    if (laserNrmPack_.size() > total) {
        laserNrmPack_.clear();
        laserNrmStale_ = true;
    }
    if (laserNrmStale_) {
        laserNrmPack_.resize(from + n, 0u);
        for (size_t i = 0; i < n; ++i)
            laserNrmPack_[from + i] = fcPackNormal(xyz[i * 3] - lastPoseT_[0],
                                                   xyz[i * 3 + 1] - lastPoseT_[1],
                                                   xyz[i * 3 + 2] - lastPoseT_[2]);
        return;
    }
    // 账本快照（锁内整体拷出——条目数＝有新增体素的融合帧数，千级）
    std::vector<std::pair<uint64_t, cv::Vec3d>> ledger;
    if (harness_) {
        std::lock_guard<std::mutex> lk(harness_->fusedCamMtx_);
        ledger = harness_->fusedCamLedger_;
    }
    auto camOf = [this, &ledger](size_t idx) -> cv::Vec3d {
        // 取首个「段末 > idx」的段（段＝[上次末, 本次末)）
        auto it = std::upper_bound(
            ledger.begin(), ledger.end(), idx,
            [](size_t v, const std::pair<uint64_t, cv::Vec3d>& e) { return v < e.first; });
        if (it != ledger.end()) return it->second;
        // 记账滞后于计数（Finish 落账与计数更新非原子）→ 最近位姿兜底
        return cv::Vec3d(lastPoseT_[0], lastPoseT_[1], lastPoseT_[2]);
    };
    // 缓存须覆盖 [0, total)：已有前缀 [0, size)，宿主坐标覆盖 [from, total)。
    // 缺漏段 [size, from) 没有坐标——记未知；[max(size, from), total) 现算追加。
    //（全量推送 from=0：已填前缀直接复用，只补新增尾部——「每点只算一次」）
    if (laserNrmPack_.size() < from) laserNrmPack_.resize(from, 0u);
    laserNrmPack_.reserve(total);
    for (size_t idx = laserNrmPack_.size(); idx < total; ++idx) {
        const size_t i = idx - from;
        const cv::Vec3d c = camOf(idx);
        laserNrmPack_.push_back(fcPackNormal(xyz[i * 3] - c(0), xyz[i * 3 + 1] - c(1),
                                             xyz[i * 3 + 2] - c(2)));
    }
}

void FiveChainAdapter::renderPushIfDue(bool forceFull) {
    const auto now = std::chrono::steady_clock::now();
    // 261103 FC-RSTAT：入口总调用计数＋5s 聚合线（在时间门之前——被拦截
    // 的调用也要计入窗口，否则低频推送时聚合线停摆）
    ++g_fcRstat.nCall;
    fcRstatMaybeAgg(g_fcRstat, now);
    // 261103 JSON 化：原 constexpr kMinMs=500 → display_push.minIntervalMs
    const int64_t kMinMs = renderMinIntervalMs_;
    if (!forceFull) {
        if (lastRenderPush_.time_since_epoch().count() != 0
            && std::chrono::duration_cast<std::chrono::milliseconds>(
                   now - lastRenderPush_).count() < kMinMs) {
            ++g_fcRstat.nGate;   // 时间门拦截（8.9Hz 定位口：正常应占大头）
            return;
        }
    }
    if (!sceneFeed_ && !warehouse_) return;   // 未计数类（calls−gate−empty−del 差值即此类）
    const auto prev = lastRenderPush_;   // FC-RSTAT：覆盖前取——实际推送间隔口径
    lastRenderPush_ = now;

    // 261221 二期步骤 2：tsdf 模式下「点数」＝数据 TSDF 最近一次快照的表面点数（与 notifyLaserCount 同源）
    const size_t curPts = tsdf_ ? tsdf_->surfacePointCount() : fuse_->GetFusedPointCount();
    // 261212 提速优化：纯三角面实时预览期（!forceFull && liveMeshSession_ && !liveMeshShowBackdrop_），
    // 激光点云图层处于隐藏态——跳过每 33ms 的 GPU→Host 点云下载、视线法线计算、仓库追加与隐藏点云 UI 推送
    //（此前在 collectorLoop 占 15.7ms/帧把 F 通道顶满反压整条五链在 61fps）。仅轻量推送标志点＋总点数计数
    //（<0.05ms）；暂停/停机时 forceFull=true 照常全量下载同步进仓库与 UI，零数据损失。
#ifdef JMW_BUILD_CUDA
    if (!forceFull && liveMeshSession_ && !liveMeshShowBackdrop_) {
        // 261222 二期步骤 2：TSDF 模式下点数读数取的是「最近一次快照的表面点数」——本捷径挡在节流提取
        // 之前，读数会冻结在首次快照（261222 真机：整趟显示 2,064 点）。按同一提取间隔只回读计数
        if (tsdf_) tsdfRefreshCountIfDue_(now);
        if (sceneFeed_) {
            CloudViewHandle h;
            h.hostMarker = (markerFuseOp_ && !markerFuseOp_->GetFusedPoints().empty())
                               ? &markerFuseOp_->GetFusedPoints() : nullptr;
            h.deviceLaser = nullptr;
            h.hostLaser = nullptr;
            h.laserCount = 0;
            h.hostLaserNormal = nullptr;
            h.laserAppend = true;
            h.laserTotal = tsdf_ ? tsdf_->surfacePointCount() : curPts;
            sceneFeed_->pushCloudSnapshot(h);
        }
        return;
    }
#endif
    // 261221 二期步骤 2：数据 TSDF 模式——快照替换推送（节流按提取间隔；仓库整层替换；法线＝−∇w 朝相机＝朝外）。
    // 首点云的增量/全量游标（lastPushedLaserPts_/pushSeq_）在本模式下不推进：切回首点模式时
    // shrinkNeedsFull 判定为全量重推，不会错位。
    if (tsdf_) { renderPushTsdf_(forceFull, now, prev); return; }
    // 261108 v3：收缩限流全量（10s 至多一次）——v2 的"中途禁全量"导致融合
    // 云收缩后增量基线错位→UI 持续 0 增量→积压到终局一次性蹦出（408万→
    // UI 0→全量 136 万实证）。限流方案：收缩时做全量但限 10s 一次。
    static const auto kShrinkFullGap = std::chrono::seconds(10);
    static std::chrono::steady_clock::time_point lastShrinkFull{};
    const bool shrinkNeedsFull = lastPushedLaserPts_ > curPts;
    bool fullPush = forceFull || lastPushedLaserPts_ == 0
                    || pushSeq_ % static_cast<uint64_t>(renderFullEvery_) == 0;
    if (shrinkNeedsFull
        && (lastShrinkFull.time_since_epoch().count() == 0
            || now - lastShrinkFull >= kShrinkFullGap)) {
        fullPush = true;
        lastShrinkFull = now;
    }

    // 融合云下载（设备上下文→dlStream_ 异拷＋同步——LaserFuseAdapter 口径）
    std::vector<float> fusedXyz;
    const auto ctx = fuse_->GetDeviceContext();
    const size_t dlTotal = ctx.fusedPointCount;   // 261205 视线法线：本次下载时的融合点总数快照
    size_t dlFrom = 0;                            // 261205 视线法线：本次下载段起点
    if (ctx.d_fusedXyz && ctx.fusedPointCount > (fullPush ? 0 : lastPushedLaserPts_)) {
        const size_t from = fullPush ? 0 : lastPushedLaserPts_;
        dlFrom = from;
        const size_t n = ctx.fusedPointCount - from;
        fusedXyz.resize(n * 3);
        const cudaStream_t cs = cv::cuda::StreamAccessor::getStream(dlStream_);
        if (cudaMemcpyAsync(fusedXyz.data(), ctx.d_fusedXyz + from * 3,
                            fusedXyz.size() * sizeof(float),
                            cudaMemcpyDeviceToHost, cs) != cudaSuccess
            || cudaStreamSynchronize(cs) != cudaSuccess) {
            JMW_LOG_WARN("07-FiveChain", "[FiveChainAdapter] 融合云下载失败");
            fusedXyz.clear();
        }
    }
    // 261029 游标对齐实际下载区间：原记 curPts（读 ctx 前的旧值）——fuseLoop
    // 并发追加时 fusedPointCount>curPts，多下载的段 [curPts, fusedPointCount)
    // 会被下一次增量重复推送→仓库重复累计（"GBA 后点变多"假象：五链未填
    // laserCacheSlot，GBA 激光重放本就跳过，仓库应恒等于 C 线融合云）
    if (!fusedXyz.empty()) {
        lastPushedLaserPts_ = (fullPush ? size_t(0) : lastPushedLaserPts_)
                              + fusedXyz.size() / 3;
    } else if (fullPush) {
        lastPushedLaserPts_ = 0;   // 空云全量：归零（下载失败下次全量重推）
    }
    ++pushSeq_;
    // 261103 FC-RSTAT：D2H 字节按实际下载到的 float 数计（下载失败已清空→0）
    // ——在下方 renderKeep_ move 掏空前累计；原 261028 [FC-RENDER] stderr 直打
    // 删除（GUI 无处可看——信息并入 FC-RSTAT 聚合线）
    if (fullPush) g_fcRstat.fullBytes += fusedXyz.size() * sizeof(float);
    else          g_fcRstat.d2hBytes += fusedXyz.size() * sizeof(float);
    // 261205 视线法线：缓存补齐（每点只算一次；源＝融合线程记账）——env JMW_LASER_SHADE=0 关
    const bool haveNrm = !fusedXyz.empty() && fcLaserShadeOn();
    if (haveNrm) laserNormalsCacheUpdate(fusedXyz, dlFrom, dlTotal);
    // 261028 修复：标志点不依赖激光——即使激光云为空（标点模式）也推送
    const bool hasMarkers = markerFuseOp_ && !markerFuseOp_->GetFusedPoints().empty();
    if (fusedXyz.empty() && !hasMarkers && !forceFull) {
        ++g_fcRstat.nEmpty;   // 空推送 early-return（云空且无标志点）
        return;
    }

    // 仓库＝全量真值账（全量替换/尾部追加）
    if (warehouse_) {
        if (fullPush) warehouse_->pushSessionCloud(fusedXyz);
        else         warehouse_->appendSessionCloud(fusedXyz);
    }
    if (!sceneFeed_) return;

    // 261206 实时推送显示侧过滤（待定案的删除）：圈选删除不改融合算子里的点云，全量推送
    //（周期性 fullEvery／暂停／收尾）会把已删的旧点重新画出来。只滤「登记待删集时已在融合
    // 云里的旧点」（下标 < 登记时的融合点数）——之后新长出来的点不在删除之列；续采定案时
    // 旧点已从融合算子移除，待删集清空，本过滤随之不再生效。仓库侧另有同款记忆
    size_t deletedBeforeCount = 0;
    std::shared_ptr<const fc::FcDeletedPositions> deleted =
        ensureLiveDeletedIndex(nullptr, nullptr, &deletedBeforeCount);
    const size_t nAll = fusedXyz.size() / 3;
    const bool filterOn = deleted && !deleted->empty() && nAll > 0;
    std::vector<uint8_t> keep;                      // 与下载段逐点对齐（filterOn 时有效）
    size_t nFiltered = 0;
    if (filterOn) {
        keep.resize(nAll);
        for (size_t i = 0; i < nAll; ++i) {
            const bool k = !(dlFrom + i < deletedBeforeCount
                             && deleted->isDeleted(fusedXyz[i * 3], fusedXyz[i * 3 + 1],
                                                   fusedXyz[i * 3 + 2]));
            keep[i] = k ? 1 : 0;
            if (!k) ++nFiltered;
        }
    }

    // UI 块：全量抽稀 ≤400 万（FuseConsumer 同口径）。261211：步长按「滤掉已删点之后」
    // 的点数算（fcUiPushStride 头注）——已删点不占 UI 名额；真机趟融合云 244.7 万含
    // 已删 114 万，此前按总数得步长 2，未删的 130 万只上屏一半。
    // 261211 上限 200 万 → 400 万（人工选 A；与主窗增量硬帽、重载上限、config
    // displayMaxPoints 四处同值）：真机趟暂停时融合云 215 万（含随后才删掉的噪点）已超
    // 200 万 → 暂停的全量推送 UI 只得一半，暂停期无推送，用户在半密度显示上圈选，
    // 没显示的另一半关会话重载才冒出来＝「删除区域的噪点又蹦出来」
    std::vector<float> uiXyz;
    size_t uiStride = 1;
    constexpr size_t kUiMaxPts = 4000000;
    if (fullPush)
        uiStride = fc::fcUiPushStride(nAll - nFiltered, kUiMaxPts);
    // 过滤生效或有抽稀 → 逐点组 UI 块；否则原数组直接移交（原路径逐位不变）
    const bool buildUi = filterOn || uiStride > 1;
    if (buildUi) {
        uiXyz.reserve((nAll + uiStride - 1) / uiStride * 3);
        for (size_t i = 0; i < nAll; i += uiStride) {
            if (filterOn && !keep[i]) continue;
            uiXyz.push_back(fusedXyz[i * 3 + 0]);
            uiXyz.push_back(fusedXyz[i * 3 + 1]);
            uiXyz.push_back(fusedXyz[i * 3 + 2]);
        }
    }
    // 261205 视线法线随 UI 块同口径抽稀（与 renderKeep_ 逐点对齐）
    std::vector<float> uiNrm;
    if (haveNrm && laserNrmPack_.size() >= dlFrom + nAll) {
        uiNrm.reserve((nAll + uiStride - 1) / uiStride * 3);
        for (size_t i = 0; i < nAll; i += uiStride) {
            if (filterOn && !keep[i]) continue;
            float nn[3];
            fcUnpackNormal(laserNrmPack_[dlFrom + i], nn);
            uiNrm.insert(uiNrm.end(), nn, nn + 3);
        }
    }
    renderKeep_ = buildUi ? std::move(uiXyz) : std::move(fusedXyz);
    renderKeepNrm_ = std::move(uiNrm);

    CloudViewHandle h;
    h.hostMarker = (markerFuseOp_ && !markerFuseOp_->GetFusedPoints().empty())
                       ? &markerFuseOp_->GetFusedPoints() : nullptr;
    h.deviceLaser = nullptr;
    h.hostLaser = renderKeep_.empty() ? nullptr : renderKeep_.data();
    h.laserCount = renderKeep_.size() / 3;
    h.hostLaserNormal = (renderKeepNrm_.size() == renderKeep_.size() && !renderKeepNrm_.empty())
                            ? renderKeepNrm_.data() : nullptr;
    h.laserAppend = !fullPush;
    h.laserTotal = curPts;
    sceneFeed_->pushCloudSnapshot(h);
    // 261103 FC-RSTAT：实际完成推送——nDel＋间隔分布（仅非 forceFull 且 prev
    // 非 epoch 计入：间隔＝本次入口 now − 上次过门时刻 prev，即真实推送节拍）
    // ＋推送执行耗时（入口→此处——含下载/同步/信号发射；若 avg 30-45ms 即坐实
    //「同步等 WDDM GPU 排程卡 collector」为 3 帧成簇根因）
    {
        const int64_t pushMs = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - now).count();
        g_fcRstat.pushMsSum += static_cast<double>(pushMs);
        if (pushMs > g_fcRstat.pushMsMax) g_fcRstat.pushMsMax = pushMs;
        ++g_fcRstat.pushN;
    }
    ++g_fcRstat.nDel;
    if (!forceFull && prev.time_since_epoch().count() != 0) {
        const int64_t dtMs = std::chrono::duration_cast<std::chrono::milliseconds>(
            now - prev).count();
        g_fcRstat.dtSumMs += static_cast<double>(dtMs);
        ++g_fcRstat.dtN;
        if (dtMs > g_fcRstat.dtMaxMs) g_fcRstat.dtMaxMs = dtMs;
        if (dtMs > g_fcRstat.wDtMaxMs) g_fcRstat.wDtMaxMs = dtMs;
    }
    g_fcRstat.lastPts = curPts;
    JMW_LOG_INFO("07-FiveChain",
        "[FiveChainAdapter] 推送渲染: 融合云={} 点（{}：UI {} 点）",
        curPts, fullPush ? "全量" : "增量", h.laserCount);
    if (nFiltered > 0 && fullPush)
        JMW_LOG_INFO("07-FiveChain",
            "[FiveChainAdapter] 全量推送按已删位置过滤: {} 点未上屏（已删位置索引 {} 个）",
            nFiltered, deleted->size());
}

// 261222 二期步骤 2：点云层隐藏期的只计数刷新。261212 的提速捷径在 renderPushTsdf_ 之前返回（不下载
// 点、不推仓库、不推点云）——这对首点模式无碍（读数取融合点数），但 TSDF 模式的读数是「最近一次快照的
// 表面点数」，没有节流提取就冻结在首次快照。这里与全量快照共用同一提取间隔与游标，只回读计数
//（扫全表、D2H 仅 4 字节）。失败也推进游标：按间隔重试，不会每帧重试。
void FiveChainAdapter::tsdfRefreshCountIfDue_(std::chrono::steady_clock::time_point now) {
    if (!fc::tsdfExtractDue(now, lastTsdfExtract_, tsdfExtractMinIntervalMs_)) return;
    lastTsdfExtract_ = now;
    size_t n = 0;
    if (!tsdf_->extractSurfaceCount(n, dlStream_).success)
        JMW_LOG_WARN("07-FiveChain", "[FiveChainAdapter] 数据 TSDF 只计数提取失败");
}

// ---------------------------------------------------------------------------
// 261221 二期步骤 2：数据 TSDF 快照推送（liveCloud=tsdf）
//   仓库＝全量真值账：整层替换（pushSessionCloud）＋法线（setSessionCloudNormals）；
//   UI＝按待定案已删位置过滤（位置哈希索引，不看下标水位——快照无稳定下标）＋抽稀 ≤400 万；
//   法线＝TSDF 梯度（朝外＝朝相机侧），与首点路径同为三元组。
//   节流：非强制时距上次提取 ≥ tsdfExtractMinIntervalMs_；暂停/定案/收尾 forceFull=true 立即。
// ---------------------------------------------------------------------------
void FiveChainAdapter::renderPushTsdf_(bool forceFull, std::chrono::steady_clock::time_point now,
                                       std::chrono::steady_clock::time_point prev) {
    if (!forceFull && !fc::tsdfExtractDue(now, lastTsdfExtract_, tsdfExtractMinIntervalMs_)) {
        ++g_fcRstat.nGate;
        return;
    }
    lastTsdfExtract_ = now;
    std::vector<float> snapXyz, snapNrm;
    if (!tsdf_->extractAndDownload(snapXyz, &snapNrm, dlStream_).success) {
        JMW_LOG_WARN("07-FiveChain", "[FiveChainAdapter] 数据 TSDF 提取失败");
        return;
    }
    const size_t nAll = snapXyz.size() / 3;
    if (forceFull) g_fcRstat.fullBytes += snapXyz.size() * sizeof(float);
    else          g_fcRstat.d2hBytes += snapXyz.size() * sizeof(float);
    if (nAll == 0) {
        if (!forceFull) { ++g_fcRstat.nEmpty; return; }   // 空快照：非强制不推（与首点路径同口径）
        renderKeep_.clear();
        renderKeepNrm_.clear();
    }
    // 仓库＝全量真值账（快照替换＋法线）
    if (warehouse_) {
        warehouse_->pushSessionCloud(snapXyz);
        warehouse_->setSessionCloudNormals(snapNrm);
    }
    if (!sceneFeed_) return;
    const bool hasMarkers = markerFuseOp_ && !markerFuseOp_->GetFusedPoints().empty();
    // 显示侧过滤：待定案的已删位置（按位置；圈删后到定案前快照里仍有被删面，滤掉不上屏）
    const std::shared_ptr<const fc::FcDeletedPositions> deleted = ensureLiveDeletedIndex();
    fc::TsdfPushStats st;
    if (nAll > 0) {
        std::vector<float> uiXyz, uiNrm;
        st = fc::composeTsdfPush(snapXyz, snapNrm, deleted.get(), 4000000, uiXyz, uiNrm);
        renderKeep_ = std::move(uiXyz);
        renderKeepNrm_ = std::move(uiNrm);
    }
    CloudViewHandle h;
    h.hostMarker = hasMarkers ? &markerFuseOp_->GetFusedPoints() : nullptr;
    h.deviceLaser = nullptr;
    h.hostLaser = renderKeep_.empty() ? nullptr : renderKeep_.data();
    h.laserCount = renderKeep_.size() / 3;
    h.hostLaserNormal = (renderKeepNrm_.size() == renderKeep_.size() && !renderKeepNrm_.empty())
                            ? renderKeepNrm_.data() : nullptr;
    h.laserAppend = false;            // 快照：整层替换
    h.laserTotal = nAll;
    sceneFeed_->pushCloudSnapshot(h);
    {
        const int64_t pushMs = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - now).count();
        g_fcRstat.pushMsSum += static_cast<double>(pushMs);
        if (pushMs > g_fcRstat.pushMsMax) g_fcRstat.pushMsMax = pushMs;
        ++g_fcRstat.pushN;
    }
    ++g_fcRstat.nDel;
    g_fcRstat.lastPts = nAll;
    JMW_LOG_INFO("07-FiveChain",
        "[FiveChainAdapter] 推送渲染(TSDF): 快照={} 点 UI {} 点（格长 {}mm，{}；已删位置索引 {} 个）",
        nAll, h.laserCount, tsdf_->GetVoxelSize(), forceFull ? "全量" : "节流",
        deleted ? deleted->size() : 0);
}

// ---------------------------------------------------------------------------
// pauseRealtime / resumeRealtime — 261206 会话内续采（config session_resume.keepChainAlive）
// 人工报「删除后续采接不上」：原 M 停采即 stopRealtime（拆链、标志点地图随之销毁），M 键
// 再启采 resume() 返回失败。现 M 停采＝链保活暂停：桥停止出帧、在飞帧排空后补一次全量
// 推送（就绪态编辑看到的是完整点云），地图／发号／融合云／观测全部保留；M 启采＝原链
// 续跑，首帧起跳过帧间光流、只认对地图的配准（暂停期间设备可能被移动，上帧状态已过期）
// ---------------------------------------------------------------------------
void FiveChainAdapter::pauseRealtime() {
    std::lock_guard<std::mutex> lk(stopMtx_);       // 与 startRealtime/stopRealtime 串行
    if (!rtActive_.load() || !bridge_ || !executor_) return;
    if (bridge_->paused.exchange(true, std::memory_order_acq_rel)) return;   // 已在暂停
    // 排水（上限 1.5s，判据见 waitDrained）。静默态下本线程补一次全量推送：仓库＋UI 收口，
    // 就绪态编辑看到的是完整点云。超时则不补——续采后的首个结果照常推增量。
    //（「续采后只认地图配准」的标记在 resumeRealtime 才置——此处置会让暂停瞬间还在处理
    // 的最后几帧被强制改走地图配准，地图配准不成的帧会白丢）
    // 261213 排水上限由 1.5s 放宽到 5s（0.1mm 精细重载/rehash 尾帧常需 2~3s；正常仍 20~50ms 即返）；
    // 若仍超时则挂 pauseFullPushPending_ 让 collectorLoop 收割完最后在飞帧时自动补发全量同步仓库，
    // 彻底杜绝纯三角面模式下仓库停在首帧 4535 点（删完只剩 1905、与 813 万面片脱节）
    pauseFullPushPending_.store(false, std::memory_order_release);
    const bool drained = waitDrained(5000);
    if (drained) {
        renderPushIfDue(true);
    } else {
        pauseFullPushPending_.store(true, std::memory_order_release);
        // 双检：若挂标瞬间 collector 恰已收割完，则本线程顺手收口防漏触发
        if (waitDrained(200) && pauseFullPushPending_.exchange(false, std::memory_order_acq_rel)) {
            renderPushIfDue(true);
        }
    }
    // 261212 P11 选 B：暂停时保持当前实时三角面显示（绝不突然蹦出隐藏的 243 万原始点云）；
    // 仅当用户主动点击进入圈选/编辑工具时才由 OSGWidget::enterLassoMode 切出点云。
    JMW_LOG_INFO("07-FiveChain",
        "[FiveChainAdapter] 实时链暂停（链保活，等续采）: 排水={} 入链 {} 帧/已收割 {} 帧 "
        "融合云={} 点 地图={} 点——已融合数据与标志点地图保留，就绪态可编辑",
        drained ? "完成" : "超时",
        bridge_->taken.load(), collectorProcessed_.load(),
        fuse_ ? fuse_->GetFusedPointCount() : 0,
        harness_ ? harness_->globalSet_.size() : 0);
}

Scanner::Result FiveChainAdapter::resumeRealtime() {
    std::lock_guard<std::mutex> lk(stopMtx_);
    if (!rtActive_.load() || !bridge_)
        return Scanner::Result::fail("五链实时链已停止（会话已关闭）——续扫请关闭会话后新开会话");
    const bool wasPaused = bridge_->paused.load(std::memory_order_acquire);
    pauseFullPushPending_.store(false, std::memory_order_release);
    // 续采＝此前的删除定案（静默态、恢复出帧之前）：已删点从融合算子里真正移除——不动
    // 扫描仪重扫，已删区域的点才能重新出来。失败（链未排空/下载失败）则保留待定案，
    // 下次续采再定案；期间已删点仍按显示侧过滤与仓库记忆拦着
    const bool sealed = wasPaused && sealPendingDeletions();
    // 只有待删集已全部定案才算「已定案」——定案期间界面若又同步了新的删除（留着没定案），
    // app 必须保留撤销历史（关闭会话时仍要有人把未定案的交给终版排除）
    bool pendingLeft = false;
    {
        std::lock_guard<std::mutex> lk(liveDeletedMtx_);
        pendingLeft = !liveDeletedPositions_.empty();
    }
    lastResumeSealed_.store(sealed && !pendingLeft, std::memory_order_release);
    bridge_->paused.store(false, std::memory_order_release);
    // 261212 修复 P2：续采恢复时重新显示实时三角面
    if (liveMeshSession_ && sceneFeed_) {
        sceneFeed_->setLiveMeshVisible(true);
    }
    // 首帧起只认地图配准；地图为空（会话还没见过标志点）＝无从重定位，按常规走
    const bool relock = harness_ && !harness_->globalSet_.empty();
    if (harness_) harness_->relockPending_.store(relock, std::memory_order_release);
    JMW_LOG_INFO("07-FiveChain",
        "[FiveChainAdapter] 实时链续采: {}｜首帧起{}｜暂停期丢弃 {} 帧｜地图 {} 点｜删除定案={}{}",
        wasPaused ? "暂停后原链续跑" : "链本在运行",
        relock ? "只认对地图的配准（跳过帧间光流），成功一次后恢复"
               : "按常规配准（地图空）",
        bridge_->pausedDropped.load(), harness_ ? harness_->globalSet_.size() : 0,
        sealed ? "已做" : "无待定案的删除", pendingLeft ? "（定案期间又有新删除，留待下次）" : "");
    return Scanner::Result::ok(wasPaused ? "五链续采：链保活，原链续跑" : "五链续采：链在运行");
}

std::shared_ptr<const fc::FcDeletedPositions> FiveChainAdapter::ensureLiveDeletedIndex(
    uint64_t* genOut, std::vector<cv::Point3f>* positionsOut, size_t* beforeCountOut) {
    std::vector<cv::Point3f> snapPos;
    float tol = 0.0f;
    uint64_t snapGen = 0;
    {
        std::lock_guard<std::mutex> lk(liveDeletedMtx_);
        if (beforeCountOut) *beforeCountOut = liveDeletedBeforeCount_;
        if (genOut) *genOut = liveDeletedGen_;
        if (!liveDeletedDirty_) {
            if (positionsOut) *positionsOut = liveDeletedPositions_;
            return liveDeleted_;
        }
        snapPos = liveDeletedPositions_;
        tol = liveDeletedTolMm_;
        snapGen = liveDeletedGen_;
    }
    auto built = fc::FcDeletedPositions::build(snapPos, tol);
    {
        std::lock_guard<std::mutex> lk(liveDeletedMtx_);
        if (liveDeletedGen_ == snapGen) {
            liveDeleted_ = built;
            liveDeletedDirty_ = false;
        }
    }
    if (positionsOut) *positionsOut = std::move(snapPos);
    return built;
}

void FiveChainAdapter::setLiveEditExclusions(const std::vector<cv::Point3f>& deletedPositions,
                                             float tolMm) {
    // 261213 惰性建表：暂停编辑期连续圈选不再在 UI 线程每次重建千万级哈希表（省 1.6s/次），
    // 只记位置并置脏；真正推流过滤或续采定案时再按需 O(N) 建一次
    std::lock_guard<std::mutex> lk(liveDeletedMtx_);
    liveDeleted_.reset();
    liveDeletedPositions_ = deletedPositions;
    liveDeletedTolMm_ = tolMm;
    liveDeletedDirty_ = !liveDeletedPositions_.empty();
    ++liveDeletedGen_;
    // 登记时刻的融合点数：过滤只对下标小于它的旧点（之后新长出来的点不在删除之列）
    liveDeletedBeforeCount_ = fuse_ ? fuse_->GetFusedPointCount() : 0;
}

void FiveChainAdapter::appendLiveEditExclusions(
    const std::vector<cv::Point3f>& newlyDeletedPositions, float tolMm) {
    if (newlyDeletedPositions.empty()) return;
    std::lock_guard<std::mutex> lk(liveDeletedMtx_);
    liveDeleted_.reset();
    liveDeletedPositions_.insert(liveDeletedPositions_.end(),
                                 newlyDeletedPositions.begin(), newlyDeletedPositions.end());
    if (tolMm > liveDeletedTolMm_ || liveDeletedPositions_.size() == newlyDeletedPositions.size())
        liveDeletedTolMm_ = tolMm;
    liveDeletedDirty_ = true;
    ++liveDeletedGen_;
    liveDeletedBeforeCount_ = fuse_ ? fuse_->GetFusedPointCount() : 0;
}

LaserEditLedger FiveChainAdapter::sealedLaserEditLedger() const {
    std::lock_guard<std::mutex> lk(liveDeletedMtx_);
    return sealedEdits_;
}

bool FiveChainAdapter::downloadFusedAll(std::vector<float>& out) {
    out.clear();
    if (!fuse_) return false;
    const auto ctx = fuse_->GetDeviceContext();
    if (!ctx.d_fusedXyz || ctx.fusedPointCount == 0) return true;
    out.resize(ctx.fusedPointCount * 3);
    const cudaStream_t cs = cv::cuda::StreamAccessor::getStream(dlStream_);
    if (cudaMemcpyAsync(out.data(), ctx.d_fusedXyz, out.size() * sizeof(float),
                        cudaMemcpyDeviceToHost, cs) != cudaSuccess
        || cudaStreamSynchronize(cs) != cudaSuccess) {
        out.clear();
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// sealPendingDeletions — 261206 删除定案（续采时）
// 人工报「删除了那一部分的点后，继续扫描，扫描仪没动，那一部分的点扫描不出来了」：圈选
// 删除只删了三维视图与仓库里的点，融合算子（显存体素哈希）里的体素还在——不动扫描仪重扫，
// 新打的激光点全落进这些「还占着」的体素，被当作重复点，那一块就一直空着（以前「关会话→
// 新开会话」能重扫出来，是因为新会话的融合算子是空的）。现续采时把已删点从融合算子里真正
// 移除（removePoints：设备端压缩，幸存点按原序前移），此前的删除就此定案：
//   · 仓库忘掉已删位置（commitEditExclusions——不放回，此后重扫到的点可正常入仓）；
//   · 进「删除账」：关闭会话的重放只对定案之前的帧排除这些体素格，重扫出来的点是新的；
//   · 暂停前未补的断档缓存丢弃（否则续采后会用旧数据把刚删的体素填上）。
// 静默态调用（暂停排水后：收割线程阻塞在 collect、融合线程空闲）。
// ---------------------------------------------------------------------------
bool FiveChainAdapter::sealPendingDeletions() {
    uint64_t snapGen = 0;
    std::vector<cv::Point3f> positions;
    std::shared_ptr<const fc::FcDeletedPositions> pending =
        ensureLiveDeletedIndex(&snapGen, &positions, nullptr);
    if (!pending || pending->empty()) return false;
    if (!waitDrained(1500)) {
        JMW_LOG_WARN("07-FiveChain",
            "[FiveChainAdapter] 删除定案: 链内未排空——本次不定案（已删位置仍按待定案处理，"
            "下次续采再定案）");
        return false;
    }
    // —— 融合算子里找到这些点（已删位置本身就是融合点的推送副本：距离 0）——
    std::vector<float> cloud;
    if (!downloadFusedAll(cloud)) {
        JMW_LOG_WARN("07-FiveChain",
            "[FiveChainAdapter] 删除定案: 融合云下载失败——本次不定案");
        return false;
    }
    const size_t n = cloud.size() / 3;
    std::vector<uint8_t> keep(n, 1);
    std::vector<uint32_t> remove;
    for (size_t i = 0; i < n; ++i) {
        if (pending->isDeleted(cloud[3 * i], cloud[3 * i + 1], cloud[3 * i + 2])) {
            keep[i] = 0;
            remove.push_back(static_cast<uint32_t>(i));
        }
    }
    if (!remove.empty()) {
        // 设备端压缩（幸存点按原序前移）；与下方下载同一条流——次序天然有保证
        const auto st = fuse_->removePoints(remove, dlStream_);
        if (!st.success) {
            JMW_LOG_WARN("07-FiveChain",
                "[FiveChainAdapter] 删除定案: 融合算子移除失败（{}）——本次不定案", st.message);
            return false;
        }
        // 法线缓存按幸存序重排（缓存是融合点下标的前缀；未覆盖的尾部由下次全量推送按账本补）
        {
            std::vector<uint32_t> remapped;
            remapped.reserve(laserNrmPack_.size());
            const size_t m = std::min(n, laserNrmPack_.size());
            for (size_t i = 0; i < m; ++i)
                if (keep[i]) remapped.push_back(laserNrmPack_[i]);
            laserNrmPack_.swap(remapped);
        }
        // 采集光心账本按幸存序重排：段末下标 → 该段之前的幸存点数（无幸存点的段消失）
        if (harness_) {
            std::lock_guard<std::mutex> lk(harness_->fusedCamMtx_);
            auto& led = harness_->fusedCamLedger_;
            std::vector<std::pair<uint64_t, cv::Vec3d>> remapped;
            remapped.reserve(led.size());
            uint64_t prev = 0, keptSoFar = 0;
            size_t idx = 0;
            for (const auto& e : led) {
                const size_t end = static_cast<size_t>(std::min<uint64_t>(e.first, n));
                while (idx < end) keptSoFar += keep[idx++];
                if (keptSoFar > prev) {
                    remapped.emplace_back(keptSoFar, e.second);
                    prev = keptSoFar;
                }
            }
            led.swap(remapped);
        }
    }
    // 暂停前若有定位断档（断档帧的激光还缓存着没补），续采后跟踪一恢复就会按插值位姿补
    // 融合——定案之前的数据会把刚删的体素用旧点填上：整段丢弃
    if (executor_) executor_->dropGapBuffer();
    const uint64_t watermark = collectorProcessed_.load(std::memory_order_acquire);
    {
        std::lock_guard<std::mutex> lk(liveDeletedMtx_);
        // 复核：定案期间（排水等待可达 1.5s）界面若又同步过（再删/撤销），以新的一份为准继续
        // 留作待定案——本次只定案开头取的快照
        const bool updatedDuringSeal = (liveDeletedGen_ != snapGen);
        if (updatedDuringSeal)
            JMW_LOG_WARN("07-FiveChain",
                "[FiveChainAdapter] 删除定案: 期间待删集有更新（现 {} 个位置）——新的一份留待下次续采定案",
                liveDeletedPositions_.size());
        // 删除账按融合算子的实际体素建格（重放查表须用同一口径）
        sealedEdits_.voxelSizeMm = fuse_
            ? static_cast<double>(fuse_->GetParams().voxelSize) : static_cast<double>(cfg_.voxelSizeMm);
        sealedEdits_.add(positions, watermark, liveDeletedTolMm_);
        if (!updatedDuringSeal) {
            liveDeleted_.reset();
            liveDeletedPositions_.clear();
            liveDeletedDirty_ = false;
            ++liveDeletedGen_;
        } else {
            // 新的一份留着：压缩后下标前移，把「旧点」水位压到当前融合点数
            liveDeletedBeforeCount_ = std::min(liveDeletedBeforeCount_,
                                               fuse_ ? fuse_->GetFusedPointCount() : 0);
        }
    }
    if (warehouse_) warehouse_->commitEditExclusions();
#ifdef JMW_BUILD_CUDA
    // 261212 续采删除定案同步擦除 LiveMesh 内部体素并原地重建干净三角面：
    // 否则按 M 键继续扫描来第 1 帧时，LiveMesh 会把暂停前删掉的那一整团旧三角面重新推回屏幕
    if (liveMeshSession_ && !positions.empty()) {
        std::vector<float> flat;
        flat.reserve(positions.size() * 3);
        for (const auto& p : positions) {
            flat.push_back(p.x);
            flat.push_back(p.y);
            flat.push_back(p.z);
        }
        const size_t erasedVoxels =
            liveMeshSession_->eraseRegions(flat.data(), positions.size(), liveDeletedTolMm_);
        JMW_LOG_WARN("07-FiveChain",
            "[FiveChainAdapter] LiveMesh 删除定案同步: 擦除体素 {} 个，剩余三角面 {}",
            erasedVoxels, liveMeshSession_->lastTriangles());
    }
#endif
    // 261221 二期步骤 2：数据 TSDF 同步擦除被删区域（否则快照里被删面会「复活」：首点算子已把点移除，
    // 但 TSDF 表里的体素还在）。墓碑式擦除，不破探测链；随后的全量推送即按擦除后的表出快照。
    if (tsdf_ && !positions.empty()) {
        std::vector<float> tsdfFlat;
        tsdfFlat.reserve(positions.size() * 3);
        for (const auto& p : positions) {
            tsdfFlat.push_back(p.x);
            tsdfFlat.push_back(p.y);
            tsdfFlat.push_back(p.z);
        }
        const size_t erasedSlots = tsdf_->eraseRegions(tsdfFlat, liveDeletedTolMm_, dlStream_);
        JMW_LOG_WARN("07-FiveChain",
            "[FiveChainAdapter] 数据 TSDF 删除定案同步: 擦除体素 {} 槽（已删位置 {} 个，容差 {}mm，格长 {}mm）",
            erasedSlots, positions.size(), liveDeletedTolMm_, tsdf_->GetVoxelSize());
    }
    renderPushIfDue(true);       // 全量：UI 与仓库收口到压缩后的融合云
    JMW_LOG_WARN("07-FiveChain",
        "[FiveChainAdapter] 删除定案（续采）: 已删位置 {} 个 → 融合算子移除 {} 点（融合云 {} → {} 点）"
        "｜此前的删除不可撤销；重扫到的点按新点入云｜删除账 {} 个位置（只对此前 {} 帧生效）",
        positions.size(), remove.size(), n, fuse_ ? fuse_->GetFusedPointCount() : 0,
        sealedLaserEditLedger().positionCount(), watermark);
    return true;
}

// 等链内排空（暂停排水判据；pauseRealtime 与删除定案共用）：入链帧全部收割完、收割线程
// 回到 collect 等待态、融合线程滞后 Finish 已落地。调用前桥已在暂停（无新帧入链）
bool FiveChainAdapter::waitDrained(int timeoutMs) {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));   // 让过「已过暂停判定、尚未计数」的一瞬
    const auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(timeoutMs)) {
        const uint64_t taken = bridge_->taken.load(std::memory_order_acquire);
        if (collectorProcessed_.load(std::memory_order_acquire) >= taken
            && collectorIdle_.load(std::memory_order_acquire)
            && bridge_->taken.load(std::memory_order_acquire) == taken
            && executor_ && !executor_->fusePending())
            return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return false;
}

FiveChainAdapter::ResumeStats FiveChainAdapter::resumeStats() const {
    ResumeStats s;
    s.paused = bridge_ && bridge_->paused.load();
    s.relockPending = harness_ && harness_->relockPending_.load();
    s.pauseDropped = bridge_ ? bridge_->pausedDropped.load() : 0;
    s.relockFrames = harness_ ? harness_->resumeRelockFrames_.load() : 0;
    s.idRestarts = bridge_ ? bridge_->sessionIds.restarts() : 0;
    {
        std::lock_guard<std::mutex> lk(liveDeletedMtx_);
        s.deletedPositions = liveDeletedPositions_.size();
        s.sealedGroups = sealedEdits_.groupCount();
    }
    return s;
}

// ---------------------------------------------------------------------------
// stopRealtime — 桥停→执行器排水析构→收割 join→终局全量推送
// ---------------------------------------------------------------------------
void FiveChainAdapter::stopRealtime() {
    // 261205 停机互斥（真机第二趟会话崩溃根因之二）：两条停止路径会并发——M 键
    // 停采走事件总线回调（pause→stop→stopRealtime），界面「面片扫描」走 UI 线程
    //（finish_scan→ScanPipeline::stop→stopRealtime 空转返回→pipeline_.reset()）。
    // 后到者不等先到者停完即销毁适配器/融合算子，先到者一侧 fuse 线程尾帧 Finish
    // 访问已销毁对象。互斥后后到者阻塞到先到者停完，销毁必然发生在停机之后。
    std::lock_guard<std::mutex> stopLock(stopMtx_);
    if (!rtActive_.exchange(false)) return;
    // 逐级诊断汇总（真机排障：哪一级断链一眼可见）
    if (harness_) {
        JMW_LOG_WARN("07-FiveChain",
            "[FiveChainAdapter] 链路诊断: CCL失败帧={} CCL组件L累计={} split成功帧={} "
            "ellipse成功帧={} 匹配对累计={} conic有效圆累计={} | 配准 first/flow/fuse/hold/skip="
            "{}/{}/{}/{}/{} | 激光重建点累计={} 融合云={} 点 | 质量门弃帧={} "
            "飞线剪枝点={}(gate={}mm)",
            harness_->diagCclFail_.load(), harness_->diagRoisL_.load(),
            harness_->diagSplit_.load(), harness_->diagEllipse_.load(),
            harness_->diagMatchPairs_.load(), harness_->diagConicValid_.load(),
            harness_->diagRegFirst_.load(), harness_->diagRegFlow_.load(),
            harness_->diagRegFuse_.load(), harness_->diagRegHold_.load(),
            harness_->diagRegSkip_.load(), harness_->diagLaserPts_.load(),
            fuse_->GetFusedPointCount(),
            executor_ ? executor_->zGateDrops() : 0,
            executor_ ? executor_->zLinePruned() : 0,
            executor_ ? executor_->linePlaneGateMm() : 0);
        JMW_LOG_WARN("07-FiveChain",
            "[FiveChainAdapter] 管路由帧数: T(左斜)={} V(右斜)={} C(深孔)={} D(精细)={}",
            bridge_ ? bridge_->tubeFrames_[0].load() : 0,
            bridge_ ? bridge_->tubeFrames_[1].load() : 0,
            bridge_ ? bridge_->tubeFrames_[2].load() : 0,
            bridge_ ? bridge_->tubeFrames_[3].load() : 0);
        // 261103 候选池验尸（丢点定位）：会话结束仍未转正的候选逐个对账——
        // 距最近地图点 >10mm＝真点丢失（复现不足/断档期独见）；<5mm＝既有
        // 点的鬼影（重复簇，丢了无妨）；count=1＝只被见过一次（第二次从未
        // 到来——检出率域）；count≥2 未转正＝半径/时序问题（2mm 内未配上）
        if (!harness_->candidates_.empty()) {
            JMW_LOG_WARN("07-FiveChain",
                "[CAND-AUTOPSY] 发号总数={} 地图={} 点 | 未转正候选 {} 个：",
                harness_->nextGid_, harness_->globalSet_.positions.size(),
                harness_->candidates_.size());
            int ci = 0;
            for (const auto& c : harness_->candidates_) {
                if (++ci > 8) break;   // 日志容量
                double bestD = 1e30;
                for (const auto& g : harness_->globalSet_.positions) {
                    const double dx = c.position.x - g.x;
                    const double dy = c.position.y - g.y;
                    const double dz = c.position.z - g.z;
                    bestD = std::min(bestD, std::sqrt(dx * dx + dy * dy + dz * dz));
                }
                const char* verdict = bestD > 10.0 ? "真点丢失"
                                    : bestD < 5.0  ? "鬼影(近既有)"
                                                   : "边缘";
                JMW_LOG_WARN("07-FiveChain",
                    "[CAND-AUTOPSY] #{} count={} 首见帧={} pos=({:.1f},{:.1f},{:.1f}) "
                    "距最近地图点 {:.1f}mm → {}",
                    ci, c.count, c.firstFrame, c.position.x, c.position.y, c.position.z,
                    bestD, verdict);
            }
        }
    }
    JMW_LOG_INFO("07-FiveChain",
        "[FiveChainAdapter] 实时链停止: 服务 {} 帧（过载跳帧 {}/裁剪 {}）/融合云 {} 点",
        bridge_ ? bridge_->servedFrames.load() : 0,
        bridge_ ? bridge_->skippedTotal.load() : 0,
        bridge_ ? bridge_->cropFrames_.load() : 0,
        fuse_ ? fuse_->GetFusedPointCount() : 0);
    if (bridge_ && bridge_->pausedDropped.load() > 0)
        JMW_LOG_INFO("07-FiveChain",
            "[FiveChainAdapter] 暂停期丢弃 {} 帧（链保活）；续采后由地图配准接续 {} 次",
            bridge_->pausedDropped.load(),
            harness_ ? harness_->resumeRelockFrames_.load() : 0);
    // 261030 崩溃修复（停止竞态——0xC0000005 读 0x748＝collect 在析构中对象上
    // 成员读）：原序「executor_.reset() 先于 collector_.join()」——收割线程可能
    // 正阻塞在 executor_->collect()（chF_ 等待），析构把通道/成员抽走＝UAF。
    // 正序：①桥停（readFrame 速败）②执行器软停（stop 置位＋通道全关——阻塞的
    // collect 解阻塞返回 false）③join 收割线程（含其终局全量推送）④再析构
    if (bridge_) bridge_->stopped.store(true);    // readFrame 速败→墓碑排空
    if (executor_) executor_->requestStop();      // 软停：解阻塞 collect/全部等待者
    if (collector_.joinable()) collector_.join(); // 收割线程先退干净（无人再用执行器）
    if (executor_) {                               // 261206 断档恢复统计留档（F 通道已排空＝补帧已全部发生）
        const auto c = executor_->recoveryCounters();
        recoveryStats_.gapFillFrames = c.gapFillFrames;
        recoveryStats_.gapFillPts = c.gapFillPts;
        recoveryStats_.gapDropSegs = c.gapDropSegs;
        recoveryStats_.gapDropMotionSegs = c.gapDropMotionSegs;
        recoveryStats_.laserCachedFrames = c.laserCachedFrames;
    }
    executor_.reset();                            // 此后析构安全（stopAll 幂等）
    harness_->tsdfOp_ = nullptr;                   // 261221 融合线程已停：断开数据 TSDF 的喂帧口
    harness_->tsdfPending_ = false;
    // 261212 实时三角面预览安全停机：先锁住显存生命期护栏置 alive=false（确保渲染侧
    // 正在执行的 D2D 拷贝完成且不再新起），再停构网线程释放显存。
    // 不在此处 clearLiveMesh()——渲染侧保留已拷好的 OpenGL VBO 继续显示，等全局优化完成后
    // 由终局成品网格一帧原子替换（重置/无终局网格路径在 ScanWorkflow::stop 收尾清场）。
    if (liveMeshSession_) {
        if (liveMeshDevLock_ && liveMeshDevAlive_) {
            std::lock_guard<std::mutex> dlk(*liveMeshDevLock_);
            liveMeshDevAlive_->store(false, std::memory_order_release);
        }
        liveMeshSession_->stop();
        JMW_LOG_INFO("07-FiveChain",
            "[FiveChainAdapter] 实时三角面预览停机: fed={} 帧 tris={} dropped={} (gpu={} direct={})",
            liveMeshSession_->framesFed(), liveMeshSession_->lastTriangles(),
            liveMeshSession_->framesDropped(), liveMeshSession_->isGpuActive(),
            liveMeshSession_->isDirectActive());
        liveMeshSession_.reset();
        liveMeshDevLock_.reset();
        liveMeshDevAlive_.reset();
    }
    if (markerFuseOp_) markerFuseOp_->Clear();
    renderPushIfDue(true);                        // 终局全量（仓库+UI 收口）
    // 261103 FC-RSTAT 终局：会话累计对账（collector 已 join——单线程无并发；
    // calls−gate−empty−del 差值＝无 feed/仓库的早退类）
    fcRstatLog(g_fcRstat, std::chrono::steady_clock::now(), /*final=*/true);
    delete harness_; harness_ = nullptr;
    bridge_.reset();
    retiredSep_.clear();   // 261107 排空后释放退休 mask（在飞帧已无）
}

} // namespace Scanner::pipeline
