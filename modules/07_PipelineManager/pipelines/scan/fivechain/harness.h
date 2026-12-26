// harness.h — fc_executor 兼容层（07 PipelineManager 五链集成 261025）
//
// 沙盒 fc_executor.h include "harness.h"——本文件提供等价的类型/算子/接口
// 声明，使 fc_executor.cpp 无需修改即可在 07 编译。实现由 FiveChainAdapter
// 提供（算子实例/配置/帧源/观测/融合——与沙盒 Harness 逐项对应）。
#pragma once

#include <opencv2/core.hpp>
#include <opencv2/core/cuda.hpp>
#include <cuda_runtime.h>   // G′ 大图（cudaGraph_t/exec/launch）
#include <cstring>          // G′ 签名 memcmp
#include <string>
#include <vector>
#include <memory>
#include <atomic>
#include <mutex>
#include <map>
#include <chrono>           // 261205 配准诊断时序（regDiag* 时间点）
#include <utility>          // 261205 视线法线记账（std::pair）
#include <functional>
#include <nlohmann/json.hpp>

#include <spdlog/spdlog.h>
#include "jmw_logging.h"

#include "pipelines/scan/fivechain/FiveChainAdapter.h"
#include "pipelines/scan/ScanTypes.h"
#include "pipelines/scan/FrameObsAccumulator.h"
#include "pipelines/scan/fivechain/triangle_index.h"
#include "pipelines/scan/fivechain/fc_map_admission.h"   // 标志点地图准入（身份判定＋候选确认，纯函数）
#include "pipelines/scan/fivechain/fc_tracking_recovery.h"   // 定位断档的恢复与补帧（配置＋断档缓存＋位姿插值，纯逻辑）
#include "pipelines/scan/fivechain/fc_weak_map_reanchor.h"   // 261211 弱地图重锚判定（纯逻辑）

// 沙盒算子（Phase 1 已合入主库——同 namespace calib）
#include "scanning/preprocess/mask_separation/laser_markingpoint_mask_separation_cuda.h"
#include "scanning/fusion/laser_cloud_fuse_cuda/laser_cloud_fuse_cuda.h"
#include "scanning/fusion/laser_cloud_tsdf_cuda/laser_cloud_tsdf_cuda.h"   // 261221 数据 TSDF（二期步骤 2）
#include "scanning/laser/laser_match_scan_v3_split/laser_match_scan_v3_split.h"
#include "core/laser/laser_reconstruct/laser_reconstruct_cpu.h"
#include "core/laser/steger_fast/steger_fast.h"
#include "core/laser/undistort_cuda/undistort_points_cuda.h"
#include "core/laser/epipolar_interp_dual/epipolar_interp_dual_cuda.h"
#include "core/laser/flat_center/flat_center.h"
#include "core/laser/laser_extract_zg/laser_extract_zg.h"
#include "core/vision/ccl/region_analyze_cuda.h"
// 标志点链算子（harness.h 的 MarkerOps 消费）
#include "core/marker/image_split/image_split_cpu.h"
#include "core/marker/zernike_edge/zernike_edge_cpu.h"
#include "core/marker/image_merge/image_merge_cpu.h"
#include "core/marker/undistort_cpu/undistort_points_cpu.h"
#include "core/marker/ellipse_fit/ellipse_fit_cpu.h"
#include "core/marker/marker_match/marker_match_cpu.h"
#include "core/marker/epipolar_intersect/epipolar_intersect_cpu.h"
#include "core/marker/edge_match/edge_match_cpu.h"
#include "core/marker/point_reconstruct/point_reconstruct_cpu.h"
#include "core/marker/conic_reconstruct/conic_reconstruct_cpu.h"
#include "core/marker/optical_flow_fuse/marker_optical_flow_fuse_cpu.h"
#include "core/marker/frame_fuse/frame_fuse_cpu.h"
#include "core/scheduler/prev_frame_state.h"

namespace scr {

/// 沙盒 ScrConfig 的 fivechain 节（fc_executor 只消费这些＋ opParams）
struct ScrConfigCompat {
    Scanner::pipeline::FiveChainConfig fivechain;
    struct Runtime {
        int warmupCycles = 0;
        int dumpFullFrames = 0;
        int maxCycles = 0;
        double nominalTemperature = 25.0;
        bool markerOnly = false;
        // 配准链 runtime 参数（沙盒 config runtime 节默认值——对拍同参必需）
        double flowRmseDriftRatio = 10.0;   // 光流误差趋势门倍率（0=关）
        double mintDedupRadiusMm = 5.0;     // 新点发号查重半径（累积漂移口径）
        int fuseSubsetMax = 16;             // 兜底子集装配上限（min 算子上限）
        int fuseMinMatched = 4;             // 261115 用户裁定全链统一 4（撤销同日早前
                                            // 的 4→3）：3 点非共线刚体解位姿质量差，
                                            // 低质位姿帧把同一物理标志点投影进相邻
                                            // 体素＝「同位置多个标志点」显示来源之一；
                                            // 统一 4 后 <4 点帧 hold 不融合（宁缺毋滥）。
                                            // 兜底验收门 matched≥             // 兜底验收门 matched≥
        double fuseMaxRmseMm = 2.0;         // 兜底验收门 rmse<
        // 261027 诊断：hold 帧强制融合（无标志点场景验证激光链——R/T 为上帧
        // 沿用值，仅诊断用，非测量口径）。env JMW_FC_FUSE_ON_HOLD=1 开
        bool fuseOnHold = false;
    } runtime;
    nlohmann::json operators;   // 算子参数覆盖（opParams）

    nlohmann::json opParams(const std::string& name) const {
        if (operators.contains(name)) return operators[name];
        return nlohmann::json::object();
    }
};

/// 帧源周期信息（fc_executor readerLoop 消费——tubeIdx＝激光管奇偶标记）
struct FrameCycleInfo {
    int laserIdx = 0;
    int tubeIdx = 0;   // 261007: 0=T 1=V 2=C 3=D
};

struct FrameSourceCompat {
    /// 沙盒静态周期表（对拍路径预填）——实时路径走 cycleAt 动态求值
    std::vector<FrameCycleInfo> cyclesStatic;
    /// 07 实时桥：idx→周期信息动态求值（帧元数据在 readFrame 时才知）。
    /// fc_executor 三处消费（reader/chain1/chain1b 线程）——桥实现须线程安全
    std::function<FrameCycleInfo(size_t idx)> cycleAt;
    /// cycles[idx] 兼容代理（沙盒源码 h_.src_->cycles[idx] 直下标——双路径分发）
    struct CyclesProxy {
        FrameSourceCompat* fs = nullptr;
        FrameCycleInfo operator[](size_t i) const {
            if (fs == nullptr) return FrameCycleInfo{};
            if (fs->cycleAt) return fs->cycleAt(i);
            return i < fs->cyclesStatic.size() ? fs->cyclesStatic[i] : FrameCycleInfo{};
        }
    };
    CyclesProxy cycles;   // 构造后由拥有方置 cycles.fs = this
    /// readFrame：07 侧由外部逐帧注入（五链适配器桥接 SlotRing→GpuMat）
    std::function<bool(int idx, bool left, cv::Mat& out, std::string& err)> readFrame;
};

} // namespace scr

// 完整定义 CycleProducts（fc_executor 的 FcJob 按值持有——须完整定义）
namespace scr {
struct CycleProductsCompat {
    cv::Mat frameGrayL, frameGrayR;
    calib::LaserMarkingSeparationResult sepL, sepR;
    calib::StegerResult stegerL, stegerR;
    calib::UndistortPointsResult undistCudaL, undistCudaR;
    calib::EpipolarInterpResult interpL, interpR;
    calib::LaserMatchScanResultV3 matchV3;
    calib::LaserReconstructResult recon;
    calib::RegionAnalysisResult cclL, cclR;
    calib::ImageSplitCPUResult splitL, splitR;
    std::vector<calib::ZernikeEdgeCPUResult> zernL, zernR;
    calib::ImageMergeCPUResult mergeL, mergeR;
    calib::StereoUndistortResult undistCpu;
    std::vector<calib::EllipseFitCPUResult> ellL, ellR;
    calib::MarkerMatchCPUResult mm;
    calib::ConicReconstructCPUResult conic;
    calib::MarkerOpticalFlowFuseCPUResult regFlow;
    std::string regSource;
    bool reanchored = false;   // 261211 弱地图重锚：本帧换了世界系（旧地图已弃）——融合
                               //   线程丢断档缓存、收割线程清标志点云与逐帧观测（各线程
                               //   只动自己的状态；帧按序流经各级，此前各帧已处理完）
    double R[9] = {1,0,0,0,1,0,0,0,1};
    double T[3] = {0,0,0};
    // 配准兜底（沙盒 harness.h L91-93 同款）
    bool usedFrameFuse = false;
    bool fuseSlowPath = false;   // 配准兜底 5 帧胜出解来自慢路径（预测失效频率）
    calib::FrameFuseCPUResult regFuse;
    // 261103 fuse 帧观测入链旁路：fuse 路径解算的逐点 globalId（按 conic
    // validCircle 顺序；-1=未关联）——此前 fuse 帧 obs 只记匿名 -1，GBA
    // 全局关联挂不上晚生 id＝「优化后少 3 点」根因（地图 26/链 23 实证）
    std::vector<int> fuseMarkerGids;
    // 【E3】fivechain：1b/chain1 流已排空标记——RLE 帧宿主可见拷出免事件同步
    bool gpuDrained = false;
    // 统计/报告（沙盒 report.csv 字段——fc_executor 的 fuseLoop 写）
    int laserMatched = 0;
    int laserPoints3D = 0;
    // 261029 GBA 激光缓存（D 线重放原料）：本帧激光 3D（设备系 host float xyz
    // 三元组——fuseLoop 在 E 块释放前拷出；空=本帧无激光）。collector 侧转
    // obs 累加器缓存槽（GBA 优化位姿重融合即 D 线激光重放）
    std::vector<float> laserXyzHost;
    double rowResidMedPx = 0.0;
    double dispMedPx = 0.0;
    int markersDetected = 0;
    int markersValid = 0;
    int regMatched = 0;
    // 步骤状态
    std::map<std::string, bool> stepSuccess_;
    std::map<std::string, std:: string> stepError_;
    // 配准诊断
    int flowMatchedDiag = -1;
    double flowRmseDiag = -1.0;
    std::string flowMessageDiag;

    // —— 261025 实时桥帧元数据（07 桥经 onFrameMeta 钩子填；沙盒对拍路径不填）——
    uint64_t metaFrameId = 0;                   // 真实帧号（fc idx≠ring 帧号）
    cv::Matx33d snapR1 = cv::Matx33d::eye(), snapR2 = cv::Matx33d::eye();
    cv::Matx34d snapP1 = cv::Matx34d::eye(), snapP2 = cv::Matx34d::eye();
    cv::Mat snapQ;                              // 4×4 CV_64F（chain2 ReconstructInto 消费）
    double temperature = 0.0;
    bool metaValid = false;                     // false=沙盒路径（算子用构造期标定）
};
} // namespace scr

using CycleProducts = scr::CycleProductsCompat;
namespace Scanner::pipeline { class FcHarnessCompat; }
using Harness = Scanner::pipeline::FcHarnessCompat;

namespace Scanner::pipeline {

/// 沙盒 Harness 的 07 等价体——fc_executor 经 h_ 成员访问的全部接口
/// （算子/帧源/配准/计时/融合/观测——由 FiveChainAdapter 持有实现）
class FcHarnessCompat {
public:
    FcHarnessCompat(FiveChainAdapter& adapter, scr::FrameSourceCompat& src)
        : src_{&src}, adapter_(&adapter) {
        cfg.fivechain = adapter.cfg();
    }

    // —— fc_executor 访问的 Harness 成员（h_.xxx → adapter_/cfg 桥接）——
    scr::ScrConfigCompat cfg_;           // fc_executor.cpp 用 h_.cfg_.fivechain.xxx
    scr::ScrConfigCompat cfg;            // 兼容双名（沙盒源码混用）
    scr::FrameSourceCompat* src_ = nullptr;

    /// 261025 实时桥：读帧成功后逐帧元数据注入钩子（readerLoop 调；沙盒路径空）
    std::function<void(int idx, scr::CycleProductsCompat&)> onFrameMeta;

    // 07 侧标定注入（适配器装配期填——undistG/undistCpu 每帧参数用）
    cv::Mat K1_, D1_, K2_, D2_;
    int imageWidth_ = 0, imageHeight_ = 0;

    // 算子（适配器自持实例）
    calib::LaserMarkingSeparationCUDA* sepLaserL_ = nullptr;
    calib::LaserMarkingSeparationCUDA* sepLaserR_ = nullptr;
    calib::LaserCloudFuseCuda* voxelFuseOp_ = nullptr;
    // 261221 二期步骤 2：数据 TSDF（空＝首点模式）。融合线程在首点算子之后同帧、同位姿、同流喂入；
    // tsdfPending_ 与 fusePending_ 同步起落（首点 Finish 已同步整条 fS_，本算子 Finish 只读计数＋按需降档）
    calib::LaserCloudTsdfCuda* tsdfOp_ = nullptr;
    bool tsdfPending_ = false;

    // 灰度显存环
    std::vector<cv::cuda::GpuMat> d_grayLanesL_, d_grayLanesR_;
    void ensureGrayLanes(int slots) {
        if (static_cast<int>(d_grayLanesL_.size()) >= slots) return;
        d_grayLanesL_.resize(static_cast<size_t>(slots));
        d_grayLanesR_.resize(static_cast<size_t>(slots));
    }
    /// 预分配全部灰度环槽（执行器线程启动前——sep 帧 0 走 CUDA Graph 全局
    /// 捕获，期间任何线程 cudaMalloc 非法（capture Global 禁令）；上传线程
    /// 懒分配后续槽会撞捕获窗——沙盒靠 serialHead 串行头避开，07 直起须显式）
    void preallocGrayLanes(int slots, int rows, int cols) {
        ensureGrayLanes(slots);
        for (int i = 0; i < slots; ++i) {
            if (d_grayLanesL_[static_cast<size_t>(i)].empty())
                d_grayLanesL_[static_cast<size_t>(i)].create(rows, cols, CV_8UC1);
            if (d_grayLanesR_[static_cast<size_t>(i)].empty())
                d_grayLanesR_[static_cast<size_t>(i)].create(rows, cols, CV_8UC1);
        }
    }

    // 标志点链 per-lane 算子容器（fc_executor 建 mkLanes_ 份）
    struct MarkerOps {
        std::unique_ptr<calib::ImageSplitCPU> split;
        std::unique_ptr<calib::ZernikeEdgeCPU> zernike;
        std::unique_ptr<calib::ImageMergeCPU> merge;
        std::unique_ptr<calib::MarkerUndistortCPU> undist;
        std::unique_ptr<calib::EllipseFitCPU> ellipse;
        std::unique_ptr<calib::MarkerMatchCPU> match;
        std::unique_ptr<calib::EpipolarIntersectCPU> epi;
        std::unique_ptr<calib::EdgeMatchCPU> edge;
        std::unique_ptr<calib::PointReconstructCPU> recon;
        std::unique_ptr<calib::ConicReconstructCPU> conic;
    };
    std::vector<std::unique_ptr<MarkerOps>> markerLanes_;
    std::unique_ptr<MarkerOps> makeMarkerOps() {
        auto ops = std::make_unique<MarkerOps>();
        // 双模式（261025 对拍口径）：operators json 非空＝沙盒配方（fromJson 全
        // 参＋构造期矫正系/投影注入——对拍同参）；空＝产线配方（K/D 构造校验＋
        // 真机调参 y_tolerance 6.0/max_points 300）
        const bool sj = !cfg_.operators.empty();
        if (sj) {
            // 【261115 修复】sep 双组基参在此兜底装载（rig/离线路径必经点）——原实现
            // 仅在 startRealtime 装载，未走 startRealtime 的路径下 fc_executor 首帧
            // 组切换 SetParams(sepBase_) 会用「未初始化的算子默认值」覆盖 adapter
            // 构造期注入的 config 参数 → 标志点掩膜垃圾化（实测 bboxSum 146 万 vs
            // 沙盒 3.4 万 px）→ 标志点/激光两链齐崩。真机 startRealtime 后续装载
            // 同值幂等；operators 为空（产线默认配方）不装载、保持原行为。
            try {
                sepBase_ = calib::LaserMarkingSeparationParams::fromJson(
                    cfg_.opParams("mask_separation"));
                sepFine_ = sepBase_;
                if (cfg_.operators.contains("mask_separation_fine"))
                    sepFine_ = calib::LaserMarkingSeparationParams::fromJson(
                        cfg_.operators.at("mask_separation_fine"));
            } catch (const std::exception& e) {
                JMW_LOG_WARN("07-FiveChain",
                    "[FC-MKOPS] sep 双组装载失败（保持现状）: {}", e.what());
            }
            ops->split = std::make_unique<calib::ImageSplitCPU>(
                calib::ImageSplitCPUParams::fromJson(cfg_.opParams("image_split")));
            ops->zernike = std::make_unique<calib::ZernikeEdgeCPU>(
                calib::ZernikeEdgeCPUParams::fromJson(cfg_.opParams("zernike_edge")));
            ops->merge = std::make_unique<calib::ImageMergeCPU>(
                calib::ImageMergeCPUParams::fromJson(cfg_.opParams("image_merge")));
        } else {
            calib::ImageSplitCPUParams sp;
            sp.enableBoundaryCheck = true;
            ops->split = std::make_unique<calib::ImageSplitCPU>(sp);
            ops->zernike = std::make_unique<calib::ZernikeEdgeCPU>();
            ops->merge = std::make_unique<calib::ImageMergeCPU>();
        }
            if (!calib_.K1c.empty() && !calib_.Rext.empty()) {
                JMW_LOG_WARN("07-FiveChain",
                    "[FC-MKOPS] sandbox: K1c.fx={:.4f} cx={:.4f} R1={:.6f} "
                    "P1.fx={:.4f} P1.cx={:.4f} Rext00={:.6f} Rext01={:.6f} "
                    "Tc0={:.4f} Tc1={:.4f} Tc2={:.4f} D1k1={:.8f} D1k2={:.8f} "
                    "K2c.fx={:.4f}（确定性验证）",
                    calib_.K1c.at<double>(0,0), calib_.K1c.at<double>(0,2),
                    calib_.R1.at<double>(0,0),
                    calib_.P1.at<double>(0,0), calib_.P1.at<double>(0,2),
                    calib_.Rext.at<double>(0,0), calib_.Rext.at<double>(0,1),
                    calib_.Tcomp.at<double>(0,0), calib_.Tcomp.at<double>(1,0),
                    calib_.Tcomp.at<double>(2,0),
                    calib_.D1.at<double>(0), calib_.D1.at<double>(1),
                    calib_.K2c.at<double>(0,0));
            // 沙盒配方：fillMarkerUndistortParams(K1c/D1/K2c/D2/Rext/Tcomp/W/H)
            // ＋构造期 SetRectifyMatrices（R1/R2/P1/P2/Q 名义温档）
            calib::MarkerUndistortCPUParams up;
            up.fx1 = calib_.K1c.at<double>(0, 0); up.fy1 = calib_.K1c.at<double>(1, 1);
            up.cx1 = calib_.K1c.at<double>(0, 2); up.cy1 = calib_.K1c.at<double>(1, 2);
            up.fx2 = calib_.K2c.at<double>(0, 0); up.fy2 = calib_.K2c.at<double>(1, 1);
            up.cx2 = calib_.K2c.at<double>(0, 2); up.cy2 = calib_.K2c.at<double>(1, 2);
            const double* d1v = calib_.D1.ptr<double>(0);
            const double* d2v = calib_.D2.ptr<double>(0);
            up.k1_1 = d1v[0]; up.k2_1 = d1v[1]; up.p1_1 = d1v[2]; up.p2_1 = d1v[3]; up.k3_1 = d1v[4];
            up.k1_2 = d2v[0]; up.k2_2 = d2v[1]; up.p1_2 = d2v[2]; up.p2_2 = d2v[3]; up.k3_2 = d2v[4];
            for (int i = 0; i < 9; ++i) up.R[i] = calib_.Rext.at<double>(i / 3, i % 3);
            for (int i = 0; i < 3; ++i) up.T[i] = calib_.Tcomp.at<double>(i, 0);
            up.imageWidth = imageWidth_;
            up.imageHeight = imageHeight_;
            ops->undist = std::make_unique<calib::MarkerUndistortCPU>(up);
            ops->undist->SetRectifyMatrices(calib_.R1, calib_.R2, calib_.P1, calib_.P2,
                                            calib_.Q);
        } else if (!K1_.empty() && !K2_.empty()) {
            // 产线配方：K/D 构造（矫正系每帧 SetRectifyMatrices 注入）
            calib::MarkerUndistortCPUParams mp;
            auto atOr = [](const cv::Mat& m, int i) {
                return m.total() > static_cast<size_t>(i)
                    ? m.at<double>(i) : 0.0;
            };
            mp.fx1 = K1_.at<double>(0, 0); mp.fy1 = K1_.at<double>(1, 1);
            mp.cx1 = K1_.at<double>(0, 2); mp.cy1 = K1_.at<double>(1, 2);
            mp.fx2 = K2_.at<double>(0, 0); mp.fy2 = K2_.at<double>(1, 1);
            mp.cx2 = K2_.at<double>(0, 2); mp.cy2 = K2_.at<double>(1, 2);
            mp.k1_1 = atOr(D1_, 0); mp.k2_1 = atOr(D1_, 1);
            mp.p1_1 = atOr(D1_, 2); mp.p2_1 = atOr(D1_, 3); mp.k3_1 = atOr(D1_, 4);
            mp.k1_2 = atOr(D2_, 0); mp.k2_2 = atOr(D2_, 1);
            mp.p1_2 = atOr(D2_, 2); mp.p2_2 = atOr(D2_, 3); mp.k3_2 = atOr(D2_, 4);
            mp.imageWidth = imageWidth_;
            mp.imageHeight = imageHeight_;
            ops->undist = std::make_unique<calib::MarkerUndistortCPU>(mp);
        } else {
            ops->undist = std::make_unique<calib::MarkerUndistortCPU>();
        }
        if (sj) {
            ops->ellipse = std::make_unique<calib::EllipseFitCPU>(
                calib::EllipseFitCPUParams::fromJson(cfg_.opParams("ellipse_fit")));
            ops->match = std::make_unique<calib::MarkerMatchCPU>(
                calib::MarkerMatchCPUParams::fromJson(cfg_.opParams("marker_match")));
        } else {
            ops->ellipse = std::make_unique<calib::EllipseFitCPU>();
            calib::MarkerMatchCPUParams mmp;
            mmp.y_tolerance = 6.0f;
            mmp.max_points = 300;
            ops->match = std::make_unique<calib::MarkerMatchCPU>(mmp);
        }
        ops->epi = std::make_unique<calib::EpipolarIntersectCPU>();
        ops->edge = std::make_unique<calib::EdgeMatchCPU>();
        ops->recon = std::make_unique<calib::PointReconstructCPU>();
        ops->conic = std::make_unique<calib::ConicReconstructCPU>(
            sj ? calib::ConicReconstructCPUParams::fromJson(
                     cfg_.opParams("conic_reconstruct"))
               : calib::ConicReconstructCPUParams{});
        if (!calib_.P1.empty() && !calib_.P2.empty()) {
            // 沙盒口径：构造期投影注入（K1=P1 左 3×3/K2=P2 左 3×3/C2=−K2⁻¹·t2）
            // ——实时路径每帧 SetProjectionMatrices 覆盖（metaValid 时）
            cv::Matx33d cK1 = cv::Matx33d::eye(), cK2 = cv::Matx33d::eye();
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) {
                    cK1(r, c) = calib_.P1.at<double>(r, c);
                    cK2(r, c) = calib_.P2.at<double>(r, c);
                }
            const cv::Vec3d cT2(calib_.P2.at<double>(0, 3), calib_.P2.at<double>(1, 3),
                                calib_.P2.at<double>(2, 3));
            const cv::Vec3d cC2 = -(cK2.inv() * cT2);
            ops->conic->SetProjectionMatrices(cK1, cK2, cC2);
        }
        return ops;
    }

    // 激光链前段/v3
    std::unique_ptr<calib::LaserMatchScanSplitGpuV3> splitGpu_;
    // 261007 交叉扫描：四表位（T左斜/V右斜/C深孔/D精细）
    std::shared_ptr<const calib::LaserPlaneMapTempTable> tableOdd_;   // tube 0 (T)
    std::shared_ptr<const calib::LaserPlaneMapTempTable> tableEven_;  // tube 1 (V)
    std::shared_ptr<const calib::LaserPlaneMapTempTable> tableC_;     // tube 2 (C 深孔)
    std::shared_ptr<const calib::LaserPlaneMapTempTable> tableD_;     // tube 3 (D 精细)

    /// 按管索引取表（tubeIdx: 0=T 1=V 2=C 3=D；越界回退 tableOdd_）
    const std::shared_ptr<const calib::LaserPlaneMapTempTable>& tableFor(int tubeIdx) const {
        switch (tubeIdx) {
            case 0: return tableOdd_;
            case 1: return tableEven_;
            case 2: return tableC_;
            case 3: return tableD_;
            default: return tableOdd_;
        }
    }

    // 261007 参数跟帧走：per-tube v3 匹配参数（新机四管线间距实测与
    // cascade_spacing_px=36.9 旧机标定值全不匹配——T 61~87 / V 39~62 /
    // D 68~108px；D 管 CMTT 对极残差 6.4px 需独立 match_threshold）。
    // fc_executor 构造期从基础包派生填 4 份，逐帧与 tableFor 同步切换。
    // ⚠ T/V 共用同值（组 0）：面片模式 T/V 逐帧交替，若 0/1 参数不同则
    // 每帧 SetParams→算子 warmup 每帧归零→buffer 重分配竞态崩溃（261107
    // 0xC0000005 实证）。组切换（模式级）才 SetParams。
    calib::LaserMatchScanParamsV3 v3TubeParams_[4];
    const calib::LaserMatchScanParamsV3& v3ParamsFor(int tubeIdx) const {
        return (tubeIdx >= 0 && tubeIdx < 4) ? v3TubeParams_[tubeIdx]
                                             : v3TubeParams_[0];
    }
    /// 参数组（0=T/V 斜线共用 / 1=C 基础 / 2=D 精细）——组变才换参
    static int v3ParamGroupOf(int tubeIdx) {
        return (tubeIdx == 3) ? 2 : (tubeIdx == 2) ? 1 : 0;
    }
    std::atomic<int> v3ParamGroup_{-1};

    // 261107 双组前段参数：细线组（T/V/C——json 基准）vs 宽带组（D 精细
    // ——json *_fine 节覆盖）。竖带 30~100px 与细线 4~7px 的 mask/steger
    // 参数无法全局兼容（45+120 噪声淹没细线 / 150+8 杀宽带），组变才切。
    calib::LaserMarkingSeparationParams sepBase_, sepFine_;
    calib::StegerParams stgBase_, stgFine_;
    calib::FlatCenterParams flatBase_, flatFine_;
    std::atomic<int> frontParamGroup_{-1};
    std::atomic<int> frontParamGroupStg_{-1};   // steger/flat 组缓存（与 mask 独立）
    // 261107 退休列表：组变换参＝重建实例（SetParams 在飞竞态、waitForCompletion
    // 死 marker 图——两难取重建）；旧实例延迟到 harness 析构（在飞帧持旧 buffer 安全）
    std::vector<std::unique_ptr<calib::StegerExtractorFast>> retiredStg_;
    std::vector<std::unique_ptr<calib::FlatCenterExtractor>> retiredFlat_;
    /// mask 双眼重建回调（adapter 注入——sep 所有权在 adapter sepL_/sepR_；
    /// executor 组变触发；旧实例移入 adapter 退休列表延寿）
    std::function<void(bool fine)> rebuildSep_;

    // 融合流指针（fc_executor 写入——fuse 共用）
    cv::cuda::Stream* fcFuseStreamPtr_ = nullptr;

    // 计时（沙盒 timeBegin/timeEnd——CycleProducts 版本，07 侧 noop）
    void timeBegin() {}
    void timeEnd(const std::string&, scr::CycleProductsCompat&, bool, bool) {}
    void setStepOk(scr::CycleProductsCompat& p, const std::string& step, bool ok) {
        (void)p; (void)step; (void)ok;
    }
    bool stepOk(const std::string&, bool def = true) const { return def; }
    bool stepOk(scr::CycleProductsCompat& p, const char* def = nullptr) {
        (void)p; (void)def; return true;
    }
    void fail(const std::string& step, scr::CycleProductsCompat& p, const std::string& msg) {
        (void)p;
        JMW_LOG_WARN("07-FiveChain", "[fivechain] step fail: {} — {}", step, msg);
    }

    // 激光链算子集（fc_executor 直接访问 h_.laserOps_——沙盒 Harness 同名）
    // 分眼实例（沙盒 stegerL_/stegerR_/flatL_/flatR_ 语义——flat 延迟模式的
    // 设备计数器是实例私有，两眼共用会混计数→interp 计数虚高→v3 匹配崩塌）
    struct LaserOps {
        std::unique_ptr<calib::StegerExtractorFast> stegerL_;
        std::unique_ptr<calib::StegerExtractorFast> stegerR_;
        std::unique_ptr<calib::FlatCenterExtractor> flatL_;
        std::unique_ptr<calib::FlatCenterExtractor> flatR_;
        // 261107 终版：D 精细行模式（质心）专用实例——scanAxis 切换不能走
        // SetParams（单实例 1↔0 轴向切换图/缓冲错乱＝OpenCV 异常实证）；
        // 双实例纯选路零切换（flatRowL_/R_ 恒 scanAxis=1，flatL_/R_ 恒列模式）
        std::unique_ptr<calib::FlatCenterExtractor> flatRowL_;
        std::unique_ptr<calib::FlatCenterExtractor> flatRowR_;
        // 261212 ZG 语义激光提取（operators.laser_extractor.mode="zg" 时装配，缺省 flat 零回归）
        std::unique_ptr<calib::ZgLaserExtractor> zgL_;
        std::unique_ptr<calib::ZgLaserExtractor> zgR_;
        std::unique_ptr<calib::ZgLaserExtractor> zgFineL_;
        std::unique_ptr<calib::ZgLaserExtractor> zgFineR_;
        // 双实例（沙盒 undistCudaL_/undistCudaR_ 语义）：离线＝构造期 L/R 参；
        // 实时＝每帧 SetParams（metaValid 分支）
        std::unique_ptr<calib::UndistortPointsCuda> undistGL_;
        std::unique_ptr<calib::UndistortPointsCuda> undistGR_;
        std::unique_ptr<calib::EpipolarInterpDualCuda> interpL_;
        std::unique_ptr<calib::EpipolarInterpDualCuda> interpR_;
        // 261212 本帧 submitLaserFront 实际提交的延迟提取器种类：0=flat, 1=zg, 2=zgFine, 3=flatRow(精细D帧)
        int lastDeferredKind_ = 0;
        // 261212 提速项②：缓存上一帧注入 undistGL_/undistGR_ 的温补矫正矩阵——温档未变时
        // 跳过 SetParams()（原每帧无条件 SetParams 重置 warmup 并同步显卡浪费 12~13ms/帧）
        bool undistSnapValid_ = false;
        cv::Matx33d undistSnapR1_{}, undistSnapR2_{};
        cv::Matx34d undistSnapP1_{}, undistSnapP2_{};
        // 261212 1b GPU 细分耗时事件（零额外同步：仅在 evD_ 排水后查询 elapsed，析构释放）
        cudaEvent_t evExt0_ = nullptr, evExt1_ = nullptr, evUnd1_ = nullptr, evInt1_ = nullptr;
        // 261212 ZG 双目并行辅助流与事件（左目走 ls，右目走 zgStreamR_，事件前后汇合，结果逐位不变）
        cv::cuda::Stream zgStreamR_{cudaStreamNonBlocking};
        cudaEvent_t evZgFork_ = nullptr, evZgJoin_ = nullptr;
        bool evTimingOk_ = false;
        long long lastGpuExtUs_ = -1, lastGpuUndUs_ = -1, lastGpuIntUs_ = -1;
        ~LaserOps() {
            if (evExt0_) cudaEventDestroy(evExt0_);
            if (evExt1_) cudaEventDestroy(evExt1_);
            if (evUnd1_) cudaEventDestroy(evUnd1_);
            if (evInt1_) cudaEventDestroy(evInt1_);
            if (evZgFork_) cudaEventDestroy(evZgFork_);
            if (evZgJoin_) cudaEventDestroy(evZgJoin_);
        }
    };
    LaserOps laserOps_;
    // 261212 激光中心提取器选路（operators.laser_extractor.mode："flat" | "zg" | "steger"；默认 "flat"）
    std::string extractorMode_ = "flat";

    // 沙盒激光链前段提交/收尾（v3 前段延迟执行；签名＝沙盒 6 参数全）
    int submitLaserFront(LaserOps& L, scr::CycleProductsCompat& p, bool record,
                          int tubeIdx, int laneIdx, cv::cuda::Stream& ls);
    void finishLaserFront(LaserOps& L, scr::CycleProductsCompat& p, bool record,
                          int frontKind);

    // 标志点链 CPU 运行（沙盒 runMarkerChainRuns——RLE 行程驱动 CCL CPU 版）
    void runMarkerChainRuns(scr::CycleProductsCompat& p, bool record,
                           std::unique_ptr<MarkerOps>& ops,
                           const std::vector<int>& rleL, int nL,
                           const std::vector<int>& rleR, int nR,
                           int cols, int rows);
    void runMarkerChainCore(scr::CycleProductsCompat& p,
                            std::unique_ptr<MarkerOps>& ops);

    // 配准（沙盒 runRegistration——2 参签名）
    // 261205 配准连贯性诊断：runRegistration 现为薄包装（诊断观测，见 RegFuseDiag）
    // → runRegistrationImpl（原函数体；判定逻辑逐字未动，只插入诊断赋值）
    void runRegistration(scr::CycleProductsCompat& p, bool record);
    void runRegistrationImpl(scr::CycleProductsCompat& p, bool record);
    // 261211 弱地图重锚（config tracking_recovery.weakMapReanchor，缺省关）：首帧只锁进很少
    // 标志点后重定位死锁。runRegistrationPass＝原函数体；runRegistrationImpl 在本帧判 hold
    // 后询问 weakMapReanchorReason——条件满足则清空地图状态、当前帧重走一遍 pass（＝首帧
    // 建图，新世界系），不成立原样还原。判定见 fc_weak_map_reanchor.h
    void runRegistrationPass(scr::CycleProductsCompat& p, bool record);
    std::string weakMapReanchorReason(const scr::CycleProductsCompat& p) const;
    void regDiagBegin(scr::CycleProductsCompat& p, std::chrono::steady_clock::time_point t0);
    void regDiagEnd(scr::CycleProductsCompat& p, std::chrono::steady_clock::time_point t0,
                    const calib::PrevFrameState& prevSnap);
    void regDiagFlowProbe(const calib::PrevFrameState& prev,
                          const std::vector<cv::Point3d>& cur,
                          const std::vector<cv::Vec3d>& curN);
    void regDiagLogConfig();

    // prevState（光流链帧间状态——fc_executor/配准共用）
    calib::PrevFrameState prevState_;
    // 光流配准算子（runRegistration 消费——构造期创建）
    std::unique_ptr<calib::MarkerOpticalFlowFuseCPU> flowOp_;

    // ========================================================================
    // 【G′·三合一大图】261103 自 fullgpu 移植——1b 段（flat 延迟块＋undistort＋
    // interp scan+link）单图捕获/发射。暖机 2 帧走常规路径→第 3 帧捕获→
    // 稳态签名校验通过即 graphLaunch（省 ~28 launch/帧）。epoch 签名任一
    // 实例变化（SetParams/缓冲扩容）→毁图重捕。env JMW_NOGRAPH=1 或
    // JMW_1BBIGGRAPH=0 关闭。
    // ========================================================================
    struct FrontBigGraph {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        int warm = 0;
        bool disabled = false;
        int attempts = 0;
        struct Sig {                      // 全 POD 无 padding，memcmp 签名用
            uint64_t epFlatL, epFlatR, epUndL, epUndR, epIntL, epIntR;
            int rows, cols, nbands;
        };
        Sig sig{};
        bool sigValid = false;
        void destroy() {
            if (exec) { cudaGraphExecDestroy(exec); exec = nullptr; }
            if (graph) { cudaGraphDestroy(graph); graph = nullptr; }
            sigValid = false;
        }
    };
    FrontBigGraph bigGraph_;
    /// 大图提交（deferred 分支专用。返回 true＝提交完成（p.* 已填）；
    /// false＝本帧走常规路径（warm<2 或捕获/发射失败）
    bool trySubmitBigGraph_(LaserOps& L, scr::CycleProductsCompat& p,
                            const cv::cuda::GpuMat& gL, const cv::cuda::GpuMat& gR,
                            cv::cuda::Stream& ls);

    // ========================================================================
    // 261025 对拍补全：配准三级降级状态机（沙盒 harness.h L317-348 同款——
    // 光流 → frame_fuse 兜底【快路径视野捞点/慢路径三角索引全库投票】→ hold）
    // ========================================================================
    calib::GlobalMarkerSet globalSet_;          // 全局标志点地图（transform 累积，globalId 去重）
    std::map<int, size_t> globalIndexById_;     // gid → 库下标
    int nextGid_ = 0;                           // 会话新点发号计数（光流/兜底共用）
    bool gridBoardRejected_ = false;            // 规则网格板检测锁存（裁决硬拒）
    std::vector<double> flowRmseBaseline_;      // 光流误差趋势门基线（前 50 成功帧）
    double flowRmseBaselineMed_ = -1.0;
    int holdStreak_ = 0;                        // 连续 hold 帧数（捞点半径自适应＋停手门）
    // 【261115 配准超时恢复】上次配准成功（flow/fuse）的时刻——超 3s 未成功时
    // 自动重置 holdStreak（恢复 fuse 快+慢路径每帧尝试），防止 long hold 期
    // fuse 被节流到每 3 帧一次导致"等了好久"。
    std::chrono::steady_clock::time_point lastRegSuccessTime_{};
    size_t libVersion_ = 1;                     // 库写入递增版本（索引脏标记）
    std::unique_ptr<scr::TriangleLibraryIndex> libIndex_;   // 慢路径全库三角索引
    size_t libIndexVersion_ = 0;                // 索引对应库版本
    int lastIndexRebuildCycle_ = -1;            // 上次索引重建帧号
    double lastNormalOpposeRatio_ = 0.0;        // 上帧法线反对占比（诊断）
    // 候选池（新点先观察，连续 N 次重观测位置一致才转正入图——防瞬态假点；N＝env
    // JMW_FC_PROMOTE 缺省 2，半径与清理规则见 fc_map_admission.h）。仅帧间跟踪收编路径
    //（adoptRegistration）使用；重定位（fuse）路径对新点首见即发号、不看不动本池（原有行为）。
    std::vector<fc::FcCandidate> candidates_;

    // 261206 定位断档的恢复与补帧（config tracking_recovery；全缺省关＝行为逐位不变）。
    // 会话启动时自 cfg_.operators 读一次（FiveChainAdapter::startRealtime 在算子参数源
    // 应用之后）。relockEveryFrame 在 runRegistrationImpl 消费；gapFill／laserReplay 由
    // fc_executor fuseLoop 自行读同一份配置。
    fc::FcTrackingRecovery recovery_;
    int fuseFailDumps_ = 0;                   // 诊断：重定位失败落盘份数（上限 recovery_.fuseFailDump）
    // 261206 会话内续采（config session_resume.keepChainAlive）：续采后首帧起只认对地图的
    // 配准——暂停期间设备可能被移动，帧间光流的上帧状态已过期；对地图配准成功一次即清
    //（runRegistrationImpl 的 fuseOk 分支）。FiveChainAdapter::resumeRealtime 置位、
    // resumeStats 读（均经 stopMtx_ 串行；配准线程只做 exchange/load）
    std::atomic<bool> relockPending_{false};
    std::atomic<uint64_t> resumeRelockFrames_{0};   // 续采后由地图配准接续的次数
    // 断档补帧回执：融合线程补完一帧 → 观测累加器记下插值位姿并计入激光重放
    //（实现见 FiveChainAdapter.cpp：转 adapter_->obs().markGapFilled）
    void noteGapFilled(uint64_t frameId, const cv::Matx33d& R, const cv::Vec3d& T);
    // 261206 诊断：最后一次地图重定位的算子原话（runRegistrationImpl 写、regDiagEnd 出线，同线程）
    std::string lastFuseMsg_;
    // 261206 诊断落盘：重定位失败现场（当前点＋地图子集的位置/法线/来源＋各路径算子原话）
    void dumpFuseFail_(const scr::CycleProductsCompat& p, const calib::MarkerPointSet& cur,
                       const std::string& curSrc, const std::vector<int>& sel,
                       const std::vector<int>& sel2, const std::string& msgs);
    // 兜底算子＋参数（frame_fuse——json 装配；生产实时亦建兜底＝断链自愈）
    calib::FrameFuseCPUParams fuseParams_;
    std::unique_ptr<calib::FrameFuseCPU> fuseOp_;
    // CCL 门限（沙盒 config ccl 节默认：800/30000/0——runMarkerChainRuns 消费）
    int cclMinArea_ = 800, cclMaxArea_ = 30000, cclTopX_ = 0;
    // 261212 假 ROI 宽松预筛（config ccl.roiPreFilter，默认关＝零回归）：
    // 进 Zernike/RANSAC 椭圆拟合前跳过明显非圆大反光斑或细长激光残条
    bool cclRoiPreFilter_ = false;
    int cclRoiMinExtent_ = 8;
    int cclRoiMaxExtent_ = 100;
    double cclRoiMaxAspect_ = 3.5;

    // —— 261027 真机诊断：标志点链/配准逐级计数（stopRealtime 汇总日志）——
    std::atomic<long> diagCclFail_{0};      // CCL 失败/无组件帧
    std::atomic<long> diagRoisL_{0};        // CCL 组件数累计（L）
    std::atomic<long> diagSplit_{0};        // split 成功帧
    std::atomic<long> diagEllipse_{0};     // ellipse 成功帧（detected>0）
    std::atomic<long> diagMatchPairs_{0};  // 双目匹配对累计
    std::atomic<long> diagConicValid_{0};  // conic 有效圆累计
    std::atomic<long> diagRegFirst_{0}, diagRegFlow_{0}, diagRegFuse_{0};
    std::atomic<long> diagRegHold_{0}, diagRegSkip_{0};
    std::atomic<long> diagRegReanchor_{0};    // 261211 弱地图重锚次数
    std::atomic<long> diagLaserPts_{0};    // 激光重建点累计（chain2 产出）

    // ========================================================================
    // 【261205 配准连贯性诊断】真机面片扫描「点云成批出现」根因调查（人工指令
    // 「看看需要增加哪些 log 去调查，加好了重复测试」）——纯观测，零行为改动：
    //   [FC-REGCFG]  每会话一条（reg 线程首帧）——生效门限（config 值≠运行时值：
    //                光流算子默认 normalAngleThresh=15 而产线装配覆盖为 45）
    //   [FC-REGDIAG]  逐帧（reg 线程）：标志点链逐级计数＋conic 拒因直方、图像
    //                亮度/饱和、光流算子结果＋07 门＋四门探针（按算子门限镜像
    //                重算——算子只报「配到几个」不报「哪道门刷掉的」）、兜底
    //                快/慢路径结果与拦截门、帧间隔
    //   [FC-REGSUM]   每秒窗口（collector 线程）：regSource/断链级/光流失门/
    //                兜底拦截门/ det·valid 直方/激光点去向（融合 vs 丢弃）/
    //                融合云增量/桥跳帧
    // env JMW_FC_REGDIAG：0=关；1（缺省）=非成功帧或迁移帧且限频 ≥200ms（≤5 行/s）；
    //   2=逐帧不限频（短时定向测试用，130fps≈80KB/s）。
    // 线程契约：regFuseDiag_/rd* 仅 reg 线程写；collector 只 load（会话累计计数，
    //   窗口值＝本次快照−上次快照，不复位＝无读改写竞争）。
    // ========================================================================
    // 标志点链断链级（mkStage；[FC-REGSUM] mk 直方下标同序）
    enum RdMkStage { kRdMkNoMask = 0, kRdMkCcl, kRdMkSplit, kRdMkZernike, kRdMkMerge,
                     kRdMkUndist, kRdMkEllipse0, kRdMkMatch, kRdMkPair0, kRdMkConic0,
                     kRdMkOk, kRdMkStageCount };
    // 光流未采纳原因（0=未定——无上帧状态/诊断关闭时留 0；直方下标同序）
    // 261206 kRdFlowResume：续采后只认地图配准、跳过帧间光流的帧（见 fc_session_resume.h）
    enum RdFlowGate { kRdFlowNone = 0, kRdFlowAdopt, kRdFlowOpFail, kRdFlowFew,
                      kRdFlowJump, kRdFlowDrift, kRdFlowResume, kRdFlowGateCount };
    // 光流四门探针主流失门（累计配对数跌幅最大者）
    enum RdFlowLoss { kRdLossNone = 0, kRdLossDist, kRdLossNormal, kRdLossGid,
                      kRdLossLib, kRdLossCount };
    // 兜底拦截门（fuseBlock 帧级；快/慢路径单路 block 同码表，0=该路过）
    enum RdFuseBlock { kRdFuseOk = 0, kRdFuseNoPre, kRdFuseNormOpp, kRdFuseThrottle,
                       kRdFuseSel, kRdFuseOpFail, kRdFuseFew, kRdFuseRmse,
                       kRdFuseJump, kRdFuseExc, kRdFuseBlockCount };
    static constexpr int kRdHistN = 16;    // det/valid 直方桶数（末桶=≥15）
    static constexpr int kRdDtBinN = 6;    // reg 帧间隔桶：<10/10-20/20-40/40-80/80-160/≥160ms
    struct RegFuseDiag {
        // —— 标志点链逐级（自本帧产物读取；marker 车道线程不写本结构）——
        int cclL = 0, cclR = 0;                 // CCL 组件数
        int splitL = 0, splitR = 0;             // split 子图数
        int zernL = 0, zernR = 0;               // zernike 结果数
        int mergeL = 0, mergeR = 0;             // merge 组数
        int undL = 0, undR = 0;                 // 矫正组数
        int ellL = 0, ellOkL = 0, ellR = 0, ellOkR = 0;   // 椭圆拟合 尝试/成功
        int ellInL = 0, ellTotL = 0, ellInR = 0, ellTotR = 0;   // 椭圆拟合内点累计/边缘点累计
        int pairs = 0;                          // 双目配对数
        int det = 0, valid = 0;
        int conicFail[calib::kFailReasonCount] = {0};     // conic 拒因直方（本帧）
        int conicComp = 0;                      // 同左竞争落败（本身有效但让位）对数
        int mkStage = 0;                        // 断链级（RdMkStage）
        // —— 图像（16px 网格抽样）——
        float meanL = 0.f, meanR = 0.f;         // 灰度均值
        float satL = 0.f, satR = 0.f;           // 饱和占比%（像素值≥250）
        // —— 光流：算子结果＋07 门＋四门探针 ——
        int   opMatched = 0;                    // 算子 getMatchedCount
        int   opSuccess = 0;
        float opRmse = -1.f;
        int   flowGate = 0;                     // RdFlowGate（impl 内标注 jump/drift/adopt）
        bool  probeOn = false;                  // 探针已算（flow 未采纳且上帧状态非空）
        int   curN = 0, prevN = 0, prevGidN = 0;
        int   nearLt2 = 0, nearLt4 = 0, nearLt8 = 0;    // 当前点「最近上帧点距」<2/<4/<8mm 的点数
        float nearMin = -1.f, nearMed = -1.f, nearMax = -1.f;   // 最近上帧点距分布（mm）
        float nearCont = -1.f;               // 「延续点」（最近上帧点距 <50mm）的最近距中位＝帧间位移量级
        int   gDist = 0, gNorm = 0, gGid = 0, gLib = 0, gLibMap = 0;   // 贪心一对一配对过 门限/＋法线/＋编号/＋地图守卫 的累计数（gLibMap＝地图守卫按 gid→下标反查表口径）
        int   flowLoss = 0;                     // RdFlowLoss（主流失门）
        // —— 兜底 frame_fuse ——
        float normOpp = -1.f;                   // 法线反对占比%（-1=未评估）
        int   fastTried = 0, slowTried = 0;
        int   fastSel = 0, fastMatched = 0, slowSel = 0, slowMatched = 0;
        int   fastCorr = 0, slowCorr = 0;    // 算子原始对应点数（RANSAC 前）
        float fastRmse = -1.f, slowRmse = -1.f;
        int   fastBlock = 0, slowBlock = 0;     // 单路拦截门（RdFuseBlock；0=该路过）
        int   fuseBlock = 0;                    // 帧级兜底拦截门
        // —— 时序/状态 ——
        float dtMs = -1.f;                      // 距上一帧配准调用（墙钟）
        float sinceOkMs = -1.f;                 // 距上次配准成功
        int   frameGap = 0;                     // 距上次配准成功帧的 fc 帧数
        uint64_t fid = 0;                       // 设备帧号（0=无元数据）
        int   fidGap = 0;                       // 距上一配准帧的设备帧号差（>1＝桥跳帧）
        int   holdStreak = 0;
        int   libSize = 0;                      // 全局地图点数
    };
    RegFuseDiag regFuseDiag_;                                  // 本帧诊断（reg 线程私有）
    bool regCfgLogged_ = false;                                // [FC-REGCFG] 每会话一条
    int  regDiagLastSrc_ = -1;                                 // 上帧 regSource 码（迁移判定）
    std::chrono::steady_clock::time_point regDiagLastLog_{};   // 上条 [FC-REGDIAG] 时刻（限频）
    std::chrono::steady_clock::time_point regDiagLastCall_{};  // 上帧配准调用时刻
    uint64_t regDiagOkCycle_ = 0;                              // 上次配准成功帧的 fc idx
    uint64_t regDiagLastFid_ = 0;                              // 上一配准帧的设备帧号
    // —— 会话累计（reg 线程 fetch_add；collector 快照差分出窗口）——
    std::atomic<long> rdSrc_[5]{0, 0, 0, 0, 0};                // [first, flow, fuse, hold, skip]
    std::atomic<long> rdMk_[kRdMkStageCount]{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    std::atomic<long> rdFlowGate_[kRdFlowGateCount]{0, 0, 0, 0, 0, 0, 0};
    std::atomic<long> rdFlowLoss_[kRdLossCount]{0, 0, 0, 0, 0};
    std::atomic<long> rdFuseBlock_[kRdFuseBlockCount]{0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    std::atomic<long> rdDet_[kRdHistN]{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    std::atomic<long> rdValid_[kRdHistN]{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    std::atomic<long> rdDt_[kRdDtBinN]{0, 0, 0, 0, 0, 0};
    std::atomic<long> rdConicFail_[calib::kFailReasonCount]{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    std::atomic<long> rdCalls_{0};
    std::atomic<long> rdMeanLx10_{0};                          // Σ meanL×10（窗口均值用）
    std::atomic<long> rdSatFrames_{0};                         // 左图饱和占比≥30% 的帧数
    std::atomic<long> rdConicComp_{0};                         // 竞争落败对累计

    // ========================================================================
    // 【261205 激光点视线法线（头灯着色原料）】人工定义：激光点的法线＝该点与
    // 左相机光心的连线（采集视线）。激光点在设备系以左相机光心为原点，经位姿
    // (R,T) 入世界系后视线＝normalize(q − T)，故只需记下「每个融合点是相机在
    // 哪个位置扫到的」。融合点下标顺序追加：fuseLoop 每帧融合完成即落账一段
    // [上次末, 本次末) ← 该帧 T。纯记账——不改融合结果、不进仓库。
    //   写者：fuse 线程（noteFusedEnqueue/noteFusedFinished）；读者：collector
    //   线程（FiveChainAdapter::laserNormalsCacheUpdate，锁内整体拷出）。
    // ========================================================================
    std::mutex fusedCamMtx_;                                        // 账本互斥（追加 O(1)）
    std::vector<std::pair<uint64_t, cv::Vec3d>> fusedCamLedger_;   // (段末下标(开区间), 该段采集光心 T)
    double fusedCamPendingT_[3] = {0.0, 0.0, 0.0};                 // 在飞 Deferred 帧的 T（fuse 线程私有）
    // ExecuteDeferred 成功后调（fuse 线程）：记下本帧位姿，待其 Finish 落账
    void noteFusedEnqueue(const double T[3]) {
        fusedCamPendingT_[0] = T[0];
        fusedCamPendingT_[1] = T[1];
        fusedCamPendingT_[2] = T[2];
    }
    // Finish 成功后调（fuse 线程）：本帧新增体素区段落账——段末＝当前融合点计数
    void noteFusedFinished() {
        if (!voxelFuseOp_) return;
        const uint64_t end = static_cast<uint64_t>(voxelFuseOp_->GetFusedPointCount());
        std::lock_guard<std::mutex> lk(fusedCamMtx_);
        if (!fusedCamLedger_.empty() && fusedCamLedger_.back().first >= end) return;   // 本帧零新增
        fusedCamLedger_.emplace_back(
            end, cv::Vec3d(fusedCamPendingT_[0], fusedCamPendingT_[1], fusedCamPendingT_[2]));
    }

    // 配准链方法（沙盒 harness.cpp L1269-1726 逐段对齐）
    void adoptRegistration(calib::MarkerOpticalFlowFuseCPUResult& res,
                           scr::CycleProductsCompat& p);
    std::vector<int> cullByView(const calib::MarkerPointSet& cur, int maxCount) const;
    calib::FrameFuseCPUResult fuseExecute(const calib::MarkerPointSet& cur,
                                          const std::vector<int>& libIdx) const;
    bool acceptFuse(const calib::FrameFuseCPUResult& r) const;
    double checkNormalPlausibility(const std::vector<cv::Vec3d>& normals) const;
    bool mergeNormalCompatible(const cv::Vec3d& a, const cv::Vec3d& b) const;

    // 轨迹/计数
    std::vector<std::array<double,3>> trajT_;
    std::atomic<uint64_t> cycleCount_{0};

    // 标定数据（沙盒 Harness.calib_——Q 供 CPU 重建消费；其余＝对拍补全的
    // 沙盒装配件：undistCpu 每帧 SetRectifyMatrices 基线＋Rext/Tcomp 构造参数）
    struct CalibDataCompat {
        cv::Mat Q;
        cv::Mat R1, R2, P1, P2;        // 名义温档矫正系（沙盒模式构造期注入）
        cv::Mat K1c, K2c, D1, D2;      // 补偿内参（沙盒模式 undistCpu 构造）
        cv::Mat Rext, Tcomp;           // 外参（沙盒 fillMarkerUndistortParams）
    };
    CalibDataCompat calib_;

    // 融合计数
    std::atomic<uint64_t> fuseFrameCount_{0};
    std::atomic<uint64_t> fuseInputTotal_{0};
    std::atomic<uint64_t> fuseOverloadCount_{0};
    std::atomic<uint64_t> fuseRehashCount_{0};
    std::atomic<bool> fcActive_{false};

    // 输出
    std::string outDir_;
    bool prodProfile_ = true;    // 07 产线模式（跳过沙盒调试记账）

private:
    FiveChainAdapter* adapter_ = nullptr;
};

} // namespace Scanner::pipeline
