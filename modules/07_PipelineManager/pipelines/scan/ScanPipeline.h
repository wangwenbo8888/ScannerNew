// ScanPipeline.h — C 扫描流水线（261027 重构：五链独占版）
//
// 旧 lane（SchedulerRuntime＋ScanChains＋FuseConsumer）已退役删除——生产扫描
// 全链＝五链执行器（新算子：mask_separation/flat_center/steger_fast/
// undistort_cuda/epipolar_interp_dual/laser_match_scan_v3/laser_reconstruct_cpu/
// conic_reconstruct/光流+frame_fuse 三级降级/LaserCloudFuseCuda 体素融合）。
//
// 前端＝06 SlotRing（相机帧，Overwrite 抓最新面孔）；后端＝obs（GBA）＋
// ICloudWarehouse（仓库直写）＋ISceneFeed（点云显示）。
//
// v1 限制：无暂停（pause→停止）、无检查点、无 marker 编辑账本（markerFuse/
// laserFuse 恒空）、无中段模拟注入（attachSimSource 保留为告警桩）。
#pragma once

#include <atomic>
#include <memory>
#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>
#include <vector>

#include "core/common/calib_result_types.h"       // calib::LaserPlaneMapTempTable
#include "pipelines/IPipelineObject.h"
#include "pipelines/PipelineEventSink.h"
#include "pipelines/globaloptim/gba_frame_health.h"
#include "pipelines/globaloptim/laser_edit_exclusion.h"
#include "zfo/zfo_api.h"   // 261206 LaserEditLedger（已定案的删除账）
#include "pipelines/scan/FrameObsAccumulator.h"
#include "pipelines/scan/ScanTypes.h"
#include "sched/FrameResultQueue.h"
#include "SlotRing.h"
#include "EnhancedFrame.h"

namespace Scanner::pipeline {

class ISceneFeed;
class SimScanSource;                            // 调试件（fivechain 无关，02 兼容桩）
class FiveChainAdapter;                          // fivechain/ 目录（同 Scanner::pipeline）

/// 会话状态机（五链版：Paused/Faulted 为兼容保留——pause 即 Stopped）
enum class State { Idle, Configured, Running, Paused, Faulted, Stopped };

/// C 扫描流水线——五链独占（旧 lane 已退役）
class ScanPipeline : public IPipelineObject {
public:
    explicit ScanPipeline(ScanConfig cfg);
    ~ScanPipeline() override;                      // 安全网：stop()
    ScanPipeline(const ScanPipeline&) = delete;
    ScanPipeline& operator=(const ScanPipeline&) = delete;

    // —— 装配（02 在构造后、start 前调用）——
    /// 输入源：06 SlotRing（Overwrite，扫描面孔）由外部持有，注入指针
    void attachRing(Scanner::data::SlotRing<Scanner::data::EnhancedFrame>& ring,
                    size_t dropThreshold);
    /// 静态 K/D＋激光温表（五链 v3 另从 config/ 装载 CMTT 曲线表——见 start）
    void attachCalib(const cv::Mat& K1, const cv::Mat& D1, const cv::Mat& K2,
                     const cv::Mat& D2, int imageWidth, int imageHeight,
                     std::shared_ptr<const calib::LaserPlaneMapTempTable> laserTable);
    /// 【退役桩】中段模拟提取源——五链模式忽略（保留 02 兼容）
    void attachSimSource(SimScanSource* src);
    /// 【退役桩】输出队列——恒空队列（旧 FuseConsumer 出口已删，02 兼容保留）
    sched::FrameResultQueue<FrameResult>& outputQueue() { return queue_; }
    /// 逐帧观测累加器（D GBA 读）
    FrameObsAccumulator& obs();
    /// 261206 五链体素生效值（单一事实源——实时链 start() 与终局遍激光重放
    /// 261212 跟随界面实际分辨率：档位 ≥ kVoxelFloorMm (0.01mm) 一律按实际设置生效，
    /// 仅未设/非法（≤0）时回退五链默认（FiveChainConfig::voxelSizeMm=0.5）。
    /// 实时融合、LiveMesh 预览、02 终局重放与 Z6 构网全部同源调用本函数。
    static constexpr float kVoxelFloorMm = 0.01f;
    static float effectiveVoxelSizeMm(float configuredMm);
    /// 261206 全局优化「激光重放位姿一致性门」配置（config global_ba.laserPoseVoxelGate／
    /// laserPoseVoxelInflateMax，start() 读入；02 装配 GlobalOptimObject 时取用）
    bool   laserPoseVoxelGate() const { return laserPoseVoxelGate_; }
    double laserPoseVoxelInflateMax() const { return laserPoseVoxelInflateMax_; }
    /// 261212 自 zg_chain 沙盒移植：BA 后逐帧体检配置（config global_ba.replayFrameHealthGate*）
    GbaFrameHealthConfig gbaFrameHealthConfig() const { return gbaFrameHealth_; }
    /// 261212 自 zg_chain 沙盒移植：Z6 原版融合复刻重放构网配置（config zg_orig_fusion.*）
    bool zgOrigFusionEnabled() const { return zgOrigFusionEnabled_; }
    bool zgOrigFusionUseGpu() const { return zgOrigFusionUseGpu_; }
    bool zgOrigFusionFollowUiRes() const { return zgOrigFusionFollowUiRes_; }
    zfo::OrigFusionConfig zgOrigFusionConfig() const { return zgOrigFusionCfg_; }
    std::string zgOrigFusionOutPath() const { return zgOrigFusionOutPath_; }
    int zgOrigFusionMaxFrames() const { return zgOrigFusionMaxFrames_; }
    int liveMeshMinHitFrames() const { return liveMeshMinHitFrames_; }
    int liveMeshCarveSteps() const { return liveMeshCarveSteps_; }
    /// 261220 收工定档（config zg_orig_fusion.autoFitGrid/gridBudgetSlots/gridMaxFactor；
    /// 02 装配 GlobalOptimObject 时取用；设计 docs/plans/2026-12-20-点云融合切换TSDF-二期-design.md §5）
    bool zgOrigFusionAutoFitGrid() const { return zgOrigFusionAutoFitGrid_; }
    long long zgOrigFusionGridBudgetSlots() const { return zgOrigFusionGridBudgetSlots_; }
    int zgOrigFusionGridMaxFactor() const { return zgOrigFusionGridMaxFactor_; }
    /// 261226 三期全切：收工重放表与实时表同参——02 装配 GlobalOptimObject 时取用
    int    tsdfMinHitFrames() const { return tsdfMinHitFrames_; }
    size_t tsdfMaxSurfacePoints() const { return tsdfMaxSurfacePoints_; }
    /// 261226 收工「TSDF 接 MC」（config tsdf_shell_mc.*／global_optim.finalSource；02 装配 GlobalOptimObject 时取用；
    /// 设计 docs/plans/2026-12-26-收工TSDF接MC出点云-design.md §7）
    bool   finalSourceLegacy() const { return finalSourceLegacy_; }
    bool   shellMcEnabled() const { return shellMcEnabled_; }
    float  shellMcTruncFactor() const { return shellMcTruncFactor_; }
    float  shellMcLateralFactor() const { return shellMcLateralFactor_; }
    int    shellMcMinHitFrames() const { return shellMcMinHitFrames_; }
    float  shellMcMinWeight() const { return shellMcMinWeight_; }
    double shellMcRegridLoad() const { return shellMcRegridLoad_; }
    float  shellMcCornerRayGateDot() const { return shellMcCornerRayGateDot_; }
    double tsdfBandFactor() const { return tsdfBandFactor_; }
    std::string shellMcOutPath() const { return shellMcOutPath_; }
    /// 261206 会话内续采（config session_resume.keepChainAlive，start() 读入）：true＝M 停采
    /// 为链保活暂停、M 启采原链续跑（pause()/resume()）；缺省 false＝原行为（停采即停链）
    bool resumeKeepAlive() const { return resumeKeepAlive_; }
    /// 261206 实时推送显示侧过滤：已删激光位置全集同步给实时链（与仓库 syncEditExclusions
    /// 同源同容差；链未运行＝空操作）
    void setLiveEditExclusions(const std::vector<cv::Point3f>& deletedPositions, float tolMm);
    /// 261213 增量追加待定案已删位置（暂停编辑态快路径）
    void appendLiveEditExclusions(const std::vector<cv::Point3f>& newlyDeletedPositions, float tolMm);
    /// 261206 已定案的删除账（续采时定案的删除带帧水位——关闭会话的重放只对此前的帧
    /// 排除；02 终局遍与未定案的删除合并后交给 GlobalOptimObject）。链未装配＝空账；
    /// 停链后仍可取（账随适配器存活到会话对象销毁）
    LaserEditLedger sealedLaserEditLedger() const;
    /// 261206 最近一次续采是否做了删除定案（见 FiveChainAdapter::lastResumeSealed）
    bool lastResumeSealedDeletions() const;
    /// 【退役桩】编辑账本访问（05）——五链 v1 无 marker 编辑账本，恒空
    IMarkerFuse* markerFuse() { return nullptr; }
#ifdef JMW_BUILD_CUDA
    /// 【退役桩】编辑账本访问（05 激光侧）——恒空
    ILaserFuse* laserFuse() { return nullptr; }
#endif

    // —— 生命周期（IPipelineObject：configure/start/stop/isRunning）——
    Scanner::Result configure(const PipelineDeps& deps) override;
    Scanner::Result start() override;
    void stop() override;
    bool isRunning() const override;
    /// 261206 会话内续采（config session_resume.keepChainAlive）：开＝链保活暂停，M 键续采
    /// resume() 原链续跑；关（缺省）＝转为停止（已融合数据保留；续扫请新会话）
    void pause();
    /// 261206：暂停态且链保活 → 原链续跑；其余情形恒失败（无暂停态）
    Scanner::Result resume();
    Scanner::Result recover();                     // 恒失败（原地恢复退役）
    State state() const { return state_.load(); }

    // —— 【退役桩】旧 lane 遗留接口（02 兼容——五链无对应概念）——
    void setDepthOfField(int mode);                // 景深过滤（旧固定视差补偿件）——no-op
    void setDofRange(double nMin, double nMax, double fMin, double fMax);   // no-op
    uint64_t consumedFrames() const;               // 统计——0
    uint64_t droppedFrames() const;                // 统计——0

private:
    ScanConfig cfg_;
    mutable std::atomic<State> state_{State::Idle};

    // —— 装配输入 ——
    Scanner::data::SlotRing<Scanner::data::EnhancedFrame>* ring_ = nullptr;
    size_t dropThreshold_ = 0;
    cv::Mat K1_, D1_, K2_, D2_;
    int imageWidth_ = 0, imageHeight_ = 0;
    std::shared_ptr<const calib::LaserPlaneMapTempTable> laserTable_;
    Scanner::data::ICloudWarehouse* cloudWarehouse_ = nullptr;   // 仓库直写口
    ISceneFeed* sceneFeed_ = nullptr;                            // 点云显示口

    // —— 装配产物 ——
    std::unique_ptr<PipelineEventSink> sink_;
    sched::FrameResultQueue<FrameResult> queue_{64};   // 退役桩（恒空——02 兼容）

    // —— 五链（唯一执行路径）——
    FiveChainAdapter* fcAdapter_ = nullptr;
    bool fcActive_ = false;
    nlohmann::json fcOpsJson_;                     // 算子参数（config/fivechain_operators.json）
    bool fcOpsLoaded_ = false;
    bool   laserPoseVoxelGate_ = false;            // 261206 config global_ba.laserPoseVoxelGate（缺省关＝原行为）
    double laserPoseVoxelInflateMax_ = 0.05;       // 261206 允许的融合格数膨胀率上限
    GbaFrameHealthConfig gbaFrameHealth_{};        // 261212 config global_ba.replayFrameHealthGate*
    bool   zgOrigFusionEnabled_ = false;           // 261212 config zg_orig_fusion.enabled（缺省关）
    bool   zgOrigFusionUseGpu_ = false;            // 261212 config zg_orig_fusion.backend=="gpu"（GPU 全量帧不抽帧）
    bool   zgOrigFusionFollowUiRes_ = true;        // 261212 格长跟随界面点云分辨率档（0.25/0.5/1.0mm）
    zfo::OrigFusionConfig zgOrigFusionCfg_{};      // 261212 config zg_orig_fusion 参数
    std::string zgOrigFusionOutPath_ = "artifacts/zg_orig_fusion_mesh.ply";
    int    zgOrigFusionMaxFrames_ = 300;           // 261212 均匀抽帧上限（0＝不限）
    int    liveMeshMinHitFrames_ = 1;              // 261213 live_mesh_preview.minHitFrames（同步终局 GPU 构网）
    int    liveMeshCarveSteps_ = 0;                // 261213 live_mesh_preview.carveSteps（同步终局 GPU 构网）
    bool      zgOrigFusionAutoFitGrid_ = true;            // 261220 收工定档开关（缺省开）
    long long zgOrigFusionGridBudgetSlots_ = 45000000LL;  // 261220 槽数预算（Z6 有效上限 5,704 万的 79%）
    int       zgOrigFusionGridMaxFactor_ = 8;             // 261220 候选格长最大倍数（1..64）
    int       tsdfMinHitFrames_ = 1;                  // 261226 三期全切：重放表与实时表同参（config liveMinHitFrames／live_maxSurfacePoints）
    size_t    tsdfMaxSurfacePoints_ = 16000000;
    // 261226 收工「TSDF 接 MC」（config tsdf_shell_mc.*／global_optim.finalSource；缺省值＝人工裁定）
    bool       finalSourceLegacy_ = false;           // global_optim.finalSource = mc（缺省）| legacy（回退开关，保留一个版本期）
    bool       shellMcEnabled_ = true;
    float      shellMcTruncFactor_ = 2.0f;
    float      shellMcLateralFactor_ = 1.5f;
    int        shellMcMinHitFrames_ = 2;
    float      shellMcMinWeight_ = 0.25f;
    double     shellMcRegridLoad_ = 0.90;            // 07 收工表的降档兜底阈值（不是算子缺省 0.6，见 GlobalOptimObject::Config 注）
    float      shellMcCornerRayGateDot_ = -0.5f;
    double     tsdfBandFactor_ = 1.5;                // 收工定档：带内体素数≈窄带估算×此系数（261226 真机实测定 1.5；原推算 2.5）
    std::string shellMcOutPath_ = "artifacts/tsdf_mc_mesh.ply";
    bool   resumeKeepAlive_ = false;               // 261206 config session_resume.keepChainAlive（缺省关＝停采即停链）

    // —— 运行时观测 ——
    FrameObsAccumulator obs_;    // 激光缓存预算＝cfg.laserCacheBudgetMB（261029 前
                                 // 1MB 存根——D 线重放接入后 ~3 帧即降级，改接会话配置）
};

} // namespace Scanner::pipeline
