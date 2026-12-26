// FiveChainAdapter.h — 沙盒五链执行器 → 07 ScanPipeline 适配层
//
// 职责：为 fc_executor（沙盒五链执行器，本体不改）提供与沙盒 Harness 等价的
// 运行环境——自持算子实例/灰度显存环/融合算子/配置，不经 ScanChains 的
// per-lane 独占实例（五链执行器自己管生命周期）。
//
// 261025 Phase 2 产线集成
#pragma once

#include <opencv2/core.hpp>
#include <opencv2/core/cuda.hpp>
#include <cuda_runtime.h>   // cudaStreamNonBlocking（dlStream_ 非阻塞建流，261202）
#include <chrono>
#include <functional>
#include <string>
#include <vector>
#include <memory>
#include <atomic>
#include <thread>
#include <mutex>
#include <deque>

#include "pipelines/scan/ScanTypes.h"
#include "pipelines/scan/FrameObsAccumulator.h"
#include "core/common/calib_result_types.h"   // calib::LaserPlaneMapTempTable（struct 真身——防 class 误前置致名修饰分裂）
#include "pipelines/scan/fivechain/fc_probe.h"   // 【probe v2】FrameProbe（快照式抽检落盘）
#include "pipelines/scan/fivechain/fc_session_resume.h"   // 261206 会话内续采：已删位置索引
#include "pipelines/globaloptim/laser_edit_exclusion.h"     // 261206 删除账（定案的删除带帧水位）
#include "scanning/fusion/laser_cloud_tsdf_cuda/laser_cloud_tsdf_cuda.h"   // 261221 数据 TSDF（liveCloud=tsdf；成员 unique_ptr 需完整类型）
#include <nlohmann/json.hpp>

namespace jmw::livemesh { class LiveMeshSession; }

namespace Scanner::data {
class ICloudWarehouse;
template<typename T> class SlotRing;
struct EnhancedFrame;
}

namespace calib {
class LaserMarkingSeparationCUDA;
class LaserCloudFuseCuda;
class LaserMatchScanSplitGpuV3;
class LaserReconstructCPU;
}

namespace scr { namespace fc { class FiveChainExecutor; } }

namespace Scanner::pipeline {

class ISceneFeed;

/// 五链配置（沙盒 ScrFiveChain 的 07 映射——值域与沙盒 config_flat.json 一致）
struct FiveChainConfig {
    int graySlots = 8;
    int rleSlots = 8;
    int rleCap = 65536;
    int rleWindow = 4096;
    int markerLanes = 3;
    int bCap = 8, cCap = 8;
    int dQueueCap = 8, dPoolSlots = 4;
    int eQueueCap = 8, ePoolBlocks = 9, eMaxPoints = 34237;
    int fCap = 8, trCap = 8;
    int maxInflight = 0;
    int memCapMB = 512;
    // 261103 用户定档：格子 0.25→0.5、预留 12M→50M（与 09 算子 2026-10-29
    // 用户决定对齐——0.5mm 格子唯一格子数 ~1.4M/全扫，50M 覆盖多次会话冗余）
    long long voxelReserve = 50000000;
    double voxelSizeMm = 0.5;
    double voxelLoadFactor = 0.75;
    long long voxelGrowSlots = 20000000;   // 261103 用户定档：扩容增量 2M→20M
    int voxelSatThreshold = 3;             // 261103 用户定档：格内饱和计数门 5→3
    // 261221 二期步骤 2：扫描中数据点云来源＝TSDF（config pointcloud_fusion.liveCloud）；
    // 缺省关＝首点代表制（零行为变化、零显存代价）
    bool   liveCloudTsdf = false;
    size_t tsdfSlots = 1ull << 26;         // 26 B/槽
    int    tsdfMinHitFrames = 1;           // 同 live_mesh_preview.minHitFrames
    double tsdfRegridLoad = 0.60;          // 占用超此比例 → 隔点降档（格长×2）
    float  tsdfMaxGridMm = 1.0f;           // 降档上限
    int    tsdfExtractMinIntervalMs = 200; // 扫描中快照提取最小间隔
    std::string pinRoles = "1a,1b,marker,ch2";
    bool priorityBoost = true;
    bool splitChain1 = true;
    int lmaskSlots = 4;
    int holdSkip = 0;
    int slowChainMs = 0;
    std::string failInject;
    int kRleCapOverride = 0;
    int eBlockSizePct = 100;
    int regWakeP99UsMax = 1000;
    int dbgInterval = 32;
    double pushBudgetMs = 0.8;
    // 261028 标点模式（A 模式）：false＝不创建激光链算子（submitLaserFront
    // 直接返回 0——从根源杜绝空激光数据在全链路上的级联崩溃）
    bool laserEnabled = true;
    // 261029 测试回放帧门（app 注入 dm->isCapturing()——与在线帧流同语义：
    // 模式键只 arm，设备 M 键启停控制回放起停；空=恒开（离线直跑/无设备））
    std::function<bool()> testFrameGate;
    // 261025 算法几何口径：全部标定表（K/D/P1/P2/Q/激光平面表/CMTT）为 1688×1400
    // 几何（laser-mark1688 标定链产物）。261103 用户裁决：采集＝相机侧原生
    // 1688×1400（camera.json ROI——训练数据同口径直采），不再采集后裁剪。
    // 此字段保留（默认 1688×1400＝与采集一致→直通零裁剪）；env JMW_FC_W/H
    // 可覆盖（=0 关闭裁剪直通——遗留诊断用）
    int algoWidth = 1688;
    int algoHeight = 1400;
};

/// 五链适配器——fc_executor 的算子宿主＋07 观测/融合/推送桥
class FiveChainAdapter {
public:
    /// opJson 非空＝沙盒对拍口径（算子参数从 config operators 节构造——
    /// mask_separation/fuse 等；空＝产线默认参）
    FiveChainAdapter(const FiveChainConfig& cfg,
                    FrameObsAccumulator& obs,
                    Scanner::data::ICloudWarehouse* warehouse,
                    ISceneFeed* sceneFeed,
                    const nlohmann::json* opJson = nullptr);
    ~FiveChainAdapter();   // 安全网：stopRealtime()

    /// 【261202】诊断/回归：D 精细帧行模式接线位图——bit0 flatRowL_ 建出、bit1 flatRowR_ 建出、
    /// bit2 两实例 scanAxis==1、bit3 基准 flatL_/flatR_ 建出且 scanAxis==0（列模式）。
    /// `flat_center_fine` 缺节时 bit0/bit1 为 0（D 帧回落列模式＝精细扫描失效，261202 前产线一直如此）
    unsigned fineRowModeWiring() const;

    /// 261206 断档恢复统计（config tracking_recovery；stopRealtime 后读取——执行器析构前留档）
    struct RecoveryStats {
        long long gapFillFrames = 0;      // 断档补帧：已补帧数
        long long gapFillPts = 0;         // 断档补帧：已补激光点数
        long long gapDropSegs = 0;        // 断档过长（或没有插值起点）放弃的段数
        long long gapDropMotionSegs = 0;  // 261206 补帧运动门放弃的段数（两端运动过大）
        long long laserCachedFrames = 0;  // 激光重放原料：已拷出的帧数
    };
    RecoveryStats recoveryStats() const { return recoveryStats_; }

    Scanner::Result start();
    void stop();
    bool isActive() const { return active_.load(); }

    // —— fc_executor/harness 兼容口 ——
    calib::LaserMarkingSeparationCUDA& sepL() { return *sepL_; }
    calib::LaserMarkingSeparationCUDA& sepR() { return *sepR_; }
    calib::LaserCloudFuseCuda& fuse() { return *fuse_; }
    cv::cuda::GpuMat& grayL(int slot) { return grayLanesL_[static_cast<size_t>(slot)]; }
    cv::cuda::GpuMat& grayR(int slot) { return grayLanesR_[static_cast<size_t>(slot)]; }
    void ensureGrayLanes(int slots);
    const FiveChainConfig& cfg() const { return cfg_; }

    /// 观测落账（07 GBA 链）
    FrameObsAccumulator& obs() { return obs_; }

    /// 帧完成——obs 落账＋融合消费＋渲染推送
    void onFrameDone(uint64_t frameId, const double R[9], const double T[3],
                     const std::vector<MarkerObs>& markers,
                     const std::vector<float>& laserXyz);

    // ========================================================================
    // 261025 实时链（Phase 2 收尾）：SlotRing→五链执行器→obs/仓库/渲染
    // ========================================================================
    /// 标定注入（ScanPipeline configure 期调用；温表=生产 laserTable 单表）
    void attachCalib(const cv::Mat& K1, const cv::Mat& D1, const cv::Mat& K2,
                     const cv::Mat& D2, int imageWidth, int imageHeight,
                     std::shared_ptr<const calib::LaserPlaneMapTempTable> laserTable,
                     // 261007 交叉扫描第二表（V 管右斜；空=回退单表）
                     std::shared_ptr<const calib::LaserPlaneMapTempTable> laserTable2 = nullptr);

    /// 261007 交叉扫描：按管索引注入 CMTT 表（tubeIdx: 2=C深孔 3=D精细）
    void setTubeTable(int tubeIdx, std::shared_ptr<const calib::LaserPlaneMapTempTable> table);

    /// 261027 名义温档立体标定注入（config/camera_calib.json——与产表/离线
    /// 验证同源；启用后 harness 用构造期标定，逐帧快照注入关闭）
    void attachStereoNominal(const cv::Mat& R1, const cv::Mat& R2,
                             const cv::Mat& P1, const cv::Mat& P2, const cv::Mat& Q,
                             const cv::Mat& K1c, const cv::Mat& K2c,
                             const cv::Mat& D1, const cv::Mat& D2,
                             const cv::Mat& Rext, const cv::Mat& Tcomp);

    /// 实时启动：桥接 SlotRing（Overwrite 抓最新面孔）→ 五链执行器（INT_MAX
    /// 无界哨兵）→ 收割线程（obs 落账＋节流渲染推送＋仓库直写）
    /// 261029 测试数据回放模式（config/fc_testdata.json enabled+dir 为正源；
    /// env JMW_FC_TESTDATA 优先覆盖）——绕过 SlotRing 直读帧文件走完整在线
    /// 管线。加载失败＝fail（拒绝静默回退在线数据）
    Scanner::Result loadTestData(const std::string& dir);

    Scanner::Result startRealtime(Scanner::data::SlotRing<Scanner::data::EnhancedFrame>& ring,
                                  size_t dropThreshold);

    /// 实时停止：桥停→执行器排水析构→收割线程 join→终局全量推送
    void stopRealtime();

    bool realtimeActive() const { return rtActive_.load(); }

    // —— 261206 会话内续采（config session_resume.keepChainAlive；纯逻辑见 fc_session_resume.h）——
    /// M 停采＝链保活暂停：桥停止出帧（暂停期到达的帧丢弃不入链），在飞帧排空后补一次
    /// 全量推送；地图／发号／融合云／观测全部保留。链未启动／已在暂停＝空操作
    void pauseRealtime();
    /// M 启采＝原链续跑：首帧起跳过帧间光流、只认对地图的配准（≥fuseMinMatched），
    /// 成功一次后恢复。链已停（会话已关闭）＝fail
    Scanner::Result resumeRealtime();
    /// 实时推送的显示侧过滤（待定案的删除）：已删激光位置全集（与仓库 syncEditExclusions
    /// 同源同容差）——圈选删除不改融合算子里的点云，链保活后全量/增量推送会把已删点重新
    /// 画出来；只滤「登记时已在融合云里的旧点」，之后新长出来的点不受影响。
    /// 续采（resumeRealtime）时这批删除**定案**：已删点从融合算子里真正移除、仓库忘掉
    /// 已删位置（不放回）、进「删除账」只对此刻之前的帧生效——此后不动扫描仪重扫，已删
    /// 区域的点能重新出来
    void setLiveEditExclusions(const std::vector<cv::Point3f>& deletedPositions, float tolMm);
    /// 261213 增量追加实时链待定案已删位置（暂停编辑态快路径：零全量拷贝、零即时建索引，
    /// 索引在真正需要过滤推送或续采定案时按需惰性构建一次）
    void appendLiveEditExclusions(const std::vector<cv::Point3f>& newlyDeletedPositions, float tolMm);
    /// 已定案的删除账（关闭会话的重放按帧水位排除；02 终局遍取用，与未定案的删除合并）
    LaserEditLedger sealedLaserEditLedger() const;
    /// 最近一次 resumeRealtime 是否做了删除定案（有待定案的删除且成功移除）。app 据此决定
    /// 续采后能否把定案过的删除从撤销历史出账——未定案的必须留着，关闭会话时才有人把它们
    /// 交给终版排除
    bool lastResumeSealed() const { return lastResumeSealed_.load(std::memory_order_acquire); }
    /// 删除定案（resumeRealtime 在静默态调用；有待定案的删除才做）：融合算子移除＋法线
    /// 缓存与采集光心账本按幸存序重排＋断档缓存丢弃＋入删除账＋仓库定案＋全量推送。
    /// 返回是否完成
    bool sealPendingDeletions();
    /// 整幅融合云下载到宿主（静默态调用）；失败＝false 且 out 清空
    bool downloadFusedAll(std::vector<float>& out);
    /// 等链内排空（暂停排水判据；pauseRealtime 与删除定案共用）：入链帧全部收割完、收割
    /// 线程回到 collect 等待态、融合线程滞后 Finish 已落地。调用前桥已在暂停（无新帧入链）
    bool waitDrained(int timeoutMs);
    /// 续采诊断（链存活期／暂停期读取）
    struct ResumeStats {
        bool paused = false;              // 当前是否暂停
        bool relockPending = false;       // 是否仍在等「对地图配准成功」
        uint64_t pauseDropped = 0;        // 暂停期丢弃帧数
        uint64_t relockFrames = 0;        // 续采后由地图配准接续的次数
        uint64_t idRestarts = 0;          // 观测帧号检测到的采集重启次数
        size_t deletedPositions = 0;      // 待定案的已删位置数
        size_t sealedGroups = 0;          // 已定案删除账的组数（每次续采定案一组）
    };
    ResumeStats resumeStats() const;

private:
    /// 实时桥：fc readFrame/cycleAt ← SlotRing 抓最新；逐帧元数据环形表
    struct RtBridge;
    /// 收割线程：collect 逐帧→obs/notifyLaserCount/节流渲染
    void collectorLoop();
    /// 渲染推送（时间门 ≥3s；forceFull＝终局全量——仓库+UI 收口）
    void renderPushIfDue(bool forceFull);
    // 261221 二期步骤 2：数据 TSDF 快照推送（仓库＝快照替换；UI＝按已删位置过滤＋抽稀；法线＝TSDF 梯度）
    void renderPushTsdf_(bool forceFull, std::chrono::steady_clock::time_point now,
                         std::chrono::steady_clock::time_point prev);

    FiveChainConfig cfg_;
    FrameObsAccumulator& obs_;
    Scanner::data::ICloudWarehouse* warehouse_;
    ISceneFeed* sceneFeed_;
    std::atomic<bool> firstRegPushed_{false};   // 261115 首配准即推一次性旗标（每会话复位）
    std::atomic<bool> active_{false};

    std::unique_ptr<calib::LaserMarkingSeparationCUDA> sepL_, sepR_;
    // 261107 mask 退休列表（组变换参＝重建实例——旧实例在此延寿至 stopRealtime）
    std::vector<std::unique_ptr<calib::LaserMarkingSeparationCUDA>> retiredSep_;
    // 261212 实时三角面预览会话（config operators.live_mesh_preview.enabled=true 时启用）
    std::unique_ptr<jmw::livemesh::LiveMeshSession> liveMeshSession_;
    bool liveMeshShowBackdrop_ = false;
    std::shared_ptr<std::mutex> liveMeshDevLock_;
    std::shared_ptr<std::atomic<bool>> liveMeshDevAlive_;
    std::unique_ptr<calib::LaserCloudFuseCuda> fuse_;
    // 261221 二期步骤 2：数据 TSDF（FiveChainConfig.liveCloudTsdf 时于构造期建表——早于 LiveMesh
    // 会话启动，让预览的显存选档把它算进去）；空＝首点模式（renderPushIfDue 走原路径）
    std::unique_ptr<calib::LaserCloudTsdfCuda> tsdf_;
    int tsdfExtractMinIntervalMs_ = 200;
    std::chrono::steady_clock::time_point lastTsdfExtract_{};
    // 261222：点云层隐藏期（纯三角面预览，261212 提速捷径）的只计数节流刷新——不下载点、不推仓库，
    // 只让「点数读数」（notifyLaserCount／轻量推送的 laserTotal）跟上 TSDF 表面点数
    void tsdfRefreshCountIfDue_(std::chrono::steady_clock::time_point now);
    std::vector<cv::cuda::GpuMat> grayLanesL_, grayLanesR_;

    // —— 实时链组件（startRealtime 建/stopRealtime 拆）——
    cv::Mat rtK1_, rtD1_, rtK2_, rtD2_;
    int rtW_ = 0, rtH_ = 0;
    std::shared_ptr<const calib::LaserPlaneMapTempTable> rtLaserTable_;
    std::shared_ptr<const calib::LaserPlaneMapTempTable> rtLaserTable2_;   // 261007 交叉扫描 V 管
    std::shared_ptr<const calib::LaserPlaneMapTempTable> rtLaserTableC_;   // 261007 C 管深孔
    std::shared_ptr<const calib::LaserPlaneMapTempTable> rtLaserTableD_;   // 261007 D 管精细
    bool hasStereoNominal_ = false;               // 名义温档标定已注入
    cv::Mat snR1_, snR2_, snP1_, snP2_, snQ_, snK1c_, snK2c_, snD1_, snD2_;
    cv::Mat snRext_, snTcomp_;
    // config/camera_calib.json 就近 22.5℃ 温档 → attachStereoNominal（测试
    // 数据模式前置——快照注入关闭后名义标定为唯一标定源）
    bool ensureStereoNominalFromConfig();
    std::unique_ptr<RtBridge> bridge_;
    class FcHarnessCompat* harness_ = nullptr;              // 五链 harness（自有）
    std::unique_ptr<scr::fc::FiveChainExecutor> executor_;  // 五链执行器（INT_MAX 无界）
    RecoveryStats recoveryStats_;                           // 261206 断档恢复统计（stopRealtime 留档）
    // 【probe v2】抽检落盘器（config/fc_dump.json probe 段；默认关＝执行器收
    // nullptr 全钩子短路）。adapter 持有——执行器只借指针（构造期注入，线程
    // 构造尾即启动，事后置指针有竞态）
    jmw::probe::FrameProbe frameProbe_;
    std::thread collector_;
    std::atomic<bool> rtActive_{false};
    // 261206 会话内续采
    std::atomic<bool> collectorIdle_{true};         // 收割线程阻塞在 collect（暂停排水判据）
    std::atomic<uint64_t> collectorProcessed_{0};   // 收割线程已收割帧数（与桥 taken 相等＝链内已排空）
    std::atomic<bool> pauseFullPushPending_{false}; // 261213 暂停排水超时兜底：收割完最后在飞帧立刻补全量同步仓库
    mutable std::mutex liveDeletedMtx_;             // liveDeleted_ 读写互斥（UI 线程写/收割线程读）
    std::shared_ptr<const fc::FcDeletedPositions> liveDeleted_;   // 已删位置索引（惰性构建；空＝未建或无删）
    std::vector<cv::Point3f> liveDeletedPositions_;                // 同上——待定案的已删位置（定案时入删除账）
    size_t liveDeletedBeforeCount_ = 0;                            // 登记待删集时的融合点数（过滤只对下标小于它的旧点）
    float liveDeletedTolMm_ = 0.5f;                                // 待删集容差（定案时带进删除账）
    bool liveDeletedDirty_ = false;                                // 261213 惰性建表脏标志（暂停期连续圈选不建表）
    uint64_t liveDeletedGen_ = 0;                                  // 261213 版本代号（替代指针比较判并发更新）
    std::shared_ptr<const fc::FcDeletedPositions> ensureLiveDeletedIndex(
        uint64_t* genOut = nullptr, std::vector<cv::Point3f>* positionsOut = nullptr,
        size_t* beforeCountOut = nullptr);
    LaserEditLedger sealedEdits_;                                  // 已定案的删除账（带帧水位；02 终局遍取用）
    std::atomic<bool> lastResumeSealed_{false};                    // 最近一次续采是否做了删除定案
    // 261205 启停互斥：startRealtime/stopRealtime 串行化——两条停止路径（M 键停采
    // 的事件总线回调 × 界面 finish_scan 的 UI 线程）并发时后到者等先到者停完，
    // 防 pipeline_.reset() 在停机途中拆掉在停对象（fuse 线程尾帧 Finish UAF 崩溃）
    std::mutex stopMtx_;
    const nlohmann::json* opJson_ = nullptr;                // 算子参数源（宿主保活——startRealtime 全链应用）

    // 渲染节流/推送状态（collector 线程私有——镜像 FuseConsumer 口径）
    std::chrono::steady_clock::time_point lastRenderPush_{};
    size_t lastPushedLaserPts_ = 0;
    uint64_t pushSeq_ = 0;
    // 261103 显示链路旋钮 JSON 化（fivechain_operators.json operators.display_push
    // ——改配置重启生效；缺省 500/10 与原代码常量一致）
    int renderMinIntervalMs_ = 500;   // 渲染推送最小间隔（ms）
    int renderFullEvery_ = 10;        // 每 N 次推送做一次全量重传
    std::vector<float> renderKeep_;                          // CloudViewHandle 指针宿主（活到下次推送）
    std::vector<float> renderKeepNrm_;                       // 261205 同上——法线宿主（与 renderKeep_ 逐点对齐）
    // 261205 激光点视线法线（头灯着色原料——人工定义法线＝点与左相机光心连线）：
    // 与融合点下标对齐的打包法线缓存（collector 线程私有；bit31=有效，
    // [29:20]/[19:10]/[9:0]＝x/y/z 的 10bit 量化 0..1023，0=未知）。每点只在首次
    // 被推送时算一次；全量推送复用（源＝harness 融合线程记账 fusedCamLedger_）。
    std::vector<uint32_t> laserNrmPack_;
    bool laserNrmStale_ = false;        // 融合云收缩/下标重排（编辑账本移除）→账本失配，兜底最近位姿
    double lastPoseT_[3] = {0.0, 0.0, 0.0};   // 最近一帧配准位姿平移（collector 写；法线兜底用）
    /// 把 [from, from+n) 段的法线补进缓存（xyz＝该段宿主坐标 n×3；total＝当前融合点总数）
    void laserNormalsCacheUpdate(const std::vector<float>& xyz, size_t from, size_t total);
    cv::cuda::Stream dlStream_{cudaStreamNonBlocking};         // 融合云 D2H 下载流（非阻塞：见 fc_executor.h upS_ 注）
    // 261028 实时标志点云（扫描中边扫边出——conic 有效圆去重累积）
    std::vector<calib::MarkerCloudPoint> markerCloud_;       // hostMarker 指针宿主
    // 标志点融合算子（体素 5mm＋EMA 精化——旧 lane MarkerCloudFuseCPU 同款）
    std::unique_ptr<calib::MarkerCloudFuseCPU> markerFuseOp_;
};

} // namespace Scanner::pipeline
