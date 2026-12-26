// ============================================================================
// ScanWorkflow.cpp — 扫描工作流实现（编排/记账壳；帧处理移交 07 ScanPipeline）
//
// P6-T29a：旧 scanLoop 五 Stage（CPU 手搓掩码/标记点链/激光空壳/CPU 融合）
// 整体退役——单帧处理由 07 ScanPipeline 内部并行调度（E 核抓帧→GPU 链→
// P 核标记点链→融合消费线程）完成；本类仅做装配、生命周期与会话记账。
// ============================================================================

#include "ScanWorkflow.h"

#include "CalibrationRepository.h"
#include "PointCloudBuffer.h"
#include "pipelines/PipelineDeps.h"
#include "pipelines/globaloptim/GlobalOptimObject.h"   // Q5 终局遍（GBA＋重融合）
#include "WorkflowArtifactStore.h"                     // L4 产物仓库（终版持久化）
#include "file_io.h"                                   // exportPLY（终版激光大载荷落盘）
#include <filesystem>
#include <algorithm>      // 261018 终版云排除（拷贝保留）
#include <cmath>
#include <limits>
#include <unordered_map>  // 261018 排除集空间哈希
#include "pipelines/scan/ScanPipeline.h"

#include <nlohmann/json.hpp>

#include <spdlog/spdlog.h>
#include "jmw_logging.h"
#include <chrono>
#include <utility>

namespace Scanner::workflow {

// ============================================================================
// ScanWorkflow
// ============================================================================
ScanWorkflow::ScanWorkflow(WorkflowContext* ctx) : ctx_(ctx) {}

ScanWorkflow::~ScanWorkflow() {
    // 261004 加固：析构先取消终局遍再 stop()——防非常规路径（异常态直接析构）
    // 下 stop() 内 runFinalBA 无限阻塞析构线程（时长上限 60s/阶段之外的第二道闸）
    finalBACancel_.cancel();
    stop();
}

void ScanWorkflow::cancelFinalBA() {
    // 语义见 ScanWorkflow.h cancelFinalBA 注释——仅关停路径调用；幂等可重入
    finalBACancel_.cancel();
}

void ScanWorkflow::setCalibration(const ScanCalibration& calib) {
    calib_ = calib;
}

Result ScanWorkflow::initialize() {
    if (!ctx_) return Result::fail("无 WorkflowContext");
    JMW_LOG_INFO("02-ScanWorkflow", "[ScanWorkflow] 初始化 (模式={}, 标定={})",
                 scanMode_ == ScanMode::MarkerOnly ? "纯标记点" : "标记点+激光",
                 calib_.valid ? "已加载" : "未加载");
    // 出口查表（逐温档 K/D）经 session_.assemble 并行生效（EnhancedFrame.snapshot
    // 供算子）；attachCalib 静态 K/D 仍供 GPU 链初始化——两者数据源同为标定仓库
    return Result::ok();
}

namespace {
// 261017 种子净化：上次会话产物（GBA 标志点/仓库快照）装载时 10mm 近距去重——
// 链断重锚的重复 id 随会话时长累积（真机 30min 会话 921 id/终版 287 点实证），
// 不净化则下会话开场即冒出数百标志点。10mm << 标志点间距 30mm 安全；>150 仍
// 偏大＝上次会话脏账残留，告警提示清 artifacts 重扫
void dedupSeedMarkers(std::vector<calib::MarkerCloudPoint>& pts) {
    constexpr float kR2 = 10.0f * 10.0f;
    std::vector<calib::MarkerCloudPoint> kept;
    kept.reserve(pts.size());
    for (const auto& p : pts) {
        bool dup = false;
        for (const auto& q : kept) {
            const float dx = p.x - q.x, dy = p.y - q.y, dz = p.z - q.z;
            if (dx * dx + dy * dy + dz * dz < kR2) { dup = true; break; }
        }
        if (!dup) kept.push_back(p);
    }
    if (kept.size() != pts.size())
        JMW_LOG_WARN("02-ScanWorkflow", "[种子净化] {} → {} 点（<10mm 近距合并）",
                     pts.size(), kept.size());
    // 261018 超量拒种：真实标志板数十个量级——净化后仍 >150 ＝上次会话脏账
    // （假点散布 >10mm 合不掉；真机实证 3728→709 开场冒 700+）。拒种＝零种子
    // 干净起步，好会话重写 markers_gba 后自动恢复续扫能力
    if (kept.size() > 150) {
        JMW_LOG_WARN("02-ScanWorkflow",
            "[种子净化] 净化后 {} 点仍超 150——判定脏账，拒种（零种子起步）；"
            "本会话产物将覆写 artifacts/scan/markers_gba", kept.size());
        kept.clear();
    }
    pts.swap(kept);
}
} // namespace

Result ScanWorkflow::assemblePipeline() {
    namespace sp = Scanner::pipeline;

    // 出口查表装表（06）。A 模式（纯标记点）两表皆空会被此处挡下——裁决：app
    // pre 谓词已挡无参启动，能走到这里必有过参标定（两表至少一档），照 fail 返回
    const auto* repo = ctx_ ? ctx_->calibRepo() : nullptr;
    if (!repo) return Result::fail("出口查表装表失败：无标定仓库");
    if (const auto tblR = session_.assemble(*repo); !tblR.success)
        return Result::fail("出口查表装表失败: " + tblR.message);

    sp::ScanConfig cfg;
    cfg.enableLaser = (scanMode_ == ScanMode::MarkerPlusLaser);
    cfg.testFrameGate = frameGate_;   // 261029 测试回放帧门（app 注入 isCapturing；可空）
    // P-4 体素密度档（261002 菜单①）：会话启动读档快照（待机改档下会话生效）
    if (ctx_) cfg.voxelSizeMm = static_cast<float>(ctx_->voxelDensityMm());
    JMW_LOG_INFO("02-ScanWorkflow",
        "[ScanWorkflow] 会话启动：体素密度={}mm（voxelSizeMm 生效值）", cfg.voxelSizeMm);

    // —— #1 L4 读侧（260920 完善流程：装配时探查上次会话产物——GBA 标志点
    //    注入软先验＋existingMarkers seed，仓库快照为空时的兜底/增强）——
    if (priorIds_.empty()) {
        const auto artDir = (std::filesystem::current_path() / "artifacts").string();
        Scanner::data::FileArtifactStore probe(artDir);
        std::vector<unsigned char> probeBlob;
        if (probe.get("scan/markers_gba", probeBlob)) {
            std::vector<Scanner::data::ArtifactMarker> l4Markers;
            if (deserializeMarkers(probeBlob, l4Markers) && !l4Markers.empty()) {
                std::vector<calib::MarkerCloudPoint> seed;
                seed.reserve(l4Markers.size());
                for (const auto& m : l4Markers)
                    seed.push_back(calib::MarkerCloudPoint{
                        static_cast<float>(m.x), static_cast<float>(m.y),
                        static_cast<float>(m.z), 0.0f, 0.0f, 1.0f});
                dedupSeedMarkers(seed);   // 261017：链断重复 id 净化后再入种子/先验
                priorIds_.reserve(seed.size());
                priorXyz_.reserve(seed.size() * 3);
                cfg.existingMarkers = seed;
                for (size_t i = 0; i < seed.size(); ++i) {
                    priorIds_.push_back(static_cast<int>(i));
                    priorXyz_.push_back(seed[i].x);
                    priorXyz_.push_back(seed[i].y);
                    priorXyz_.push_back(seed[i].z);
                }
                JMW_LOG_INFO("02-ScanWorkflow",
                    "[L4 读侧] 上次会话 GBA 标志点 {} 个装载（软先验＋seed）← artifacts/scan/markers_gba",
                    l4Markers.size());
            }
        }
    }

    // 续扫基准注入：点云仓库快照 → 09 MarkerCloudPoint（globalId 语义在 obs 层，
    // 07 按下标 0..n-1 对接 hpGlobalIds——见 ScanPipeline.h seed 时序）
    uint64_t markerVer = 0;
    std::vector<Scanner::data::MarkerRecord> markerRecs;
    if (ctx_ && ctx_->pointCloudBuffer())
        ctx_->pointCloudBuffer()->snapshotMarkers(markerVer, markerRecs);
    if (!markerRecs.empty()) {
        cfg.existingMarkers.clear();
        cfg.existingMarkers.reserve(markerRecs.size());
        for (const auto& r : markerRecs)
            cfg.existingMarkers.push_back(
                calib::MarkerCloudPoint{r.pos.x, r.pos.y, r.pos.z,
                                        r.normal[0], r.normal[1], r.normal[2]});
        dedupSeedMarkers(cfg.existingMarkers);   // 261017：仓库快照种子同样净化
        // 终局遍软先验留档（Q5：GlobalOptimObject.setExistingPrior 消费；
        // id=下标 0..n-1——与 07 seed/hpGlobalIds 下标语义对接）
        priorIds_.clear();
        priorXyz_.clear();
        priorIds_.reserve(cfg.existingMarkers.size());
        priorXyz_.reserve(cfg.existingMarkers.size() * 3);
        for (size_t i = 0; i < cfg.existingMarkers.size(); ++i) {
            priorIds_.push_back(static_cast<int>(i));
            priorXyz_.push_back(cfg.existingMarkers[i].x);
            priorXyz_.push_back(cfg.existingMarkers[i].y);
            priorXyz_.push_back(cfg.existingMarkers[i].z);
        }
        JMW_LOG_INFO("02-ScanWorkflow", "[ScanWorkflow] 续扫基准 {} 点（净化后）",
                     cfg.existingMarkers.size());
    } else {
        priorIds_.clear();
        priorXyz_.clear();
        JMW_LOG_WARN("02-ScanWorkflow", "[ScanWorkflow] 无续扫基准（新扫描或上次未留存）");
    }
    // 逐帧激光缓存预算 2048→6144MB（260919：流水线 60fps 后 35k 点/帧×12B×60
    // ≈25MB/s，2048MB 仅 ~81s 会话——终局遍重融合需逐帧数据，超限丢最旧=GBA 缺观测）
    // 261017 6144→10240MB：真机长会话实测 6.44GB 顶满 6144 → D 线激光重放恒降级
    // （1608）；开发期放大到 10GB 换完整重放，宿主内存吃紧再回收
    cfg.laserCacheBudgetMB = 10240;
    pipeline_ = std::make_unique<sp::ScanPipeline>(cfg);
    if (simSource_) pipeline_->attachSimSource(simSource_);   // 中段模拟提取（调试件）

    // 帧响应接线（08 采集回调→session 环）：app 双投递经 pushSessionFrame 注入
    pipeline_->attachRing(session_.ring(), /*dropThreshold=*/0);   // 0=自动（2*lanes）

    if (!calib_.valid || calib_.cameraMatrixL.empty() || calib_.cameraMatrixR.empty()) {
        pipeline_.reset();
        return Result::fail("无标定参数——07 生产链须 attachCalib");
    }

    // —— 激光温度表注入（§8-1 消费侧就位；生产者缺口见下）——
    // 消费契约：laser_match_scan 吃 mapData:[[xL,yL,uR,lineId],...]（LaserPlaneMap
    // 布局）。档表含 mapData 的档逐条装表；全档无 mapData（当前工厂档现状：仅
    // 温补相机参数）→ 表空＝B 模式降级 A（面片模式待算子侧补 mapData 生产者）
    std::shared_ptr<calib::LaserPlaneMapTempTable> laserTable;
    if (scanMode_ == ScanMode::MarkerPlusLaser) {
        laserTable = buildLaserTableFromRepo();
        if (!laserTable) {
            // 2026-08-31 起不降级：工厂档无 mapData（生产者缺口 §8-1）时
            // laser_match_scan 查表路线弃用——ScanChains 激光段走同行配对旁路
            // （标准立体方法，不依赖表），激光点照常重建/显示
            JMW_LOG_WARN("02-ScanWorkflow",
                "[ScanWorkflow] 激光温度表不可用（档表无 mapData）——查表匹配旁路为同行配对（标准立体）");
        }
    }
    pipeline_->attachCalib(calib_.cameraMatrixL, calib_.distCoeffsL,
                           calib_.cameraMatrixR, calib_.distCoeffsR,
                           calib_.imageSize.width, calib_.imageSize.height,
                           laserTable);           // 空=A 模式正常配置（ScanChains 不告警）

    sp::PipelineDeps deps;
    deps.eventBus = ctx_ ? ctx_->eventBus() : nullptr;
    deps.sceneFeed = ctx_ ? ctx_->sceneFeed() : nullptr;   // P2 渲染加固：app SceneFeedAdapter（可空）
    // 260919 正式写口：融合线程直写 06 点云仓库（ICloudWarehouse 会话两层——
    // 基线折叠+会话层替换；app「基线锁存+整包替换」UI 补丁链退役）
    deps.cloudWarehouse = ctx_ ? ctx_->pointCloudBuffer() : nullptr;
    auto cr = pipeline_->configure(deps);
    if (!cr.success) {
        pipeline_.reset();
        return Result::fail("ScanPipeline 装配失败: " + cr.message);
    }
    // P-4 景深基线对齐（261002）：会话启动读档快照（运行时切档经 setDepthOfField
    // 热更——app 订阅 p1=114 事件转发）；261003 区间注入（camera.json 可调）
    if (ctx_) {
        pipeline_->setDepthOfField(ctx_->depthOfField());
        double nMin, nMax, fMin, fMax;
        ctx_->dofRange(nMin, nMax, fMin, fMax);
        pipeline_->setDofRange(nMin, nMax, fMin, fMax);
    }
    return Result::ok();
}

Result ScanWorkflow::start() {
    if (state_ == WorkflowState::Running) return Result::ok("已在运行");

    // 261004：终局遍取消令牌跨会话复用——启动时复位残留取消位（上一会话
    // 关停路径若曾 cancelFinalBA()，不清位会导致本会话终局遍秒退）
    finalBACancel_.reset();

    auto ar = assemblePipeline();
    if (!ar.success) {
        state_ = WorkflowState::Error;
        JMW_LOG_ERROR("02-ScanWorkflow", "[ScanWorkflow] 装配失败: {}", ar.message);
        return ar;
    }

    auto sr = pipeline_->start();
    if (!sr.success) {
        pipeline_.reset();
        state_ = WorkflowState::Error;
        JMW_LOG_ERROR("02-ScanWorkflow", "[ScanWorkflow] ScanPipeline 启动失败: {}", sr.message);
        return Result::fail("ScanPipeline 启动失败: " + sr.message);
    }

    state_ = WorkflowState::Running;
    sessionStartTime_ = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    sessionEndTime_ = 0;
    sessionFrames_ = 0;
    sessionFusedFrames_ = 0;
    ctx_->publishEvent(EventType::ScanStarted);
    JMW_LOG_INFO("02-ScanWorkflow", "[ScanWorkflow] 已启动（帧处理移交 07 ScanPipeline）");
    return Result::ok();
}

Result ScanWorkflow::pause() {
    if (state_ != WorkflowState::Running) return Result::fail("非运行状态");
    if (pipeline_) pipeline_->pause();
    state_ = WorkflowState::Paused;
    return Result::ok();
}

Result ScanWorkflow::resume() {
    if (state_ != WorkflowState::Paused) return Result::fail("非暂停状态");
    if (pipeline_) {
        auto rr = pipeline_->resume();
        if (!rr.success) return Result::fail("ScanPipeline 恢复失败: " + rr.message);
    }
    state_ = WorkflowState::Running;
    return Result::ok();
}

// 261206 实时推送显示侧过滤：已删激光位置全集同步给实时链（链未装配/已停＝空操作）
void ScanWorkflow::setLiveLaserEditExclusions(const std::vector<cv::Point3f>& pts, float tolMm) {
    if (pipeline_) pipeline_->setLiveEditExclusions(pts, tolMm);
}

void ScanWorkflow::appendLiveLaserEditExclusions(const std::vector<cv::Point3f>& newlyDeletedPts,
                                                 float tolMm) {
    if (pipeline_) pipeline_->appendLiveEditExclusions(newlyDeletedPts, tolMm);
}

bool ScanWorkflow::lastResumeSealedDeletions() const {
    return pipeline_ && pipeline_->lastResumeSealedDeletions();
}

// —— P3 可观测薄转发（渲染加固计划：pipeline_ 会话私有，未装配=0）——
uint64_t ScanWorkflow::processedFrameCount() const {
    return pipeline_ ? pipeline_->consumedFrames() : 0;
}
uint64_t ScanWorkflow::droppedFrameCount() const {
    return pipeline_ ? pipeline_->droppedFrames() : 0;
}

// ============================================================================
// 帧响应接线——08 采集回调→会话环（app 双投递：预览 FrameBuffer＋此口）
// 实现 ScanWorkflow.cpp:74 原 TODO：ring 空转断链就此接通
// ============================================================================
void ScanWorkflow::pushSessionFrame(const cv::Mat& grayL, const cv::Mat& grayR,
                                    double temperatureC, uint64_t frameId,
                                    bool tvKnown, bool tvLeftSkew,
                                    Scanner::ScanMode scanMode) {
    // 会话期外丢弃（app 回调常驻注册：预览/标定期帧不进扫描环）
    const auto st = state_.load(std::memory_order_acquire);
    if (st != WorkflowState::Running && st != WorkflowState::Paused) return;
    // enrich 出口查表→Overwrite 环（fail 丢帧计数挂 session.droppedFrames）
    session_.pushFrame(grayL, grayR, temperatureC, frameId, tvKnown, tvLeftSkew, scanMode);
}

uint64_t ScanWorkflow::droppedSessionFrames() const {
    return session_.droppedFrames();
}

// —— 编辑账本窄出口（05 P4）——
Scanner::pipeline::IMarkerFuse* ScanWorkflow::markerFuse() {
    return pipeline_ ? pipeline_->markerFuse() : nullptr;
}
#ifdef JMW_BUILD_CUDA
Scanner::pipeline::ILaserFuse* ScanWorkflow::laserFuse() {
    return pipeline_ ? pipeline_->laserFuse() : nullptr;
}
#endif
Scanner::pipeline::FrameObsAccumulator* ScanWorkflow::obsAccumulator() {
    return pipeline_ ? &pipeline_->obs() : nullptr;
}

// ============================================================================
// 激光温度表装载——06 仓库档表 JSON → 09 LaserPlaneMapTempTable
// 格式与 laser_match_scan::LoadTempTable 同源：{"table":[{temperature,mapData}]}
// 档缺 mapData（工厂档现状＝仅温补相机参数）跳过；全缺返 nullptr（调用方降级 A）
// ============================================================================
std::shared_ptr<calib::LaserPlaneMapTempTable>
ScanWorkflow::buildLaserTableFromRepo() const {
    const auto* repo = ctx_ ? ctx_->calibRepo() : nullptr;
    if (!repo) return nullptr;
    std::shared_ptr<calib::LaserPlaneMapTempTable> table;
    try {
        const nlohmann::json raw = repo->planeMapTempTableRaw();
        const auto* tab = raw.contains("table") ? &raw["table"] : nullptr;
        if (!tab || !tab->is_array() || tab->empty()) return nullptr;
        table = std::make_shared<calib::LaserPlaneMapTempTable>();
        size_t loaded = 0, skipped = 0;
        for (const auto& entry : *tab) {
            if (!entry.contains("temperature") || !entry.contains("mapData")) {
                ++skipped;
                continue;
            }
            const double temp = entry["temperature"].get<double>();
            const auto& mapData = entry["mapData"];
            const int n = static_cast<int>(mapData.size());
            if (n <= 0) { ++skipped; continue; }
            calib::LaserPlaneMap pm;
            pm.temperature = temp;
            pm.totalPairs = n;
            cv::Mat m(n, 4, CV_32FC1);            // 每行 [xL, yL, uR, lineId]
            for (int i = 0; i < n; ++i) {
                const auto& row = mapData[i];
                m.at<float>(i, 0) = row[0].get<float>();
                m.at<float>(i, 1) = row[1].get<float>();
                m.at<float>(i, 2) = row[2].get<float>();
                m.at<float>(i, 3) = row[3].get<float>();
            }
            pm.leftToRightMap = std::move(m);
            table->table[temp] = std::move(pm);
            ++loaded;
        }
        if (table->table.empty()) return nullptr;
        JMW_LOG_INFO("02-ScanWorkflow",
            "[ScanWorkflow] 激光温度表装载: {} 档（跳过无 mapData 档 {}）", loaded, skipped);
    } catch (const std::exception& e) {
        JMW_LOG_WARN("02-ScanWorkflow", "[ScanWorkflow] 激光温度表解析异常（降级 A）: {}",
                     e.what());
        return nullptr;
    }
    return table;
}

Scanner::pipeline::FrameObsAccumulator& ScanWorkflow::obs() {
    // pipeline_ 会话私有件——调方保证仅会话装配后访问（stop 后仍存活至析构）
    return pipeline_->obs();
}

// P-4 景深热更转发（261002 §3.3.2）：无会话静默忽略（启动经快照对齐兜底）
void ScanWorkflow::setDepthOfField(int mode) {
    if (pipeline_) pipeline_->setDepthOfField(mode);
}

Scanner::pipeline::sched::FrameResultQueue<Scanner::pipeline::FrameResult>*
ScanWorkflow::outputQueue() {
    return pipeline_ ? &pipeline_->outputQueue() : nullptr;
}

Result ScanWorkflow::stop() {
    return stop(finalBAEnabled_);
}

Result ScanWorkflow::stop(bool withFinalBA) {
    if (state_ == WorkflowState::Idle) return Result::ok();
    // 完成回报（P5-T15）只在「活跃会话终止」时恰一次：重复 stop / 停后析构 /
    // Error 态（start 同步失败已由 gate 回滚 S2）不重报——重报=gate 侧非法转换噪声
    const bool reportFinish =
        (state_ == WorkflowState::Running || state_ == WorkflowState::Paused);
    state_ = WorkflowState::Stopping;
    if (pipeline_) {
        pipeline_->stop();          // 停止顺序归 07：lane 停止在释放槽、consumer 排空
        // —— 02-⑦ 尾批算（Q5 接线 260919）：终局遍＝GBA 全局优化＋重融合。
        //    261206：走不走由**提交时刻取样**的 withFinalBA 决定，不在此时才读开关
        //    （⑤重置提交后立即把开关恢复默认——后台线程晚读恒「开」，真机实证
        //    重置 3s 后 GBA＋激光重放照跑并把 153 万点写回刚清空的仓库）。
        //    必须在 pipeline_.reset() 前（obs 逐帧观测随 pipeline 存活）
        if (withFinalBA) {
            runFinalBA();
        } else {
            if (ctx_ && ctx_->sceneFeed()) ctx_->sceneFeed()->clearLiveMesh();
            JMW_LOG_WARN("02-ScanWorkflow",
                "[ScanWorkflow] 收尾跳过终局遍（提交时刻取样=不走）——⑤重置「不落库」口径："
                "不做全局优化／激光重放／入仓");
        }
        pipeline_.reset();          // 会话私有件（stop 后销毁，续扫=全新建）
    }
    state_ = WorkflowState::Completed;
    sessionEndTime_ = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    if (ctx_) {
        ctx_->publishEvent(EventType::ScanStopped);
    }
    JMW_LOG_INFO("02-ScanWorkflow", "[ScanWorkflow] 已停止（会话记账: 起={}ms 止={}ms 帧={}/融合={}）",
                 sessionStartTime_, sessionEndTime_, sessionFrames_, sessionFusedFrames_);
    // 合账钩子——app 侧注入调 gate->notifyCompleted 切 S2（§9 02-⑩）。
    // 02 不依赖 10：经 std::function 回调反向解耦（JMW_LOG 宏头在 10，
    // 以下按其展开格式直写 spdlog——输出与 JMW_LOG_INFO 等价，§8.2 生命周期）
    if (reportFinish && onFinished_) {
        // 会话终止账本（流程终点汇总——enrich 丢帧并入，与 07 会话结束账互补）
        JMW_LOG_INFO("02-ScanWorkflow",
            "[ScanWorkflow] 扫描会话终止: 已融合={} enrich丢帧={} 模式={}",
            processedFrameCount(), droppedSessionFrames(),
            scanMode_ == ScanMode::MarkerOnly ? "A(纯标记点)" : "B(标记点+激光)");
        onFinished_(true);
    }
    return Result::ok();
}

Result ScanWorkflow::setProgressCallback(WorkflowCallback cb) {
    callback_ = std::move(cb);
    // TODO(接入期): 帧级处理进度/故障经 EventBus（07 PipelineEventSink →
    // FaultOccurred 族）消费侧接线后透传 UI（现无逐帧进度源）
    return Result::ok();
}

// ============================================================================
// 02-⑦ 尾批算（Q5 接线 260919/完善 260920）：终局遍＝GBA 全局优化＋逐帧重融合
// ============================================================================
void ScanWorkflow::runFinalBA() {
    namespace sp = Scanner::pipeline;
    if (!pipeline_) return;
    const auto t0 = std::chrono::steady_clock::now();
    try {
        // 261004：标点会话（A 模式）跳过 GBA 批算——真机 4888 帧会话 PGO 单迭代
        // 分钟级（稠密闭环边×34K 参数，时间上限拦不住单迭代）；初值位姿直接
        // marker 重融合（秒级收口，质量 Degraded 如实标）。见 GlobalOptimObject
        // ::Config.skipBatchSolve 注释；激光会话（B/C/D）保留批算
        sp::GlobalOptimObject::Config goCfg;
        goCfg.skipBatchSolve = (scanMode_ == ScanMode::MarkerOnly);
        // 261029 D 线激光重放体素与 C 线同参 → 261206 改取 07 单一事实源
        // ScanPipeline::effectiveVoxelSizeMm（界面档→生效值）。原自钳「低于 0.25
        // 用 0.25」与实时链「低于下限用五链默认 0.5」分叉——界面档 0.1mm 时同趟
        // 重放点数虚高近一倍（真机实证：实时 225 万 → 终版 417 万，飞点过滤
        // 0.7s→8.9s）
        const float uiVoxelMm = static_cast<float>(ctx_ ? ctx_->voxelDensityMm() : 0.0);
        goCfg.laserVoxelSizeMm = sp::ScanPipeline::effectiveVoxelSizeMm(uiVoxelMm);
        JMW_LOG_INFO("02-ScanWorkflow",
            "[终局遍] 激光重放体素 {}mm（界面档 {}mm——与实时链同源 ScanPipeline::effectiveVoxelSizeMm）",
            goCfg.laserVoxelSizeMm, uiVoxelMm);
        // 261206 激光重放位姿一致性门（config global_ba.* 由 07 ScanPipeline 读入）：修正位姿
        // 若让同一批原料点的融合格数膨胀超限，放弃优化位姿、沿实时位姿重放
        if (pipeline_) {
            goCfg.laserPoseVoxelGate = pipeline_->laserPoseVoxelGate();
            goCfg.laserPoseVoxelInflateMax = pipeline_->laserPoseVoxelInflateMax();
            // 261212 自 zg_chain 沙盒移植：BA 后逐帧体检 ＋ Z6 终局构网（GPU 全量帧 / CPU 复刻）
            goCfg.frameHealth = pipeline_->gbaFrameHealthConfig();
            goCfg.zgOrigFusionEnabled = pipeline_->zgOrigFusionEnabled();
            goCfg.zgOrigFusionUseGpu = pipeline_->zgOrigFusionUseGpu();
            goCfg.zgOrigFusionCfg = pipeline_->zgOrigFusionConfig();
            if (pipeline_->zgOrigFusionFollowUiRes() && goCfg.laserVoxelSizeMm >= 0.01f) {
                goCfg.zgOrigFusionCfg.grid = static_cast<double>(goCfg.laserVoxelSizeMm);
            }
            goCfg.zgOrigFusionOutPath = pipeline_->zgOrigFusionOutPath();
            goCfg.zgOrigFusionMaxFrames = pipeline_->zgOrigFusionMaxFrames();
            goCfg.zgOrigFusionMinHitFrames = pipeline_->liveMeshMinHitFrames();
            goCfg.zgOrigFusionCarveSteps = pipeline_->liveMeshCarveSteps();
            goCfg.zgOrigFusionAutoFitGrid = pipeline_->zgOrigFusionAutoFitGrid();   // 261220 收工定档
            goCfg.zgOrigFusionGridBudgetSlots = pipeline_->zgOrigFusionGridBudgetSlots();
            goCfg.zgOrigFusionGridMaxFactor = pipeline_->zgOrigFusionGridMaxFactor();
            goCfg.tsdfMinHitFrames = pipeline_->tsdfMinHitFrames();          // 261226 三期全切：重放表与实时表同参
            goCfg.tsdfMaxSurfacePoints = pipeline_->tsdfMaxSurfacePoints();
            // 261226 收工「TSDF 接 MC」：全局优化后带截断带 TSDF＋经典 MC 出网格，顶点为终版点云（缺省）；
            // global_optim.finalSource=legacy 回到之前的「Z6 收工重放＋数据 TSDF 重放出终版点云」
            goCfg.finalSourceLegacy = pipeline_->finalSourceLegacy();
            goCfg.shellMcEnabled = pipeline_->shellMcEnabled();
            goCfg.shellMcTruncFactor = pipeline_->shellMcTruncFactor();
            goCfg.shellMcLateralFactor = pipeline_->shellMcLateralFactor();
            goCfg.shellMcMinHitFrames = pipeline_->shellMcMinHitFrames();
            goCfg.shellMcMinWeight = pipeline_->shellMcMinWeight();
            goCfg.shellMcRegridLoad = pipeline_->shellMcRegridLoad();
            goCfg.shellMcCornerRayGateDot = pipeline_->shellMcCornerRayGateDot();
            goCfg.tsdfBandFactor = pipeline_->tsdfBandFactor();
            goCfg.shellMcOutPath = pipeline_->shellMcOutPath();
        }
        sp::GlobalOptimObject go(goCfg);
        // 261206 激光编辑排除（按来源帧）：被删融合点所在体素格里的原料点不参与重放——
        // 原先只有下方「终版云按位置 0.5mm 剔除」一道，追不上全局优化的位姿修正
        //（趟 3：被删 28.5 万点只拦住 4.5 万）。重放体素与实时链同源（上面 effectiveVoxelSizeMm）
        // ——排除按实时体素格判，栅格必须一致
        // 261206 激光编辑排除（按来源帧）改走「删除账」，两本账合并（逐格取最大水位）：
        //   · 已定案的（续采时——07 在 M 启采时把已删点从融合算子真正移除）带帧水位，只对
        //     定案之前的帧生效：不动扫描仪重扫出来的点是新的，留在终版里；
        //   · 未定案的（关闭会话时仍有效的撤销历史）对全部帧生效（原口径）。
        // 原「终版云按位置 0.5mm 剔除」第二道随之撤掉：它分不清新旧点，会把定案后重扫
        // 出来的点一并剔掉（见下方入仓段）
        sp::LaserEditLedger editLedger =
            pipeline_ ? pipeline_->sealedLaserEditLedger() : sp::LaserEditLedger{};
        const size_t sealedGroups = editLedger.groupCount();
        if (!laserEditExclusions_.empty())                  // 未定案：对全部帧生效；容差取重放体素对角线
            editLedger.add(laserEditExclusions_, sp::LaserEditLedger::kAllFrames,
                           sp::laserEditTolMm(0.5f, goCfg.laserVoxelSizeMm));
        if (!editLedger.empty()) {
            go.setLaserEditLedger(editLedger);
            JMW_LOG_INFO("02-ScanWorkflow",
                "[终局遍] 激光编辑排除（按来源帧）: 未定案 {} 个位置＋已定案 {} 组（{} 个位置）",
                laserEditExclusions_.size(), sealedGroups, editLedger.positionCount());
        }
        sp::PipelineDeps deps;
        deps.sceneFeed = ctx_ ? ctx_->sceneFeed() : nullptr;
        if (!go.configure(deps).success) {
            JMW_LOG_WARN("02-ScanWorkflow", "[终局遍] GlobalOptimObject 装配失败——跳过");
            return;
        }
        if (!priorIds_.empty()) go.setExistingPrior(priorIds_, priorXyz_, {});
        // 261004 加固：原局部 CancelToken 无人能 cancel（GBA 卡住时关程序→
        // AppContext join 收尾线程→进程挂死被 Task 杀）。改用成员令牌
        // finalBACancel_：AppContext 关停路径调 cancelFinalBA() → 09 层 Ceres
        // 迭代回调 SOLVER_ABORT → 一次迭代内可打断，进程秒级可退。
        // 注意：令牌跨会话复用——新会话开扫时不应残留旧取消位，见 start() 处复位。
        const auto r = go.run(pipeline_->obs(), finalBAProgress_, finalBACancel_);
        const auto& out = go.output();
        const auto el = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        // GBA 终版标志点入 06 仓库（globalId 保真）
        if (ctx_ && ctx_->pointCloudBuffer() && !out.gbaMarkers.empty()) {
            std::vector<Scanner::data::MarkerRecord> recs;
            recs.reserve(out.gbaMarkers.size());
            for (const auto& m : out.gbaMarkers) {
                Scanner::data::MarkerRecord rec;
                rec.globalId = static_cast<uint32_t>(std::max(0, m.globalId));
                rec.pos = cv::Point3f(static_cast<float>(m.X.x),
                                      static_cast<float>(m.X.y),
                                      static_cast<float>(m.X.z));
                rec.normal = cv::Vec3f(0.f, 0.f, 1.f);
                recs.push_back(rec);
            }
            ctx_->pointCloudBuffer()->setMarkers(recs);
        }
        // 261031 GBA 终版标志点推 3D（与终版激光同世界系——「标志点/激光脱离」
        // 根治：GBA 软先验锚定使优化解世界系≠live R_init 世界系，激光重放已入
        // GBA 系而标志点显示此前停留在 live 系＝两云脱离）
        if (ctx_ && ctx_->sceneFeed() && !out.markerCloud.empty()) {
            finalMarkerCloud_ = out.markerCloud;
            // 261031 防冻结丢弃：GBA UnfreezeGuard 释放时序不保证在推送前
            //（后台线程竞态）——显式解冻再推（幂等，安全）
            ctx_->sceneFeed()->notifyFreeze(false);
            Scanner::pipeline::CloudViewHandle h;
            h.hostMarker = &finalMarkerCloud_;
            ctx_->sceneFeed()->pushCloudSnapshot(h);
            JMW_LOG_INFO("02-ScanWorkflow",
                "[终局遍] GBA 终版标志点 {} 个推 3D（与终版激光同系）",
                finalMarkerCloud_.size());
        } else if (!out.gbaMarkers.empty() && out.markerCloud.empty()) {
            JMW_LOG_WARN("02-ScanWorkflow",
                "[终局遍] gbaMarkers={} 但 markerCloud 空——近距合并清空",
                out.gbaMarkers.size());
        }
        // 终版激光融合云入 06 仓库（260920：优化后顶掉优化前 C 线版）
        // 261226 三期全切：终版点云三级回退都没成形 → 不替换，仓库里保留停采时的会话层快照
        if (out.laserReplayed && out.finalCloudSource == sp::FinalCloudSource::None)
            JMW_LOG_WARN("02-ScanWorkflow",
                "[终局遍] 激光终版未替换——保留会话层快照（停采全量快照）：{}", out.finalCloudReason);
        if (ctx_ && ctx_->pointCloudBuffer() && !out.laserXyzFinal.empty()) {
            // 261018 激光编辑排除原在此按「删除位置 0.5mm」空间剔除终版云；261206 起改由
            // GlobalOptimObject 按来源帧的「删除账」在重放时排除（见上方装配段）——按位置
            // 剔除分不清新旧点，会把续采定案后重扫出来的点一并剔掉。out 为 const——过滤
            // 结果（飞点过滤）落局部副本再入仓
            std::vector<float> finalLaser = out.laserXyzFinal;
            // 261206 视线法线随终版云（人工「带上法线」）：与点逐点对齐，随下面的编辑排除／
            // 飞点过滤同步剔除，入仓后经 setSessionCloudNormals 交仓库——关闭会话后的显示
            // 走扫描中同一条着色路径。与点数不齐＝弃用（防错位）
            std::vector<float> finalNrm = out.laserNrmFinal;
            if (finalNrm.size() != finalLaser.size()) finalNrm.clear();
            // —— 261030 飞点过滤（终版入仓前）：半径邻域统计——真表面点在
            // 5mm 半径内有邻域支撑（体素云密度 ~15 点/cm²），错配飞点随机
            // 落点孤立无邻。溯源实证：飞点 91% ＝帧内 2-5% 错配长尾（8.4%
            // 总量）；<2 邻居剔除。编辑排除后做（排除点已走，不算邻居）
            // 261213 提速（159.7s → <0.2s，100% 数学等价）：
            //   引理：边长 2.88mm 的子立方体体对角线 = 2.88×√3 = 4.988mm < 5.0mm，
            //   同一子格内任意两点距离必 ≤5mm → 子格点数 ≥3 时格内全部点 100% 满足
            //   ≥2 邻居，O(1) 直接放行（99.99% 的点零距离计算）；仅对极少数稀疏子格
            //   （点数 <3）再建 5mm 扁平 CSR 表做精确 27 邻格半径检查
            {
                const auto t0 = std::chrono::steady_clock::now();
                const size_t n = finalLaser.size() / 3;
                if (n > 1000) {
                    constexpr float kRadius = 5.0f;
                    constexpr float kRadius2 = kRadius * kRadius;
                    constexpr float kSubCell = 2.88f;     // 2.88 * sqrt(3) < 5.0mm
                    constexpr float kInvSub = 1.0f / kSubCell;
                    constexpr float kInvCell = 1.0f / kRadius;
                    constexpr int kMinNb = 2;
                    static constexpr int64_t kEmptyKey = std::numeric_limits<int64_t>::min();

                    auto packKey = [](int32_t cx, int32_t cy, int32_t cz) noexcept -> int64_t {
                        return (static_cast<int64_t>(cx & 0x1FFFFF) << 42)
                             | (static_cast<int64_t>(cy & 0x1FFFFF) << 21)
                             | static_cast<int64_t>(cz & 0x1FFFFF);
                    };
                    auto hash64 = [](int64_t kIn) noexcept -> size_t {
                        uint64_t k = static_cast<uint64_t>(kIn);
                        k ^= k >> 33; k *= 0xff51afd7ed558ccdULL;
                        k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL;
                        k ^= k >> 33;
                        return static_cast<size_t>(k);
                    };

                    // Stage A：2.88mm 子格开放寻址计数
                    struct SubSlot { int64_t key = kEmptyKey; uint32_t count = 0; };
                    size_t subCap = 64;
                    const size_t subTarget = std::max<size_t>(64, n / 8);
                    while (subCap < subTarget && subCap < (size_t(1) << 27)) subCap <<= 1;
                    std::vector<SubSlot> subTab(subCap);
                    size_t subMask = subCap - 1;
                    size_t subUniq = 0;
                    auto subRehash = [&](size_t newCap) {
                        std::vector<SubSlot> nt(newCap);
                        const size_t nm = newCap - 1;
                        for (const auto& s : subTab) {
                            if (s.key == kEmptyKey) continue;
                            size_t pos = hash64(s.key) & nm;
                            while (nt[pos].key != kEmptyKey) pos = (pos + 1) & nm;
                            nt[pos] = s;
                        }
                        subTab.swap(nt);
                        subMask = nm;
                    };
                    const float* fptr = finalLaser.data();
                    for (size_t i = 0; i < n; ++i) {
                        const int64_t k = packKey(
                            static_cast<int32_t>(std::floor(fptr[3 * i + 0] * kInvSub)),
                            static_cast<int32_t>(std::floor(fptr[3 * i + 1] * kInvSub)),
                            static_cast<int32_t>(std::floor(fptr[3 * i + 2] * kInvSub)));
                        if ((subUniq + 1) * 10 > subTab.size() * 6) subRehash(subTab.size() << 1);
                        size_t pos = hash64(k) & subMask;
                        while (true) {
                            if (subTab[pos].key == k) { ++subTab[pos].count; break; }
                            if (subTab[pos].key == kEmptyKey) {
                                subTab[pos].key = k; subTab[pos].count = 1; ++subUniq; break;
                            }
                            pos = (pos + 1) & subMask;
                        }
                    }

                    std::vector<uint8_t> keepMask(n, 1);
                    std::vector<uint32_t> sparseIdx;
                    sparseIdx.reserve(1024);
                    for (size_t i = 0; i < n; ++i) {
                        const int64_t k = packKey(
                            static_cast<int32_t>(std::floor(fptr[3 * i + 0] * kInvSub)),
                            static_cast<int32_t>(std::floor(fptr[3 * i + 1] * kInvSub)),
                            static_cast<int32_t>(std::floor(fptr[3 * i + 2] * kInvSub)));
                        size_t pos = hash64(k) & subMask;
                        while (subTab[pos].key != k) pos = (pos + 1) & subMask;
                        if (subTab[pos].count < static_cast<uint32_t>(kMinNb + 1))
                            sparseIdx.push_back(static_cast<uint32_t>(i));
                    }
                    subTab.clear();
                    subTab.shrink_to_fit();

                    // Stage B：仅对极少数稀疏子格内的点做精确 5mm 半径检查（扁平 CSR，本格优先）
                    size_t dropped = 0;
                    if (!sparseIdx.empty()) {
                        struct CellSlot { int64_t key = kEmptyKey; uint32_t begin = 0, count = 0; };
                        size_t cCap = 64;
                        const size_t cTarget = std::max<size_t>(64, n / 16);
                        while (cCap < cTarget && cCap < (size_t(1) << 27)) cCap <<= 1;
                        std::vector<CellSlot> cTab(cCap);
                        size_t cMask = cCap - 1;
                        size_t cUniq = 0;
                        auto cRehash = [&](size_t newCap) {
                            std::vector<CellSlot> nt(newCap);
                            const size_t nm = newCap - 1;
                            for (const auto& s : cTab) {
                                if (s.key == kEmptyKey) continue;
                                size_t pos = hash64(s.key) & nm;
                                while (nt[pos].key != kEmptyKey) pos = (pos + 1) & nm;
                                nt[pos] = s;
                            }
                            cTab.swap(nt);
                            cMask = nm;
                        };
                        for (size_t i = 0; i < n; ++i) {
                            const int64_t k = packKey(
                                static_cast<int32_t>(std::floor(fptr[3 * i + 0] * kInvCell)),
                                static_cast<int32_t>(std::floor(fptr[3 * i + 1] * kInvCell)),
                                static_cast<int32_t>(std::floor(fptr[3 * i + 2] * kInvCell)));
                            if ((cUniq + 1) * 10 > cTab.size() * 6) cRehash(cTab.size() << 1);
                            size_t pos = hash64(k) & cMask;
                            while (true) {
                                if (cTab[pos].key == k) { ++cTab[pos].count; break; }
                                if (cTab[pos].key == kEmptyKey) {
                                    cTab[pos].key = k; cTab[pos].count = 1; ++cUniq; break;
                                }
                                pos = (pos + 1) & cMask;
                            }
                        }
                        uint32_t off = 0;
                        for (auto& s : cTab) {
                            if (s.key == kEmptyKey) continue;
                            s.begin = off; off += s.count; s.count = 0;
                        }
                        std::vector<uint32_t> csrIdx(n);
                        for (size_t i = 0; i < n; ++i) {
                            const int64_t k = packKey(
                                static_cast<int32_t>(std::floor(fptr[3 * i + 0] * kInvCell)),
                                static_cast<int32_t>(std::floor(fptr[3 * i + 1] * kInvCell)),
                                static_cast<int32_t>(std::floor(fptr[3 * i + 2] * kInvCell)));
                            size_t pos = hash64(k) & cMask;
                            while (cTab[pos].key != k) pos = (pos + 1) & cMask;
                            csrIdx[cTab[pos].begin + cTab[pos].count++] = static_cast<uint32_t>(i);
                        }
                        constexpr int32_t dOrder[3] = {0, -1, 1};
                        for (uint32_t i : sparseIdx) {
                            const float x = fptr[3 * i + 0], y = fptr[3 * i + 1], z = fptr[3 * i + 2];
                            const int32_t cx = static_cast<int32_t>(std::floor(x * kInvCell));
                            const int32_t cy = static_cast<int32_t>(std::floor(y * kInvCell));
                            const int32_t cz = static_cast<int32_t>(std::floor(z * kInvCell));
                            int nb = 0;
                            for (int32_t dx : dOrder) {
                                if (nb >= kMinNb) break;
                                for (int32_t dy : dOrder) {
                                    if (nb >= kMinNb) break;
                                    for (int32_t dz : dOrder) {
                                        if (nb >= kMinNb) break;
                                        const int64_t k = packKey(cx + dx, cy + dy, cz + dz);
                                        size_t pos = hash64(k) & cMask;
                                        while (true) {
                                            const CellSlot& s = cTab[pos];
                                            if (s.key == k) {
                                                const uint32_t end = s.begin + s.count;
                                                for (uint32_t e = s.begin; e < end; ++e) {
                                                    const uint32_t j = csrIdx[e];
                                                    if (j == i) continue;
                                                    const float ddx = fptr[3 * j + 0] - x;
                                                    const float ddy = fptr[3 * j + 1] - y;
                                                    const float ddz = fptr[3 * j + 2] - z;
                                                    if (ddx * ddx + ddy * ddy + ddz * ddz <= kRadius2) {
                                                        if (++nb >= kMinNb) break;
                                                    }
                                                }
                                                break;
                                            }
                                            if (s.key == kEmptyKey) break;
                                            pos = (pos + 1) & cMask;
                                        }
                                    }
                                }
                            }
                            if (nb < kMinNb) {
                                keepMask[i] = 0;
                                ++dropped;
                            }
                        }
                    }

                    if (dropped > 0) {
                        std::vector<float> kept2;
                        kept2.reserve((n - dropped) * 3);
                        std::vector<float> keptN2;
                        if (!finalNrm.empty()) keptN2.reserve((n - dropped) * 3);
                        for (size_t i = 0; i < n; ++i) {
                            if (!keepMask[i]) continue;
                            kept2.push_back(fptr[3 * i + 0]);
                            kept2.push_back(fptr[3 * i + 1]);
                            kept2.push_back(fptr[3 * i + 2]);
                            if (!finalNrm.empty()) {
                                keptN2.push_back(finalNrm[3 * i + 0]);
                                keptN2.push_back(finalNrm[3 * i + 1]);
                                keptN2.push_back(finalNrm[3 * i + 2]);
                            }
                        }
                        finalLaser = std::move(kept2);
                        if (!finalNrm.empty()) finalNrm = std::move(keptN2);
                    }
                    const auto el = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t0).count();
                    JMW_LOG_WARN("02-ScanWorkflow",
                        "[终局遍] 飞点过滤: {} → {} 点（剔除孤立 {} 点＝{:.1f}%，"
                        "稀疏复核 {} 点，5mm 内 <{} 邻居，{}ms）",
                        n, n - dropped, dropped,
                        100.0 * dropped / n, sparseIdx.size(), kMinNb, el);
                }
            }
            ctx_->pointCloudBuffer()->pushSessionCloud(finalLaser);
            JMW_LOG_INFO("02-ScanWorkflow",
                "[终局遍] 激光终版入仓: {} 点（来源={}；替换 C 线中间版）", finalLaser.size() / 3,
                sp::finalCloudSourceName(out.finalCloudSource));
            // 261206 视线法线入仓（仓库会话法线通道）：关闭会话后的显示走扫描中同一条着色
            // 路径。这里只管 finalNrm 与 finalLaser 自身对齐；不齐则不设（显示不带着色，
            // 不崩不错位）。261211：入仓时仓库若按「已删位置记忆」滤了点（全局优化把点挪了
            // 毫米级，合法的点也会落进某个已删位置的容差内），会按同一批下标剔除法线——
            // 真机 261211 滤 271 点后法线长度不齐、关闭会话后显示一片平色，即此因
            if (!finalNrm.empty() && finalNrm.size() == finalLaser.size()) {
                ctx_->pointCloudBuffer()->setSessionCloudNormals(finalNrm);
                JMW_LOG_INFO("02-ScanWorkflow",
                    "[终局遍] 终版激光视线法线入仓: {} 点（关闭会话后的显示带着色）",
                    finalNrm.size() / 3);
            } else if (out.laserNrmFinal.empty()) {
                JMW_LOG_INFO("02-ScanWorkflow", "[终局遍] 终版激光无法线（重放未提供）——显示不带着色");
            } else {
                JMW_LOG_WARN("02-ScanWorkflow",
                    "[终局遍] 终版激光法线数 {} 与点数×3 {} 不齐——不设（显示不带着色）",
                    finalNrm.size(), finalLaser.size());
            }
        }
        // 261212 Z6 原版复刻构网成品直接推主界面 3D 视图显示（loadMeshFromMemory 内部一帧原子替换
        // 实时三角面，优化期间不提前清场）；若本次未产出终局网格（如纯标点或 Z6 关闭），优化完再清场
        // 261226 收工「TSDF 接 MC」：mc 模式（缺省）下这里推的是收工 TSDF＋MC 网格（顶点即终版点云），
        // legacy 模式才是 Z6 收工构网——通道与字段名不变
        if (ctx_ && ctx_->sceneFeed() && !out.zgOrigVertsOcv.empty() && !out.zgOrigTrisOcv.empty()) {
            ctx_->sceneFeed()->notifyFreeze(false);
            auto vPtr = std::make_shared<std::vector<float>>(out.zgOrigVertsOcv);
            auto tPtr = std::make_shared<std::vector<uint32_t>>(out.zgOrigTrisOcv);
            ctx_->sceneFeed()->pushFinalMesh(std::move(vPtr), std::move(tPtr));
            JMW_LOG_INFO("02-ScanWorkflow",
                "[终局遍] 收工成品网格推 3D 显示: 顶点={} 三角={}（{}；{}）",
                out.zgOrigMeshVerts, out.zgOrigMeshTris,
                out.finalCloudSource == sp::FinalCloudSource::McVertices ? "收工 TSDF＋MC 网格"
                                                                          : "Z6 收工构网（legacy）",
                out.zgOrigMeshPath.empty() ? "未落盘" : "落盘 " + out.zgOrigMeshPath);
        } else if (ctx_ && ctx_->sceneFeed()) {
            ctx_->sceneFeed()->clearLiveMesh();
        }
        // —— L4 产物仓库持久化（260920：优化后位姿＋GBA 标志点＋会话元信息
        //    落盘——隔天离线重优化/后处理重跑可用；仓目录=exe 旁 artifacts/）
        if (ctx_) {
            const std::string artDir = (std::filesystem::current_path() / "artifacts").string();
            Scanner::data::FileArtifactStore store(artDir);
            std::vector<unsigned char> blob;
            // 位姿数组
            std::vector<Scanner::data::ArtifactPose> artPoses;
            artPoses.reserve(out.poses.size());
            for (const auto& ps : out.poses) {
                Scanner::data::ArtifactPose ap;
                ap.frameId = ps.frameId;
                for (int j = 0; j < 9; ++j) ap.R[j] = ps.R[j];
                ap.T[0] = ps.t[0]; ap.T[1] = ps.t[1]; ap.T[2] = ps.t[2];
                artPoses.push_back(ap);
            }
            if (serializePoses(artPoses, blob) && store.put("scan/poses_optimized", blob))
                JMW_LOG_INFO("02-ScanWorkflow", "[L4] 位姿 {} 帧落盘 ← artifacts/scan/poses_optimized", artPoses.size());
            // GBA 标志点
            blob.clear();
            std::vector<Scanner::data::ArtifactMarker> artMarkers;
            artMarkers.reserve(out.gbaMarkers.size());
            for (const auto& m : out.gbaMarkers) {
                artMarkers.push_back({ m.X.x, m.X.y, m.X.z, m.globalId, m.covisCount });
            }
            // 【261121 守卫】GBA 失败/零点不落盘——防覆盖上一份好地图（261120
            // 实证链：算子配置失效→无有效观测→GBA fail 初值兜底 3 点→
            // markers_gba 被清空落盘→下会话 L4 读侧装 0 点＝上一份 31 点地图灭失）
            if (artMarkers.empty()) {
                JMW_LOG_WARN("02-ScanWorkflow",
                    "[L4] GBA 标志点为空（GBA 失败/无观测）——跳过落盘，"
                    "保留 artifacts/scan/markers_gba 既有内容");
            } else if (serializeMarkers(artMarkers, blob)
                       && store.put("scan/markers_gba", blob)) {
                JMW_LOG_INFO("02-ScanWorkflow", "[L4] GBA 标志点 {} 个落盘 ← artifacts/scan/markers_gba", artMarkers.size());
            }
            // 会话元信息
            blob.clear();
            Scanner::data::ArtifactSessionMeta meta{};
            meta.frameCount = out.frameCount;
            meta.initialRMSE = out.gbaStats.initialRMSE;
            meta.finalRMSE = out.gbaStats.finalRMSE;
            meta.quality = static_cast<int32_t>(out.quality);
            meta.gbaSuccess = out.gbaSuccess ? 1 : 0;
            meta.laserReplayed = out.laserReplayed ? 1 : 0;
            meta.elapsedMs = static_cast<uint64_t>(el);
            if (serializeSessionMeta(meta, blob) && store.put("scan/session_meta", blob))
                JMW_LOG_INFO("02-ScanWorkflow", "[L4] 会话元信息落盘 ← artifacts/scan/session_meta");
            // —— #7 大载荷落盘（终版激光点云二进制 PLY——零拷贝直写，5000 万点 ~1.5s）——
            if (!out.laserXyzFinal.empty()) {
                const auto plyPath = (std::filesystem::path(artDir) / "scan_laser_final.ply").string();
                const size_t nPts = out.laserXyzFinal.size() / 3;
                if (Scanner::data::fileio::exportPLYInterleaved(
                        plyPath, out.laserXyzFinal.data(), nPts))
                    JMW_LOG_INFO("02-ScanWorkflow",
                        "[L4] 终版激光 {} 点落盘（二进制 PLY）← {}", nPts, plyPath);
                else
                    JMW_LOG_WARN("02-ScanWorkflow", "[L4] 终版激光 PLY 落盘失败: {}", plyPath);
            }
            // —— #2 FrameObs checkpoint 自动化（崩溃恢复链——下次会话可 load）——
            {
                const auto ckptPath = (std::filesystem::path(artDir) / "scan_obs_checkpoint.dat").string();
                if (pipeline_->obs().saveCheckpoint(ckptPath).success)
                    JMW_LOG_INFO("02-ScanWorkflow",
                        "[L4] FrameObs checkpoint 落盘 ← {}（{} 帧）", ckptPath,
                        pipeline_->obs().frameCount());
            }
        }
        JMW_LOG_INFO("02-ScanWorkflow",
            "[终局遍] 完成 {}ms: GBA={} 帧={} 初RMSE={:.4f} 末RMSE={:.4f} 标志点={} "
            "激光重放={} 降级={} 质量={}（{}）",
            el, out.gbaSuccess ? "ok" : "fail(初值兜底)", out.frameCount,
            out.gbaStats.initialRMSE, out.gbaStats.finalRMSE,
            out.markerCloud.size(), out.laserReplayed, out.laserDegraded,
            static_cast<int>(out.quality), r.message);
    } catch (const std::exception& e) {
        JMW_LOG_ERROR("02-ScanWorkflow", "[终局遍] 异常（不影响会话收尾）: {}", e.what());
        // 260927：异常也发 100% 收口——否则进度弹窗永卡末次百分比（真机 50% 卡死
        // 实证：体素越界异常被吞后无任何完成信号）
        if (finalBAProgress_) {
            try { finalBAProgress_(100, "终局遍异常收口（降级）"); } catch (...) {}
        }
    } catch (...) {
        JMW_LOG_ERROR("02-ScanWorkflow", "[终局遍] 未知异常（不影响会话收尾）");
        if (finalBAProgress_) {
            try { finalBAProgress_(100, "终局遍未知异常收口（降级）"); } catch (...) {}
        }
    }
}

} // namespace Scanner::workflow
