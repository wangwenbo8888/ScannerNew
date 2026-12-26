// ScanPipeline.cpp — C 扫描流水线（261027 重构：五链独占——旧 lane 退役）
//
// 全链：06 SlotRing（相机帧）→ RtBridge（居中裁剪 2048×1536→1688×1400＋
// 帧温快照元数据）→ FiveChainExecutor（新算子五链）→ obs（GBA）＋仓库直写＋
// 点云显示（ISceneFeed 节流推送）。CMTT 曲线表与算子参数自 config/ 装载。
#include "pipelines/scan/ScanPipeline.h"

#include "pipelines/scan/fivechain/FiveChainAdapter.h"
#include "scanning/laser/laser_match_scan_v3/cmtt_table_loader.h"   // 原生 v3 CMTT
#include "jmw_op_contract.h"        // 261031 契约护栏（09 替换守护）
#include "jmw_op_contract_hash.h"   // 编译期期望指纹（构建期生成）

#include <chrono>
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <string_view>

#include "jmw_logging.h"

namespace Scanner::pipeline {

// —— 261027 名义温档标定装载（camera_calib.json——与产表/离线验证同源）——
namespace {
cv::Mat matFromJson22(const nlohmann::json& j, int rows, int cols) {
    cv::Mat m(rows, cols, CV_64F);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c)
            m.at<double>(r, c) = j.at(static_cast<size_t>(r))
                                     .at(static_cast<size_t>(c)).get<double>();
    return m;
}
} // namespace

// ============================================================================
// 装配注入
// ============================================================================
ScanPipeline::ScanPipeline(ScanConfig cfg)
    : cfg_(std::move(cfg)),
      obs_(static_cast<size_t>(cfg_.laserCacheBudgetMB) * (size_t{1} << 20)) {}

ScanPipeline::~ScanPipeline() {
    stop();                                        // 安全网：幂等
    delete fcAdapter_;
    fcAdapter_ = nullptr;
}

void ScanPipeline::attachRing(Scanner::data::SlotRing<Scanner::data::EnhancedFrame>& ring,
                              size_t dropThreshold) {
    ring_ = &ring;
    dropThreshold_ = dropThreshold;
}

void ScanPipeline::attachCalib(const cv::Mat& K1, const cv::Mat& D1, const cv::Mat& K2,
                               const cv::Mat& D2, int imageWidth, int imageHeight,
                               std::shared_ptr<const calib::LaserPlaneMapTempTable> laserTable) {
    K1_ = K1.clone(); D1_ = D1.clone();
    K2_ = K2.clone(); D2_ = D2.clone();
    imageWidth_ = imageWidth; imageHeight_ = imageHeight;
    laserTable_ = std::move(laserTable);
}

void ScanPipeline::attachSimSource(SimScanSource* src) {
    // 退役桩（02 兼容）：五链模式无中段模拟注入
    if (src != nullptr)
        JMW_LOG_WARN("07-ScanPipeline", "[ScanPipeline] attachSimSource 已退役（五链模式忽略）");
}

FrameObsAccumulator& ScanPipeline::obs() { return obs_; }

// ============================================================================
// configure — 会话边界装配（仓库/显示口＋事件 sink）
// ============================================================================
Scanner::Result ScanPipeline::configure(const PipelineDeps& deps) {
    if (state_.load() != State::Idle)
        return Result::fail("ScanPipeline::configure: 会话私有件，须新对象");
    // 261031 D1-lite 契约护栏：OperatorLib.dll 实时指纹 vs 本模块编译期
    // 期望（09 单独替换时若公共头已变，此处拒绝——换 DLL 不安全，需全量重编）
    {
        const char* live = jmw_op_contract_hash();
        if (std::string_view(live) != jmw::contract::op::hash) {
            JMW_LOG_ERROR("07-ScanPipeline",
                "[契约] OperatorLib.dll 指纹不一致：DLL={} 期望={} —— "
                "公共头已变，单纯替换 DLL 不安全，需全量重编",
                live, jmw::contract::op::hash);
            return Result::fail("OperatorLib contract hash mismatch "
                                "(重建 exe+07 或还原 OperatorLib.dll)");
        }
        JMW_LOG_INFO("07-ScanPipeline", "[契约] OperatorLib abi={} 指纹={}",
                     jmw_op_abi_version(), live);
    }
    cloudWarehouse_ = deps.cloudWarehouse;        // 仓库直写口（可空）
    sceneFeed_ = deps.sceneFeed;                  // 点云显示口（可空）
    sink_ = std::make_unique<EventBusEventSink>(nullptr);   // 事件上报（no-op 底座）
    state_.store(State::Configured);
    return Result::ok();
}

// ============================================================================
// start — 五链独占：CMTT 曲线表＋算子参数装载 → 适配器 → 实时链
// ============================================================================
// 261206 体素生效值（单一事实源，声明处见 ScanPipeline.h 注释）
float ScanPipeline::effectiveVoxelSizeMm(float configuredMm) {
    return configuredMm >= kVoxelFloorMm
               ? configuredMm
               : static_cast<float>(FiveChainConfig{}.voxelSizeMm);
}

Scanner::Result ScanPipeline::start() {
    switch (state_.load()) {
        case State::Idle:     return Result::fail("ScanPipeline::start: 须先 configure");
        case State::Running:  return Result::fail("ScanPipeline::start: 已在运行");
        case State::Paused:   return Result::fail("ScanPipeline::start: 暂停态请用 resume()");
        case State::Faulted:  return Result::fail("ScanPipeline::start: 已异常停（会话私有件）");
        case State::Stopped:  return Result::fail("ScanPipeline::start: 已停止（会话私有件）");
        case State::Configured: break;
    }
    if (!ring_) return Result::fail("ScanPipeline::start: 未 attachRing（输入源必备）");

    if (!fcAdapter_) {
        // 惰性装配（首 start 建）
            FiveChainConfig fcCfg;              // 沙盒 config_flat.json 值域默认
            fcCfg.laserEnabled = cfg_.enableLaser;   // 标点模式=false：跳过激光链（防崩溃）
            fcCfg.testFrameGate = cfg_.testFrameGate; // 261029 测试回放帧门（app 注入；可空=恒开）
        // 【261212 提速项①】标志点并行车道数改由 config pipeline_perf.markerLanes 控制
        //（真机 13:54 实测 markerLanes=1 单帧 35ms 硬锁 28fps，扔掉 135fps 相机 78% 真实帧；
        // 20 核 CPU 开 4 车道可将吞吐拉升至 90~110fps，且帧间位移缩 3 倍光流更稳）。
        // 缺节默认 4；env JMW_FC_LANES 仍最高优先。
        fcCfg.markerLanes = 4;
        // 体素生效值：档位 ≥ 下限按档位，否则五链默认（261103 用户定档 0.5）。与
        // 终局遍激光重放同源（effectiveVoxelSizeMm，261206——此前 02 重放自钳
        //「低于 0.25 用 0.25」，与实时链的「用五链默认」分叉）
        fcCfg.voxelSizeMm = effectiveVoxelSizeMm(cfg_.voxelSizeMm);
        if (cfg_.voxelSizeMm > 0 && cfg_.voxelSizeMm < kVoxelFloorMm) {
            JMW_LOG_WARN("07-ScanPipeline",
                "[ScanPipeline] 五链体素档 {}mm 低于下限——用 {}mm（261103 口径）",
                cfg_.voxelSizeMm, fcCfg.voxelSizeMm);
        }
        // 算子参数源（离线验证同参）：config/fivechain_operators.json
        //（env JMW_FC_OPSJSON 可指定路径；缺文件用产线默认参并 WARN）
        if (!fcOpsLoaded_) {
            const std::string opsPath = getenv("JMW_FC_OPSJSON") != nullptr
                ? std::string(getenv("JMW_FC_OPSJSON"))
                : "config/fivechain_operators.json";
            std::ifstream f(opsPath);
            if (f) {
                try {
                    nlohmann::json j;
                    f >> j;
                    if (j.contains("operators")) {
                        fcOpsJson_ = j.at("operators");
                        fcOpsLoaded_ = true;
                        JMW_LOG_INFO("07-ScanPipeline",
                            "[ScanPipeline] 五链算子参数装载: {}（离线验证同参）", opsPath);
                    }
                } catch (const std::exception& e) {
                    JMW_LOG_WARN("07-ScanPipeline",
                        "[ScanPipeline] 五链算子参数解析失败（用默认）: {}", e.what());
                }
            } else {
                JMW_LOG_WARN("07-ScanPipeline",
                    "[ScanPipeline] 五链算子参数缺失（{}）——用产线默认参", opsPath);
            }
        }
        // 261212 提速项①：从 config pipeline_perf.markerLanes 读取标志点并行车道数（1..12；env 优先）
        {
            if (fcOpsLoaded_ && fcOpsJson_.contains("pipeline_perf")
                && fcOpsJson_.at("pipeline_perf").is_object()) {
                const auto& pp = fcOpsJson_.at("pipeline_perf");
                if (pp.contains("markerLanes") && pp.at("markerLanes").is_number_integer())
                    fcCfg.markerLanes = pp.at("markerLanes").get<int>();
            }
            if (const char* e = getenv("JMW_FC_LANES")) fcCfg.markerLanes = atoi(e);
            if (fcCfg.markerLanes < 1) fcCfg.markerLanes = 1;
            if (fcCfg.markerLanes > 12) fcCfg.markerLanes = 12;
            JMW_LOG_INFO("07-ScanPipeline",
                "[ScanPipeline] 五链标志点并行车道: markerLanes={}（config pipeline_perf.markerLanes；env JMW_FC_LANES 覆盖）",
                fcCfg.markerLanes);
        }
        // 261205 全局优化输入门（终版卫生）：全程被观测少于 n 帧的标志点不进全局优化／终版
        //（只被观测一帧的自由点在 BA 里残差恒为零）。config global_ba.minObsPerMarker，缺省 1＝不滤
        {
            int minObs = 1;
            if (fcOpsLoaded_ && fcOpsJson_.contains("global_ba")
                && fcOpsJson_.at("global_ba").is_object()) {
                const auto& g = fcOpsJson_.at("global_ba");
                if (g.contains("minObsPerMarker") && g.at("minObsPerMarker").is_number_integer())
                    minObs = g.at("minObsPerMarker").get<int>();
            }
            obs_.setMinObsPerMarker(minObs);
            JMW_LOG_INFO("07-ScanPipeline",
                "[ScanPipeline] 全局优化输入门：标志点全程至少被观测 {} 帧才进全局优化"
                "（config global_ba.minObsPerMarker；1＝不滤）",
                obs_.minObsPerMarker());
        }
        // 261206 全局优化「激光重放位姿一致性门」（终版卫生）：关闭会话的激光重放若用一组
        // 帧间不自洽的优化位姿，同一批原料点的融合格数会成倍膨胀（真机趟 4 +111%＝「全局
        // 优化后蹦出来很多点」）。config global_ba.laserPoseVoxelGate（缺省 false＝原行为）／
        // laserPoseVoxelInflateMax（允许的膨胀率上限，缺省 0.05）；02 装配时取用
        {
            if (fcOpsLoaded_ && fcOpsJson_.contains("global_ba")
                && fcOpsJson_.at("global_ba").is_object()) {
                const auto& g = fcOpsJson_.at("global_ba");
                if (g.contains("laserPoseVoxelGate") && g.at("laserPoseVoxelGate").is_boolean())
                    laserPoseVoxelGate_ = g.at("laserPoseVoxelGate").get<bool>();
                if (g.contains("laserPoseVoxelInflateMax")
                    && g.at("laserPoseVoxelInflateMax").is_number())
                    laserPoseVoxelInflateMax_ = g.at("laserPoseVoxelInflateMax").get<double>();
            }
            JMW_LOG_INFO("07-ScanPipeline",
                "[ScanPipeline] 全局优化激光重放位姿一致性门：{}（config "
                "global_ba.laserPoseVoxelGate；膨胀率上限 {:.0f}%）",
                laserPoseVoxelGate_ ? "开" : "关", 100.0 * laserPoseVoxelInflateMax_);
        }
        // 261212 自 zg_chain 沙盒移植：BA 后逐帧体检（config global_ba.replayFrameHealthGate*）
        {
            gbaFrameHealth_ = GbaFrameHealthConfig{};
            if (fcOpsLoaded_ && fcOpsJson_.contains("global_ba")
                && fcOpsJson_.at("global_ba").is_object()) {
                const auto& g = fcOpsJson_.at("global_ba");
                gbaFrameHealth_.enabled = g.value("replayFrameHealthGate", false);
                gbaFrameHealth_.replayResidMm = g.value("replayResidMm", 2.0);
                gbaFrameHealth_.replayMinObs = g.value("replayMinObs", 0);
                gbaFrameHealth_.maxQuarantineFrac = g.value("maxQuarantineFrac", 0.5);
            }
            JMW_LOG_INFO("07-ScanPipeline",
                "[ScanPipeline] BA 后逐帧体检：{}（RMS<={:.2f}mm 观测>={} 率帽={:.0f}%）",
                gbaFrameHealth_.enabled ? "开" : "关",
                gbaFrameHealth_.replayResidMm, gbaFrameHealth_.replayMinObs,
                100.0 * gbaFrameHealth_.maxQuarantineFrac);
        }
        // 261212 自 zg_chain 沙盒移植：Z6 原版融合复刻重放构网（config zg_orig_fusion.*）
        {
            zgOrigFusionEnabled_ = false;
            zgOrigFusionUseGpu_ = false;
            zgOrigFusionFollowUiRes_ = true;
            zgOrigFusionCfg_ = zfo::OrigFusionConfig{};
            zgOrigFusionOutPath_ = "artifacts/zg_orig_fusion_mesh.ply";
            zgOrigFusionMaxFrames_ = 300;
            liveMeshMinHitFrames_ = 1;
            liveMeshCarveSteps_ = 0;
            zgOrigFusionAutoFitGrid_ = true;             // 261220 收工定档（缺省开）
            zgOrigFusionGridBudgetSlots_ = 45000000LL;
            zgOrigFusionGridMaxFactor_ = 8;
            if (fcOpsLoaded_ && fcOpsJson_.contains("zg_orig_fusion")
                && fcOpsJson_.at("zg_orig_fusion").is_object()) {
                const auto& zj = fcOpsJson_.at("zg_orig_fusion");
                zgOrigFusionEnabled_ = zj.value("enabled", false);
                zgOrigFusionUseGpu_ = (zj.value("backend", std::string("cpu")) == "gpu");
                zgOrigFusionFollowUiRes_ = zj.value("followUiResolution", true);
                zgOrigFusionCfg_ = zfo::OrigFusionConfig::fromJson(zj);
                zgOrigFusionOutPath_ = zj.value("outPath", zgOrigFusionOutPath_);
                zgOrigFusionMaxFrames_ = zj.value("maxFrames", zgOrigFusionMaxFrames_);
                // 261220 收工定档（设计 docs/plans/2026-12-20-点云融合切换TSDF-二期-design.md §5）
                zgOrigFusionAutoFitGrid_ = zj.value("autoFitGrid", true);
                zgOrigFusionGridBudgetSlots_ =
                    std::max<long long>(1LL, zj.value("gridBudgetSlots", 45000000LL));
                zgOrigFusionGridMaxFactor_ =
                    std::max(1, std::min(64, zj.value("gridMaxFactor", 8)));
            }
            if (fcOpsLoaded_ && fcOpsJson_.contains("live_mesh_preview")
                && fcOpsJson_.at("live_mesh_preview").is_object()) {
                const auto& lj = fcOpsJson_.at("live_mesh_preview");
                liveMeshMinHitFrames_ = std::max(1, std::min(16, lj.value("minHitFrames", 1)));
                liveMeshCarveSteps_ = std::max(0, std::min(16, lj.value("carveSteps", 0)));
            }
            JMW_LOG_INFO("07-ScanPipeline",
                "[ScanPipeline] Z6 终局构网：{}（backend={} grid={}mm windowScale={} maxFrames={} out={} "
                "autoFitGrid={} budget={}万 maxFactor={}）",
                zgOrigFusionEnabled_ ? "开" : "关",
                zgOrigFusionUseGpu_ ? "gpu(全量帧)" : "cpu(抽帧)",
                zgOrigFusionCfg_.grid, zgOrigFusionCfg_.windowScale,
                zgOrigFusionMaxFrames_, zgOrigFusionOutPath_,
                zgOrigFusionAutoFitGrid_ ? "开" : "关",
                zgOrigFusionGridBudgetSlots_ / 10000, zgOrigFusionGridMaxFactor_);
        }
        // 261220 底层点云数据来源（config pointcloud_fusion.*；
        // 设计 docs/plans/2026-12-20-点云融合切换TSDF-design.md）
        {
            pointcloudFinalMode_ = PointcloudFinalMode::FirstPoint;
            std::string unrecognized;
            if (fcOpsLoaded_ && fcOpsJson_.contains("pointcloud_fusion")
                && fcOpsJson_.at("pointcloud_fusion").is_object()) {
                const auto& pj = fcOpsJson_.at("pointcloud_fusion");
                pointcloudFinalMode_ = parsePointcloudFinalMode(
                    pj.value("finalCloud", std::string("firstpoint")),
                    PointcloudFinalMode::FirstPoint, &unrecognized);
                // 261221 二期步骤 2：扫描中数据点云来源＝数据 TSDF 快照（并行过渡：首点哈希及其上的
                // 编辑/续采不动）。缺省 firstpoint＝零行为变化、零显存代价。
                if (pj.value("liveCloud", std::string("firstpoint")) == "tsdf") {
                    fcCfg.liveCloudTsdf = true;
                    fcCfg.tsdfSlots = static_cast<size_t>(pj.value("liveTableSlots", 67108864));
                    fcCfg.tsdfMinHitFrames = std::max(1, std::min(16, pj.value("liveMinHitFrames", 1)));
                    fcCfg.tsdfRegridLoad = std::min(0.95, std::max(0.05, pj.value("regridLoad", 0.60)));
                    fcCfg.tsdfMaxGridMm = static_cast<float>(std::max(0.05, pj.value("liveMaxGridMm", 1.0)));
                    fcCfg.tsdfExtractMinIntervalMs = std::max(50, pj.value("liveExtractMinIntervalMs", 200));
                }
            }
            if (!unrecognized.empty()) {
                JMW_LOG_WARN("07-ScanPipeline",
                    "[ScanPipeline] pointcloud_fusion.finalCloud 认不出「{}」——按 firstpoint", unrecognized);
            }
            JMW_LOG_INFO("07-ScanPipeline",
                "[ScanPipeline] 终版点云来源：{}（config pointcloud_fusion.finalCloud）",
                pointcloudFinalMode_ == PointcloudFinalMode::Tsdf
                    ? "tsdf（Z6 TSDF 重放构网顶点＋视线法线）"
                    : "firstpoint（首点代表重放）");
            JMW_LOG_INFO("07-ScanPipeline",
                fcCfg.liveCloudTsdf
                    ? "[ScanPipeline] 扫描中点云来源：tsdf（数据 TSDF 表快照；{} 槽 minHitFrames={} regridLoad={} maxGrid={}mm 提取≥{}ms）"
                    : "[ScanPipeline] 扫描中点云来源：firstpoint（首点代表制）",
                fcCfg.tsdfSlots, fcCfg.tsdfMinHitFrames, fcCfg.tsdfRegridLoad, fcCfg.tsdfMaxGridMm,
                fcCfg.tsdfExtractMinIntervalMs);
        }
        // 261206 会话内续采（config session_resume.keepChainAlive，缺省关＝原行为「M 停采即
        // 停链」）：开＝M 停采为链保活暂停（地图／发号／融合云／观测保留、在飞帧排空后全量
        // 推送），M 启采原链续跑——首帧起只认对地图的配准，成功一次后恢复帧间光流
        {
            resumeKeepAlive_ = fc::fcSessionResumeOf(fcOpsJson_).keepChainAlive;
            JMW_LOG_INFO("07-ScanPipeline",
                "[ScanPipeline] 会话内续采（链保活暂停）：{}（config session_resume.keepChainAlive）",
                resumeKeepAlive_ ? "开——M 停采暂停、M 启采原链续跑" : "关——M 停采即停链，续扫请新会话");
        }
        fcAdapter_ = new FiveChainAdapter(fcCfg, obs_, cloudWarehouse_, sceneFeed_,
                                          fcOpsLoaded_ ? &fcOpsJson_ : nullptr);
        // v3 真表匹配需 CMTT 曲线表（leftToRightMap）。生产 laser_calib.json
        // planeMapTempTable 无此数据——CMTT sidecar 部署于
        // config/curve_map_temp_table.bin（标定产物不入 git；env JMW_FC_CMTT
        // 可指定路径）。缺表回退生产表＝v3 无表可查（WARN）
        std::shared_ptr<const calib::LaserPlaneMapTempTable> fcTable;
        {
            const std::string cmttPath = getenv("JMW_FC_CMTT") != nullptr
                ? std::string(getenv("JMW_FC_CMTT"))
                : "config/curve_map_temp_table.bin";
            std::string lerr;
            auto t = calib::LoadTempTableFromCmtt(cmttPath, 22.5, lerr);
            if (t) {
                // 【261115】uR 烘表 sidecar（沙盒 261108 方案 C 同款）：表同目录
                // curve_map_temp_table.ur_bias.json 存在时 uR+=biasPx[lid-1]。
                // 缺文件＝不烘（新机表无 sidecar 时零影响）。离线对拍实证：不烘
                // uR 系统偏 1~2px → 发卡边缘差 7.7%（对拍 3% 残差根因）。
                try {
                    // sidecar 命名＝表名 .bin→.ur_bias.json 替换（数据集约定）
                    std::string biasPath = cmttPath;
                    const auto pp = biasPath.find_last_of('.');
                    if (pp != std::string::npos
                        && biasPath.substr(pp) == ".bin")
                        biasPath = biasPath.substr(0, pp) + ".ur_bias.json";
                    std::ifstream bf(biasPath);
                    if (!bf && cmttPath.size() > 4) {
                        // 兜底：追加式（.bin.ur_bias.json）
                        std::ifstream bf2(cmttPath + ".ur_bias.json");
                        if (bf2) { bf = std::move(bf2); }
                    }
                    if (bf) {
                        nlohmann::json sj;
                        bf >> sj;
                        std::vector<float> bias;
                        if (sj.contains("biasPx") && sj.at("biasPx").is_array())
                            for (const auto& v : sj.at("biasPx"))
                                bias.push_back(v.get<float>());
                        if (bias.size() == 25) {
                            const calib::LaserPlaneMap* src = t->lookup(22.5);
                            auto baked =
                                std::make_shared<calib::LaserPlaneMapTempTable>();
                            calib::LaserPlaneMap dst;
                            dst.temperature = src->temperature;
                            cv::Mat m = src->leftToRightMap.clone();
                            for (int i = 0; i < m.rows; ++i) {
                                cv::Vec4f& e = m.at<cv::Vec4f>(i);
                                const int lid = cvRound(e[3]);
                                if (lid >= 1 && lid <= 25)
                                    e[2] += bias[static_cast<size_t>(lid - 1)];
                            }
                            dst.leftToRightMap = m;
                            dst.totalPairs = src->totalPairs;
                            baked->table[22.5] = std::move(dst);
                            t = baked;
                            JMW_LOG_INFO("07-ScanPipeline",
                                "[ScanPipeline] uR 烘表生效（bias L1={:.3f} L25={:.3f}px）",
                                bias[0], bias[24]);
                        }
                    }
                } catch (const std::exception&) {
                    // 坏 sidecar＝不烘（保持裸表行为）
                }
                fcTable = t;
                JMW_LOG_INFO("07-ScanPipeline",
                    "[ScanPipeline] 五链 CMTT 曲线表装载: {}（referenceTemp={:.1f}℃）",
                    cmttPath, t->referenceTemperature);
            } else {
                JMW_LOG_WARN("07-ScanPipeline",
                    "[ScanPipeline] 五链 CMTT 曲线表缺失（{}: {}）——回退生产 "
                    "planeMap 表（无 leftToRightMap，v3 激光匹配将无表可查！）",
                    cmttPath, lerr);
            }
        }
        // 261007 交叉扫描：第二张 CMTT（V 管右斜）——env JMW_FC_CMTT_V 或
        // config/curve_map_temp_table_V.bin；缺表回退单表（tableEven=tableOdd）
        std::shared_ptr<const calib::LaserPlaneMapTempTable> fcTable2;
        {
            const std::string cmttVPath = getenv("JMW_FC_CMTT_V") != nullptr
                ? std::string(getenv("JMW_FC_CMTT_V"))
                : "config/curve_map_temp_table_V.bin";
            std::string lerr2;
            auto t2 = calib::LoadTempTableFromCmtt(cmttVPath, 22.5, lerr2);
            if (t2) {
                fcTable2 = t2;
                JMW_LOG_INFO("07-ScanPipeline",
                    "[ScanPipeline] 五链 CMTT V管(右斜)装载: {}（referenceTemp={:.1f}℃）",
                    cmttVPath, t2->referenceTemperature);
            } else {
                JMW_LOG_INFO("07-ScanPipeline",
                    "[ScanPipeline] V管 CMTT 缺失（{}: {}）——单表模式（tableEven=tableOdd）",
                    cmttVPath, lerr2);
            }
        }
        // 261007 交叉扫描：C 管（深孔）＋ D 管（精细）CMTT
        {
            const std::string cmttCPath = "config/curve_map_temp_table_C.bin";
            std::string lerrC;
            auto tC = calib::LoadTempTableFromCmtt(cmttCPath, 22.5, lerrC);
            if (tC) {
                fcAdapter_->setTubeTable(2, tC);
                JMW_LOG_INFO("07-ScanPipeline",
                    "[ScanPipeline] 五链 CMTT C管(深孔)装载: {}（referenceTemp={:.1f}℃）",
                    cmttCPath, tC->referenceTemperature);
            } else {
                JMW_LOG_WARN("07-ScanPipeline",
                    "[ScanPipeline] C管 CMTT 装载失败（{}: {}）——回退T管表", cmttCPath, lerrC);
            }
        }
        {
            const std::string cmttDPath = "config/curve_map_temp_table_D.bin";
            std::string lerrD;
            auto tD = calib::LoadTempTableFromCmtt(cmttDPath, 22.5, lerrD);
            if (tD) {
                fcAdapter_->setTubeTable(3, tD);
                JMW_LOG_INFO("07-ScanPipeline",
                    "[ScanPipeline] 五链 CMTT D管(精细)装载: {}（referenceTemp={:.1f}℃）",
                    cmttDPath, tD->referenceTemperature);
            } else {
                JMW_LOG_WARN("07-ScanPipeline",
                    "[ScanPipeline] D管 CMTT 装载失败（{}: {}）——回退T管表", cmttDPath, lerrD);
            }
        }
        fcAdapter_->attachCalib(K1_, D1_, K2_, D2_, imageWidth_, imageHeight_,
                                fcTable ? fcTable : laserTable_,
                                fcTable2);
        // 【261115】测试数据回放（真机显示链验证口）：JMW_FC_REPLAY_DIR=<帧目录>
        // 时装载测试帧覆写帧源（raw bin/PNG 同离线对拍口径；单遍播放、M 键启停、
        // 真机显示/融合链全程照常）。配套 env：JMW_FC_CMTT/JMW_FC_CAMJSON 指测试
        // 标定；帧目录同目录放 ur_bias sidecar 自动烘表。
        if (const char* replayDir = getenv("JMW_FC_REPLAY_DIR")) {
            const auto rl = fcAdapter_->loadTestData(replayDir);
            if (rl.success) {
                JMW_LOG_INFO("07-ScanPipeline",
                    "[ScanPipeline] 测试回放已装载: {}（M 键启停，单遍）", replayDir);
            } else {
                JMW_LOG_WARN("07-ScanPipeline",
                    "[ScanPipeline] 测试回放装载失败（按在线流继续）: {} {}",
                    replayDir, rl.message);
            }
        }
        // 名义温档立体标定（config/camera_calib.json——产表同源；env
        // JMW_FC_CAMJSON 可指定路径；缺文件回退逐帧快照注入并 WARN）
        {
            const std::string camPath = getenv("JMW_FC_CAMJSON") != nullptr
                ? std::string(getenv("JMW_FC_CAMJSON"))
                : "config/camera_calib.json";
            std::ifstream cf(camPath);
            if (cf) {
                try {
                    nlohmann::json j;
                    cf >> j;
                    const auto& table = j.at("stereoRectifyTempTable").at("table");
                    // 就近 22.5℃（标定参考温）——与离线验证同档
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
                    if (tier != nullptr) {
                        fcAdapter_->attachStereoNominal(
                            matFromJson22(tier->at("R1"), 3, 3),
                            matFromJson22(tier->at("R2"), 3, 3),
                            matFromJson22(tier->at("P1"), 3, 4),
                            matFromJson22(tier->at("P2"), 3, 4),
                            matFromJson22(tier->at("Q"), 4, 4),
                            matFromJson22(tier->at("compensatedCameraMatrixL"), 3, 3),
                            matFromJson22(tier->at("compensatedCameraMatrixR"), 3, 3),
                            matFromJson22(j.at("intrinsic").at("left").at("dist_coeffs"), 1, 5),
                            matFromJson22(j.at("intrinsic").at("right").at("dist_coeffs"), 1, 5),
                            matFromJson22(j.at("extrinsic").at("R"), 3, 3),
                            matFromJson22(j.at("extrinsic").at("T"), 3, 1));
                        JMW_LOG_INFO("07-ScanPipeline",
                            "[ScanPipeline] 五链名义温档标定装载: {}（tier={}℃）",
                            camPath, bestT);
                    }
                } catch (const std::exception& e) {
                    JMW_LOG_WARN("07-ScanPipeline",
                        "[ScanPipeline] 名义温档标定解析失败（回退快照注入）: {}", e.what());
                }
            } else {
                JMW_LOG_WARN("07-ScanPipeline",
                    "[ScanPipeline] camera_calib.json 缺失（{}）——回退逐帧快照注入",
                    camPath);
            }
        }
    }
    // 仓库会话边界：既有内容折入基线前缀
    if (cloudWarehouse_) cloudWarehouse_->beginCloudSession();
    auto rs = fcAdapter_->startRealtime(*ring_, dropThreshold_);
    if (!rs.success) {
        delete fcAdapter_;
        fcAdapter_ = nullptr;
        return Result::fail("ScanPipeline::start: 五链实时链启动失败: " + rs.message);
    }
    fcActive_ = true;
    state_.store(State::Running);
    JMW_LOG_INFO("07-ScanPipeline",
        "[ScanPipeline] 五链会话启动: voxel={}mm dropThreshold={} seedMarkers={} "
        "（旧 lane 已退役；v1 限制：无 pause/检查点/编辑账本）",
        effectiveVoxelSizeMm(cfg_.voxelSizeMm), dropThreshold_,
        cfg_.existingMarkers.size());
    return Result::ok();
}

// ============================================================================
// stop — 五链收尾：桥停→执行器排水→收割 join→终局全量推送→清环
// ============================================================================
void ScanPipeline::stop() {
    if (state_.load() == State::Idle) return;
    if (fcActive_) {
        if (fcAdapter_) fcAdapter_->stopRealtime();
        fcActive_ = false;
        state_.store(State::Stopped);
        if (ring_) ring_->resetForNewSession();   // 下会话从 0 抓
        return;
    }
    state_.store(State::Stopped);
    if (ring_) ring_->resetForNewSession();
}

bool ScanPipeline::isRunning() const {
    return state_.load() == State::Running;
}

// ============================================================================
// pause / resume — 261206 会话内续采（config session_resume.keepChainAlive）
// 人工报「删除后续采接不上」（真机趟 4）：原 pause 即停止——五链无暂停态，stopRealtime 拆链、
// 标志点地图随之销毁；M 键再启采 resume() 返回失败而 app 照记「恢复续采」。开关打开时：
// M 停采＝链保活暂停（地图／发号／融合云／观测保留，在飞帧排空后全量推送），M 启采＝原链
// 续跑。recover — 原地恢复已随旧 lane 退役
// ============================================================================
void ScanPipeline::pause() {
    if (state_.load() != State::Running) return;
    if (resumeKeepAlive_ && fcActive_ && fcAdapter_) {
        fcAdapter_->pauseRealtime();
        state_.store(State::Paused);
        JMW_LOG_INFO("07-ScanPipeline",
            "[ScanPipeline] pause: 五链链保活暂停（地图/观测保留，就绪态可编辑）——"
            "M 键续采走 resume()");
        return;
    }
    JMW_LOG_WARN("07-ScanPipeline",
        "[ScanPipeline] pause: 五链无暂停态——转为停止（已融合数据保留，续扫请新会话）");
    stop();
}

Scanner::Result ScanPipeline::resume() {
    if (state_.load() != State::Paused)
        return Result::fail("ScanPipeline::resume: 非暂停状态");
    if (!fcActive_ || !fcAdapter_)
        return Result::fail("ScanPipeline::resume: 五链无暂停态（续扫请新会话 start）");
    const Result r = fcAdapter_->resumeRealtime();
    if (!r.success) return Result::fail("ScanPipeline::resume: " + r.message);
    state_.store(State::Running);
    JMW_LOG_INFO("07-ScanPipeline", "[ScanPipeline] resume: 五链原链续跑（{}）", r.message);
    return r;
}

void ScanPipeline::setLiveEditExclusions(const std::vector<cv::Point3f>& deletedPositions,
                                         float tolMm) {
    if (fcActive_ && fcAdapter_) fcAdapter_->setLiveEditExclusions(deletedPositions, tolMm);
}

void ScanPipeline::appendLiveEditExclusions(const std::vector<cv::Point3f>& newlyDeletedPositions,
                                            float tolMm) {
    if (fcActive_ && fcAdapter_) fcAdapter_->appendLiveEditExclusions(newlyDeletedPositions, tolMm);
}

LaserEditLedger ScanPipeline::sealedLaserEditLedger() const {
    return fcAdapter_ ? fcAdapter_->sealedLaserEditLedger() : LaserEditLedger{};
}

bool ScanPipeline::lastResumeSealedDeletions() const {
    return fcAdapter_ && fcAdapter_->lastResumeSealed();
}

Scanner::Result ScanPipeline::recover() {
    return Result::fail("ScanPipeline::recover: 原地恢复已随旧 lane 退役（重建会话）");
}

// —— 旧 lane 遗留接口桩（02 兼容）——
void ScanPipeline::setDepthOfField(int mode) {
    (void)mode;
    JMW_LOG_WARN("07-ScanPipeline",
        "[ScanPipeline] setDepthOfField 已退役（旧固定视差补偿件——五链 v3 真表匹配无需）");
}
void ScanPipeline::setDofRange(double nMin, double nMax, double fMin, double fMax) {
    (void)nMin; (void)nMax; (void)fMin; (void)fMax;   // 同上——no-op
}
uint64_t ScanPipeline::consumedFrames() const { return 0; }
uint64_t ScanPipeline::droppedFrames() const { return 0; }

} // namespace Scanner::pipeline
