// ============================================================================
// AppContext.cpp — 应用层装配实现
// ============================================================================

#include "AppContext.h"
#include "SceneFeedAdapter.h"
#include "FrameBuffer.h"
#include "PointCloudBuffer.h"
#include "DeviceStateCache.h"

#include <algorithm>
#include <cstdlib>              // std::getenv——JMW_SIM_MARKERS_PLY 数据集可写
#include <fstream>
#include <sstream>
#include <filesystem>
#include <system_error>
#include <QTimer>
#include <nlohmann/json.hpp>
#include "sched/CpuTopology.h"   // 自检起点 CPU 拓扑记录（2026-09-01）
#include "pipelines/scan/SimScanSource.h"   // 中段模拟提取源（UI 开关组装）
#include "pipelines/photogram/PhotogrammetryAdapter.h"   // 261129 摄影测量后台重建（07）
#include "file_io.h"             // fileio::importPLY（激光数据集文件装载）
#include "CalibrationRepository.h"
#include "WorkflowArtifactStore.h"   // ⑤重置 artifacts 清理（261004）
#include "StateMachine.h"
#include "ParameterManager.h"
#include "FaultHandler.h"
#include "CommandGate.h"
#include "DefaultCommands.h"
#include "PerfMonitor.h"
#include "jmw_logging.h"
#include "base/EventBus.h"
#include "modules/08_DeviceManager/DeviceManager.h"
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>   // 261107 帧转储 cv::imwrite
#include "modules/08_DeviceManager/CameraFactory.h"   // 相机工厂契约（实现细节收在 08）
#include "modules/08_DeviceManager/HardwareMonitor.h"
#include "modules/08_DeviceManager/SelfCheckCollector.h"
#include "modules/08_DeviceManager/LicenseGate.h"   // 授权码校验（过渡件，design.md §二）
#include "WorkflowContext.h"
#include "ScanWorkflow.h"
#include "CalibrationWorkflow.h"
#include "calibration/client_compute/client_calib_compute.h"   // 261128 客户端标定计算链（09）
#include <cstdio>    // 261128 客户端标定会话目录时间戳
#include <ctime>
#include "PostProcessWorkflow.h"
#include <spdlog/spdlog.h>

namespace {
// A-T17：08→10 健康桥（08 不链 10——app 组合根适配，10 设计 P3）。poll() 驱动
// 挂 MainWindow 既有 m_infoTimer（1s；AppContext 无 Qt 依赖不持定时器）
struct HealthAdapter final : Scanner::service::IHealthProvider {
    Scanner::device::HardwareMonitor* hw = nullptr;
    explicit HealthAdapter(Scanner::device::HardwareMonitor* h) : hw(h) {}
    Scanner::HealthMetrics snapshot() const override {
        return hw ? hw->snapshot() : Scanner::HealthMetrics{};
    }
};
} // namespace

// 抽检转储 probe 配置读取（config/fc_dump.json probe 段）：装配期初值
//（initialize）与会话布防（armScanSession）两处共用同源口径；缺文件/缺节/
// 损坏一律回缺省（关/1000，不拦扫描装配）。直接用 nlohmann 读，不引 07 内部
// 头（fc_probe.h 带 CUDA 依赖，禁入 exe 编译）
namespace {
struct ProbeFileConfig {
    bool enabled = false;    // probe.enabled（缺省关）
    long maxFrames = 1000;   // probe.maxFrames（缺省 1000；非正值回退缺省）
};
ProbeFileConfig loadProbeConfigFromFile() {
    ProbeFileConfig cfg;
    try {
        std::ifstream fin("config/fc_dump.json");
        if (!fin.is_open()) return cfg;          // 缺文件——缺省口径
        nlohmann::json j;
        fin >> j;
        const auto& p = j.at("probe");
        cfg.enabled = p.value("enabled", false);
        cfg.maxFrames = p.value("maxFrames", 1000L);
    } catch (const std::exception&) {
        return ProbeFileConfig{};                // 缺节/损坏——缺省口径兜底
    }
    if (cfg.maxFrames <= 0) cfg.maxFrames = 1000;   // 非法上限回退缺省
    return cfg;
}
} // namespace

AppContext::AppContext() {}
AppContext::~AppContext() { shutdown(); }

void AppContext::initialize() {
    // === Infra ===
    eventBus_ = std::make_unique<Scanner::infra::EventBus>();

    // === Data ===
    frameBuffer_      = std::make_unique<Scanner::data::FrameBuffer>(60);
    pointCloudBuffer_ = std::make_unique<Scanner::data::PointCloudBuffer>();
    deviceStateCache_ = std::make_unique<Scanner::data::DeviceStateCache>();
    calibRepo_ = std::make_unique<Scanner::data::CalibrationRepository>();
    // 标定档案归 config/（2026-09-06 口径：相机 calibration.json＋同目录
    // laser_calib.json 工厂档自动合并——CalibrationRepository 按父目录找）
    if (const auto lr = calibRepo_->load("config/calibration.json"); !lr.success)
        JMW_LOG_INFO("app-AppContext", "[AppContext] 启动未装载标定仓库档（{}）——首次标定后生成", lr.message);

    // === Service ===
    stateMachine_   = std::make_unique<Scanner::service::StateMachine>(eventBus_.get());
    paramManager_   = std::make_unique<Scanner::service::ParameterManager>();
    faultHandler_   = std::make_unique<Scanner::service::FaultHandler>(eventBus_.get());

    faultHandler_->setStateMachine(stateMachine_.get());
    // A-T17：安全停回调兑现 08 门面（:46 TODO）——FaultHandler 档案触发时设备回空闲
    faultHandler_->setSafeStopCallback([this] {
        if (deviceManager_) deviceManager_->toIdle();
    });
    faultHandler_->start();

    // 08 故障桥（P0-2，10 文档 §2.4 待办②）：外部 Error 级 FaultOccurred（08 相机/串口/
    // 温度等）→ 完整故障链 S7 安全停机。EventBus 同步分发持总线锁——锁内不得调
    // transition（StateChanged publish 重入死锁），故 QTimer 延后到主线程事件循环执行。
    // 档层记档仍由 FaultHandler 订阅完成；本桥只补「转态＋safeStop＋红灯」链段。
    faultBridgeSubId_ = eventBus_->subscribe(Scanner::EventType::FaultOccurred,
        [this](const Scanner::Event& evt) {
            if (evt.param1 < static_cast<int64_t>(Scanner::FaultSeverity::Error)) return;
            const auto cur = stateMachine_
                ? stateMachine_->getCurrentState() : Scanner::service::SystemState::Init;
            if (cur == Scanner::service::SystemState::PostProcessing ||
                cur == Scanner::service::SystemState::FaultSelfCheck)
                return;  // 与 handler 口径一致：S6 保活/S7 已停机不重转
            QTimer::singleShot(0, this, [this] {
                if (!stateMachine_) return;
                if (stateMachine_->getCurrentState() ==
                    Scanner::service::SystemState::FaultSelfCheck)
                    return;  // 已转 S7（防多帧风暴重复转）
                if (stateMachine_->transition(Scanner::EventType::FaultOccurred).success) {
                    if (deviceManager_) deviceManager_->toIdle();  // safeStop 语义（对齐直调口）
                    if (eventBus_) {
                        Scanner::Event led;
                        led.type = Scanner::EventType::LedControl;
                        led.param1 = 1;  // 红
                        eventBus_->publish(led);
                    }
                    JMW_LOG_WARN("app-AppContext",
                                 "[AppContext] 故障桥：外部 Error 级故障→S7 安全停机（led 红）");
                }
                // G8：设备红灯随 Error 故障（无论转态成败——红优先于状态映射）
                if (deviceManager_) deviceManager_->setDeviceLed(2);
            });
        });

    // G8 设备指示灯（260927 补缺口·协议(2) N14 S1-S4）：状态机切态随发状态回显
    // ——S1 黄 Init/S2 红 Fault/S3 绿 Standby·PostProcessing/S4 蓝 Calibrating·扫描；
    // 去重归 DeviceManager（同码不重发）；MCU 未开时编队直返，open 成功后补发当前态
    ledSubId_ = eventBus_->subscribe(Scanner::EventType::StateChanged,
        [this](const Scanner::Event& evt) {
            if (!deviceManager_) return;
            using S = Scanner::service::SystemState;
            const auto s = static_cast<S>(evt.param2);   // param2=新态（◆图标同口径）
            const int led = s == S::Init              ? 1   // 黄（初始化）
                           : s == S::FaultSelfCheck    ? 2   // 红（故障）
                           : (s == S::Standby || s == S::PostProcessing) ? 3   // 绿
                           : 4;                              // 蓝（标定/扫描两态）
            deviceManager_->setDeviceLed(led);
        });

    // 261002 M 停采→工作流同步暂停（暂停态可编辑）：原 M 停只停设备（N11 H0），
    // 工作流仍 Running——isScanSessionPaused()=false，编辑门禁拒，须点模式键
    // 二次关会话才能编辑。现订阅采集翻转沿（08 广播 UserDefined p1=2000）：
    // 停→scanWf pause（就绪态，编辑门开）；M 再启→resume 续采。
    // 标定五态等无扫描会话场景：isScanSessionActive=false 自动跳过
    // P-4 景深热更：p1=114（上键双击切档）→ 02→07 转发（扫描中立即生效）
    captureStateSubId_ = eventBus_->subscribe(Scanner::EventType::UserDefined,
        [this](const Scanner::Event& evt) {
            if (evt.param1 == 114) {
                if (scanWf_) scanWf_->setDepthOfField(static_cast<int>(evt.param2));
                return;
            }
            if (evt.param1 != 2000 || !scanWf_) return;
            using WS = Scanner::workflow::WorkflowState;
            const auto st = scanWf_->getState();
            if (evt.param2 == 0) {
                if (st == WS::Running) {
                    scanWf_->pause();
                    JMW_LOG_INFO("app-AppContext",
                        "[AppContext] 采集停止→工作流暂停（就绪态，可编辑）");
                }
            } else if (st == WS::Paused) {
                // 261206：如实记录恢复结果——此前不看返回值、恢复失败也记「恢复续采」
                // （真机趟 4：M 停采即停链，M 启采后设备在采集、帧无人消费）
                const auto rr = scanWf_->resume();
                if (rr.success) {
                    JMW_LOG_INFO("app-AppContext", "[AppContext] 采集重启→工作流恢复续采：{}",
                                 rr.message);
                    // 261206 续采＝此前的删除定案——通知 UI 侧（带上是否已定案）
                    if (onScanResumed_) {
                        try {
                            onScanResumed_(scanWf_->lastResumeSealedDeletions());
                        } catch (...) {
                        }
                    }
                } else {
                    JMW_LOG_ERROR("app-AppContext",
                        "[AppContext] 采集重启但工作流恢复失败：{} —— 帧不被处理；"
                        "请关闭会话后新开会话续扫", rr.message);
                }
            }
        });

    commandGate_ = std::make_unique<Scanner::service::CommandGate>(stateMachine_.get(), eventBus_.get());
    // P5-T14 01 标定接线：注册前逐个填 handler（DefaultCommands 返回时全空）
    auto specs = Scanner::service::makeDefaultCommandSpecs();
    for (auto& spec : specs) {
        if (spec.name == "start_calibration") {
            // 点火语义：initialize（参数校验）+ start 均毫秒级返回——start() 异步启
            // A 姿态采集（07 收口 watcher 线程），B 批算在专属 calibThread_，handler
            // 即返不阻塞；同步失败（缺参/A 启动失败）返回 fail 由 gate 回滚 S2（§3.3）。
            // finish_calibration（触发型）handler 留空：收尾由工作流跑完经 onFinished_
            // 回调 notifyCompleted 合账（下方 calibWf_ 装配处注入）
            spec.handler = [this]() {
                if (!calibWf_) return Scanner::Result::fail("标定工作流未装配");
                auto r = calibWf_->initialize();
                if (!r.success) return r;
                return calibWf_->start();
            };
        }
        if (spec.name == "start_scan") {
            // pre（§9 02-①）：参数就绪谓词——查 06 标定仓库 readyForScan（缺哪样报哪样）。
            // TODO(06 差距): 出口查表（逐温档 K/D + 激光温度表）接入后由 02 侧升级判据
            spec.pre = [this]() {
                auto* repo = wfCtx_ ? wfCtx_->calibRepo() : nullptr;
                if (!repo)
                    return Scanner::Result::fail("标定参数未就绪——标定仓库未装配");
                Scanner::data::ReadyReport rr;
                repo->readyForScan(rr);
                if (!rr.ready) {
                    std::string miss;
                    for (const auto& m : rr.missing)
                        miss += miss.empty() ? m : "/" + m;
                    return Scanner::Result::fail("标定参数未就绪——缺: " + miss);
                }
                return Scanner::Result::ok();
            };
            // 点火语义（装配后台化）：标定转接＋02 initialize＋start 全套在后台
            // 线程执行——handler 毫秒级即返（§3.3 契约兑现：装配数百 ms 不再卡
            // 点击路径）。后台失败 → 设备收口（灯灭/采集停）＋notifyCompleted(false)
            // 合账回滚 S2 ＋ scanSessionEndedHandler_(false) 复原 UI 按钮态。
            // ScanMode 不经 gate payload——UI 入口先 setScanMode 设进工作流
            spec.handler = [this]() {
                if (!scanWf_) return Scanner::Result::fail("扫描工作流未装配");
                ++scanActGen_;                   // 会话代递增：作废更早装配线程的回滚资格
                // 【261120】判忙改标志位（joinable 对已结束未 join 线程恒真——装配
                // 失败后复点恒拒「正在启动中」直到停止/重置，261120 真机日志实证）；
                // 不忙=线程已结束：join 回收（瞬时）后安全赋新线程
                if (scanStartBusy_.load(std::memory_order_acquire))
                    return Scanner::Result::fail("扫描正在启动中（后台装配未完）");
                if (scanStartThread_.joinable()) scanStartThread_.join();
                const uint64_t gen = scanActGen_.load();
                scanStartBusy_.store(true, std::memory_order_release);
                scanStartThread_ = std::thread([this, gen]() {
                    Scanner::Result r = Scanner::Result::fail("未知");
                    // 261129 保险：装配链路抛出的任何异常（如坏标定档致仓库解析 type_error）
                    // 不得越过线程边界（std::terminate → abort）。统一转失败，走下方既有回滚。
                    try {
                        auto* repo = wfCtx_ ? wfCtx_->calibRepo() : nullptr;
                        if (repo) {
                            const auto st = repo->stereo();
                            if (!st.cameraMatrixL.empty() && !st.cameraMatrixR.empty()) {
                                Scanner::workflow::ScanCalibration c;
                                c.cameraMatrixL = st.cameraMatrixL;
                                c.cameraMatrixR = st.cameraMatrixR;
                                c.distCoeffsL   = st.distCoeffsL;
                                c.distCoeffsR   = st.distCoeffsR;
                                c.R1 = st.R1;  c.R2 = st.R2;
                                c.P1 = st.P1;  c.P2 = st.P2;
                                c.Q = st.Q;
                                c.imageSize = st.imageSize;
                                c.valid = true;
                                // 中段模拟提取（调试件）：UI「模拟数据」开关——置位则
                                // 本会话装配模拟源（真机前端照常，提取结果替换；配准/
                                // 融合/体素/渲染走生产代码）
                                if (simExtract_.load(std::memory_order_relaxed)) {
                                    assembleSimSource();
                                } else {
                                    simSource_.reset();
                                }
                                scanWf_->setSimSource(simSource_.get());
                                scanWf_->setCalibration(c);
                                r = scanWf_->initialize();
                                if (r.success) r = scanWf_->start();
                            } else {
                                r = Scanner::Result::fail("标定仓库数据为空——请先完成标定");
                            }
                        } else {
                            r = Scanner::Result::fail("无标定仓库");
                        }
                    } catch (const std::exception& e) {
                        r = Scanner::Result::fail(std::string("扫描后台装配异常：") + e.what());
                    } catch (...) {
                        r = Scanner::Result::fail("扫描后台装配异常：未知异常");
                    }
                    if (!r.success) {
                        JMW_LOG_ERROR("app-AppContext",
                            "[AppContext] 扫描后台装配失败（已回滚待机）: {}", r.message);
                        // 代守卫（260911 停启竞态）：装配耗时数百 ms，期间用户可能
                        // 已停（finish_scan）再点新 start——无条件 stopCapture 会扑杀
                        // 新会话（预览冻结观感）。仅当代未变（本次装配仍是最新动作）
                        // 才收口硬件；过期=有更新动作接管，本线程不动手
                        if (scanActGen_.load() == gen) {
                            if (deviceManager_) {      // 设备收口（灯/采集已点，须收回）
                                deviceManager_->lightsAllOff();
                                deviceManager_->stopCapture();
                                deviceManager_->setScanReady(false);   // 261004 凭据清位（回 S2）
                            }
                            commandGate_->notifyCompleted("start_scan", false);
                            if (scanSessionEndedHandler_) scanSessionEndedHandler_(false);
                        } else {
                            JMW_LOG_INFO("app-AppContext",
                                "[AppContext] 装配失败回滚跳过（会话代已前进——新会话已接管）");
                        }
                    } else {
                        JMW_LOG_INFO("app-AppContext", "[AppContext] 扫描后台装配完成{}",
                                     simSource_ ? "（中段模拟提取=开）" : "");
                    }
                    // 【261120】出口清忙（本 lambda 无早退路径——置尾即全路径覆盖）：
                    // 下次 start_scan 凭此判「已结束可复点」
                    scanStartBusy_.store(false, std::memory_order_release);
                });
                return Scanner::Result::ok("扫描启动中（后台装配）");
            };
        }
        if (spec.name == "finish_scan") {
            // 完成语义§3.2 高：用户点「扫描/停止」扫尾批S4/S5，S2 静态
            // 不在此。收尾链=stop()收尾链（02-D3/D4）：首次尾批=stop()
            // 收尾链（02-⑦ GBA 终局批（GlobalOptimObject 消费 pipeline_->obs()）。
            // 260920 后台化：GBA 千帧级 Ceres 分钟耗时——UI 线程同步执行曾
            // 鼠标转圈死等；改后台线程执行 stop()（含终局遍），完成后
            // notifyCompleted 合账（模式同 start_scan 装配后台化§3.3）
            spec.handler = [this]() {
                if (!scanWf_) return Scanner::Result::fail("扫描工作流未装配");
                ++scanActGen_;                   // 会话代递增：作废更早线程的收口资格
                const uint64_t gen = scanActGen_.load();
                if (finishThread_.joinable()) finishThread_.join();   // 旧收尾应已完成（防御）
                scanWf_->setFinalBAProgress(finalBAProgress_);
                // 261206 竞态根治：是否走终局遍在**提交时刻同步取样**、按值带进后台
                // 线程（02 stop(bool)）。原后台线程 stop() 在流水线停完后才读开关，
                // 而 ⑤重置（discardScanSession）提交后立即把开关恢复默认——晚读恒
                //「开」：真机实证重置 3s 后 GBA＋激光重放照跑、153 万点写回刚清空的仓库
                const bool runFinalBA = scanWf_->isFinalBAEnabled();
                finishThread_ = std::thread([this, gen, runFinalBA]() {
                    const bool ok = scanWf_->stop(runFinalBA).success;
                    // 261103 审查②：会话终了——probe 会话快照作废（限量停采闩随
                    // 会话失效；下会话 arm 重新按文件闩入）
                    probeSessionActive_.store(false, std::memory_order_relaxed);
                    if (scanActGen_.load() != gen) {
                        JMW_LOG_INFO("app-AppContext",
                            "[AppContext] 完成收口跳过（会话代已前进——新动作已接管）");
                        return;
                    }
                    commandGate_->notifyCompleted("finish_scan", ok);
                    // 260927：完成必调 endedHandler（原仅装配失败路径调）——终局遍
                    // 弹窗兜底关闭＋按钮复原的普适安全网（正常 100% 路径已关则幂等）
                    if (scanSessionEndedHandler_) scanSessionEndedHandler_(ok);
                });
                return Scanner::Result::ok("完成中（终局优化后台执行）");
            };
        }
        if (spec.name == "start_postprocess") {
            // pre（§3.2 可选增强谓词「存在扫描产物」）：查 06 PointCloudBuffer
            // 原子点计数（getTotalPointCount——读写锁外的原子读，微秒级）。
            // 设计 §3.2 注：S6 进入前置=操作员全权，本谓词仅增强拦空跑；04
            // start() 内 makeCloudData 有同判据（空点云 fail），前置拦在切态前
            // 省一次 S2→S6→S2 失败往返
            spec.pre = [this]() {
                if (!wfCtx_ || !wfCtx_->pointCloudBuffer() ||
                    wfCtx_->pointCloudBuffer()->getTotalPointCount() <= 0)
                    return Scanner::Result::fail("无扫描产物——点云为空，请先完成扫描");
                return Scanner::Result::ok();
            };
            // 点火语义：initialize + start——start() 内快照点云/装配 07 E 后即启
            // postThread_ 阻塞批算，handler 毫秒级即返；同步失败（点云空/07 装配
            // 失败）返回 fail 由 gate 回滚 S2（§3.3）。完成回报经 onFinished_
            // 合账（下方 postWf_ 装配处注入）。
            // finish_postprocess（触发型）handler 留空：后处理为离线批，跑完
            // 自然回报切 S2；S6 内中途停止走 04 stop() → 线程尾合账
            spec.handler = [this]() {
                if (!postWf_) return Scanner::Result::fail("后处理工作流未装配");
                auto r = postWf_->initialize();
                if (!r.success) return r;
                return postWf_->start();
            };
        }
        commandGate_->registerCommand(std::move(spec));
    }

    monitorSourceId_ = faultHandler_->registerSource("Monitor");
    perfMonitor_ = std::make_unique<Scanner::service::PerfMonitor>(eventBus_.get(), faultHandler_.get(), monitorSourceId_);
    // IHealthProvider 注入移至 HAL 段之后（adapter 持 hwMonitor 裸指针——需其先在）

    // === HAL ===（A-T17 三行门面：设备对象【相机+MCU】收进 DeviceManager；
    // HardwareMonitor 为巡检件留本层——门面不管它。相机经 08 工厂契约构造
    // ——实现类/配置细节不漏到装配根（跨层封装收口 2026-09-05）。
    // 装机口径自 config/camera.json（缺文件用内置默认＋WARN））
    struct CameraSetupCfg {
        int deviceIndexLeft = 0;
        int deviceIndexRight = 1;
        bool rotateRight180 = true;
        std::string triggerSource = "Line2";
        int previewFps = 10;
        bool pairStrictFrameId = true;   // 帧号严格配对（false=按时间对齐交付——实测实验口径）
        bool timestampPairing = true;    // 方案B：帧号不等时时间戳判组兜底（260927 实验）
        int contrastLeft = 95;         // 对比度·左默认（软件端增强；0=直通。260927→1002）
        int contrastRight = 100;       // 对比度·右默认
        // 261003 景深屏蔽区间（mm；产线可调——camera.json depthOfField 节覆盖）
        double dofNearMin = 150.0, dofNearMax = 500.0;
        double dofFarMin = 400.0, dofFarMax = 700.0;
        // 261004 曝光档值表（ms——camera.json brightnessLadder.exposureMs 20 元
        // 数组逐档注入〔逐档自由方便产线定表〕；空=内置均匀 0.5~5）
        std::vector<double> brightExposureMs;
        // 261007 激光/补光档值表（camera.json brightnessLadder.laserLevel/bgLight
        // 20 元数组逐档注入；空=内置公式兜底）
        std::vector<double> brightLaserLevel;
        std::vector<double> brightBgLight;
        // 261006 采集矩阵（camera.json "width"/"height"；0=不设用传感器缺省——
        // 传感器上限钳制/Inc 对齐/居中 ROI 由 08 CameraControl 兜）
        int acqWidth = 0;
        int acqHeight = 0;
    };
    CameraSetupCfg camCfg;
    {
        std::ifstream f("config/camera.json");
        if (!f.is_open()) {
            JMW_LOG_WARN("app-AppContext",
                         "[AppContext] config/camera.json 不存在——相机装机口径用内置默认（exe 目录 config/ 下可覆盖）");
        } else {
            try {
                nlohmann::json j;
                f >> j;
                const auto& c = j.at("camera");
                camCfg.deviceIndexLeft = c.value("deviceIndexLeft", camCfg.deviceIndexLeft);
                camCfg.deviceIndexRight = c.value("deviceIndexRight", camCfg.deviceIndexRight);
                camCfg.rotateRight180 = c.value("rotateRight180", camCfg.rotateRight180);
                camCfg.triggerSource = c.value("triggerSource", camCfg.triggerSource);
                camCfg.previewFps = c.value("previewFps", camCfg.previewFps);
                camCfg.pairStrictFrameId = c.value("pairStrictFrameId", camCfg.pairStrictFrameId);
                camCfg.timestampPairing = c.value("timestampPairing", camCfg.timestampPairing);
                camCfg.contrastLeft = c.value("contrastLeft", camCfg.contrastLeft);
                camCfg.contrastRight = c.value("contrastRight", camCfg.contrastRight);
                cameraContrastL_ = camCfg.contrastLeft;   // open 成功后经门面下发
                cameraContrastR_ = camCfg.contrastRight;
                // 261006 采集矩阵（须成对正整数；单边/非正值→警告并忽略）
                camCfg.acqWidth = c.value("width", camCfg.acqWidth);
                camCfg.acqHeight = c.value("height", camCfg.acqHeight);
                if ((camCfg.acqWidth > 0) != (camCfg.acqHeight > 0)) {
                    JMW_LOG_WARN("app-AppContext",
                        "[AppContext] camera.json width/height 须成对正整数"
                        "（{}x{}）——忽略，用传感器缺省",
                        camCfg.acqWidth, camCfg.acqHeight);
                    camCfg.acqWidth = 0;
                    camCfg.acqHeight = 0;
                }
                cameraAcqW_ = camCfg.acqWidth;   // open 成功后经门面下发
                cameraAcqH_ = camCfg.acqHeight;
                // 261004 曝光档值表（camera.json brightnessLadder.exposureMs 20 元数组；
                // 缺节/非法＝内置均匀 0.5~5；逐档自由非强制等差）
                if (j.contains("brightnessLadder") && j["brightnessLadder"].is_object()) {
                    const auto& bl = j["brightnessLadder"];
                    if (bl.contains("exposureMs") && bl["exposureMs"].is_array()) {
                        try {
                            camCfg.brightExposureMs =
                                bl["exposureMs"].get<std::vector<double>>();
                        } catch (const std::exception&) {
                            camCfg.brightExposureMs.clear();   // 元素非数值——回退
                        }
                    }
                    // 261007 激光/补光档值表化（20 元数组；缺省＝内置公式兜底）
                    if (bl.contains("laserLevel") && bl["laserLevel"].is_array()) {
                        try { camCfg.brightLaserLevel =
                            bl["laserLevel"].get<std::vector<double>>();
                        } catch (const std::exception&) { camCfg.brightLaserLevel.clear(); }
                    }
                    if (bl.contains("bgLight") && bl["bgLight"].is_array()) {
                        try { camCfg.brightBgLight =
                            bl["bgLight"].get<std::vector<double>>();
                        } catch (const std::exception&) { camCfg.brightBgLight.clear(); }
                    }
                    if (camCfg.brightExposureMs.size() != 20) {
                        JMW_LOG_WARN("app-AppContext",
                            "[AppContext] brightnessLadder.exposureMs 元素数 {}≠20——"
                            "回退内置均匀 0.5~5ms", camCfg.brightExposureMs.size());
                        camCfg.brightExposureMs.clear();
                    } else {
                        for (double v : camCfg.brightExposureMs) {
                            if (!(v > 0.0)) {
                                JMW_LOG_WARN("app-AppContext",
                                    "[AppContext] brightnessLadder.exposureMs 含非正值"
                                    "（{}）——回退内置均匀 0.5~5ms", v);
                                camCfg.brightExposureMs.clear();
                                break;
                            }
                        }
                    }
                }
                // 261003 景深屏蔽区间（camera.json depthOfField 节；缺节用内置默认）。
                // 261004 补 enabled 开关（默认 true）：临时测试机匹配走固定视差
                // （30px），重建 Z 为常数 ≈5703mm（Q 实测 261004）——任何物理
                // 距离区间必滤空（10/3 特性上线后一帧未过，零点云根因）。
                // enabled=false → 区间改全域直通（真机真匹配 Z 随距离变化时开启）
                bool dofEnabled = true;
                if (j.contains("depthOfField") && j["depthOfField"].is_object()) {
                    const auto& dof = j["depthOfField"];
                    dofEnabled = dof.value("enabled", true);
                    camCfg.dofNearMin = dof.value("nearMin", camCfg.dofNearMin);
                    camCfg.dofNearMax = dof.value("nearMax", camCfg.dofNearMax);
                    camCfg.dofFarMin = dof.value("farMin", camCfg.dofFarMin);
                    camCfg.dofFarMax = dof.value("farMax", camCfg.dofFarMax);
                }
                if (!dofEnabled) {
                    JMW_LOG_WARN("app-AppContext",
                        "[AppContext] 景深屏蔽已停用（camera.json enabled=false——临时机"
                        "固定视差 Z 常数≈5703mm 物理区间必滤空；真机恢复产线定版并开启）");
                    camCfg.dofNearMin = 0.0;   camCfg.dofNearMax = 1e9;
                    camCfg.dofFarMin = 0.0;    camCfg.dofFarMax = 1e9;
                }
                dofNearMin_ = camCfg.dofNearMin;   // 成员存（WorkflowContext 子类读）
                dofNearMax_ = camCfg.dofNearMax;
                dofFarMin_ = camCfg.dofFarMin;
                dofFarMax_ = camCfg.dofFarMax;
                JMW_LOG_INFO("app-AppContext",
                    "[AppContext] camera.json 已载：L={} R={} rot180={} trig={} previewFps={} "
                    "pairStrict={} tsPair={} contrastL={} contrastR={} acq={}x{} "
                    "expTable={}档[{}..{}]ms "
                    "dof{} dofNear=[{},{}] dofFar=[{},{}]",
                    camCfg.deviceIndexLeft, camCfg.deviceIndexRight,
                    camCfg.rotateRight180, camCfg.triggerSource, camCfg.previewFps,
                    camCfg.pairStrictFrameId, camCfg.timestampPairing,
                    camCfg.contrastLeft, camCfg.contrastRight,
                    camCfg.acqWidth, camCfg.acqHeight,
                    camCfg.brightExposureMs.empty() ? 20 : camCfg.brightExposureMs.size(),
                    camCfg.brightExposureMs.empty()
                        ? 0.5 : *std::min_element(camCfg.brightExposureMs.begin(),
                                                  camCfg.brightExposureMs.end()),
                    camCfg.brightExposureMs.empty()
                        ? 5.0 : *std::max_element(camCfg.brightExposureMs.begin(),
                                                  camCfg.brightExposureMs.end()),
                    dofEnabled ? "(开)" : "(停用·全域直通)",
                    camCfg.dofNearMin, camCfg.dofNearMax,
                    camCfg.dofFarMin, camCfg.dofFarMax);
            } catch (const std::exception& e) {
                JMW_LOG_WARN("app-AppContext",
                             "[AppContext] camera.json 解析失败（{}）——用内置默认", e.what());
            }
        }
    }
    cameraPreviewFps_ = std::max(1, camCfg.previewFps);
    Scanner::device::DeviceConfig devCfg;
    devCfg.serialPort = "auto";   // 串口自动搜（MCUDriver 逐口发 N12 T100 等 G 帧凭据认定）；固定口填 "COMx"
    // baud 115200 固定（260831 唯一口径：裸';' 分帧无版本号，DeviceConfig 缺省即产线口径）
    // G7 参数档 IO（260927 补缺口）：config/device_params.txt——"key=value;..." 手写
    // 格式（ParamStore 序列化）；防抖 2s＋close 兜底归 DeviceManager，此处只管文件
    Scanner::device::DeviceManager::ParamIo paramIo;
    paramIo.load = [] {
        std::ifstream f("config/device_params.txt");
        if (!f.is_open()) return std::string{};
        std::stringstream ss;
        ss << f.rdbuf();
        return ss.str();
    };
    paramIo.persist = [](const std::string& text) {
        std::error_code ec;
        std::filesystem::create_directories("config", ec);   // 首次落盘建目录
        std::ofstream f("config/device_params.txt", std::ios::trunc);
        if (!f.is_open()) return false;
        f << text;
        f.flush();
        return static_cast<bool>(f);
    };
    deviceManager_ = std::make_unique<Scanner::device::DeviceManager>(
        devCfg,
        [this](const std::string& op) -> Scanner::Result {
            // 08 门禁回调 → 10 状态机映射（app=组合根；08 不反链 10）。
            // 口径：enter_scan/enter_calibration 问 SM；其余 op 一律放行（记账）
            if (!stateMachine_) return Scanner::Result::ok();
            const bool allow = (op == "enter_scan")       ? stateMachine_->canOperate("scan")
                             : (op == "enter_calibration") ? stateMachine_->canOperate("calibrate")
                             : true;
            return allow ? Scanner::Result::ok()
                         : Scanner::Result::fail("状态门禁拒绝: " + op);
        },
        eventBus_.get(),
        [camCfg]() -> std::unique_ptr<Scanner::hal::IScannerCamera> {
            // 装机口径自 config/camera.json（捕获值构造）
            return Scanner::device::createGalaxyStereoCamera(
                camCfg.deviceIndexLeft, camCfg.deviceIndexRight,
                camCfg.rotateRight180, camCfg.triggerSource, camCfg.pairStrictFrameId,
                camCfg.timestampPairing);
        },
        nullptr, std::move(paramIo),
        std::move(camCfg.brightExposureMs),   // 261004 曝光档值表（camera.json 20 元数组）
        std::move(camCfg.brightLaserLevel),   // 261007 激光档值表
        std::move(camCfg.brightBgLight));     // 261007 补光档值表
    // P-1 全局态门禁注入（261002 按键域 §3.2.3）：四类键（启停/切模式/调节/菜单）
    // 白名单＝S2 待机/S4 扫标点/S5 标点+激光——S1/S3/S6/S7 全拦（逃生类不问）。
    // 装配期注入（open 前——与 setProtocolVersion 同约定）；08 不认识 10 态
    deviceManager_->setKeyStateGate([this]() {
        if (!stateMachine_) return true;
        using S = Scanner::service::SystemState;
        const auto s = stateMachine_->getCurrentState();
        return s == S::Standby || s == S::ScanMarker || s == S::ScanMarkerLaser;
    });
    // 设备启动（open+自检）后台化：此处不再阻塞主窗口——main 在 window.show() 后
    // 调 startDevicesAsync()（相机枚举+自动搜口实测 ~5s，同步跑=白屏等）
    JMW_LOG_INFO("app-AppContext", "[AppContext] 组件装配完成（设备启动转后台 startDevicesAsync）");

    selfCheckCollector_ = std::make_unique<Scanner::device::SelfCheckCollector>();
    hwMonitor_ = std::make_unique<Scanner::device::HardwareMonitor>();
    hwMonitor_->setDeviceStateSink(deviceStateCache_.get());   // IDeviceStateSink*（隐式上转）
    hwMonitor_->setEventBus(eventBus_.get());
    // MCU 温度改门面快照注入（H-T16 口径）；相机行注入口无法保留——DeviceManager
    // 铁规不漏相机指针（遗留：08 侧后续增相机状态快照口）
    hwMonitor_->setLastTemps([this]() {
        return deviceManager_ ? deviceManager_->getLastTemperatures()
                              : Scanner::device::serial::TempFrame{};
    });
    // setHeartbeatCheck 留空（A-T17 口径）：串口无声判定已在 DeviceManager logicTick
    // 巡检（0x0802）——巡检件不重复判定
    hwMonitor_->setSelfCheck(selfCheckCollector_.get());

    // 10-PerfMonitor 健康源接线（hwMonitor 就绪后；poll 驱动在 MainWindow m_infoTimer）
    perfMonitor_->setProvider(std::make_shared<HealthAdapter>(hwMonitor_.get()));

    // === WorkflowContext 装配 ===
    // P-4 档位快照子类（261002）：重写 voxelDensityMm()/depthOfField()——02 会话
    // 启动经 ctx 读 08 门面四梯快照（组合根组合：wfCtx 反持 AppContext*）
    class AppWorkflowContext final : public Scanner::workflow::WorkflowContext {
    public:
        explicit AppWorkflowContext(AppContext* owner) : owner_(owner) {}
        double voxelDensityMm() const override {
            return owner_ && owner_->deviceManager()
                       ? owner_->deviceManager()->voxelLadderValue() : 0.0;
        }
        int depthOfField() const override {
            return owner_ && owner_->deviceManager()
                       ? owner_->deviceManager()->depthOfField() : 0;
        }
        void dofRange(double& nearMin, double& nearMax,
                      double& farMin, double& farMax) const override {
            nearMin = owner_->dofNearMin_;
            nearMax = owner_->dofNearMax_;
            farMin = owner_->dofFarMin_;
            farMax = owner_->dofFarMax_;
        }
    private:
        AppContext* owner_;
    };
    wfCtx_ = std::make_unique<AppWorkflowContext>(this);
    wfCtx_->setFrameBuffer(frameBuffer_.get());
    wfCtx_->setPointCloudBuffer(pointCloudBuffer_.get());
    wfCtx_->setDeviceStateCache(deviceStateCache_.get());
    wfCtx_->setCalibRepo(calibRepo_.get());
    wfCtx_->setStateMachine(stateMachine_.get());
    wfCtx_->setParameterManager(paramManager_.get());
    wfCtx_->setEventBus(eventBus_.get());
    // P2 渲染加固：SceneFeedAdapter（ISceneFeed 首个实现——流水线→渲染跨线程 marshal）
    sceneFeed_ = std::make_unique<SceneFeedAdapter>();
    wfCtx_->setSceneFeed(sceneFeed_.get());

    // === Workflow ===
    scanWf_  = std::make_unique<Scanner::workflow::ScanWorkflow>(wfCtx_.get());
    // P5-T15 完成回报注入（§9 02-⑩）：工作流 stop() 活跃会话终止回调 → 合账切 S2；
    // app 是组合根，可同时触达 02 工作流与 10 门禁（02 自身不依赖 10）
    scanWf_->setOnFinished([this](bool ok) {
        // 标志点点云落 06 仓库（A 模式的产物出口）：渲染适配器末次快照 →
        // markers 通道（续扫基准 seed 同源＋exportMarkers 可导）。不放 points
        // 通道——A 模式"不进后处理网格链"口径（getTotalPointCount 仍 0，
        // start_postprocess 的 pre 继续拦稀疏点误入网格）
        if (ok && pointCloudBuffer_ && sceneFeed_) {
            auto markers = sceneFeed_->latestMarkers();
            if (!markers.empty()) {
                pointCloudBuffer_->setMarkers(markers);
                JMW_LOG_INFO("app-AppContext",
                    "[AppContext] 标志点点云落库: {} 点（续扫基准/导出就绪）", markers.size());
            } else {
                JMW_LOG_WARN("app-AppContext",
                    "[AppContext] 扫描合账：无标志点可落库（会话内 0 次有效推送）");
            }
        }
        commandGate_->notifyCompleted("start_scan", ok);
    });
    calibWf_ = std::make_unique<Scanner::workflow::CalibrationWorkflow>(wfCtx_.get());
    // P5-T14 完成回报注入（§9 01-⑨）：工作流 B 批算线程尾回调 → 合账切 S2；
    // app 是组合根，可同时触达 01 工作流与 10 门禁（01 自身不依赖 10）
    calibWf_->setOnFinished([this](bool ok) {
        commandGate_->notifyCompleted("start_calibration", ok);
    });
    postWf_  = std::make_unique<Scanner::workflow::PostProcessWorkflow>(wfCtx_.get());
    // P5-T16 完成回报注入（§9 04 行）：工作流 postThread_ 批算线程尾回调 →
    // 合账切 S2；app 是组合根，可同时触达 04 工作流与 10 门禁（04 不依赖 10）。
    // P1-1 入口已接：文件菜单「后处理导出 STL」→ startPostProcessSession 点火
    postWf_->setOnFinished([this](bool ok) {
        commandGate_->notifyCompleted("start_postprocess", ok);
        // 261017 后处理完成出口（UI 三角面计数刷新——后台线程，UI 侧须 queued）
        if (postProcessFinished_) {
            const std::string stl = postWf_ ? postWf_->outputPath() : std::string();
            try { postProcessFinished_(ok, stl); } catch (...) {}
        }
    });

    // === 261129 摄影测量后台重建（Task 10）：组合根创建 + EventBus 接线（1810
    // 完成/1811 失败）+ 终局合账（日志后转发 UI 回调——worker 线程，UI 侧自 queued）===
    photogram_ = std::make_unique<Scanner::pipeline::PhotogrammetryAdapter>();
    {
        Scanner::pipeline::PipelineDeps deps;
        deps.eventBus = eventBus_.get();
        photogram_->configure(deps);
    }
    photogram_->setResultSink([this](const calib::PhotogramResult& r) {
        JMW_LOG_INFO("app-AppContext",
                     "[AppContext] 摄影测量终局: converged={} 相机={} 点={} rms={:.4}px",
                     r.converged, r.poses.size(), r.points.size(), r.rms2dPx);
        // —— 261129 Task 11：A/B 级点场 → 06 标志点仓库通道（setMarkers 整体
        // 替换语义＝摄影测量场为新基准场；续扫 seed/导出口径与扫描标志点同源）——
        if (r.converged && pointCloudBuffer_) {
            std::vector<Scanner::data::MarkerRecord> recs;
            recs.reserve(r.points.size());
            for (const auto& p : r.points) {
                if (p.grade != calib::PointGrade::A && p.grade != calib::PointGrade::B)
                    continue;
                Scanner::data::MarkerRecord rec;
                rec.globalId = 0;   // 摄影测量场无扫描 globalId 语义（点 ID 供导出侧）
                rec.pos = cv::Point3f((float)p.X, (float)p.Y, (float)p.Z);
                rec.normal = cv::Vec3f(0.f, 0.f, 0.f);   // 无法线——渲染侧回退点精灵
                recs.push_back(rec);
            }
            pointCloudBuffer_->setMarkers(recs);
            JMW_LOG_INFO("app-AppContext",
                         "[AppContext] 摄影测量点场落库: {} 点（A/B 级）", recs.size());
        }
        std::function<void(bool, const calib::PhotogramResult&)> cb;
        {
            std::lock_guard<std::mutex> lk(photogramMtx_);
            cb = photogramFinishedCb_;
        }
        if (cb) { try { cb(r.converged, r); } catch (...) {} }
    });

    JMW_LOG_INFO("app-AppContext", "[AppContext] 全部组件装配完成");

    // 抽检转储开关装配期读初值（261103 审查①）：重启后 UI 按钮态与
    // config/fc_dump.json 文件态一致——MainWindow 构造读 probeEnabled() 即正确
    //（此前恒 false：上次开的开关重启后按钮回弹，与文件态脱钩）
    {
        const auto pc = loadProbeConfigFromFile();
        probeEnabled_.store(pc.enabled, std::memory_order_relaxed);
        probeMaxFrames_.store(pc.maxFrames, std::memory_order_relaxed);
        JMW_LOG_INFO("app-AppContext",
            "[AppContext] 抽检转储装配期初值: enabled={} maxFrames={}（config/fc_dump.json）",
            pc.enabled ? 1 : 0, pc.maxFrames);
    }
    // 灯态策略：启动/开门面不亮灯；startCapture（开始扫描）亮（N10 按模式四管
    // 掩码组帧）、stopCapture（停扫描）熄（N11 H0）。UI 滑条空闲仅记账，采集中
    // 改值随全参重发。

    // 启动 HardwareMonitor（始终运行，周期采集设备状态）
    hwMonitor_->start(1000);
    JMW_LOG_INFO("app-AppContext", "[AppContext] HardwareMonitor 已启动");
}

void AppContext::startDevicesAsync() {
    if (devStartThread_.joinable()) return;     // 已起（幂等）
    devStartThread_ = std::thread([this] {
        // 自检起点：记录 CPU 拓扑（用户口径 2026-09-01——并行度审计基线）
        {
            const auto topo = Scanner::pipeline::sched::CpuTopology::detect();
            const int lanes = Scanner::pipeline::sched::computeLanes(topo.pCores, topo.eCores, 0);
            JMW_LOG_INFO("app-AppContext",
                         "[自检] CPU: 物理核={} 逻辑核={} P核={} E核={} 混合架构={} → lanes={}",
                         topo.pCores + topo.eCores,
                         std::thread::hardware_concurrency(),
                         topo.pCores, topo.eCores, topo.hybrid, lanes);
        }
        const auto devR = deviceManager_->open();   // 相机枚举→MCU 自动搜口（N12 T100
        // 探测）→串口接线→装配载→N12 定版→逻辑线程；预点灯＝N10 探测帧（成败皆亮）
        JMW_LOG_INFO("app-AppContext", "[AppContext] DeviceManager open: {}", devR.success ? "ok" : devR.message);

        notifySelfCheckItem("serialPort", devR.success);
        //（license 项不再在此恒真占位——过渡=验证码：main.cpp 启动弹窗收码 →
        //  submitLicenseCode() 校验上报；真狗到货换 DongleGuard 实检，design.md §二）

        if (!devR.success) {
            // open 失败立即收口（260927 真机实证：探针 N10 已点灯——失败后不收口
            // 灯亮到程序退出，观感「初始化没发关灯命令」）。close()＝N11 H0 熄灯
            // ＋N12 Z0＋冲写队列＋关串口/相机＋黑板复位——幂等，与析构路径同款
            JMW_LOG_WARN("app-AppContext",
                "[AppContext] open 失败收口：熄灯/关串口（探针点灯不残留）: {}", devR.message);
            notifySelfCheckItem("mcuLink", false);
            notifySelfCheckItem("bgLight", false);
            notifySelfCheckItem("laser", false);
            notifySelfCheckItem("camera", false);
            {
                std::lock_guard<std::mutex> lock(selfCheckMtx_);
                selfCheck_.done = true;
            }
            deviceManager_->close();
            return;
        }
        {   //（早退保真：此处起恒为成功路径）
            // 相机对比度启动默认值·左右分置（260927→1002）：camera.json
            // "contrastLeft"/"contrastRight"（0=直通不设）；软件端逐帧增强——
            // 若机型/SDK 路径异常自动回落直通（驱动内已兜）
            if (cameraContrastL_ != 0 || cameraContrastR_ != 0)
                deviceManager_->setCameraContrast(cameraContrastL_, cameraContrastR_);
            // 261006 采集矩阵：camera.json "width"/"height"（0=不设）——open 成功后
            // 下发（未采集中立即生效；08 pending 记账，重开相机沿用）
            if (cameraAcqW_ > 0 && cameraAcqH_ > 0) {
                const auto resR = deviceManager_->setCameraResolution(cameraAcqW_, cameraAcqH_);
                JMW_LOG_INFO("app-AppContext",
                    "[AppContext] 采集矩阵下发 {}x{}: {}（传感器上限/Inc 对齐后以实际 ROI 为准）",
                    cameraAcqW_, cameraAcqH_, resR.message);
            }
            // G8 设备指示灯：open 成功补发当前态（此前 StateChanged 已过——MCU 未开
            // 时的码被去重缓存，此处按当前态重发一次落地）
            if (deviceManager_ && stateMachine_) {
                using S = Scanner::service::SystemState;
                const auto s = stateMachine_->getCurrentState();
                deviceManager_->setDeviceLed(
                    s == S::Init ? 1 : s == S::FaultSelfCheck ? 2
                    : (s == S::Standby || s == S::PostProcessing) ? 3 : 4);
            }
            // 设备状态落缓存（UI 连接状态显示源——2026-09-01：此前全工程无
            // 写入者，"未连接"恒定；app 桥接 08→06：相机/MCU open 成功即 Connected）
            if (deviceStateCache_) {
                const auto now = static_cast<Scanner::TimestampMs>(
                    std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::system_clock::now().time_since_epoch()).count());
                Scanner::data::DeviceStateInfo cam;
                cam.deviceId = "Camera"; cam.deviceType = "ScannerCamera";
                cam.state = Scanner::DeviceState::Connected; cam.timestamp = now;
                deviceStateCache_->pushState(cam);
                Scanner::data::DeviceStateInfo mcu;
                mcu.deviceId = "MCU"; mcu.deviceType = "MCU";
                mcu.state = Scanner::DeviceState::Connected; mcu.timestamp = now;
                deviceStateCache_->pushState(mcu);
                JMW_LOG_INFO("app-AppContext", "[AppContext] 设备状态落缓存: Camera/MCU=Connected");
            }
            // 启动自检序列：mcuLink/bgLight/laser 闪灯回环 + 相机收帧（无阻塞状态机，
            // 逻辑线程 tick 驱动）。report 回调直投 notifySelfCheckItem（mutex+submit 线程安全）
            deviceManager_->startupSelfCheck([this](const std::string& key, bool ok) {
                notifySelfCheckItem(key, ok);
                std::lock_guard<std::mutex> lock(selfCheckMtx_);
                if (selfCheck_.reportedCount >= 6) selfCheck_.done = true;
            });
        }
        //（open 失败路径已于上方早退并 close() 收口熄灯——余项失败上报随之并入
        //  早退段：serialPort(=open败)+license 已报，mcuLink/bgLight/laser/camera
        //  四项失败上报见早退前，done 置位同早退段）
    });
}

// ============================================================================
// 扫描会话点火——统一入口（工具栏标点/面片扫描＋ScannerWindow 共用同一条真链）
// ============================================================================
// 261002 用户标定五态循环采集布防：帧流接线（预览＋调试分路，不走扫描会话环）
// ＋标定布防。M 键开拍后五态灯序（补光→左斜→右斜→精细→深孔）帧驱动自动循环；
// 再按 M 停。此前校准流程不接帧流——相机不开流零帧，灯序停在补光态不循环
// （261002 17:09 真机日志实证），故布防必须先挂帧出口
// ============================================================================
Scanner::Result AppContext::armCalibCapture() {
    auto* dm = deviceManager_.get();
    if (!dm || !dm->isDeviceReady())
        return Scanner::Result::fail("设备未就绪——请等待自检完成（相机/串口）");
    if (!licensePassed())
        return Scanner::Result::fail("软件未授权——请重启软件输入验证码后重试");
    // 261128 客户端标定会话若在进行：先收口（UI 旁路防呆——曝光/灯序补光回账本）
    if (clientCalibFeeding_.load(std::memory_order_acquire)) stopClientCalibration();
    dm->startFrameStream([this](const Scanner::hal::StereoFrame& frame) {
        // ① 预览链：06 FrameBuffer（帧带 lightPhase 相位标记，消费方按灯型分派）
        if (frameBuffer_) {
            Scanner::data::FrameData fd;
            fd.frameId = frame.frameId;
            fd.timestamp = frame.timestamp;
            fd.leftGray = frame.leftGray;
            fd.rightGray = frame.rightGray;
            fd.lightPhase = frame.lightPhase;
            frameBuffer_->pushFrame(fd);
        }
        // 261007 预览过滤验证：亮帧统计（暗帧仍入算法链）
        {
            static int sBrightCnt = 0, sDarkCnt = 0;
            const double m = cv::mean(frame.leftGray)[0];
            if (m < 15.0) ++sDarkCnt; else ++sBrightCnt;
            if ((sBrightCnt + sDarkCnt) % 60 == 1)
                JMW_LOG_INFO("app-AppContext",
                    "[帧过滤诊断] 亮={} 暗={} 最新mean={:.1f}", sBrightCnt, sDarkCnt, m);
        }
        // ② 调试分路：相机预览监视弹窗（订阅方切线程+节流自理）
        {
            std::lock_guard<std::mutex> lock(debugTapMtx_);
            if (debugFrameTap_) debugFrameTap_(frame);
        }
    });
    dm->setCalibCaptureArmed(true);
    JMW_LOG_INFO("app-AppContext", "[AppContext] 校准采集布防完成——M 键开拍五态灯序循环");
    return Scanner::Result::ok("校准采集已就绪——按设备 M 键开始五态循环采集，再按 M 停止");
}

// ============================================================================
Scanner::Result AppContext::armScanSession(Scanner::ScanMode mode) {
    const auto t0 = std::chrono::steady_clock::now();   // 启停耗时打点（分段排查）
    {
    auto* dm = deviceManager_.get();
    if (!dm || !dm->isDeviceReady()) {
        JMW_LOG_WARN("app-AppContext", "[AppContext] 扫描点火被拦: 设备未就绪（门面空/相机或 MCU 未开）");
        return Scanner::Result::fail("设备未就绪——请等待自检完成（相机/串口）");
    }
    if (!licensePassed()) {   // 授权守卫（过渡：验证码——design.md §2.1 双保险）
        JMW_LOG_WARN("app-AppContext", "[AppContext] 扫描点火被拦: 软件未授权");
        return Scanner::Result::fail("软件未授权——请重启软件输入验证码后重试");
    }
    // 261128 客户端标定会话若在进行：先收口（UI 旁路防呆——曝光/灯序补光回账本）
    if (clientCalibFeeding_.load(std::memory_order_acquire)) stopClientCalibration();
    // 帧流双投递注册（单槽语义：后注册生效）——就绪即挂：M 键开扫后帧直达预览/会话
    dm->startFrameStream([this, dm](const Scanner::hal::StereoFrame& frame) {
        // 261103 成簇归因终局口：相机回调到达间隔指纹（每 300 帧一条）——
        // 平滑＝16.7ms 均匀；若 3 帧一批×48ms 则 p50≈0/p95≈45ms 双峰自证。
        // 静态窗口：gap>1s（会话间歇）自动重置
        {
            static std::chrono::steady_clock::time_point sLastArr{};
            static double sGaps[300] = {};
            static int sGapN = 0;
            const auto tArr = std::chrono::steady_clock::now();
            if (sLastArr.time_since_epoch().count() != 0) {
                const double gapMs = std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                    tArr - sLastArr).count();
                if (gapMs < 1000.0) {   // >1s 视为间歇，不入样本
                    sGaps[sGapN % 300] = gapMs;
                    if (++sGapN % 300 == 0) {
                        double s[300]; std::copy(sGaps, sGaps + 300, s);
                        std::sort(s, s + 300);
                        JMW_LOG_INFO("app-AppContext",
                            "[帧到达指纹] 300 对: gap p10={:.1f} p50={:.1f} p90={:.1f} "
                            "max={:.1f}ms（平滑 60fps 应≈16.7 均匀；3帧一批＝p10≈0/p90≈45）",
                            s[30], s[150], s[270], s[299]);
                    }
                }
            }
            sLastArr = tArr;
        }
        // ① 预览链：06 FrameBuffer（ScannerWindow 10fps 消费）
        if (frameBuffer_) {
            Scanner::data::FrameData fd;
            fd.frameId = frame.frameId;
            fd.timestamp = frame.timestamp;
            fd.leftGray = frame.leftGray;
            fd.rightGray = frame.rightGray;
            fd.lightPhase = frame.lightPhase;   // 261002 标定灯序相位随帧透传
            frameBuffer_->pushFrame(fd);
        }
        // 261107 预览闪烁诊断：统计亮/暗帧分布（扫描路径专用）
        // 261205 帧均值只算一次、两处共用：诊断计数＋采集门内的全黑帧提示判定
        const double meanGray = frame.leftGray.empty() ? 255.0 : cv::mean(frame.leftGray)[0];
        {
            static int sBrightCnt = 0, sDarkCnt = 0;
            const double m = meanGray;
            if (m < 15.0) ++sDarkCnt; else ++sBrightCnt;
            if ((sBrightCnt + sDarkCnt) % 60 == 1)
                JMW_LOG_INFO("app-AppContext",
                    "[帧过滤诊断] 亮={} 暗={} mean={:.1f}", sBrightCnt, sDarkCnt, m);
            // 保存前200张左图（人工检查亮暗交替）
            static int sDumpCnt = 0;
            if (sDumpCnt < 200 && !frame.leftGray.empty()) {
                const std::string dumpDir = "diagnostics/frame_dump_200";
                std::filesystem::create_directories(dumpDir);
                cv::imwrite(dumpDir + "/" + std::to_string(sDumpCnt) + ".png", frame.leftGray);
                if (++sDumpCnt == 200)
                    JMW_LOG_INFO("app-AppContext", "[帧转储] 前200张左图已保存 → {}", dumpDir);
            }
        }
        // ② 扫描链：02 会话环（enrich 出口查表→SlotRing；非扫描期该口自弃）
        // 261004 门控修正：设备未开采集（M 键未按＝N11H0 无激光/补光投影）不喂
        // 会话环——相机流常开（stopCapture 不停流），就绪态（arm 后 M 前）帧为
        // 无光场暗图，标志点链吃垃圾帧→伪点无限累积（真机实证：仅点面片扫描
        // 按钮未点启停即冒 3000+ 点）。isCapturing＝设备采集记账（M 开 M 关），
        // 停采保活期同弃（与 fusion 暂停语义一致）；预览①/调试③不受影响
        if (scanWf_ && dm->isCapturing()) {
            // 261205 全黑帧提示（人工指令「实现 2」）：采集进行中连续 90 帧均值 <6（关灯
            // 实测 0.7~3.1；激光亮着 ≥11）→ 通知界面提示检查亮度档。判定与再提示间隔见
            // ScanHints.h；持续全黑每 900 帧再提示一次（横幅停留 10s）
            if (darkMon_.feed(meanGray)) {
                JMW_LOG_WARN("app-AppContext",
                    "[帧全黑] 采集进行中连续 {} 帧全黑（最近帧均值 {:.1f}）——已提示检查亮度档",
                    darkMon_.consecutiveDark(), meanGray);
                notifyScanHint("画面全黑——请检查亮度档");
            }
            // 抽检转储限量停采（exe 侧开关收口）：采满 probe.maxFrames 自动停采
            // 保会话——与设备 M 键停采同一收口（灯灭、会话保活）；07 侧命中帧
            // （probe.frames）的全部中间结果已随帧落盘 diagnostics/fc_probe
            // 261103 审查②③：限量停采只认会话快照 probeSessionActive_（arm 时
            // 按文件闩入——会话中途拨 UI 开关不影响本会话）；计数==上限即一次性
            // 闩锁（帧回调单线程到达，==只成立一次）——正常态不重复触发，故障态
            //（stopCapture 后仍来帧）不再每帧风暴刷停采。计数/上限 atomic：消除
            // arm 写 vs 相机线程回调读的竞争
            if (probeSessionActive_.load(std::memory_order_relaxed)
                && probeFrameCount_.load(std::memory_order_relaxed)
                       < probeMaxFrames_.load(std::memory_order_relaxed)
                && ++probeFrameCount_ == probeMaxFrames_.load(std::memory_order_relaxed)) {
                JMW_LOG_WARN("app-AppContext",
                    "[probe] 限量停采: 已采 {} 帧达上限 {}——停采集保会话",
                    probeFrameCount_.load(std::memory_order_relaxed),
                    probeMaxFrames_.load(std::memory_order_relaxed));
                dm->stopCapture();   // 与设备 M 键停采同一收口（灯灭、会话保活）
            }
            // 261109 帧温改用帧自带打点（08 转发时同步记录 tempC/tempTs）；
            // -1=未收到温度帧→25℃ 缺省档（260831 口径不变）
            const double tempC = (frame.tempC >= 0.0) ? frame.tempC : 25.0;
            // 261206 T/V 管号诊断（只记录、不改行为；JMW_FC_TVDIAG=1 开）：逐帧记相机帧号、
            // 设备时间戳与交付计数奇偶（tvLeftSkew＝偶脉冲＝T）——验证「按时间戳数脉冲」能否定管号
            static const bool sTvDiag = [] {
                const char* e = getenv("JMW_FC_TVDIAG");
                return e != nullptr && e[0] == '1';
            }();
            if (sTvDiag)
                JMW_LOG_INFO("app-AppContext",
                             "[T/V诊断] push fidL={} fidR={} pulseEven={} tsL={} tsR={}",
                             frame.frameIdLeft, frame.frameIdRight,
                             frame.tvLeftSkew ? 1 : 0, frame.timestampLeft,
                             frame.timestampRight);
            scanWf_->pushSessionFrame(frame.leftGray, frame.rightGray, tempC, frame.frameId,
                                      frame.tvKnown, frame.tvLeftSkew, dm->captureMode());
        } else if (scanWf_) {
            darkMon_.reset();   // 261205 未开采集：全黑判定清零（相机流常开，就绪态暗图不计）
            // 261004 排障插桩：帧到达但被门控丢弃（就绪态相机流仍来帧＝正常，
            // 管线不应收到——若「arm 后冒点」必看此计数 vs 激光帧日志）
            static std::atomic<uint64_t> s_gateDrop{0};
            if (s_gateDrop.fetch_add(1, std::memory_order_relaxed) % 30 == 0)
                JMW_LOG_INFO("app-AppContext",
                    "[帧门控] 累计丢弃 {} 帧（会话环未采集态）——261004 排障插桩",
                    s_gateDrop.load(std::memory_order_relaxed));
        }
        // ③ 调试分路：相机预览监视弹窗（相机 SDK 线程直调；订阅方切线程+节流自理）
        // 260912 终审证据：tap 空（监视窗未挂/已关）vs tap 心跳（活着）双路日志
        // ——帧在流而画面停时，一查日志即知死在哪一环（每 300 帧≈5s 一条）
        {
            std::lock_guard<std::mutex> lock(debugTapMtx_);
            if (debugFrameTap_) {
                debugFrameTap_(frame);
                if (++debugTapFrames_ % 300 == 0)
                    JMW_LOG_INFO("app-AppContext", "[预览] tap 心跳：累计 {} 帧",
                                 debugTapFrames_.load());
            } else if (++debugTapNullCnt_ % 300 == 0) {
                JMW_LOG_WARN("app-AppContext",
                             "[预览] 帧在流但 tap 空（监视窗未挂/已关闭）——累计 {} 帧",
                             debugTapNullCnt_.load());
            }
        }
    });
    // 灯型归采集组 N10（effectiveN10 按模式组装四管掩码）——不预点亮：固件 H1
    // "按上次采集参数重启"会重置灯态（2026-08-22 实测），组序内 N10 灯型一次到位。
    // 协议七参（261002 临时测试机管语义）：T/V/C/D=四管开关按 ScanMode 映射
    // （A=纯补光；B=V1C1 交叉；精细=T 管；深孔=D 管无对应线占位）——回正式机须回退
    // 260831 口径（面片 T1V1/精细 D/深孔 C）
    // 260927 就绪流程：只设模式不启采（原 dm->startCapture 挪至 M 键路径/
    // startScanSession 直启兼容口）——四管掩码 N10/N11H1 推迟到设备 M 键按下
    // 抽检转储会话初始化（与 07 FiveChainAdapter 同源 config/fc_dump.json，读取
    // 收口 loadProbeConfigFromFile——装配期初值同源）：arm 时读文件**快照**进本
    // 会话口径——enabled/maxFrames 就位＋probeSessionActive_ 闩入（帧回调限量
    // 停采只认该快照，261103 审查②）；live 态 probeEnabled_ 同步对齐按钮/下会话
    {
        const auto pc = loadProbeConfigFromFile();
        probeEnabled_.store(pc.enabled, std::memory_order_relaxed);
        probeMaxFrames_.store(pc.maxFrames, std::memory_order_relaxed);
        probeFrameCount_.store(0, std::memory_order_relaxed);
        probeSessionActive_.store(pc.enabled, std::memory_order_relaxed);
        JMW_LOG_INFO("app-AppContext",
                     "[AppContext] 抽检转储会话口径: enabled={} maxFrames={}（config/fc_dump.json）",
                     probeEnabled_.load(std::memory_order_relaxed) ? 1 : 0,
                     probeMaxFrames_.load(std::memory_order_relaxed));
    }
    dm->setCaptureMode(mode);
    }   // ← 设备段结束（真机前端——中段模拟提取时设备照常采集，提取结果在 07 链内替换）

    // 命令通道点火（门禁/前置/装配失败均带因返回；各"不走打印点"已落日志）
    if (!scanWf_) return Scanner::Result::fail("扫描工作流未装配");
    scanWf_->setScanMode(mode);
    // 261029 测试数据回放帧门：回放与在线帧流同语义（在线帧门在本回调上方
    // isCapturing 分流；测试回放绕过帧流——07 侧 readFrame 按此门起停）——
    // 模式键只 arm，设备 M 键启停控制扫描/回放开始
    if (auto* dmGate = deviceManager_.get()) {
        scanWf_->setFrameGate([dmGate]() { return dmGate->isCapturing(); });
    }
    lastScanMode_ = mode;                       // 就绪态续采重启灯组依据（P3）
    const char* modeName = mode == Scanner::ScanMode::MarkerOnly      ? "标点扫描(A)"
                           : mode == Scanner::ScanMode::MarkerPlusLaser ? "面片扫描(B)"
                           : mode == Scanner::ScanMode::FineScan        ? "精细扫描(C)"
                                                                        : "深孔扫描(D)";
    auto gr = commandGate_->submit("start_scan", static_cast<int64_t>(mode));
    if (!gr.success) {
        JMW_LOG_WARN("app-AppContext", "[AppContext] {} 点火被拒: {}", modeName, gr.message);
        return gr;
    }
    // 261004 就绪凭据置位（规则 9）：arm 成功～会话终止前＝S4/S5（含停采保活），
    // 按键启停/切模式/调节族/景深凭此放行；收尾/重置/装配失败清位
    if (auto* dm2 = deviceManager_.get()) dm2->setScanReady(true);
    {
        const auto el = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0).count();
        JMW_LOG_INFO("app-AppContext", "[AppContext] ▶就绪同步段完成 t+{}ms（会话备好，等设备 M 键开扫）", el);
    }
    return Scanner::Result::ok(modeName);
}

// 直启兼容口（模拟数据/旧调用）：就绪＋立即启采（原 startScanSession 行为）
Scanner::Result AppContext::startScanSession(Scanner::ScanMode mode) {
    const auto r = armScanSession(mode);
    if (!r.success) return r;
    if (auto* dm = deviceManager_.get()) {
        dm->startCapture(mode);
        JMW_LOG_INFO("app-AppContext",
            "[AppContext] 采集启动（N10 七参·四管掩码，mode={}）", static_cast<int>(mode));
    }
    return r;
}

// P1-1：后处理点火（04/07-E）——输出路径/跳段位注入工作流后经命令通道
// start_postprocess（pre 拦空点云/S2 门禁；handler initialize+start 毫秒级返，
// STL 批算在 04 postThread_，完成经后装 onFinished 合账）
Scanner::Result AppContext::startPostProcessSession(const std::string& outputPath,
                                                    uint32_t skipStages) {
    if (!postWf_) return Scanner::Result::fail("后处理工作流未装配");
    if (!commandGate_) return Scanner::Result::fail("命令通道未装配");
    postWf_->setOutputPath(outputPath);
    postWf_->setSkipStages(skipStages);
    auto gr = commandGate_->submit("start_postprocess");
    if (!gr.success) {
        JMW_LOG_WARN("app-AppContext", "[AppContext] 后处理点火被拒: {}", gr.message);
        return gr;
    }
    JMW_LOG_INFO("app-AppContext", "[AppContext] 后处理已点火（S6），STL 输出={}", outputPath);
    return gr;
}

Scanner::Result AppContext::stopScanSession() {
    const auto t0 = std::chrono::steady_clock::now();   // 启停耗时打点（分段排查）
    JMW_LOG_INFO("app-AppContext", "[AppContext] ■停止点击 t+0ms");
    // 装配中防竞态：先等后台装配线程收尾，再走停止链——防 stop() 与 start()
    // 并发操作同一 pipeline_
    if (scanStartThread_.joinable()) scanStartThread_.join();
    if (deviceManager_) {
        // 停止只发单帧 N11 H0（灭灯，stopCapture 内）——不发 N10（用户口径
        // 2026-08-30：停止帧极简，lightsAllOff 的 N10 B0/L0 已删）
        deviceManager_->stopCapture();       // 设备侧采集停（幂等）
    }
    if (!scanWf_) return Scanner::Result::fail("扫描工作流未装配");
    auto r = commandGate_->submit("finish_scan");          // 工作流合账（handler=stop）
    if (deviceManager_) deviceManager_->setScanReady(false);   // 261004 凭据清位（会话终止回 S2）
    if (simSource_) {           // 中段模拟提取源随会话终了弃（下会话按开关重组）
        simSource_.reset();
        scanWf_->setSimSource(nullptr);
    }
    {
        const auto el = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0).count();
        JMW_LOG_INFO("app-AppContext", "[AppContext] ■停止同步段完成 t+{}ms（合账={}）", el,
                     r.success ? "ok" : r.message);
    }
    return r;
}

// ============================================================================
// 261004 矩阵规则 8·⑤重置 discard 链——停采＋撕会话「不落库」＋清全部数据回 S2。
// 与③（合账落库保数据）互补成对；由 UI ⑤处理器在用户三次确认（设备子态二次＋
// UI 弹窗一次）后调用。数据清理范围＝06 点云仓库全清（会话云＋标志点——
// 261004 用户裁定「把所有数据都清理掉」）。
// ============================================================================
Scanner::Result AppContext::discardScanSession() {
    const auto t0 = std::chrono::steady_clock::now();
    if (scanStartThread_.joinable()) scanStartThread_.join();   // 防与装配并发
    if (deviceManager_ && deviceManager_->isCapturing())
        deviceManager_->stopCapture();                          // ① 停采
    if (scanWf_) scanWf_->setFinalBAEnabled(false);             // ② 撕会话不走终局遍
    const auto r = stopScanSession();                           //   （GBA/L4/入仓全跳）
    if (scanWf_) scanWf_->setFinalBAEnabled(true);              //   恢复默认（下会话全链）
    if (pointCloudBuffer_) {                                    // ③ 清全部数据
        const auto cr = pointCloudBuffer_->clear();             //   （会话云＋标志点）
        JMW_LOG_WARN("app-AppContext", "[AppContext] ⑤重置数据清理: {}（{}）",
                      cr.success ? "全清完成" : "清理失败", cr.message);
    }
    if (sceneFeed_) sceneFeed_->clearCache();                   //   ④ 显示链缓存同清
                                                                //   （latestMarkers——防编辑门禁读残留）
    clearScanArtifacts();                                       //   ⑤ 磁盘产物同清（seed/先验/
                                                                //   检查点——防下次 arm 装回旧数据）
    const auto el = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t0).count();
    JMW_LOG_WARN("app-AppContext", "[AppContext] ⑤重置 discard 链完成 t+{}ms（不落库·全清·回 S2）", el);
    return r;
}

// ⑤ S2 分支：无会话清残留工作集（同样全清——06 点云仓库＋显示链缓存）；
// 261004 补防御：设备若仍在采集（残留态）一并停采——⑤口径＝回干净待机
Scanner::Result AppContext::clearResidualWorkingSet() {
    if (!pointCloudBuffer_) return Scanner::Result::fail("点云仓库未装配");
    if (deviceManager_ && deviceManager_->isCapturing()) {
        deviceManager_->stopCapture();          // 残留采集停（N11 H0＋相机停流）
        JMW_LOG_WARN("app-AppContext", "[AppContext] ⑤ S2 分支检出残留采集——已补停采");
    }
    const auto r = pointCloudBuffer_->clear();
    if (sceneFeed_) sceneFeed_->clearCache();   // latestMarkers 残留同清（261004）
    clearScanArtifacts();                       // 磁盘产物同清（与 discard 分支同口径）
    JMW_LOG_WARN("app-AppContext", "[AppContext] ⑤ S2 残留工作集清理: {}（{}）",
                  r.success ? "完成" : "失败", r.message);
    return r;
}

// ⑤ 重置联动：清 artifacts 会话产物（261004 用户实证「重置后旧标志点回来」）——
// markers_gba 在下次 arm 经 L4 读侧装回软先验＋seed＝「扫废重来」不全新；
// obs 检查点 104MB 级占盘。L4 产物仅在 ③（finalBAEnabled）落盘——本清理只删
// 历史残留，不与写侧竞争
void AppContext::clearScanArtifacts() {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path artDir = fs::current_path() / "artifacts";
    if (!fs::exists(artDir, ec)) return;
    Scanner::data::FileArtifactStore store(artDir.string());
    int removed = 0;
    for (const char* key : {"scan/markers_gba", "scan/poses_optimized", "scan/session_meta"})
        if (store.remove(key)) ++removed;
    for (const char* f : {"scan_laser_final.ply", "scan_obs_checkpoint.dat"})
        if (fs::remove(artDir / f, ec)) ++removed;
    JMW_LOG_WARN("app-AppContext", "[AppContext] ⑤重置 artifacts 清理: {} 项（软先验/seed/位姿/检查点）",
                  removed);
}

bool AppContext::isScanSessionActive() const {
    if (!scanWf_) return false;
    using Scanner::workflow::WorkflowState;
    const auto st = scanWf_->getState();
    return st == WorkflowState::Running || st == WorkflowState::Paused;
}

// ============================================================================
// 就绪态（05 D2/D8，实施计划 P3）——停采集保活会话：编辑会话的数据源基础
// ============================================================================
int AppContext::cameraMeasuredFps() const {
    return deviceManager_ ? deviceManager_->measuredCameraFps() : 0;
}

Scanner::Result AppContext::pauseScanSession() {
    if (!scanWf_) return Scanner::Result::fail("扫描工作流未装配");
    if (!isScanSessionActive()) return Scanner::Result::fail("无活跃扫描会话");
    if (isScanSessionPaused()) return Scanner::Result::ok("已处于就绪态");
    // 停采集保活（用户口径 2026-09-06）：N11 H0 停触发＋灭灯（协议正确口径）
    //——相机流保留（旧协议 stopCapture 不停流），管线暂停自丢帧
    if (deviceManager_) deviceManager_->stopCapture();
    const auto r = scanWf_->pause();
    JMW_LOG_INFO("app-AppContext", "[AppContext] 就绪态（N11H0 停触发灭灯·相机流保留）：{}（融合云/obs 账本保留）",
                 r.success ? "ok" : r.message);
    return r;
}

Scanner::Result AppContext::resumeScanSession() {
    if (!scanWf_) return Scanner::Result::fail("扫描工作流未装配");
    if (!isScanSessionPaused()) return Scanner::Result::fail("非就绪态（无暂停会话）");
    const auto r = scanWf_->resume();
    if (!r.success) return r;
    // 261206 续采＝此前的删除定案——通知 UI 侧（带上是否已定案）
    if (onScanResumed_) {
        try {
            onScanResumed_(scanWf_->lastResumeSealedDeletions());
        } catch (...) {
        }
    }
    // 续采：N10 重启灯组参数＋N11 H1 重启触发（2026-09-06 实测：首次启动
    // N10 即够——MCU 从默认态进入触发；但 N11H0 停触发后仅 N10 不够，
    // MCU 停在「已停」态——串口无声根因；须补 N11H1 才恢复触发）
    if (deviceManager_) {
        deviceManager_->startCapture(lastScanMode_);   // N10→FLUSH（captureSeqSteps·模式掩码）
    }
    JMW_LOG_INFO("app-AppContext", "[AppContext] 续采（N10 参数＋N11H1 重启触发）：ok");
    return Scanner::Result::ok("续采中");
}

bool AppContext::isScanSessionPaused() const {
    if (!scanWf_) return false;
    return scanWf_->getState() == Scanner::workflow::WorkflowState::Paused;
}

bool AppContext::canEnterEditSession() const {
    // P0-3 编辑门禁定案（用户口径 2026-09-21）：编辑门 = （SM==S2 待机 或
    // 扫描就绪态[暂停]）&& 有编辑数据（标志点或激光点云）。本函数为唯一事实源
    // ——SM canOperate("edit") 保持 S2 静态键（SM 无暂停态语义），暂停分支由
    // 本层并集；05/03 编辑入口（MainWindow 套索/多段线/删除）统一经此判定
    const auto s = stateMachine_
        ? stateMachine_->getCurrentState() : Scanner::service::SystemState::Init;
    const bool idle = (s == Scanner::service::SystemState::Standby) || isScanSessionPaused();
    const size_t mk = sceneFeed_ ? sceneFeed_->latestMarkers().size() : 0;
    const auto pc = pointCloudBuffer_ ? pointCloudBuffer_->getTotalPointCount() : 0;
    const bool dataOk = (mk > 0) || (pc > 0);
    if (!idle || !dataOk) {
        // 拒绝留痕（260927 排障插桩：套索点击无反应时四值一目了然）
        JMW_LOG_WARN("app-AppContext",
            "[编辑门禁] 拒绝——SM态={} 暂停={} 标志点={} 点云={}（需：待机/暂停 且 数据>0）",
            static_cast<int>(s), isScanSessionPaused(), mk, pc);
        return false;
    }
    return true;
}

void AppContext::shutdown() {
    // once 守卫：main 显式调用后，对象析构（及任何迟到路径）不再重复走关闭序列。
    // 实证（jmw_2026-08-29 日志）：无守卫时退出链跑了 3+ 轮 shutdown，末轮
    // DeviceManager::close 挂死致进程不退（cmd 窗口残留）——相机 SDK 的二次
    // 关闭路径不可依赖。首轮在 main 线程、时序确定，一轮即止
    if (shutdownDone_.exchange(true, std::memory_order_acq_rel)) return;
    if (scanStartThread_.joinable()) scanStartThread_.join();   // 装配线程收尾再关（防竞态 stop 误态）
    // 261004 加固：join 收尾线程前先取消终局遍——此前 GBA（Ceres 200 迭代×
    // 最多 4 阶段、tolerance=1e-10 实际必跑满）无界运行，真机 2020 帧会话
    // 卡 5 分钟+时用户关程序，此处 join 挂死整个进程（实测挂 3 分钟+被 Task 杀）。
    // 取消位经 07 CancelToken→09 Ceres 迭代回调 SOLVER_ABORT 一次迭代内生效，
    // join 秒级返回；时长上限（60s/阶段，09 层）是独立第二道闸
    if (scanWf_) scanWf_->cancelFinalBA();
    if (finishThread_.joinable()) finishThread_.join();         // 完成收尾线程（GBA 终局遍）先收
    if (devStartThread_.joinable()) devStartThread_.join();   // 设备启动收尾再关（防竞态）
    if (clientCalibComputeThread_.joinable()) clientCalibComputeThread_.join();   // 261128 标定计算线程先收（线程内用到会话对象）
    if (hwMonitor_) hwMonitor_->stop();
    if (faultBridgeSubId_ != 0 && eventBus_)
        eventBus_->unsubscribe(faultBridgeSubId_);
    faultBridgeSubId_ = 0;
    if (ledSubId_ != 0 && eventBus_)
        eventBus_->unsubscribe(ledSubId_);     // G8 设备灯订阅
    ledSubId_ = 0;
    if (captureStateSubId_ != 0 && eventBus_)
        eventBus_->unsubscribe(captureStateSubId_);   // 261002 采集翻转沿订阅
    captureStateSubId_ = 0;
    if (scanWf_)    scanWf_->stop();
    simSource_.reset();                                          // 模拟源随后者弃（lane 已 join）
    if (calibWf_)   calibWf_->stop();
    if (postWf_)    postWf_->stop();
    if (faultHandler_) faultHandler_->stop();
    if (deviceManager_) deviceManager_->close();   // 相机+MCU 收口（门面倒序关）
    if (clientSession_) {                 // 261128 客户端标定会话收口：设备已关（无在途帧回调）
        clientCalibFeeding_.store(false); // → 终版 manifest＋等后台落盘完成后释放
        clientSession_->writeManifest();
        clientSession_.reset();
    }
    JMW_LOG_INFO("app-AppContext", "[AppContext] 全部组件已关闭");
}

// ============================================================================
// 261128 客户端标定会话 v2（沙盒验证链同步主仓）
// 编排（AppContext 组合根）：09 ClientCalibAdapter 装载板/站位/内参 → 09
// ClientCaptureSession（门控→3/5 滑窗截获→帧组后台落盘＋manifest）→ 08 帧流
// （预览链＋会话喂帧）→ 08 标定灯序（两帧制：每相位首帧 settle 丢弃）。
// 线程：会话 feed 在相机帧回调线程串行执行（契约：单帧流串行喂入）；门控读数/日志
// 经互斥快照累积；UI 事件驱动刷新（261202：快照写后持锁触发 setClientCalibNotifyCallback
// 注册的通知，UI 合并排队到 UI 线程；QTimer 1s 仅作帧流停看门狗）。
// 会话输出：<工作目录>/calib_sessions/capture_<时间戳>/{capture.json, station_XX/}
// ============================================================================
namespace {
std::string clientCalibStamp() {   // yyyyMMdd_HHmmss
    const std::time_t t = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm tm{};
    localtime_s(&tm, &t);
    char b[32];
    std::snprintf(b, sizeof(b), "%04d%02d%02d_%02d%02d%02d", tm.tm_year + 1900, tm.tm_mon + 1,
                  tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec);
    return b;
}
} // namespace

// 261128 客户端标定采集档（组合根定值；沙盒真机验证口径 261122/261123）：曝光 0.4ms、
// 标记相位补光 B60、激光相位补光关死 B0；激光亮度取当前扫描档位账本值（标定激光
// 亮度＝实扫档位）。
// 261129 增益：实测不动（gainDbL/R<0＝不改）。主程序开相机固定 10dB 下左右白色反光圆片 100% 饱和
//（峰值 255），曾试两侧降 0dB：右相机圆片合格（饱和 0.005、峰值 199），但相机残差没有变好
//（0dB 会话 113801：rmsL 0.482/rmsR 0.424，对 162744 的 0.433/0.394），而激光链塌了——激光线核心
// 在任何增益下都饱和（0dB/默认/10dB 线像素 p99 均 255），降增益只是让线变窄，提取前端（阈值左
// 80/右 60＋腐蚀）把细线吃掉：T 组线段 307 → 33，同代码跑沙盒默认增益会话也只有 16。故圆片饱和
// 不是残差主因（主因是板点位置偏差，见 09 client_compute 调查记录），成像维持 10dB。
// ⚠ 261129 晚修订：上面"饱和不是主因"是基于板点修正**前**的 RMS（0.43~0.48，被板点误差主导）。
//   板点修正后（0.51→0.18）剩余 0.17px 的首要瓶颈正是圆片饱和削边：标记帧圆点内部 100% 饱和、
//   边缘仅 1px 过渡，亚像素圆心只剩量化噪声（厂家数据 0.04px）。增益仍不动（伤激光链），改走
//   标记相位补光（见 startClientCalibration 的 JMW_CALIB_MARKER_FILL 试验口）。
// 增益覆盖能力保留在 08（CalibLightProfile::gainDbL/R），缺省不启用。
// 退出标定恢复原增益（08 DeviceManager::applyCalibProfileOnLogic）。
// 原主仓灯序沿用扫描档位（账本曝光 1.40ms＋激光相位补光常开）：标记帧运动模糊
//（实测圆片峰值仅 131、半径虚大 5.5px）、激光帧被补光淹没（261128 四会话实证：掩膜阈值上
// 像素 57~59% 对沙盒 2%）——相机链精度受损、激光链不可用。08 侧曝光/增益仅临时覆盖相机、不写账本
constexpr Scanner::device::DeviceManager::CalibLightProfile kClientCalibLightProfile{
    /*active*/ true, /*markerFill*/ 60, /*laserPhaseFill*/ 0, /*exposureMs*/ 0.4,
    /*gainDbL*/ -1.0, /*gainDbR*/ -1.0};

Scanner::Result AppContext::startClientCalibration() {
    auto* dm = deviceManager_.get();
    if (!dm || !dm->isDeviceReady())
        return Scanner::Result::fail("设备未就绪——请等待自检完成（相机/串口）");
    if (!licensePassed())
        return Scanner::Result::fail("软件未授权——请重启软件输入验证码后重试");
    if (clientCalibFeeding_.load())
        return Scanner::Result::fail("客户端标定会话已在进行");
    if (clientCalibComputeRunning_.load())   // 261128 计算线程持有会话对象——计算中不得重建
        return Scanner::Result::fail("客户端标定计算进行中——请等待计算完成后再采集");
    // 上一会话对象若仍在（停采后延迟释放）：此刻未喂帧，释放安全
    clientSession_.reset();

    // 1) 配置（新标准板 / JSON 站位表 v4 / 实机内参——沙盒真机验证口径）
    const std::string boardJson = "config/client_board.json";
    const std::string stationsSpec = "file:config/client_stations.json";
    const std::string intrJson = "config/client_intrinsics.json";
    Scanner::calibration::ClientCalibAdapter adapter;
    if (!adapter.loadConfig(boardJson, stationsSpec, intrJson)) {
        JMW_LOG_WARN("app-AppContext", "[ClientCalib] 配置加载失败: {} / {} / {}",
                     boardJson, stationsSpec, intrJson);
        return Scanner::Result::fail("客户端标定配置加载失败（config/client_board.json / "
                                     "client_stations.json / client_intrinsics.json）");
    }
    // 2) 采集会话
    Scanner::calibration::ClientCaptureSessionConfig cfg;
    const auto& ac = adapter.config();
    cfg.stations = ac.stations;
    cfg.spec = ac.spec;
    clientCalibBoard_ = ac.spec;         // UI 棋盘按真实板定义画（clientCalibBoardSpec）
    cfg.K0 = ac.rig.camL;
    cfg.K0R = ac.rig.camR;
    cfg.hasK0R = true;
    cfg.rect = ac.rect;
    cfg.phaseCount = 5;                 // 08 标定灯序五态：补光/左斜/右斜/精细/深孔
    cfg.acceptorNeed = 3;               // 3/5 滑窗截获
    cfg.outDir = "calib_sessions/capture_" + clientCalibStamp();
    // 【261205 现场指令「标定的图像都保存下来，我好做算法对照」】JMW_CALIB_SAVE_GATE_FRAMES=1 或标志文件
    // config/client_calib_save_all.flag 存在（工作目录 bin）任一成立即开：整个会话的标记相位帧左右目
    // 全量落盘（会话目录 gate_ok_/gate_fail_ 前缀，含未识别出板的帧）；两者皆无＝产品原行为
    //（每站只存截获的 p0..p4 × L/R 共 10 张，落 station_XX/）。标志文件对 F5/双击/启动器三种启动方式一致
    {
        const char* e = std::getenv("JMW_CALIB_SAVE_GATE_FRAMES");
        std::error_code fec;
        cfg.saveGateDebugFrames = (e && std::atoi(e) != 0)
                                  || std::filesystem::exists("config/client_calib_save_all.flag", fec);
        if (cfg.saveGateDebugFrames)
            JMW_LOG_INFO("app-AppContext", "[ClientCalib] 标记帧全量落盘已开：会话目录 gate_ok_/gate_fail_ 前缀（左右目）");
    }
    cfg.info.mode = "live";
    cfg.info.device = "LeadScannerK2";
    cfg.info.stationsKind = stationsSpec;
    cfg.info.boardJson = boardJson;
    cfg.info.intrinsicsJson = intrJson;
    cfg.info.skippedNotes = ac.stationNotes;
    try {
        clientSession_ = std::make_unique<Scanner::calibration::ClientCaptureSession>(cfg);
    } catch (const std::exception& e) {
        return Scanner::Result::fail(std::string("客户端标定会话创建失败：") + e.what());
    }
    auto* session = clientSession_.get();
    {
        std::lock_guard<std::mutex> lock(clientCalibMtx_);
        clientCalibSnap_ = ClientCalibSnapshot{};
        clientCalibLogQueue_.clear();
        clientCalibSnap_.running = true;
        clientCalibSnap_.total = session->totalStations();
        clientCalibSnap_.station = session->stationIndex() + 1;
        clientCalibSnap_.outDir = cfg.outDir;
    }
    clientCalibFrameTick_.store(0, std::memory_order_relaxed);
    session->onGate = [this, session](const scal::GateReading& g) {
        std::lock_guard<std::mutex> lock(clientCalibMtx_);
        auto& s = clientCalibSnap_;
        s.station = session->stationIndex() + 1;
        s.captured = session->capturedCount();
        s.gateOk = g.ok;
        s.distMm = g.distMm;
        s.dDistMm = g.dDistMm; s.dYawDeg = g.dYawDeg; s.dPitchDeg = g.dPitchDeg;
        s.inTol = g.inTol;
        s.distHint = g.distHint; s.yawHint = g.yawHint; s.pitchHint = g.pitchHint;
        if (!session->allDone()) {                 // 当前站目标（UI 显示"标定到哪个姿态"）
            const auto& st = session->currentStation();
            s.targetZ = st.zMm; s.targetTilt = st.tiltDeg; s.targetAz = st.azimuthDeg;
        }
        notifyClientCalibLocked();                 // 261202 事件驱动 UI
    };
    // 261128 标记帧回调（UI 实时画面：帧＋编号成功的点）——帧 Mat 引用计数共享零拷贝
    session->onMarker = [this](const Scanner::calibration::ClientCaptureFrame& f,
                               const scal::GateReading& g) {
        std::lock_guard<std::mutex> lock(clientCalibMtx_);
        clientCalibSnap_.markerFrame = f.leftGray;
        clientCalibSnap_.dotCenters = g.dotCenters;
        clientCalibSnap_.dotAnchorIdx = g.dotAnchorIdx;
        clientCalibSnap_.dotCol = g.dotCol;
        clientCalibSnap_.dotRow = g.dotRow;
        notifyClientCalibLocked();                 // 261202 事件驱动 UI
    };
    session->onLog = [this](const std::string& line) {
        {
            std::lock_guard<std::mutex> lock(clientCalibMtx_);
            clientCalibLogQueue_.push_back(line);
        }
        JMW_LOG_INFO("app-ClientCalib", "{}", line);
    };
    session->onStationCaptured = [this, session](int) {
        std::lock_guard<std::mutex> lock(clientCalibMtx_);
        clientCalibSnap_.captured = session->capturedCount();
        clientCalibSnap_.station = session->stationIndex() + 1;
        if (!session->allDone()) {
            const auto& st = session->currentStation();
            clientCalibSnap_.targetZ = st.zMm; clientCalibSnap_.targetTilt = st.tiltDeg;
            clientCalibSnap_.targetAz = st.azimuthDeg;
        }
        notifyClientCalibLocked();                 // 261202 事件驱动 UI
    };
    session->onSummary = [this](const std::string&) {
        std::lock_guard<std::mutex> lock(clientCalibMtx_);
        clientCalibSnap_.done = true;
        notifyClientCalibLocked();                 // 261202 事件驱动 UI
    };
    // 3) 帧流（单槽：后注册生效）：预览链＋会话喂帧
    clientCalibFeeding_.store(true, std::memory_order_release);
    const auto rStream = dm->startFrameStream([this](const Scanner::hal::StereoFrame& frame) {
        clientCalibFrameTick_.fetch_add(1, std::memory_order_relaxed);
        if (frameBuffer_) {                    // 预览链：06 FrameBuffer（同 armCalibCapture）
            Scanner::data::FrameData fd;
            fd.frameId = frame.frameId;
            fd.timestamp = frame.timestamp;
            fd.leftGray = frame.leftGray;
            fd.rightGray = frame.rightGray;
            fd.lightPhase = frame.lightPhase;
            frameBuffer_->pushFrame(fd);
        }
        if (!clientCalibFeeding_.load(std::memory_order_acquire)) return;
        if (Scanner::calibration::ClientCaptureSession* s = clientSession_.get()) {
            Scanner::calibration::ClientCaptureFrame fr;   // 帧 Mat 为 08 clone 出的独占副本——共享零拷贝
            fr.leftGray = frame.leftGray;
            fr.rightGray = frame.rightGray;
            fr.tempC = frame.tempC;
            s->feed(fr, frame.lightPhase);
        }
    });
    if (!rStream.success) {
        clientCalibFeeding_.store(false);
        clientSession_.reset();
        std::lock_guard<std::mutex> lock(clientCalibMtx_);
        clientCalibSnap_.running = false;
        return Scanner::Result::fail("客户端标定帧流挂接失败: " + rStream.message);
    }
    // 4) 灯序（两帧制；08 内顺序铁律：相机先布防→再发 N10）＋标定采集档（曝光 0.4ms/
    //    激光相位补光关——须先于灯序 N10，首拍即按档组参）
    dm->setCalibTwoFrameMode(true);
    {
        // 261129 圆点去饱和试验口：标记相位补光可用环境变量临时覆盖（缺省 60，行为不变）。
        // 背景：标记帧圆点内部 100% 饱和（255）、边缘仅 1px 过渡——亚像素圆心只剩量化噪声，
        // 是相机残差 0.17px（厂家 0.04px）的首要瓶颈；激光相位补光本就为 0，只动标记相位
        // 不影响激光链。用法：set JMW_CALIB_MARKER_FILL=30 → 启动 → 跑标定采集 → 离线看
        // 圆点峰值/边缘宽度与残差，定值后回写 kClientCalibLightProfile 并删本试验口。
        auto prof = kClientCalibLightProfile;
        if (const char* e = std::getenv("JMW_CALIB_MARKER_FILL")) {
            const int fill = std::atoi(e);
            if (fill >= 0 && fill <= 255) {
                prof.markerFill = fill;
                JMW_LOG_WARN("app-AppContext", "[ClientCalib] 标记相位补光试验覆盖 JMW_CALIB_MARKER_FILL={}（缺省 {}）",
                             fill, kClientCalibLightProfile.markerFill);
            }
        }
        dm->setCalibLightProfile(prof);
    }
    dm->startCalibLightCycle();
    JMW_LOG_INFO("app-AppContext", "[ClientCalib] 客户端标定会话启动: {} 站 → {}",
                 session->totalStations(), cfg.outDir);
    return Scanner::Result::ok("客户端标定已启动——灯序自动循环，按引导逐站对准标定板");
}

Scanner::Result AppContext::stopClientCalibration() {
    clientCalibFeeding_.store(false, std::memory_order_release);   // 先停喂帧（在途回调此后只走预览）
    if (deviceManager_) {
        deviceManager_->stopCapture();        // N11 H0 收口灭灯＋标定灯序退出
        deviceManager_->setCalibLightProfile({});   // 261128 退出标定采集档：曝光回账本、灯序补光回账本
    }
    {
        std::lock_guard<std::mutex> lock(clientCalibMtx_);
        clientCalibSnap_.running = false;
        notifyClientCalibLocked();     // 261202 事件驱动 UI：UI 侧见 running=false 即停看门狗
    }
    JMW_LOG_INFO("app-AppContext", "[ClientCalib] 客户端标定会话停止（已采数据保留）");
    return Scanner::Result::ok();
}

// ============================================================================
// 261128 客户端标定计算流程（采完 → 自动标定 → 精度 → 确认保存 → 更新参数）
// 编排（AppContext 组合根）：计算在工作线程跑 09 runClientCalibCompute（离线工具
// client_calib_offline 走同一份代码——结果一致）；进度/完成回调在工作线程触发，UI 侧
// queued 切回 UI 线程。确认保存：厂家格式全套（06 CalibrationRepository 与 07 扫描链只认
// 这套）先落临时目录经独立仓库装载校验 → 旧档备份 → 逐文件原子替换 → 重载标定仓库。
// ============================================================================
namespace {
// Windows 原子替换（不引 windows.h）：MOVEFILE_REPLACE_EXISTING=1 | MOVEFILE_WRITE_THROUGH=8
extern "C" __declspec(dllimport) int __stdcall MoveFileExW(const wchar_t*, const wchar_t*, unsigned long);
bool replaceFileAtomically(const std::filesystem::path& src, const std::filesystem::path& dst) {
    return MoveFileExW(src.c_str(), dst.c_str(), 1UL | 8UL) != 0;
}
bool writeBytes(const std::filesystem::path& p, const std::string& bytes) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    f.close();
    return static_cast<bool>(f);
}
}  // namespace

void AppContext::setClientCalibProgressCallback(
    std::function<void(const std::string&, double, const std::string&)> cb) {
    std::lock_guard<std::mutex> lock(clientCalibMtx_);
    clientCalibProgressCb_ = std::move(cb);
}

void AppContext::setClientCalibDoneCallback(std::function<void()> cb) {
    std::lock_guard<std::mutex> lock(clientCalibMtx_);
    clientCalibDoneCb_ = std::move(cb);
}

void AppContext::setClientCalibNotifyCallback(std::function<void()> cb) {
    std::lock_guard<std::mutex> lock(clientCalibMtx_);
    clientCalibNotifyCb_ = std::move(cb);   // 持锁替换：与 notifyClientCalibLocked 的在途调用互斥
}

void AppContext::setScanHintCallback(std::function<void(const std::string&)> cb) {
    std::lock_guard<std::mutex> lock(scanHintMtx_);
    scanHintCb_ = std::move(cb);   // 261205 持锁替换：与 notifyScanHint 的在途调用互斥
}

void AppContext::notifyScanHint(const std::string& msg) {
    std::lock_guard<std::mutex> lock(scanHintMtx_);
    if (scanHintCb_) scanHintCb_(msg);   // 回调须轻量：只做 queued 投递 UI 线程，不得再取本锁
}

bool AppContext::clientCalibComputeResult(Scanner::calibration::ClientCalibComputeResult& out) const {
    std::shared_ptr<Scanner::calibration::ClientCalibComputeResult> r;
    {
        std::lock_guard<std::mutex> lock(clientCalibMtx_);
        r = clientCalibResult_;
    }
    if (!r) return false;
    out = *r;
    return true;
}

// —— 261129 摄影测量后台重建（Task 10）——
bool AppContext::photogramRunning() const {
    return photogram_ && photogram_->isRunning();
}

void AppContext::setPhotogramFinishedCallback(
    std::function<void(bool, const calib::PhotogramResult&)> cb) {
    std::lock_guard<std::mutex> lk(photogramMtx_);
    photogramFinishedCb_ = std::move(cb);
}

Scanner::Result AppContext::startClientCalibCompute() {
    if (clientCalibComputeRunning_.load())
        return Scanner::Result::fail("客户端标定计算已在进行");
    auto* session = clientSession_.get();
    if (!session)
        return Scanner::Result::fail("没有客户端标定会话——请先采集 25 个姿态");
    if (clientCalibFeeding_.load())
        return Scanner::Result::fail("采集仍在进行——全部姿态采完后自动开始标定");
    if (!session->allDone())
        return Scanner::Result::fail("姿态未采完（已采 " + std::to_string(session->capturedCount()) +
                                     "/" + std::to_string(session->totalStations()) + "）——全部采完才能标定");
    std::string outDir;
    {
        std::lock_guard<std::mutex> lock(clientCalibMtx_);
        outDir = clientCalibSnap_.outDir;
    }
    if (outDir.empty())
        return Scanner::Result::fail("会话输出目录未知");

    if (clientCalibComputeThread_.joinable()) clientCalibComputeThread_.join();   // 上一轮已结束
    clientCalibComputeRunning_.store(true);
    clientCalibComputeThread_ = std::thread([this, session, outDir]() {
        const auto t0 = std::chrono::steady_clock::now();
        session->waitAllSaved();       // 帧组后台落盘收尾——计算前保证已全部落盘
        session->writeManifest();      // 最新账
        Scanner::calibration::ClientCalibComputeConfig cfg;   // 产品缺省口径
        auto r = Scanner::calibration::runClientCalibCompute(
            outDir, outDir, cfg,
            [this](const std::string& stage, double fraction, const std::string& detail) {
                std::function<void(const std::string&, double, const std::string&)> cb;
                {
                    std::lock_guard<std::mutex> lock(clientCalibMtx_);
                    cb = clientCalibProgressCb_;
                }
                if (cb) cb(stage, fraction, detail);
            });
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0).count();
        // 结果对象线程内持有一份本地引用（日志读它）；成员指针在锁内写——UI 线程只经
        // clientCalibComputeResult() 拷贝读，不与这里并发写
        auto res = std::make_shared<Scanner::calibration::ClientCalibComputeResult>(std::move(r));
        {
            std::lock_guard<std::mutex> lock(clientCalibMtx_);
            clientCalibResult_ = res;
        }
        clientCalibComputeRunning_.store(false);
        JMW_LOG_INFO("app-AppContext",
                     "[ClientCalib] 标定计算结束：{}ms 视图 {}/{} 相机 rmsL={:.4f} rmsR={:.4f} 极线={:.4f} "
                     "激光 ok={} 残差={:.4g} 温表 ok={} 结论={} 产物={}",
                     ms, res->viewsUsed, res->viewsTotal,
                     res->rmsL, res->rmsR, res->epipolarMean,
                     res->laserOk, res->pjcRms, res->cmttOk,
                     res->overall, res->message);
        std::function<void()> done;
        {
            std::lock_guard<std::mutex> lock(clientCalibMtx_);
            done = clientCalibDoneCb_;
        }
        if (done) done();
    });
    JMW_LOG_INFO("app-AppContext", "[ClientCalib] 标定计算启动：{}", outDir);
    return Scanner::Result::ok("客户端标定计算已启动");
}

Scanner::Result AppContext::applyClientCalibration(std::string* backupDir) {
    namespace fs = std::filesystem;
    std::shared_ptr<Scanner::calibration::ClientCalibComputeResult> res;
    {
        std::lock_guard<std::mutex> lock(clientCalibMtx_);
        res = clientCalibResult_;
    }
    if (!res) return Scanner::Result::fail("没有标定结果——请先完成标定计算");
    if (!res->success || res->overall == "Fault")
        return Scanner::Result::fail("标定未通过（关键产物缺失），不能保存：" + res->message);
    if (res->factoryFiles.empty())
        return Scanner::Result::fail("标定产物为空，不能保存");
    if (!calibRepo_) return Scanner::Result::fail("标定仓库不可用");

    const std::string ts = clientCalibStamp();
    const fs::path cfgDir = fs::path("config");
    const fs::path staging = cfgDir / ("calib_staging_" + ts);
    std::error_code ec;
    // ① 新档落临时目录 → 独立仓库装载校验（坏档在这一步被拦下，现役参数不动）
    fs::create_directories(staging, ec);
    for (const auto& f : res->factoryFiles) {
        if (!writeBytes(staging / f.name, f.bytes)) {
            fs::remove_all(staging, ec);
            return Scanner::Result::fail("新标定档写入临时目录失败：" + f.name);
        }
    }
    {
        Scanner::data::CalibrationRepository probe;
        const auto lr = probe.load((staging / "calibration.json").string());
        if (!lr.success) {
            fs::remove_all(staging, ec);
            return Scanner::Result::fail("新标定档校验失败（仓库装载被拒）：" + lr.message);
        }
        Scanner::data::ReadyReport rr;
        (void)probe.readyForScan(rr);
        std::string missing;
        for (const auto& m : rr.missing) missing += (missing.empty() ? "" : ", ") + m;
        JMW_LOG_INFO("app-AppContext", "[ClientCalib] 新档校验：仓库装载通过，门禁缺项={}",
                     missing.empty() ? "无" : missing);
    }
    // ② 备份将被替换的现役文件
    const fs::path backup = cfgDir / ("calib_backup_" + ts);
    for (const auto& f : res->factoryFiles) {
        const fs::path cur = cfgDir / f.name;
        if (!fs::exists(cur, ec)) continue;
        fs::create_directories(backup, ec);
        std::error_code ec2;
        fs::copy_file(cur, backup / f.name, fs::copy_options::overwrite_existing, ec2);
        if (ec2) {
            fs::remove_all(staging, ec);
            return Scanner::Result::fail("现役标定档备份失败：" + cur.string() + "（" + ec2.message() + "）");
        }
    }
    // ③ 逐文件原子替换；任一失败回滚已替换文件
    std::vector<std::string> replaced;
    for (const auto& f : res->factoryFiles) {
        const fs::path dst = cfgDir / f.name;
        const fs::path tmp = cfgDir / (f.name + ".tmp");
        if (!writeBytes(tmp, f.bytes) || !replaceFileAtomically(tmp, dst)) {
            for (const auto& name : replaced) {
                const fs::path b = backup / name;
                if (fs::exists(b, ec)) replaceFileAtomically(b, cfgDir / name);
            }
            fs::remove(tmp, ec);
            fs::remove_all(staging, ec);
            return Scanner::Result::fail("标定档替换失败（已回滚到替换前状态）：" + f.name);
        }
        replaced.push_back(f.name);
    }
    fs::remove_all(staging, ec);
    // ④ 重载标定仓库（扫描流水线在会话建立时读 camera_calib.json 与温表文件——下一次扫描即用新参数）
    const auto lr = calibRepo_->load("config/calibration.json");
    if (backupDir) *backupDir = backup.string();
    JMW_LOG_INFO("app-AppContext", "[ClientCalib] 标定参数已更新：{} 个文件，旧档备份 {}，仓库重载 {}",
                 replaced.size(), backup.string(), lr.success ? "成功" : lr.message);
    return Scanner::Result::ok("标定参数已更新");
}

AppContext::ClientCalibSnapshot AppContext::clientCalibSnapshot() {
    std::lock_guard<std::mutex> lock(clientCalibMtx_);
    ClientCalibSnapshot s = clientCalibSnap_;
    s.logs.swap(clientCalibLogQueue_);        // 取走即清
    s.frames = clientCalibFrameTick_.load(std::memory_order_relaxed);
    return s;
}

// ============================================================================
// 授权（过渡：固定验证码顶位 license 自检项——design.md §二；
// 真狗到货由 DongleGuard 挑战应答接替，守卫两处与上报口径不变）
// ============================================================================
void AppContext::submitLicenseCode(const std::string& code) {
    // 占位码 88888888 的 SHA-256——正式码人工定后替换（换码命令 design.md §2.5）
    static constexpr char kLicenseSha256[] =
        "615ed7fb1504b0c724a296d7a69e6c7b2f9ea2c57c1d8206c5afdf392ebdfd25";
    const bool ok = Scanner::device::LicenseGate(kLicenseSha256).verify(code);
    if (ok) JMW_LOG_INFO("app", "[授权] 验证码校验通过");
    else    JMW_LOG_WARN("app", "[授权] 验证码校验失败——核心功能锁定（软门禁）");
    notifySelfCheckItem("license", ok);
}

bool AppContext::licensePassed() const {
    std::lock_guard<std::mutex> lock(selfCheckMtx_);
    return selfCheck_.license;
}

void AppContext::notifySelfCheckItem(const std::string& item, bool ok) {
    {
        std::lock_guard<std::mutex> lock(selfCheckMtx_);
        if      (item == "camera")     selfCheck_.camera     = ok;
        else if (item == "serialPort") selfCheck_.serialPort = ok;
        else if (item == "license")    selfCheck_.license    = ok;
        else if (item == "mcuLink")    selfCheck_.mcuLink    = ok;
        else if (item == "bgLight")    selfCheck_.bgLight    = ok;
        else if (item == "laser")      selfCheck_.laser      = ok;
        else return;
        ++selfCheck_.reportedCount;
        // 到齐即完成——任意到达顺序成立（261107 修复：license 改由启动弹窗主线程
        // 上报后可能晚于设备末项，仅靠 startupSelfCheck 回调设 done 会漏——
        // 实证：camera 后 license 到，系统已 Standby 而初始化弹窗傻等 20s 兜底）
        if (selfCheck_.reportedCount >= 6) selfCheck_.done = true;
    }
    JMW_LOG_INFO("app", "自检项 {}: {}", item, ok ? "通过" : "失败");
    if (!ok) {
        // 流程不走点：自检失败升级 warn（S1 卡点根因要可在日志直接检索）
        JMW_LOG_WARN("app", "[自检] 项 '{}' 失败——该链路不通，后续依赖项将受阻", item);
    }
    // 全过且仍处 S1 → 经命令通道切 S2（恰一次：submit 成功即离 S1，重复调用幂等失败）
    if (selfCheckAllPassed() &&
        stateMachine_->getCurrentState() == Scanner::service::SystemState::Init) {
        commandGate_->submit("system_ready");
    }
}

bool AppContext::selfCheckAllPassed() const {
    std::lock_guard<std::mutex> lock(selfCheckMtx_);
    return selfCheck_.camera && selfCheck_.serialPort && selfCheck_.mcuLink &&
           selfCheck_.bgLight && selfCheck_.laser && selfCheck_.license;
}

std::vector<std::pair<std::string, bool>> AppContext::selfCheckSnapshot() const {
    std::lock_guard<std::mutex> lock(selfCheckMtx_);
    return {{"通讯",   selfCheck_.serialPort && selfCheck_.mcuLink},
            {"加密狗", selfCheck_.license},
            {"补光灯", selfCheck_.bgLight},
            {"激光器", selfCheck_.laser},
            {"相机",   selfCheck_.camera},
            {"完成",   selfCheck_.done}};
}

bool AppContext::selfCheckDone() const {
    std::lock_guard<std::mutex> lock(selfCheckMtx_);
    return selfCheck_.done;
}

// ============================================================================
// 中段模拟提取（调试件；主界面「模拟数据」开关——start_scan 时读取组装）
// ============================================================================

// ASCII PLY 限量读取（前 maxPts 点——pointcloud.ply 3100 万点大文件专用；
// 06 importPLY 对该量级文件实测失败回退，故装配层自持读取器）
namespace {
bool loadAsciiPlyLimited(const std::string& path, size_t maxPts,
                         std::vector<cv::Point3f>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) return false;
    std::string line;
    long long vertexCount = 0;
    bool headerEnd = false;
    while (std::getline(f, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line == "end_header") { headerEnd = true; break; }
        if (line.compare(0, 14, "element vertex") == 0)
            vertexCount = std::stoll(line.substr(15));
    }
    if (!headerEnd || vertexCount <= 0) return false;
    const size_t n = std::min<size_t>(maxPts, static_cast<size_t>(vertexCount));
    out.clear();
    out.reserve(n);
    char buf[1 << 16];
    for (size_t i = 0; i < n && f.good(); ) {
        f.read(buf, sizeof buf);
        const std::streamsize got = f.gcount();
        if (got <= 0) break;
        std::streamsize pos = 0;
        while (pos < got && i < n) {
            const char* nl = static_cast<const char*>(
                memchr(buf + pos, '\n', static_cast<size_t>(got - pos)));
            if (!nl) break;                          // 半行留待下块（简化：丢弃头部残行）
            float x = 0, y = 0, z = 0;
            if (sscanf(buf + pos, "%f %f %f", &x, &y, &z) == 3) {
                if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z))
                    out.emplace_back(x, y, z);
                ++i;
            }
            pos = static_cast<std::streamsize>(nl - buf) + 1;
        }
    }
    return !out.empty();
}
} // namespace

// 模拟数据集·激光档主源读取（260919 用户口径）：「加载点云」按钮同源数据
// D:/pointcloud_100M.ply 的**前 3000 万点**——binary LE、15B/点（3×f32 xyz＋
// 3×u8 rgb，同 OSGWidget::loadTestDataFromPLY 的流式口径与截断上限）
namespace {
bool loadPointCloud100MLimited(const std::string& path, size_t maxPts,
                               std::vector<cv::Point3f>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) return false;
    std::vector<char> sbuf(1 << 20, '\0');
    f.rdbuf()->pubsetbuf(sbuf.data(), static_cast<std::streamsize>(sbuf.size()));
    std::string line;
    long long vertexCount = 0;
    bool binaryLE = false, headerEnd = false;
    while (std::getline(f, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line == "end_header") { headerEnd = true; break; }
        if (line.compare(0, 14, "element vertex") == 0)
            vertexCount = std::stoll(line.substr(15));
        if (line.find("binary_little_endian") != std::string::npos) binaryLE = true;
    }
    if (!headerEnd || vertexCount <= 0 || !binaryLE) return false;
    const size_t n = std::min<size_t>(maxPts, static_cast<size_t>(vertexCount));
    constexpr size_t kBytesPerPoint = 15;        // 3×f32 + 3×u8
    out.clear();
    out.reserve(n);
    std::vector<char> buf(1 << 20, '\0');
    size_t got = 0;
    while (got < n) {
        const size_t batch = std::min<size_t>(n - got, buf.size() / kBytesPerPoint);
        f.read(buf.data(), static_cast<std::streamsize>(batch * kBytesPerPoint));
        const size_t rd = static_cast<size_t>(f.gcount()) / kBytesPerPoint;
        if (rd == 0) break;
        for (size_t i = 0; i < rd; ++i) {
            float x, y, z;
            std::memcpy(&x, buf.data() + i * kBytesPerPoint, 4);
            std::memcpy(&y, buf.data() + i * kBytesPerPoint + 4, 4);
            std::memcpy(&z, buf.data() + i * kBytesPerPoint + 8, 4);
            if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z))
                out.emplace_back(x, y, z);
        }
        got += rd;
    }
    return !out.empty();
}
} // namespace

// ============================================================================
// 抽检转储开关（五链中间结果抽检转储，07 probe 挂钩）：
// live 态置位＋原子回写 config/fc_dump.json（读改写保住 count/frames 等其他
// 字段——07 FiveChainAdapter 装配时同源读取，两端口径一致）；文件不存在则从
// 空 json 起步建 probe 段。只改 live 态与文件——进行中会话口径已快照在
// probeSessionActive_（261103 审查②），下会话装配才生效。整体 try-catch：
// 文件失败仅内存态生效（不拦 UI）
// ============================================================================
void AppContext::setProbeEnabled(bool on) {
    probeEnabled_.store(on, std::memory_order_relaxed);
    try {
        nlohmann::json j = nlohmann::json::object();
        {
            std::ifstream fin("config/fc_dump.json");
            if (fin.is_open()) {
                try {
                    fin >> j;   // 读改写：保住 probe.frames/count 等既有字段
                } catch (const std::exception&) {
                    j = nlohmann::json::object();   // 损坏/空文件——从空 json 起步重建
                }
                if (!j.is_object()) j = nlohmann::json::object();
            }   // 文件不存在：保持空 json，下方建 probe 段
        }
        j["probe"]["enabled"] = on;
        // 261103 审查④：原子写——先写 .tmp 再 rename 覆盖（防中断/崩溃留半截
        // json，下次装配解析失败回退缺省口径）。Windows 的 rename 不覆盖已存在
        // 目标：先 remove 目标（errc 忽略——不存在/删除失败均交 rename 裁决），
        // 失败走下方既有 catch 静默
        const std::filesystem::path dst = "config/fc_dump.json";
        const std::filesystem::path tmp = dst.string() + ".tmp";
        {
            std::ofstream fout(tmp, std::ios::trunc);
            if (!fout.is_open())
                throw std::runtime_error(tmp.string() + " 打不开（写）");
            fout << j.dump(2) << '\n';
            fout.flush();
            if (!fout) throw std::runtime_error(tmp.string() + " 写入失败");
        }
        std::error_code ec;
        std::filesystem::remove(dst, ec);   // errc 忽略（不存在=正常；失败由 rename 报）
        std::filesystem::rename(tmp, dst, ec);
        if (ec) throw std::runtime_error("覆盖 config/fc_dump.json 失败: " + ec.message());
        JMW_LOG_INFO("app-AppContext",
                     "[AppContext] 抽检转储: {}（已原子回写 config/fc_dump.json）",
                     on ? "开" : "关");
    } catch (const std::exception& e) {
        JMW_LOG_WARN("app-AppContext",
                     "[AppContext] 抽检转储回写 config/fc_dump.json 失败（{}）——"
                     "内存态开关仍生效，下个会话装配按文件缺省口径", e.what());
    }
}

void AppContext::assembleSimSource() {
    // 场景组装：标志点←PLY（JMW_SIM_MARKERS_PLY 覆写，缺省 D:/markers_30.ply）；
    // 激光←「导入点云」stash；两者缺一 builtin fallback（保链路可用，warn 留痕）
    Scanner::pipeline::SimScene scene;
    const char* plyEnv = std::getenv("JMW_SIM_MARKERS_PLY");
    const std::string plyPath = plyEnv && *plyEnv ? std::string(plyEnv)
                                                  : std::string("D:/markers_30.ply");
    auto mr = Scanner::pipeline::SimScene::loadMarkersFromPly(plyPath, scene);
    if (!mr.success)
        JMW_LOG_WARN("app-AppContext", "[SimScan] 标志点 PLY 不可用（{}）——builtin 兜底: {}",
                     mr.message, plyPath);
    scene.laser = lastImportedCloud_;
    if (scene.laser.empty()) {
        // 模拟数据集·激光档（260919 用户口径）：主源＝「加载点云」按钮同源
        // D:/pointcloud_100M.ply 前 3000 万点；JMW_SIM_LASER_PLY 覆写走文本
        // PLY；均无才退 builtin
        std::vector<cv::Point3f> laserPts;
        std::string srcDesc;
        const char* laserEnv = std::getenv("JMW_SIM_LASER_PLY");
        if (laserEnv && *laserEnv) {
            if (Scanner::data::fileio::importPLY(laserEnv, laserPts) && !laserPts.empty())
                srcDesc = laserEnv;
        } else {
            // 主源＝pointcloud_100M.ply 前 3000 万点（260919 回退定版：该版本
            // 标志点/激光显示正常——终值 ~87 万为该窄带数据的 0.5mm 唯一格全量，
            // 属扫完非卡死。pointcloud.ply 米级场景版显示异常未解，仅经
            // JMW_SIM_LASER_PLY 覆写可用）
            if (loadPointCloud100MLimited("D:/pointcloud_100M.ply", 30000000,
                                          laserPts)) {
                srcDesc = "D:/pointcloud_100M.ply 前 3000 万点";
            }
        }
        if (!laserPts.empty()) {
            scene.laser = std::move(laserPts);
            JMW_LOG_INFO("app-AppContext", "[SimScan] 激光数据集文件装载: {} 点 ← {}",
                         scene.laser.size(), srcDesc);
        }
    }
    if (scene.laser.empty())
        JMW_LOG_WARN("app-AppContext",
            "[SimScan] 导入 stash 与数据集文件均空（先「数据管理→导入点云」或置 "
            "JMW_SIM_LASER_PLY）——builtin 兜底");
    if (scene.markers.empty()) {
        const auto fb = Scanner::pipeline::SimScene::builtin();
        scene.markers = fb.markers;
    }

    // 标志点包围盒（激光源组装/对齐基准）
    float mnx = scene.markers[0].x, mxx = mnx;
    float mny = scene.markers[0].y, mxy = mny;
    float mnz = scene.markers[0].z, mxz = mnz;
    for (const auto& m : scene.markers) {
        mnx = std::min(mnx, m.x); mxx = std::max(mxx, m.x);
        mny = std::min(mny, m.y); mxy = std::max(mxy, m.y);
        mnz = std::min(mnz, m.z); mxz = std::max(mxz, m.z);
    }

    if (scene.laser.empty()) {
        // builtin 兜底=覆盖标志点包围盒**全程**的大平面（生成于标志点区，无需
        // rebase）。验收口径「扫到哪看到哪」：激光源必须大于视场窗（400mm 深度
        // 处约 373×291mm）——旧 200×200 内置平面一帧全入窗=整片一次性出现
        //（260919 用户口径不符）。2.5mm 网格＋0.25 偏移钉 0.5mm 体素中心、微抖
        // ±0.02（对齐 SimScene::builtin 口径）；z 贴板前 2.25mm
        const float xc = (mnx + mxx) / 2.0f;
        const float halfW = (mxx - mnx) / 2.0f + 60.0f;
        const float yLo = mny - 60.0f, yHi = mxy + 60.0f;
        const float zc = (mnz + mxz) / 2.0f + 2.25f;
        std::mt19937 rng(2609);
        std::uniform_real_distribution<float> jit(-0.02f, 0.02f);
        for (float y = yLo + 1.25f; y < yHi; y += 2.5f)
            for (float x = xc - halfW + 1.25f; x < xc + halfW; x += 2.5f)
                scene.laser.emplace_back(x + jit(rng), y + jit(rng), zc + jit(rng));
        JMW_LOG_INFO("app-AppContext",
            "[SimScan] builtin 激光大平面: {} 点（{:.0f}×{:.0f}mm @({:.0f},{:.0f},{:.0f})）",
            scene.laser.size(), halfW * 2, yHi - yLo, xc, (mny + mxy) / 2.0f, zc);
    } else {
        // 导入点云 rebase：**中位数对齐**（260919 用户口径「同帧点云区域与标志点
        // 区域一致」：bbox 中心受远场离群点牵引——真扫描云含杂点，中心偏到空区
        // →标志点带内云点稀疏、激光线落在远处。中位数＝云主体中心，稳健；形状
        // 不变仅平移，z 贴板前 2.25mm）。单轴缓冲复用控内存
        std::vector<float> axis(scene.laser.size());
        auto medianAxis = [&](int c) {
            for (size_t i = 0; i < scene.laser.size(); ++i) {
                const auto& p = scene.laser[i];
                axis[i] = c == 0 ? p.x : (c == 1 ? p.y : p.z);
            }
            const size_t mid = axis.size() / 2;
            std::nth_element(axis.begin(), axis.begin() + static_cast<long>(mid), axis.end());
            return axis[mid];
        };
        const float lcx = medianAxis(0), lcy = medianAxis(1), lcz = medianAxis(2);
        const float dx = (mnx + mxx) / 2.0f - lcx;
        const float dy = (mny + mxy) / 2.0f - lcy;
        const float dz = (mnz + mxz) / 2.0f + 2.25f - lcz;
        for (auto& p : scene.laser) {
            p.x += dx;
            p.y += dy;
            p.z += dz;
        }
        JMW_LOG_INFO("app-AppContext",
            "[SimScan] 导入激光源中位数 rebase 至标志点区（{:+.1f},{:+.1f},{:+.1f}；{} 点）",
            dx, dy, dz, scene.laser.size());
    }

    // —— 标志点铺云（260919 终版口径：真实场景＝反光贴纸散布**整个工件表面**、
    //    扫描逐片覆盖工件——PLY 标志板布局与扫描云是两个独立场景，无论贴板/贴
    //    柱，区域都被标志板跨度框死（实测 ±120mm 带内仅 ~85 万点，采完即停滞，
    //    30M 云的其余部分永远扫不到）。改为从云上 **FPS 最远点采样 30 个铺展点**
    //    作标志点位置（数量保持 30、散布整个工件表面）：观测窗口沿 y 扫过哪些
    //    标志点、哪片表面逐帧长出来——与真实手持扫描一致。采样域=10 万随机
    //    子集（FPS 30×10 万=300 万次距离评估，后台秒级）
    if (!scene.laser.empty() && scene.laser.size() > 1000) {
        const size_t markerCount = scene.markers.empty() ? 30 : scene.markers.size();
        std::mt19937 rng(2609);
        // 深度护栏：只在工作距带（设备看向 -z，200~800mm）内采样——大跨度云
        // 的远端/背向点不当标志点位置
        std::vector<size_t> pick;
        pick.reserve(scene.laser.size());
        for (size_t i = 0; i < scene.laser.size(); ++i)
            if (scene.laser[i].z < -200.0f && scene.laser[i].z > -800.0f)
                pick.push_back(i);
        if (pick.size() < 1000) {                 // 带内过稀＝不铺（保留 PLY 布局）
            JMW_LOG_WARN("app-AppContext",
                "[SimScan] 工作距带内云点仅 {}——FPS 铺展跳过（保留原标志点布局）",
                pick.size());
        } else {
        // 鲁棒围栏（260919 破案：FPS 最远点采样偏爱离群点——采到 x=+81m 杂点，
        // 标志点包围球 86m→相机取景拉全远→真实场景缩成 1% 像素=「没有显示」。
        // 候选限各轴中位数 ±2500mm 内，主体场景内的远点才参与铺展）
        float pickMed[3] = {0, 0, 0};
        {
            const size_t PS = std::min<size_t>(50000, pick.size());
            std::vector<float> ax(PS);
            for (int c = 0; c < 3; ++c) {
                for (size_t i = 0; i < PS; ++i) {
                    const auto& p = scene.laser[pick[i]];
                    ax[i] = c == 0 ? p.x : (c == 1 ? p.y : p.z);
                }
                const size_t mid = PS / 2;
                std::nth_element(ax.begin(), ax.begin() + static_cast<long>(mid), ax.end());
                pickMed[c] = ax[mid];
            }
        }
        constexpr float kFenceXY = 2500.0f;       // mm（主体场景半径）
        constexpr float kFenceZ = 1500.0f;
        std::vector<size_t> fenced;
        fenced.reserve(pick.size());
        for (size_t idx : pick) {
            const auto& p = scene.laser[idx];
            if (std::abs(p.x - pickMed[0]) > kFenceXY ||
                std::abs(p.y - pickMed[1]) > kFenceXY ||
                std::abs(p.z - pickMed[2]) > kFenceZ)
                continue;
            fenced.push_back(idx);
        }
        if (fenced.size() >= 1000) pick.swap(fenced);
        const size_t S = std::min<size_t>(100000, pick.size());
        for (size_t i = 0; i < S; ++i) {          // 前 S 个洗牌＝随机子集（可复现）
            std::uniform_int_distribution<size_t> take(i, pick.size() - 1);
            std::swap(pick[i], pick[take(rng)]);
        }
        std::vector<float> bestD2(S, std::numeric_limits<float>::max());
        size_t cur = pick[0];                     // 起点＝随机子集首点
        std::vector<cv::Point3f> chosen;
        chosen.reserve(markerCount);
        for (size_t n = 0; n < markerCount; ++n) {
            const cv::Point3f& cp = scene.laser[cur];
            chosen.push_back(cp);
            size_t farIdx = 0;
            float farD2 = -1.0f;
            for (size_t i = 0; i < S; ++i) {
                const cv::Point3f& p = scene.laser[pick[i]];
                const float ddx = p.x - cp.x, ddy = p.y - cp.y, ddz = p.z - cp.z;
                const float d2 = ddx * ddx + ddy * ddy + ddz * ddz;
                if (d2 < bestD2[i]) bestD2[i] = d2;
                if (bestD2[i] > farD2) { farD2 = bestD2[i]; farIdx = i; }
            }
            cur = pick[farIdx];                   // 下一锚＝离已选集最远点
        }
        scene.markers.assign(markerCount, calib::MarkerCloudPoint{});
        for (size_t i = 0; i < markerCount; ++i) {
            auto& m = scene.markers[i];
            m.x = chosen[i].x; m.y = chosen[i].y; m.z = chosen[i].z;
            m.nx = 0.0f; m.ny = 0.0f; m.nz = 1.0f;
            m.whiteRadius = 1.5f;
        }
        // 铺展后包围盒供日志（激光区域随观测窗口走，无需再 rebase——标志点
        // 已在云上）
        float snx = chosen[0].x, sxx = snx, sny = chosen[0].y, sxy = sny,
              snz = chosen[0].z, sxz = snz;
        for (const auto& c : chosen) {
            snx = std::min(snx, c.x); sxx = std::max(sxx, c.x);
            sny = std::min(sny, c.y); sxy = std::max(sxy, c.y);
            snz = std::min(snz, c.z); sxz = std::max(sxz, c.z);
        }
        JMW_LOG_INFO("app-AppContext",
            "[SimScan] 标志点铺云（FPS {} 点散布工件表面）: bbox X[{:.0f},{:.0f}] "
            "Y[{:.0f},{:.0f}] Z[{:.0f},{:.0f}]mm",
            markerCount, snx, sxx, sny, sxy, snz, sxz);
        }
    }

    // 模拟参数（260915 v3 部分观测）：视场窗 H50°/V40°＋深度窗＋纵向扫描行程
    //（视场窗沿 y 从场景底部扫到顶部）——标志点/激光逐帧进入视场，融合云渐进
    // 增长（复刻真实手持扫描「扫到哪看到哪」）；旋转/横移取小值保 sweep 主导
    Scanner::pipeline::SimTrajParams sp;
    // 递增观测调度（260919 用户定版「模拟真实扫描过程」）：帧0 观测 8 个标志点，
    // 每 15 帧一步：窗口前移 1（与上一步重合 ~W-1 个）＋每 2 步扩 1 → 8→9→10…
    // 逐帧增加；重合标志点驱动生产链光流配准逐帧链入全局锚。设备微动
    //（帧间 ~0.2mm << 匹配阈 2mm——旧 sweep 3.4mm/帧致配准逐帧全败，弃用）
    // 设备运动=0（260919 破案：7 路并行 lane 下 prevState 锚可落后当前帧 ~7 帧，
    // 0.25mm/帧 × 7 ≈ 1.75mm 卡在光流匹配阈 2mm 边缘→部分/全败→frame_fuse 兜底
    // 以 matched=0+RMSE130mm 垃圾"成功"→-1 标志点逐帧灌入融合云=乱序元凶。
    // 扫描推进由窗口调度承担，设备静态＋σ=0.05 噪声足够）
    sp.rotDegPerFrame = 0.0;
    sp.transMmPerFrame = 0.0;
    sp.markerNoiseSigmaMm = 0.05;
    sp.jitterSigmaMm = 0.05;
    sp.markerStepFrames = 5;           // 每 5 帧一步（260919：15 帧/步太慢——
                                       // 区域行程 ~4mm/帧，新点仅数百/帧。5 帧/步
                                       // ≈12~18mm/帧表面行程×行密度≈3~4 万新点/帧）
    sp.markerWindowStart = 8;          // 帧0 观测 8 个
    sp.markerGrowEvery = 1;            // 每步 +1（8→9→10…；到 30 后覆盖全云）
    sp.markerAdvancePerStep = 1;       // 与上一步重合 W-1 个
    sp.laserPerFrame = scene.laser.size() > 200000
                           ? 35000           // 导入大点云＝3~4 万点/帧（260919 用户
                                             // 口径；真机 25 线单帧量级同档）
                           : 4000;            // builtin：25 线/帧×~120 点/线（条带观测全量）
    sp.maxFrames = 2700;               // ~4.5min@10fps（260919：600 帧耗尽=点云
                                       // 冻结在 69.7 万点——延长扫描时长）
    sp.fovHalfHDeg = 25.0;             //（递增调度下 FOV 锥不再门控）
    sp.fovHalfVDeg = 20.0;
    sp.depthMinMm = 0.0;               // 深度窗放开（260919：250~800 真机工作距
    sp.depthMaxMm = 0.0;               // 把 30M 云的 ~97% 挡在域外=冻结 872,854
                                       // 的根因；模拟演示口径全域可达）
    sp.sweepY = false;                 // 递增调度取代几何扫掠
    simSource_ = std::make_unique<Scanner::pipeline::SimScanSource>(std::move(scene),
                                                                    std::move(sp));
    JMW_LOG_INFO("app-AppContext",
                 "[SimScan] 中段模拟提取源就绪（每帧观测替换提取结果，配准/融合走生产链）");
}
