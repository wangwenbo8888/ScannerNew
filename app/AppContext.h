#pragma once
// ============================================================================
// AppContext.h — 应用层装配点
//
// 创建并拥有所有框架对象（Data/Service/HAL/Infra/Workflow），
// 通过 WorkflowContext 统一注入给 UI 和 Workflow。
// 运行期由 app/main 装配，生命周期 = 整个应用。
// ============================================================================

#include "base/types.h"
#include "base/EventBus.h"   // EventBus::SubscriberId（故障桥订阅句柄）
// 261123 客户端标定（ClientPoseResult 值类型——setClientCalibPoseCallback 签名用）
#include <calibration/client/client_calib_adapter.h>
#include <calibration/client/client_capture_session.h>   // 261128 客户端标定采集会话（09）
// 261129 摄影测量（PhotogramResult 值类型——setPhotogramFinishedCallback 签名用）
#include "photogram_types.h"
// 261205 全黑帧提示判定（DarkFrameMonitor 成员；纯逻辑无 Qt）
#include "ScanHints.h"
#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <QObject>

#include <opencv2/core.hpp>   // cv::Point3f（导入点云 stash）

class SceneFeedAdapter;   // P2 渲染加固：ISceneFeed 实现（app 装配持有）

namespace Scanner::hal    { struct StereoFrame; }   // 调试帧分路签名（IScannerCamera.h 定义）

namespace Scanner::data    { class FrameBuffer; class PointCloudBuffer; class DeviceStateCache; class CalibrationRepository; }
namespace Scanner::calibration { struct ClientCalibComputeResult; }   // 客户端标定计算结果（09）
namespace Scanner::service { class StateMachine; class ParameterManager; class FaultHandler; class CommandGate; class PerfMonitor; }
namespace Scanner::infra   { class EventBus; }
namespace Scanner::device  { class DeviceManager; class HardwareMonitor; class SelfCheckCollector; }
namespace Scanner::workflow{ class WorkflowContext; class ScanWorkflow; class CalibrationWorkflow; class PostProcessWorkflow; }
namespace Scanner::pipeline{ class SimScanSource; class PhotogrammetryAdapter; }  // 中段模拟提取源（UI 开关组装）＋摄影测量后台重建（261129 Task 10）

class AppContext : public QObject {
    Q_OBJECT
public:
    AppContext();
    ~AppContext();

    // 初始化所有组件
    void initialize();
    void shutdown();

    // 自检清单（S1→S2 唯一出口经 system_ready，设计 §2.4）
    void notifySelfCheckItem(const std::string& item, bool ok);   // 自检项打勾/打叉（"camera"/"serialPort"/"license"/"bgLight"/"laser"/"mcuLink"）
    bool selfCheckAllPassed() const;
    // UI 状态栏拉取：自检结果摘要（"✓通讯 ✗补光 …" 风格由 UI 定；此处给原始项表）
    std::vector<std::pair<std::string, bool>> selfCheckSnapshot() const;
    bool selfCheckDone() const;                                    // 序列是否跑完（全部项已上报）
    // —— 授权（过渡：验证码顶位 license 自检项——design.md §二；真狗到货换实检）——
    bool licensePassed() const;                       // 自检 license 项快照（守卫用）
    void submitLicenseCode(const std::string& code);  // 启动/重试入口：校验＋上报自检项
    // 设备启动后台化（main 在 window.show() 后调）：设备 open（相机枚举+自动搜口
    // ~5s）+ 启动自检序列移后台线程——主窗口秒开不再白屏等设备
    void startDevicesAsync();

    // Data 层
    Scanner::data::FrameBuffer*      frameBuffer()     { return frameBuffer_.get(); }
    Scanner::data::PointCloudBuffer* pointCloudBuffer(){ return pointCloudBuffer_.get(); }
    Scanner::data::DeviceStateCache* deviceStateCache(){ return deviceStateCache_.get(); }
    Scanner::data::CalibrationRepository* calibRepo()      { return calibRepo_.get(); }

    // Service 层
    Scanner::service::StateMachine*    stateMachine()    { return stateMachine_.get(); }
    Scanner::service::ParameterManager*paramManager()    { return paramManager_.get(); }
    Scanner::service::FaultHandler*    faultHandler()    { return faultHandler_.get(); }
    Scanner::service::CommandGate*     commandGate()     { return commandGate_.get(); }
    Scanner::service::PerfMonitor*     perfMonitor()     { return perfMonitor_.get(); }

    // HAL 层（A-T17 三行收拢：相机+MCU 收进 DeviceManager 门面；HardwareMonitor
    // 为巡检件独立保留——门面不管它）
    Scanner::device::DeviceManager*    deviceManager() { return deviceManager_.get(); }
    Scanner::device::HardwareMonitor*  hwMonitor()     { return hwMonitor_.get(); }

    // —— 相机装机口径（config/camera.json 启动读取；缺文件用内置默认）——
    /// 预览节流帧率（MainWindow 相机预览监视弹窗消费节流用）
    int cameraPreviewFps() const { return cameraPreviewFps_; }
    /// 实测接收帧率（08 DeviceManager 测量，AppContext 转发——主界面帧率卡）
    int cameraMeasuredFps() const;

    // Infra
    Scanner::infra::EventBus* eventBus() { return eventBus_.get(); }

    // 渲染推送（P2 渲染加固；MainWindow 连其信号到 OSGWidget）
    SceneFeedAdapter* sceneFeed() { return sceneFeed_.get(); }

    // —— 扫描会话点火（统一入口：工具栏标点/面片扫描＋ScannerWindow 共用）——
    /// 就绪检查→帧流双投递注册（预览＋会话环）→startCapture→命令通道 start_scan(模式)。
    /// 拒绝原因随 Result 返回（日志同步由 gate/门面各"不走打印点"落）
    Scanner::Result startScanSession(Scanner::ScanMode mode);
    Scanner::Result armScanSession(Scanner::ScanMode mode);   // 260927 就绪流程：会话/
                                                              // 帧流/模式备好但不启采——
                                                              // 设备 M 键才正式开扫
    /// 261002 用户标定五态循环采集布防：帧流接线（预览＋调试分路，不走扫描会话
    /// 环）＋标定布防——设备 M 键开拍五态灯序循环，再按 M 停
    Scanner::Result armCalibCapture();
    /// finish_scan 点火（工作流合账）＋采集停止（08 stopCapture）
    Scanner::Result stopScanSession();
    /// 261004 矩阵规则 8·⑤重置 discard 链：停采＋撕会话「不落库」（跳终局遍）
    /// ＋点云仓库全清（会话云＋标志点）回 S2——UI 三次确认后调用
    Scanner::Result discardScanSession();
    /// ⑤ S2 分支：无会话清残留工作集（点云仓库全清）
    Scanner::Result clearResidualWorkingSet();
    /// ⑤ 重置联动：清 artifacts 会话产物（markers_gba/位姿/元信息/终版 PLY/
    /// obs 检查点——防下次 arm 经 L4 读侧装回旧 seed/软先验；261004）
    void clearScanArtifacts();
    /// 扫描会话是否活跃（Running/Paused——按钮启停切换判据）
    bool isScanSessionActive() const;

    // —— 后处理会话点火（P1-1：04/07-E；文件菜单「后处理导出 STL」入口）——
    /// 设输出路径/跳段位（默认 0＝五阶段全跑）后经命令通道 start_postprocess
    /// 点火（S2→S6，07 阻塞批算在线程池）。同步失败返回 Result；异步成败经
    /// onFinished 合账切回 S2。阶段 0 法线真算，网格四族 09 待建→当前出法线化点云。
    Scanner::Result startPostProcessSession(const std::string& outputPath,
                                            uint32_t skipStages = 0);

    // —— 261128 客户端标定会话 v2（沙盒验证链同步主仓）：09 ClientCalibAdapter 装载
    //    板/站位/内参 → 09 ClientCaptureSession（门控→3/5 滑窗截获→帧组后台落盘＋
    //    manifest）→ 08 帧流（预览＋会话喂帧）→ 08 标定灯序（两帧制自动循环）——
    /// UI 线程轮询的状态快照（线程安全；logs 取走即清）
    struct ClientCalibSnapshot {
        bool running = false;             // 会话进行中
        bool done = false;                // 全部站位采集完成
        int station = 0;                  // 当前站（1 起；完成时＝总站数）
        int total = 0;                    // 总站数
        int captured = 0;                 // 已落账站数（帧组已移交后台落盘）
        bool gateOk = false;              // 最近一帧门控是否识别成功
        double distMm = 0.0;              // 实测距离（左相机到板心）
        double dDistMm = 0.0, dYawDeg = 0.0, dPitchDeg = 0.0;
        bool inTol = false;               // 单判据达标（±8°/±15mm）
        std::string distHint, yawHint, pitchHint;   // 中文动作引导
        double targetZ = 0.0, targetTilt = 0.0, targetAz = 0.0;   // 当前站目标（距离/倾斜/方位）
        // 实时画面（UI 线程取走即用；Mat 为 08 帧回调 clone 出的独占副本——引用计数共享）
        cv::Mat markerFrame;                       // 最近标记帧（左相机；空＝尚无）
        std::vector<cv::Point2f> dotCenters;       // 该帧编号成功的点（像素坐标）
        std::vector<int> dotAnchorIdx;             // 锚点下标（-1＝网格小点）
        std::vector<int> dotCol, dotRow;           // 该帧编号成功的点的网格位（-1＝网格外锚；右半棋盘标绿用）
        std::vector<std::string> logs;    // 自上次取走后的新日志行
        std::string outDir;               // 会话输出目录（capture.json＋station_XX/）
        uint64_t frames = 0;              // 帧流计数（判帧流是否已停）
    };
    /// 启动客户端标定会话：装载 config/client_{board,stations,intrinsics}.json → 建采集
    /// 会话（输出 calib_sessions/capture_<时间戳>）→ 挂帧流（预览＋会话喂帧）→ 灯序
    /// 自动循环（两帧制）。失败返回原因（配置缺失/设备未就绪/未授权）
    Scanner::Result startClientCalibration();
    /// 停止客户端标定会话（停喂帧＋灯灭停采；已采帧组落盘保留，后台写完为止）
    Scanner::Result stopClientCalibration();
    /// 会话是否正在进行（正在向采集会话喂帧）
    bool clientCalibRunning() const { return clientCalibFeeding_.load(); }
    /// UI 线程读的状态快照（事件驱动刷新：setClientCalibNotifyCallback；logs 取走即清）
    ClientCalibSnapshot clientCalibSnapshot();
    /// 最近一次启动成功的客户端标定会话所用板定义（config/client_board.json 装载结果；
    /// UI 按真实板画棋盘用——UI 线程读，start 写）
    const scal::BoardSpec& clientCalibBoardSpec() const { return clientCalibBoard_; }

    // —— 261128 客户端标定计算流程：采完 25 站 → 自动标定（工作线程）→ 精度结果 →
    //    客户确认保存 → 厂家格式全套更新 config/（旧档先备份）——
    /// 计算进度回调（工作线程触发；UI 侧须 queued 切回 UI 线程）
    void setClientCalibProgressCallback(
        std::function<void(const std::string& stage, double fraction, const std::string& detail)> cb);
    /// 计算完成回调（工作线程触发；结果经 clientCalibComputeResult() 取）
    void setClientCalibDoneCallback(std::function<void()> cb);
    /// 【261202】客户端标定快照变更通知（事件驱动 UI，替代 250ms 轮询）：门控读数/标记帧/
    /// 站进度/完成/停止写入快照后立即在帧回调线程触发（持 clientCalibMtx_ 内调用——回调须
    /// 轻量：只做 queued 投递 UI 线程，不得再取本锁、不得直接碰控件）。
    /// 传 nullptr 注销：注销与在途调用互斥（注销返回后回调不再被调用）——window 先于
    /// appCtx 析构（main.cpp 声明顺序），UI 析构须先注销。回调期间快照已写完，读到即最新
    void setClientCalibNotifyCallback(std::function<void()> cb);
    /// 【261205】扫描期提示通知（如「画面全黑——请检查亮度档」）：相机帧回调线程在
    /// 帧流里判定（ScanHints.h）后持 scanHintMtx_ 内触发——回调须轻量：只做 queued
    /// 投递 UI 线程，不得再取本锁、不得直接碰控件。传 nullptr 注销：注销与在途调用
    /// 互斥（注销返回后回调不再被调用）；UI 析构须先注销（同 setClientCalibNotifyCallback）
    void setScanHintCallback(std::function<void(const std::string&)> cb);
    /// 采完全部站位后启动计算（相机链＋激光链＋温表；产物落会话目录）。
    /// 失败返回原因（无会话/未采完/计算进行中/采集仍在进行）
    Scanner::Result startClientCalibCompute();
    bool clientCalibComputing() const { return clientCalibComputeRunning_.load(); }
    /// 最近一次计算结果快照（计算完成后有效；线程安全拷贝）
    bool clientCalibComputeResult(Scanner::calibration::ClientCalibComputeResult& out) const;
    /// 确认保存：厂家格式全套写入 config/——新档先落临时目录经独立仓库装载校验，
    /// 旧档备份到 config/calib_backup_<时间戳>/，逐文件原子替换，再重载标定仓库
    ///（下一次扫描会话即用新参数）。仅计算成功且产物齐备时允许；backupDir 回传备份目录
    Scanner::Result applyClientCalibration(std::string* backupDir = nullptr);

    // —— 就绪态（05 D2/D8，实施计划 P3）——
    /// 停止采集但**保活会话**：设备侧灭灯停采（stopCapture），管线 pause——
    /// 融合累积器/obs 账本/渲染推送链全保留（编辑会话数据源）。三出口：
    /// resumeScanSession 续采 / pause 态进编辑（P4） / stopScanSession 完成
    /// 扫描（合账落库＋销毁）。
    Scanner::Result pauseScanSession();
    /// 续采（就绪态出口①）：管线 resume＋按当前模式重启采集（灯组）
    Scanner::Result resumeScanSession();
    /// 是否处于就绪态（Paused）
    bool isScanSessionPaused() const;
    /// 编辑会话门禁（app 级——10 状态机就绪态扩展另行；现查就绪＋标志点云
    /// 非空，激光云非空检查待 P4 接 ILaserFuse 出口后补）
    bool canEnterEditSession() const;
    /// 会话终止/装配失败回调（**后台线程调用**——UI 侧自行切线程；可空）。
    /// ok=false＝后台装配失败（gate 已回滚待机，UI 需复原扫描按钮态）
    void setScanSessionEndedHandler(std::function<void(bool ok)> h) {
        scanSessionEndedHandler_ = std::move(h);
    }

    // 调试帧分路（相机预览监视弹窗用）：扫描会话帧回调里同步调用（相机 SDK
    // 线程——订阅方自行切线程；节流自理）。可空=无订阅
    void setDebugFrameTap(std::function<void(const Scanner::hal::StereoFrame&)> tap) {
        std::lock_guard<std::mutex> lock(debugTapMtx_);
        debugFrameTap_ = std::move(tap);
    }

    // —— 中段模拟提取（调试件；主界面「模拟数据」开关控制）——
    /// 开关置位（扫描启动时读取）：true=下个扫描会话每帧标志点/激光提取结果
    /// 由 SimScanSource 模拟观测替换（真机前端照常采集），配准/融合/体素/渲染
    /// 全走生产代码；false=纯真机链
        /// 终局遍进度出口（260920：finish 后台 GBA——percent/阶段文案；回调在后台
    /// 线程，订阅方自行切 UI 线程；空=无通知）
    void setFinalBAProgress(std::function<void(int, const std::string&)> cb) {
        finalBAProgress_ = std::move(cb);
    }
    /// 261017 后处理完成回调（04 postThread_ 尾调——后台线程，UI 侧须自行切主线程）：
    /// ok=STL 三角化成败，stlPath=输出路径——工程树「三角面 001」计数刷新用
    void setPostProcessFinished(
        std::function<void(bool ok, const std::string& stlPath)> cb) {
        postProcessFinished_ = std::move(cb);
    }
    /// 261206 续采成功出口（工作流已恢复；07 在 M 启采时把此前的删除定案）：MainWindow
    /// 挂钩——deletionsSealed＝是否做了删除定案（有待定案的删除且已从融合算子移除）；
    /// 为真才把定案过的删除从三维视图撤销历史出账，为假必须留着（关闭会话时仍按原口径
    /// 排除，否则被删的点会回来）。回调在调用 resume 的线程上执行（M 键路径＝事件总线
    /// 线程；界面「续采」路径＝调用方线程）——订阅方自行 queued
    void setOnScanResumed(std::function<void(bool deletionsSealed)> cb) {
        onScanResumed_ = std::move(cb);
    }
void setSimExtract(bool on) { simExtract_.store(on, std::memory_order_relaxed); }
    bool simExtract() const { return simExtract_.load(std::memory_order_relaxed); }
    // —— 抽检转储（五链中间结果抽检转储，07 probe 挂钩）——
    /// 开关置位（live 态）：内存态更新＋原子回写 config/fc_dump.json 的
    /// probe.enabled（07 FiveChainAdapter 会话装配同源读取，两端保持一致）。
    /// 会话口径在 arm 时按文件快照（probeSessionActive_）——会话中途拨开关
    /// 不影响进行中的会话，下会话装配生效；采满 probe.maxFrames 自动停采
    /// 保会话（帧回调计数收口，一次性闩锁）
    void setProbeEnabled(bool on);
    bool probeEnabled() const { return probeEnabled_.load(std::memory_order_relaxed); }
    /// 「导入点云」stash：模拟扫描的激光数据源（导入点云菜单写入；sim 启动读取）
    void setLastImportedCloud(std::vector<cv::Point3f> pts) { lastImportedCloud_ = std::move(pts); }
    const std::vector<cv::Point3f>& lastImportedCloud() const { return lastImportedCloud_; }

    // Workflow
    Scanner::workflow::WorkflowContext*     workflowCtx()    { return wfCtx_.get(); }
    Scanner::workflow::ScanWorkflow*        scanWorkflow()   { return scanWf_.get(); }
    Scanner::workflow::CalibrationWorkflow* calibWorkflow()  { return calibWf_.get(); }
    Scanner::workflow::PostProcessWorkflow* postWorkflow()   { return postWf_.get(); }

    // —— 261129 摄影测量后台重建（Task 10；对象在此创建＝组合根；适配器自持
    // 后台线程，析构 stop=cancel+join）。会话状态跟踪挂扫描会话模式：UI 经
    // photogramRunning() 查询、经 setPhotogramFinishedCallback 收终局（worker
    // 线程调用——UI 侧须 queued；AppContext 负责合账日志后转发）——
    Scanner::pipeline::PhotogrammetryAdapter* photogramAdapter() { return photogram_.get(); }
    bool photogramRunning() const;
    void setPhotogramFinishedCallback(
        std::function<void(bool ok, const calib::PhotogramResult& r)> cb);

private:
    // Data
    std::unique_ptr<Scanner::data::FrameBuffer>       frameBuffer_;
    std::unique_ptr<Scanner::data::PointCloudBuffer>  pointCloudBuffer_;
    std::unique_ptr<Scanner::data::DeviceStateCache>  deviceStateCache_;
    std::unique_ptr<Scanner::data::CalibrationRepository> calibRepo_;

    // Service（commandGate_/perfMonitor_ 声明于 faultHandler_/stateMachine_ 之后：
    // 析构逆序 → gate/perf 先亡——两者持 SM/FH 裸指针）
    std::unique_ptr<Scanner::service::StateMachine>    stateMachine_;
    std::unique_ptr<Scanner::service::ParameterManager> paramManager_;
    std::unique_ptr<Scanner::service::FaultHandler>     faultHandler_;
    std::unique_ptr<Scanner::service::CommandGate>      commandGate_;
    std::unique_ptr<Scanner::service::PerfMonitor>      perfMonitor_;
    int monitorSourceId_ = 0;

    // Infra
    std::unique_ptr<Scanner::infra::EventBus> eventBus_;

    // 渲染推送（P2；声明于 eventBus_ 后——逆序析构先于总线亡）
    std::unique_ptr<SceneFeedAdapter> sceneFeed_;

    // HAL（deviceManager_ 声明于 selfCheckCollector_/hwMonitor_ 之前：析构逆序
    // → 巡检件先亡——hwMonitor 经裸指针/回调触达门面与自检采集器）
    std::unique_ptr<Scanner::device::DeviceManager>      deviceManager_;
    std::unique_ptr<Scanner::device::SelfCheckCollector> selfCheckCollector_;
    std::unique_ptr<Scanner::device::HardwareMonitor>    hwMonitor_;

    // Workflow
    std::unique_ptr<Scanner::workflow::WorkflowContext>     wfCtx_;
    std::unique_ptr<Scanner::workflow::ScanWorkflow>        scanWf_;
    Scanner::ScanMode lastScanMode_ = Scanner::ScanMode::MarkerOnly;   // 续采重启灯组用（pause 保活后模式不变）
    int cameraPreviewFps_ = 10;        // 相机装机口径（config/camera.json；缺省 10fps）
    std::unique_ptr<Scanner::workflow::CalibrationWorkflow> calibWf_;
    std::unique_ptr<Scanner::workflow::PostProcessWorkflow> postWf_;

    // —— 261129 摄影测量后台重建（组合根创建；声明于 eventBus_/sceneFeed_ 后＝
    // 逆序析构先亡——适配器 configure 只接线不拥有总线）——
    std::unique_ptr<Scanner::pipeline::PhotogrammetryAdapter> photogram_;
    std::function<void(bool, const calib::PhotogramResult&)> photogramFinishedCb_;  // photogramMtx_ 保护
    mutable std::mutex photogramMtx_;

    // —— 261128 客户端标定会话（对象在此创建＝组合根；帧回调线程串行喂帧；UI 事件驱动读快照
    //    ——261202 起 QTimer 1s 看门狗兜底判帧流停）——
    // 生命周期：start 建；stop 只停喂帧＋停采（会话对象保留到下次 start 或 closeAll——
    // 在途帧回调经 clientCalibFeeding_ 旗标短路，不碰已释放对象）
    std::unique_ptr<Scanner::calibration::ClientCaptureSession> clientSession_;
    std::atomic<bool> clientCalibFeeding_{false};     // 帧回调是否向会话喂帧（stop 首先清零）
    std::atomic<uint64_t> clientCalibFrameTick_{0};   // 帧流计数（UI 判帧流是否已停）
    mutable std::mutex clientCalibMtx_;               // 快照互斥（帧回调线程写 / UI 线程读）
    ClientCalibSnapshot clientCalibSnap_;             // 门控读数/进度累积
    std::vector<std::string> clientCalibLogQueue_;    // 会话日志行（UI 取走即清）
    scal::BoardSpec clientCalibBoard_;                // 最近一次启动成功时装载的板定义（UI 画棋盘用）
    // —— 261128 客户端标定计算（工作线程；对象在此创建＝组合根）——
    // 生命周期：start 建线程；shutdown 先 join 再释放会话（线程内用到会话对象）；
    // startClientCalibration 在计算进行时拒绝（会话对象不得在线程使用期间被重建）
    std::thread clientCalibComputeThread_;
    std::atomic<bool> clientCalibComputeRunning_{false};
    std::function<void(const std::string&, double, const std::string&)> clientCalibProgressCb_;   // clientCalibMtx_ 保护
    std::function<void()> clientCalibDoneCb_;                                                // clientCalibMtx_ 保护
    std::function<void()> clientCalibNotifyCb_;                                              // 261202 快照变更通知；clientCalibMtx_ 保护
    std::shared_ptr<Scanner::calibration::ClientCalibComputeResult> clientCalibResult_;         // clientCalibMtx_ 保护
    // 261202 快照写后、解锁前调用（调用方须持 clientCalibMtx_——与注销互斥，保证注销返回后无在途调用）
    void notifyClientCalibLocked() { if (clientCalibNotifyCb_) clientCalibNotifyCb_(); }

    // —— 261205 扫描期全黑帧提示（ScanHints.h）：darkMon_ 只在相机帧回调线程读写
    //    （armScanSession 注册的帧流回调，单线程到达）；回调替换/调用经 scanHintMtx_ 互斥 ——
    DarkFrameMonitor darkMon_;
    std::function<void(const std::string&)> scanHintCb_;   // scanHintMtx_ 保护
    std::mutex scanHintMtx_;
    void notifyScanHint(const std::string& msg);           // 持锁调用（与注销互斥）

    // 自检清单（ScannerWindow 线程回调与查询并发防护）
    struct SelfCheck {
        bool camera{false};        // 相机连接+收帧验证（启动自检/设备事件置位）
        bool serialPort{false};    // 串口连接（自动搜口+open 结果）
        bool mcuLink{false};       // 下位机链路（回环验证口径=serialPort 同源；单列供 UI 展示）
        bool bgLight{false};       // 补光灯（N10 闪灯回环验证）
        bool laser{false};         // 激光器（同上——N10 一帧双灯同验）
        // 加密狗/授权：过渡=固定验证码（main.cpp 启动弹窗 → submitLicenseCode
        // 校验上报；真狗到货换 DongleGuard 实检——design.md §二/§七）。
        // 默认 false＝未验先锁（软门禁）
        bool license{false};
        int  reportedCount{0};     // 已上报项数（=6 时序列完成：camera/serialPort/mcuLink/bgLight/laser/license）
        bool done{false};
    };
    SelfCheck selfCheck_;
    mutable std::mutex selfCheckMtx_;
    std::thread devStartThread_;                // 设备启动后台线程（shutdown 先 join）
    std::atomic<bool> shutdownDone_{false};     // shutdown once 守卫（析构链防重复关）
    std::thread scanStartThread_;               // 扫描装配后台线程（§3.3 handler 毫秒级契约；
    std::atomic<bool> scanStartBusy_{false};    // 【261120】装配在飞标志（线程出口清零）：
                                                //   joinable() 对已结束未 join 的线程恒真——
                                                //   装配失败后复点恒拒「正在启动中」直到
                                                //   停止/重置才收口（261120 真机日志实证），
                                                //   判忙改用本标志，不忙即 join 回收再起新
    std::thread finishThread_;                  // finish background (260920: stop()+GBA final pass, minutes — was blocking UI)
    std::function<void(int, const std::string&)> finalBAProgress_;   // 终局遍进度出口（可空）
    std::function<void(bool, const std::string&)> postProcessFinished_;  // 261017 后处理完成出口（可空）
    std::function<void(bool)> onScanResumed_;     // 261206 续采成功出口（参数＝是否做了删除定案；可空；启动期注入后只读）
                                                //   stop/shutdown 先 join——防与 stop() 竞态）
    std::atomic<uint64_t> scanActGen_{0};       // 扫描会话代（260911）：每次 start_scan
                                                //   尝试/finish_scan 递增——后台装配失败
                                                //   回滚仅在代未变时执行，防过期回滚扑杀
                                                //   用户停启间隙里新点的采集会话
    std::function<void(bool)> scanSessionEndedHandler_;   // 会话终止回调（后台线程调；可空）
    std::function<void(const Scanner::hal::StereoFrame&)> debugFrameTap_;   // 调试帧分路（可空）
    std::atomic<uint64_t> debugTapFrames_{0};    // tap 心跳计数（终审证据——260912）
    std::atomic<uint64_t> debugTapNullCnt_{0};   // tap 空计数（帧在流而监视窗未挂）
    std::mutex debugTapMtx_;

    // —— 中段模拟提取（调试件；UI 开关，默认零影响）——
    void assembleSimSource();                     // 开关置位时会话起步组装模拟源（场景+轨迹）
    std::unique_ptr<Scanner::pipeline::SimScanSource> simSource_;  // 会话期持有（start 建/stop 弃）
    std::atomic<bool> simExtract_{false};         // UI「模拟数据」开关（start_scan 时读取）
    std::vector<cv::Point3f> lastImportedCloud_;  // 「导入点云」stash（导入线程写/sim 启动读）

    // —— 抽检转储（五链中间结果抽检转储；exe 侧：UI 开关＋限量停采）——
    // config/fc_dump.json 的 probe 段与 07 侧同源：装配期（initialize）读初值对齐
    // 按钮态；会话装配（armScanSession）读 enabled/maxFrames 快照进本会话口径；
    // 帧回调按 maxFrames 计数，采满一次性闩锁停采保会话
    std::atomic<bool> probeEnabled_{false};       // 「抽检转储」开关 live 态（置位即时
                                                 // 原子回写文件；下会话装配生效）
    std::atomic<bool> probeSessionActive_{false}; // 会话快照：arm 时按文件闩入、会话终了
                                                 //（finish_scan 收尾）作废——限量停采只认
                                                 // 快照，中途拨开关不影响进行中会话
    std::atomic<long> probeMaxFrames_{1000};      // 抽检采集帧上限（probe.maxFrames，缺省
                                                 // 1000；atomic——arm 写 vs 帧回调读）
    std::atomic<long> probeFrameCount_{0};        // 会话内采集帧计数（arm 时清零，帧回调
                                                 // 累加；==上限即一次性闩锁）

    // —— 08 故障桥（P0-2）：EventBus FaultOccurred(Error+) → S7 安全停机链 ——
    Scanner::infra::SubscriberId faultBridgeSubId_ = 0;
    Scanner::infra::SubscriberId ledSubId_ = 0;      // G8 设备指示灯：StateChanged→N14 S 码
    Scanner::infra::SubscriberId captureStateSubId_ = 0;   // 261002 采集翻转沿：M 停采→工作流暂停（可编辑）
    int cameraContrastL_ = 0;                         // camera.json "contrastLeft"（0=直通；open 后下发）
    int cameraContrastR_ = 0;                         // camera.json "contrastRight"
    // 261006 采集矩阵（camera.json "width"/"height"——实际 ROI 尺寸；0=不设用传感器
    // 缺省。open 成功后下发；注意须与标定参数 meta.imageSize 一致，否则 readyForScan 拦扫描）
    int cameraAcqW_ = 0;
    int cameraAcqH_ = 0;
    // 261003 景深屏蔽区间（camera.json depthOfField 节；AppContext 装配读→
    // WorkflowContext::dofRange() 虚口→02 会话启动注入 07 ScanChains）
    double dofNearMin_ = 150.0, dofNearMax_ = 500.0;
    double dofFarMin_ = 400.0, dofFarMax_ = 700.0;
};
