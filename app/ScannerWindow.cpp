#include "ScannerWindow.h"
#include "AppContext.h"
#include "IWorkflow.h"
#include "ScanWorkflow.h"
#include "CalibrationWorkflow.h"
//（原 KeyManager emit 宏守卫已删：KeyManager 随协议批1 退役，08 头链无 emit
// 标识符冲突；本 TU 自身 emit 信号走 Qt 宏展开不受影响）
#include "modules/08_DeviceManager/DeviceManager.h"
#include "modules/08_DeviceManager/HardwareMonitor.h"
#include "StateMachine.h"
#include "CommandGate.h"

#include <opencv2/imgproc.hpp>
#include <spdlog/spdlog.h>
#include "jmw_logging.h"
#include <chrono>
#include <QComboBox>
#include <QHBoxLayout>
#include <QLabel>

// ============================================================================
// Mat → QImage 转换
// ============================================================================
static QImage matToQImage(cv::Mat& mat)
{
    if (mat.type() == CV_8UC1) {
        QImage img(mat.cols, mat.rows, QImage::Format_Indexed8);
        img.setColorCount(256);
        for (int i = 0; i < 256; i++)
            img.setColor(i, qRgb(i, i, i));
        uchar* pSrc = mat.data;
        for (int row = 0; row < mat.rows; row++) {
            uchar* pDest = img.scanLine(row);
            memcpy(pDest, pSrc, mat.cols);
            pSrc += mat.step;
        }
        return img;
    } else if (mat.type() == CV_8UC3) {
        QImage img(mat.data, mat.cols, mat.rows, mat.step, QImage::Format_RGB888);
        return img.rgbSwapped();
    }
    return QImage();
}

// ============================================================================
// 构造 / 析构
// ============================================================================
void ScannerWindow::pushFrameToBuffer(const Scanner::hal::StereoFrame& frame)
{
    ++m_frameCount;
    Scanner::data::FrameData fd;
    fd.frameId = frame.frameId;
    fd.timestamp = frame.timestamp;
    fd.leftGray = frame.leftGray;
    fd.rightGray = frame.rightGray;
    fd.lightPhase = frame.lightPhase;   // 261002 标定五态灯序相位随帧透传
    m_frameBuffer->pushFrame(fd);
}

ScannerWindow::ScannerWindow(AppContext* appCtx, QWidget *parent)
    : QMainWindow(parent), m_appCtx(appCtx)
{
    ui.setupUi(this);

    // 从 AppContext 获取已装配的组件（设备经 DeviceManager 门面——A-T17 收口）
    if (m_appCtx) {
        m_frameBuffer = m_appCtx->frameBuffer();
    } else {
        // 无 AppContext 时自建（兼容旧模式；设备门面不可用——设备操作将提示不可用）
        m_frameBuffer = new Scanner::data::FrameBuffer(60);
    }

    // 连接按钮
    connect(ui.pushButton_OpenScannerCamera, &QPushButton::clicked, this, &ScannerWindow::onOpenScannerCamera);
    connect(ui.pushButton_CloseScannerCamera, &QPushButton::clicked, this, &ScannerWindow::onCloseScannerCamera);
    connect(ui.pushButton_Start_Scanner, &QPushButton::clicked, this, &ScannerWindow::onStartScanner);
    connect(ui.pushButton_Stop_Scanner, &QPushButton::clicked, this, &ScannerWindow::onStopScanner);

    // 连接滑块（261002 按键域定稿：拍照频率＝固定值无任何调节入口——频率滑条
    // 移除（历史测试临时件）；freqHz 仅账本存值供 N10 组帧读取，当前固定 60Hz）
    connect(ui.horizontalSlider_Background_Lighting, &QSlider::valueChanged, this, &ScannerWindow::onSliderBackgroundChanged);
    connect(ui.horizontalSlider_Laser_Lighting, &QSlider::valueChanged, this, &ScannerWindow::onSliderLaserChanged);
    connect(ui.horizontalSlider_ExposeTime, &QSlider::valueChanged, this, &ScannerWindow::onSliderExposeChanged);

    // P-5 亮度档滑条收敛（261002 §3.4）：三参滑条退役（.ui 遗件隐藏——UI 不提供
    // 三参单独调节控件，禁绕梯直改）；换一根 20 档预设档滑条＋三参只读行，与
    // 按键左右键/MainWindow 面板同一把梯同一本账（松手提交＝P6 离散）
    ui.horizontalSlider_Background_Lighting->hide();
    ui.label_Lighting_3->hide();                     // 补光灯亮度
    ui.label_Background_Value->hide();
    ui.horizontalSlider_Laser_Lighting->hide();
    ui.label_Lighting->hide();                       // 激光亮度
    ui.label_Laser_Lighting_Value->hide();
    ui.horizontalSlider_ExposeTime->hide();
    ui.label_Lighting_2->hide();                     // 曝光时间
    ui.label_2->hide();                              // MS
    ui.label_ExposeTime_Value->hide();
    {
        auto* row = new QWidget(ui.centralWidget);
        row->setGeometry(80, 855, 320, 26);
        auto* lay = new QHBoxLayout(row);
        lay->setContentsMargins(0, 0, 0, 0);
        lay->setSpacing(6);
        auto* nameLbl = new QLabel(QStringLiteral("亮度档"), row);
        m_ladderSlider = new QSlider(Qt::Horizontal, row);
        m_ladderSlider->setRange(1, 20);
        m_ladderSlider->setValue(
            m_appCtx && m_appCtx->deviceManager()
                ? m_appCtx->deviceManager()->presetLadderIndex()
                : Scanner::device::DeviceManager::kDefaultBrightnessLadder);
        m_ladderLbl = new QLabel(row);
        lay->addWidget(nameLbl);
        lay->addWidget(m_ladderSlider, 1);
        lay->addWidget(m_ladderLbl);
        auto refreshLadderUi = [this]() {
            auto* dm = m_appCtx ? m_appCtx->deviceManager() : nullptr;
            if (!dm) return;
            const int idx = dm->presetLadderIndex();
            const int size = dm->presetLadderSize();
            if (m_ladderSlider) {
                const QSignalBlocker blocker(m_ladderSlider);   // 回显阻断防环路
                m_ladderSlider->setValue(idx);
            }
            if (m_ladderLbl)
                m_ladderLbl->setText(QStringLiteral("%1/%2").arg(idx).arg(size));
        };
        refreshLadderUi();
        connect(m_ladderSlider, &QSlider::sliderReleased, this, [this, refreshLadderUi]() {
            auto* dm = m_appCtx ? m_appCtx->deviceManager() : nullptr;
            if (dm && m_ladderSlider) dm->setBrightnessLadderIndex(m_ladderSlider->value());
            refreshLadderUi();
        });
        m_ladderRO = new QLabel(ui.centralWidget);
        m_ladderRO->setGeometry(80, 880, 320, 18);
        m_ladderRO->setStyleSheet("color:#707070;");
        m_ladderRO->setText(QStringLiteral("三参（随档只读）：见状态回显"));
        // 键控回显行已显示亮度档/三参（MainWindow 7 号卡片）——此窗只读不重复
    }

    // A-T17 修复（运行时钳，.ui 设计量程同步）：滑条范围对齐 ParamStore spec
    // （bg 0-100 默认 10 / laser 0-100 默认 40——灯控量程实测 0-100；
    // exposure 1-5ms 默认 3——260912 用户口径），初值自账本快照同步
    // ——setValue 触发 valueChanged→setParam 同值记账（无副作用）
    if (auto* dm = m_appCtx ? m_appCtx->deviceManager() : nullptr) {
        ui.horizontalSlider_Background_Lighting->setRange(0, 100);
        ui.horizontalSlider_Laser_Lighting->setRange(0, 100);
        ui.horizontalSlider_ExposeTime->setRange(1, 5);
        ui.horizontalSlider_Background_Lighting->setValue(
            static_cast<int>(dm->getParam("bgLight").value));
        ui.horizontalSlider_Laser_Lighting->setValue(
            static_cast<int>(dm->getParam("laserLevel").value));
        ui.horizontalSlider_ExposeTime->setValue(
            static_cast<int>(dm->getParam("exposure").value));
    }

    // FPS 定时器
    m_fpsTimer = new QTimer(this);
    connect(m_fpsTimer, &QTimer::timeout, this, &ScannerWindow::onTimeout);
    m_fpsTimer->start(1000);

    // 显示定时器 — 固定频率从 FrameBuffer 取最新帧显示
    m_consumerTimer = new QTimer(this);
    connect(m_consumerTimer, &QTimer::timeout, this, [this]() {
        if (!m_frameBuffer) return;
        // 取出所有积压帧，只显示最新的一帧
        std::optional<Scanner::data::FrameData> latest;
        while (auto f = m_frameBuffer->popFrame(std::chrono::milliseconds(0))) {
            latest = std::move(f);
        }
        if (!latest || latest->leftGray.empty()) return;
        // 261107 预览只显示亮帧（标记帧 LED 开）：B 模式下标记帧(亮)/激光帧(暗)
        // 交替——按图像均值过滤暗帧（lightPhase 在非标定态恒 -1 不可用）
        {
            const cv::Scalar m = cv::mean(latest->leftGray);
            if (m[0] < 15.0) return;   // 暗帧（激光帧 LED 灭）不进预览
            static int sPreviewCnt = 0;
            if (++sPreviewCnt % 30 == 1)   // 每30帧打一条（防爆日志）
                JMW_LOG_INFO("app", "[预览过滤] 亮帧 mean={:.1f} count={}", m[0], sPreviewCnt);
        }

        cv::Mat leftReduced, rightReduced;
        cv::resize(latest->leftGray, leftReduced, cv::Size(), 0.25, 0.25, cv::INTER_AREA);
        cv::resize(latest->rightGray, rightReduced, cv::Size(), 0.25, 0.25, cv::INTER_AREA);
        emit updateImages(matToQImage(leftReduced), matToQImage(rightReduced));
    });
    m_consumerTimer->start(100);  // 10fps（261107 试验 30/60fps 无改善——亮暗差不是帧率问题）

    // 图像更新信号
    connect(this, &ScannerWindow::updateImages, this, [this](QImage left, QImage right) {
        ui.label_LeftImage->setPixmap(QPixmap::fromImage(left).scaled(
            ui.label_LeftImage->size(), Qt::KeepAspectRatio, Qt::SmoothTransformation));
        ui.label_RightImage->setPixmap(QPixmap::fromImage(right).scaled(
            ui.label_RightImage->size(), Qt::KeepAspectRatio, Qt::SmoothTransformation));
    });

    // 分辨率选择下拉框
    m_resCombo = new QComboBox(this);
    m_resCombo->addItem("2048x1536", QSize(2048, 1536));
    m_resCombo->addItem("1280x1024", QSize(1280, 1024));
    m_resCombo->addItem("1024x768",  QSize(1024, 768));
    m_resCombo->addItem("640x480",   QSize(640, 480));
    m_resCombo->setFixedWidth(150);
    m_resCombo->move(80, 490);
    m_resCombo->show();
    connect(m_resCombo, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, &ScannerWindow::onResolutionChanged);

    // ScanWorkflow 进度回调
    if (m_appCtx && m_appCtx->scanWorkflow()) {
        m_appCtx->scanWorkflow()->setProgressCallback(
            [this](const Scanner::workflow::WorkflowProgress& p) {
                QMetaObject::invokeMethod(this, [this, p]() {
                    ui.textEdit_Info->append(QString("[%1] %2%")
                        .arg(QString::fromStdString(p.stageName))
                        .arg(static_cast<int>(p.progress * 100)));
                });
            });
    }

    ui.textEdit_Info->append("ScannerWindow 已就绪");
}

ScannerWindow::~ScannerWindow()
{
    if (m_consumerTimer) m_consumerTimer->stop();
    if (m_devThread.joinable()) m_devThread.join();   // 窗口销毁前收设备操作线程
    // AppContext 拥有的组件不在此销毁（设备归 DeviceManager 门面——A-T17 收口）
    if (!m_appCtx) {
        delete m_frameBuffer;
    }
}

// ============================================================================
// 设备开/关后台线程支撑
// ============================================================================
bool ScannerWindow::startDeviceOp()
{
    if (m_devBusy) {
        ui.textEdit_Info->append("设备操作进行中，请稍候…");
        return false;
    }
    m_devBusy = true;
    setDeviceButtonsEnabled(false);
    return true;
}

void ScannerWindow::endDeviceOp()
{
    if (m_devThread.joinable()) m_devThread.join();   // 回调到达时 worker 已至尾声，join 即回
    m_devBusy = false;
    setDeviceButtonsEnabled(true);
}

void ScannerWindow::setDeviceButtonsEnabled(bool on)
{
    ui.pushButton_OpenScannerCamera->setEnabled(on);
    ui.pushButton_CloseScannerCamera->setEnabled(on);
    ui.pushButton_Start_Scanner->setEnabled(on);
    ui.pushButton_Stop_Scanner->setEnabled(on);
}

void ScannerWindow::resetPreviewUi(bool stopConsumer)
{
    if (stopConsumer && m_consumerTimer) m_consumerTimer->stop();
    ui.label_LeftImage->setPixmap(QPixmap());
    ui.label_RightImage->setPixmap(QPixmap());
    m_frameCount = m_prevFrameCount = m_currentFps = 0;
    ui.label_FrameRate_Value_Left->setText("0");
    ui.label_FrameRate_Value_Right->setText("0");
}

// ============================================================================
// 设备操作（经 DeviceManager 门面——A-T17 串口旁路收口，相机+下位机统一走 08；
// open/close 后台线程执行——含自动搜口/join 逻辑线程/Galaxy 关闭，同步跑会冻 UI）
// ============================================================================
void ScannerWindow::onOpenScannerCamera()
{
    auto* dm = m_appCtx ? m_appCtx->deviceManager() : nullptr;
    if (!dm) {
        ui.textEdit_Info->append("设备门面不可用（无 AppContext）");
        return;
    }
    if (!startDeviceOp()) return;
    ui.textEdit_Info->append("正在打开设备（相机+下位机）…");
    m_devThread = std::thread([this, dm] {
        // open 一条龙：相机→MCU（自动搜口 N12 T100 探测）→参数→N12 定版→逻辑
        // 线程（幂等：已开直返 ok）
        const auto r = dm->open();
        QMetaObject::invokeMethod(this, [this, r] {
            endDeviceOp();
            ui.textEdit_Info->append(r.success ? "设备已打开（相机+下位机）" :
                QString("打开失败: %1").arg(QString::fromStdString(r.message)));
            if (m_appCtx) {
                m_appCtx->notifySelfCheckItem("camera", r.success);
                m_appCtx->notifySelfCheckItem("serialPort", r.success);
            }
            if (r.success) {
                // 灯态策略：开相机不亮灯——点"开始扫描仪"（N10 按模式组帧=启采）
                // 才亮，停扫描/关相机即灭（N11 H0）；启动自检的闪灯仅检测用
                if (m_consumerTimer && !m_consumerTimer->isActive())
                    m_consumerTimer->start(100);   // 预览定时器复活（关闭时停过）
            }
        });
    });
}

void ScannerWindow::onCloseScannerCamera()
{
    auto* dm = m_appCtx ? m_appCtx->deviceManager() : nullptr;
    if (!dm) return;
    if (!startDeviceOp()) return;
    ui.textEdit_Info->append("正在关闭设备（相机+下位机）…");
    m_devThread = std::thread([this, dm] {
        const auto r = dm->close();
        QMetaObject::invokeMethod(this, [this, r] {
            endDeviceOp();
            ui.textEdit_Info->append(r.success ? "设备已关闭（相机+下位机）" :
                QString("关闭失败: %1").arg(QString::fromStdString(r.message)));
            // 预览/帧率复位（否则残影+旧数字滞留——观感即"没关掉"）
            if (r.success) {
                resetPreviewUi(true);
                // 保留 transition 直连：断连→S1 是状态机矩阵合法边，属设备事件桥非命令通道写口（设计 §9）
                if (m_appCtx && m_appCtx->stateMachine())
                    m_appCtx->stateMachine()->transition(Scanner::EventType::DeviceDisconnected);
                if (m_appCtx) {
                    // close 倒序关相机与串口——两项自检同时复位，重开后重新过自检
                    m_appCtx->notifySelfCheckItem("camera", false);
                    m_appCtx->notifySelfCheckItem("serialPort", false);
                }
            }
        });
    });
}

void ScannerWindow::onStartScanner()
{
    auto* dm = m_appCtx ? m_appCtx->deviceManager() : nullptr;
    if (!dm || !dm->isCameraOpen()) {
        JMW_LOG_WARN("app-ScannerWindow", "[ScannerWindow] 开始扫描被拦: 设备门面空或相机未开（流程不走的打印点）");
        ui.textEdit_Info->append("请先打开相机");
        return;
    }

    // A-T17 串口旁路收口：原 N10/N11 手拼串口命令删除——采集参数经 ParamStore
    // 账本（startCapture 单步 N10 自账本组帧下发+相机开流；滑条改值
    // 经 setParam 记账，采集中变更即全参重发）
    const int expose = ui.horizontalSlider_ExposeTime->value();
    dm->setParam("exposure", expose, Scanner::device::ParamEntry::Source::Ui);
    // 261226 人工定版：帧率 130→125。原因：130 fps 的帧间隔时间不是固定值（1000/130≈7.69 ms，不是整数
    // 毫秒）；125 fps 的间隔固定为 8 ms。账本默认/上限同值（08 makeParamSpecs 同源）；此处重申防旧持久化
    // 账本残留 130/160 回落（前史：261110 定版 130＝相机问题现最大采集帧率；更早 160）
    dm->setParam("freqHz", 125.0, Scanner::device::ParamEntry::Source::Ui);

    // 帧出口接线 + 采集启动（门面 startCapture 内含 N10 启采与相机开流；
    // 帧回调双投递——预览 FrameBuffer ＋ 扫描会话环（02 pushSessionFrame：
    // enrich 出口查表→SlotRing，非扫描期该口自弃）。
    // 帧温＝MCU 末帧温度互斥快照（首路有效取之，否则 25℃ 缺省档）
    dm->startFrameStream([this, dm](const Scanner::hal::StereoFrame& frame) {
        pushFrameToBuffer(frame);                       // ① 预览链
        if (m_appCtx && m_appCtx->scanWorkflow()) {     // ② 扫描链
            // 261109 帧温改用帧自带打点（08 转发时同步记录 tempC/tempTs）；
            // -1=未收到温度帧→25℃ 缺省档（260831 口径不变）
            const double tempC = (frame.tempC >= 0.0) ? frame.tempC : 25.0;
            m_appCtx->scanWorkflow()->pushSessionFrame(frame.leftGray, frame.rightGray,
                                                       tempC, frame.frameId,
                                                       frame.tvKnown, frame.tvLeftSkew,
                                                       dm->captureMode());
        }
    });
    // 261107 模式沿用：菜单/按键切过的会话模式直接开扫（原硬编码面片
    // 会把用户已切模式重置——「点了面片扫描按钮状态又恢复了」根因）；
    // 未切过时 captureMode() 初始值即面片，默认行为不变
    dm->startCapture(dm->captureMode());

    // P5-T15 ①：经统一命令通道点火扫描（门禁 S2→S4/S5；payload=ScanMode 四值
    // 喂状态机 S4/S5 判别——0=标点→S4，1-3=含激光形态→S5（⑨b 暂并入）；handler
    // 无参拿不到，模式经 setScanMode 先设进工作流）。面片扫描默认请求 B 模式
    // （标记点+激光）——02 装配时查激光温度表（mapData）：缺表自动降级 A 并日志
    // 告警（§8-1 生产者缺口）。拒绝＝流程不走的打印点：UI 提示＋JMW_LOG 双出口
    //（gate 内亦有一道）
    if (m_appCtx && m_appCtx->scanWorkflow()) {
        const auto mode = dm->captureMode();   // 261007 沿用会话模式（与 startCapture 同源）
        m_appCtx->scanWorkflow()->setScanMode(mode);
        auto gr = m_appCtx->commandGate()->submit("start_scan",
                                                  static_cast<int64_t>(mode));
        if (!gr.success) {
            JMW_LOG_WARN("app-ScannerWindow", "[ScannerWindow] 扫描启动被拒: {}", gr.message);
            ui.textEdit_Info->append(QString("扫描启动被拒: %1")
                .arg(QString::fromStdString(gr.message)));
        }
    }

    // 启动 HardwareMonitor（周期采集温度/帧率）
    if (m_appCtx && m_appCtx->hwMonitor()) {
        m_appCtx->hwMonitor()->setFrameCounter([this]() {
            return static_cast<int>(m_currentFps);
        });
        // P3 渲染加固：process/drop 计数自 07 流水线侧注入（闭 A-T17 缺口）
        // 口径：processFps=融合消费帧率（02→07 FuseConsumer::consumed 差分）；
        //       drop=输出队列覆盖丢帧累计（HardwareMonitor 透传进 Camera 行 droppedFrames）
        m_appCtx->hwMonitor()->setProcessCounter([this]() -> double {
            return m_procFps.estimate(m_appCtx->scanWorkflow()
                                          ? m_appCtx->scanWorkflow()->processedFrameCount()
                                          : 0);
        });
        m_appCtx->hwMonitor()->setDropCounter([this]() -> double {
            return static_cast<double>(m_appCtx->scanWorkflow()
                                           ? m_appCtx->scanWorkflow()->droppedFrameCount()
                                           : 0);
        });
        m_appCtx->hwMonitor()->start(1000);
    }

    ui.textEdit_Info->append(QString("采集已启动 (曝光 %1 ms)").arg(expose));
}

void ScannerWindow::onStopScanner()
{
    auto* dm = m_appCtx ? m_appCtx->deviceManager() : nullptr;

    // P5-T15 ⑦：工作流收尾经 gate 触发（finish_scan：S4/S5 内合法，handler 点火
    // stop() 合账 → ⑩ onFinished_ 回报 notifyCompleted 切 S2——切态不在 ⑦）。
    // 门禁拒绝且无活跃会话属预期（如未开扫即点停）；但断连已切 S1 等角落路径下
    // 工作流可能仍活——兜底直停保证回收（§3.3 不许悬死）
    if (m_appCtx && m_appCtx->scanWorkflow()) {
        auto gr = m_appCtx->commandGate()->submit("finish_scan");
        const auto ws = m_appCtx->scanWorkflow()->getState();
        if (gr.success) {
            ui.textEdit_Info->append("扫描管线已停止");
        } else if (ws == Scanner::workflow::WorkflowState::Running ||
                   ws == Scanner::workflow::WorkflowState::Paused) {
            m_appCtx->scanWorkflow()->stop();
            ui.textEdit_Info->append("扫描管线已停止（兜底直停——门禁已拒绝）");
        } else {
            // 未开扫即点停：此前零反馈——观感即"按钮没作用"
            ui.textEdit_Info->append(QString("扫描未在运行（%1）")
                .arg(QString::fromStdString(gr.message)));
        }
    }

    // 硬件停采（②③⑥ 采集启停语义=S4/S5 子态不经 gate）：监视器直停；
    // 下位机 N11 H0 + 相机停流一律经门面（原串口手拼+相机直调段收口）
    if (m_appCtx && m_appCtx->hwMonitor()) {
        m_appCtx->hwMonitor()->stop();
    }
    if (dm) {
        dm->stopCapture();
        ui.textEdit_Info->append("采集已停止");
        resetPreviewUi(false);          // 清残影+帧率清零（相机仍开——预览定时器保留）
    }
}

// ============================================================================
// 标定
// ============================================================================
void ScannerWindow::onCalibrateClicked()
{
    // 标定采集=采集链全编排（N10 启采+开流）——2026-08-21 实施裁定：标定需补光
    // 与触发时序，与扫描同构（不走 enterCalibration 的纯软件落板路径）
    auto* dm = m_appCtx ? m_appCtx->deviceManager() : nullptr;
    if (!m_appCtx || !m_appCtx->calibWorkflow()) {
        ui.textEdit_Info->append("标定工作流不可用");
        return;
    }
    if (!dm || !dm->isCameraOpen()) {
        ui.textEdit_Info->append("请先打开相机");
        return;
    }

    ui.textEdit_Info->append("开始标定流程...");
    ui.textEdit_Info->append(
        QStringLiteral("采集灯序：补光→左斜→右斜→精细→深孔（每态1帧循环，帧带相位标记）"));
    auto* calib = m_appCtx->calibWorkflow();
    calib->setProgressCallback([this](const Scanner::workflow::WorkflowProgress& p) {
        QMetaObject::invokeMethod(this, [this, p]() {
            ui.textEdit_Info->append(QString("[标定] %1 (%2%)")
                .arg(QString::fromStdString(p.stageName))
                .arg(static_cast<int>(p.progress * 100)));
        });
    });

    // 启动采集供标定使用（经门面：帧出口接线 + 五态灯序启采 + 开流）——
    // 261002 用户口径：标定采集时序＝补光无激光→左斜→右斜→精细→深孔，
    // 全自动循环（一种状态拍一帧即换下一状态；H 自动钳 ≤20Hz 防帧-灯型错位，
    // 替代原固定面片灯型；帧逐帧带 lightPhase 相位标记，消费方按灯型分派）
    if (!dm->isCapturing()) {
        dm->startFrameStream([this](const Scanner::hal::StereoFrame& frame) {
            pushFrameToBuffer(frame);
        });
        dm->startCalibLightCycle();
    }

    // P5-T14：经统一命令通道点火（门禁 S2→S3）——initialize+start 移入 gate
    // handler（毫秒级点火，B 批算在专属线程）；拒绝时 gate 已发 CommandRejected
    // 事件，UI 统一反馈后续接（此处仅沿用信息面板轻提示）
    auto r = m_appCtx->commandGate()->submit("start_calibration");
    if (!r.success)
        ui.textEdit_Info->append(QString("标定启动被拒: %1")
            .arg(QString::fromStdString(r.message)));
}

// ============================================================================
// 滑块（A-T17 修复：bg/laser/exposure 滑条接 ParamStore 账本；
// 采集中变更经 Dispatch 全参重发 N10，空闲记账 enterScan/startCapture 组链下发。
// 261002 频率滑条移除：freqHz 固定值 60Hz 无调节入口，仅 N10 组帧读取）
// ============================================================================
void ScannerWindow::onSliderBackgroundChanged(int v)
{
    ui.label_Background_Value->setText(QString::number(v));
    if (auto* dm = m_appCtx ? m_appCtx->deviceManager() : nullptr)
        dm->setParam("bgLight", static_cast<double>(v),
                     Scanner::device::ParamEntry::Source::Ui);
}

void ScannerWindow::onSliderLaserChanged(int v)
{
    ui.label_Laser_Lighting_Value->setText(QString::number(v));
    if (auto* dm = m_appCtx ? m_appCtx->deviceManager() : nullptr)
        dm->setParam("laserLevel", static_cast<double>(v),
                     Scanner::device::ParamEntry::Source::Ui);
}

void ScannerWindow::onSliderExposeChanged(int v)
{
    ui.label_ExposeTime_Value->setText(QString::number(v));
    // A-T17：曝光经参数账本（setParam=相机直设+记账——08 ParamStore 唯一真相源；
    // 相机未开时纯记账，开门面后账本值生效）
    auto* dm = m_appCtx ? m_appCtx->deviceManager() : nullptr;
    if (dm) {
        dm->setParam("exposure", static_cast<double>(v),
                     Scanner::device::ParamEntry::Source::Ui);
        if (dm->isCameraOpen())
            ui.textEdit_Info->append(QString("曝光设置: %1 ms").arg(v));
    }
}

void ScannerWindow::onResolutionChanged(int index)
{
    QSize res = m_resCombo->itemData(index).toSize();

    auto* dm = m_appCtx ? m_appCtx->deviceManager() : nullptr;
    if (dm) {
        // 真正下发后台：DeviceManager 记账＋未采集中立即 setResolution／采集中重开生效
        const Scanner::Result r = dm->setCameraResolution(res.width(), res.height());
        ui.textEdit_Info->append(r.success
            ? QString("分辨率已下发后台: %1x%2（未采集中立即生效/采集中重开相机生效）")
                  .arg(res.width()).arg(res.height())
            : QString("分辨率下发失败: %1").arg(QString::fromStdString(r.message)));
    } else {
        ui.textEdit_Info->append(QString("分辨率预设（后台未就绪）: %1x%2")
            .arg(res.width()).arg(res.height()));
    }
}

// ============================================================================
// FPS 定时器
// ============================================================================
// —— P3 渲染加固：处理帧率估算（首次调用立基线返 0；此后 Δcount/Δt）——
double ScannerWindow::ProcFpsEstimator::estimate(uint64_t count) {
    const int64_t now = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now().time_since_epoch())
                            .count();
    std::lock_guard<std::mutex> lock(mtx);
    if (lastMs == 0) {                       // 首调：立基线不报率
        lastCount = count;
        lastMs = now;
        return 0.0;
    }
    const double dt = static_cast<double>(now - lastMs) / 1000.0;
    if (dt <= 0.0) return 0.0;
    const double fps = static_cast<double>(count - lastCount) / dt;
    lastCount = count;
    lastMs = now;
    return fps < 0.0 ? 0.0 : fps;
}

void ScannerWindow::onTimeout()
{
    uint64_t fps = m_frameCount - m_prevFrameCount;
    m_prevFrameCount = m_frameCount;
    m_currentFps = fps;
    ui.label_FrameRate_Value_Left->setText(QString::number(fps));
    ui.label_FrameRate_Value_Right->setText(QString::number(fps));
}
