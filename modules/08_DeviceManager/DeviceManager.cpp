// ============================================================================
// DeviceManager.cpp — 门面 + 逻辑线程实现（契约见 DeviceManager.h / 设计方案 §4）
// ============================================================================

#include "DeviceManager.h"

#include "KeySemantics.h"
#include "MCUDriver.h"

#include <spdlog/spdlog.h>
#include "jmw_logging.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iterator>
#include <utility>

namespace Scanner::device {
namespace {

// 统一时基：system_clock 毫秒（与 MCUDriver 上行帧 ts 同域——Warmup tsMs/tick、
// v2 兜底判据共用）
int64_t nowMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

constexpr int64_t kV2TempFallbackMs = 1200;   // v2 温度断流兜底周期（§2.5）
constexpr int kV2TempQueryCh = 2;             // N15 查询通道（现状单路）
constexpr size_t kPostQueueCap = 64;          // 编队队列容量（满丢新+warn——Critical #1）
constexpr int64_t kCalibStopSettleMs = 80;      // 261129 标定灯序停采：退相位后等最后一拍 N10 落定再发 N11
constexpr int64_t kCalibLightsOffAgainMs = 200;  // 261129 N11 H0 应答后补发一次熄灯帧的延时（幂等）

// Fault 码表归头文件 DevFault（D-T13 §6.2：十类 → 8 码 + 0x081x 开机段）；
// 调用点统一经 code() 取值
constexpr int64_t code(DevFault f) { return static_cast<int64_t>(f); }

std::vector<ParamSpec> makeParamSpecs(double expMinMs) {  // 参数字段定义归 08（红线）
    if (!(expMinMs > 0.0)) expMinMs = 0.5;                // 非法回退（与梯表同源）
    return {
        {"exposure", 3.0, expMinMs, 100.0},        // 曝光 ms（≈档30 中位均分值——boot 后由梯覆写；261004
                                                  // 下限随曝光档值表最小值同步——账本钳制域与
                                                  // 梯表同源防档 1 被钳位）
        {"freqHz", 125.0, 1.0, 125.0},        // N10 H 拍照频率（261226 人工定版 130→125。原因：130 fps 的帧间隔时间
                                              // 不是固定值——1000/130≈7.69 ms，不是整数毫秒；125 fps 的间隔固定为 8 ms。
                                              // 默认即上限；旧持久化账本残留的 130 读入即钳到 125。前史：261110 定版
                                              // 130（相机问题现最大采集帧率）；160 带宽饱和杀全链 261107/261108
                                              // 双实证；协议域原 200）
        {"bgLight", 30.0, 0.0, 100.0},        // N10 B 补光（构造期占位——open 后由亮度梯当前档覆写）
        {"laserLevel", 47.0, 0.0, 100.0},     // N10 L 激光强度（≈档30 中位均分值——boot 后由梯覆写）
    };
}

// N10 生效参数（cpp 本地——不进头防 IMCU.h 类型泄漏）：账本值 ＋ ScanMode 五管
// 掩码映射（261105 固件管语义定版，factory_calib GUI 真机验证通过：T=左斜、
// V=右斜、C=深孔、D=精细、E=备用中竖25线恒关；261002 临时机口径「T=精细/
// V=左斜/C=右斜/D=占位」作废）：标志点 A（MarkerOnly）T0V0C0D0E0＋L=0；
// 面片 B（MarkerPlusLaser）T1 仅左斜（261102 单斜口径延续，换 261105 语义后
// 左斜=T 管——恢复交叉改回 T1V1）；精细 C（FineScan）D 管；深孔 D
// （DeepHoleScan）C 管。
// 调用点均在逻辑线程
constexpr int kMarkerOnlyBg = 10;   // A 模式补光基线（260927 真机回调：B40 过曝——标志点
                                    // 检测只剩 1 点/光流配准 0<3 全败；B10=面片模式同场景
                                    // 36 点实证基线。原 B40「高补光代偿」口径作废，待定表）
hal::CaptureParams effectiveN10(const ParamStore& params, Scanner::ScanMode mode) {
    hal::CaptureParams p;
    p.freqHz = static_cast<int>(params.get("freqHz").value);
    // 标点模式帧率钳制 ≤30Hz（260927 真机实证）：H120×全分辨率≈6Gbps 超 USB3
    // 单控制器上限——扫描中相机链路反复重开（配对日志 L.fid=0 频现/R 检测 12↔6
    // 跳），标志点检测/立体匹配全线恶化。标点扫描静止对板无需高帧率；面片等
    // 激光模式维持账本值（用户 120 口径不变）
    if (mode == Scanner::ScanMode::MarkerOnly && p.freqHz > 30) p.freqHz = 30;
    // 261003 标点模式补光改随梯值（原硬编码 kMarkerOnlyBg=10 换档无效——补光/
    // 激光全被覆盖只剩曝光 1-5ms 变化，用户实测「换挡效果不明显」根因）。
    // 梯＝三参唯一真相源（§3.3.2），标点模式只锁激光管关＋频率钳，B/E 随档走；
    // 档30≈旧基线 B=40（B10 基线随档值表产线对账后定版）
    p.bgLight = static_cast<int>(params.get("bgLight").value);
    p.laserLevel = (mode == Scanner::ScanMode::MarkerOnly)
                       ? 0
                       : static_cast<int>(params.get("laserLevel").value);
    p.laserT = (mode == Scanner::ScanMode::MarkerPlusLaser) ? 1 : 0;   // T=左斜线
    p.laserV = (mode == Scanner::ScanMode::MarkerPlusLaser) ? 1 : 0;   // V=右斜线（交叉）
    p.laserC = (mode == Scanner::ScanMode::DeepHoleScan) ? 1 : 0;      // C=深孔线（独立模式）
    p.laserD = (mode == Scanner::ScanMode::FineScan) ? 1 : 0;          // D=精细线（独立模式）
    p.laserE = 0;   // E=备用中竖25线（261105 第 8 参）——无扫描模式入口，恒关（逐字段覆写铁律）
    return p;
}

// 按键模式光标 → ScanMode（MenuLogic §4.2.3：1 精细/2 深孔/3 普通交叉，默认 3）。
// 260927 完善按键管理：cycleMode（中键双击）与菜单①②确认后经此落地
// lastCaptureMode_——按键切模式真正生效（原缺口：仅菜单记账，采集恒用 app
// 上次传入模式）。切模式在非采集态（M2/菜单键过 gate=!capturing 门禁），
// 落地值于下次 captureToggle 启采时组帧 N10 四管掩码
constexpr Scanner::ScanMode scanModeFromMenuCursor(int modeCursor) {
    return modeCursor == 1 ? Scanner::ScanMode::FineScan
         : modeCursor == 2 ? Scanner::ScanMode::DeepHoleScan
                           : Scanner::ScanMode::MarkerPlusLaser;
}

// 261129 反向映射：界面模式键选中的 ScanMode → 菜单模式游标（标点会话无游标值——
// 标点下切模式本就被隔离；返回 0＝不动）
constexpr int menuCursorFromScanMode(Scanner::ScanMode mode) {
    return mode == Scanner::ScanMode::FineScan ? 1
         : mode == Scanner::ScanMode::DeepHoleScan ? 2
         : mode == Scanner::ScanMode::MarkerPlusLaser ? 3 : 0;
}

// 用户标定五态灯序相位参数（261002 用户口径：补光无激光/左斜/右斜/精细/深孔，
// 自动循环——一种状态拍一帧即换下一状态）。B/L 取账本值，补光态（phase 0）
// 激光亮度压 0（灯全关只留补光）。H 自动钳低：切灯 N10 串口落线（实测 ~5-10ms：
// post 编队＋写队列＋115200 传输 ~3ms）必须先于下一触发脉冲，保证每态恰好一帧、
// 帧-灯型不错位——全自动，无需用户调滑条。钳 50Hz（周期 20ms，≥2 倍落线余量；
// 每秒 10 张补光图/2 轮完整循环）；若实测灯型错位（左斜图落在右斜相位）再回落 30。
// 调用点均在逻辑线程
constexpr int kCalibCycleMaxHz = 50;
hal::CaptureParams calibPhaseParams(const ParamStore& params, int phase,
                                    const DeviceManager::CalibLightProfile& prof) {
    hal::CaptureParams p;
    p.freqHz = std::min(static_cast<int>(params.get("freqHz").value), kCalibCycleMaxHz);
    // 261128 客户端标定采集档：标记相位/激光相位补光分置（激光相位关死——残留补光
    // 使板面泛亮、激光线淹没；沙盒 261123 口径）；档未启用＝账本补光（旧行为）
    p.bgLight = prof.active ? (phase == 0 ? prof.markerFill : prof.laserPhaseFill)
                            : static_cast<int>(params.get("bgLight").value);
    p.laserLevel = (phase == 0) ? 0 : static_cast<int>(params.get("laserLevel").value);
    p.laserT = (phase == 1) ? 1 : 0;   // 左斜（261105 语义：T=左斜）
    p.laserV = (phase == 2) ? 1 : 0;   // 右斜（V=右斜）
    p.laserC = (phase == 4) ? 1 : 0;   // 深孔（C=深孔）
    p.laserD = (phase == 3) ? 1 : 0;   // 精细（D=精细）
    p.laserE = 0;                      // 备用中竖25线不参与标定灯序（261105 增补，恒关）
    return p;
}

} // namespace

// ============================================================================
// 构造 / 析构
// ============================================================================

DeviceManager::DeviceManager(DeviceConfig cfg, GateQuery gate, infra::EventBus* bus,
                             CameraFactory camFactory, SerialWriteOverride serialWrite,
                             ParamIo paramIo,
                             std::vector<double> brightnessExposureMs, std::vector<double> brightnessLaserLevel, std::vector<double> brightnessBgLight)
    : cfg_(std::move(cfg)),
      paramIo_(std::move(paramIo)),
      bus_(bus),
      camFactory_(std::move(camFactory)),
      writeOverride_(std::move(serialWrite)),
      mcu_(std::make_unique<MCUDriver>(writeOverride_)),
      menu_(std::make_unique<MenuLogic>()),
      mode_(std::make_unique<ModeController>(std::move(gate))),
      warmup_(std::make_unique<WarmupSequence>(cfg_.warmup)) {
    // 261004 曝光档值表化（camera.json brightnessLadder.exposureMs 20 元数组）：
    // 梯表整体换＋账本钳制域取表内最小值（非法表回退内置均匀 0.5~5——函数自防）
    ladder_.setSteps(builtinBrightnessLadder20(brightnessExposureMs, brightnessLaserLevel, brightnessBgLight));
    // 初始亮度档取 kDefaultBrightnessLadder（头文件常量）；仅账本无档号时生效——有账本则
    // 「重启保工作档」，见 open 的 bootstrap 段（261205：档位改为设置，主程序扫描预设已撤）
    ladder_.setIndex(kDefaultBrightnessLadder);
    ladderIndexSnap_.store(kDefaultBrightnessLadder, std::memory_order_relaxed);   // 构造期即同步（UI 构建时能读到正确档号）
    double tblMin = 0.5;
    if (brightnessExposureMs.size() == 20)
        tblMin = *std::min_element(brightnessExposureMs.begin(),
                                   brightnessExposureMs.end());
    buildKeyActions();
    auto specs = makeParamSpecs(tblMin);
    for (const auto& s : specs) paramKeys_.push_back(s.key);   // param1 索引线索
    params_ = std::make_unique<ParamStore>(
        std::move(specs),
        [this](const std::string& key, double v, ParamStore::Done done) {
            onParamDispatch(key, v, done);
        });
    params_->onParamChanged = [this](const std::string& key, const ParamEntry& e) {
        // G7 落盘脏账（260927 补缺口）：改账即脏＋记时（bootstrap 装载不算脏），
        // logicTick 拍尾防抖 2s 冲刷、close 兜底
        if (!paramBootLoading_) {
            paramDirty_ = true;
            paramLastChangeMs_ = nowMs();
        }
        // P-6 换档事务聚合（§3.3 换档事务性）：改账值=在途期望档值 → 记段；
        // 三段全到 commit（档号+111 才在此刻落——账/档永不分家）。后值胜出：
        // 新事务覆盖 expect，旧段按值匹配归属新事务（值不同=已被覆盖，不记）
        if (txn_.active) {
            const double expect =
                key == "exposure"   ? txn_.expect.exposureMs
              : key == "laserLevel" ? txn_.expect.laserLevel
              : key == "bgLight"    ? txn_.expect.bgLight : -1e18;
            const uint32_t bit =
                key == "exposure"   ? 1u
              : key == "laserLevel" ? 2u
              : key == "bgLight"    ? 4u : 0u;
            if (bit && std::abs(e.value - expect) < 1e-6) {
                txn_.doneMask |= bit;
                if (txn_.doneMask == 7u) commitLadderTxn();
            }
        }
        int64_t idx = -1;                       // 参数索引=specs 登记序号（Minor #9）
        for (size_t i = 0; i < paramKeys_.size(); ++i)
            if (paramKeys_[i] == key) idx = static_cast<int64_t>(i);
        publishEvent(EventType::UserDefined, 1000 + idx, 0);   // 参数改账事件（261002
        // 错峰定版：参数=1000+idx／菜单族=101-105／菜单变化=110／档位=111-114／
        // 捕获翻转=2000／旧视点缩放=100——各段隔离防撞车）
        JMW_LOG_DEBUG("08-DeviceManager", "[DeviceManager] 参数改账 {}={:.3f} confirmed={}", key, e.value,
                      e.confirmed);
    };
    // P-6 换档事务失败口（§3.3）：下发败段 onReject——事务废＝档号从未移动
    // （天然回弹）＋120 拒因 p2=4；非事务参数照旧只走故障通道语义
    params_->onReject = [this](const std::string& key, double oldValue) {
        const bool txnKey = key == "exposure" || key == "laserLevel" || key == "bgLight";
        if (txn_.active && txnKey) {
            const int target = txn_.targetIdx;
            txn_.active = false;
            publishEvent(EventType::UserDefined, 120, 4);   // 横幅：换档失败已回弹
            JMW_LOG_WARN("08-DeviceManager",
                "[DeviceManager] 换档事务失败：{} 段下发败（目标档 {} 未提交——档号保持 {}）",
                key, target, ladder_.index());
        }
        JMW_LOG_WARN("08-DeviceManager",
            "[DeviceManager] 参数下发失败弹回 {}（账保旧值 {}）", key, oldValue);
    };
    mode_->onChange = [this](DeviceMode oldM, DeviceMode newM) {
        publishEvent(EventType::StateChanged, static_cast<int64_t>(newM),
                     static_cast<int64_t>(oldM));
    };
    mode_->onCapturingChange = [this](bool on) {
        // 261002 暂停编辑门禁：采集翻转沿广播（UserDefined p1=2000，p2=0停/1启
        // ——与参数改账 1000+idx／菜单③④=3,4／视点 1-4,100 错峰不撞车）
        publishEvent(EventType::UserDefined, 2000, on ? 1 : 0);
    };
    warmup_->onStable = [this] {
        auto cb = std::move(warmupDone_);
        if (cb) cb(true);
    };
    warmup_->onTimeout = [this] {
        publishFault(code(DevFault::WarmupTimeout),
                     "预热超时（只报不停加热——停止机制待协议 §8-13）");
        auto cb = std::move(warmupDone_);
        if (cb) cb(false);
    };
}

DeviceManager::~DeviceManager() { close(); }

// ============================================================================
// 编队队列（Critical #1：入队任意线程 / 消费逻辑线程）
// ============================================================================

void DeviceManager::post(std::function<void()> task) {
    if (!task) return;
    std::lock_guard<std::mutex> lock(postMutex_);
    if (postQueue_.size() >= kPostQueueCap) {   // 满丢新（调用方可重试）
        JMW_LOG_WARN("08-DeviceManager", "[DeviceManager] 编队队列满(≥{})丢新", kPostQueueCap);
        return;
    }
    postQueue_.push_back(std::move(task));
}

void DeviceManager::drainPosts() {
    std::deque<std::function<void()>> tasks;
    {
        std::lock_guard<std::mutex> lock(postMutex_);
        tasks.swap(postQueue_);                 // 执行期间新入队归下一拍
    }
    for (auto& t : tasks) t();
}

// ============================================================================
// open 一条龙 / close 倒序
// ============================================================================

Result DeviceManager::open() {
    std::lock_guard<std::mutex> openLock(openMtx_);
    if (opened_) return Result::ok("设备已打开");
    const auto t0 = std::chrono::steady_clock::now();
    auto el = [t0]() { return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count(); };
    // 配置快照（一次性）——串口/协议/门限的运行依据；真机排障第一落脚点
    JMW_LOG_INFO("08-DeviceManager",
        "[DeviceManager] open 配置: 串口={} 波特率={} 协议={} ack超时={}ms "
        "心跳阈={}ms 温度上限={}℃ 乱跳={}℃/s seq警={}",
        cfg_.serialPort, cfg_.baud,
        cfg_.protocol == serial::FrameCodec::Version::V3 ? "v3" : "v2",
        cfg_.ackTimeoutMs, cfg_.heartbeatTimeoutMs, cfg_.tempMaxC,
        cfg_.tempSpikeC, cfg_.seqGapWarn);
    // ① 相机（工厂缺省=不接相机）与 ② MCU 自动搜口并行——两链路无共享资源，
    //    串行白等（相机枚举 ~0.5s + 搜口 ~0.05s → 并行取大者）
    Result camR = Result::ok();
    std::thread camThread;
    if (camFactory_) {
        camThread = std::thread([this, &camR] {
            camera_ = camFactory_();
            const Result r = camera_->open();
            if (!r.success) {
                camera_.reset();
                camR = Result::fail("相机打开失败: " + r.message);
            } else {
                // 曝光保持相机自动（用户口径 2026-08-31：固定值试验 10/5/3ms
                // 均劣于自动——3ms+B30 时 ROI 暴增 137/76 触发 marker_match
                // maxPoints=100 上限异常，pChain 整帧报废）
            }
        });
    }
    // ② MCU（测试 writeOverride 模式=逻辑开，不开真串口不起 rx 线程）
    mcu_->setProtocolVersion(cfg_.protocol);
    mcu_->setAckTimeoutMs(cfg_.ackTimeoutMs);
    const Result rm = mcu_->open(cfg_.serialPort, cfg_.baud);
    JMW_LOG_INFO("08-DeviceManager", "[DeviceManager] open 计时: MCU 链路完成 {}ms（{}）", el(), rm.message);
    if (camThread.joinable()) camThread.join();
    if (!camR.success) {
        publishFault(code(DevFault::CameraOpenFail), camR.message);
        return camR;
    }
    if (rm.success && camera_) camWasOpen_ = true;              // 0x0801 前置锚
    if (!rm.success) {
        if (camera_) {
            camera_->close();
            camera_.reset();
        }
        publishFault(code(DevFault::McuOpenFail), rm.message);
        return Result::fail("MCU 打开失败: " + rm.message);
    }
    JMW_LOG_INFO("08-DeviceManager", "[DeviceManager] open 计时: 相机+MCU 并行段 {}ms", el());
    // ②b 相机 ROI 应用：UI 预设分辨率（setCameraResolution 记账）→ 开相机后落地；
    //     0 值=未设过，用传感器缺省不动
    if (camera_) {
        const int pw = m_pendingResW_.load(std::memory_order_acquire);
        const int ph = m_pendingResH_.load(std::memory_order_acquire);
        if (pw > 0 && ph > 0) {
            const Result rr = camera_->setResolution(pw, ph);
            JMW_LOG_INFO("08-DeviceManager", "[DeviceManager] open 应用相机分辨率 {}x{}: {}", pw, ph, rr.message);
        }
    }
    // ③ 上行分流接线（onTemp 温度双警+记账+Warmup 喂入 / onGesture→KeySemantics 直收
    //     MCU 已判手势 / onShotCount G03 触发计数记账）
    hal::McuUplink up;
    up.onTemp = [this](const serial::TempFrame& t) {
        checkTempFaults(t);                      // 0x0803 爆表 / 0x0804 乱跳（D-T13）
        lastTemps_ = t;
        tempRxTime_ = t.ts;
        warmup_->onTemperature(t.celsius[0], static_cast<int64_t>(t.ts));
    };
    up.onGesture = [this](const serial::GestureEvent& g) { dispatchGesture(g); };
    up.onShotCount = [this](const serial::ShotCountFrame& sc) {
        JMW_LOG_DEBUG("08-DeviceManager", "[DeviceManager] G03 触发计数累计 {}", sc.count);
    };
    mcu_->setUplink(up);
    JMW_LOG_INFO("08-DeviceManager", "[DeviceManager] open 计时: uplink 接线 {}ms", el());
    // ⑤ 参数装载（Load 空档=全默认值；逐参数广播）+ 快照立即可读（单线程时刻）
    // P-6 只落档号（§3.3 一本账纪律：三参=档的投影不入档）：装载拦截——档内
    // brightLadder=N 段剥出（档号展开三参静默回账）；无档号有旧三参段＝旧档
    // 兼容（最近档吸附一版过渡）；freqHz 等其余段照旧入 ParamStore
    {
        std::string raw = paramIo_.load ? paramIo_.load() : std::string();
        int bootLadder = 0, bootDist = 0, bootVoxel = 0, bootDof = -1;
        bool hasLegacy3 = false;
        std::string filtered;
        size_t pos = 0;
        while (pos < raw.size()) {
            const size_t semi = raw.find(';', pos);
            const std::string token = raw.substr(
                pos, (semi == std::string::npos ? raw.size() : semi) - pos);
            pos = (semi == std::string::npos) ? raw.size() : semi + 1;
            const size_t eq = token.find('=');
            if (eq == std::string::npos || eq == 0) continue;
            const std::string k = token.substr(0, eq);
            const std::string v = token.substr(eq + 1);
            if (k == "brightLadder") {
                try { bootLadder = std::stoi(v); } catch (...) {}
                continue;
            }
            if (k == "distanceLadder") {
                try { bootDist = std::stoi(v); } catch (...) {}
                continue;
            }
            if (k == "voxelLadder") {
                try { bootVoxel = std::stoi(v); } catch (...) {}
                continue;
            }
            if (k == "depthOfField") {
                try { bootDof = std::stoi(v); } catch (...) {}
                continue;
            }
            if (k == "exposure" || k == "laserLevel" || k == "bgLight") {
                hasLegacy3 = true;              // 旧档三参段：入账供最近档吸附
            }
            filtered += token + ";";
        }
        paramBootLoading_ = true;   // 装载期改账不算脏（档值回写档=无意义写）
        params_->bootstrap([&] { return filtered; });
        const int size = static_cast<int>(ladder_.ladder().size());
        if (bootLadder >= 1 && bootLadder <= size) {
            ladder_.setIndex(bootLadder);       // 档号展开：三参=投影静默回账
        } else if (hasLegacy3) {
            // 旧档兼容（过渡一版）：按归一化距离吸附最近档，吸附档值覆写旧三参
            double best = 1e18; int bestIdx = 1;
            for (int i = 1; i <= size; ++i) {
                const auto& s = ladder_.ladder()[static_cast<size_t>(i - 1)];
                const double d = std::abs(params_->get("exposure").value - s.exposureMs) / 4.0
                               + std::abs(params_->get("laserLevel").value - s.laserLevel) / 100.0
                               + std::abs(params_->get("bgLight").value - s.bgLight) / 100.0;
                if (d < best) { best = d; bestIdx = i; }
            }
            ladder_.setIndex(bestIdx);
            JMW_LOG_WARN("08-DeviceManager",
                "[DeviceManager] 旧参数档（三参直存）→ 最近档吸附 档{}/{}（下轮落盘转档号制）",
                bestIdx, size);
        }
        if (ladder_.index() >= 1) {
            const auto& s = ladder_.current();
            params_->setEntryDirect("exposure",   s.exposureMs,  false, ParamEntry::Source::Boot);
            params_->setEntryDirect("laserLevel", s.laserLevel,  false, ParamEntry::Source::Boot);
            params_->setEntryDirect("bgLight",    s.bgLight,     false, ParamEntry::Source::Boot);
        }
        // P-6 四项档号全展开（§7 推荐：重启保工作档）
        if (bootDist >= 1 && bootDist <= static_cast<int>(displayLadder_.steps().size()))
            displayLadder_.setIndex(bootDist);
        if (bootVoxel >= 1 && bootVoxel <= static_cast<int>(voxelLadder_.steps().size()))
            voxelLadder_.setIndex(bootVoxel);
        if (bootDof == 0 || bootDof == 1)
            dof_ = static_cast<DepthOfField>(bootDof);
        paramBootLoading_ = false;
    }
    refreshParamSnapshot();
    JMW_LOG_INFO("08-DeviceManager", "[DeviceManager] open 计时: bootstrap+快照 {}ms", el());
    // ⑦ （2026-08-30 去自检模式：不再发 N12 Z1——固件进自检态会强制亮灯且
    //    串口响应劣化，"自检完灯不灭"根因。探测改用 N10 回显凭据，见
    //    MCUDriver::probeAutoPort；灯控全走 N10 参数直控）
    // （写权交接已不需要：串口写者恒为 MCUDriver 写线程，open/逻辑线程只入队）
    // ⑥ 逻辑线程（manualTick=true 测试跳过）。灯态策略：open 不发 N10（灯不亮）——
    // 灯只在 startCapture（N10 账本全参+H1）时亮、stopCapture 熄灯收口
    if (!cfg_.manualTick) {
        running_.store(true);
        logicThread_ = std::thread(&DeviceManager::logicLoop, this);
    }
    // ⑧ 广播
    publishEvent(EventType::DeviceConnected, 0, 0);
    opened_ = true;
    JMW_LOG_INFO("08-DeviceManager", "[DeviceManager] open 计时: 逻辑线程+广播+总计 {}ms", el());
    return Result::ok();
}

Result DeviceManager::close() {
    std::lock_guard<std::mutex> openLock(openMtx_);
    JMW_LOG_INFO("08-DeviceManager", "[DeviceManager] close: 设备关闭开始（串口={}）",
                 cfg_.serialPort);
    selfCheck_.stage = -1;                       // 自检状态机随设备关停作废
    if (logicThread_.joinable()) {
        running_.store(false);
        logicThread_.join();
    }
    // G7 落盘 close 兜底：脏账无条件冲一次（防抖窗内退出的最后改动作不丢；
    // P-6 统一走 persistLadderLedger 档号制过滤）
    if (paramIo_.persist && paramDirty_) {
        if (persistLadderLedger()) paramDirty_ = false;
    }
    {
        std::lock_guard<std::mutex> lock(postMutex_);
        postQueue_.clear();                     // 退出场景：余任务丢弃（不保送）
    }
    // —— 全量清理：补光灯/激光器关 + 退自检 + 冲写队列 + 关串口 + 关相机 ——
    if (mcu_->isOpen()) {
        mcu_->stopScan(nullptr);                // N11 H0：全停（灯/电机/触发）
        // 261002 临时测试机：N12 任何子命令都会令 ESP32 固件崩溃重启——close 停发
        // N12 Z0（回正式机恢复）
        // mcu_->exitSelfCheck(nullptr);       // N12 Z0：退自检模式
        mcu_->flushWrites(3000);                // 确保命令全部落线（3s 有界）
    }
    mcu_->close();                              // 关串口（停写线程+rx线程）
    if (camera_) {
        camera_->stopAsyncCapture();            // 停采集流
        camera_->close();                       // 关相机
    }
    // —— 状态复位（重开=全新会话）——
    standbyActive_ = false;
    camFaultLatched_ = false;
    camWasOpen_ = false;
    serialSilentLatched_ = false;
    tempHotLatched_ = false;
    tempSpikeLatched_ = false;
    prevTempsValid_ = false;
    tempRxTime_ = 0;
    opened_ = false;
    return Result::ok();
}

// ============================================================================
// 逻辑线程
// ============================================================================

void DeviceManager::logicLoop() {
    while (running_.load()) {
        logicTick();
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}

void DeviceManager::logicTick() {
    drainPosts();                               // ① 编队任务排空（首——本拍落地）
    mcu_->pump();                               // ② 上行环排空（含 onAck 回填）；手势已由
                                                //    MCU 判定（G01），pump 直喂 semantics
    mcu_->channelTick();                        // ③ 对账/重传/3 败收口
    const int64_t now = nowMs();
    warmup_->tick(now);                         // ④ 预热超时兜底
    // ④' 261129 标定灯序延迟收口／熄灯补发（逻辑线程属主，见 calibStopPending_ 注）
    if (calibStopPending_ && now >= calibStopDueMs_) stopCaptureOnLogic();
    if (calibLightsOffAgainMs_ > 0 && now >= calibLightsOffAgainMs_) {
        calibLightsOffAgainMs_ = 0;
        if (mcu_->isOpen() && !mode_->isCapturing()) {       // 期间未重新启采才补发（N11 幂等）
            mcu_->stopScan(nullptr);
            JMW_LOG_INFO("08-DeviceManager", "[DeviceManager] 标定灯序：补发 N11 H0（熄灯兜底）");
        }
    }
    // ⑤ v2 温度断流兜底：首个 T 帧后武装，超 1.2s 无帧 → N15 查询（发后重臂）
    if (cfg_.protocol == serial::FrameCodec::Version::V2 && tempRxTime_ > 0 &&
        now - static_cast<int64_t>(tempRxTime_) > kV2TempFallbackMs) {
        mcu_->queryTemperature(kV2TempQueryCh);
        tempRxTime_ = static_cast<TimestampMs>(now);
    }
    // ⑦ 相机掉线巡检（#1，D-T13 扩为任意时刻：曾开→isOpen 翻 false 边沿；只报
    //    不停手；相机重开清锚允许再触发——防爆屏）
    if (camera_ && camera_->isOpen()) {
        camWasOpen_ = true;
        camFaultLatched_ = false;               // 恢复清锚
    } else if (camera_ && camWasOpen_ && !camFaultLatched_) {
        camFaultLatched_ = true;
        publishFault(code(DevFault::CameraLost), "相机掉线（isOpen 翻 false；只报不停手）");
    }
    // ⑧ 串口无声（#2≡#10 心跳丢失同源）：收到过帧（lastRx>0）后停更超
    //    heartbeatTimeoutMs → 边沿一次；再收到任何有效帧即恢复清锚
    // 261002 临时测试机：下位机无 G02/温度周期上行、仅回显命令——静默巡检必然
    // 误报 0x0802（Error 级→故障桥 S7 全局停机）→ 整段停用；回正式机恢复
    // if (const int64_t lastRx = static_cast<int64_t>(mcu_->lastRxTime()); lastRx > 0) {
    //     if (now - lastRx > static_cast<int64_t>(cfg_.heartbeatTimeoutMs)) {
    //         if (!serialSilentLatched_) {
    //             serialSilentLatched_ = true;
    //             publishFault(code(DevFault::SerialSilent),
    //                          "串口无声(心跳丢失) 距末帧 " + std::to_string(now - lastRx) + "ms");
    //         }
    //     } else {
    //         serialSilentLatched_ = false;       // 心跳恢复清锚
    //     }
    // }
    // ⑧ 按键队列挤爆（#6）：G01 手势环满丢新计数增长即报（事件型——增量即边沿，
    //    无需恢复语义；计数单调累计；260831 协议源改 G01 手势环）
    if (const uint64_t kd = mcu_->keyDropCount(); kd > lastKeyDrop_) {
        publishFault(code(DevFault::KeyRingOverflow),
                     "G01 手势环满丢新 +" + std::to_string(kd - lastKeyDrop_) +
                         "（累计 " + std::to_string(kd) + "）");
        lastKeyDrop_ = kd;
    }
    // ⑨ 帧计数对账丢帧（#9）：G03 触发计数跳变对账每拍增量达 seqGapWarn 即报
    //    （事件型；260831 协议改 G03 S 计数源——原 T-seq 跳变弃，v2 无 seq 恒不触发）
    if (const uint64_t sg = mcu_->seqGapCount();
        sg - lastSeqGap_ >= static_cast<uint64_t>(std::max(1, cfg_.seqGapWarn))) {
        publishFault(code(DevFault::SeqGap),
                     "G03 帧计数对账丢帧 +" + std::to_string(sg - lastSeqGap_) +
                         "（累计 " + std::to_string(sg) + "）");
        lastSeqGap_ = sg;
    }
    // ⑩ 快照刷新（菜单/温度/参数——跨线程读口统一互斥快照；轻拷）
    refreshParamSnapshot();
    {
        std::lock_guard<std::mutex> lock(menuSnapMtx_);
        menuSnap_ = menu_->state();
    }
    // 键控回显快照（260927；261002 扩四梯一档）：档位状态随菜单快照同拍刷新
    ladderIndexSnap_.store(ladder_.index(), std::memory_order_relaxed);
    ladderSizeSnap_.store(static_cast<int>(ladder_.ladder().size()), std::memory_order_relaxed);
    distanceIdxSnap_.store(displayLadder_.index(), std::memory_order_relaxed);
    distanceSizeSnap_.store(static_cast<int>(displayLadder_.steps().size()), std::memory_order_relaxed);
    voxelIdxSnap_.store(voxelLadder_.index(), std::memory_order_relaxed);
    voxelSizeSnap_.store(static_cast<int>(voxelLadder_.steps().size()), std::memory_order_relaxed);
    voxelValSnap_.store(voxelLadder_.index() > 0 ? voxelLadder_.current() : 4.0,
                        std::memory_order_relaxed);
    dofSnap_.store(static_cast<int>(dof_), std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lock(tempSnapMtx_);
        tempSnap_ = lastTemps_;
    }
    // ⑩b G7 参数落盘（拍尾冲刷）：脏账距末次改账 ≥2s 才落（防抖——连调滑条不
    // 逐拍写盘）；失败保脏下拍重试；close 另有无条件兜底
    persistParamsIfDue(now);
    // ⑪ 启动自检状态机推进（无阻塞；闲时 stage=-1 直返）
    selfCheckTick(now);
    //（⑫ 链路自动恢复已撤——260927 用户口径：改时间戳直配（CameraControl 方案B）
    //   零中断配对，不再「检测到丢帧→停扫重启对齐帧」；实现留档 git aaad29c）
    // ⑬ 261129 键盘态同步：可用掩码变化才发 p1=119（拍末算——本拍手势/自检/编队结果都算进去）
    publishKeypadMaskIfChanged();
}

void DeviceManager::testInjectRaw(const std::string& frameBytes) {
    mcu_->testInjectRaw(frameBytes);
}

void DeviceManager::testInjectTextLine(const std::string& line) {
    mcu_->testInjectTextLine(line);           // 透传：测试缝（v2 G01 手势帧文本行路径）
}

// ============================================================================
// 切模式（Critical #1：门禁调用方线程同步判；过→命令组编队逻辑线程执行）
// ============================================================================

Result DeviceManager::enterScan() {
    const Result g = mode_->request(DeviceMode::Scanning, "enter_scan");
    if (!g.success) {
        JMW_LOG_WARN("08-DeviceManager", "[DeviceManager] enterScan 门禁拒绝: {}", g.message);
        return g;                               // 拒→不入队，同步返回
    }
    post([this] { enterScanOnLogic(); });
    return g;
}

Result DeviceManager::enterCalibration() {
    const Result g = mode_->request(DeviceMode::Calibrating, "enter_calibration");
    if (!g.success) {
        JMW_LOG_WARN("08-DeviceManager", "[DeviceManager] enterCalibration 门禁拒绝: {}", g.message);
        return g;
    }
    post([this] { enterCalibrationOnLogic(); });
    return g;
}

Result DeviceManager::toIdle() {
    const Result g = mode_->request(DeviceMode::Idle, "to_idle");
    if (!g.success) {
        JMW_LOG_WARN("08-DeviceManager", "[DeviceManager] toIdle 门禁拒绝: {}", g.message);
        return g;
    }
    post([this] { toIdleOnLogic(); });
    return g;
}

void DeviceManager::sendSeq(std::vector<SeqStep> steps, std::function<void(bool)> onDone) {
    if (steps.empty()) {
        if (onDone) onDone(true);
        return;
    }
    SeqStep cur = std::move(steps.front());
    steps.erase(steps.begin());
    cur.send([this, desc = cur.desc, rest = std::move(steps), onDone = std::move(onDone)](
                 bool ok, const std::string& payload) mutable {
        if (!ok) {
            publishFault(code(DevFault::CmdNoAck),   // 组中段 3 败=无应答（#7≡#8）
                         desc + " 命令组中段失败: " + payload);
            if (onDone) onDone(false);
            return;
        }
        sendSeq(std::move(rest), onDone);
    });
}

// 采集组公共步链（2026-08-30 三次定版·用户口径）：N10→FLUSH。
// 启动只发一帧 N10（参数+灯控）；不发 N11 H1。FLUSH：串口命令落线后才开
// 相机流（相机开流 USB3 风暴会饿死并行串口写 2~5s）。停止见 stopCaptureOnLogic
// （单帧 N11 H0，不发 N10）
std::vector<DeviceManager::SeqStep> DeviceManager::captureSeqSteps() {
    return {{"N10", [this](McuDone cb) {
                 mcu_->setCaptureParams(effectiveN10(*params_, lastCaptureMode_.load(std::memory_order_relaxed)), std::move(cb));
             }},
            {"FLUSH", [this](McuDone cb) {
                 mcu_->flushWrites(300);        // 有界：残余慢写最多 300ms
                 cb(true, "");
             }}};
}

void DeviceManager::enterScanOnLogic() {
    std::vector<SeqStep> seq;
    if (standbyActive_) {
        seq.push_back({"N13E0", [this](McuDone cb) {
                           mcu_->exitStandby([this, cb](bool ok, const std::string& p) {
                               if (ok) standbyActive_ = false;   // ACK 确认退出待机
                               cb(ok, p);
                           });
                       }});
    }
    auto cap = captureSeqSteps();                              // 待机退出→采集组（复用）
    seq.insert(seq.end(), std::make_move_iterator(cap.begin()),
               std::make_move_iterator(cap.end()));
    sendSeq(std::move(seq), [this](bool ok) {
        if (!ok) return;                         // Fault 已在 sendSeq 内报
        standbyActive_ = false;
        mode_->commit(DeviceMode::Scanning);     // 黑板「扫描中」
        mode_->setCapturing(true);               // + 采集开（02-D2：启停归 08）
        startStreamIfReady();
    });
}

void DeviceManager::enterCalibrationOnLogic() {
    std::vector<SeqStep> seq;
    if (standbyActive_) {
        seq.push_back({"N13E0", [this](McuDone cb) {
                           mcu_->exitStandby([this, cb](bool ok, const std::string& p) {
                               if (ok) standbyActive_ = false;
                               cb(ok, p);
                           });
                       }});
    }
    seq.push_back({"N16B1", [this](McuDone cb) { mcu_->enterCalibration(std::move(cb)); }});
    sendSeq(std::move(seq), [this](bool ok) {
        if (!ok) return;
        standbyActive_ = false;
        mode_->commit(DeviceMode::Calibrating);
    });
}

void DeviceManager::toIdleOnLogic() {
    sendSeq({{"N13E1", [this](McuDone cb) { mcu_->enterStandby(std::move(cb)); }}},
            [this](bool ok) {
                if (!ok) return;
                standbyActive_ = true;           // MCU 侧已待机
                mode_->commit(DeviceMode::Idle);
            });
}

// ============================================================================
// 采集启停（N10(账本)→N11H1→开流 / N11H0；不切模式；幂等；编队执行）
// ============================================================================

void DeviceManager::startCapture(Scanner::ScanMode mode) {
    post([this, mode] {
        lastCaptureMode_.store(mode, std::memory_order_relaxed);   // 采集灯型（逻辑线程写；N10 组帧生效）
        calibPhase_.store(-1, std::memory_order_relaxed);          // 常规启采退出标定灯序
        calibArmed_.store(false, std::memory_order_relaxed);       // 显式模式启采＝常规扫描，撤标定布防
        startCaptureOnLogic();
    });
}

// ============================================================================
// 用户标定五态灯序（261002 用户口径：补光无激光/左斜/右斜/精细/深孔，每态 1 帧
// 循环，软件逐态切灯）——启动即发补光态 N10（a9bfe53 单帧启采口径，无需 N11 H1），
// 此后帧出口逐帧打点相位并切下一态。前置：open 完成；相机流由调用方
// startFrameStream 接好。标定建议账本 H 调低（切灯 N10 需先于下一触发落线）
// ============================================================================

void DeviceManager::startCalibLightCycle() {
    post([this] { startCalibLightCycleOnLogic(); });
}

// 逻辑线程本体（M 键分流/直调共用）
void DeviceManager::startCalibLightCycleOnLogic() {
    if (!mcu_->isOpen()) {
        JMW_LOG_WARN("08-DeviceManager", "[DeviceManager] 标定灯序启动被拒：MCU 未开");
        return;
    }
    if (mode_->isCapturing()) {
        JMW_LOG_WARN("08-DeviceManager", "[DeviceManager] 标定灯序启动被拒：已在采集中（先停止）");
        return;
    }
    calibStopPending_ = false;                  // 261129 清上一次的延迟收口/熄灯补发挂起
    calibLightsOffAgainMs_ = 0;
    // 顺序铁律（同 startCaptureOnLogic）：相机先布防等触发→再发 N10——防
    // 左右相机布防间隙抢脉冲致帧号错位（2026-09-06 根因修正同款）
    startStreamIfReady();
    calibSubFrame_.store(1, std::memory_order_relaxed);   // 261128 两帧制：启动首帧＝settle
    calibPhase_.store(0, std::memory_order_relaxed);
    mcu_->setCaptureParams(calibPhaseParams(*params_, 0, calibProfile_),
        [this](bool ok, const std::string& p) {
            if (!ok) {
                calibPhase_.store(-1, std::memory_order_relaxed);
                publishFault(code(DevFault::CmdNoAck), "N10(标定灯序) " + p);
                return;
            }
            mode_->setCapturing(true);       // 落黑板：M 键再按即停（stopCaptureOnLogic 收口）
        });
    JMW_LOG_INFO("08-DeviceManager",
        "[DeviceManager] 用户标定五态灯序启动：补光→左斜→右斜→精细→深孔 自动循环（每态1帧，H 钳 ≤50Hz）{}",
        calibProfile_.active ? "［标定采集档：激光相位补光关］" : "");
}

void DeviceManager::stopCalibLightCycle() {
    post([this] {
        if (calibPhase_.exchange(-1, std::memory_order_relaxed) >= 0)
            JMW_LOG_INFO("08-DeviceManager", "[DeviceManager] 标定灯序停止");
    });
}

// 标定采集布防（261002 用户口径：点「校准设备」布防→设备 M 键开拍五态循环→
// 再按 M 停）。armed 时 M 键启采（captureToggle→startCaptureOnLogic）分流进
// 灯序；startCapture(mode) 显式启采/扫描会话布防自动撤防
void DeviceManager::setCalibCaptureArmed(bool on) {
    calibArmed_.store(on, std::memory_order_relaxed);
    JMW_LOG_INFO("08-DeviceManager",
        "[DeviceManager] 标定采集布防={}（M 键启采将走五态灯序自动循环）", on);
}

// 261128 标定灯序两帧制开关（客户端标定会话用；缺省关）。atomic 直写——同
// setCalibCaptureArmed 先例：帧回调线程只读，无逻辑线程零件参与
void DeviceManager::setCalibTwoFrameMode(bool on) {
    calibTwoFrame_.store(on, std::memory_order_relaxed);
    JMW_LOG_INFO("08-DeviceManager", "[DeviceManager] 标定灯序两帧制={}", on);
}

// 261128 标定采集档（post 转逻辑线程）：曝光走相机直设**临时覆盖**——不写
// ParamStore，账本/档号落盘零污染（软件中途退出，重启自账本重置）；退出时从账本值
// 恢复。灯序各相位补光由 calibPhaseParams 按档分置（下一拍 N10 生效）
void DeviceManager::setCalibLightProfile(const CalibLightProfile& p) {
    post([this, p] { applyCalibProfileOnLogic(p); });
}

// 逻辑线程本体
void DeviceManager::applyCalibProfileOnLogic(const CalibLightProfile& p) {
    const bool wasActive = calibProfile_.active;
    calibProfile_ = p;
    if (p.active) {
        if (p.exposureMs > 0.0) {
            bool ok = true;
            if (camera_ && camera_->isOpen()) ok = camera_->setExposure(p.exposureMs).success;
            JMW_LOG_INFO("08-DeviceManager",
                "[DeviceManager] 标定采集档启用：标记相位补光={} 激光相位补光={} 曝光{:.2f}ms"
                "（相机下发{}；账本曝光{:.2f}ms 保留）",
                p.markerFill, p.laserPhaseFill, p.exposureMs, ok ? "成功" : "失败",
                params_->get("exposure").value);
        } else {
            JMW_LOG_INFO("08-DeviceManager",
                "[DeviceManager] 标定采集档启用：标记相位补光={} 激光相位补光={} 曝光不改",
                p.markerFill, p.laserPhaseFill);
        }
        // 261129 增益临时覆盖（左右分置；<0 的一侧保持启用前的值）：记住启用前的值（仅首次，
        // 重复启用不覆盖），退出时两侧都恢复到它（开相机时两侧同值）
        if (p.gainDbL >= 0.0 || p.gainDbR >= 0.0) {
            if (camera_ && camera_->isOpen()) {
                if (calibSavedGainDb_ < 0.0) calibSavedGainDb_ = camera_->gainDb();
                const double gl = p.gainDbL >= 0.0 ? p.gainDbL : calibSavedGainDb_;
                const double gr = p.gainDbR >= 0.0 ? p.gainDbR : calibSavedGainDb_;
                const bool ok = camera_->setGainDb(gl, gr).success;
                JMW_LOG_INFO("08-DeviceManager",
                    "[DeviceManager] 标定采集档：增益临时设为 左{:.1f}dB 右{:.1f}dB（原 {:.1f}dB，相机下发{}）",
                    gl, gr, calibSavedGainDb_, ok ? "成功" : "失败");
            }
        }
    } else if (wasActive) {
        const double v = params_->get("exposure").value;     // 账本值＝当前扫描档曝光
        bool ok = true;
        if (camera_ && camera_->isOpen()) ok = camera_->setExposure(v).success;
        JMW_LOG_INFO("08-DeviceManager",
            "[DeviceManager] 标定采集档退出：曝光恢复账本值 {:.2f}ms（相机下发{}）",
            v, ok ? "成功" : "失败");
        if (calibSavedGainDb_ >= 0.0) {                      // 261129 增益恢复（两侧同值）
            bool gok = true;
            if (camera_ && camera_->isOpen()) gok = camera_->setGainDb(calibSavedGainDb_, calibSavedGainDb_).success;
            JMW_LOG_INFO("08-DeviceManager",
                "[DeviceManager] 标定采集档退出：增益恢复 {:.1f}dB（相机下发{}）",
                calibSavedGainDb_, gok ? "成功" : "失败");
            calibSavedGainDb_ = -1.0;
        }
    }
}

// 261004 矩阵对齐·就绪凭据（设计 §3.2.5 规则 9）：app arm 成功置位、收尾/重置/
// 装配失败清位。atomic 直写——app 线程置位、逻辑线程按键路径只读，无锁安全
void DeviceManager::setScanReady(bool ready) {
    scanReady_.store(ready, std::memory_order_relaxed);
    // 261213 分辨率锁定改「扫过才锁」：此处不再上锁、也不解锁——锁只在真正开始采集
    // （startCaptureOnLogic 成功）时置位。这样「点模式键→取消（0 帧）」不会锁分辨率，
    // 而真扫过的锁跨会话保持（工作集已有数据，仍不得改分辨率），仅⑤重置解除。
    JMW_LOG_INFO("08-DeviceManager", "[DeviceManager] 就绪凭据={}（S2 按键调节/启停/切模式{}）",
                 ready, ready ? "放行" : "拒·未就绪");
}

// P-1 全局态门禁注入（§3.2.3）：app 装配期组合注入（08 不认识 10 态——白名单
// 判定归 app；未注入＝放行，兼容单测/单机）
void DeviceManager::setKeyStateGate(std::function<bool()> ok) {
    keyStateGate_ = std::move(ok);
    JMW_LOG_INFO("08-DeviceManager", "[DeviceManager] 全局态门禁谓词注入={}（四类键问话）",
                 keyStateGate_ ? "set" : "clear");
}

// P-5 亮度档写入口（§3.4 UI 预设档滑条）→ P-6 改走事务：UI 换档＝按键左右键
// 同一事务链（两段全成才提交档号；失败回弹＋120 拒因 p2=4）
void DeviceManager::setBrightnessLadderIndex(int idx) {
    post([this, idx] { requestLadderChange(idx); });
}

// P-分辨率 体素密度档写入口（UI 滑条＝菜单①同梯同账）：仅待机可调——扫描中
// 防呆拒（同按键侧功能口径：改密度打断累积）；档号即时生效＋p1=113 广播
void DeviceManager::setVoxelLadderIndex(int idx) {
    post([this, idx] {
        const int size = static_cast<int>(voxelLadder_.steps().size());
        if (idx < 1 || idx > size || idx == voxelLadder_.index()) return;
        if (mode_->isCapturing()) {                 // 功能口拒·防呆（同菜单①口径）
            publishEvent(EventType::UserDefined, 120, 3);
            JMW_LOG_WARN("08-DeviceManager",
                "[DeviceManager] UI 体素密度换档：采集中防呆拒（扫描中改密度打断累积）");
            return;
        }
        if (voxelLockByScan_.load(std::memory_order_relaxed)) {   // 同菜单①锁定口径
            publishEvent(EventType::UserDefined, 120, 6);
            JMW_LOG_WARN("08-DeviceManager",
                "[DeviceManager] UI 体素密度换档：已扫描锁定拒（开扫前才可设分辨率；⑤重置后恢复）");
            return;
        }
        voxelLadder_.setIndex(idx);
        publishEvent(EventType::UserDefined, 113, voxelLadder_.index());
        JMW_LOG_INFO("08-DeviceManager",
            "[DeviceManager] UI 体素密度换档 → {}/{}（档值 {}mm，p1=113）",
            voxelLadder_.index(), size, voxelLadder_.current());
    });
}

// P-6 换档事务开表（逻辑线程）：写三参账→聚合确认→commit；在途新请求覆盖
// 目标（后值胜出）；同档且无在途不重开
void DeviceManager::requestLadderChange(int targetIdx) {
    const int size = static_cast<int>(ladder_.ladder().size());
    if (targetIdx < 1 || targetIdx > size) return;
    if (targetIdx == ladder_.index() && !txn_.active) return;
    txn_.active = true;
    txn_.targetIdx = targetIdx;
    txn_.expect = ladder_.ladder()[static_cast<size_t>(targetIdx - 1)];
    txn_.doneMask = 0;
    params_->setValue("exposure",   txn_.expect.exposureMs,  ParamEntry::Source::Key);
    params_->setValue("laserLevel", txn_.expect.laserLevel,  ParamEntry::Source::Key);
    params_->setValue("bgLight",    txn_.expect.bgLight,     ParamEntry::Source::Key);
    JMW_LOG_INFO("08-DeviceManager",
        "[DeviceManager] 换档事务开表：{0} → 档 {1}/{2}（曝光{3:.1f}ms 激光{4:.0f} 补光{5:.0f}"
        "——两段全成才提交档号）",
        ladder_.index(), targetIdx, size,
        txn_.expect.exposureMs, txn_.expect.laserLevel, txn_.expect.bgLight);
}

// P-6 事务提交收口：三段全到——档号与参数账同拍落定＋111 广播（档位可见）
void DeviceManager::commitLadderTxn() {
    const int committed = txn_.targetIdx;
    txn_.active = false;
    ladder_.setIndex(committed);
    publishEvent(EventType::UserDefined, 111, ladder_.index());
    JMW_LOG_INFO("08-DeviceManager",
        "[DeviceManager] 换档事务提交：档 {0}/{1}（三段全成——档号+参数账同拍落定）",
        ladder_.index(), static_cast<int>(ladder_.ladder().size()));
}

// 只设模式不启采（260927 就绪流程）：UI 模式键→armScanSession→此口记账，
// 正式开扫由设备 M 键（captureToggle→startCaptureOnLogic）触发——四管掩码
// 组帧推迟到那一刻
void DeviceManager::setCaptureMode(Scanner::ScanMode mode) {
    post([this, mode] {
        lastCaptureMode_.store(mode, std::memory_order_relaxed);
        // 261129 键盘态同步：菜单模式游标对齐到界面所选模式——否则实体键中键双击
        // 从过期游标起跳（界面点「深孔」后双击得到「精细」而非「面片」）
        menu_->setModeCursor(menuCursorFromScanMode(mode));
        JMW_LOG_INFO("08-DeviceManager",
            "[DeviceManager] 采集模式就绪：ScanMode={}（等设备 M 键开扫）",
            static_cast<int>(mode));
    });
}

// G8 设备指示灯（260927 补缺口）：N14 S1-S4 状态回显——去重（同码不重发）后
// 编队下发；MCU 未开直返且**不记码**（open 后 app 补发当前态才能穿透去重落地）
void DeviceManager::setDeviceLed(int s1to4) {
    post([this, s1to4] {
        if (s1to4 < 1 || s1to4 > 4) return;
        if (!mcu_->isOpen()) return;              // 未开：不记码不发（补发口径见上）
        if (s1to4 == lastDeviceLed_) return;
        lastDeviceLed_ = s1to4;
        mcu_->setDeviceLed(s1to4);
        JMW_LOG_DEBUG("08-DeviceManager", "[DeviceManager] 设备指示灯 S{}", s1to4);
    });
}

// —— 灯光直控（用户按钮直调；不启停采集——N10 灯字段即时生效，实测口径同
//    自检闪灯：固件收到 N10 即按新参数调灯，无需 H1）——
// 基线=面片灯型（V1C0＋账本 B/L，261002 临时测试机管语义、261102 起仅左斜）；bgOn/laserOn：false 压 0。标点扫描 A
// 模式＝(true,false) 只开补光
void DeviceManager::setLights(bool bgOn, bool laserOn) {
    post([this, bgOn, laserOn] {
        if (!mcu_->isOpen()) return;
        hal::CaptureParams p = effectiveN10(*params_, Scanner::ScanMode::MarkerPlusLaser);
        if (!bgOn) p.bgLight = 0;
        if (!laserOn) {
            p.laserT = p.laserV = p.laserC = p.laserD = 0;
            p.laserLevel = 0;
        }
        mcu_->setCaptureParams(p, nullptr);
    });
}

// —— 打光场景封装（灯型三态；组合语义入口，按钮/工作流直调）——
void DeviceManager::lightsBgOnly() {
    setLights(/*bgOn=*/true, /*laserOn=*/false);
    JMW_LOG_INFO("08-DeviceManager", "[DeviceManager] 打光场景: 只打补光灯（激光管全关）");
}

void DeviceManager::lightsBgAndCrossLaser() {
    setLights(/*bgOn=*/true, /*laserOn=*/true);    // V1C0（面片仅左斜激光，261102 临时）
    JMW_LOG_INFO("08-DeviceManager",
        "[DeviceManager] 打光场景: 补光＋左斜激光（V1C0，仅左斜·261102 临时）");
}

void DeviceManager::lightsAllOff() {
    setLights(/*bgOn=*/false, /*laserOn=*/false);
    JMW_LOG_INFO("08-DeviceManager", "[DeviceManager] 打光场景: 全灭");
}

void DeviceManager::stopCapture() {
    post([this] { stopCaptureOnLogic(); });
}

void DeviceManager::startCaptureOnLogic() {
    if (mode_->isCapturing()) return;            // 幂等：黑板同值直返
    // 261002 标定布防分流：点「校准设备」后 M 键启采走五态灯序（补光→左斜→
    // 右斜→精细→深孔自动循环）而非常规模式掩码；再按 M 停（captureToggle 落
    // stopCaptureOnLogic，N11 H0 收口＋灯序退出）
    if (calibArmed_.load(std::memory_order_relaxed)) {
        startCalibLightCycleOnLogic();
        return;
    }
    // 261128 防呆兜底：扫描启采强制退出标定采集档——曝光回账本值、灯序补光回账本
    //（客户端标定会话未经 stopClientCalibration 收口即开扫的旁路）
    if (calibProfile_.active) applyCalibProfileOnLogic(CalibLightProfile{});
    calibStopPending_ = false;                  // 261129 清标定灯序的延迟收口/熄灯补发挂起
    calibLightsOffAgainMs_ = 0;
    // —— 启动顺序（2026-09-06 帧号错位根因修正）：**相机先启→再发 N10** ——
    // 原序（N10→回调→startStream）在 N10 到达后 MCU 立即触发，而相机尚在
    // 配置中（左 42ms/右 82ms 后才就绪）——左比右多吃 2~3 个触发脉冲，
    // GetFrameID 偏移恒 2~3，严格配对全丢（实测 L=92 R=89）。
    // 改序后两台相机同时等触发，N10 到达时同步收第一个脉冲 → 偏移 ±1。
    startStreamIfReady();                        // ① 相机先就绪等触发
    sendSeq(captureSeqSteps(), [this](bool ok) {
        if (!ok) return;
        mode_->setCapturing(true);
        // 261213 分辨率「扫过才锁」：真正开始采集才上锁（0 帧会话取消不锁）；
        // 此后跨会话保持，仅⑤重置解除（见 setScanReady 注）
        voxelLockByScan_.store(true, std::memory_order_relaxed);
    });
}

void DeviceManager::stopCaptureOnLogic() {
    if (!mode_->isCapturing()) { calibStopPending_ = false; return; }
    // 261129 标定灯序延迟收口（见头文件 calibStopPending_ 注）：相位刚退（exchange 旧值 ≥0）
    // 或已挂起。挂起未到期则等 logicTick 到期再调；到期/非灯序路径走原收口
    const bool fromCycle = calibStopPending_ ||
                           calibPhase_.exchange(-1, std::memory_order_relaxed) >= 0;
    if (fromCycle && !calibStopPending_) {
        calibStopPending_ = true;
        calibStopDueMs_ = nowMs() + kCalibStopSettleMs;
        JMW_LOG_INFO("08-DeviceManager",
            "[DeviceManager] 标定灯序停止：先停发灯序 N10，{}ms 后发 N11 H0（防灭灯被最后一拍盖掉）",
            kCalibStopSettleMs);
        return;
    }
    if (calibStopPending_ && nowMs() < calibStopDueMs_) return;
    calibStopPending_ = false;
    // 261002 用户定版：停采只发单帧 N11 H0——不补任何 N10（临时机固件任何 N10
    // 都会重启触发＝尾帧复活扫描；灯态交由固件/N11 语义处理）
    mcu_->stopScan([this, fromCycle](bool ok, const std::string& p) {
        if (!ok) {
            publishFault(code(DevFault::CmdNoAck), "N11H0 " + p);   // 3 败=无应答（#7≡#8）
            return;
        }
        mode_->setCapturing(false);
        // 停相机流前先冲队列——相机停流瞬间 USB 风暴会堵串口写（flush 有界 300ms）
        mcu_->flushWrites(300);
        if (camera_ && camera_->isOpen()) camera_->stopAsyncCapture();
        if (fromCycle) calibLightsOffAgainMs_ = nowMs() + kCalibLightsOffAgainMs;   // 261129 熄灯兜底
    });
}

void DeviceManager::startStreamIfReady() {
    if (camera_ && camera_->isOpen() && frameCb_) camera_->startAsyncCapture(frameCb_);
}

// ============================================================================
// 启动自检（open 成功后由 app 调）——无阻塞状态机版：启动只发帧+置态，等待全由
// logicTick 每 10ms 的 selfCheckTick 分摊（单次 µs 级），逻辑线程不再被 sleep 堵死
// ============================================================================
void DeviceManager::setWireTap(std::function<void(bool, const std::string&)> tap) {
    mcu_->setWireTap(std::move(tap));            // 装配期设置（open 前），无需编队
}

void DeviceManager::startupSelfCheck(std::function<void(const std::string&, bool)> report) {
    post([this, report = std::move(report)]() mutable {
        if (selfCheck_.stage != -1) return;      // 已在跑（幂等）
        selfCheck_.report = std::move(report);
        selfCheck_.frames.store(0, std::memory_order_relaxed);
        selfCheck_.frameValid.store(false, std::memory_order_relaxed);
        selfCheck_.stage = 0;
        selfCheck_.stageStartMs = nowMs();
        selfCheck_.report("mcuLink", mcu_->isOpen());

        // N12 温度回传兜底（260927 用户口径·条件发送）：N10 落线后 0.5s 内有 G02
        // 温度上行→不发 N12（真机 A/B 实证：伴随 N12 固件不点灯、N10 单发即亮）；
        // 未到→auto 搜口内补发 N12 T5（probeN12TSent 凭据）。此处（自检入口）恒
        // 不发——manual 口走 stage0 1s 活证观察，温度无源由固件方定位，不盲补
        //（260926 曾在此无条件发 N12 T5，260927 证伪撤销）

        // 自检亮灯（用户定版流程）：N10 H50 B50 T1 V1 C0 D0 E0 L50（八参·261105
        // 管语义：T/V=左右斜线交叉点灯，探测帧同参）。
        // 只发一个：auto 搜口已发同参 N10（兼探测+点灯，probeN10Sent 凭据）——此处
        // 省略；manual 口（无探测帧）且回显未达才补发兜底。亮灯总窗 ~3s（stage0
        // 1s 上行活证过关＋stage1 停留 2s，2026-09-27 用户口径「灯亮三秒」；
        // 历程：5s→1s〔260906〕→~2s〔260926〕→~9s〔260927 午〕→~3s）
        // → N11 H0 收口（停扫描，固件关灯）
        hal::CaptureParams on{};
        on.freqHz = 50; on.bgLight = 50;
        on.laserT = 1; on.laserV = 1; on.laserC = 0; on.laserD = 0; on.laserE = 0;
        on.laserLevel = 50;
        selfCheck_.expectEcho = "N10 H50 B50 T1 V1 C0 D0 E0 L50";
        if (mcu_->lastEchoPayload() != selfCheck_.expectEcho && !mcu_->probeN10Sent()) {
            mcu_->setCaptureParams(on, nullptr);   // 兜底补发（仅 manual 口）
        }
    });
}

void DeviceManager::selfCheckTick(int64_t nowMs_) {
    if (selfCheck_.stage < 0) return;
    switch (selfCheck_.stage) {
    case 0:  // 等 N10 回显——实测"相机配置后第一笔串口写"可被 USB 驱动卡（本机
        // 实测 5216ms，jmw 日志慢写行佐证；写线程内部消化，但回显延迟到）：
        // 回显窗给足 8s；正常路径 <100ms 即过。无回显固件（260919 现行——只周期
        // 上行 G02 温度 ~300ms）不再恒走满 8s：1s 后凭上行活证提前过关（降级凭据
        // 同口径——3s 内收到过任一上行帧=链路+固件活，N10 已落线；回环线不产上行
        // 帧不误判）→ 亮灯总窗 ~3s（此处 1s＋stage1 停留 2s，2026-09-27 用户口径
        // 「灯亮三秒」；原恒走满 8s 灯亮 ~9s、260926 曾缩 ~2s）；上行亦静默才落到 8s 判败（判败 →
        // system_ready 永不触发 → 状态机卡 Init → start_scan 恒被拒，260919 真机实证）
        {
            const int64_t elapsed = nowMs_ - selfCheck_.stageStartMs;
            const bool linkAlive =
                mcu_->lastRxTime() > 0 &&
                nowMs_ - static_cast<int64_t>(mcu_->lastRxTime()) < 3000;
            if (mcu_->lastEchoPayload() == selfCheck_.expectEcho) {
                selfCheck_.report("bgLight", true);
                selfCheck_.report("laser", true);
                selfCheck_.stage = 1;
                selfCheck_.stageStartMs = nowMs_;  // 闪亮窗口起
            } else if ((elapsed >= 1000 && linkAlive) || elapsed > 8000) {
                // 活证提前过关 / 硬超时静默判败——同一出口（stage1 闪亮窗与相机启动
                // 不跳过——灯败与相机验证独立，原直跳 stage2 会漏 startAsyncCapture
                // → 相机恒 0 帧）
                selfCheck_.report("bgLight", linkAlive);
                selfCheck_.report("laser", linkAlive);
                JMW_LOG_WARN("08-DeviceManager",
                    "[DeviceManager] 自检回显未达（固件无回显）——{}",
                    linkAlive ? "1s 上行活证提前过关（降级凭据）" : "8s 上行亦静默，判败");
                selfCheck_.stage = 1;
                selfCheck_.stageStartMs = nowMs_;
            }
        }
        break;
    case 1:  // 补光灯/激光器停留窗口（不起相机流——相机 USB 流量会
             // 干扰 CH343 串口收发，2026-08-30 真机实测灭灯帧被丢的诱因。
             // 8s→2s：260927 用户口径「灯亮三秒」（总窗=stage0 1s＋此处 2s；
             // 历史 5s→1s〔260906〕→~2s〔260926〕→停留 8s〔260927 午〕→2s）
        if (nowMs_ - selfCheck_.stageStartMs >= 2000) {
            selfCheck_.stage = 2;
            selfCheck_.stageStartMs = nowMs();
        }
        break;
    case 2: {  // 收口：N11 H0（停扫描——固件关灯），用户定版流程，不发 N10 灭灯。
        // camera 项以相机 open 状态判定（不起流验证——避免 USB 扰动串口）
        mcu_->stopScan(nullptr);              // N11 H0
        mcu_->flushWrites(2000);
        // G02 回传周期定版 1s（260927 用户口径「下位机 1s 上传一次」）：自检收口
        //（灯已灭——避开「伴随 N12 固件不点灯」干扰窗）后发一次 N12 T1000。
        // 真机实证（260927）：T1000 生效——G02 周期 100ms→1s；T5 曾无效疑被固件
        // 钳到 100ms 下限。收口后发送点灯不受影响。probe 兜底已发过则不重发
        // 261002 临时测试机：下位机无温度/G02 周期上行，且 N12 令固件崩溃——停发
        // N12 T1000（回正式机恢复此段：G02 回传周期定版 1s）
        // if (!mcu_->probeN12TSent()) {
        //     mcu_->setTempReportInterval(1000);
        //     JMW_LOG_INFO("08-DeviceManager",
        //         "[DeviceManager] G02 回传周期定版 1s——自检收口后发 N12 T1000");
        // }
        selfCheck_.report("camera", camera_ && camera_->isOpen());
        JMW_LOG_INFO("08-DeviceManager", "[DeviceManager] 启动自检完成（相机 open={}）",
                     camera_ && camera_->isOpen());
        selfCheck_.stage = -1;
        break;
    }
    }
}

// ============================================================================
// 预热（§4-2：N14 T<目标>；看火员只报稳/超，不停加热；编队执行）
// ============================================================================

void DeviceManager::startWarmup(int targetC, std::function<void(bool stable)> done) {
    post([this, targetC, done = std::move(done)]() mutable {
        warmupDone_ = std::move(done);           // 重开=后值胜出（旧未触发作废）
        warmup_->start(targetC);
        mcu_->setHeatTarget(targetC, [this, targetC](bool ok, const std::string& p) {
            if (!ok) publishFault(code(DevFault::CmdNoAck),           // 3 败=无应答（#7≡#8）
                                  "N14T" + std::to_string(targetC) + " " + p);
        });
    });
}

// ============================================================================
// 261129 键盘态同步——受理判据（单一事实源）＋可用掩码
// 设计：docs/plans/2026-11-29-实体键与虚拟键状态同步-design.md §3.1
// 判据被两处共用：buildKeyActions 的动作 lambda（真受理/拒）与 keypadMask（界面灰化
// 依据）——改判据只改这里，两侧不会再漂。
// ============================================================================

bool DeviceManager::keyGateOpen() const {
    if (selfCheck_.stage >= 0) return false;        // 自检中（S1 等价）全拦
    return keyStateGate_ ? keyStateGate_() : true; // app 注入全局态白名单；未注入＝放行
}

bool DeviceManager::canToggleCapture() const {
    return mode_->isCapturing() ||
           calibArmed_.load(std::memory_order_relaxed) ||
           scanReady_.load(std::memory_order_relaxed);
}

bool DeviceManager::canCycleMode() const {
    return scanReady_.load(std::memory_order_relaxed) &&
           lastCaptureMode_.load(std::memory_order_relaxed) != Scanner::ScanMode::MarkerOnly;
}

bool DeviceManager::canAdjustMain() const {
    return scanReady_.load(std::memory_order_relaxed);
}

bool DeviceManager::canEnterVoxelSubstate() const {
    return !mode_->isCapturing() &&
           !scanReady_.load(std::memory_order_relaxed) &&
           !voxelLockByScan_.load(std::memory_order_relaxed);
}

// 位序：行 U=0/D=1/L=2/R=3/M=4（与界面表盘行序一致），列 0=短按/1=双击/2=长按。
// 逐槽镜像 KeySemantics::onGesture 的受理路径：逃生类（U/M 长按，261004 停用）与预留槽
// 恒 0；①⑤子态内 KeySemantics 不问门禁（「任意键取消」也算受理）；其余＝门禁放行＋功能口判据。
uint16_t DeviceManager::keypadMask() const {
    const MenuState ms = menu_->state();
    const bool inMenu = (ms.layer == 2);
    uint16_t m = 0;
    const auto set = [&m](int row, int g, bool on) {
        if (on) m |= static_cast<uint16_t>(1u << (row * 3 + g));
    };
    enum { U = 0, L = 2, R = 3, M = 4 };
    if (inMenu && ms.substate != MenuState::Substate::None) {
        set(U, 0, true); set(U, 1, true);                         // 取消子态
        set(L, 0, true); set(L, 1, true); set(L, 2, true);        // ①步进 / 其余＝取消
        set(R, 0, true); set(R, 1, true); set(R, 2, true);
        set(M, 0, true); set(M, 1, true);                         // 确认 / 双击＝取消
        return m;
    }
    if (!keyGateOpen()) return 0;
    if (inMenu) {
        set(U, 0, true);                                          // 退菜单
        set(L, 0, true); set(R, 0, true);                         // 游标
        set(M, 0, ms.cursor != 1 || canEnterVoxelSubstate());     // 选中（①受防呆/锁定）
    } else {
        set(U, 0, true);                                          // 进菜单
        set(U, 1, canAdjustMain());                               // 景深直切
        set(L, 0, canAdjustMain()); set(R, 0, canAdjustMain());   // 档位步进
        set(L, 1, canAdjustMain());                               // 换调节对象
        set(M, 0, canToggleCapture());                            // 启停
        set(M, 1, canCycleMode());                                // 切模式
    }
    return m;
}

void DeviceManager::publishKeypadMaskIfChanged() {
    const auto m = keypadMask();
    if (static_cast<int>(m) == keypadMaskLast_) return;
    keypadMaskLast_ = static_cast<int>(m);
    publishEvent(EventType::UserDefined, 119, m);
}

// ============================================================================
// 按键链接线（KeySemantics 16 出口·261002 按键域定稿）
// ============================================================================

void DeviceManager::buildKeyActions() {
    // 261002 按键交互域定稿 §3.2/§3.3：16 出口接线（逃生类/档位四梯/菜单五项/
    // 子态确认）。事件编号段（UserDefined p1）：菜单选中=101-105（=100+游标）、
    // 菜单变化=110、档位变化=111 亮度/112 显示远近/113 体素密度/114 景深、
    // 执行结果=120+（拒因码——待实施）；与参数改账 1000+idx 段隔离
    KeySemActions a;
    // 261004 矩阵对齐·S2 未就绪拒（设计 §3.2.5 规则 9 功能口）：凭据 scanReady_
    // ＝会话活（arm～终止，含停采保活）。四个按键功能口在凭据缺位时拒并留痕
    // （p1=120,5 未就绪——120,4 已被换档回弹占用）；UI 三参写口不经此拒
    // （261004 用户裁定：待机 UI 可调三参、按键不可调）。①子态（菜单内体素
    // 密度）不查凭据——矩阵 ①行 S2＝放行。
    auto rejectNotReady = [this](const char* what) {
        publishEvent(EventType::UserDefined, 120, 5);   // P-3 横幅：待机不可调
        JMW_LOG_INFO("08-DeviceManager",
            "[DeviceManager] {} 被拒：未就绪（先菜单②/模式键就绪；261004 矩阵 S2 口径）", what);
    };
    a.captureToggle = [this, rejectNotReady] {
        if (mode_->isCapturing()) stopCaptureOnLogic();
        else {
            // S2 裸启采堵死（261004 矩阵审计 #1：无凭据 M 键直启设备级采集，
            // 帧流未挂全丢、状态仍 S2）——标定布防或就绪凭据二择一才放行
            //（261129：判据归 canToggleCapture——与键盘掩码同源）
            if (!canToggleCapture()) {
                rejectNotReady("启停");
                return;
            }
            startCaptureOnLogic();          // 逻辑线程内直调本体（免编队绕行）
        }
    };
    a.menuSelect = [this] {                      // 按层/子态/游标分叉（裁判只给信号）
        const auto ms = menu_->state();
        using Sub = MenuState::Substate;
        // —— ①⑤子态：中键＝确认 ——
        if (ms.substate == Sub::AdjustVoxel) {   // ①确认＝退出菜单（档位已在切档时生效）
            menu_->apply(MenuOp::ExitMenu);
            publishEvent(EventType::UserDefined, 110, 0);
            JMW_LOG_INFO("08-DeviceManager", "[DeviceManager] ①体素密度子态确认退出");
            return;
        }
        if (ms.substate == Sub::ConfirmReset) {  // ⑤确认＝执行重置（执行并自动退菜单）
            menu_->apply(MenuOp::ExitMenu);
            voxelLockByScan_.store(false, std::memory_order_relaxed);   // ⑤重置＝清零回开扫前——分辨率解锁（261004 §3.3.3 ①补充）
            publishEvent(EventType::UserDefined, 105, 0);
            JMW_LOG_WARN("08-DeviceManager", "[DeviceManager] ⑤重置确认执行——派发事件 p1=105（app 消费）＋分辨率锁定解除");
            publishEvent(EventType::UserDefined, 110, 0);
            return;
        }
        // —— 菜单浏览态：按游标分叉 ——
        switch (ms.cursor) {
        case 1:                                  // ①分辨率设置→体素密度调节子态
            // 功能口拒·防呆（七态矩阵表注）：会话活即拒（261004 审计 #6 修正——
            // 原判据只看 isCapturing，停采保活〔会话活采集停〕时可进①改密度同
            // 样打断累积；就绪凭据＝会话活判据，含停采保活）
            if (mode_->isCapturing() || scanReady_.load(std::memory_order_relaxed)) {
                publishEvent(EventType::UserDefined, 120, 3);   // P-3 横幅：会话中·密度锁定
                JMW_LOG_WARN("08-DeviceManager",
                    "[DeviceManager] 菜单①体素密度：会话中防呆拒（含停采保活——改密度打断累积）");
                return;
            }
            // 261004 分辨率锁定（§3.3.3 ①补充说明）：会话曾建立（就绪过）即锁——
            // ③完成/收尾回 S2 后仍拒；仅⑤重置解锁。开扫前（未就绪过的 S2）才可设
            if (voxelLockByScan_.load(std::memory_order_relaxed)) {
                publishEvent(EventType::UserDefined, 120, 6);   // P-3 横幅：已扫描·分辨率锁定
                JMW_LOG_WARN("08-DeviceManager",
                    "[DeviceManager] 菜单①体素密度：已扫描锁定拒（开扫前才可设分辨率；⑤重置后恢复）");
                return;
            }
            menu_->apply(MenuOp::EnterAdjustSubstate);
            publishEvent(EventType::UserDefined, 110, 0);
            JMW_LOG_INFO("08-DeviceManager",
                "[DeviceManager] 菜单①进入体素密度调节子态（当前档 {}/{}/近远无关）",
                voxelLadder_.index(), static_cast<int>(voxelLadder_.steps().size()));
            break;
        case 5:                                  // ⑤重置→二次确认子态（防误触）
            menu_->apply(MenuOp::EnterConfirmSubstate);
            publishEvent(EventType::UserDefined, 110, 0);
            JMW_LOG_WARN("08-DeviceManager", "[DeviceManager] 菜单⑤进入重置确认子态（再按中键执行）");
            break;
        default: {                               // ②就绪/③完成/④后处理：执行并自动退菜单
            menu_->apply(MenuOp::ExitMenu);
            publishEvent(EventType::UserDefined, 100 + ms.cursor, 0);
            JMW_LOG_INFO("08-DeviceManager",
                "[DeviceManager] 菜单②/③/④选中：派发事件 p1={}（执行并退菜单）", 100 + ms.cursor);
            publishEvent(EventType::UserDefined, 110, 0);
            break;
        }
        }
    };
    a.cycleMode = [this, rejectNotReady] {       // 中键双击切模式：记账＋即时落地
        // 261004 矩阵 S2 拒·未就绪（此前无此拒——S2 照常记账偏离定稿矩阵）
        if (!scanReady_.load(std::memory_order_relaxed)) {
            rejectNotReady("切模式");
            return;
        }
        // 标点会话隔离（260927 用户口径）：标点扫描中双击不切面片/精细/深孔——
        // 按键只启停标点；模式切换仅在激光族会话（面片/精细/深孔）中可用。
        // （凭据就位后此处只在会话内可达——261004 审计 #8 拒因错位随之修正：
        // S2 报未就绪、标点隔离只在会话中报）
        if (lastCaptureMode_.load(std::memory_order_relaxed) ==
            Scanner::ScanMode::MarkerOnly) {
            publishEvent(EventType::UserDefined, 120, 2);   // P-3 横幅：标点会话·模式锁定
            JMW_LOG_INFO("08-DeviceManager",
                "[DeviceManager] 标点扫描会话中——切模式手势丢弃（标点只启停）");
            return;
        }
        menu_->apply(MenuOp::CycleMode);
        const auto newMode = scanModeFromMenuCursor(menu_->state().modeCursor);
        lastCaptureMode_.store(newMode, std::memory_order_relaxed);
        // P-键盘补：切模式横幅反馈（p1=117，param2=modeCursor 1/2/3）
        publishEvent(EventType::UserDefined, 117,
                     static_cast<int64_t>(menu_->state().modeCursor));
        if (mode_->isCapturing()) {
            // 采集中切模式（260927 用户口径）：N10 全参实时重发——四管掩码即时
            // 换灯（D1 口径同滑条改参）；帧级激光种类由 scanMode 随帧分派接管
            mcu_->setCaptureParams(
                effectiveN10(*params_, lastCaptureMode_.load(std::memory_order_relaxed)),
                nullptr);
            JMW_LOG_WARN("08-DeviceManager",
                "[DeviceManager] 采集中切模式：N10 全参重发 modeCursor={} → ScanMode={}"
                "（激光掩码即时生效）",
                menu_->state().modeCursor,
                static_cast<int>(lastCaptureMode_.load(std::memory_order_relaxed)));
        } else {
            JMW_LOG_INFO("08-DeviceManager",
                "[DeviceManager] 中键双击切模式：modeCursor={} → ScanMode={}（下次启采生效）",
                menu_->state().modeCursor,
                static_cast<int>(lastCaptureMode_.load(std::memory_order_relaxed)));
        }
    };
    a.emergencyStop = [this] {                   // §3.3.1 中键长按＝急停（全域免门禁）
        menu_->apply(MenuOp::CancelSubstate);    // 顺带解散子态（逃生优先于子态）
        // ── 急停全灭灯·确定性顺序（261003 间歇性不灭灯根因修复）──
        // 根因：校准灯序每帧发新 N10，急停的灭灯 N10 排写队列时可能被尚未
        // 排空的相位 N10 覆盖（MCU 收到的最后一条 N10 是带灯的相位帧）。
        // 修复：①先原子掐死相位推进＋采集标记（帧回调 CAS 必败，不再排新
        // N10）②灭灯 N10 入队 ③N11 H0 入队 ④flush 确保落线 ⑤补发一次
        // 灭灯（belt-and-suspenders——固件处理竞争时最后一条恒为全零）
        calibPhase_.store(-1, std::memory_order_relaxed);       // ① 掐死灯序推进
        if (mode_->isCapturing()) mode_->setCapturing(false);   // ① 掐死采集（防 param 重发）
        if (mcu_->isOpen()) {
            hal::CaptureParams lightsOff{};
            lightsOff.freqHz = 1;
            lightsOff.bgLight = 0;
            lightsOff.laserLevel = 0;
            lightsOff.laserT = lightsOff.laserV = lightsOff.laserC = lightsOff.laserD = lightsOff.laserE = 0;
            mcu_->setCaptureParams(lightsOff, nullptr);          // ② 灭灯 N10
            mcu_->stopScan(nullptr);                             // ③ N11 H0 停触发
            mcu_->flushWrites(2000);                             // ④ 确保落线
            mcu_->setCaptureParams(lightsOff, nullptr);          // ⑤ 补发灭灯
            mcu_->flushWrites(1000);                             //   确保落线
        }
        if (camera_ && camera_->isOpen()) camera_->stopAsyncCapture();  // 停相机流
        publishEvent(EventType::UserDefined, 120, 1);     // P-3 横幅：已急停（红底）
        JMW_LOG_WARN("08-DeviceManager", "[DeviceManager] 急停：掐相位→灭灯→停触发→flush→补灭灯→停流（确定性全灭）");
    };
    a.backToMain = [this] {                      // §3.3.1 上键长按＝一键回主界面
        menu_->apply(MenuOp::BackToMain);        // 清层/游标/子态；调节对象回默认亮度
        publishEvent(EventType::UserDefined, 110, 0);
        JMW_LOG_INFO("08-DeviceManager", "[DeviceManager] 回主界面（上键长按）：菜单/调节状态全退");
    };
    a.enterMenu = [this] {
        menu_->apply(MenuOp::EnterMenu);
        publishEvent(EventType::UserDefined, 110, 0);
    };
    a.exitMenu = [this] {
        menu_->apply(MenuOp::ExitMenu);
        publishEvent(EventType::UserDefined, 110, 0);
    };
    a.toggleDepthOfField = [this, rejectNotReady] {  // 上键双击·主界面：景深 近↔远 直切
        // 261004 矩阵 S2 拒·未就绪（景深属调节族——规则 4「调节全家只在扫描态」）
        if (!canAdjustMain()) {
            rejectNotReady("景深切换");
            return;
        }
        dof_ = Scanner::device::toggleDepthOfField(dof_);
        publishEvent(EventType::UserDefined, 114, static_cast<int64_t>(dof_));
        JMW_LOG_INFO("08-DeviceManager", "[DeviceManager] 景深切换 → {}（p1=114 事件；屏蔽区间 07/09 对接）",
                     dof_ == DepthOfField::Near ? "近" : "远");
    };
    a.switchAdjustCtx = [this, rejectNotReady] { // 左键双击·主界面：调节对象 亮度↔显示远近
        // 261004 矩阵 S2 拒·未就绪（换调节对象属调节族）
        if (!canAdjustMain()) {
            rejectNotReady("换调节对象");
            return;
        }
        menu_->apply(MenuOp::SwitchAdjustCtx);
        const bool isBrightness =
            menu_->state().adjustCtx == MenuState::AdjustCtx::Brightness;
        publishEvent(EventType::UserDefined, 110, 0);   // 菜单变化（调节对象属界面态）
        publishEvent(EventType::UserDefined,
                     isBrightness ? 115 : 116, 0);      // P-键盘补：换对象横幅反馈
        JMW_LOG_INFO("08-DeviceManager", "[DeviceManager] 换调节对象 → {}",
                     isBrightness ? "亮度" : "显示远近");
    };
    a.cursorLeft = [this] {                      // 游标移动：步进余额清
        menu_->apply(MenuOp::CursorLeft);
        menu_->takeAdjustSteps();
        publishEvent(EventType::UserDefined, 110, 0);
    };
    a.cursorRight = [this] {
        menu_->apply(MenuOp::CursorRight);
        menu_->takeAdjustSteps();
        publishEvent(EventType::UserDefined, 110, 0);
    };
    a.substateCancelled = [this] {               // ①⑤子态任意键取消→回菜单浏览态
        menu_->apply(MenuOp::CancelSubstate);
        publishEvent(EventType::UserDefined, 110, 0);
        JMW_LOG_INFO("08-DeviceManager", "[DeviceManager] 子态取消→菜单浏览态");
    };
    a.adjustUp = [this, rejectNotReady] {
        // 261004 矩阵 S2 拒·未就绪：仅主界面分支查凭据（①子态＝矩阵 S2 放行不查）
        if (menu_->state().substate != MenuState::Substate::AdjustVoxel &&
            !canAdjustMain()) {
            rejectNotReady("档位步进");
            return;
        }
        applyAdjust(+1);
    };
    a.adjustDown = [this, rejectNotReady] {
        if (menu_->state().substate != MenuState::Substate::AdjustVoxel &&
            !canAdjustMain()) {
            rejectNotReady("档位步进");
            return;
        }
        applyAdjust(-1);
    };
    a.dropped = [this](const char* why) {         // 261129：门禁拒可见——同其它拒因走红横幅
        publishEvent(EventType::UserDefined, 120, 7);
        JMW_LOG_INFO("08-DeviceManager", "[DeviceManager] 手势丢弃: {}", why);
    };
    // 门禁闭包（§3.2.3 gate(类别)·P-1 定版）：08 内部谓词＝自检期全拦；app 装配
    // 注入的全局态白名单谓词（S2/S4/S5 放行——S1/S3/S6/S7 全拦；08 不认识 10，
    // 判定归 AppContext）；未注入＝放行（单测/单机兼容）。类别维度四类同判
    // （矩阵门禁层无差异，细分归功能口），逃生类不进本闭包（KeySemantics 免问）
    semantics_ = std::make_unique<KeySemantics>(
        [this](KeyCategory) { return keyGateOpen(); },   // 261129：门禁判据与键盘掩码同源
        std::move(a));
}

void DeviceManager::applyAdjust(int dir) {
    menu_->apply(dir > 0 ? MenuOp::AdjustUp : MenuOp::AdjustDown);
    const int steps = menu_->takeAdjustSteps();   // 净步数（本拍 ±1）
    if (steps == 0) return;
    const auto st = menu_->state();
    using Sub = MenuState::Substate;
    // —— ①子态：体素密度档（p1=113 事件；07/09 融合密度消费点待对接）——
    if (st.substate == Sub::AdjustVoxel) {
        if (voxelLadder_.step(steps > 0 ? +1 : -1)) {
            publishEvent(EventType::UserDefined, 113, voxelLadder_.index());
            JMW_LOG_INFO("08-DeviceManager",
                "[DeviceManager] 体素密度档 {} → {}/{}（档值 {}mm，p1=113）",
                steps > 0 ? "上调" : "下调", voxelLadder_.index(),
                static_cast<int>(voxelLadder_.steps().size()), voxelLadder_.current());
        } else {
            JMW_LOG_INFO("08-DeviceManager", "[DeviceManager] 体素密度档已到顶/底（{}）",
                         voxelLadder_.index());
        }
        return;
    }
    // —— 主界面：按调节对象分叉（二选一恒有对象）——
    if (st.adjustCtx == MenuState::AdjustCtx::Brightness) {
        // G6 亮度梯（261002 扩 20 档）·P-6 事务化：按键步进＝requestLadderChange
        // （peek 目标档开表，两段全成才提交；到顶/底=越界静默）
        const int target = ladder_.index() + (steps > 0 ? 1 : -1);
        const int size = static_cast<int>(ladder_.ladder().size());
        if (target >= 1 && target <= size) {
            requestLadderChange(target);
        } else {
            JMW_LOG_INFO("08-DeviceManager",
                "[DeviceManager] 亮度档已到顶/底（index={}）——步进无效", ladder_.index());
        }
    } else {
        // 显示远近梯（261002 新增）：只改预览观看远近，不碰采集参数——p1=112
        // 事件驱动 03 显示端（app 消费点待接线）
        if (displayLadder_.step(steps > 0 ? +1 : -1)) {
            publishEvent(EventType::UserDefined, 112, displayLadder_.index());
            JMW_LOG_INFO("08-DeviceManager",
                "[DeviceManager] 显示远近档 {} → {}/{}（p1=112）",
                steps > 0 ? "拉远" : "拉近",
                displayLadder_.index(),
                static_cast<int>(displayLadder_.steps().size()));
        } else {
            JMW_LOG_INFO("08-DeviceManager", "[DeviceManager] 显示远近档已到顶/底（{}）",
                         displayLadder_.index());
        }
    }
}

void DeviceManager::dispatchGesture(const serial::GestureEvent& g) {
    // 261129 键盘态同步：手势到达事件（实体帧与虚拟注入同源）——p2=行×10＋手势
    //（行 U=0/L=2/R=3/M=4 与界面表盘行序一致；手势 1 短/2 双/3 长）。先于裁决发布：
    // 界面据此做按压高亮；受理与否由随后的动作事件或 120 拒因表达
    using K = serial::KeyId;
    const int row = g.key == K::Up ? 0 : g.key == K::Left ? 2 : g.key == K::Right ? 3 : 4;
    publishEvent(EventType::UserDefined, 118, row * 10 + static_cast<int>(g.gesture));
    semantics_->onGesture(g, menu_->state());   // KeySemantics 直收 MCU 已判手势（KeyManager 退役）
}

// ============================================================================
// 参数下发（ParamStore Dispatch：exposure 相机直设 / N10 组参）+ 快照双口
// ============================================================================

void DeviceManager::onParamDispatch(const std::string& key, double v, ParamStore::Done done) {
    if (key == "exposure") {
        if (camera_ && camera_->isOpen()) {
            const Result r = camera_->setExposure(v);
            done(r.success, r.success);
        } else {
            done(true, true);                     // 无相机=纯记账（真机必接相机）
        }
        return;
    }
    // N10 组参：采集中任一变更即全参重发（协议表：更新参数需重设采集参数）；
    // 空闲仅记账 done(true,false)（enterScan 时自账本组帧下发）。v2 通道发不等
    // → done(true,false)
    if (mode_->isCapturing()) {
        mcu_->setCaptureParams(effectiveN10(*params_, lastCaptureMode_.load(std::memory_order_relaxed)),
                               [done](bool ok, const std::string&) { done(ok, ok); });
    } else {
        done(true, false);
    }
}

void DeviceManager::refreshParamSnapshot() {
    std::lock_guard<std::mutex> lock(snapshotMutex_);
    for (const auto& k : paramKeys_) paramSnapshot_[k] = params_->get(k);
}

// P-6 只落档号·落盘统一口：三参投影段剔除＋四项档号段追加（亮度/显示远近/
// 体素密度/景深——设计 §7 推荐全落，重启保工作档；防抖冲刷与 close 兜底共用）
bool DeviceManager::persistLadderLedger() {
    if (!paramIo_.persist) return false;
    const int briIdx = ladder_.index();
    const int dstIdx = displayLadder_.index();
    const int voxIdx = voxelLadder_.index();
    const int dof = static_cast<int>(dof_);
    return params_->persist([&](const std::string& text) {
        std::string out;
        size_t pos = 0;
        while (pos < text.size()) {
            const size_t semi = text.find(';', pos);
            const std::string token = text.substr(
                pos, (semi == std::string::npos ? text.size() : semi) - pos);
            pos = (semi == std::string::npos) ? text.size() : semi + 1;
            const size_t eq = token.find('=');
            if (eq == std::string::npos || eq == 0) continue;
            const std::string& k = token.substr(0, eq);
            if (k == "exposure" || k == "laserLevel" || k == "bgLight" ||
                k == "brightLadder" || k == "distanceLadder" ||
                k == "voxelLadder" || k == "depthOfField")
                continue;                     // 三参投影/旧档号段（防重）剔除
            out += token + ";";
        }
        out += "brightLadder=" + std::to_string(briIdx) + ";";
        out += "distanceLadder=" + std::to_string(dstIdx) + ";";
        out += "voxelLadder=" + std::to_string(voxIdx) + ";";
        out += "depthOfField=" + std::to_string(dof) + ";";
        return paramIo_.persist(out);
    });
}

// G7 落盘拍尾冲刷（260927 补缺口）：脏账静默 ≥2s → persist；成功清脏，失败保脏
// 下拍重试（I/O 毛刺自愈）。无注入（测试）＝恒直返
void DeviceManager::persistParamsIfDue(int64_t nowMs_) {
    if (!paramIo_.persist || !paramDirty_) return;
    if (nowMs_ - paramLastChangeMs_ < 2000) return;   // 防抖窗内（连调不逐拍写盘）
    if (persistLadderLedger()) {
        paramDirty_ = false;
        JMW_LOG_INFO("08-DeviceManager", "[DeviceManager] 参数档已落盘（防抖 2s 冲刷·档号制）");
    } else {
        JMW_LOG_WARN("08-DeviceManager", "[DeviceManager] 参数档落盘失败——保脏下拍重试");
    }
}

ParamEntry DeviceManager::getParam(const std::string& key) const {
    std::lock_guard<std::mutex> lock(snapshotMutex_);
    const auto it = paramSnapshot_.find(key);
    return (it != paramSnapshot_.end()) ? it->second : ParamEntry{};   // 未登记→0/false
}

void DeviceManager::setParam(const std::string& key, double v, ParamEntry::Source src) {
    post([this, key, v, src] { params_->setValue(key, v, src); });
}

// ============================================================================
// 观测 / 相机薄转发（统一编队：返回值=前置检查）
// ============================================================================

bool DeviceManager::isDeviceReady() const {
    if (!mcu_->isOpen()) return false;
    if (!camFactory_) return true;                 // 未配相机=只看 MCU
    return camera_ && camera_->isOpen();
}

serial::TempFrame DeviceManager::getLastTemperatures() const {
    std::lock_guard<std::mutex> lock(tempSnapMtx_);
    return tempSnap_;                           // 快照（logicTick 末刷新——拍后读即最新）
}

bool DeviceManager::isCapturing() const { return mode_->isCapturing(); }
DeviceMode DeviceManager::mode() const { return mode_->mode(); }
MenuState DeviceManager::menuState() const {
    std::lock_guard<std::mutex> lock(menuSnapMtx_);
    return menuSnap_;                           // 快照（logicTick 末刷新——拍后读即最新）
}

bool DeviceManager::isCameraOpen() const { return camera_ && camera_->isOpen(); }

Result DeviceManager::setCameraExposure(double ms) {
    if (!camera_) return Result::fail("未配置相机");   // 前置检查同步；动作编队
    post([this, ms] {
        if (camera_ && camera_->isOpen()) camera_->setExposure(ms);
    });
    return Result::ok("已编队");
}

Result DeviceManager::setCameraContrast(int leftValue, int rightValue) {
    if (!camera_) return Result::fail("未配置相机");
    post([this, leftValue, rightValue] {
        if (camera_ && camera_->isOpen()) camera_->setContrast(leftValue, rightValue);
    });
    return Result::ok("已编队");
}

Result DeviceManager::setCameraResolution(int width, int height) {
    if (!camera_) return Result::fail("未配置相机");
    if (width <= 0 || height <= 0) return Result::fail("分辨率非法");
    // 记账为待生效（open 重开应用）；采集中不变 ROI（抖动扰流，停采/重开生效）
    m_pendingResW_.store(width, std::memory_order_release);
    m_pendingResH_.store(height, std::memory_order_release);
    post([this, width, height] {
        if (camera_ && camera_->isOpen() && !isCapturing())
            camera_->setResolution(width, height);   // 未采集中立即生效
    });
    return Result::ok("已编队");
}

Result DeviceManager::startFrameStream(hal::FrameCallback cb) {
    if (!camera_ || !camera_->isOpen()) return Result::fail("相机未就绪");
    post([this, cb = std::move(cb)]() mutable {
        // 帧出口包一层计数（帧率测量归 08——封装性：计数在设备管理层，上层只读）
        frameCb_ = [this, userCb = std::move(cb)](const hal::StereoFrame& f) {
            const auto now = std::chrono::steady_clock::now();
            const uint64_t cnt = m_rxCnt_.fetch_add(1, std::memory_order_relaxed) + 1;
            if (m_lastFpsTick_.time_since_epoch().count() == 0) {
                m_lastFpsTick_ = now;
            } else if (now - m_lastFpsTick_ >= std::chrono::seconds(1)) {
                const double sec =
                    std::chrono::duration<double>(now - m_lastFpsTick_).count();
                m_measuredFps.store(sec > 0 ? static_cast<int>(cnt / sec) : 0,
                                    std::memory_order_relaxed);
                m_rxCnt_.store(0, std::memory_order_relaxed);
                m_lastFpsTick_ = now;
            }
            // 261002 用户标定五态灯序（全自动一态一帧）：帧打点当前相位＋切下一态
            // （N10 经编队落逻辑线程）。节奏由 calibPhaseParams 自动钳 H≤20Hz：
            // 切灯落线（~10ms）恒先于下一触发（50ms），帧-灯型不错位。
            // 推进用 CAS（261002 修复"停不住"竞态）：M 键停采存 -1 与帧侧"读旧
            // 相位→存下一相"交错时，帧侧会把 -1 覆写回有效相位→投递的 N10 排到
            // N11 H0 之后＝N10 重新启采（用户实测偶发"再点 M 停不下"根因）。
            // CAS 失败（相位已被停采置 -1）即放弃本帧推进，不再发 N10
            hal::StereoFrame out = f;
            // 261109 帧温同步打点（随帧进一切环形缓冲区/会话环）：MCU 末帧温度互斥
            // 快照首路（ts>0 才有效）；-1=未收到温度帧（消费方回退缺省档）
            {
                const serial::TempFrame tf = getLastTemperatures();
                out.tempC = (tf.ts > 0) ? tf.celsius[0] : -1.0;
                out.tempTs = tf.ts;
            }
            int phase = calibPhase_.load(std::memory_order_relaxed);
            if (phase >= 0 && calibTwoFrame_.load(std::memory_order_relaxed)) {
                // 261128 两帧制（客户端标定会话开启）：每相位首帧＝settle（N10 刚落线、
                // 灯未稳）——不投递、不推进；次帧为数据帧。50Hz 单帧制实测切灯落线晚于
                // 下一触发脉冲致帧-灯型错位（沙盒 261122 真机实证）
                if (calibSubFrame_.exchange(0, std::memory_order_relaxed) == 1)
                    return;
                calibSubFrame_.store(1, std::memory_order_relaxed);   // 下一相位首帧为 settle
            }
            if (phase >= 0) {
                out.lightPhase = phase;
                const int next = (phase + 1) % 5;
                if (calibPhase_.compare_exchange_strong(phase, next,
                                                        std::memory_order_relaxed)) {
                    post([this, next] {
                        if (calibPhase_.load(std::memory_order_relaxed) >= 0 &&
                            mcu_->isOpen())
                            mcu_->setCaptureParams(calibPhaseParams(*params_, next, calibProfile_), nullptr);
                    });
                }
            }
            userCb(out);      // 转发上层回调
        };
        if (camera_ && camera_->isOpen()) camera_->startAsyncCapture(frameCb_);
    });
    return Result::ok("已编队");
}

Result DeviceManager::stopFrameStream() {
    if (!camera_ || !camera_->isOpen()) return Result::fail("相机未就绪");
    post([this] {
        if (camera_ && camera_->isOpen()) camera_->stopAsyncCapture();
    });
    return Result::ok("已编队");
}

// ============================================================================
// 温度双警（D-T13 #3/#4；onTemp 回调内即逻辑线程，无跨线程）
// ============================================================================

void DeviceManager::checkTempFaults(const serial::TempFrame& t) {
    const int n = std::min<int>(t.channels, 4);
    // #3 爆表：任一路 >tempMaxC → 边沿一次；全路回落 ≤ 限清锚
    bool over = false;
    for (int i = 0; i < n; ++i)
        if (t.celsius[i] > cfg_.tempMaxC) over = true;
    if (over && !tempHotLatched_) {
        tempHotLatched_ = true;
        std::string d;
        for (int i = 0; i < n; ++i)
            if (t.celsius[i] > cfg_.tempMaxC)
                d += " 路" + std::to_string(i) + "=" + std::to_string(t.celsius[i]) + "C";
        publishFault(code(DevFault::TempOverMax),
                     "温度爆表(>" + std::to_string(cfg_.tempMaxC) + "C):" + d);
    } else if (!over) {
        tempHotLatched_ = false;                // 全路回落清锚
    }
    // #4 乱跳：相邻 T 帧同路 |Δ| 超 tempSpikeAbsC（绝对钳大跳）或 速率超 tempSpikeC ℃/s
    //（双阈值——速率灵敏、绝对防量化；任一命中→边沿一次；次帧平稳清锚）
    //（dt 下钳 1ms：同拍连注两帧按 1ms 算——速率档测试回灌口径；绝对档不受 dt 影响）
    if (prevTempsValid_) {
        const int pn = std::min<int>(prevTemps_.channels, 4);
        const int64_t dtMs =
            std::max<int64_t>(1, static_cast<int64_t>(t.ts) - static_cast<int64_t>(prevTemps_.ts));
        bool spiky = false;
        double worst = 0.0;         // 峰值速率（绝对档仅置位，报文带差量）
        double worstAbs = 0.0;      // 峰值绝对差
        for (int i = 0; i < n && i < pn; ++i) {
            const double d = std::abs(t.celsius[i] - prevTemps_.celsius[i]);
            const double rate = d * 1000.0 / static_cast<double>(dtMs);
            if (rate > cfg_.tempSpikeC) {
                spiky = true;
                worst = std::max(worst, rate);
            }
            if (d > cfg_.tempSpikeAbsC) {
                spiky = true;
                worstAbs = std::max(worstAbs, d);
            }
        }
        if (spiky && !tempSpikeLatched_) {
            tempSpikeLatched_ = true;
            std::string msg = "温度乱跳: ";
            if (worst > 0.0) msg += "峰值速率 " + std::to_string(worst) + "C/s";
            if (worst > 0.0 && worstAbs > 0.0) msg += "，";
            if (worstAbs > 0.0) msg += "峰值差 " + std::to_string(worstAbs) + "C";
            publishFault(code(DevFault::TempSpike), msg);
        } else if (!spiky) {
            tempSpikeLatched_ = false;          // 次帧平稳清锚
        }
    }
    prevTemps_ = t;
    prevTempsValid_ = true;
}

// ============================================================================
// 事件出口
// ============================================================================

void DeviceManager::publishFault(int64_t code, const std::string& detail) {
    JMW_LOG_WARN("08-DeviceManager", "[DeviceManager] Fault code={:#06x} {}", code, detail);
    if (!bus_) return;
    Event e;
    e.type = EventType::FaultOccurred;
    e.sourceId = 8;                                // 08 模块来源标识
    // FaultOccurred 统一契约：sourceId=模块源、param1=severity、param2=码
    // （08 故障均为 Error 级——对齐 10 FaultHandler 订阅语义 2026-09-20）
    e.param1 = static_cast<int64_t>(Scanner::FaultSeverity::Error);
    e.param2 = code;
    e.timestamp = static_cast<TimestampMs>(nowMs());
    bus_->publish(e);
}

void DeviceManager::publishEvent(EventType t, int64_t p1, int64_t p2) {
    if (!bus_) return;
    Event e;
    e.type = t;
    e.sourceId = 8;
    e.param1 = p1;
    e.param2 = p2;
    e.timestamp = static_cast<TimestampMs>(nowMs());
    bus_->publish(e);
}

} // namespace Scanner::device
