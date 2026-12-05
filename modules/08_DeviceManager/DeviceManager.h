#pragma once
// ============================================================================
// DeviceManager.h — 设备管理门面 + 逻辑线程（D-T12b；设计方案 §4 五增量）
//
// 组合根：MCUDriver/KeySemantics/MenuLogic/ParamStore/WarmupSequence/
// ModeController 全 unique_ptr 内部持有（铁规：不漏零件指针/类型——对外只出值
// 类型与薄转发；MCUDriver/KeySemantics 仅前向声明）。门禁回调注入不反链 07/10
// （GateQuery 只进不出）。
//
// 线程纪律（Critical #1 修正，设计 §6.1「切模式经队列转逻辑线程执行」）：
//   - 无锁零件（CommandChannel 表/ParamStore map/MenuLogic/Warmup）
//     单一属主=逻辑线程；门面一切变异入口经 post() 任务队列编队（mutex+deque，
//     容量 64 满丢新+warn），logicTick 开头排空执行；manualTick 模式下测试
//     调 logicTick 即驱动。
//   - 同步返回值口径：门禁检查（ModeController::request——atomic 读+gate 回调，
//     gate 回调的线程安全性由 app 保证）在调用方线程同步做，拒→不入队同步
//     返回 fail；过→命令组编队执行，返回 request 结果（组成败异步经
//     Fault/StateChanged 观测）。相机三口的返回值=前置检查（无相机同步 fail，
//     实际动作编队异步）。
//   - open() 特例：N12Z1 在起逻辑线程**前**发（ACK 经 rx 线程入环，逻辑线程
//     pump 消化）；close() 特例：停线程后余任务丢弃（退出场景不保送）。
//   - 参数双口：getParam 读互斥保护快照（logicTick 每拍全量拷≤6 项）；
//     setParam 编队调账本 setValue。params() 引用出口已删（跨线程直调=竞态）。
//     menuState()/getLastTemperatures() 同款互斥快照（logicTick 末统一刷新——
//     快照语义：拍后读即最新）。
//
// 逻辑线程一拍（logicTick，!manualTick 时 10ms 循环）：
//   drain 任务队列 → pump 上行环（G01 手势/温度/S 状态/Ack 对账——手势已在
//   MCU 判定，pump 直喂 KeySemantics：KeyManager 退役）→ CommandChannel
//   对账 tick（经 MCUDriver::channelTick——S-T5 口径：pump 不调 tick，归本类驱动）
//   → Warmup tick → v2 温度断流兜底 → 故障巡检（相机掉线边沿/串口无声/手势环溢/
//   seq 跳变——D-T13 §6.2；温度双警在 onTemp 回调内）→ 参数快照。
// 切模式 = 命令组步链（sendSeq：前一条 ACK 完成回调里发下一条；任一步 3 败
// 整组短路+Fault）；组成功回调才擦板（ModeController「命令成功后才落板」）。
// Fault 出口统一 publishFault：EventBus FaultOccurred + spdlog warn；码表=DevFault
//（§6.2 十类 → 8 码：#7≡#8 ACK 3 败同源并入 0x0807、#2≡#10 心跳同源并入 0x0802）。
//
// 口径裁定（D-T12b，未见计划明文的细节）：
//   - ctor 第 5 参 serialWriteOverride：MCUDriver 测试缝透传（std::function 直传，
//     不泄 MCUDriver 类型；产线空=真串口）；
//   - testInjectRaw：门面级测试缝（等价 rx 线程收到原始字节——MockMcu 回灌 ACK）；
//   - menuSelect ③/④ 出口：EventBus UserDefined（param1=3/4）——**待 base 增
//     专用事件类型（人工过会后改）**；app 订阅派工作流，门面只广播；①/② 仅
//     日志（modeCursor 账本为准）；
//   - 模式落板广播：EventBus StateChanged（param1=新态，替代直接 onChange 出口）；
//   - ParamStore onParamChanged → EventBus UserDefined（param1=参数索引=specs
//     登记序号，sourceId=8 标 08 来源）；
//   - 按键门禁（KeySemantics gate）= !isCapturing（M1：采集态菜单/模式/调节键
//     丢弃；启停键不问门禁）；
//   - N10 组参 Dispatch：采集中全参重发；空闲仅记账 done(true,false)（采集
//     组链 enterScan/startCapture 时自账本组帧下发）；exposure 相机直设，
//     无相机=纯记账 done(true,true)；
//   - v2 温度兜底周期 1200ms（发后重臂），首个 T 帧到达后才武装。
// ============================================================================

#include "IScannerCamera.h"
#include "MenuLogic.h"        // MenuState（menuState 返回值）
#include "ModeController.h"   // DeviceMode（mode 返回值）
#include "ParamStore.h"       // ParamEntry（getParam 返回值）
#include "WarmupSequence.h"   // WarmupConfig（DeviceConfig 值成员）
#include "base/EventBus.h"
#include "base/types.h"
#include "serial/FrameCodec.h"
#include "serial/McuFrame.h"  // TempFrame（getLastTemperatures 返回值）
#include "PresetLadder.h"     // G6 档位梯（Brightness 调节上下文的三参组合步进）

#include <atomic>
#include <chrono>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace Scanner::device {

class MCUDriver;      // 子零件仅前向声明（铁规：不漏零件类型）
class KeySemantics;

// —— Fault 码表（D-T13；设计方案 §6.2 十类事故 → 8 码，#7≡#8、#2≡#10 合并）——
// 边沿纪律：每类记「上次触发锚」，恢复（心跳到帧/温度回落/相机重开）清锚允许
// 再触发——防爆屏；FaultOccurred 事件 param1=码（sourceId=8）。§6.2「只报不动手」。
enum class DevFault : int64_t {
    CameraLost      = 0x0801,  // #1 相机掉线：任意时刻 isOpen 翻 false 边沿（原开过
                               //     才算；不限采集中；只报不停手）
    SerialSilent    = 0x0802,  // #2≡#10 串口无声=通讯心跳丢失（同源合并）：收到过帧
                               //     （lastRx>0）后停更超 heartbeatTimeoutMs；帧到清锚
    TempOverMax     = 0x0803,  // #3 温度爆表：任一路 >tempMaxC；全路回落清锚
    TempSpike       = 0x0804,  // #4 温度乱跳：相邻 T 帧同路 |Δ|/Δt>tempSpikeC ℃/s；
                               //     次帧平稳清锚
    WarmupTimeout   = 0x0805,  // #5 预热超时：WarmupSequence onTimeout（只报不停加热）
    KeyRingOverflow = 0x0806,  // #6 按键队列挤爆：G01 手势环满丢新计数增长（事件型；
                               //     260831 协议 K 原始链停用，源改 G01 手势环）
    CmdNoAck        = 0x0807,  // #7≡#8 命令无应答（含 ACK 重传 3 败——v3 下同源合并）：
                               //     单发/组链中段/自检/加热命令的 3 败收口均归此码，
                               //     detail 串区分命令名
    SeqGap          = 0x0808,  // #9 帧计数对账丢帧：G03 触发计数跳变对账计数每拍增量
                           //      ≥seqGapWarn（260831 协议改 G03 S 计数源——原 T-seq 跳变弃）
    // —— 表外既有路径（T12b 占位码 0x0801-0x0807 让位重排至 0x081x 开机段）——
    CameraOpenFail  = 0x0810,  // open 一条龙相机打开失败（同步倒序关）
    McuOpenFail     = 0x0811,  // open 一条龙 MCU 串口打开失败（同步倒序关）
};

struct DeviceConfig {
    std::string serialPort;
    int baud = 115200;
    // v2=固件现状（v3 仅为 PC 侧方案定案，固件未实现——串口通讯可靠约定.md §实施路径）；
    // 固件升 v3 后改回 V3（reliable/ACK/CRC 链路自动启用）
    serial::FrameCodec::Version protocol = serial::FrameCodec::Version::V2;
    int ackTimeoutMs = 100;
    WarmupConfig warmup{};
    bool manualTick = false;      // 测试：不起逻辑线程，logicTick() 手动驱动
    // —— D-T13 故障巡检阈值（§6.2；产线默认值，测试可注入小值换快用例）——
    int heartbeatTimeoutMs = 10000;  // 串口无声（#2/#10）：距末帧超此值报 0x0802
    double tempMaxC = 60.0;          // 温度爆表（#3）：任一路超此值报 0x0803
    double tempSpikeC = 2.0;         // 温度乱跳（#4）：同路相邻 T 帧速率超此 ℃/s 报 0x0804
    double tempSpikeAbsC = 10.0;     // 温度乱跳（#4）第二判据：同路相邻 T 帧绝对差值超此 ℃
                                 //     即报（双阈值——速率灵敏、绝对钳大跳，任一命中）
    int seqGapWarn = 5;              // 帧计数对账（#9）：G03 触发计数跳变丢帧数每拍增量
                                 //     超此值报 0x0808（260831 改 G03 S 计数源）
};

class DeviceManager {
public:
    using GateQuery = std::function<Result(const std::string& op)>;
    using CameraFactory = std::function<std::unique_ptr<hal::IScannerCamera>()>;
    // 串口写测试缝（MCUDriver 透传；std::function 直传不泄子零件类型）
    using SerialWriteOverride = std::function<bool(const std::string& frameBytes)>;

    // 参数档 IO（G7 落盘·260927 补缺口）：组合根注入文件读写——08 不做文件 IO；
    // 空=不落盘（测试口径）。防抖 2s＋close 兜底归 DeviceManager（见 logicTick ⑩）
    struct ParamIo {
        std::function<std::string()> load;                  // 读档（空串=无档）
        std::function<bool(const std::string&)> persist;    // 落盘（"key=value;..."）
    };
    DeviceManager(DeviceConfig cfg, GateQuery gate, infra::EventBus* bus,
                  CameraFactory camFactory = nullptr,
                  SerialWriteOverride serialWriteOverride = nullptr,
                  ParamIo paramIo = {},
                  std::vector<double> brightnessExposureMs = {},
                   std::vector<double> brightnessLaserLevel = {},
                   std::vector<double> brightnessBgLight = {});   // 261004 曝光档值表
                                                                    // （20 元——camera.json
                                                                    // brightnessLadder.exposureMs
                                                                    // 注入；空=内置均匀 0.5~5）
    ~DeviceManager();
    DeviceManager(const DeviceManager&) = delete;
    DeviceManager& operator=(const DeviceManager&) = delete;

    // —— 开闭（open 一条龙：相机→MCU→上行接线→参数装载+快照→N12Z1→逻辑线程→
    //    DeviceConnected；任一同步步败：倒序关已开+Fault+fail）——
    Result open();
    Result close();

    // —— 切模式三口令（门禁调用方线程同步判；过→命令组编队逻辑线程执行，
    //    组成功回调才擦板；返回 request 结果）——
    Result enterCalibration();
    Result enterScan();
    Result toIdle();

    // —— 预热（N14 T<目标> + WarmupSequence 看火；稳/超时 done 恰一次、逻辑
    //    线程触发；超时不停加热——停止机制待协议方 §8-13）——
    void startWarmup(int targetC, std::function<void(bool stable)> done);

    // 启动自检（软件开起跑一次，open 成功后由 app 调）：下位机回环（N10 闪灯验证）
    // + 相机开流收帧验证。全程 post 编队跑逻辑线程（已持串口写权）；report 每项
    // 回投（逻辑线程回调——app 侧自行转发 UI 线程）。灯验证=亮(账本值)→等回显→
    // 闪亮 800ms→熄(B0/L0)。key："mcuLink" / "bgLight" / "laser" / "camera"
    void startupSelfCheck(std::function<void(const std::string&, bool)> report);

    // 串口收发监听透传（MCUDriver wireTap；调试弹窗用——open 前设置以捕获探测帧）
    void setWireTap(std::function<void(bool tx, const std::string& data)> tap);

    // —— 观测 ——
    bool isDeviceReady() const;                 // 相机开+MCU 开（无相机工厂=只看 MCU）
    serial::TempFrame getLastTemperatures() const;
    bool isCapturing() const;                   // 采集子态真相源（ModeController 黑板）
    DeviceMode mode() const;                    // 模式黑板快照（UI/测试）
    Scanner::ScanMode captureMode() const {     // 当前采集 ScanMode（四管掩码真相源；
        return lastCaptureMode_.load(std::memory_order_relaxed);   // 原子——任意线程可读，
    }                                                               // app 帧回调随帧透传给 07）
    MenuState menuState() const;                // 菜单账本快照（UI 常显）
    /// 亮度梯初始档——仅在账本无档号时作构造缺省（首次运行）。档位本身是【设置】：账本
    /// config/device_params.txt 的 brightLadder（界面/按键调一次即记住），启动与每次扫描会话
    /// 都沿用账本档位（261205 用户定「变成设置」：主程序新启会话强制套推荐档的预设已撤）。
    /// 历史：261003 定版 10（匹配标定采集条件）→ 261107 改 3（下午环境光下 10 过曝）
    /// → 261205 上午现场改 7 → 当日退回 3（7 档＝曝光 1.4ms/激光 38/补光 13 对白色亮面
    /// 近距物体过曝：左相机 35% 像素饱和、激光线与标志点均提不出，现场裁定「退回 3」）。
    static constexpr int kDefaultBrightnessLadder = 3;
    int presetLadderIndex() const { return ladderIndexSnap_.load(std::memory_order_relaxed); }
    int presetLadderSize() const { return ladderSizeSnap_.load(std::memory_order_relaxed); }
    /// 261002 档位四快照（UI 档位面板读——显示远近/体素密度/景深；快照随
    /// logicTick 同拍刷新，跨线程无锁读）
    int distanceLadderIndex() const { return distanceIdxSnap_.load(std::memory_order_relaxed); }
    int distanceLadderSize() const { return distanceSizeSnap_.load(std::memory_order_relaxed); }
    int voxelLadderIndex() const { return voxelIdxSnap_.load(std::memory_order_relaxed); }
    int voxelLadderSize() const { return voxelSizeSnap_.load(std::memory_order_relaxed); }
    /// P-4 体素档值快照（mm 反比密度——档值即体素尺寸；02 会话启动消费）
    double voxelLadderValue() const { return voxelValSnap_.load(std::memory_order_relaxed); }
    int depthOfField() const { return dofSnap_.load(std::memory_order_relaxed); }  // 0=近 1=远
    //（260927 键控回显：状态栏「调节 档2/3」——logicTick 末随菜单快照刷新）

    // —— 相机薄转发（统一编队：返回值=前置检查，实际动作逻辑线程异步执行）——
    bool isCameraOpen() const;
    Result setCameraExposure(double ms);
    Result setCameraContrast(int leftValue, int rightValue);  // 对比度·左右分置（软件端
                                              // 增强；0=直通。启动默认值自 camera.json
                                              // "contrastLeft"/"contrastRight" 由 app 装载）
    Result setCameraResolution(int width, int height);
    Result startFrameStream(hal::FrameCallback cb);
    Result stopFrameStream();

    // —— 采集启停（N10(七参·模式掩码)→FLUSH→开流 / N11H0；不切模式；幂等：黑板
    //    同值直返；编队执行——调用后需一拍 logicTick 落地下行帧。A-T17 修复：采集链
    //    编排改命令组补 N10（原仅 N11H1——真机 MCU 以默认参数跑、UI 滑条死控件）。
    //    灯型按 ScanMode 映射四管掩码（协议 260831 定版）：A=T0V0C0D0+L0+B40 /
    //    B(缺省)=T1V1 / 精细=D管 / 深孔=C管；采集期参数变更重发同样生效
    void startCapture(Scanner::ScanMode mode = Scanner::ScanMode::MarkerPlusLaser);
    void setCaptureMode(Scanner::ScanMode mode);   // 只设采集模式不启采（260927 就绪
                                                   // 流程：UI 选模式备好→设备 M 键才
                                                   // N10/N11H1 开扫——captureToggle 消费）
    void setDeviceLed(int s1to4);                  // G8 设备指示灯（N14 S1-S4；app 随状态
                                                   // 机/故障下发——去重后编队，未开门直返）
    void stopCapture();
    /// 实测相机帧率（配对交付差分 1s 窗口——帧回调链内计数，UI 只读）
    int measuredCameraFps() const { return m_measuredFps.load(std::memory_order_relaxed); }

    // —— 灯光直控（用户按钮直调；编队逻辑线程执行，不启停采集）——
    /// N10 灯字段即时生效：基线=面片灯型（V1C1+账本 B/L，261002 临时测试机管语义），bgOn/laserOn=false 置 0
    void setLights(bool bgOn, bool laserOn);

    // —— 用户标定五态灯序（261002 用户口径：补光无激光→左斜→右斜→精细→深孔，
    //    全自动循环——一种状态拍一帧即换下一状态，软件逐态切灯）——帧逐帧打点
    //    lightPhase 供消费方按灯型分派 ——
    /// 启动（编队执行）：相机先布防→发补光态 N10（单帧启采）→落黑板；此后每交付
    /// 一帧切下一态。H 自动钳 ≤20Hz（切灯落线先于下一触发，帧-灯型不错位），
    /// 无需用户调滑条；退出后常规启采自回账本 H
    void startCalibLightCycle();
    /// 停止灯序（stopCapture 亦自动退出；N11 H0 收口灭灯）
    void stopCalibLightCycle();
    /// 标定采集布防（261002 用户口径：点「校准设备」布防→设备 M 键开拍→五态灯序
    /// 自动循环；再按 M 停）。armed 时 M 键启采分流进灯序而非常规模式掩码；
    /// startCapture(mode) 显式启采/扫描会话布防自动撤防
    void setCalibCaptureArmed(bool on);
    /// 261128 标定灯序两帧制（客户端标定会话显式开启；缺省关＝旧行为逐帧不变）：
    /// 每相位 2 帧——首帧为 settle（N10 刚落线、灯未稳）不投递不推进，次帧为数据帧。
    /// 依据：50Hz 单帧制实测灯态晚于触发脉冲（沙盒 261122 真机实证：激光帧无激光、
    /// p0 过渡帧 ~18% 失败）。须在 startCalibLightCycle 前设置；stop 后保持
    void setCalibTwoFrameMode(bool on);
    // 261128 客户端标定采集档（标定专用灯/曝光——沙盒真机验证口径 261122/261123）：
    // 标记相位补光 B60、激光相位补光关死 B0、曝光 0.4ms；激光亮度仍取账本值
    //（标定激光亮度＝实扫档位）。缺省 active=false＝旧行为逐帧不变。
    // 261129 增增益临时覆盖 gainDbL/gainDbR（dB，Gain 浮点特性，左右分置）——主程序开相机时
    // 固定 10dB（扫描需要），实测把反光圆片顶到 100% 饱和（峰值 255、半径虚大 ~2px）；沙盒采集
    // 工具不设增益（上电默认≈0dB）同一曝光/补光下圆片峰值 213/169 不饱和。真机实测（261129 两站）
    // 0dB 下右相机合格（饱和 0.005、峰值 199）、左相机仍偏亮 ~20%（饱和 0.49、峰值 254），而右
    // 相机激光线是全链最暗处不可再降——故左右分置。<0＝该侧不改增益。
    struct CalibLightProfile {
        bool active = false;
        int markerFill = 60;       // 相位 0（补光/标记帧）补光亮度 B
        int laserPhaseFill = 0;    // 激光相位补光亮度 B（0＝关死：残留补光淹没激光线）
        double exposureMs = 0.4;   // 标定曝光 ms（≤0＝不改曝光）
        double gainDbL = -1.0;     // 左相机标定增益 dB（<0＝不改；≥0＝临时覆盖，退出恢复启用前的值）
        double gainDbR = -1.0;     // 右相机标定增益 dB（同上）。注意：负值是「不改」的哨兵，相机
                                    // Gain 下限即 0dB——不能用负增益进一步调暗（261129 −2 被当「不改」）
    };
    /// 设置标定采集档（编队逻辑线程）。active=true：曝光经相机直设**临时覆盖**
    ///（不写 ParamStore——账本/档号落盘零污染），灯序各相位补光按档分置；active=false：
    /// 灯序回账本补光、曝光恢复账本值。须先于 startCalibLightCycle 设置；扫描启采
    ///（startCaptureOnLogic）自动退出本档（防呆兜底）
    void setCalibLightProfile(const CalibLightProfile& p);
    /// P-1 全局态门禁注入（261002 按键域 §3.2.3）：注入「当前全局态允许按键吗」
    /// 谓词（false＝四类键全拦丢弃，逃生类不受影响）。⚠ 装配期调用（open 前，
    /// 与 setProtocolVersion 同约定——逻辑线程并发调用闭包有数据竞争）
    void setKeyStateGate(std::function<bool()> ok);
    /// 261004 矩阵对齐·就绪凭据（设计 §3.2.5 规则 9：app 调就绪置位、收尾/重置/
    /// 装配失败清位）。凭据＝「扫描会话已就绪（arm 成功后～会话终止前）」——
    /// 08 不认识 10 态，凭据即 S4/S5（会话活，含停采保活）与 S2（待机）的判别。
    /// 按键侧四个功能口以它拒 S2（启停/切模式/调节族/景深——p1=120,4 未就绪）；
    /// ①防呆以它扩到停采保活；UI 三参写口（setBrightnessLadderIndex 等）不查
    /// 凭据——261004 用户裁定：待机 UI 可调三参、按键不可调
    void setScanReady(bool ready);
    /// 就绪凭据快照（键盘态同步/测试用）
    bool isScanReady() const { return scanReady_.load(std::memory_order_relaxed); }
    /// P-5 亮度档写入口（261002 §3.4 UI 预设档滑条）：UI 换档请求＝与按键左右
    /// 键同一把梯同一本账（post 编队逻辑线程执行；越界忽略；同档不重发）
    void setBrightnessLadderIndex(int idx);
    /// P-分辨率 体素密度档写入口（UI 滑条＝与菜单①同梯同账；仅待机可调——
    /// 扫描中调用＝防呆拒同按键侧；post 编队逻辑线程执行）
    void setVoxelLadderIndex(int idx);
    /// 当前灯序相位（-1=未在跑；0=补光/1=左斜/2=右斜/3=精细/4=深孔）
    int calibLightPhase() const { return calibPhase_.load(std::memory_order_relaxed); }
    /// P-键盘：标定采集布防快照（校准设备布防后 true——键盘态同步用）
    bool isCalibCaptureArmed() const { return calibArmed_.load(std::memory_order_relaxed); }

    // —— 打光场景封装（灯型三态；N10 即时生效，组合语义见各自注释）——
    /// 只打补光灯（标志点扫描 A 模式）：B=账本值，激光管全关
    void lightsBgOnly();
    /// 打补光灯＋左右斜激光线（面片扫描 B 模式）：B/L=账本值；V1C1 交叉激光
    ///（交替打两族线归固件帧序，261002 临时测试机管语义）
    void lightsBgAndCrossLaser();
    /// 全灭（补光/激光全关；等价 close 前收口语义）
    void lightsAllOff();

    // —— 参数双口（Critical #1：账本归逻辑线程，引用出口已删）——
    ParamEntry getParam(const std::string& key) const;   // 互斥快照读（≤6 项轻拷）
    void setParam(const std::string& key, double v, ParamEntry::Source src);  // 编队 setValue

    void logicTick();                           // 逻辑线程主体一拍（manualTick 下测试驱动）
    void testInjectRaw(const std::string& frameBytes);   // 测试缝：等价 rx 收到原始字节
    void testInjectTextLine(const std::string& line);    // 测试缝：等价 rx 收到裸文本行（v2 G01）

private:
    // 与 hal::IMCU::DoneCb 结构一致的下行命令完成回调（不经 IMCU.h——不泄子零件头）
    using McuDone = std::function<void(bool ok, const std::string& payload)>;
    struct SeqStep {                            // 命令组一步：描述 + 发送器
        std::string desc;
        std::function<void(McuDone)> send;
    };

    void logicLoop();                           // 10ms 循环调 logicTick
    void post(std::function<void()> task);      // 跨线程编队（容量 64 满丢新+warn）

    // —— 启动自检状态机（逻辑线程私有；logicTick 每 10ms 驱动，无阻塞等待——
    //    原 sleep 版堵逻辑线程 ~2.7s，用户按钮全排队=“点了没反应”）——
    struct SelfCheckSm {
        int stage = -1;                          // -1 闲 / 0 等N10回显 / 1 闪亮保持 / 2 相机收帧
        int64_t stageStartMs = 0;
        std::string expectEcho;                  // 期望回显载荷（N10 全参帧）
        std::function<void(const std::string&, bool)> report;
        std::atomic<int>  frames{0};             // 相机验证帧计数（相机回调线程写）
        std::atomic<bool> frameValid{false};     // 双目图非空凭据
    } selfCheck_;
    void selfCheckTick(int64_t nowMs_);       // logicTick 末驱动（单次 µs 级；名避让 nowMs()）
    //（链路自动恢复已撤——260927 用户口径：只用时间戳直配（CameraControl 方案B），
    //  不再「检测丢帧→停扫重启对齐帧」；A 方案实现留档 git aaad29c，回退 WARN 观测仍在）

    std::mutex openMtx_;                         // open/close 串行化（启动后台线程与
                                                // ScannerWindow 设备线程可能并发 open）
    void drainPosts();                          // logicTick 开头排空（逻辑线程属主）
    void checkTempFaults(const serial::TempFrame& t);  // 温度双警 0x0803/0x0804（onTemp 内）
    void publishFault(int64_t code, const std::string& detail);
    void publishEvent(EventType t, int64_t p1, int64_t p2);
    void dispatchGesture(const serial::GestureEvent&);
    void buildKeyActions();                     // KeySemActions 11 出口的接线
    // —— 261129 键盘态同步（docs/plans/2026-11-29-实体键与虚拟键状态同步-design.md §3.1）——
    // 受理判据＝单一事实源：buildKeyActions 的动作 lambda（真受理/拒）与 keypadMask
    //（界面灰化依据）共用，改判据只改一处。全部逻辑线程属主（lambda 在 pump 内跑、
    // 掩码在 logicTick 末算），只读原子量/黑板，不变异
    bool keyGateOpen() const;            // 门禁层：非自检期 且 app 全局态白名单放行
    bool canToggleCapture() const;       // 启停：采集中(＝停) 或 校准布防 或 就绪凭据
    bool canCycleMode() const;           // 切模式：就绪 且 非标点会话
    bool canAdjustMain() const;          // 主界面调节族（步进/换对象/景深）：就绪凭据
    bool canEnterVoxelSubstate() const;  // 菜单①进子态：非采集 且 未就绪 且 分辨率未锁
    uint16_t keypadMask() const;         // 15 位可用掩码：位＝行(U0/D1/L2/R3/M4)×3＋(手势−1)
    void publishKeypadMaskIfChanged();   // logicTick 末：掩码变化才发 UserDefined p1=119
    int keypadMaskLast_ = -1;            // 上次发布的掩码（-1＝未发——首拍必发）
    void applyAdjust(int dir);                  // 调节步进 → MenuLogic+ParamStore
    // P-6 换档事务（逻辑线程）：开表（写三参→聚合确认→commit/回弹）与提交收口
    void requestLadderChange(int targetIdx);
    void commitLadderTxn();
    bool persistLadderLedger();               // 档号制落盘统一口（防抖/close 共用）
    void sendSeq(std::vector<SeqStep> steps, std::function<void(bool)> onDone);
    void onParamDispatch(const std::string& key, double v, ParamStore::Done done);
    void startStreamIfReady();
    void refreshParamSnapshot();                // 全参数拷入互斥快照（≤6 项）
    void persistParamsIfDue(int64_t nowMs_);    // G7 落盘：脏账防抖 2s 拍尾冲刷
                                                //（失败保脏下拍重试；close 兜底另调）
    // 切模式/启停的命令组主体（逻辑线程执行——门禁已在调用方线程过）
    std::vector<SeqStep> captureSeqSteps();      // 采集组公共步链：N10(账本)→N11H1
    void enterScanOnLogic();
    void enterCalibrationOnLogic();
    void toIdleOnLogic();
    void startCaptureOnLogic();
    void stopCaptureOnLogic();
    void startCalibLightCycleOnLogic();   // 五态灯序启采本体（M 键分流/直调共用）
    void applyCalibProfileOnLogic(const CalibLightProfile& p);   // 标定采集档本体（曝光临时覆盖/恢复）

    // —— 配置与依赖（声明序即初始化序）——
    DeviceConfig cfg_;
    ParamIo paramIo_;              // 参数档 IO（空=不落盘；逻辑线程使用）
    bool paramDirty_ = false;      // G7：改账未落盘（bootstrap 装载不算）
    int64_t paramLastChangeMs_ = 0;// 末次改账时刻（防抖 2s 起点拍）
    bool paramBootLoading_ = false;// bootstrap 装载期（抑制脏账标记）
    int lastDeviceLed_ = 0;        // G8：末次已发指示灯码（去重；逻辑线程属主）
    std::atomic<int> ladderIndexSnap_{1};   // 键控回显：档位快照（logicTick 末刷新）
    std::atomic<int> ladderSizeSnap_{20};   // 键控回显：档数快照（261002 亮度梯扩 20 档）
    std::atomic<int> distanceIdxSnap_{1};   // 261002 显示远近档快照
    std::atomic<int> distanceSizeSnap_{5};
    std::atomic<int> voxelIdxSnap_{14};    // 261002 体素密度档快照（菜单①；261003 27 档默认中位=1.0mm）
    std::atomic<int> voxelSizeSnap_{27};
    std::atomic<double> voxelValSnap_{4.0}; // P-4 体素档值快照（mm；档值表注入后随步进刷新）
    std::atomic<int> dofSnap_{0};           // 261002 景深档快照（0=近 1=远）
    infra::EventBus* bus_;
    CameraFactory camFactory_;
    SerialWriteOverride writeOverride_;

    // —— 组合零件（全内部持有不外泄；MCUDriver/KeySemantics 前向声明）——
    std::unique_ptr<hal::IScannerCamera> camera_;
    std::unique_ptr<MCUDriver> mcu_;
    std::unique_ptr<MenuLogic> menu_;
    PresetLadder ladder_;           // G6 亮度梯（261002 扩 20 档：曝光/激光/补光
                                    // 三参组合——三参唯一合法写入口是换档）
    DisplayDistanceLadder displayLadder_;   // 261002 显示远近梯（5 档——预览观看远近）
    VoxelDensityLadder voxelLadder_;        // 261002 体素密度梯（菜单①子态——p1=113）
    DepthOfField dof_ = DepthOfField::Near; // 261002 景深档（近默认；上键双击直切——
                                            // 纯计算侧参数，屏蔽区间归 07/09 对接）
    std::unique_ptr<ModeController> mode_;
    std::unique_ptr<WarmupSequence> warmup_;
    std::unique_ptr<KeySemantics> semantics_;   // ctor 体内 buildKeyActions 接线
    std::unique_ptr<ParamStore> params_;        // ctor 体内接线（dispatch 捕 this）

    // —— 编队队列（入队任意线程 / 消费逻辑线程）——
    std::mutex postMutex_;
    std::deque<std::function<void()>> postQueue_;

    // —— 参数快照（逻辑线程写 / 任意线程读，互斥保护）——
    std::vector<std::string> paramKeys_;        // specs 登记序（param1 索引线索）
    mutable std::mutex snapshotMutex_;
    std::map<std::string, ParamEntry> paramSnapshot_;

    // —— 菜单/温度快照（同款互斥模式；logicTick 末与参数快照同段统一刷新）——
    mutable std::mutex menuSnapMtx_;
    MenuState menuSnap_{};
    mutable std::mutex tempSnapMtx_;
    serial::TempFrame tempSnap_{};

    // —— 运行时记账（逻辑线程属主；跨线程读口走上方快照）——
    hal::FrameCallback frameCb_;                // startFrameStream 登记的帧出口
    std::atomic<uint64_t> m_rxCnt_{0};          // 帧回调计数（帧率差分——相机线程写）
    std::atomic<int> m_measuredFps{0};          // 实测帧率（1s 窗口差分——UI 读）
    std::chrono::steady_clock::time_point m_lastFpsTick_{};  // 差分基点（相机线程）
    std::atomic<int> m_pendingResW_{0};   // UI 分辨率待生效（open 时应用；采集中仅记账，
    std::atomic<int> m_pendingResH_{0};   //     0 值=不动传感器缺省）
    serial::TempFrame lastTemps_{};             // 逻辑线程账本（快照源）
    TimestampMs tempRxTime_ = 0;                // 最近 T 帧到达时刻（v2 兜底判据）
    std::function<void(bool)> warmupDone_;      // 当前预热完成回调（onStable/onTimeout 消费）
    bool standbyActive_ = false;                // MCU 侧待机记账（切模式前退待机判据）
    std::atomic<Scanner::ScanMode> lastCaptureMode_{Scanner::ScanMode::MarkerPlusLaser};
    // 采集灯型（写=逻辑线程〔startCapture/按键切模式〕；N10 四管掩码组帧依据）。
    // 260927 模式随帧贯通：原子化——app 帧回调（相机 SDK 线程）经 captureMode()
    // 无锁快照，随帧透传给 07 管线做帧级激光种类分派
    std::atomic<int> calibPhase_{-1};   // 261002 用户标定五态灯序相位（-1=未跑；
                                        // 写=相机帧回调推进/逻辑线程启停；帧打点用）
    std::atomic<bool> calibArmed_{false};   // 标定采集布防（校准设备入口置位；
                                            // M 键启采分流进灯序；扫描流程撤防）
    std::atomic<bool> calibTwoFrame_{false};    // 261128 两帧制开关（app 线程写、帧回调线程读）
    std::atomic<int> calibSubFrame_{0};         // 261128 两帧制子帧（1=下一帧是 settle 丢弃）：
                                                // 帧=相机帧回调线程推进/逻辑线程启动时置 1
    // 261129 标定灯序停采的延迟收口（逻辑线程属主）。灯序每帧发 N10 切灯，停采的 N11 H0 若
    // 紧贴一拍「开灯」N10（实测 0~10ms 内），固件灭灯被盖掉——真机实证激光器停在亮态。改为：
    // CAS 退相位（不再发 N10）→ 等最后一拍落定 → N11 H0 → 应答后再补发一次（幂等）。
    bool     calibStopPending_ = false;         // 已退相位、等 kCalibStopSettleMs 后发 N11
    int64_t  calibStopDueMs_ = 0;               // 挂起到期时刻
    int64_t  calibLightsOffAgainMs_ = 0;        // N11 H0 应答后补发熄灯帧的到期时刻（0＝无）
    CalibLightProfile calibProfile_;            // 261128 标定采集档（逻辑线程属主：
                                                // setCalibLightProfile/startCaptureOnLogic 写、
                                                // calibPhaseParams 读——均在逻辑线程）
    double calibSavedGainDb_ = -1.0;            // 261129 标定采集档启用前的相机增益 dB（退出时
                                                 // 恢复；<0＝本次未覆盖增益）——逻辑线程属主
    std::atomic<bool> scanReady_{false};    // 261004 就绪凭据（app arm 置位/收尾·重置·
                                            // 装配失败清位；按键四功能口＋①防呆判据用）
    std::atomic<bool> voxelLockByScan_{false}; // 261004 分辨率锁定（设计 §3.3.3 ①补充）：
                                               // 会话曾建立（就绪置位）即锁——菜单①/UI 体素
                                               // 换档全拒（仅开扫前可设分辨率，③完成回 S2
                                               // 仍拒）；仅⑤重置解锁（清零回开扫前）
    std::function<bool()> keyStateGate_;    // P-1 全局态门禁谓词（装配期注入；
                                            // 逻辑线程 gate 闭包内只读调用）

    // —— P-6 换档事务（§3.3 换档事务性·深方案）：两段全成才提交档号 ——
    // 逻辑线程属主：写三参账（相机直设＋N10 组参）→ onParamChanged 按「值=
    // 期望档值」聚合三段 → 全到 commit（setIndex＋111 广播）；任一 onReject
    // → 事务废（档号从未动＝天然回弹＋120 拒因 p2=4）；在途新请求覆盖目标
    // （后值胜出——gen 递增，旧段到达按值匹配归属新事务）
    struct LadderTxn {
        bool active = false;
        int targetIdx = 0;
        BrightnessStep expect;              // 期望三参（目标档快照）
        uint32_t doneMask = 0;              // bit0=exposure bit1=laserLevel bit2=bgLight
    } txn_;
    // —— D-T13 故障边沿锚（逻辑线程属主；恢复清锚防复报）——
    bool camFaultLatched_ = false;              // 0x0801 掉线锁（相机重开清锚）
    bool camWasOpen_ = false;                   // 0x0801 前置锚：相机曾开（open 成功即置）
    bool serialSilentLatched_ = false;          // 0x0802 锁（再收到帧清锚）
    bool tempHotLatched_ = false;               // 0x0803 锁（全路回落清锚）
    bool tempSpikeLatched_ = false;             // 0x0804 锁（次帧平稳清锚）
    serial::TempFrame prevTemps_{};             // 0x0804 上一 T 帧（速率分子/分母）
    bool prevTempsValid_ = false;
    uint64_t lastKeyDrop_ = 0;                  // 0x0806 上拍 G01 手势环丢新计数（单调累计对齐）
    uint64_t lastSeqGap_ = 0;                   // 0x0808 上拍 seq 跳变计数（单调累计对齐）
    bool opened_ = false;
    std::atomic<bool> running_{false};
    std::thread logicThread_;
};

} // namespace Scanner::device
