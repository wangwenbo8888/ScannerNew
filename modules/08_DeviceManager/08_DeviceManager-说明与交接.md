> ⚠️ 本目录进度只写在这份文档：更新「现状/日志」须同批派生《开发进度.md》（头部滚动＋问题池），地图按结构变化定点刷——缺一即未完成；目标段与问题取舍由人定，AI 不自行发起更新（规范 §2.3）。

# 08_DeviceManager · 设备管理

## 1. 目标

- 硬件总门面：相机＋下位机（260831 协议）＋按键＋温度＋监控＋自检，唯一入口 DeviceManager；一切变异操作经 post() 队列转单逻辑线程（无锁）
- 量化锚｜26 对源文件；12 项单测；任务队列容量 64、逻辑线程 10ms 节拍
- 注意点｜协议 260831 硬切定稿：裸载荷无校验/盲发/上行 G01-G03

〔待人定稿〕——人确认前为 AI 代拟

## 2. 现状

- 硬件总门面·唯一入口 DeviceManager：达成｜DeviceManager 门面编排域（open/close 一条龙）；CameraFactory 收实现细节＋铁规不漏零件指针（MCUDriver/KeySemantics 仅前向声明）
- 相机：达成｜IScannerCamera.h 双目契约＋CameraControl（Galaxy SDK，Line2 硬触发）＋CameraFactory＋时间戳配对（EMA α=1/16、帧号回退计数）
- 相机手动增益设置（默认 10dB）：达成｜CameraControl.cpp 补手动设置（Gain/GainRaw/GainAbs 自适应，env JMW_CAM_GAIN 可调）——原上电默认增益几乎全黑（261102 在线调参修复）
- 亮度梯 B/L/曝光重设：达成｜B=t×40、L=t×60、曝光档10=2ms、默认档=10；对比度增强 L=90/R=80→0/0 直通（261102 在线调参）
- 面片模式仅发左斜：达成｜laserC=0（V1C0，261102 在线调参）
- 下位机（260831 协议）：达成｜IMCU.h typed N10–N16＋MCUDriver（自动搜口/写线程有界 flush）＋serial/ 4 对（SerialPort/FrameCodec/McuFrame/CommandChannel）
- 按键：达成｜KeySemantics 四类门禁＋12 槽转移表→16 出口＋MenuLogic 两层菜单＋PresetLadder.h 档位梯＋LadderTxn 三段聚合确认
- 温度：达成｜logicTick 温度断流兜底（1.2s→N15）＋巡检阈值（>60℃/2℃/s/双侧差 10℃）＋WarmupSequence 双点锚点法判稳
- 监控：达成｜HardwareMonitor 1s 巡检（MCU 温度＋相机行→06；HealthMetrics→10-PerfMonitor）＋SelfCheckCollector 四资源抄表（Honest 取不到记 -1）
- 自检：达成｜SelfCheckSm 三段状态机（stage0 凭据→stage1 闪亮 2s→stage2 收口熄灯），post 编队不阻塞
- 一切变异操作经 post() 转单逻辑线程（无锁）：达成｜post() mutex＋deque 编队，logicTick 单线程消费；无锁零件单一属主＝逻辑线程
- 26 对源文件：达成｜26 对编入 DeviceManager.dll（根 13 对＋serial/ 4 对＋纯头 IMCU.h/IScannerCamera.h/PresetLadder.h）
- 12 项单测：达成｜tests/ 12 项全覆盖（test_device_manager/test_mcu_driver/test_command_channel 等）〔待核：通过态未注明〕
- 任务队列容量 64：达成｜deque 容量 64、满丢新请求＋warn
- 逻辑线程 10ms 节拍：达成｜logicTick 10ms 一拍（排空编队→pump→channelTick→warmup→温度兜底→巡检→快照→自检）
- 协议 260831 硬切定稿（裸载荷无校验/盲发/上行 G01-G03）：达成｜裸 `载荷;` 无校验、盲发无 ACK、上行 G01-G03；串口定版 QSerialPort（FrameCodec v2/v3 双码在库、现行走裸帧路径）

- 标定灯序两帧制（261128）：达成｜`setCalibTwoFrameMode(bool)` 开关（缺省关＝旧行为逐帧不变）——每相位 2 帧，首帧 settle（N10 刚落线灯未稳）帧出口直接丢弃不投递不推进，次帧为数据帧；依据：50Hz 单帧制实测切灯落线晚于下一触发（沙盒 261122 真机实证帧-灯型错位）；客户端标定会话显式开启

## 3. 问题与方法

- 〔待定〕问题：按键链 U 键走查未做｜方法：菜单/游标/③④工作流/视点缩放逐项走查｜提出 261102｜解决 —
- 〔待定〕问题：按键映射未成文定版｜方法：现行映射表已考证，待落《按键操作卡》；六个预留手势定级；View 语义确认；第五键确认；档位梯定表｜提出 261102｜解决 —
- 〔待定〕问题：CH343 慢写未根治（写线程＋有界 flush 仅缓解）｜方法：驱动/串口线/PCIe 卡更换排查｜提出 261102｜解决 —
- 〔待定〕问题：关闭扫描仍慢｜方法：关闭链路耗时复查｜提出 261102｜解决 —
- 〔待定〕问题：H120 档 USB 带宽饱和（双目全分辨率 ~6Gbps 逼近 USB3 上限，丢帧风险）｜方法：带宽占用复核｜提出 261102｜解决 —
- 〔待定〕问题：补光灯 B 通道不亮（N10 B 值下发正常，疑固件/硬件 B 通道未接；261102 在线调参亮度梯 B=t×40 下发后标志点链全通——B 通道现状待复核）｜方法：固件方排查｜提出 261102｜解决 —
- 〔待定〕问题：固件对表五项待裁决｜方法：N13/N14 语义冲突、T·V 相位、G03 缺失、N11 H1 冗余、N12 点灯逐项与固件方对表｜提出 261102｜解决 —

## 4. 日志

- 261128｜客户端标定会话接入「校准设备」按钮（沙盒验证链同步主仓）（08 侧）：新增标定灯序两帧制开关 `setCalibTwoFrameMode`＋`calibTwoFrame_/calibSubFrame_` 原子（帧回调线程推进、逻辑线程启动置 1——同 calibPhase_ 无锁模式；atomic 直写同 setCalibCaptureArmed 先例）｜验证：DeviceManager 构建绿；真机未验｜人工指令·AI 实施｜规范 §2.3

- 261102｜在线调参：CCL/椭圆/增益修复＋标志点链打通；激光飞点未解（详见会话总结）｜—｜—
- 261102｜现状改目标达成对照制（对象级细节精简，证据留真名）｜规范 §2.3
- 261102｜转四段新制：目标待人定稿（含原全局决策注意点）；问题段自下一步+全局挂账迁入（均〔待定〕）｜规范 §2.3
- 261102｜现状段按存量文档颗粒度扩充（源：docs/存量档案/模块功能/08＋代码实测校准）｜—｜—
- 261102｜目标段升级：颗粒行＋量化锚（规范 §2.3 新规）｜人工触发·AI 代笔｜规范 §2.3
- 261102｜首次建立本说明（人工触发·AI 代笔，事实经代码实读核实）｜基线＝「现状」段｜—
