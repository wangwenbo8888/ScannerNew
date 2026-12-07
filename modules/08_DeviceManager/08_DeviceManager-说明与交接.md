> ⚠️ 本目录进度只写在这份文档：更新「现状/日志」须同批派生《开发进度.md》（头部滚动＋问题池），地图按结构变化定点刷——缺一即未完成；目标段与问题取舍由人定，AI 不自行发起更新（规范 §2.3）。

# 08_DeviceManager · 设备管理

## 1. 目标

- 硬件总门面：相机＋下位机（260831 协议）＋按键＋温度＋监控＋自检，唯一入口 DeviceManager；一切变异操作经 post() 队列转单逻辑线程（无锁）
- 量化锚｜26 对源文件；12 项单测；任务队列容量 64、逻辑线程 10ms 节拍
- 注意点｜协议 260831 硬切定稿：裸载荷无校验/盲发/上行 G01-G03

〔待人定稿〕——人确认前为 AI 代拟

〔AI 提议·待人定稿〕261129 追加两项能力，是否入目标段由人定：
- 标定采集档：客户端标定专用灯/曝光/增益档（补光按相位分置、曝光 0.4ms、增益 dB 左右分置），临时覆盖不污染账本，退出即恢复
- 键盘态同步：实体键与虚拟键共用一套受理判据（单一事实源），可用/禁用经 15 位掩码事件同步到界面，按压/拒绝/模式切换均有事件反馈

## 2. 现状

- 硬件总门面·唯一入口 DeviceManager：达成｜DeviceManager 门面编排域（open/close 一条龙）；CameraFactory 收实现细节＋铁规不漏零件指针（MCUDriver/KeySemantics 仅前向声明）
- 相机：达成｜IScannerCamera.h 双目契约＋CameraControl（Galaxy SDK，Line2 硬触发）＋CameraFactory＋时间戳配对（EMA α=1/16、帧号回退计数）
- 相机手动增益设置（默认 10dB）：达成｜CameraControl.cpp 补手动设置（Gain/GainRaw/GainAbs 自适应，env JMW_CAM_GAIN 可调）——原上电默认增益几乎全黑（261102 在线调参修复）
- 亮度梯 B/L/曝光重设：达成｜B=t×40、L=t×60、曝光档10=2ms；亮度档＝设置（261205 用户定「变成设置」：账本 device_params.txt 的 brightLadder，界面/按键调一次即记住，启动与每次扫描会话沿用；首次无账本的初始档＝DeviceManager::kDefaultBrightnessLadder=3）；对比度增强 L=90/R=80→0/0 直通（261102 在线调参）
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
- 标定采集档（261128~261129）：达成｜`DeviceManager::CalibLightProfile`（标记相位补光 B60／激光相位补光 B0／曝光 0.4ms／增益 dB 左右分置，左右分置因左相机反光圆片偏亮 ~20%、右相机激光线最暗不可再降）＋`setCalibLightProfile`（曝光经相机直设**临时覆盖**，不写 ParamStore；退出恢复）＋`IScannerCamera::setGainDb/gainDb`＋`CameraControl::applyGainDbSide`（特性名 Gain/GainRaw/GainAbs 自适应，与 open() 手动增益同口径）；标定灯序停采延迟收口（`calibStopPending_/calibStopDueMs_/calibLightsOffAgainMs_`：退相位→等落定→N11 H0→应答后补发，防灭灯帧被开灯帧盖掉）；缺省 active=false＝旧行为逐帧不变
- 键盘态同步·单一事实源（261129）：达成｜受理判据只在一处——`DeviceManager::keyGateOpen/canToggleCapture/canCycleMode/canAdjustMain/canEnterVoxelSubstate`（动作 lambda 与界面灰化共用）＋15 位可用掩码 `keypadMask()`（行 U/D/L/R/M×手势 短/双/长）在 logicTick 末变化才发 UserDefined p1=119（`publishKeypadMaskIfChanged`）＋手势到达 p1=118／门禁拦下 p1=120,7；`MenuLogic::setModeCursor`（界面模式键→模式游标，实体键双击以界面模式为起点）；用例 tests/test_device_manager.cpp T27/T27b/T28/T29/T30/T31 六条（docs/plans/2026-11-29-实体键与虚拟键状态同步-design.md §5）

## 3. 问题与方法

- 〔待定〕问题：采流中相机 USB 控制命令失败（GenICam -1010 `TL Error:Failed to send command:0x16`）——261205 现场：换档事务 exposure 段左相机 3×3 连败回弹（09:39:23~28 四次换档全败）、停采时右相机 AcquisitionStop 三连败；同日 09:16/09:51/09:55 的换档又都一次成功＝间歇拥塞。拓扑实证：两相机同挂一个「通用 SuperSpeed USB 集线器」（Port_#0002/Port_#0004），Intel USB 3.20 xHCI；130fps×2.36MB×2≈614MB/s 压满上行，控制传输与图像流抢链路｜方法：换档失败多轮退避重试；降帧率或留链路余量；两相机分控制器/集线器；现场规避＝停采后换档｜提出 261205｜解决 —
- 〔待定〕问题：按键链 U 键走查未做｜方法：菜单/游标/③④工作流/视点缩放逐项走查｜提出 261102｜解决 —
- 〔待定〕问题：按键映射未成文定版｜方法：现行映射表已考证，待落《按键操作卡》；六个预留手势定级；View 语义确认；第五键确认；档位梯定表｜提出 261102｜解决 —
- 〔待定〕问题：CH343 慢写未根治（写线程＋有界 flush 仅缓解）｜方法：驱动/串口线/PCIe 卡更换排查｜提出 261102｜解决 —
- 〔待定〕问题：关闭扫描仍慢｜方法：关闭链路耗时复查｜提出 261102｜解决 —
- 〔待定〕问题：H120 档 USB 带宽饱和（双目全分辨率 ~6Gbps 逼近 USB3 上限，丢帧风险）｜方法：带宽占用复核｜提出 261102｜解决 —
- 〔待定〕问题：补光灯 B 通道不亮（N10 B 值下发正常，疑固件/硬件 B 通道未接；261102 在线调参亮度梯 B=t×40 下发后标志点链全通——B 通道现状待复核）｜方法：固件方排查｜提出 261102｜解决 —
- 〔待定〕问题：固件对表五项待裁决｜方法：N13/N14 语义冲突、T·V 相位、G03 缺失、N11 H1 冗余、N12 点灯逐项与固件方对表｜提出 261102｜解决 —｜**261206 晚进展（T·V 相位一项）**：查实现有 T/V 判定（交付帧计数奇偶，`m_tvPulseCount`）会滑相——开流丢帧／链路重开／停启激光后管号整体反掉，下游拿错温表致激光匹配为 0（当晚真机 52% 的帧空跑）；07 侧已加软件自纠偏（仅整体版臂，见 07 说明同日条），本模块未改；固件对表仍需确认「N10 后首脉冲恒打 T」或改为按帧给管号真值

## 4. 日志

- 261207｜T/V 管号判法：新增「按相机时间戳数脉冲」可选模式（人工「1,2」之 1——验证时间法）：新纯逻辑 `TvPulseClock.h`——相邻交付帧的脉冲序号差＝round(Δt/周期)（周期＝`m_sideTsPeriod[0]` 近 8 差中位数；出 [100µs, 2s] 视为不可信→退化逐帧 +1），首帧／时间戳倒退／相邻帧间隔 >500ms（触发停过，如 M 停→启）重新锚定。`CameraControl` 交付处 `JMW_FC_TVMODE=ts` 时用它定管号（`tvLeftSkew＝偶序号`），**缺省仍是交付脉冲计数＝旧行为**；交付计数照常累加（诊断对照与回退用）。交付处加诊断行 `[T/V诊断] fidL= pulse= idx= tsL= periodL=`（`JMW_FC_TVDIAG=1`，只记录）。锚点（重新开始触发后首脉冲是哪根管）仍未知，由 07 自纠偏在数帧内定下｜验证：TDD——`tests/test_tv_pulse_clock.cpp` 8 用例（桩 3 红→真实现 8 绿：首帧锚定、周期未知／不可信退化、±20% 抖动 2 万帧、丢帧 Δt=3T→+3、时间戳倒退重锚、长间隔重锚／短停顿继续、周期偏 100ppm 3 万帧不差）；隔离 worktree 全量构建绿、全量 ctest 125/128（仅 3 项环境受限）｜**真机未验**（当时无扫描仪）：`%TEMP%\opencode\lt_run_scan_tvdiag.cmd`（设 TVDIAG=1＋TVMODE=ts）开机扫描后，`lt_tvdiag.py <时刻>` 对比「交付计数奇偶」「时间轴奇偶」与真值的一致率及每趟自纠偏翻转次数（现在一趟 0~12 次；时间法成立应只剩开扫那一下）｜真机待人工｜人工触发·AI 实施｜规范 §2.3
- 261206｜T/V 管号判定滑相（待裁决项「T·V 相位」，只报告＋进展同步）：`m_tvPulseCount`（261030 交付脉冲计数法：偶＝T、锚＝首交付脉冲 T、计数器不清零）在开流丢帧／链路重开／停启激光后相位整体反掉——真机 261206 晚日志逐帧实证（4,114 帧里 52% 激光匹配为 0，成片连续，M 停／启后重新掷）；后果在 07（拿错温表），07 已加软件自纠偏（仅整体版臂，`fc_tv_phase.h`）。根治在本模块／固件：确认「N10 后首脉冲恒打 T」且首交付帧不丢，或按帧给管号真值（G03 触发计数对齐到帧）｜详见 07 说明同日条｜人工触发·AI 调查｜规范 §2.3
- 261205｜亮度档改为设置（现场人工指令：先「扫描的时候默认为 7 档」→ 当日「退回 3」→「变成设置」）：①DeviceManager.h 新增 `kDefaultBrightnessLadder`（首次无账本的构造缺省，现 3；历史 10→3→7→3）；②构造缺省值与主程序原两处写死的扫描预设同源化，随后按人工裁定**删除主程序强制套用**（见 app 说明）——档位完全走账本；③测试默认档断言改引用常量（N10 期望串随档值：档 3＝B4/L12）。现场实证 7 档对白色亮面近距物体过曝（左相机 35% 像素饱和，激光线/标志点提不出），且采流中换档撞 USB 拥塞失败被卡在过曝档｜验证：08 用例集 13/13；全量 ctest 未跑（现场占用设备）｜人工触发·AI 实施｜规范 §2.3
- 261129｜键盘态同步（docs/plans/2026-11-29-实体键与虚拟键状态同步-design.md §3.1）：受理判据单一事实源（keyGateOpen 等 5 个判据，动作 lambda 与掩码共用）＋15 位可用掩码 keypadMask→UserDefined p1=119（仅变化时发，首拍必发）＋手势到达 118／门禁拦下 120,7＋MenuLogic::setModeCursor（界面模式键反向同步游标）；不改按键布局｜验证：tests/test_device_manager.cpp 新增 T27/T27b/T28/T29/T30/T31，08 测试 39/39＋14/14 绿；真机未验（AI 纪律）｜人工触发·AI 实施｜规范 §2.3
- 261129｜标定采集档增益分置＋灯序停采收口：CalibLightProfile 增 gainDbL/gainDbR（按 dB 设，左右分置——真机 10dB 下左相机反光圆片 100% 饱和、右相机激光线不可再暗）；IScannerCamera 增 setGainDb/gainDb，CameraControl 抽 applyGainDbSide 与 open() 共用；标定灯序停采改"退相位→等落定→N11 H0→应答后补发"（真机实证灭灯帧被紧贴的开灯帧盖掉，激光器停在亮态）｜验证：DeviceManager 构建绿＋真机标定采集 25/25 站（11-29）｜人工反馈·AI 实施｜规范 §2.3
- 261128｜客户端标定会话接入「校准设备」按钮（沙盒验证链同步主仓）（08 侧）：新增标定灯序两帧制开关 `setCalibTwoFrameMode`＋`calibTwoFrame_/calibSubFrame_` 原子（帧回调线程推进、逻辑线程启动置 1——同 calibPhase_ 无锁模式；atomic 直写同 setCalibCaptureArmed 先例）｜验证：DeviceManager 构建绿；真机未验｜人工指令·AI 实施｜规范 §2.3

- 261102｜在线调参：CCL/椭圆/增益修复＋标志点链打通；激光飞点未解（详见会话总结）｜—｜—
- 261102｜现状改目标达成对照制（对象级细节精简，证据留真名）｜规范 §2.3
- 261102｜转四段新制：目标待人定稿（含原全局决策注意点）；问题段自下一步+全局挂账迁入（均〔待定〕）｜规范 §2.3
- 261102｜现状段按存量文档颗粒度扩充（源：docs/存量档案/模块功能/08＋代码实测校准）｜—｜—
- 261102｜目标段升级：颗粒行＋量化锚（规范 §2.3 新规）｜人工触发·AI 代笔｜规范 §2.3
- 261102｜首次建立本说明（人工触发·AI 代笔，事实经代码实读核实）｜基线＝「现状」段｜—
