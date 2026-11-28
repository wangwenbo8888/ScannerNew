> ⚠️ 本目录进度只写在这份文档：更新「现状/日志」须同批派生《开发进度.md》（头部滚动＋问题池），地图按结构变化定点刷——缺一即未完成；目标段与问题取舍由人定，AI 不自行发起更新（规范 §2.3）。

# app · 应用装配

## 1. 目标

- 功能：全工程组合根＋主程序唯一产物——main.cpp 入口 → LeadScannerK2.exe（窗口＋工作流装配＋渲染接线）
- 方法/关键参数：所有对象的创建、接线、销毁集中在 AppContext；编入 01~05 工作流/渲染源码；11 个自源文件＋5 个 stubs 占位头，单 exe 产物
- 注意点：组合根：对象创建集中在 AppContext，别处不散落 new；stubs/ 勿引用

〔待人定稿〕——人确认前为 AI 代拟

## 2. 现状

- 组合根＋主程序唯一产物（main.cpp → LeadScannerK2.exe）：达成｜main.cpp（入口）＋AppContext.h/.cpp（组合根：全对象创建/接线/销毁）＋WorkflowContext.h/.cpp（工作流上下文），单 exe 产物
- 窗口＋工作流装配＋渲染接线：达成｜MainWindow（菜单/工具栏/状态灯）＋ScannerWindow（扫描窗）＋SceneFeedAdapter（07 算完的点云送 03 显示）
- probe 抽检转储 exe 侧：达成｜AppContext 开关接口（三态统一：装配期读初值/会话快照/停采一次性闩锁＋文件原子写）＋采集帧计数限量停采＋MainWindow「抽检转储」开关（261103；配置 config/fc_dump.json probe 段）
- 编入 01~05 工作流/渲染源码：达成｜app/CMakeLists.txt:50-62 直接编入 exe
- 11 个自源文件＋5 个 stubs 占位头：部分达成｜自源文件齐；stubs/ 5 个旧头占位（scan_workflow.h 等）勿引用——清理时机待人工裁定（问题段挂账）
- 加密狗检测：过渡达成｜验证码弹窗＋软门禁落地（main.cpp 启动弹窗 → AppContext::submitLicenseCode → 08 LicenseGate SHA-256 校验 → license 自检项；armScanSession/armCalibCapture＋MainWindow 三处导出守卫）——真狗到货换 DongleGuard 实检（方案：docs/plans/2026-11-04-加密验证系统-design.md §二/§七）
- 客户端标定会话（「校准设备」按钮）：采集链达成｜AppContext::startClientCalibration/stopClientCalibration/clientCalibSnapshot（组合根建 09 ClientCaptureSession；帧回调线程串行喂帧；互斥快照供 UI 轮询）＋MainWindow::onCalibDeviceClicked 点击即启动、updateClientCalibUi 250ms 驱动状态栏引导与左右/前后彩条、帧流停 3s／全部站完成自动收口、启动失败回退旧五态循环布防；输出 calib_sessions/capture_<时间戳>；标定分屏＝左相机实时面板＋右棋盘检出图（三维视图标定期间隐藏、切回恢复；261128）
- 目录单测：未达成｜无 tests/；窗口层走查未做（问题段挂账）

## 3. 问题与方法

- 〔待定〕问题：授权过渡码已定 88888888（261107）；真狗到货接 DongleGuard 换终态｜方法：换码命令 design.md §2.5；终态按方案 §三~§十一 实施｜提出 261102｜解决 —
- 〔待定〕问题：BUILD_UI=OFF 清理或转正（原全局挂账迁入）｜方法：待人工裁定｜提出 261102｜解决 —
- 〔待定〕问题：stubs/ 5 件旧头清理时机未定｜方法：人工裁定清理时机｜提出 261102｜解决 —
- 〔待定〕问题：窗口层走查未做｜方法：随四功能真机闭环验证补走查｜提出 261102｜解决 —

- 〔待定〕问题：客户端标定计算链未接主仓（采完帧组后无「一键计算」——沙盒 calib_compute 独立 exe）｜方法：相机链/激光链接 07/09 编排（docs/流水线/客户端标定流水线.md 阶段 3/4）｜提出 261128｜解决 —
- 〔待定〕问题：标定彩条方向/量程口径未真机走查（现按 ±20°↔0..100 线性映射）｜方法：真机走查后校准｜提出 261128｜解决 —

## 4. 日志

- 261128｜客户端标定会话接入「校准设备」按钮（沙盒验证链同步主仓）：`AppContext` 客户端标定会话 API 重写（替换 261123 草稿：当时 startClientCalibration 零调用、只确认站不存图）——装载 config/client_{board,stations,intrinsics}.json → 09 ClientCaptureSession → 08 帧流（预览链＋会话喂帧）→ 08 灯序两帧制；`MainWindow` 按钮接入＋轮询 UI；closeAll 收口（终版 manifest＋等后台落盘）｜验证：全量构建绿（14:49 OperatorLib/DeviceManager/PipelineManager/LeadScannerK2 全部重链接，产物含新符号）＋09 `test_integration` 通过（旧板合成帧；**新增**新标准板段：`client_board.json` 装载→6×7＠35/45、4 锚、3 缺孔→合成帧编号成功）；全量 ctest 未跑（build 目录与摄影测量工作流共用——合入前建议人工跑一次全量回归）；真机未验（AI 纪律）｜人工指令·AI 实施｜规范 §2.3
- 261128｜客户端标定界面接通（真机首测修正）：真机首测与修正（261128 15:00 人工）——根因 `seed_config.cmake` 未播种 client_*.json（会话启动失败回退老流程）；修正播种脚本；`MainWindow` 进度条（视图底部）＋三根条接门控读数＋`CalibBoard2D`（01）实时面板；虚拟按键表盘仅回退流程弹出（贴主窗左缘会盖住导航栏）；扫描模式键先收口标定会话｜全量构建绿＋test_integration 通过；真机待复测｜人工反馈·AI 实施｜规范 §2.3
- 261128｜客户端标定分屏定版（左相机面板＋右棋盘实时检出）：用户真机二测两轮 25/25 站全采；分屏按用户口径＝左半 CalibBoard2D 相机实时面板（由右半 insertWidget(1) 移到左半）、右半新增 01 CalibBoardStatus 棋盘（真实板定义、本帧检出标绿，沿 Y 轴镜像＝用户指令）；三维视图标定期间 hide、切回扫描模式恢复（onScanClicked＋模式键恢复 lambda 两处补 show）；AppContext 增 clientCalibBoardSpec()（组合根持有板定义）、快照带 dotCol/dotRow；末站完成面板明示「采集完成、灯已自动关闭」（曾被误读为通信断）｜验证：全量构建绿＋用户 VS 自编真机验收「可以」；测试用例未跑（用户指令后置）｜人工反馈·AI 实施｜规范 §2.3


- 261117｜键控状态卡图标双前缀修复：`MainWindow.cpp` 信息卡第 7 项 icon 键 `"icon/left/marklist-black-11"`→`"marklist-black-11"`（模板 `":/icons/resources/icons/icon/left/%1.svg"` 再拼一层前缀→路径失效→QSvgRenderer 静默空图，图标自始隐形）——沙盒 ui_render_bench 同函数同 diff 共修（回迁通道首例实弹）；界面 BUG 清单二档第 5 项销账｜人工授权（排版优化执行方案批复）·AI 实施｜规范 §2.3

- 261117｜DPI 策略显式化：main.cpp 删 `AA_EnableHighDpiScaling`，env 锁死自动探测，缩放唯一入口 `JMW_UI_SCALE`（缺省 1.0＝设备基准；4K@250% 开发机建议 1.25）；新增 app.rc＋LeadScannerK2.manifest（System Aware，构建期固定感知级别）——根治多 DPI 源开发机「图标放大裁剪/排版混乱」（实测记录见《开发进度.md》261117 条）；**待真机确认屏缩放=100%，非则设备启动器设 JMW_UI_SCALE**｜人工授权·AI 实施｜规范 §2.3

- 261107｜初始化弹窗 20s 硬等修复：done 旗标移入 notifySelfCheckItem（license 改弹窗上报后可能晚于设备末项——旧回调路径漏设；07:44 会话日志实证 Standby 已切而弹窗等满兜底）＋验证码定值 88888888｜人工触发｜规范 §2.3

- 261107｜授权验证过渡方案落地：验证码弹窗＋软门禁守卫＋08 LicenseGate（TDD 六用例全绿）；license 默认 false=未验先锁｜人工触发｜规范 §2.3

- 261104｜重置项目按钮功能四轮迭代后撤回（问题挂账——根因五链异步终局推送时序）｜人工触发｜规范 §2.3

- 261103｜probe 抽检转储 exe 侧落地：开关三态统一＋限量停采＋界面开关（07 侧明细见 07 交接）｜人工触发｜规范 §2.3

- 261102｜现状改目标达成对照制｜规范 §2.3
- 261102｜转四段新制：目标待人定稿；问题段自下一步+全局挂账迁入（均〔待定〕）｜规范 §2.3
- 261102｜说明初次生成｜来源：地图 §6＋代码实测｜无
