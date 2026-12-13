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
- 客户端标定会话（「校准设备」按钮）：采集链达成｜AppContext::startClientCalibration/stopClientCalibration/clientCalibSnapshot（组合根建 09 ClientCaptureSession；帧回调线程串行喂帧；互斥快照）＋setClientCalibNotifyCallback（261202：快照每次变更在帧回调线程持锁触发，UI 事件驱动取代 250ms 轮询；注销与在途调用互斥）＋MainWindow::onCalibDeviceClicked 点击即启动、requestClientCalibUiUpdate 合并排队→updateClientCalibUi 刷新状态栏引导与左右/前后彩条、QTimer 1s 仅作帧流停看门狗（帧流计数 3s 不变收口）／全部站完成自动收口、启动失败回退旧五态循环布防；输出 calib_sessions/capture_<时间戳>；标定分屏＝左相机实时面板＋右棋盘检出图（三维视图标定期间隐藏、切回恢复；261128）
- 客户端标定计算流程（261128）：达成｜AppContext::startClientCalibCompute（采完全部站位自动起算，工作线程 clientCalibComputeThread_；计算中拒绝重开标定会话）＋进度/完成回调 setClientCalibProgressCallback/setClientCalibDoneCallback（worker 线程触发，UI 侧 queued）＋clientCalibComputeResult 快照＋applyClientCalibration（确认保存：厂家格式全套写 config/——新档先落临时目录经独立仓库装载校验、旧档备份 config/calib_backup_<时间戳>/、逐文件原子替换、重载标定仓库，下一次扫描生效）＋MainWindow::onClientCalibProgress/onClientCalibComputeDone（进度框＋「标定精度」弹窗：逐项 本次结果｜厂家标定｜验收线｜结论；激光项未过禁止保存、相机项未过可保存带提示——261129 人工定）
- 实体键/虚拟键状态同步界面（261129，设计 docs/plans/2026-11-29-实体键与虚拟键状态同步-design.md §3.2）：达成｜MainWindow 订阅 08 事件 p1=117/118/119/120→onDeviceModeSwitched（模式键红框迁移＋就绪窗文案）/onVkeyGesture（按压高亮，实体/虚拟同源）/applyVkeyMask（按 15 位掩码灰化/恢复，界面不再自判七态矩阵）/flashVkey（按压琥珀、被拒红闪）/onVkeyRejected；虚拟表盘可隐藏 showVirtualKeypad(force)/hideVirtualKeypad（✕ 隐藏并记会话级标记 m_vkeyHidden，启动/就绪窗/标定回退三处自动弹出尊重该标记，工具栏「⌨ 按键」显式重开）；按键布局未改
- 摄影测量后台重建·app 接线（261129，摄影测量 Task 10；并行会话工作）：达成｜AppContext 持 07 PhotogrammetryAdapter（组合根 photogram_；photogramRunning()/setPhotogramFinishedCallback）＋MainWindow 导航按钮→目录/批次选择→后台重建（onPhotogramClicked）＋进度弹窗逐段刷新（onPhotogramProgress）＋完成摘要（onPhotogramFinished：相机/点数/rms/标尺残差）｜真机 190 张全流程验收挂账（摄影测量 a234060 登记）
- 目录单测：部分达成｜app/tests/（261205 起纯逻辑 gtest，app/CMakeLists.txt 末尾 BUILD_TESTS 块；首个＝ScanHints.h 9 用例；261206 增 LassoRegionDelete.h 4 用例）；窗口层走查未做（问题段挂账）

## 3. 问题与方法

- 〔待定〕问题：授权过渡码已定 88888888（261107）；真狗到货接 DongleGuard 换终态｜方法：换码命令 design.md §2.5；终态按方案 §三~§十一 实施｜提出 261102｜解决 —
- 〔待定〕问题：BUILD_UI=OFF 清理或转正（原全局挂账迁入）｜方法：待人工裁定｜提出 261102｜解决 —
- 〔待定〕问题：stubs/ 5 件旧头清理时机未定｜方法：人工裁定清理时机｜提出 261102｜解决 —
- 〔待定〕问题：窗口层走查未做｜方法：随四功能真机闭环验证补走查｜提出 261102｜解决 —

- 〔待定〕问题：客户端标定彩条方向/量程口径未真机走查（现按 ±20°↔0..100 线性映射）｜方法：真机走查后校准｜提出 261128｜解决 —
- 〔待定〕问题：「标定精度」弹窗「厂家标定」参照列口径混杂——相机三项（0.042/0.070/0.279 px）为厂家档报告值，激光项「T 组 0.541 / V 组 0.082」是 PJC 归一化 Sampson 残差，而「本次结果」自 261130 起改记真像素垂距（同口径对照应为：厂家圆锥曲线在今天实测点上 0.44/1.28 px）｜方法：人工定参照值来源与单位后统一｜提出 261130｜解决 —
- 〔待定〕问题：键盘态同步真机走查未做（按压高亮/按状态灰化/被拒红闪随 08 掩码变化）｜方法：真机逐状态走查（待机/就绪/标点/校准布防/采集中）｜提出 261129｜解决 —
- 〔待定〕问题：摄影测量 Task 10 app 接线真机验收挂账（190 张全流程约 7 分钟；并行会话实施）｜方法：人工真机跑一轮看进度弹窗与摘要｜提出 261129｜解决 —
- 〔待定〕问题：关闭会话后的激光着色只对程序启动后的首个会话有效（后续会话仓库有基线层，`snapshotSessionNormals` 口径不给法线）；导出 PLY 仍只有坐标｜方法：仓库基线层带法线，或重载路径按来源帧补法线——待人工定｜提出 261206｜解决 —

## 4. 日志

- 261213｜删除顶点同步入账、点云计数口径统一与三角面计数同步（已提交 `505e363`、`c95bd75`）：
  - **① 隐藏三角面顶点并入删除账**（`LassoRegionDelete.h`/`MainWindow.cpp`）：**问题描述**——纯三角面圈选删除后全局优化仍蹦出残片；**原因分析**——三角面隐藏顶点未入 `m_lassoHiddenBatches` 且仓库同步容差写死 0.5 mm（1.0 mm 格偏小）；**解决方案**——新增 `registerPositionBatch` 接 `OSGWidget::setLassoMeshPosSink` 同动作号登记并随 Ctrl+Z 同批撤销，仓库同步容差改 `max(0.5mm, 0.75×voxel)` 与终局删除账同口径；**测试结果**——`test_lasso_region_delete` 新增 `RegisterPositionBatchAndUndoPrune` 5/5 全绿，真机优化后不再蹦点。
  - **② 统计与系统信息点云计数不一致、删除未更新三角面数**（`MainWindow.h/.cpp`）：**问题描述**——工程树「点云数据 001」与系统信息「点云数量」读数打架（扫描期系统信息停在 0/旧值、暂停删点后工程树跳回旧总数），圈删/撤销不刷新「三角面 001」；**原因分析**——两处各自读不同源（融合计数 vs 仓库快照），`syncEditDeletionsToWarehouse` 漏刷 `m_meshItem001`；**解决方案**——新增单一事实源 `effectiveCloudPointCount()`（采集中读实时融合数，暂停/删点/停机后读仓库真值），两处共用；`syncEditDeletionsToWarehouse` 补充刷新 `m_meshItem001`；**测试结果**——构建通过，真机扫描/暂停/删除/撤销三处计数同步一致。
- 261206｜⑤重置后「三角面 001」计数不清零修复（人工报「重置，统计里的三角面001里面的数据没有清零」＝并入主线后主程序冒烟发现；人工「可以」）：**根因**（只读查清，非并入主线引入——`1e87498→b31ec82` 在 `app/` 下 0 文件变化）——工程树「三角面 001 (N)」标题只在两处写入：后处理完成回调（`setPostProcessFinished`）与导入网格，没有定时刷新；设备菜单⑤「重置」（事件 105）的界面全清块（261004 加）清 3D 场景／圈选缓存／标志点会话节点，点云 001 由 `cloudTimer` 按仓库计数自动归零，但从未清 `m_meshItem001`——10-18 加三角面计数时漏补；历史上唯一清过它的是 11-04 当日撤销的「重置项目」按钮（见本节该条）｜**修**——重置块 `clearScene()` 之后把标题置为「三角面 001 (0)」（与「点云数据 001 (0)」同口径；2 行代码＋3 行注释，只动 `MainWindow.cpp`）｜验证：隔离 worktree 构建 `LeadScannerK2` 0 error、0 warning；全量 ctest 123/126（仅 3 项环境受限，同基线）；窗口层无自动化测试（app 单测均为纯逻辑），**真机待人工**（后处理出网格→⑤重置→工程树应显示「三角面 001 (0)」）｜只报告：`OSGWidget::clearScene()` 清场后不归零 `m_lastMeshTriangles`（现只在刚加载完时读，不表现出来）｜人工触发·AI 实施｜规范 §2.3
- 261206｜续采后把定案过的删除从撤销历史出账（人工报「删除了那一部分的点后，继续扫描，扫描仪没动，那一部分的点扫描不出来了」；未提交）：`AppContext::setOnScanResumed(deletionsSealed)`（续采成功出口，参数＝07 是否做了删除定案且待删集已清空——M 键路径在事件总线线程、界面「续采」路径在调用方线程，订阅方自 queued）；`MainWindow::sealEditsAfterResume(deletionsSealed)`（UI 线程）：定案了才 `forgetDeleteHistory()`＋隐藏点批次清空＋`syncEditDeletionsToWarehouse("续采定案")` 重同步当前全集；**未定案**（07 侧链未排空／下载／移除失败，或定案期间又有新删除）则保留撤销历史与仓库记忆并告警——关闭会话时才有人把这些点经 `setLaserEditExclusions` 交给终版排除，否则被删的点会回来。为什么：07 在 M 启采时把已删点从融合算子真正移除（重扫才能长出新点）——已删点不在融合算子里，撤销也无处恢复，定案过的删除不再可撤销；若视图仍留着它们的撤销历史，关闭会话时的全集会把它们当「未定案」交给终局遍、连重扫出来的新点一起排除｜验证：app 编入 exe、无自动化测试；**真机首测（20:01~20:03）**：两次续采后各有「[编辑定案] 续采——此前的 N 个已删位置定案（不可撤销）」，关闭会话「[编辑物理化] 终局遍激光排除集 0 个位置」（定案过的没有再被当成未定案）｜待人工确认｜人工触发·AI 实施｜规范 §2.3
- 261206｜两处现状核实与修复（人工报「删除后续采接不上」→「可以，按建议」后调查、「现在做」；未提交）：①**M 键启采的处理原先不看恢复结果**——`AppContext` 订阅采集翻转（UserDefined p1=2000）：停→`scanWf_->pause()`（原 07 五链无暂停态，`pause()` 即停链拆链）；启→`scanWf_->resume()` 返回失败（02 如实回「ScanPipeline 恢复失败: 五链无暂停态」），本处不检查返回值、照记「采集重启→工作流恢复续采」——工作流停在暂停态、设备在采集、帧无人消费。人工报的「删除后续采接不上」根因在此（不是删除造成的）。现 07 按开关 `session_resume.keepChainAlive` 链保活暂停／原链续跑（见 07 说明 §4），本处如实记录 `resume()` 结果：成功记「采集重启→工作流恢复续采」，失败记 error「采集重启但工作流恢复失败：…——帧不被处理；请关闭会话后新开会话续扫」。另：`syncEditDeletionsToWarehouse` 在把「已删位置全集」同步给仓库的同一处，再同步给实时链（`scanWf_->setLiveLaserEditExclusions(cvPos, 0.5f)`）——圈选删除不改融合算子里的点云，链保活后 M 启采续跑期间的推送会把已删点重新画出来，实时推送据此过滤（全量／增量都过）。②**续扫基准的来源**——会话结束时 `setOnFinished` 把 `sceneFeed_->latestMarkers()`（场景流末次快照＝终局遍最后推的那份标志点云）`setMarkers` 落 06 仓库（日志「标志点点云落库: N 点（续扫基准/导出就绪）」），下一会话 02 `assemblePipeline` 以仓库标志点快照为续扫基准（非空即覆盖 L4），`dedupSeedMarkers` 净化后 >150 点判「脏账、零种子起步」。今天各会话均落库 20 点（日志逐会话可见）。07 侧已保证验收门拒绝时这份云仍是干净的 20 点（按 id 汇总），否则会是 378／940 点→下一会话无续扫基准｜人工触发·AI 调查｜规范 §2.3
- 261206｜圈选补删隐藏点落库＋关闭会话后带着色显示（人工报「删除的点又回来」「全局优化后光照消失」→ 归因后人工选 A＋「带上法线」→「可以，开始」；未提交；全量 ctest 124/124）：①**隐藏点批次账本**——新文件 `app/LassoRegionDelete.h`（纯逻辑，无 Qt／OpenCV／OSG，可单测）`Scanner::app::lasso_region`：`HiddenBatch{actionSeq, positions}`、`registerBatch`（按下标从全量点拷位置）／`pruneBatches`（动作号已不在视图撤销账本里的批次作废）／`unionDeletedPositions`（视图已删 ∪ 有效批次）。`MainWindow` 接线：`OSGWidget::setLassoFullCloudProvider`＝圈选确认时 `getSnapshot` 取仓库全量点转交错 xyz；`setLassoRegionSink`＝登记批次＋日志 `[删除补删] 本次圈选圈内全量点 N 个…动作号 X`；`editDeletedPositionsUnion()`＝当前有效的「激光已删位置」全集，`syncEditDeletionsToWarehouse`（仓库真删；日志「三维视图已删位置 N 个（另含圈内未上屏补删 M 个）」）与关闭会话时交给 02 的 `setLaserEditExclusions` 都改取它——两处缺一半被删点都会回来；Ctrl+Z 撤销时批次随动作号作废＝隐藏点与显示点一起恢复；关闭会话（materializeEdits）与 ⑤ 重置清空批次与全量点缓存。②**关闭会话后带着色**——`cloudTimer` 重载路径：仓库会话层全量对齐着视线法线时（`snapshotSessionNormals`），改走扫描中同一条 `loadLaserPoints(laser, &laserN)`（方块点＋头灯着色），>200 万点的抽稀对点与法线用同一套下标，不再走不带着色的快照路径；日志「3D 重载 N 点（仓库计数 M；带视线法线·头灯着色）」。法线来源见 07／02 说明同日条｜验证：TDD——`app/tests/test_lasso_region_delete.cpp` 4 用例（登记／撤销收敛／合集／点数；头文件缺时红→实现后 4/4）；`test_scan_hints` 9/9；全量构建绿；窗口层接线无自动化测试，真机待人工（停止→圈选删除→Ctrl+Z→再删→继续扫→关闭会话：被删区域关闭后不冒点、撤销能恢复、激光点有明暗）｜人工触发·AI 实施｜规范 §2.3
- 261206｜⑤重置竞态根治（真机趟 1 实证「重置后数据又回来」；源码已改、构建通过，待真机日志核对；未提交）：`finish_scan` 处理器原样起后台线程调 `scanWf_->stop()`，而 `discardScanSession` 是「`setFinalBAEnabled(false)`→提交→立即 `setFinalBAEnabled(true)`」；后台线程要先等流水线停完才读开关，此时开关已复原＝晚读恒「开」。真机 08:58:46 重置（discard 链完成、仓库全清、3D 清场）→ 12ms 后全局优化照常启动 → 3s 后激光重放把 153 万点入仓、20 个标志点落盘（很可能也是以往「重置后旧标志点回来」的原因之一；以前无激光重放，写回的只有标志点与落盘产物）。修＝处理器在**提交时刻**同步取样 `scanWf_->isFinalBAEnabled()`，按值捕进线程调 `ScanWorkflow::stop(bool withFinalBA)`（02 见其说明）；`CommandGate::submit` 第 ⑤ 步同步点火处理器，取样必早于开关恢复。app 无此路径单测；真机核对＝重置后日志有 `[ScanWorkflow] 收尾跳过终局遍`，其后不再出现 `[GlobalOptim] 启动`／`激光终版入仓`，仓库计数保持 0｜人工触发·AI 实施｜规范 §2.3
- 261205｜扫描期全黑提示＋编辑删除落库接线（人工指令「实现2」「真正删除点的操作要记录进log」「扫描中途开始删除操作，删除操作完后继续扫描或开始全局优化，就可以把隐藏的点真正删除」；未提交）：①**全黑帧提示**——新文件 `app/ScanHints.h`（纯逻辑无 Qt）`DarkFrameMonitor`：采集进行中每帧喂左图均值，<6.0 记暗帧（主程序帧均值实测：关灯 0.7~3.1／激光亮着 3~7 档最低 11），连续 90 帧提示、持续全黑每 900 帧再提示、两次提示 ≥150 帧（亮暗交替不刷屏）；`AppContext::armScanSession` 帧回调只在 `isCapturing()` 时喂、未开采集 `reset()`（相机流常开，就绪态暗图不计），触发时 `JMW_LOG_WARN [帧全黑]`＋`notifyScanHint("画面全黑——请检查亮度档")`；`setScanHintCallback`（持锁替换/调用、与注销互斥，同 setClientCalibNotifyCallback 口径；回调只做 queued 投递）；`MainWindow::showScanHint`＝红色横幅（大字、停留 10s）＋状态栏＋日志 `[扫描提示]`。背景：亮度档被调到 1 档（激光 0／补光 0／曝光 0.2ms）并存成默认档，之后每次开扫相机是黑图、界面无提示，人工以为「启停失效」（日志时间线实证：18:14:07~10 连按下调 5→1 档，之后开扫 `N10 … B0 … L0`，帧均值 0.7~3.1）。②**编辑删除落库**——查清：3D 圈选删除是显示级隐藏（alpha=0），「物理化」两条路在五链里都不通（`ScanPipeline::laserFuse()` 恒空；终版激光云因激光缓存帧=0 恒不产出）→ 仓库会话层一直是原始融合云、导出里被删点还在。现由 `MainWindow::syncEditDeletionsToWarehouse(cause)` 把视图撤销历史的激光已删位置同步进 06 仓库（`PointCloudBuffer::syncEditExclusions`，容差 0.5mm）：调用时机＝`lassoCompleted`（确认删除后；取消＝空操作）／Ctrl+Z 撤销后／关闭会话前（materializeEdits 兜底）；真删时日志 `[编辑真删] 来源=…`＋仓库侧 `[仓库] 编辑删除落库`；点云计数栏随仓库刷新；关闭会话＝删除定案 → `OSGWidget::forgetDeleteHistory()`。③**app 首个单元测试目标**：`app/CMakeLists.txt` 末尾 `BUILD_TESTS` 块（tests/test_*.cpp 每文件一个 gtest exe，与各模块同接法，不进 Qt 守卫）；`app/tests/test_scan_hints.cpp` 9 用例｜验证：TDD——桩态 9 用例 6 红 → 实现后 9/9 绿；相关 ctest 14/14；全量构建绿（exe 19:15）；真机两项待人工（全黑横幅能弹出；扫描中删除→继续扫或关会话→导出无被删点）｜人工触发·AI 实施｜规范 §2.3
- 261205｜激光点随推送携带法线（头灯着色转发，人工定口径「法线＝激光点与左相机光心连线」；未提交）：`SceneFeedAdapter` 两条激光信号 `laserCloudUpdated`/`laserCloudAppended` 加 `const std::vector<cv::Vec3f>& normals`（与点同一道有限性过滤，逐点对齐；空＝本次无法线）；`MainWindow` 两处连接按与点相同的抽稀下标取法线传 `OSGWidget::loadLaserPoints/appendLaserPoints`（AUTOMOC 随头文件重生成 moc）｜验证：构建绿；app 无单测；真机目视待人工｜人工触发·AI 实施｜规范 §2.3
- 261205｜现场两项（人工指令）：①**标定图像全量保存开关**（「把标定的图像都保存下来，我好做算法对照」）——`AppContext::startClientCalibration` 读 env `JMW_CALIB_SAVE_GATE_FRAMES=1` 或标志文件 `config/client_calib_save_all.flag`（任一成立即开，三种启动方式一致；缺省关＝产品原行为每站 10 张）→ `cfg.saveGateDebugFrames`；开启时会话目录落整个会话的标记相位帧左右目（`gate_ok_NNNN[/_R].png`、`gate_fail_NNNN[/_R].png`），启动日志「标记帧全量落盘已开」。现场两轮会话实证（2221/2845 个文件）。②**亮度档改为设置**（「变成设置」）——删除 `applyMeshPreset()`/`applyMarkerPreset()`（261002 起每次新启扫描会话强制套用写死的推荐档；261004 曾撤、261017 恢复）：扫描开始只提示「亮度沿用当前档 N/20」，不发换档命令；档位＝账本设置（08 说明）｜验证：构建绿；exe 提示语核对；app 无单测｜人工触发·AI 实施｜规范 §2.3
- 261202｜客户端标定流程提速 ①UI 事件驱动（人工指令「不改灯序，先做 1,3」）：审查实测（11-29 真机日志＋25 站 p0 帧探针）——标记数据帧周期 160ms（两帧制×5 态，相机 60fps）、门控 gateStation 3.85ms 中位（失败路径 15~16ms）、站落盘 260ms 后台；读数滞后 ≈220ms 均值/450ms 最大，其中 **QTimer 250ms 轮询占均值 125/最大 250**。落地：AppContext 新增 setClientCalibNotifyCallback（onGate/onMarker/onStationCaptured/onSummary/stop 写快照后持 clientCalibMtx_ 内触发；注销同锁，返回后无在途调用；回调契约＝只做 queued 投递、不回取本锁、不碰控件）；MainWindow::requestClientCalibUiUpdate 合并排队（atomic 标志；updateClientCalibUi 入口先清标志再读快照，不丢更新）、构造注册、~MainWindow 首行注销（window 先于 appCtx 析构）、QTimer 250ms→1s 退为帧流停看门狗｜验证：全量构建绿；真实 Qt 事件循环探针（工作线程 160ms 节奏写快照，120 周期×2 轮）：快照写入→UI 刷新 旧轮询均值 77ms/p95 151ms/最大 201ms 且 120 张标记帧只刷 77 张（4.0Hz）→ 新 0.1ms/最大 0.4ms、120/120 张（6.25Hz）；端到端估算 170→95ms（−45%）；全量 ctest 见《开发进度.md》；真机 UI 体感未验（AI 不能起 exe）｜人工触发·AI 实施｜规范 §2.3
- 261129｜实体键与虚拟键状态同步界面（设计 docs/plans/2026-11-29-实体键与虚拟键状态同步-design.md §3.2，08 单一事实源）：订阅 08 事件 117（模式切换红框迁移）/118（按压高亮）/119（15 位掩码灰化，仅变化时发）/120（门禁拦下→最近到达手势对应键红闪，1.5s 内）；界面不再自判七态可用矩阵；虚拟表盘可隐藏（✕＝会话级隐藏标记，三处自动弹出尊重，工具栏「⌨ 按键」重开）；setCaptureMode 反向同步 MenuLogic 模式游标｜验证：app 构建绿＋08 测试绿；真机走查未做（问题段挂账）｜人工触发·AI 实施｜规范 §2.3
- 261129｜摄影测量 Task 10 app 接线（并行会话实施；与客户端标定改动同文件纠缠，随 261130 提交入库——摄影测量 a234060 登记"待其收口后一并提交"）：AppContext 组合根创建 07 PhotogrammetryAdapter（声明序＝逆序析构先亡）＋会话状态跟踪；MainWindow 导航按钮→目录选择→后台重建＋进度弹窗＋完成摘要（queued 切 UI 线程）｜验证：真机 190 张全流程验收挂账（问题段）｜并行会话实施·AI 代笔登记｜规范 §2.3
- 261128｜客户端标定计算流程接线（问题「客户端标定计算链未接主仓」→已解决｜提出 261128｜解决 261128）：AppContext::startClientCalibCompute（采完 25 站自动起算，工作线程；进度/完成回调 queued 切 UI）＋applyClientCalibration（厂家格式全套写 config/：临时目录→独立仓库装载校验→旧档备份 calib_backup_<时间戳>→逐文件原子替换→重载标定仓库）；MainWindow 进度框＋「标定精度」弹窗（逐项对照厂家/验收线→确认保存或放弃）；261129 人工定保存规则：激光项未过禁存、相机项未过可存带提示｜验证：全量构建绿＋真机标定一轮（261129 15:56 保存成功，门禁过）｜人工触发·AI 实施｜规范 §2.3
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
