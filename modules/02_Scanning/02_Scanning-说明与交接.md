> ⚠️ 本目录进度只写在这份文档：更新「现状/日志」须同批派生《开发进度.md》（头部滚动＋问题池），地图按结构变化定点刷——缺一即未完成；目标段与问题取舍由人定，AI 不自行发起更新（规范 §2.3）。

# 02_Scanning · 扫描工作流

## 1. 目标

- 扫描总指挥：装配流水线＋记账会话，串起 08 采集、07 帧处理/收尾优化、03 显示；点火/完成提交毫秒级返回（装配/GBA 均后台线程），门禁失败带因拒绝
- 关键约束：无标定/两表全空拒绝启动；GBA 失败沿初值重融合兜底；五类 L4 产物全落盘
- 注意点：采集启停只认硬件按键（M 键电报）；自身不算帧
〔待人定稿〕——人确认前为 AI 代拟

## 2. 现状

- 扫描总指挥（装配流水线＋记账会话）：达成｜`ScanWorkflow`（IWorkflow 子类，.h 186＋.cpp 686 行）initialize/start/pause/resume/stop 生命周期；start() 后台装配 07（assemble 装表→ScanConfig→attachRing→attachCalib→configure）；EventBus 发 ScanStarted/ScanStopped 开合账
- 串起 08/07/03：部分达成｜07 全接（attachRing/attachCalib/configure）、08 经 app 接（开扫归 M 键＋startFrameStream 帧双投递）；与 03 显示的串接本文件无记载〔待核〕
- 点火/完成提交毫秒级返回（装配/GBA 均后台线程）：达成｜start() 后台装配失败自清理拒启；finish_scan 后台线程执行 stop()（GBA 分钟级不卡 UI）；app 侧 armScanSession 就绪点火
- 门禁失败带因拒绝：达成｜无 ring/无标定时 configure/start 返 fail 不崩、装配失败自清理拒启
- 无标定/两表全空拒绝启动：部分达成｜无标定拒启已证（configure/start 返 fail）；激光温度表全档无 mapData 时空表走同行配对旁路不拒启——与「两表全空拒绝启动」相悖〔待核·目标待人定稿〕
- GBA 失败沿初值重融合兜底：部分达成｜有什么：stop() runFinalBA 构造 07 GlobalOptimObject（冻结→GBA＋位姿图→重融合→解冻推修正云）；261206 起终版激光云随带视线法线入仓（关闭会话后的显示带着色）；终版点云＝收工 TSDF＋MC 网格顶点（07 收工两级回退；261227「融合构网退役至两条线」后无模式开关，config 键 liveCloud／finalCloud 已退役）；收工构网格长自动定档（07，config `tsdf_shell_mc.autoFitGrid`，261227 自 `zg_orig_fusion` 迁入）；缺：失败兜底分支无明证、GBA 迭代=0 降级根因待查（问题段〔待定〕）
- 扫描中数据点云来源可选 TSDF（261222 二期步骤 2，07 实现）：达成｜`operators.pointcloud_fusion.liveCloud`（源码配置缺省 `firstpoint`；`"tsdf"`＝扫描中的仓库会话层／点云计数／显示取 07 数据 TSDF 快照）；本目录不读该键、链路不变——关闭会话的终版点云仍由 `finalCloud` 决定（261220 一期）。真机目视验证已通过（261226 第三趟，见 07 说明问题段）〔待核·目标待人定稿〕
- 五类 L4 产物全落盘：达成｜artifacts/ 五类：poses_optimized／markers_gba／session_meta／scan_laser_final.ply／scan_obs_checkpoint.dat（兼崩溃恢复链）
- 采集启停只认硬件按键（M 键电报）：达成｜app 侧 armScanSession 备会话不启采、开扫归设备 M 键
- 自身不算帧：达成｜帧处理移交 07 ScanPipeline（旧 scanLoop 五 Stage 退役）；记账只记数值不碰帧

## 3. 问题与方法

- 〔待定〕问题：标定数据装载后过 start_scan 门禁联调（现被门禁拒，P0 主链堵点）｜方法：装载真标定数据联调过闸（原全局挂账迁入）｜提出 261102｜解决 —
- 〔待定〕问题：真机五链会话验证待配合（JMW_FIVECHAIN=1）｜方法：真机开五链开关配合验证｜提出 261102｜解决 —
- 〔待定〕问题：GBA 收尾链迭代=0 降级（根因待查）｜方法：真机复验收尾链查根因｜提出 261102｜解决 —

## 4. 日志

- 261227｜融合构网退役至两条线（设计 `docs/plans/2026-12-27-融合构网退役至两条线-design.md`）：`ScanWorkflow::runFinalBA` 装配收工设置改经 `pipeline_->shellMc()` 一个口（exportMesh／requestGridMm／followUiResolution／定档三键＋`tsdf_shell_mc` 其余键），不再装配 Z6 的 GPU／处理器后端与 `finalSourceLegacy`；成品网格上屏读 `finalMeshVertsOcv`／`finalMeshTrisOcv`，日志文案固定「收工 TSDF＋MC 网格」。Release 全量 ctest 142/142。
- 261222｜扫描中数据点云来源透传说明（07 实现；二期步骤 2「并行过渡」，设计 `docs/plans/2026-12-20-点云融合切换TSDF-二期-design.md` §6）：`operators.pointcloud_fusion.liveCloud`（`"tsdf"`＝扫描中的仓库会话层／点云计数／显示取 07 数据 TSDF 快照；`"firstpoint"`＝现役首点代表制，源码配置缺省）；关闭会话的终版点云仍由 `finalCloud` 决定（261220 一期），本目录链路不变。261226 真机两趟（`liveCloud=tsdf`）：停采全量快照入仓 89,700／99,560 点，收工终版走 TSDF 构网顶点 55,882／61,531 点；「扫描中实时增长」261226 第三趟目视验证通过（83 次节流推送、间隔中位 228 ms、快照 14.3 万→96.4 万点单调增长；见 07 说明问题段）｜人工触发·AI 实施｜规范 §2.3
- 261220｜收工定档三键透传（07 实现；二期步骤 1，设计 `docs/plans/2026-12-20-点云融合切换TSDF-二期-design.md` §5）：`runFinalBA` 装配 `GlobalOptimObject::Config` 时多取 `pipeline_->zgOrigFusionAutoFitGrid()`／`zgOrigFusionGridBudgetSlots()`／`zgOrigFusionGridMaxFactor()`（07 `ScanPipeline::start` 读 `zg_orig_fusion.autoFitGrid/gridBudgetSlots/gridMaxFactor`，代码缺省 开／4,500 万／8）；本目录其余链路不变。效果：0.1 mm 档扫大物体时收工构网自动降到装得下的格长，终版点云不再被 Z6 表容量静默截断（点距可能变粗，日志有「终局构网格长定档」行）｜验证：02 编入 exe；全量 ctest 见 07 说明同日条；真机待人工（只跑 Release）｜人工触发·AI 实施｜规范 §2.3
- 261220｜终版点云来源透传＋入仓日志带来源（07 实现终版选源；人工指令「不是就切换成 TSDF 融合」→ 法线口径改定 B「用真表面法线」；未提交）：`runFinalBA` 装配 `GlobalOptimObject::Config` 时取 `pipeline_->pointcloudFinalMode()`（07 `ScanPipeline::start` 读 `config/fivechain_operators.json` 的 `pointcloud_fusion.finalCloud`，代码缺省 `firstpoint`；源码配置 `"tsdf"`，运行副本未动）；`out.laserXyzFinal/laserNrmFinal` 此后可能是 TSDF 构网顶点＋真表面法线（`out.finalCloudFromTsdf` 为真时），本目录「编辑排除→飞点过滤→`pushSessionCloud`→`setSessionCloudNormals`」链路不变；入仓日志改为 `[终局遍] 激光终版入仓: N 点（来源=TSDF 构网顶点／首点重放；替换 C 线中间版）`｜行为差异：终版点数≈Z6 顶点数（12-19 08:45 趟 0.3 mm：首点 ≈289,143 → Z6 顶点 136,662）；关闭会话后的显示变真实明暗；后处理输入与定向参考变为真表面法线（逐点翻成朝最近采集光心）｜验证：02 编入 exe、无自动化测试；全量 ctest 140/140（Release）；真机待人工（只跑 Release；运行副本须先加 `pointcloud_fusion` 节，否则仍走首点）｜人工触发·AI 实施｜规范 §2.3
- 261213｜二进制流式终局落盘、增量编辑排除转发与终局飞点过滤 1000× 提速（已提交推送 `78f03c4`、`7ec33bd`）：
  - **① 终局激光切二进制流式落盘 ＋ 增量编辑排除转发**（`ScanWorkflow.h/.cpp`，`78f03c4`、`7ec33bd`）：`runFinalBA` 落盘 `scan_laser_final.ply` 改调 `exportPLYInterleaved`（真机 911 万点实测 **30 ms**）；新增 `appendLiveLaserEditExclusions` 转发实时链增量删除。
  - **② 终局飞点过滤卡死 159.7 s 导致后处理门禁拒绝**（`ScanWorkflow.cpp`，`7ec33bd`）：**问题描述**——0.1 mm 全局优化报 100% 弹窗关闭后，点击「后处理」连续提示门禁拒绝（当前态 `ScanMarkerLaser`）；**原因分析**——日志实证 `runFinalBA` 终局飞点过滤在 911 万点下耗时 **159,712 ms（2 分 40 秒）**（5 mm `unordered_map` 桶含 ~2,500 点且先查 13 个对角邻格做 ~3 万次无效距离计算才查本格），期间状态机迟迟未切回 `Standby`；**解决方案**——改 100% 数学等价的两级快路：Stage A 先按 `2.88 mm` 子格（体对角线 `2.88×√3 < 5.0 mm`）开放寻址计数，子格点数 `≥ 3` 直接 O(1) 放行（99.99% 零距离计算）；Stage B 仅对极少数稀疏点建 5 mm 扁平 CSR 本格优先复核；**测试结果**——构建与回归通过，911 万点飞点过滤 159.7 s→**< 0.2 s**（配合 app 弹窗改由 `sessionEnded` 关闭，消除后处理门禁误拒）。

- 261206｜终局遍改走「删除账」＋撤掉「终版云按位置 0.5mm 剔除」（人工报「删除了那一部分的点后，继续扫描，扫描仪没动，那一部分的点扫描不出来了」；未提交）：`runFinalBA` 把两本删除账合并后 `GlobalOptimObject::setLaserEditLedger`——①已定案的（续采时 07 把已删点从融合算子真正移除）带帧水位，只对定案之前的帧排除：不动扫描仪重扫出来的点是新的，留在终版里；②未定案的（关闭会话时仍有效的撤销历史 `laserEditExclusions_`，app `materializeEdits` 注入）对全部帧生效（原口径）。原「终版云按位置 0.5mm 剔除」第二道（261018）随之撤掉：它分不清新旧点，会把定案后重扫出来的点一并剔掉；按来源帧的排除已覆盖其职责。账本的体素以账本自己的为准（格键按它算的），不覆盖成重放体素。日志「[终局遍] 激光编辑排除（按来源帧）: 未定案 N 个位置＋已定案 M 格」｜验证：02 编入 exe、无自动化测试；07 对象级用例 `LaserReplayHonorsSealedLedgerWatermark`＋实时链全流程用例的终版重放段覆盖账本语义（含 0.5mm 容差：被删格边界外侧容差内的邻格点同样排除——覆盖原第二道的职责）；带删除集的真机数据离线对账未做｜真机首测（20:01~20:03）：关闭会话「激光编辑排除（按来源帧）: 未定案 0 个位置＋已定案 2 组（43522 个位置）」→ 不参与重放 50.3 万原料点，终版 105,056 点，两块被删区域重扫出来的点留在终版｜待人工确认｜人工触发·AI 实施｜规范 §2.3
- 261206｜会话内续采的 02 侧接线（07 实现，人工「现在做」；未提交）：①新增 `ScanWorkflow::setLiveLaserEditExclusions(pts, tolMm)`——app 在圈选删除／撤销后同步仓库「已删位置集」的同一处调用，把同一全集、同一容差（0.5mm）转给实时链（`pipeline_->setLiveEditExclusions`）：圈选删除不改融合算子里的点云，M 停采（链保活）后 M 启采续跑期间的推送会把已删点重新画出来，实时推送据此过滤。②`pause()/resume()` 逻辑未改：`pipeline_->pause()/resume()` 的语义由 07 按开关 `session_resume.keepChainAlive` 分流（开＝链保活暂停／原链续跑；关＝原行为：转停止／恒失败）；`resume()` 失败照旧返回 fail（app 现在会如实记错误）。观测账本随 pipeline_ 存活、续采不中断，终局遍读到的仍是整会话的观测｜验证：02 编入 exe、无自动化测试；07 对象级用例覆盖实时链行为（见 07 说明同日条）；真机待人工｜人工触发·AI 实施｜规范 §2.3
- 261206｜终局遍接入「激光重放位姿一致性门」配置（07 实现，人工「可以，按建议」；未提交）：`runFinalBA` 装配 `GlobalOptimObject::Config` 时从 `pipeline_->laserPoseVoxelGate()／laserPoseVoxelInflateMax()` 取值（07 `ScanPipeline::start` 读 `config/fivechain_operators.json` 的 `global_ba.*`；源码缺省关、运行目录副本开＝真机验证态）。门拒绝时：终版激光＝扫描中看到的点云（带法线入仓），终版标志点＝07 按实时位姿逐 id 汇总的干净点（每个标志点一个）；`out.gbaMarkers` 为空，故本目录「GBA 终版标志点入 06 仓库」「L4 markers_gba 落盘」两步不走——L4 保留上一份被采用的会话产物；仓库标志点由会话结束时 app 的「末次快照落库」写入＝这 20 个点，下一会话续扫基准与终版点云同系。此前拒绝路径会把 5mm 重放的几百个散点落库，净化后 >150 即被 `dedupSeedMarkers` 判「脏账、零种子起步」｜验证：02 编入 exe、无自动化测试；真机趟 3/4 留存数据离线审计（07 `FcReplay.GbaCheckpointPoseAudit`）两趟均成立；真机待人工（关闭会话日志应有「激光重放位姿一致性」「marker 终版云=实时位姿逐 id 汇总」「标志点点云落库: 20 点」）｜人工触发·AI 实施｜规范 §2.3
- 261206｜终版激光视线法线随终版云入仓（人工报「全局优化后激光点的光照没有了」→「带上法线」；未提交）：`runFinalBA` 取 `out.laserNrmFinal`（07 激光重放给出，与 `laserXyzFinal` 逐点对齐；数量不齐＝弃用），随「编辑排除」「飞点过滤」两道同步剔除保留点对应的法线；入仓后 `setSessionCloudNormals(finalNrm)` 走 06 既有会话法线通道（仓库侧按已删位置记忆再滤点会让法线错位——02 同容差的编辑排除已先行剔除，正常对齐；不齐则不设，显示不带着色、不崩不错位）。日志 `[终局遍] 终版激光视线法线入仓: N 点（关闭会话后的显示带着色）`／「终版激光无法线（重放未提供）——显示不带着色」／「法线数与点数不齐——不设」。法线定义与扫描中头灯着色一致：点位置 − 采集它的那一帧的相机光心（修正后位姿 t）。显示侧（app `cloudTimer`，见 app 说明同日条）在仓库法线对齐时改走带着色路径｜验证：02 编入 exe、本段无自动化测试；真机趟 3 数据离线审计（07 `FcReplay.GbaCheckpointPoseAudit`：终版 182.97 万点、法线逐点对齐、抽样单位长无异常）；全量 ctest 124/124（787s）；真机待人工（关闭会话后 3D 激光点应有明暗，日志有「视线法线入仓」与「带视线法线·头灯着色」）｜人工触发·AI 实施｜规范 §2.3
- 261206｜终局遍把已删激光点按来源交给全局优化排除（人工报「删除的点全局优化后又出现」；未提交）：`runFinalBA` 在 `GlobalOptimObject` 装配前 `setLaserEditExclusions(laserEditExclusions_)`——被删融合点所在体素格里的原料点不参与激光重放（07 `laser_edit_exclusion.h`；按实时位姿判格，重放体素与实时链同源 `effectiveVoxelSizeMm`）。原「终版云按位置 0.5mm 剔除」保留为第二道（真机趟 3：被删 28.5 万点它只拦住 4.5 万——原料点位移中位 3.0mm、仅 1.5% <0.5mm）。该趟「删除的点回来」另有显示抽稀的原因（扫描中视图 >150 万点隔一显示一，圈选删不到隐藏点；见 `开发进度.md` 问题池），本目录未改｜验证：07 单测覆盖排除逻辑；02 侧接线无自动化测试，待真机日志「激光重放按来源排除已删点」｜人工触发·AI 实施｜规范 §2.3
- 261206｜收尾意图按值传入＋重放体素取 07 单一事实源（真机趟实证的两个原有问题；源码已改、构建通过，待真机日志核对；未提交）：①**⑤重置后终局遍照跑**——`stop()` 原在流水线停完后才读 `finalBAEnabled_`；app `discardScanSession` 是「开关置关→提交 finish_scan→立即恢复默认」，后台收尾线程晚读恒「开」：真机 08:58 重置 3s 后 GBA＋激光重放照跑，153 万点＋20 个标志点写回刚清空的仓库＝重置未生效。现 `Result stop(bool withFinalBA)`（走不走由提交时刻取样的入参决定；参数名不取 runFinalBA——会遮蔽同名成员函数，首编即因此报错；跳过时 WARN `[ScanWorkflow] 收尾跳过终局遍`），`stop()`＝`stop(finalBAEnabled_)`（关停路径沿用开关），新增 `isFinalBAEnabled()` 供 app 提交时刻取样。②**重放体素分叉**——`runFinalBA` 原自钳「界面档 <0.25 用 0.25」，而实时链（07 `ScanPipeline::start`）是「<0.25 用五链默认 0.5」：界面档 0.1mm 时趟 2 实时 225 万→终版 417 万点、飞点过滤 0.7s→8.9s；现改取 `ScanPipeline::effectiveVoxelSizeMm(界面档)`（07 单一事实源），日志 `[终局遍] 激光重放体素 Xmm（界面档 Ymm…）`。两处均无自动化测试（02 编入 exe）——验证靠读码＋下次真机日志（重置后不应再出现 `[GlobalOptim] 启动`；正常关闭应见「激光重放体素 0.5mm」）｜人工触发·AI 实施｜规范 §2.3
- 261102｜现状改目标达成对照制（对象级细节精简，证据留真名）｜规范 §2.3
- 261102｜转四段新制：目标待人定稿；问题段自下一步+全局挂账迁入（均〔待定〕）｜规范 §2.3
- 261102｜现状段按存量文档颗粒度扩充（源：docs/存量档案/模块功能/02＋代码实测校准）｜—｜—
- 261102｜目标段升级：颗粒行＋量化锚（规范 §2.3 新规）｜人工触发·AI 代笔｜规范 §2.3
- 261102｜首次建立本说明（人工触发·AI 代笔，事实经代码实读核实）｜基线＝「现状」段｜—
