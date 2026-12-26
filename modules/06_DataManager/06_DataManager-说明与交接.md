> ⚠️ 本目录进度只写在这份文档：更新「现状/日志」须同批派生《开发进度.md》（头部滚动＋问题池），地图按结构变化定点刷——缺一即未完成；目标段与问题取舍由人定，AI 不自行发起更新（规范 §2.3）。

# 06_DataManager · 数据管理

## 1. 目标

- 数据底座：标定仓库/点云仓库/帧环形缓冲/帧增强（按帧温查表）/会话记账/终局产物落盘；采图与计算解耦（量化锚：30 文件＝10 对实现＋10 纯头、5 项单测，261102 实测；**点云仓库存储、编辑真删与流式导出面向最大 5000 万点云规模设计**，261213 人工定标）
- 注意点：缺表拒绝开扫；SlotRing 单生产者铁约（仅采集回调单线程写、槽位构造期定死无 resize）

〔待人定稿〕——人确认前为 AI 代拟

## 2. 现状

- 标定仓库：达成｜CalibrationRepository（JSON 单文件＝07 序列化载荷＋外层 meta，mutex 全量护，解析→校验→临时文件＋原子改名；默认 config/calibration.json＋合并工厂档）＋CalibSessionData（load 三键：initialParams 透传/targets 每条 16 数/boardPoints，后两键缺或空数组即拒绝）
- 缺表拒绝开扫：达成｜两表全空 assemble 必 fail；readyForScan 查缺样清单（缺哪报哪），stereo()/stereoTempTable()/planeMapTiers() 类型化取数
- 点云仓库：达成｜PointCloudBuffer 双实现 IPointCloudSink＋ICloudWarehouse，shared_mutex（融合写/渲染并发读）；beginCloudSession 折叠既有为基线＋pushSessionCloud 快照替换单调不减；标志点 setMarkers/snapshotMarkers 独立锁＋版本号（globalId 只走内存，落盘只有坐标）；exportCloud/exportMarkers 走 file_io 按扩展名分派（file_io 兼收 ply/pcd/xyz/txt＋STL/OBJ 网格＋标志点 JSON，PCD 头缺陷锁定不修）；旧写口 pushPointCloud/replacePointCloud 待正式口稳定后退役〔待核〕
- 帧环形缓冲：达成｜SlotRing<T> 原子槽位环（Overwrite 扫描环 16 槽满则覆盖最旧永不阻塞／Backpressure 姿态环 8 槽阻塞等 done() 腾位）＋FrameBuffer（IFrameSink 保最新帧，默认 60 槽 DropOldest）＋RingBuffer（溢出三策略 DropOldest/DropNewest/Block，pop 带超时）；姿态环生产写侧未接（01 侧 TODO，真机联调补）〔待核〕
- SlotRing 单生产者铁约：达成｜单 mutex＋双条件变量（写侧等腾位/读侧等新帧），仅采集回调单线程写、槽位构造期定死无 resize；读法契约先 waitFor(frameId) 再 read()（近似语义）
- 帧增强（按帧温查表）：达成｜`enrich` 无状态自由函数：帧温就近选档（并列取低温档；261125 起带滞回——新档须比当前档近出档距的 50% 才切换，帧温正落在档心时照常切换，保持旧档时温度偏差上界 0.75 个档距；上一帧档号由 `ScanSessionData::pushFrame` 持有并传入）填 CalibSnapshot 入 EnhancedFrame（灰度 host 副本；T/V 判定与 scanMode 由 `ScanSessionData::pushFrame` 随帧填入；档数据形态 TempTableTypes——立体侧 Matx、激光侧仅档温索引归 07/09 显存）；两表皆空才 fail（装配期已拒，正常到不了）→丢帧不写环＋droppedFrames 计数（首丢告警）；单表空 tier=-1、越界钳制首末档均＋warning 仍入环
- 会话记账：达成｜ScanSessionData assemble 装两表＋pushFrame 帧唯一入口（查表→写 16 槽 Overwrite 环）；CycleUnit 周期打包（marker 左右＋N×2 激光管帧偶左奇右＋周期温度）
- 终局产物落盘：部分达成｜WorkflowArtifactStore L4 字节仓就绪（put/get/list/remove＋key 消毒映射文件名、put 临时文件再改名、版本头 [8B 魔术字][4B 版本][4B 长度] 不匹配返失败不崩），02 装配期探查 markers_gba（软先验＋seed）、终局遍三产物落 artifacts/；缺 WorkflowArtifactStore 用例（test_file_io 仅死 include）＋GB 级激光云不入 L4 仓只存索引
- 采图与计算解耦：达成｜三 Sink 契约 IFrameSink/IPointCloudSink/IDeviceStateSink（依赖倒置，08 不反依赖实现；铁律「06 不链 08」，测试 exe 叶子例外）＋IWorkflow（initialize/start/pause/resume/stop，01/02/04 实现）；配套 DeviceStateCache（按 deviceId 只存最新，08 写/UI 轮询读）、ParameterManager（variant 四类型＋类型化 getter＋相机/扫描预设组，app 持有注入）；点云 Sink 现仅测试路径用〔待核〕
- 量化锚 30 文件＋5 项单测：达成｜261102 实测 30 文件＝10 对编入 DataManager.dll＋10 纯头（接口 5 件不入库源）；tests 5 项 38 用例＝calib_repository 17/cloud_warehouse 6/scan_session 4/calib_session 3/file_io 8

## 3. 问题与方法

- 〔规划中·261213 人工定标；第一期 C/D 与删除提速已落地 `78f03c4`、`7ec33bd`〕问题：**点云仓库与文件 I/O 面向最大 5000 万点云规模的内存与性能预算**。第一期已落地：二进制流式 `exportPLYInterleaved`（911 万点 30 ms）、`PointCloudBuffer` 扁平单格两遍 O(N) CSR 删除索引＋8 线程并行筛选＋增量 `appendEditExclusions`；二期仍待：`PointCloudBuffer::getSnapshot` 只读共享视图免整份拷贝与 5000 万点满载压测｜方法：待第一期真机满载压测后按设计推进二期｜提出 261213｜解决 —
- 〔待定〕问题：droppedFrames 与 10 故障桥对账口径复核｜方法：对齐两侧丢帧/故障计数定义，统一归属与报表口径｜提出 261102｜解决 —
- 〔待定〕问题：L4 落盘与 04 免文件中转链路验收｜方法：验收 artifacts/ 三产物落盘＋04 STL 导出免文件中转全链｜提出 261102｜解决 —

## 4. 日志

- 261222｜会话层法线写口升入接口（二期步骤 2，07 数据 TSDF 快照路径经接口调用；人工「批准，自动做完」）：`ICloudWarehouse::setSessionCloudNormals(const std::vector<float>&)`（缺省空实现）＋`PointCloudBuffer` 同名成员加 `override`——行为不变（仍按最近一次推送的滤除下标逐点对齐）。为什么：07 只持仓库接口，而该口原只在具体类上。验证：Release／Debug 全量 ctest 各 142/142（含 `test_cloud_warehouse`）｜人工触发·AI 实施｜规范 §2.3
- 261213｜5000 万第一期 C/D（二进制流式 PLY＋扁平编辑删除索引）与圈选删除 19× 提速（已提交推送 `78f03c4`、`7ec33bd`）：
  - **① 二进制流式 PLY 导出替代 ASCII**（`file_io.h/.cpp`、`tests/test_file_io.cpp`，`78f03c4`）：**问题描述**——大点数 `scan_laser_final.ply` 按 ASCII 格式化写出慢且体积大；**原因分析**——原 `exportPLY` 逐点文本格式化并需额外 `Point3f` 转换拷贝；**解决方案**——新增零拷贝交错缓冲二进制流式接口 `exportPLYInterleaved`，并将 `exportPLY` 默认格式改为二进制（`importPLY` 原生支持）；**测试结果**——`test_file_io` 9/9 通过，真机 911 万点终版激光落盘实测 **30 ms**。
  - **② 编辑删除索引扁平化＋去排序两遍 O(N) 直建＋增量追加＋并行筛选**（`PointCloudBuffer.h/.cpp`、`tests/test_cloud_warehouse.cpp`，`78f03c4`、`7ec33bd`）：**问题描述**——1,500 万点场景连续圈选 6 次时，累计 1,493 万已删位置导致单次删除仓库落库暴涨至 **4.39 s**（越删越慢）；**原因分析**——先用 `unordered_map<i64,vector>` 占 3.5~5 GB 内存，第一期首版扁平化虽省内存但每点展开 ~3.4 倍邻格（5,040 万条）且每次删除对全部历史位置单线程 `std::sort`（$O(N\log N)$）；**解决方案**——`FlatExclIndex` 每点仅存本格 1 份，两遍开放寻址计数→前缀和→直写 CSR（零 `std::sort`、查询按边界探邻格），8 线程并行筛选仓库/暂存点；新增 `appendEditExclusions` 仅用本次新增批次建小表过滤（历史位置追加进原始表，推流时惰性建全表；容差增大或 Ctrl+Z 撤销自动走全量）；**测试结果**——`test_cloud_warehouse` 21/21 通过（5 万点大批量全量删＋撤 4 ms；新增 `AppendEditExclusionsIncrementalLazyPushAndUndo` 覆盖跨 2 mm 格界增量删/惰性滤波/撤销），真机累计 912 万位置删 102 万点耗时 4.39 s→**0.23 s**（19× 提速）。

- 261206｜点云仓库编辑删除定案（人工报「删除了那一部分的点后，继续扫描，扫描仪没动，那一部分的点扫描不出来了」；未提交）：`ICloudWarehouse::commitEditExclusions()`（接口缺省空实现）＋`PointCloudBuffer` 实现——清掉「已删位置」记忆与暂存点且**不放回**（与 `beginCloudSession()` 的「记忆随会话作废」同义，但不折基线）。为什么：续采（M 启采）时 07 把已删点从实时融合算子里真正移除，此后不再需要按已删位置过滤推送——若仓库仍记着已删位置，不动扫描仪重扫同一块的点会被滤掉、入不了仓。调用方：07 `FiveChainAdapter::sealPendingDeletions`（续采时静默态）。日志「[仓库] 编辑删除定案: 暂存点 N 个出账（不放回）、已删位置记忆清空」｜验证：`test_cloud_warehouse` 18/18（新 1：定案后同位置的点可入仓、同步空集不放回、暂存点出账；先红后绿）｜真机首测（20:01~20:03）：两次续采后各有「[仓库] 编辑删除定案: 暂存点 7861／14011 个出账（不放回）」，此后重扫到的点正常入仓｜待人工确认｜人工触发·AI 实施｜规范 §2.3
- 261205｜点云仓库编辑删除记忆（人工裁定：扫描中途删除操作一结束即真删，之后继续扫描或直接全局优化，导出都不得再含被删点；真删操作须记日志；未提交）：`PointCloudBuffer::syncEditExclusions(deletedPositions, tolMm)`——让仓库「已删位置集」＝入参：新进集合的位置把仓库内 tolMm 内的点移出（暂存备撤销）；已不在集合里的（撤销）把暂存点放回会话层尾；之后 `pushSessionCloud`/`appendSessionCloud` 自动滤掉已删位置附近的点（五链融合云不做物理移除、全量推送会把被删点带回）；`beginCloudSession()`/`clear()` 清空记忆与暂存（新会话重扫的区域可正常入仓）。实现：2mm 粗格哈希、查询只查本格一次（位置离格界 ≤容差时同时登记进邻格，≤8 格）——全量推送百万点级每点 1 次查找、已删集为空时零开销；颜色/会话法线随点同步剔除保持对齐；基线内被删时 `cloudBaseCount_` 同减。日志：有变化时 WARN `[仓库] 编辑删除落库: 本次真删 N 点（基线／会话层）｜撤销放回｜已删位置｜仓库余`；推送滤除 >0 时 WARN。旧口 pushPointCloud/replacePointCloud 不滤（兼容/测试路径）。背景见 app 说明同日条｜验证：TDD——桩态 `test_cloud_warehouse` 新增 11 用例全红 → 实现后 17/17 绿（移除／后续推送滤除／撤销放回／部分撤销／0.5mm 容差／跨格界命中／新会话清记忆／基线计数／法线对齐／导出口径／幂等）；07 契约指纹因本头文件改动而变（06 在 07 闭包内，exe/DLL 已成套重编 19:04~19:15）；真机待人工｜人工触发·AI 实施｜规范 §2.3
- 261125｜温档查表加滞回（本条 261212 同步时补记）：`enrich` 增带上帧档号的两参（缺省 -1＝无前帧，老调用不变），新档须比当前档近出档距 50% 才切换｜背景：261121 实测帧温在档边界抖动，全天 19 次查表 15 次翻档，相邻帧重建基准不同致点云错层｜验证：`test_scan_session` 新增 `TierHysteresisSuppressesBoundaryJitter`（共 5 用例）｜提交 e0a02c3
- 261102｜现状改目标达成对照制（对象级细节精简，证据留真名）｜规范 §2.3
- 261102｜转四段新制：目标待人定稿；问题段自下一步+全局挂账迁入（均〔待定〕）｜规范 §2.3
- 261102｜现状段按存量文档颗粒度扩充（源：docs/存量档案/模块功能/06＋代码实测校准）｜—｜—
- 261102｜目标段升级：颗粒行＋量化锚（规范 §2.3 新规）｜人工触发·AI 代笔｜规范 §2.3
- 261102｜首次建立本说明（人工触发·AI 代笔，事实经代码实读核实）｜基线＝「现状」段｜—
