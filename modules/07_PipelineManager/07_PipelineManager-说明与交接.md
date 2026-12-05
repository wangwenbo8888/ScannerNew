> ⚠️ 本目录进度只写在这份文档：更新「现状/日志」须同批派生《开发进度.md》（头部滚动＋问题池），地图按结构变化定点刷——缺一即未完成；目标段与问题取舍由人定，AI 不自行发起更新（规范 §2.3）。

# 07_PipelineManager · 流水线管理

## 1. 目标

- 帧处理引擎：并行调度底座＋五条流水线（姿态/标定计算/扫描五链/全局优化/后处理）；PipelineManager.dll 契约热更（改实现不改公共头＝换 DLL 即生效）
- 量化锚｜五链对拍 399/399 全同；全量 ctest 110/110（261026）；拆分匹配 80-85 优于整版 67-73
- 注意点｜调度底座零算子知识（GPU 链经 LaneHooks.gpuChain 注入，frontReady()＝ccl 就绪点，勿破坏）；07_session 已退役勿复活

〔待人定稿〕——人确认前为 AI 代拟

## 2. 现状

- 并行调度底座：达成｜`sched/` 在库——SchedulerRuntime（抓帧→占 GPU 槽→pChain 汇合＋看门狗 250ms）/CpuTopology/PCoreBroker/GpuSlotService/FrameResultQueue＋IFrameSource/SchedConfig
- 五条流水线（姿态/标定计算/扫描五链/全局优化/后处理）：达成｜`posture/` PosturePipeline＋`calibcompute/` CalibComputePipeline＋`pipelines/scan/` ScanPipeline＋`fivechain/` 五链执行器＋`globaloptim/` GlobalOptimObject＋`postprocess/` PostProcessPipeline，全编入 PipelineManager.dll
- 契约热更：达成｜`api/jmw_pm_contract.h` 契约指纹机制（与 09 互锁）——改实现不改公共头＝换 DLL 即生效
- 调度底座零算子知识：达成｜GPU 链经 LaneHooks.gpuChain 注入、第 4 参 frontReady()＝ccl 就绪点，机制层不含算子知识
- 07_session 已退役勿复活：达成｜现库会话体＝ScanPipeline 六态状态机；旧对象「以现库为准」不在库〔待核：现状段未点名 07_session〕
- 五链对拍 399/399 全同：达成｜五链与沙盒实证等价（离线对拍 399/399；test_fc_replay＝对拍件）
- CCL 门限接线：达成｜FiveChainAdapter.cpp 读 operators.ccl 配置注入 cclMinArea_（原硬编码 800 不读配置；261102 在线调参修复，标志点链全通 det=19 match=21）
- 五链 probe 抽检转储：达成｜`fivechain/fc_probe`＋fc_executor 快照制接线（产出段 D2H 宿主快照→E 段纯 CPU 落盘，命名对齐 scan_replay 可离线对拍）＋app 侧限量停采/界面开关；开关与挑帧在 config/fc_dump.json probe 段（enabled/maxFrames/frames/dir 可配）——261103 落地当天完成两案数据闭环
- 双参数定档 261103：达成｜conic rowOffsetPx=1.0（五点试验通过数 3/16/18/10/0，重建半径恰 3.00mm）；laser_reconstruct maxDepth=550（原 360<工作距离 448 致激光 3D 恒 0，修后 2.4 万点/帧 Z 437~448）——均写入 config/fivechain_operators.json 带定档注释
- 显示推送链治理 261103：达成｜display_push 四旋钮 JSON 化（minIntervalMs/fullEvery/plyEvery/displayMaxPoints，改配置重启生效）；[FC-RSTAT] 推送诊断遥测（5 秒窗口计数器，定位刷新率问题的权威口径）；30Hz 定档（33ms/900，实测送达 ~21Hz 间隔 48ms 稳定）
- 成簇根因定案 261103：达成｜五步排除法（定时器粒度/UI 绑核/pushAvg=2ms/相机到达 16.7ms 均匀/E 段探针）锁定 markerLanes=3 重排缓冲结构性 3 帧放行——21Hz 天花板由并行车道数决定（3 车道×48ms/帧簇＝62.5fps≈60fps 吞吐正常但显示端成簇）｜挂账：markerLanes=1 试验或独立推送线程
- 五链捕获流非阻塞（261202）：达成｜FiveChainExecutor `upS_/gS_/gS2_/cS_/fS_`、FiveChainAdapter `dlStream_` 类内初始化 `cv::cuda::Stream(cudaStreamNonBlocking)`；诊断口 `FiveChainExecutor::captureStreamsNonBlocking()`；CUPTI API 时间线/返回码追踪 `JMW_CENSUS_TRACEAPI=<file>`（cuda_census v4）；本目录零 legacy 流操作（无 Stream::Null/无流 download/同步 memcpy），无隐式屏障依赖；**结果中性实证**：阻塞/非阻塞两版 399 帧回放 report 逐位相同
- 精细组 07 接线首次被测试覆盖（261202）：达成｜`FiveChainAdapter::fineRowModeWiring()` 诊断口＋`FineRowModeWiring` 用例（实时链仿真口径）——行模式实例 flatRowL_/R_ 只在 `startRealtime` 建（回放 harness 不建，回放测不到精细路径）
- 〔待定〕问题：399 帧金样对拍 `All399ReportParity` 基准陈旧——`speed_optimize/out/report.csv` 为 11-01 旧构建产物（早于 V5 匹配/融合门等改动），用例对计数列硬断言在帧 7 即失败（改动前同样失败）｜方法：用当前构建重新钉基准（跑一遍 399 帧→覆盖 out/report.csv）并确认计数列稳定，再恢复用例有效性；需人工定夺基准口径｜提出 261202｜解决 —
- 全量 ctest 110/110（261026）：达成｜tests/ 21 件测试源（sched 7＋posture 3＋calib 3＋scan 3＋postprocess 2＋globaloptim/eventsink/fc_replay 各 1）双绿
- 拆分匹配 80-85 优于整版 67-73：部分达成｜五链拆分版在库且 399/399 对拍全同；该组匹配率数值现状段无实测记录〔待核〕
- 摄影测量后台重建（261129 Task 9 落地）：`pipelines/photogram/PhotogrammetryAdapter`——组合 09 摄影测量算子族（config→detect→reconstructDense）；会话/线程/进度/取消照抄 CalibComputePipeline（start=后台 run attach 的目录、stop=cancel+join）；事件码 1810 完成/1811 失败（1800/1801 为 B 标定占用）；核心（检测+重建）可测试注入（假核心走全编排链）；重建结果经 setResultSink 回调透出（Task 10/11 app 挂点）。单测 6 用例（生命周期/取消/事件/端到端最小目录）全过

## 3. 问题与方法

- 〔待定〕问题：扫描融合云「粗鬼影」——错配簇占帧多数时两道门一起弃好保坏（261203 10-06 回放实证：c314/c350 两帧贡献 98% 的离面>10mm 点；双峰深度正确簇 ~320mm/鬼影簇 ~270mm、鬼影占 63~70%，帧中位落在鬼影上→视差门 ±65px 与帧平面门 15mm 均按帧中位/帧 PCA 取向；位姿本身正确）｜方法：融合前加「与已融合体素贴合率」一致性门（该两帧贴合率 8~29%、正常帧 >99%），或视差门改按轨迹/地图预期深度取中位；需真机复验｜提出 261203｜解决 —
- 〔待定〕问题：扫描融合云「细晕」——离面 3~10mm 体素占 2.2%，93% 来自 fuse 兜底帧、集中在中后段，沿线成连续段（段内视差平滑、段界 uR 跳 ~2.5px）＝匹配环节按段给了不同预测/线号；运动模糊与位姿刚性倾斜假设均已排除；匹配器内部根因未钉死｜方法：候选 `laser_match_scan_v3.match_threshold` 10→5（回放：输入点 6.29M→9.06M、鬼影 0.22%→0.00%、晕 2.23%→2.04%，覆盖均匀、耗时不变；产线 config 未改，须人工批准＋真机验证）；治本＝逐线 uR 偏差烘表｜提出 261203｜解决 —
- 〔待定〕问题：`CycleProducts::laserXyzHost` 在 07 内无任何写入点（仅 FiveChainAdapter 读取）——GBA 激光重放原料恒空、`laserDzMm` 恒 NaN；env 门控用例 `GbaOptimizedMarkersAndLaser` 实跑失败（「逐帧激光缓存为空」，ctest 不跑该用例故未暴露）｜方法：fuseLoop 自 E 块拷出本帧设备系 xyz 填入（沙盒同款），恢复用例有效性｜提出 261203｜解决 —
- 〔待定〕问题：真机面片扫描配准间歇（261205 现场：hold 56%/skip 23%/fuse 19%/flow 3%，光流近失效、兜底受 ≥4 有效标志点门槛限制反复翻转，点云成批出现；每趟开扫 15~20s 才首次配准；扫描期激光点显示不走法线着色）｜方法：查光流在该场景失效原因/兜底成功后接续光流/短 hold 位姿插值；显示按融合法线算逐点明暗；均待人工立项｜提出 261205｜解决 —

- 〔待定〕问题：真机五链会话验证未做｜方法：JMW_FIVECHAIN=1 跑面片扫描，对比旧 lane 点云/精度/吞吐｜提出 261102｜解决 —
- 〔已解决〕问题：`test_fc_replay` 整链回放 1a 大图捕获**间歇崩溃**（~15~20%：`GpuMat::copyTo … operation failed due to a previous error during capture`＝901，第二轮 1a 捕获 slot=2 后触发）｜根因（261202 CUPTI API 追踪 `JMW_CENSUS_TRACEAPI` 实锤）：标志点 lane 线程 CCL 的同步 `cudaMemcpy`（legacy 默认流）撞上 1a/1b 对**阻塞流**（OpenCV 默认建流）的捕获——legacy 流对阻塞流隐式同步依赖 → 906 `StreamCaptureImplicit` 作废捕获 → 本流后续 901；ThreadLocal 模式只豁免他线程的"unsafe API"检查，不豁免这条隐式依赖规则｜方法：捕获流一律非阻塞——`upS_/gS_/gS2_/cS_/fS_`（FiveChainExecutor）与 `dlStream_`（FiveChainAdapter）类内初始化 `Stream(cudaStreamNonBlocking)`（与 fS_ 低优先级 wrap 同法）；回归：机理复现用例（阻塞流→被作废 / 非阻塞→完好）＋执行器五流标志用例；验证回放 60/60 零崩溃（修前同口径 11/55）｜提出 261201｜解决 261202
- 〔待定〕问题：融合流"低优先级"功能从未生效——`fc_executor.cpp` 构造里 `cudaDeviceGetStreamPriorityRange(&lo, &hi)` 首参＝最低优先级（数值最大 0）、次参＝最高（如 −5），条件写成 `lo < hi` 恒假 → fS_ 一直是普通流，"融合流低优先级已启用"从未打印（设计默认开，B2 归档§四b）｜方法：条件应改 `lo != hi`（一行），但启用会改变融合核调度优先级（行为变更）——是否启用待人工裁决｜提出 261202｜解决 —
- 〔已解决〕问题：`test_posture_pipeline` 偶发挂起/崩溃（261202 全量 ctest 卡 #20 17 min：3 线程自旋，正常 2.9 s；单独复跑 10 次 1 次退出码 0xC0000374 堆损坏，均在首个用例 CollectAllAndAutoClose；此前 4 轮全量均过）——根因＝测试账本 `seen`（`std::shared_ptr<std::set<uint64_t>>`）在 `eFinalize` 里被多 lane 并发 `insert`、主线程 `waitUntil` 并发读 `size()/count()`，无锁写坏红黑树；生产 `PostureConfirmTable` 按多 lane 并发设计带逐目标锁、`FakeSceneFeed` 用 atomic，均无此问题｜方法：账本改 `SeenLog`（互斥包装 set，接口 insert/size/count 不变），只动测试｜提出 261202｜解决 261203
- 〔待定〕问题：算子/流水线与工作流未解耦（D1-D3）｜方法：api 契约层＋替换工作流（docs/plans/2026-10-25-算子流水线独立替换-解耦目标与计划.md）｜提出 261102｜解决 —
- 〔待定〕问题：激光匹配现为固定视差 30px 近似｜方法：激光查表匹配接入｜提出 261102｜解决 —
- 〔待定〕问题：lane 冻结 dump 待分析｜方法：栈帧分析定位卡死根因｜提出 261102｜解决 —
- 〔待定〕问题：五链 v1 限制未补齐｜方法：A 模式/暂停续扫/检查点/marker 编辑账本逐项补齐｜提出 261102｜解决 —
- 〔待定〕问题：resume 持久水位决策与 v1 现码不符（决策称 resume 不得从 0 重扫；现码 pause＝停止、checkpoint 不在库）｜方法：待人工裁决去留｜提出 261102｜解决 —
- 〔待定〕问题：激光点飞离标志点平面（离线回放 399 帧正确、在线实拍飞出；已排除新旧标定差异/对比度增强/坐标系偏移；嫌疑 CMTT 表(10-13)与 camera_calib.json(10-31) 微差被查表匹配放大，或在线图像特性[增益噪声]对 steger→undistort→interp→match 链的累积影响）｜方法：用在线 dump 帧过离线回放路径跑，定位「图像内容」还是「在线处理路径」问题｜提出 261102｜解决 —
- 〔待定〕问题：相机内参标定未启用 LU 求解（09 算子已预留 calib_flags 通道：intrinsic_calib_cpu.h:23/cpp:275/281，默认 0＝SVD 慢路径；全仓无任何设置点——07 CameraChain 代码拼参不读配置）｜方法：pipelines/calibcompute/CameraChain.cpp:128（ip.plate_temp 行）后加一行 `ip.calib_flags = cv::CALIB_USE_LU;`——仅重编 07（replace_dlls.ps1 -Only pm），09 零改动、契约指纹不变；依据 fc opt_bench E1 实测 92.4×（578→6.3s，K 相对差 7e-14，fc 2026-10-13 批次一）；验证＝真机相机标定全流程对比 K/rms＋07 test_calib_camera 消费链｜提出 261117｜解决 261117（批1c，commit 978fadc；09 侧 LU 通道实测全绿）

## 4. 日志

- 261203｜扫描融合点云噪点调查（人工指令「查一下扫描流程，融合后的点云有很多噪点，调查一下噪点的来历及怎么去除」；仅调查＋离线实验，产线代码/config 零改动）：工具＝`test_fc_replay` 新增 env 门控用例 `FcReplay.NoiseDump`（`JMW_FC_NOISEDUMP=<目录>` 回放 399 帧→融合点云 fused_f32.bin＋逐帧 frames.csv＋K/Q；`JMW_FC_NOISEDUMP_PROBE=f1,f2` 指定帧走 FrameProbe 全套落盘），全帧逐帧 3D 用探针临时 lite 模式（跳 PNG，已还原）。10-06 数据集＋产线 config 回放：融合 161 万体素，核心（离面≤1mm）90.2%、过渡 7.4%、晕 3~10mm 2.2%、>10mm 0.22%，孤立点仅 3；逐帧平面 MAD 0.13mm、帧间平面偏移 std 0.21mm——厚度与配准漂移均非来源，噪声＝稀疏鬼影/晕。结论与候选方案见问题段；`match_threshold` 10/7/5/3/2 扫描、`cascade_elim=false`（点掉一半、鬼影×25）、`linePlaneGateMm=6`、`disp_gate_px=30`/`cascade_spacing_px`/`urBias`（config 键不生效，结果逐位不变）对照数据见《开发进度.md》。局限：本机仅白板数据；真机场景（过曝/深色亮面/少标志点）未覆盖｜人工触发·AI 实施｜规范 §2.3
- 261203｜test_posture_pipeline 偶发挂起/崩溃根治（人工指令「先修复用例」）：测试账本 `seen` 由裸 `std::set` 改 `SeenLog`（互斥包装，insert/size/count 接口不变；三处 make_shared 与 fakeHooks 形参随改，生产代码零改动）——根因＝`eFinalize` 多 lane 并发 insert＋主线程 waitUntil 并发读，写坏红黑树（261202 全量 ctest 卡 #20 17 min 自旋；单跑 1/10 次 0xC0000374）｜验证：修复版单跑 30/30 通过无挂死（最慢 3.6 s）；未修复版对照 30 次中 1 次堆损坏＋1 次挂起（触发率低，竞态窗口极窄）；全量 ctest 见《开发进度.md》｜人工触发·AI 实施｜规范 §2.3
- 261202｜五链捕获流改非阻塞（人工指令「解决崩溃问题」）：CUPTI API 时间线＋返回码追踪（cuda_census v4 `JMW_CENSUS_TRACEAPI`，DLL 载入期静态武装、未开零开销）抓到回放间歇崩溃根因——标志点 lane CCL 的同步 cudaMemcpy（legacy 流）作废 1a/1b 对阻塞流的捕获（906→901）；修复＝FiveChainExecutor `upS_/gS_/gS2_/cS_/fS_`、FiveChainAdapter `dlStream_` 类内初始化 `Stream(cudaStreamNonBlocking)`；新增 `captureStreamsNonBlocking()` 诊断口＋两个回归用例（机理复现／执行器五流标志）；验证回放 60/60 零崩溃、吞吐不变、追踪零 9xx。顺带发现融合流低优先级功能因 `lo < hi` 条件恒假从未生效（只报告，见 §3）｜全量 ctest 见《开发进度.md》
- 261117｜速赢批三笔落地：外参 LU `3afec80`／内参 A1＋并行 `a69e393`／07 内参 LU `978fadc`（§3 LU 条目销账）——全量 ctest 109/110 与基线一致；唯一红＝test_steger_fast 计时门（已知负载噪声：3ms 门两侧抖动 2.2~3.6ms，代码未动，fc 文档在案同款）｜人工触发·AI 代笔｜规范 §2.3
- 261117｜内参 LU 待改点挂账（问题池新增；**代码未动，待人工批准**）：CameraChain.cpp:128 后一行 `ip.calib_flags = cv::CALIB_USE_LU` 即启用（fc E1 证据 92×/K 差 7e-14；09 算子零改动）｜人工触发·AI 代笔｜规范 §2.3
- 261107｜DumpSeparationOnline 缺数据 FAIL 改 SKIP（261103 wip 快照遗留无守卫——在线 dump 帧不入库，对齐 CropOffsetSolve 惯例；全量 ctest 恢复 107/107）｜人工触发｜规范 §2.3

- 261104｜重置项目四轮迭代后撤回（数据回魂根因深入到五链 stop 时序，问题挂账）｜人工触发｜规范 §2.3
- 261103｜成簇根因定案（markerLanes=3 重排缓冲）＋FC-EPAIR 探针＋帧到达指纹探针——五步排除法全实证入档｜人工触发｜规范 §2.3
- 261103｜显示推送治理：display_push 旋钮 JSON 化＋FC-RSTAT 遥测＋30Hz 定档（详见《开发进度.md》当日）｜人工触发｜规范 §2.3
- 261103｜probe 抽检转储落地（fc_probe 快照制＋限量停采＋界面开关＋目录可配）＋conic/laser 双参数定档（rowOffsetPx 1.0、maxDepth 550）——标志点/激光双链复活（详见《开发进度.md》当日）｜人工触发｜规范 §2.3

- 261102｜在线调参：CCL/椭圆/增益修复＋标志点链打通；激光飞点未解（详见会话总结）｜—｜—
- 261102｜现状改目标达成对照制（对象级细节精简，证据留真名）｜规范 §2.3
- 261102｜转四段新制：目标待人定稿（含原全局决策注意点）；问题段自下一步+全局挂账迁入（均〔待定〕）｜规范 §2.3
- 261102｜现状段按存量文档颗粒度扩充（源：docs/存量档案/模块功能/07＋代码实测校准）｜—｜—
- 261102｜目标段升级：颗粒行＋量化锚（规范 §2.3 新规）｜人工触发·AI 代笔｜规范 §2.3
- 261102｜首次建立本说明（人工触发·AI 代笔，事实经代码实读核实）｜基线＝「现状」段｜—
