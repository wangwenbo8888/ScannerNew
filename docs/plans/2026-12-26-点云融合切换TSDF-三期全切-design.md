# 点云融合切换 TSDF · 三期「全切」设计（撤掉首点哈希，数据 TSDF 成为唯一的激光融合）

- **日期**：2026-12-26
- **状态**：**已批准**（261226 人工逐段「可以」；裁定记录见 §12）。**修订 2（261226，人工「算子是算子、框架是框架」→「可以」）：09 算子零改动，全部改动归框架**——§0／§3／§5.2／§6.2／§7／§8／§10～§13 已按此修订，§12-7 撤回。**修订 3（账本容差取体素对角线）随实施计划获批一并确认（261226 人工「批准」）**；实施计划 `…-三期全切-plan.md` **已批准**，正在按任务实施。**修订 4（261226）：09 算子 `lookupW` 墓碑缺陷修复——人工「可以改」**（实施中发现「删除定案→重扫，被删区域长不出来」，见 §12-12）
- **前作**：`2026-12-20-点云融合切换TSDF-二期-design.md`（§6「并行过渡」——首点哈希不动，数据 TSDF 另建一张表；「全切」当时列为非目标、留待真机验证后另议）、`2026-12-21-点云融合切换TSDF-二期步骤2-plan.md`
- **触发**：二期步骤 2 真机验证通过（261226，三趟）后人工「做2」——「继续 TSDF 主线：做全切」
- **涉及**：07（`fivechain` 实时链、`GlobalOptimObject` 收工重放、`ScanPipeline` 配置流）、02（终版来源）、`config`
- **不涉及**：`factory_calib/`；**09 全目录（算子零改动，含 `live_mesh` 的选档逻辑）**；Z6 的冻结内核 `im/src/gpu/*`

---

## §0 一页结论

| 项 | 做法 |
|---|---|
| 实时链 | 首点算子 `LaserCloudFuseCuda` 从实时链**整体移除**，不留开关。数据 TSDF（`LaserCloudTsdfCuda`，二期步骤 2）成为唯一的激光融合：每帧喂入、落地、出快照、定案擦除 |
| 屏幕与仓库 | 只保留「快照替换」一条推送路径（二期已实现），删除首点的增量游标、按点下标的过滤、视线法线缓存 |
| 圈选删除 | 显示级过滤按位置（已有）；定案＝擦除 TSDF 区域＋擦除实时三角面区域＋仓库出账；**账本只留「已删位置＋定案时的帧序号」**，收工重放按实时位姿与优化位姿各判一次 |
| 收工重放 | 在现有的一遍重放循环里，把首点重放消费者换成数据 TSDF 重放；重放表与 Z6 收工构网**同格长**（收工定档的结果）。终版点云＝数据 TSDF 的零交叉表面点 |
| 法线 | **屏幕沿用算子现有的梯度法线**（着色口径不变）；**终版由框架算视线法线**——一期的 `computeViewNormals`（指向最近采集光心；261220 真机验证：背向 0.33%）。两者各取所需：着色要表面朝向，后处理定向要可靠的朝外参考 |
| 回退链 | 数据 TSDF 重放不成形 → Z6 构网顶点＋视线法线（一期实现保留作回退）→ 仍不成形则保留会话层快照并标降级。**不再有「回退首点」** |
| 显存 | 上限取总显存的 0.8 倍，规则是 **07 的纯函数**：框架发起的分配之后，空闲显存不得低于总显存的 20%；07 在建表前按它选好表容量与提取缓冲，再告诉算子建多大的表 |
| 配置 | `pointcloud_fusion.liveCloud`、`finalCloud` 两个键退役（认不出只告警）；其余 `live*` 键保留 |
| 闲置 | `laser_cloud_fuse_cuda` 留在 OperatorLib 不动，实时链与重放都不再调用——列为闲置候选，去留人工定 |
| 09 算子 | **零改动**（修订 2，人工裁定）：数据 TSDF 按现有接口使用 |

**收益**：实时链少一张 0.64~2 GB 的首点表及其扩容卡顿；屏幕、仓库、终版出自同一个融合（不再「屏幕 TSDF、底层数组首点」两套并存）；删除定案由「下载整幅点云找下标再移除」变成一次区域擦除。

**代价**：点数语义变化（数据 TSDF 表面点数≈首点数的六到九成）；0.1 mm 大件的终版点云随收工定档变粗（与成品网格同格长）；07 现有依赖首点结果的用例要迁移（§10）；屏幕与终版是两套法线口径（各取所需，见上表）。

---

## §1 现状（事实；均经代码实读或真机日志核实）

### 1.1 首点算子在实时链里的用途

两份只读调查（261226）逐行盘点，按角色归类（`FiveChainAdapter.cpp` 简称 ACA，`fc_executor.cpp` 简称 EXE，`harness.h` 简称 HAR）：

| 角色 | 位置 | 全切后由谁接替 |
|---|---|---|
| 构造与接线 | ACA:162-176（`fuse_`，预留 1600 万槽、每档扩 1000 万）、ACA:3497、HAR:36/218（`voxelFuseOp_`） | 删除 |
| 每帧喂入与落地 | EXE:3400-3418、3584-3597（`ExecuteDeferred`）、EXE:3357/3505/3522/3569（`Finish`） | 数据 TSDF 的同名调用（已在 `else` 分支里，二期步骤 2）提为主路径 |
| 点数 | ACA:4046（轻计数）、4428/4447（推送总数）、3884/4171/4204→1484（FC-REGSUM `cloud +`） | `surfacePointCount()`／`GetSlotCountInUse()` |
| 增量推送 | ACA:4462-4501（`lastPushedLaserPts_`/`pushSeq_` 游标）、4519-4520（`appendSessionCloud`）、4591（`laserAppend`） | 删除——只留快照路径 |
| 按下标的删除过滤 | ACA:4528-4544（`liveDeletedBeforeCount_`＋`isDeleted`）、4820/4834、4958 | 删除——快照路径已按位置过滤（`fc_live_tsdf_push.h`） |
| 定案移除 | ACA:4842-4856（整幅下载）、4884-4900（找下标→`removePoints`） | `tsdf_->eraseRegions`（二期已接） |
| 视线法线账本 | ACA:4362-4405（`laserNrmPack_`）、4571-4576、4906-4932（重排）、HAR:762-775（`fusedCamLedger_`）、EXE:3369/3420/3514/3534/3573/3597 | 删除——法线取 TSDF |
| 首配准推送门 | ACA:4189-4195（`fuse_->GetFusedPointCount() > 0`） | `GetSlotCountInUse() > 0` |
| 弱地图重锚门 | ACA:2025→`fc_weak_map_reanchor.h:33`（`fusedLaserPts != 0`） | `GetSlotCountInUse()` |
| 统计计数 | EXE:3656-3669→HAR:802-805（`fuseFrameCount_` 等，只写不读） | 删除 |

**容易漏掉的嵌套**：数据 TSDF 的喂入、E 块回收、在飞标志目前都嵌在首点算子的时序里——TSDF 的 `ExecuteDeferred` 在首点成功分支的 `else` 里（EXE:3408-3417、3590-3595），`tsdfFinishIfPending_()` 只在首点 `Finish()` 之后调用（EXE:3360/3507/3524/3571），`drainPendingERelease_()` 在其后（`view` 这块显存只在那一刻之前有效）。全切后这套时序原样保留，只是主角换成数据 TSDF。

**不受影响的**：实时三角面的投喂取的是融合之前的逐帧激光点（EXE:3324-3327），只与首点共用一道「本帧融不融」的门（EXE:3317-3320）——门保留；日志里的 `fuseblk` 直方图是标志点兜底配准的计数，与激光融合无关；`laser_pose_consistency.h` 只数原料点的格数，不读融合算子。

### 1.2 删除 → 定案 → 重放

- **登记**：圈选删除存的是**世界坐标位置＋容差**（容差＝max(0.5 mm, 0.75×格长)），从不存融合点下标（`app/MainWindow.cpp:1485-1536` → ACA:4809-4835）。
- **定案前过滤**：首点路径按「下标水位＋位置」，数据 TSDF 路径只按位置。
- **定案**（续采时，ACA:4870 起）：排空 → 下载整幅首点云 → 按位置找下标 → `removePoints` → 重排法线缓存与光心账本 → 账本登记（位置索引＋帧水位）→ 清待定案集 → 仓库出账 → 实时三角面 `eraseRegions` → 数据 TSDF `eraseRegions` → 全量推送。
- **关闭会话时不定案**：未定案的删除对全部帧生效（`ScanWorkflow.cpp:529-530`，水位取「全部帧」）。
- **收工重放**：四个消费者（数格、首点重放、Z6 GPU 构网、Z6 原版）吃同一批经 `prepReplayFrame` 过滤的点（`GlobalOptimObject.cpp:1148-1196`）；删除排除在 `filterDualPose` 里一次完成——**按实时位姿与优化后位姿各判一次**，且只对「帧序号 < 定案水位」的帧生效（`laser_edit_exclusion.h:308-352`）。
- **位姿修正量级**（261226 真机）：静止扫描亚毫米；移动扫描的一趟激光帧最大 **9.43 mm**——这就是必须保留「帧序号＋双位姿判定」的原因（§12 裁定 3）。

### 1.3 收工重放的结构

`GlobalOptimObject::runLocked` 里重放段（`GlobalOptimObject.cpp:1197-1569`）：

1. 数格（收工定档，`chooseTsdfGrid`）→ 得到格长 `gridUse`；
2. 建 Z6 GPU 构网器 `LiveMeshGpuBuilder(gridUse, …)`（:1282）；
3. **一遍循环**（:1344-1439）：每帧 `prepReplayFrame` → `replayLaser_->fuse(...)`（首点，:1380）→ `gpuFinalMesh->feedFrame(...)`（:1396）→ Z6 原版 `InsertFrames`（:1435）；
4. `gpuFinalMesh->finish(...)` 出顶点与三角（:1446）；
5. 终版选源 `selectFinalCloud`（:1552）：`tsdf` 模式取 Z6 构网顶点＋视线法线，不成形回退首点重放云。

首点重放适配器 `RealLaserReplayAdapter`（:80-189）按一致性体检的体素数预留槽位、不超过空闲显存的 55%。

### 1.4 显存现状（261226 真机，RTX 4070 SUPER 12 GB，0.3 mm 档）

| 件 | 占用 | 出处 |
|---|---|---|
| 首点融合表（实时） | 起步 1600 万槽≈0.64 GB，每档 +1000 万槽，最多 5000 万槽≈2 GB | 日志 `LaserCloudFuseCuda initialized (… reserve=16000000)` |
| 数据 TSDF（实时） | 表 1,664 MB＋提取缓冲 1600 万×24 B≈366 MB | 日志 `LaserCloudTsdfCuda initialized (… slots=67108864 1664MB surfaceCap=16000000)` |
| 实时三角面 GPU 缓冲 | 四档：1.55／2.95／4.10／5.56 GB；按初始化时的空闲显存选（阈值 0／5.5／7.5／10.2 GB，注释写明给「五链融合表」留 4 GB 以上） | `live_mesh/im/src/gpu/im_gpu_host.cu:170-201` |
| Z6 收工构网 | TSDF 表在主机内存（2^26 槽×85 B≈5.7 GB，不占显存）；GPU 构网缓冲同上四档 | 同上 |

停采时适配器对象并不销毁（`ScanPipeline::stop` 只调 `stopRealtime`），所以现在收工重放期间实时表仍占着显存。

---

## §2 目标与非目标

**目标**

1. 实时链里不再有首点融合：屏幕点云、点数、仓库会话层、删除定案全部建在数据 TSDF 上。
2. 收工重放由数据 TSDF 出终版点云（人工裁定「收工重放按设计」，即一期设计 §6.7）。
3. 删除账本只留「已删位置＋定案时的帧序号」，重放按两种位姿判（人工裁定）。
4. 显存占用不超过总显存的 0.8 倍（人工裁定）。
5. Release／Debug 都能编译、全量 ctest 通过；真机可跑。

**非目标（本期不做）**

- 终版点云比成品网格更细（方案甲的能力）——有需求再议。
- 0.1 mm 大件的分块提取（见 §11 开放项）。
- 退役 `laser_cloud_fuse_cuda` 算子目录与 03 的增量上屏路径（`laserAppend`）——文件不动，去留人工定。
- Z6 的融合与构网内核。
- 改 09 的任何文件（算子零改动，修订 2）。

---

## §3 硬约束

- 调度底座零算子知识、GPU 链经 `LaneHooks.gpuChain` 注入（07 AGENTS）。
- 算子三元组契约；09 公共头改动＝契约指纹变＝全量重编。
- Z6 冻结内核 `im/src/gpu/*` 一行不改。
- **09 全目录不改**（修订 2，算子零改动）——含 `im_gpu_host.cu` 的选档逻辑：其四档阈值已留出 3 GB 以上，满足 0.8 倍。
- 生产配置改动须人工批准；运行副本由人工同步。
- 不放宽容差、不靠重新标定来解决右斜线问题（与本设计无关，只提醒）。

---

## §4 方案选型

| 方案 | 做法 | 得失 |
|---|---|---|
| **乙（选定）** | 在现有收工循环里把首点重放消费者换成数据 TSDF 重放；重放表与 Z6 同格长 | 不多跑一遍；显存 Z6 构网缓冲（最大档 5.56 GB）＋数据 TSDF（约 2.2 GB）在上限内；终版点云与成品网格同格长。0.1 mm 大件终版随收工定档变粗 |
| 甲 | 先单独跑一遍数据 TSDF 重放（可用满预算，12 GB 卡上到 2^28 槽、7 GB），出终版后再跑 Z6 | 终版可比网格细；多迭代一遍帧（1.6 万帧约多半分钟）、多一条路径 |
| 丙 | 终版继续取 Z6 构网顶点（现状一期） | 与「收工重放按设计」相悖，仅作对照 |

人工裁定：**乙**（261226）。

---

## §5 实时链改动（07 `fivechain`）

### 5.1 喂帧与落地：数据 TSDF 成为主融合

- EXE 的两处喂入（3400-3418、3584-3597）改为直接调 `h_.tsdfOp_->ExecuteDeferred(view, R, T, fS_)`，成功即 `setFusePending_(true)`；四处落地（3357/3505/3522/3569）改为 `tsdfOp_->Finish()` → `setFusePending_(false)` → `drainPendingERelease_()`。降档／表满的告警沿用 `tsdfFinishIfPending_()` 的逻辑（并入落地处）。
- **命名保留**：`fusePending_`、`fusePendingPub_`、`waitDrained` 等名字不改，只改注释（fuse＝数据 TSDF 的帧落地）——缩小改动面。
- 删除：`voxelFuseOp_`（HAR:218）、`noteFusedEnqueue`／`noteFusedFinished`／`fusedCamLedger_`（HAR:762-775）、`accountFuseResult_` 及只写不读的计数（EXE:3656-3669、HAR:802-805）。
- 「本帧融不融」的门（EXE:3307-3320）、实时三角面投喂、断档补帧路径的对应两处，都不动。

### 5.2 推送：只留快照路径

- `renderPushIfDue`（ACA:4407 起）删掉首点分支（游标、收缩判定、显存下载、按下标过滤、`appendSessionCloud`、`laserAppend`），`renderPushTsdf_` 成为唯一路径；点云层隐藏时的捷径与「只计数提取」（261226 修复）照旧。
- 点数：轻计数、推送总数、FC-REGSUM 的 `cloud +` 都取 `surfacePointCount()`；首配准推送门改 `GetSlotCountInUse() > 0`；弱地图重锚门改 `GetSlotCountInUse() != 0`。
- 删除：`laserNrmPack_` 与 `laserNormalsCacheUpdate`（ACA:4362-4405、4571-4576）、`lastPushedLaserPts_`／`pushSeq_`、`downloadFusedAll`、`liveDeletedBeforeCount_`。
- 法线：屏幕着色沿用算子现有的梯度法线（−∇w；二期步骤 2 起的行为，261226 三趟真机未见异常）——算子不改。
- 测试夹具需要访问口：新增 `FiveChainAdapter::tsdf()`（现 `fuse()` 的替身，`test_fc_replay` 的 `buildRig()` 与会话重置用）。

### 5.3 圈选删除与定案：最小账本

- **定案前**：不变——推送按「已删位置集」过滤（按位置）；实时三角面照旧隐藏被圈三角面。
- **定案**（`sealPendingDeletions`，ACA:4870 起）改为五步：排空 → 账本登记 → 清待定案集 → 仓库 `commitEditExclusions` → 实时三角面 `eraseRegions` → 数据 TSDF `eraseRegions` → 全量快照推送。删掉其中的整幅下载、找下标、`removePoints`、法线缓存与光心账本重排。
- **账本**（`laser_edit_exclusion.h`）收缩为：

  ```cpp
  struct SealedGroup { std::shared_ptr<const FcDeletedPositions> index; uint64_t maxObs; };
  class LaserEditLedger {
      void add(positions, tolMm, maxObs);        // maxObs＝定案时的帧序号；未定案＝kAllFrames
      size_t filterDualPose(xyz, R_live, t_live, R_opt, t_opt, obsIdx, out) const;   // 不变
      ...
  };
  ```

  去掉：整格排除（`LaserEditExclusion` 的建格／查格／过滤、`Group.cells`）、`voxelSizeMm`、只被测试调用的 `merge`／`fromPositions`／单一位姿 `filter`、首点专用的下标水位。保留：位置索引、帧序号、双位姿判定、261211 的粗位图预筛（只依赖位置；真机实测排除判定 1.9 s→1.0 s）；`LaserEditExclusion::cellKey` 保留——位姿一致性门在用它数格。
- **容差取到体素对角线**（修订 3，替代整格排除；§12-10，已随计划批准确认）：整格排除是 261211 为「全局优化后删过的位置蹦出噪点」加的——首点制下显示点只是落进该格的第一个原料点，同格其余原料点离它最远可达格对角线，0.5 mm 容差盖不住。全切后显示点（数据 TSDF 表面点）同样按格长分布，格越粗盖不住的越多。替代：登记容差取 `max(原容差, √3×格长)`——效果与整格排除相当，不需要额外结构。续采定案取数据 TSDF 的当前格长；关闭会话时的未定案集取重放体素（界面格长）。
- **关闭会话**：未定案的删除仍以「全部帧」登记（`ScanWorkflow.cpp:529-530` 不变）。
- **02 的 `runFinalBA`**：组装账本的代码基本不变——未定案集登记时多传一个容差 max(0.5 mm, √3×重放体素)（修订 3），不再给账本设体素。

### 5.4 停采时释放

`stopRealtime` 末尾（终局全量快照推送之后）调 `tsdf_->Destroy()`，把 2 GB 显存让给收工重放；暂停（链保活）不释放。停采后的日志里「融合云 N 点」改读缓存下来的最后一次快照点数。

### 5.5 改动清单

| 文件 | 删 | 改 | 增 |
|---|---|---|---|
| `FiveChainAdapter.h/.cpp` | `fuse_`、`fuse()`、首点推送分支、法线缓存、下标水位、整幅下载、定案里的首点步骤 | 喂帧落地改走 TSDF、点数与门改读 TSDF、停采释放 | — |
| `fc_executor.h/.cpp` | `voxelFuseOp_` 调用、光心账本钩子、结果计数 | 主融合换成 TSDF（时序不变） | — |
| `harness.h` | `voxelFuseOp_`、`fusedCamLedger_`、计数器、首点头文件包含 | — | — |
| `laser_edit_exclusion.h` | 整格排除、`voxelSizeMm` | 账本收缩 | — |
| `ScanPipeline.h/.cpp` | `liveCloud`／`finalCloud` 解析 | 配置流只留 `live*` 五键 | — |
| 06 `ICloudWarehouse` | — | — | — （`appendSessionCloud` 保留给其他调用方） |

---

## §6 收工重放（07 `GlobalOptimObject`）

### 6.1 数据 TSDF 重放消费者

- 新增 07 内部类 `TsdfReplayFuse`（替换 `RealLaserReplayAdapter`）：持有一张 `LaserCloudTsdfCuda` 重放表；`fuse(xyz, R, t)` 把原料点上传后 `ExecuteDeferred`＋`Finish`；收尾 `extract(xyz, nrm)`。
- **逐帧接口 `ILaserReplayFuse::fuse(xyz, R, t)` 与测试注入点 `laserFactory_` 原样保留**（`test_globaloptim` 有 10 条用例靠这条缝），只把取结果的三个方法（设备上下文、下载点、下载法线）换成一个 `extract(xyz, nrm)`。
- 重放表参数：格长＝`gridUse`（收工定档的结果）；**关闭降档**（`regridLoad=1`、`maxVoxelSize=gridUse`）；容量见 §7；`minHitFrames`、`minWeight` 取与实时表相同的配置。
- 循环里 `replayLaser_->fuse(*xyzIn, R, tUse)`（:1380）一行不变，失败计数 `laserFuseFails` 语义不变；`gpuFinalMesh->feedFrame`、Z6 原版 `InsertFrames` 不变。
- 删除：`RealLaserReplayAdapter`、`out_.laserCtx`（无读者）。

### 6.2 终版点云与法线

- 循环结束后：`TsdfReplayFuse::extract` 得到零交叉表面点（与成品网格同格长）。提取时算子附带的梯度法线**不用于终版**。
- **终版法线由框架算视线法线**（修订 2）：`computeViewNormals(xyz, camCenters)`——一期实现（`pipelines/pointcloud_final_source.h:55-88`），每个点指向最近的采集光心；光心＝重放循环里实际喂给重放表的各帧位姿的 t（与 Z6 那份 `tsdfCamCenters` 同一口径收集）。这是 261220 真机验证过的朝外口径（背向 0.33%）；点数×光心数超过 2 亿时该函数自行对光心按步长抽稀。
- 屏幕快照的法线不变（算子的梯度法线，§5.2）。
- 日志：`[GlobalOptim] 终版点云来源=数据 TSDF 重放: 点=… 法线=… 格长=…mm｜重放表=2^N 槽（在用 …）`。

### 6.3 回退链

1. 数据 TSDF 重放：表建不起来、循环里失败帧过多或提取为空 → 进入 2，记 WARN；
2. Z6 构网顶点＋视线法线（`selectFinalCloud` 一期实现原样保留作回退）→ 顶点或三角为空 → 进入 3；
3. 保留会话层快照（仓库里已是停采时的全量快照，02 不替换），质量旗标 Degraded，记 WARN。

`out_.finalCloudFromTsdf` 改为来源枚举（数据 TSDF 重放／Z6 顶点／未替换），02 的入仓日志随之带来源。

### 6.4 重放表容量与格长

- 格长：`gridUse`。收工定档关着或 Z6 走 CPU 后端时取请求格长。
- 容量：数格 pass 已算出该格长的槽数 `S`；取不小于 `1.25×S` 的最小 2 的幂，夹在 [2^20, 2^26]。预算 4,500 万槽时恒为 2^26（1.66 GB）。`S` 超过 2^26×95% 时记 WARN——重放表会满，终版可能截断（此时回退链第 2 级会接管）。

---

## §7 显存预算（总显存的 0.8 倍）

**规则**（修订 2：归框架）：由 07 发起的任一显存分配 `S`，必须满足「分配后空闲 ≥ 总显存的 20%」，即总占用不超过 80%；不满足则取更小的档或放弃，并记一条 INFO／WARN。纯函数 `vramAllocAllowed(free, total, S)` 与 `chooseTsdfCapacityWithinBudget(...)` 放 07 新纯逻辑头 `pipelines/scan/vram_budget.h`，单测覆盖。**09 算子不改**——07 在建表之前按预算选好表容量与提取缓冲，再把尺寸作为参数交给算子。

| 用处 | 现状 | 改法 |
|---|---|---|
| 实时数据 TSDF 建表 | 固定 2^26 槽；算子构造前自查「空闲 < 需求×1.25」即抛，07 回退首点 | 07 建表前用 `chooseTsdfCapacityWithinBudget` 选尺寸（裕量按 1.25 算，与算子构造函数的检查同口径——算子一定建得起来）；装不下时表逐次减半（最低 2^20 槽）、表已最小再减提取缓冲，并告警。算子自带的检查保留作最后一道防线：万一仍被拒，07 减半重试；最小尺寸仍失败则带着原因拒绝开会话。**没有首点可回退** |
| 数据 TSDF 降档 | 算子内部预检「空闲 < 新表×1.25」则放弃 | **不改**。换表是算子内部的瞬时分配（约 1 秒），不在本规则之内，由算子自带的余量预检约束（只报告，见 §11） |
| 重放表 | — | 容量恒 2^26（§6.4）；07 建表前过同一函数 |
| 提取缓冲 | 固定 1600 万点（366 MB） | 上限提到 6400 万（配置 `live_maxSurfacePoints`），实际取预算允许的最大值；超出缓冲的表面点截断并告警（算子既有行为） |
| 实时三角面 GPU 选档 | 四档阈值按空闲显存（留出 3 GB 以上） | **不改**——现有阈值已严于 0.8 倍 |

12 GB 卡上的结果（估算）：实时扫描期——数据 TSDF 约 2.0 GB、三角面第二档 4.1 GB；收工重放期——重放表约 2.0 GB、Z6 构网第二档 4.1 GB。均在上限（约 9.8 GB）内。

## §8 09 算子：零改动（修订 2）

数据 TSDF 算子 `laser_cloud_tsdf_cuda` 按现有接口使用，不改一行：

| 用途 | 接口 | 备注 |
|---|---|---|
| 每帧积分与落地 | `ExecuteDeferred(xyz, R, T, stream)`／`Finish()` | 实时链与重放共用 |
| 出快照 | `extractAndDownload(xyz, nrm, stream)` | 梯度法线随点附带；终版不用它（§6.2） |
| 只计数 | `extractSurfaceCount(count, stream)` | 点云层隐藏期刷新点数读数（261226 修复） |
| 定案擦除 | `eraseRegions(worldXyz, tolMm, stream)` | — |
| 释放 | `Destroy()`／`Clear()` | 停采释放给重放；测试夹具的会话重置 |
| 有没有点 | `GetSlotCountInUse()`／`surfacePointCount()` | 各处门的读数 |

两条按现有参数就能办到的事：重放表关闭降档＝把 `maxVoxelSize` 设成等于格长（`validate` 要求 ≥）；提取缓冲上限＝参数 `maxSurfacePoints`。

**契约提醒（写进该算子目录的说明，不改代码）**：对孤立点不成面——单个点没有零交叉，给 07 用例造数据必须用面。〔勘误 261226（实施中实测）：此说**不准确**——5 个孤立点在数据 TSDF 里出了 3 个零星表面点；「不成形」只对构网（Z6）成立。给用例造「面」仍应用平面，要数据 TSDF 交白卷须注入模拟〕

`laser_cloud_fuse_cuda`：不改、不调（闲置候选）。

## §9 配置

| 键 | 现状 | 全切后 |
|---|---|---|
| `pointcloud_fusion.finalCloud` | `tsdf`／`firstpoint` | **退役**——出现即 WARN「已退役，终版点云恒由数据 TSDF 重放出」 |
| `pointcloud_fusion.liveCloud` | `tsdf`／`firstpoint` | **退役**——同上 |
| `liveTableSlots` 等 `live*` 五键 | 在用 | 保留，语义不变 |
| `live_maxSurfacePoints`（新） | — | 提取缓冲上限，缺省 1600 万，上限 6400 万 |
| `zg_orig_fusion.autoFitGrid／gridBudgetSlots／gridMaxFactor` | 在用（收工定档） | 保留；重放表与 Z6 共用其结果 |

源码配置改动须人工批准；运行副本由人工同步。旧运行副本里留着两个退役键时只告警、不拒启。

---

## §10 测试与验证

### 10.1 受影响的用例（261226 只读盘点，逐行核对）

| 测试程序 | 影响 | 处置 |
|---|---|---|
| `test_fc_replay`（44 条） | **整个程序编不过**：夹具 `buildRig()` 第 436 行 `h->voxelFuseOp_ = &rig.adapter->fuse()`（26 条用例经由它）、第 309 行 `adapter->fuse().Clear()` | 接线改指数据 TSDF（§5.2 的访问口），会话重置调 `Clear()`。**399 帧对拍不受影响**——它比的是配准与激光匹配各列（`markersDetected`／`laserMatched`／`laserPoints3D`），没有融合云列；逐帧激光点的缓存循环保留即可逐字节不变 |
| 同上，8 条语义依赖首点结果 | `PauseResumeKeepsChainAlive` ④（断言「全量点数＝删前−被移除数」）与 ⑥（回放阈值相对首点数）；`ReplayVoxelMatchesLiveChain`（首点格数比值）；`GbaOptimizedMarkersAndLaser`（经 `fuse().GetDeviceContext()` 下载 C 线云）；`GbaCheckpointPoseAudit` 门拒绝分支（终版点数＝首点格数）；`NoiseDump`（转储首点设备云）；`ContinuousThroughput`／`Continuous4MinStability`（采样首点数，只进日志）；`SparseFusePushesBeforeStop`（首点「稀疏融合」口径的推送时序，待重定基线） | 逐条改为断言数据 TSDF 的对应量（表面点数、擦除槽数、快照内容、终版来源）；门拒绝分支改断言「终版＝会话层快照」；`NoiseDump` 改转储最后一次快照 |
| `test_globaloptim`（52 条） | 终版模式类 5 条（`ParseRecognizesBothModesAndFallsBack`、`SelectFirstpointIsPassthrough`、`SelectTsdfFallsBackOnEmptyOrBadMesh`、`FinalCloudFirstpointUnchangedByZ6`、`FinalCloudTsdfFallsBackWhenMeshEmpty`）随两个配置键退役；Z6 顶点类 3 条只改字段；账本类 4 条（整格排除、`merge`／`fromPositions`、单一位姿 `filter`）随机制删除；回放法线 2 条（`LaserReplayCarriesViewNormals`、`LaserReplayNormalsStayAlignedAcrossFrames`）用孤立点造数据——TSDF 对孤立点不成面 | 退役的删；新增「数据 TSDF 重放 → Z6 顶点 → 不替换」三级回退用例；回放法线两条改用平面造数、断言观测方向朝相机；靠逐帧 `fuse()` 注入缝的 10 条（降级、取消、失败、水位、双位姿）**不动** |
| `test_fc_weak_map_reanchor`（8 条） | 纯逻辑，读 `fusedLaserPts` 字段 | 不动（生产方改读数据 TSDF 活槽数） |
| `test_fc_session_resume`、`test_fc_live_tsdf_push`、`test_fc_recovery`、`test_fc_candidates` | 无命中 | 不动 |
| 09 `test_laser_cloud_fuse_cuda` 等 | 算子留在库里 | 不动 |

依赖沙盒素材的用例族由环境变量门控（`JMW_FC_REPLAY` 等），ctest 只常驻登记 `test_fc_replay_tvdiag` 一条——既有口径，沿用。

### 10.2 新增用例

预算规则（纯函数）；最小账本的登记、帧序号与双位姿判定；终版来源枚举与三级回退判定（纯逻辑）；`TsdfReplayFuse`。09 不新增用例（算子零改动）。

### 10.3 验证口径

- 先测后码，纯逻辑先行。
- Release／Debug 全量构建 0 error、全量 ctest 通过。
- 真机（只跑 Release，人工）四趟：①常规扫描——屏幕、点数、停采快照、收工终版与成品网格同格长；②圈选删除 → 续采 → 关闭会话——被删面不复活、删后重扫的点留在终版；③0.1 mm 档扫 >约 0.12 m² 的表面——降档触发、终版随收工定档变粗；④移动扫描（位姿修正毫米级以上）——被删区域边缘干净。

---

## §11 风险与开放项

| 风险 | 说明 | 对策 |
|---|---|---|
| 07 改动面大 | `FiveChainAdapter.cpp` 5,000 余行，推送与定案是核心路径 | 分三个可验证的步骤实施（§13）；每步双配置全量 ctest；首点路径先「不接」后「删除」 |
| 回归面 | 依赖首点结果的用例多（§10） | 盘点后逐条迁移，迁不动的明确标注 |
| 点数语义变化 | 数据 TSDF 表面点数≈首点数的六到九成；FC-REGSUM 的 `cloud +` 不再严格单调 | 日志措辞同步改；真机对账看「表面点数」 |
| 0.1 mm 大件 | 终版点云随收工定档变粗；提取缓冲可能截断 | 截断有告警；分块提取列为开放项 |
| 两套法线口径 | 屏幕＝算子的梯度法线（表面朝向，着色用），终版＝框架算的视线法线（朝外参考） | 各取所需；终版用的是一期真机验证过的方法（背向 0.33%） |
| 降档瞬时不受 0.8 倍规则约束 | 数据 TSDF 降档换表是算子内部的瞬时分配（约 1 秒），由算子自带的余量预检（需空闲 ≥ 新表×1.25）约束，不走框架的预算函数 | 只报告（修订 2：算子零改动） |
| TSDF 对孤立点不成面 | 单个点没有零交叉；现有若干用例用孤立点造数据 | 写进算子契约；受影响用例改用平面造数据（§10）。〔勘误 261226：实测少量孤立点仍出零星表面点，此风险描述不准确；真正的「不成形」是构网（Z6）层面〕 |
| Z6 与数据 TSDF 不再同源同面 | 成品网格来自 Z6、终版点云来自数据 TSDF，两者格长相同但窄带／权重规则不同 | 预期差异在格长量级内；真机目视 |

开放项（不在本期）：终版比网格更细（方案甲）；0.1 mm 大件分块提取；`laser_cloud_fuse_cuda` 与 03 增量上屏路径的去留。

---

## §12 人工裁定（261226）

| # | 问题 | 裁定 |
|---|---|---|
| 1 | 收工重放的来源 | 按设计：数据 TSDF 批量重放出终版点云（一期设计 §6.7） |
| 2 | 首点哈希的去留 | 彻底切换：实时链撤掉首点路径，不留 `liveCloud=firstpoint` 回退 |
| 3 | 删除账本 | 初裁「不保留」→ 听取「位姿修正可达 9.43 mm」的后果后改定：**只留「已删位置＋定案时的帧序号」**，重放按两种位姿判，其余账本机制去掉 |
| 4 | 0.1 mm 档预算 | 显存上限取总显存的 0.8 倍 |
| 5 | 整体方案 | 乙：单遍重放、替换消费者；重放表与 Z6 同格长 |
| 6 | 五条缺省 | 未表异议，按 §0 写入：实时表维持 2^26 槽；0.8 倍规则的落地形式；终版法线取观测方向；三级回退链；两个配置键退役、首点算子列为闲置候选 |
| 7 | 法线口径 | 初版（缺省 3）：终版取槽内观测方向；首次修订：屏幕与终版统一取观测方向（需算子导出该量）。**修订 2 撤回**——见第 9 行：屏幕沿用算子梯度法线，终版由框架用一期的 `computeViewNormals` 算视线法线 |
| 8 | 设计整体 | 261226 人工逐段审阅后「可以」——**批准**；下一步出实施计划 |
| 9 | 算子零改动（修订 2） | 人工质疑「算子是算子、框架是框架，改流程只要改框架，为什么会要改算子」→ 听取说明后「可以」：显存预算规则归 07（建表前选尺寸）；法线按第 7 行撤回后的口径；实时三角面选档否决不做；**09 全目录不改** |
| 10 | 账本容差取体素对角线（修订 3） | 「去掉整格排除」会让 261211 的「删过的位置蹦噪点」回来（同格其余原料点离显示点最远达格对角线，0.5 mm 盖不住）。登记容差取 max(原容差, √3×格长) 替代——不需要额外结构，仍是「只留位置＋帧序号」。**261226 随实施计划批准一并确认**（见第 11 行） |
| 11 | 实施计划（`…-三期全切-plan.md`，七个任务＋文末「取舍」8 条） | 261226 人工「批准」——**批准**；按任务逐个实施，各任务末尾停等。随后人工「先一次改完，再跑测试用例」——Task 2～6 连做、测试统一后跑 |
| 12 | 09 算子 `lookupW` 墓碑缺陷（修订 4） | 实施中 07 门控用例 `PauseResumeKeepsChainAlive` 暴露：删除定案（擦除）后重扫，被删区域长不出来（球内 4 点，期望 235+）。根因＝`laser_cloud_tsdf_cuda_impl.cu` 的 `lookupW` 探测到「同键墓碑」即判找不到、不继续探测（写入侧 `updateSlot` 是对的）。首点制下靠 `removePoints` 压着、二期真机从未触发定案擦除，故未暴露；09 原用例 8 只数槽数、没有重新提取。人工「可以改」——**破例改 09 一处**（`lookupW` 遇墓碑继续探测）＋补强算子用例 8（重扫后重新提取、带内重新出点）；公共头不动、契约指纹不变 |

## §13 顺序与停等点

| 步 | 内容 | 停等 |
|---|---|---|
| 0 | 本设计逐段裁定 | 已完成（261226「可以」；修订 2「可以」） |
| 1 | 出实施计划（`…-三期全切-plan.md`） | 已批准（261226） |
| 2 | 07 纯逻辑：预算规则、最小账本、终版来源与三级回退判定（先红后绿） | — |
| 3 | 07 实时链：数据 TSDF 成为主融合，首点路径「不接」；用例迁移 | 双配置全量 ctest |
| 4 | 07 收工重放：数据 TSDF 重放消费者、回退链、配置退役 | 双配置全量 ctest |
| 5 | 删除首点路径的残留代码；文档与登记 | 【停】人工批准后提交 |
| 6 | 真机四趟（§10） | 人工 |

