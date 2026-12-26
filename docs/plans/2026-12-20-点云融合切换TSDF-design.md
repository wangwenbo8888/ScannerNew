# 点云融合切换 TSDF 设计方案（底层点云数据接 TSDF）

- **日期**：2026-12-20
- **状态**：**已批准**（261220 人工「可以」；裁定记录见 §11）——一期已实施并提交（`6cdfe6d`，真机待复验视线法线）；**R1 已实测（§6.8）：0.1 mm 档按现架构不可行**，二期设计待据此细化
- **触发**：人工指令「让不可见的点云数据可以接 TSDF，配置文件里加个开关，默认走 TSDF」→「先出设计」
- **涉及**：一期 07＋`config/fivechain_operators.json`；二期 09/07/06/02/05/app
- **口径沿用**：显存/内存预算参照 `docs/plans/2026-12-13-5000万点云架构演进-design.md`

---

## §1 现状（事实；均已实读代码或真机日志核实）

### 1.1 两套融合并存，各管各的

| 层 | 融合方式 | 产物 | 扫描中可见 |
|---|---|---|---|
| 屏幕所见 | **TSDF**：`VoxelTsdfAccumulator` 2×2×2 跨帧加权窄带（`live_mesh/live_mesh_engine.cu:63-69`）→ InstantMesh Marching Cubes | 实时三角面；收工 Z6 GPU 全量帧重放成品网格 `artifacts/zg_orig_fusion_mesh.ply` | 可见（`showBackdrop=false` 时只看面） |
| 底层数组 | **首点代表**：`laser_cloud_fuse_cuda`（`laser_cloud_fuse_cuda_impl.cu:103-178`，每格存第一个落入的原始点，后续只计数） | `scan_laser_final.ply`、仓库点云、「点云 001」计数、导出点云、后处理输入、编辑删除账本 | 隐藏 |

### 1.2 不可见层的消费方（本设计要换来源的对象）

- 06 仓库会话层：`appendSessionCloud`（只追加）／`pushSessionCloud`（快照替换）
- app 计数：`notifyLaserCount(fuse_->GetFusedPointCount())`
- 02 收工：`out_.laserXyzFinal/laserNrmFinal`（`GlobalOptimObject.cpp:1398-1410`）→ 入仓＋`scan_laser_final.ply`
- 04/07 后处理：`NormalStage` 自建 `LaserCloudFuseCPU` 分邻域算 PCA 法线（`NormalStage.cpp:53-73`，与点的来源无关）
- 05 编辑：圈选命中→`removePoints(indices)`；撤销回插；账本按位置
- 07 续采删除定案 `sealPendingDeletions`：下载整幅融合云→找下标→从融合算子移除

### 1.3 收工重放：两路同源

`GlobalOptimObject.cpp:1199-1338`：同一批过滤后的原料点（体检隔离、融合门、dz 对齐、删除账 `filterDualPose` 双位姿排除）＋优化位姿，**同时**喂给

- `replayLaser_->fuse()`：每跑新建一个 `LaserCloudFuseCuda`（`:73/:184`）→ 终版点云
- `gpuFinalMesh->feedFrame()`：`LiveMeshGpuBuilder`（TSDF）→ `finish()` 出网格顶点/三角（`:1319`，存 `out_.zgOrigVertsOcv/zgOrigTrisOcv`）

即 **TSDF 场在收工时本来就算了一遍**，只是没人从里面取点。

### 1.4 实测数字（12-19 真机，`build/bin/Release/logs/jmw_2026-12-19.log`）

08:45 趟（0.3 mm）：

| 项 | 数值 | 日志行 |
|---|---:|---|
| 原料点 | 10,759,481 | 08:45:57.507 |
| 融合格数 实时位姿／修正位姿 | 892,246／289,143 | 同上（修正位姿格数≈现在终版点云规模） |
| 终版重放算子 | `LaserCloudFuseCuda initialized (voxelSize=0.3, threshold=5, reserve=8000000)` | 08:45:57.509 |
| Z6 TSDF 顶点／三角 | 136,662／173,143 | 08:47:43.670 |
| live_mesh 吃帧 | `fed=132 dropped=132`（08:45:38.906）→ `fed=216 dropped=1114`（08:45:47.373）＝**只吃进 16%** | — |

16:58 趟：`fed=2495 dropped=37`（丢 1.5%）——丢帧比例随扫描速度变化。

**结论：live_mesh 的 TSDF 投喂是有损的（队列 64 满即丢），不能直接当产品数据源。**

### 1.5 现有 TSDF 件盘点

| 件 | 性质 | 用作数据源的负担 |
|---|---|---|
| `VoxelTsdfAccumulator`（live_mesh） | 主机侧开放寻址表，槽 `{key,w,n,weight,hitFrames,…}`，上限 2^26 槽（`live_mesh_engine.cu:396-410`）；出构网卡片给 InstantMesh | 异步线程＋满丢队列；显示级引擎（冻结件一行不改、每 cube 至多 3 三角） |
| Z4 `ZGAPI_PointFusion`（`scanning/zg/fusion/`） | ZG PointFusion 复刻，GPU 链 `vfg_*`，带关键帧门 | 每阶段 host 同步＋`cudaDeviceSynchronize`（`vfg_engine.h:27-38`）；在线扩容卡顿、停机构网卡（`eb42976` 说明）；`InsertFrames` 过不了关键帧门的帧整帧不积分 |
| 沙盒 `tsdf_shell_fuse` | 离线 TSDF＋MC 抽壳实验 | 未进主工程 |

---

## §2 目标与非目标

**目标**

1. 底层点云数组（仓库／导出／后处理输入／终版）的融合结果来自 TSDF。
2. 配置文件加开关；源码配置默认走 TSDF。
3. 扫描中与收工的圈选、删除、撤销、续采定案全部可用（改区域口径）。

**非目标（本期不做，只留接口）**

- 不动 live_mesh 显示链与 InstantMesh 冻结件；不换 Z6 网格引擎。
- 不做「融合与构网体素合一」（5000 万二期②项，本设计留口）。
- 不退役 `laser_cloud_fuse_cuda`（开关关＝原行为；退役须人批）。

---

## §3 硬约束

| # | 约束 | 来源 |
|---|---|---|
| C1 | 下游五处建立在「下标稳定＋只追加」上（增量推送、视线法线账本、`removePoints(indices)`、续采定案找下标、仓库 `appendSessionCloud`）。TSDF 会改写已有体素、表面点无稳定下标 → 必须改为「快照替换＋区域口径」 | §1.2 |
| C2 | 12 GB 显存：扫描期 InstantMesh 35M 档 4.10 GB＋五链 ~2.4 GB；主机 32 GB | 5000 万设计 §2 |
| C3 | 帧率：130 fps、**每帧必进**。live_mesh 丢帧实证 → 数据场必须进融合线程 | §1.4 |
| C4 | 融合核在 CUDA Graph 块壳里发射（`ExecuteDeferred`＋`fuseNeedRecapture_`）→ 新核必须 graph-safe：无 host 同步、无流内排序；rehash 只能在 `Finish()` 的 host 侧做 | `laser_cloud_fuse_cuda.h:119-124`；261202 捕获被作废崩溃先例 |
| C5 | 契约指纹：模块目录下全部 `.h` 入指纹（`JmwContract.cmake:33`）——09 加头＝OperatorLib 及依赖方全量重编；只动 07 头＝PipelineManager.dll＋exe 重编 | 禁区 5 |
| C6 | 纪律：默认值变更须批准；`build/bin/*/config/` 不写；目录说明与《开发进度.md》/《工程地图.md》登记须人工触发 | 《AI工作纪律.md》 |

---

## §4 方案选型与分期

| 方案 | 做法 | 结论 |
|---|---|---|
| **A 一期：终版云接 TSDF** | 收工重放后，终版点云取自已经算好的 Z6 TSDF 重放表面点 | **采纳（一期）**：零新 CUDA、扫描链零改动、随时回退 |
| **B 二期：扫描中全程 TSDF** | 新 09 算子：graph-safe GPU TSDF＋表面点提取；07 融合线程切换；推送/编辑/定案改区域口径 | **采纳（二期）**，一期真机验证后立项 |
| C 加权平均代表点 | 每格存加权平均位置，仍非 SDF 场 | 否决：不是 TSDF |
| D 复用 live_mesh 当数据源 | 读回它的顶点当点云 | 否决：丢帧（§1.4） |
| E 复用 Z4 `ZGAPI_PointFusion` | 打开 `zg_online_fusion` 取点 | 缓议：每阶段 host 同步撞捕获窗；关键帧门漏帧；扩容卡顿未解 |

---

## §5 一期：终版云接 TSDF

### 5.1 范围

只改**收工重放产出的终版点云**（`out_.laserXyzFinal/laserNrmFinal`）的来源。扫描中的实时融合、推送、编辑、续采、计数**全部不变**。

### 5.2 数据流

```
现状：原料点＋优化位姿 ─┬─ replayLaser_（首点代表）─→ laserXyzFinal/laserNrmFinal ─→ 02 入仓 / scan_laser_final.ply
                        └─ gpuFinalMesh（TSDF）─→ finish() ─→ zgOrigVertsOcv/Tris ─→ Z6 网格 PLY / 上屏

一期：原料点＋优化位姿 ─┬─ replayLaser_（首点代表）─→ laserCtx（不动）＋ 回退源
                        └─ gpuFinalMesh（TSDF）─→ finish() ─┬→ Z6 网格（不动）
                                                           └→ 【新】finalCloud=tsdf 时覆盖 laserXyzFinal
                                                                顶点＝点；法线＝相邻三角面面积加权
```

### 5.3 改动点

| 文件 | 改动 |
|---|---|
| `modules/07_PipelineManager/pipelines/globaloptim/GlobalOptimObject.h` | `Config` 加 `pointcloudFinalMode`（`FirstPoint`／`Tsdf`，代码缺省 `FirstPoint`＝旧配置零回归） |
| `…/GlobalOptimObject.cpp` | ①构网器构造条件由「Z6 开」放宽为「Z6 开 **或** finalCloud=tsdf」；②`:1402-1410` 之后按模式覆盖 `laserXyzFinal`（＝`zgOrigVertsOcv`）与 `laserNrmFinal`（由 `zgOrigTrisOcv` 算顶点法线）；③回退链见 5.5 |
| `…/scan/ScanPipeline.cpp` | 读 `operators.pointcloud_fusion.finalCloud`（`:231-260` 同款读法） |
| `config/fivechain_operators.json` | 新节 `pointcloud_fusion`（§7） |
| `modules/07_PipelineManager/tests/test_globaloptim.cpp` | 新用例（5.7） |

不新增 09 头 → OperatorLib/LiveMeshEngine 不重编；07 头变 → PipelineManager.dll＋exe 重编（C5）。

### 5.4 「点」与「法线」的定义

- 点＝TSDF 网格去重顶点（Marching Cubes 棱上零交叉点），OpenCV 世界系直出（`finish()` 已是该口径）。
- **法线＝视线法线：指向最近采集光心的单位向量**（261220 真机验证后定稿，见 §11-8；此前曾拟「面绕向面积加权的真表面法线」并逐点翻向光心，真机验证推翻）。光心取重放各帧实际使用的位姿 t（dz 对齐后），最近光心按欧氏距离取，点数×光心数超 2 亿时对光心按步长抽稀；无光心则视为不成形、回退首点。`finish()` 只给顶点/三角，光心由 07 重放循环自己记。
- **为什么不用真表面法线**：这份法线有两个消费方——关闭会话后的头灯着色，与后处理法线阶段给 PCA 法线定「朝外」符号（`mesh_normal_est.cpp:787` 逐点 `dot(PCA, 参考) < 0` 即翻）。后者只需要参考方向平滑且永远在朝外一侧。按 Z6 网格面绕向估计的表面法线在 0.3 mm 档大扫描上方向不可靠（相邻顶点 24% 相反、48% 夹角 >60°；37% 顶点所连面法线相互抵消），平滑 PCA 到 3 mm 邻域也不够（邻域平面度仅约 0.5，表面在毫米尺度是体素台阶状褶皱）。**离线用真实 558 万点跑真实后处理算子实测**：绕向法线做参考→输出法线 18.99% 背向相机（真机 STL 32.9% 面片朝内）；平滑 PCA 参考 8~10%；**视线法线 0.33%**（BPV 面片 6.1%，评估指标在侧面本就分不清）。
- 格长、`minHitFrames`、`carveSteps` 沿用 Z6 现行参数（`followUiResolution` → 界面档；运行副本现为 3／16）。

### 5.5 回退链（任一命中即用首点终版并记 WARN）

构网器不健康 → `finish()` 失败 → 顶点或三角为空 → 法线数与点数不齐。

### 5.6 行为差异（必须知悉）

| 项 | 现状 | 一期后 |
|---|---|---|
| 终版点数 | 修正位姿首点格数（12-19 08:45 趟 ≈289,143） | TSDF 顶点数（同趟 136,662，约 47%） |
| 点距 | 首点＝原始测量点 | 表面点，间距≈格长 |
| 法线 | 视线法线（点 → 采集它的那帧光心） | 视线法线（点 → 最近的重放帧光心）——同义，零语义变化 |
| 后处理输入 | 首点云 | TSDF 表面点云（`NormalStage` 自算 PCA 法线，不依赖来源） |
| 收工耗时 | 两路都跑 | 不变（首点重放保留作回退源） |
| `out_.laserCtx` | 首点重放场 | **不变**（仍指向首点重放场） |

### 5.7 测试（TDD，先红后绿）

1. `FinalCloudTsdfUsesZ6Vertices`：合成帧→`finalCloud=tsdf`→`laserXyzFinal` 与 Z6 顶点逐位相同；法线单位长、＝面加权且逐点朝最近采集光心。
2. `FinalCloudFirstpointUnchanged`：同输入 `finalCloud=firstpoint`→`laserXyzFinal` 与改动前逐位相同（开关关对拍）。
3. `FinalCloudTsdfFallsBackWhenMeshEmpty`：注入空网格→回退首点＋WARN。
4. `FinalCloudTsdfBuildsMeshWhenZ6Off`：`zg_orig_fusion.enabled=false`＋`finalCloud=tsdf`→仍建构网器出点。

---

## §6 二期：扫描中全程 TSDF

> **261220 更新**：二期范围与做法已按 R1 实测重定，见 `2026-12-20-点云融合切换TSDF-二期-design.md`（收工定档＋并行过渡；本节草案中与之冲突处以该篇为准）。

> 立项前提：一期真机验证通过；§8 R1 的 0.1 mm 格数实测完成。

### 6.1 新 09 算子 `laser_cloud_tsdf_cuda`（暂名）

契约对齐 `LaserCloudFuseCuda`（三元组＋pImpl＋`Stream&`；`ExecuteDeferred/Finish/Clear/Reserve/Warmup`），07 融合线程的接线方式不变。差异只在输出口：

| 接口 | 首点算子 | TSDF 算子 |
|---|---|---|
| 输出数组 | 只追加（新体素追加首点） | **快照**（每次提取整表重写 xyz＋normal） |
| `GetFusedPointCount()` | 累计融合点数 | 最近一次提取的表面点数 |
| `removePoints(indices)` | 按下标 | **`eraseRegions(xyz,n,tolMm)`** 按区域清格 |
| 法线 | 另算／视线账本 | 提取时由场梯度给出，随快照 |
| 新增 | — | `extractSurface()`：触发一次表面点提取 |

TSDF 模式下**不建首点哈希**（省其显存），即 §C1 的五处依赖在本模式下不再运行。

### 6.2 数据结构

开放寻址扁平哈希（与现役 `rehashMoveKernel` 同族）。槽 `20 B`：`key 8`（21 bit×3 打包，与现役同一量化）＋`w 4`（符号距离，归一）＋`weight 4`＋`hitFrames 2`＋`flags 1`（carved／touched）＋`pad 1`。法线不入槽（提取时由梯度算），压内存。

### 6.3 积分核（graph-safe，每点一线程）

`R·p+T` → 定位所在格 → 写 8 个角点（三线性权重）；`w` 的取值口径、同面夹角门、权重上限、`minHitFrames`、`carveSteps` 全部沿用 `VoxelTsdfAccumulator`（`ingestFrame` 起于 `live_mesh_engine.cu:87`，同面门与加权递推在 `accumulate_` `:440-484`；具体公式在实施计划里逐行镜像，保证与屏幕所见同一场）。同槽读改写用**每槽自旋锁**（`atomicCAS` 锁字，临界区仅几个 float），不用排序、不用 host 同步。rehash 放 `Finish()` host 侧（现役口径）。

### 6.4 表面点提取核

每槽一线程：跳过 `weight<门限`／`hitFrames<minHitFrames`／carved；查 +x/+y/+z 三个邻格，**符号相反且两端有效 → 该棱上零交叉点**（`t = w_c/(w_c−w_n)`），即 MC 顶点；法线＝三轴中央差分梯度的**负向**归一（相机侧 w<0，朝外＝朝相机＝w 减小方向；261222 二期步骤 2 实现时校正，本节为一期时的提纲，细则以《二期-design》为准）。`atomicAdd` 计数压缩进 `d_fusedXyz/d_fusedNormal`。点序＝槽序（表不 rehash 则稳定；快照语义下无需跨次稳定）。

### 6.5 推送与仓库

- 扫描中：按现役节流（`renderPushIfDue`）在 `Finish()` 后触发提取，推送走 **`pushSessionCloud`（快照替换）**，`appendSessionCloud` 与视线法线账本在本模式下不用。`PointCloudBuffer::pushSessionCloud` 已是「`resize(base)` 再装」（`PointCloudBuffer.cpp:106-118`），点数可增可减。
- 暂停／续采／关闭：全量提取推送（现役 `forceFull` 口径）。
- 待核：06 会话法线通道的写口是否支持随快照整体替换（实施前读码）。

### 6.6 编辑模型（区域口径）

| 操作 | 做法 | 复用件 |
|---|---|---|
| 圈选 | 现役不变（面片 `hideLiveMeshTrisInLasso`／点 `lassoSelectProjected`） | 03 |
| 删除（显示级） | 把圈内位置并入「已删位置集」；推送前按该集过滤快照 | `FcDeletedPositions`／`setLiveEditExclusions`（现役，不动场） |
| 撤销 | 从集合移除该批次，重新过滤即恢复 | 05 `UndoRedoStack`、06 暂存放回 |
| 定案（续采／关闭） | `eraseRegions` 清场内格＋账本登记（含帧水位）＋仓库 `commitEditExclusions` | `LiveMeshSession::eraseRegions` 同款语义；`LaserEditLedger` |
| 删后重扫 | 清掉的格是空的，新观测从权重 0 重起 | `live_mesh_engine.cu:449-465` 同款 |

`sealPendingDeletions` 由「下载整幅→找下标→移除」改为「按区域擦除」；暂停前在飞帧／断档缓存丢弃沿用。

### 6.7 收工重放与一致性门

同一算子批量 `Execute`（过滤后的原料点＋优化位姿）→ `extractSurface()` → 终版点云＋法线 → 02 入仓。一致性门 `laser_pose_consistency.h` 是纯逻辑数格数（`:11-14`），不动。Z6 网格照旧（三期可改为吃同一张表）。

### 6.8 显存/内存估算（待实测）

格数≈同格长首点体素数的 2~4 倍（每点写 8 角、角被邻点共享）。

| 档 | 首点体素数（参照） | 估格数 | 表内存（20 B×2 负载） | 判断 |
|---|---:|---:|---:|---|
| 0.3 mm | 28.9 万（12-19） | 58 万~115 万 | 23~46 MB | 无压力 |
| 0.1 mm | 4,427 万（261213 实测） | 0.9 亿~1.8 亿 | **3.5~7 GB** | 与 InstantMesh 35M 档 4.10 GB 并存**可能超 11 GB** |

→ 0.1 mm 档可行性未定，处置见 §8 R1。

**R1 实测（261220；16,154 帧真实会话，按收工重放同门：跳过无激光槽帧 113、融合门拦截 5,035 帧，投喂 11,006 帧／原料点 126,354,228——与真机日志逐数相同；该趟中途删除了一半扫描区域，账本无法离线复刻，用「只留最终表面附近原料点」模拟，保留 5,810 万点）**。槽数口径＝Z6 `VoxelTsdfAccumulator`：每点写所在格 8 个角，槽数＝角点 voxel 去重数。

| 格长 | 含点格 | **TSDF 槽数（实测）** | Z6 表上限（2^26×85%＝5,704 万） | 48 B/槽（Z6 现槽） | 20 B/槽、50% 负载 |
|---|---:|---:|---:|---:|---:|
| 0.3 mm | 1,345 万 | 2,136 万 | 0.37× | 0.95 GiB | 0.80 GiB |
| 0.2 mm | 2,853 万 | 5,631 万 | **0.99×** | 2.52 GiB | 2.10 GiB |
| 0.15 mm | 4,033 万 | 1.076 亿 | 1.89× | 4.81 GiB | 4.01 GiB |
| 0.1 mm | 5,139 万 | **2.283 亿** | **4.00×** | 10.20 GiB | **8.50 GiB** |

上表 0.1 mm 档原估 0.9~1.8 亿，**实测是它的 1.3~2.5 倍**：原料点自身厚度约 0.4 mm（噪声＋多视角配准残差），格长缩到 0.1 mm 时窄带约 4 格厚（槽数/含点格＝4.44，0.3 mm 时 1.59）；且这是删掉一半区域后的数字。Z6 表到 85% 容量即**静默停止新建体素**（`live_mesh_engine.cu:488`，无日志）。工具 `r1_replay.py`（会话临时目录，不入库）：解 `scan_obs_checkpoint.dat`＋`scan_poses_optimized.art`，优化位姿变换后按格取整去重。

### 6.9 测试（TDD）

- 算子级：合成平面／球面——过零点位置误差 < 格长/10、法线与真值夹角 < 2°；**帧序打乱结果逐位相同**（首点算子做不到）；`minHitFrames` 拦单帧噪点；`eraseRegions` 后同位置重扫可重起；rehash 后结果不变；开关关对拍逐字节相同。
- 集成：实时链回放用例——TSDF 模式暂停/圈删/撤销/续采定案/关闭全流程；点数、包围盒与首点模式同量级。
- 性能：130 fps 回放不丢帧；每次提取耗时打点。

---

## §7 配置节（草案）

```json
"pointcloud_fusion": {
  "_": "【261220 待批】底层点云数据（仓库/导出/后处理输入）的融合来源。",
  "_c_finalCloud": "收工终版点云来源：\"tsdf\"＝取自 TSDF 重放表面点（与屏幕成品网格同一场；格长/minHitFrames/carveSteps 沿用 zg_orig_fusion）；\"firstpoint\"＝现役首点代表重放。TSDF 失败自动回退 firstpoint 并记 WARN",
  "finalCloud": "tsdf",
  "_c_liveCloud": "扫描中实时点云来源（二期）：\"tsdf\"｜\"firstpoint\"；一期只实现 firstpoint，填 tsdf 记 WARN 并按 firstpoint 跑",
  "liveCloud": "firstpoint"
}
```

- 代码缺省（键缺失时）＝两个都 `firstpoint`——旧运行副本零回归。
- 源码配置 `finalCloud="tsdf"`＝人工要求的默认（261220 已批准，见 §11）。
- 运行副本 `build/bin/Release/config/fivechain_operators.json` 属禁区 4，由人工同步。

---

## §8 风险与开放项

| # | 风险 | 处置 |
|---|---|---|
| R1 | **已实测（261220，见 §6.8）**：0.1 mm 2.28 亿槽＝Z6 表上限 4.0 倍（20 B/槽 50% 负载需 8.5 GB 显存，且这是删掉一半扫描区域后的数）；0.2 mm 5,631 万＝上限 99%；0.15 mm 1.9× | **0.1 mm 档按现架构不可行**。二期细化设计时先定其一（或组合）：数据 TSDF 格长下限 `minGridMm`（0.2 mm 档已贴上限，须新表且容量 ≥2^27）／表放主机（积分改 CPU 多线程）／空间分块流式（5000 万二期②③）／三期「体素合一／密集投影点」另议 |
| R2 | 点数语义变化（终版约为现在一半） | 一期真机由人工看「点云数量」读数、导出与后处理结果是否接受；不接受则转三期「密集投影点」 |
| R3 | 每槽自旋锁在密集区的争用 | 实施时打点；退路＝存可交换的累加和、把同面门挪到提取阶段 |
| R4 | 二期改公共头（09 新算子头＋`ISceneFeed`/`ScanTypes.h`）＝全量重编 | 实施前明示；与 `replace_dlls.ps1` 护栏对齐 |
| R5 | 快照推送在 0.1 mm 档的单次体量（千万级点 ×4 跳拷贝） | 扫描中 `showBackdrop=false` 时只写仓库不上屏；节流；暂停/关闭才全量 |
| R6 | 与 live_mesh 两张 TSDF 表并存时的口径漂移 | 两处 `w` 公式逐行镜像＋对拍用例；三期合一后消除 |
| R7 | `out_.laserCtx` 仍指首点场 | 一期不动；已查清 `laserCtx` 全仓无消费方（仅 `GlobalOptimObject.cpp:1398` 赋值） |
| R8 | **参考法线进后处理定符号不可靠（261220 真机实证，一期真机验证发现）**：B 口径（按 Z6 面绕向估计表面法线）在 0.3 mm 档大扫描上方向不可靠，后处理 STL 大趟 32.9% 面片背向最近光心 | **已定稿修法（§11-8）**：参考改为视线法线；离线用真实 558 万点实测背向相机 18.99%→0.33%（BPV 面片 6.1%）；待真机复验 |

---

## §9 需人工裁定

1. 分期：先做一期、真机验证后再定二期？（推荐是）
2. 「点」的口径：TSDF 网格顶点（推荐起步）／保留原始点密度（三期「密集投影点」）
3. 源码配置 `finalCloud="tsdf"` 设为默认——明确批准（禁区 2）；代码缺省保持 `firstpoint` 是否同意
4. 运行副本配置由人工同步（禁区 4）
5. 二期 0.1 mm 档：R1 实测后再定处置
6. 本设计在《工程地图.md》§2 与《开发进度.md》的登记，批准后进行（禁区 7）

---

## §10 顺序与停等点

```
设计批准 →【停】→ 实施计划（writing-plans）→【停】→
一期：改码 → 编译绿 → ctest 全量绿 →【停·等拍板】→ 提交推送 →【停·汇报】→
人工同步运行副本 → 真机验证（人工）→【停】→ 决定是否立项二期 / R1 实测
```

每步遵守《AI工作纪律.md》停等纪律；一轮只做一件事。

---

## §11 裁定记录（261220，人工「可以」）

| # | 事项 | 裁定 |
|---|---|---|
| 1 | 分期 | 先做一期「终版云接 TSDF」，真机验证后再定二期 |
| 2 | 「点」的口径 | TSDF 网格顶点（保留原始点密度的「密集投影点」列为三期备选） |
| 3 | 默认值 | 源码配置 `operators.pointcloud_fusion.finalCloud="tsdf"`；代码缺省保持 `firstpoint`（旧运行副本零回归） |
| 4 | 运行副本 | `build/bin/Release/config/` 由人工同步（禁区 4） |
| 5 | 0.1 mm 档 | 二期立项前先做 §8 R1 的格数实测 |
| 6 | 登记 | 《工程地图.md》§0.2/§2 与《开发进度.md》①②③ 已登记 |
| 7 | 法线口径（实施中追查后改判，先 A 后改定 B） | 曾定 **B：TSDF 点法线＝真表面法线（顶点相邻三角面面积加权），逐点翻成朝最近采集光心**（261220 人工「B，用真表面法线」）。真机验证推翻，见 8 |
| 8 | 法线口径（真机验证后定稿） | **A：TSDF 点法线＝视线法线（指向最近采集光心的单位向量）**（261220 人工「可以，按推荐」）。依据：真机大趟 STL 32.9% 面片朝内；离线用真实 558 万点跑真实后处理算子——绕向法线参考 18.99% 背向相机、平滑 PCA 参考 8~10%、视线法线 0.33%。备选②「显示用真表面法线、另开定向参考通道给后处理」未采用：改动跨 06/07/02/04 且真表面法线在褶皱表面上相邻顶点 20% 相反，显示未必更好 |

未决：§8 R1 实测时点（二期立项前）。§8 R7 已查清：`laserCtx` 全仓只有赋值、无消费方（仅 `GlobalOptimObject.cpp:1398` 赋值、`:1469` 注释提及），一期不动它无影响。实施计划：`docs/plans/2026-12-20-点云融合切换TSDF-plan.md`。
