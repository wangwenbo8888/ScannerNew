# 收工「TSDF 接 MC」设计——全局优化后带截断带的 TSDF 经经典 Marching Cubes 出网格，终版点云取 MC 顶点

- **日期**：2026-12-26
- **状态**：**已批准**（261226 人工「按推荐执行」——连同 §11 六项按建议定，裁定见 §10）。实施计划：`docs/plans/2026-12-26-收工TSDF接MC出点云-plan.md`
- **触发**：人工 261226「现在显示用 livemesh，全局优化后是 tsdf+mc 生成最后的网格，把最后网格点云发给后处理算法做处理」→「这个实现可以吗？有什么困难？」→ 四条裁定（§0）
- **涉及**：09（新算子 `tsdf_shell_mc_cuda`）、07（`globaloptim` 收工编排与终版点云选源、用例）、02（收工消费，接口不变）、`config/fivechain_operators.json`
- **不动**：LiveMesh 显示链与 InstantMesh 冻结件；扫描中的数据 TSDF（点数读数、快照推送、定案擦除、兜底）；后处理链的算法、阶段与参数
- **口径沿用**：显存预算参照 `docs/plans/2026-12-13-5000万点云架构演进-design.md`；算子契约 `docs/规范与模板/算子规范.md`；积分与 MC 的数学参照＝沙盒 `sandbox/fullgpu_optimize/ops/scanning/fusion/tsdf_shell_fuse/` 与主仓 ZG 复刻 `modules/09_OperatorLib/scanning/zg/fusion/src/vf_core.cpp`

---

## §0 人工裁定（261226，本设计的前提）

| # | 裁定 | 落在哪 |
|---|---|---|
| 1 | 后处理要**点**：终版点云＝MC 网格的顶点，后处理链不变 | §2 目标 1、§6.3 |
| 2 | 0.1 mm 档不会扫大面：容量不够靠降档，不重写存储布局 | §5.6、§8 R1 |
| 3 | 全局优化后用 TSDF 数据接 MC 出网格；Z6 的收工重放让位 | §5、§6.1、§6.5 |
| 4 | 数据 TSDF 不再出终版点云，由 MC 出；**接口保留，注明来龙去脉** | §6.3 |

**分工（人工同日澄清）：显示是显示，最后生成是最后生成。** 扫描中的显示＝LiveMesh 实时三角面，不动；本设计只改「全局优化之后」这一段。

---

## §1 现状（事实；均已对照代码）

### 1.1 全局优化之后现在发生什么

收工重放的同一个循环里，每个过门帧的「缓存的设备系激光点＋优化后位姿」同时喂两张表（`modules/07_PipelineManager/pipelines/globaloptim/GlobalOptimObject.cpp:1344-1378`）：

| 表 | 出什么 | 去向 | 本设计 |
|---|---|---|---|
| 数据 TSDF 重放表 `TsdfReplayFuse`（`:84-144`） | 零交叉表面**点** | 终版点云 → 入仓 → 后处理链 → STL | **裁定 4：不再出终版点云** |
| Z6 `LiveMeshGpuBuilder`（`:1220-1239`、`:1368-1378`） | InstantMesh ShortV 三角面 | 关闭会话后推 3D 视图显示（`modules/02_Scanning/ScanWorkflow.cpp:836-843`）＋`artifacts` 落盘 | **裁定 3：让位** |

终版点云三级回退：数据 TSDF 重放 → Z6 构网顶点 → 不替换（`modules/07_PipelineManager/pipelines/pointcloud_final_source.h:108-135`）；法线一律由框架算视线法线（`:36-69`）。

### 1.2 「最后生成」里没有 MC

数据 TSDF 每个点只写所在格的 8 个角（`modules/09_OperatorLib/scanning/fusion/laser_cloud_tsdf_cuda/laser_cloud_tsdf_cuda_impl.cu:99-129`），出点是棱上零交叉插值（`:155-183`）。网格由后处理的滚球从点上重新构（`modules/04_PostProcessing/PostProcessWorkflow.cpp:59-117`）。

### 1.3 「带截断带的 TSDF＋经典 MC」在仓库里已有三处，都没启用

| 件 | 位置 | 性质 | 为什么不能直接用 |
|---|---|---|---|
| 沙盒 `tsdf_shell_fuse` | `sandbox/fullgpu_optimize/ops/scanning/fusion/tsdf_shell_fuse/` | CPU 备用算子：τ＝2×格的带状泼溅、加权平均、经典 MC（顶点棱上插值、按棱共享、八角全有才切） | 单线程 `std::unordered_map`；无降档、无显存预算、无进度回调 |
| ZG 复刻 Z4 | `modules/09_OperatorLib/scanning/zg/fusion/`（`vf_impl.cpp`、`vf_core.cpp`） | CPU＋GPU 积分，MC 在 CPU；带关键帧门；`min\|sdf\|` 就近者胜 | 关键帧门会丢帧；就近者胜在逐点泼溅下出海绵碎片（沙盒头文件「偏差 D-T3」）；在线融合长期关闭 |
| ZG 复刻收工 CPU 后端 | `modules/09_OperatorLib/scanning/zg/fusion_orig/` | `zg_orig_fusion.backend="cpu"` | 最多抽 300 帧 |

### 1.4 为什么窄带不能直接接经典 MC

经典 MC 只切「八个角都有值」的立方体（沙盒 `tsdf_shell_fuse.cpp:643`、ZG 复刻 `vf_core.cpp:245`）。窄带只在贴着表面的一层角点上有值，表面前后一格没有值，直接套用会让大量立方体被跳过、壳上开洞。Z6 的 ShortV 能在窄带上工作，是因为对缺席的角用 ±1e6 外推（`modules/09_OperatorLib/live_mesh/im/src/gpu/find_neighbors.cu:37-48`）——那会在覆盖边界造出假面，只适合显示。

**所以接经典 MC 必须同时换成带截断带的积分。这是算法上的硬依赖。**

### 1.5 实测数字（261226 真机，`build/bin/Release/logs/jmw_2026-12-26.log`）

| 项 | 16:36 趟 | 16:07 趟 |
|---|---|---|
| 重放帧／原料点 | 8029／5806 万 | 2135／1667 万 |
| 收工总耗时 | 612 s | 153 s |
| Z6 收工构网 | 顶点 172,450／三角 229,952 | 顶点 123,018／三角 149,311 |
| 终版点云（数据 TSDF 重放） | 270,179 点 | 245,294 点 |

收工时间与重放帧数成正比、约 65～70 ms／帧，大头是 Z6 逐帧构网。

### 1.6 容量现状

数据 TSDF 表 2^26 槽；配置说明文字：0.1 mm 约 0.12 m² 表面后开始降档（`config/fivechain_operators.json` `pointcloud_fusion.regridLoad`）；按面积换算 0.3 mm 约 1 m²。

---

## §2 目标与非目标

**目标**

1. 收工：优化后位姿的原料点 → **一张带截断带的 TSDF** → **经典 Marching Cubes** → 网格。终版点云＝该网格的顶点（法线仍由框架算视线法线），送后处理链。
2. 收工后的显示网格＝这张 MC 网格。
3. Z6 的收工重放让位：收工不再创建、不再喂 `LiveMeshGpuBuilder`；LiveMesh 扫描中预览不动。
4. 数据 TSDF 重放不再出终版点云；选源接口保留，来龙去脉写进代码注释与本设计。
5. 收工不比现在慢。

**非目标**

- 不动 LiveMesh 显示链、InstantMesh 冻结件、`LiveMeshSession`。
- 不动扫描中的数据 TSDF。
- 不动后处理链的算法、阶段与参数（它仍然吃点）。
- 不做雕刻（留参数位，二期项）；不换存储布局（裁定 2）。
- 不删除 Z6 收工构网与数据 TSDF 重放的代码，只停用（退役须人批，《AI 工作纪律》禁区 3）。

---

## §3 硬约束

| # | 约束 | 来源 |
|---|---|---|
| C1 | 算子三元组契约（Params/Result/Operator＋pImpl＋末参 `Stream&`）；新增 09 公共头＝契约指纹变＝全量重编；CUDA 五件套命名 `<名>_cuda.h/.cpp/_pimpl.h/_impl.cu` | `docs/规范与模板/算子规范.md`、09 AGENTS |
| C2 | 12 GB 显存；收工建表须过显存预算（分配后空闲 ≥ 总显存 20%，裕量 1.25） | 5000 万设计 §2、`modules/07_PipelineManager/pipelines/scan/vram_budget.h:15,38` |
| C3 | 每个原料点写约 60～120 个体素（τ＝2 格），5800 万点≈60 亿次更新——必须 GPU；MC 也在 GPU | §5.3 |
| C4 | 经典 MC：只切八角全有的立方体；角间观察方向门 | `tsdf_shell_fuse.h:14-18` |
| C5 | 收工无实时约束，但要进度回调与可取消 | 现有 `cb`／`cancel` 口径 |
| C6 | 删除账在喂入之前过滤（双位姿＋帧水位），不改 | `modules/07_PipelineManager/pipelines/globaloptim/laser_edit_exclusion.h`、`GlobalOptimObject.cpp:1121-1135` |
| C7 | 符号约定：相机侧 w＜0；「朝外」＝朝相机（与视线法线、现数据 TSDF 同） | `laser_cloud_tsdf_cuda` AGENTS |
| C8 | 纪律：缺省值变更须批准；`build/bin/*/config/` 不写；退役不删；提交须拍板 | `docs/规范与模板/AI工作纪律.md` |

---

## §4 方案选型

| 方案 | 做法 | 结论 |
|---|---|---|
| **甲：新 09 算子「带截断带 TSDF＋经典 MC」（GPU）** | 复用 `laser_cloud_tsdf_cuda` 已验证的 GPU 开放寻址表（锁位、墓碑、合并式降档），新增带截断带积分核与经典 MC 核 | **采纳** |
| 乙：把沙盒 `tsdf_shell_fuse` 直接搬进收工 | CPU 件原样用 | 否决：单线程哈希表，60 亿次更新是分钟级以上；无降档与显存预算。**保留为参照实现与测试基准** |
| 丙：启用主仓 ZG 复刻（Z4 GPU 积分链＋`vf_core` MC） | 现成代码 | 否决：MC 在 CPU；关键帧门丢帧；`min\|sdf\|` 出碎片（§1.3） |
| 丁：沿用 Z6 ShortV，让终版点云取它的顶点 | 改动最小 | 否决：顶点不插值、每立方体每组 ≤3 面、缺席角外推造假面——显示级。（即 261226 上午的「单表化（甲）」，人工已否。与本设计的区别：那个拿显示级的表出点；本设计新做带截断带的场＋经典 MC） |

---

## §5 算子设计：`tsdf_shell_mc_cuda`（09 新算子）

### 5.1 接口

```
struct TsdfShellMcCudaParams {
    float  voxelSize        = 0.5f;     // mm，初始格长（07 传收工定档的格长）
    size_t slotCount        = 1 << 26;  // 表容量（2 的幂，构造期定死）
    float  truncFactor      = 2.0f;     // 截断距离 τ＝truncFactor×格长（沙盒／ZG 证据常数 2.0）
    float  lateralFactor    = 1.5f;     // 横向半窗＝lateralFactor×格长
    int    minHitFrames     = 2;        // 导出门：独立命中帧数（1..16）——人工裁定缺省 2
    float  minWeight        = 0.25f;    // 导出门：累计权重（沿用现数据 TSDF 口径）
    float  regridLoad       = 0.6f;     // 占用超过该比例 → 格长×2（合并式降档，沿用）
    float  maxVoxelSize     = 1.0f;     // 降档上限
    float  cornerRayGateDot = -0.5f;    // MC 角间观察方向门（≈120°，沙盒／ZG 常数）
    size_t maxVertices, maxTriangles;   // 输出缓冲上限（按定档估算预留，§5.7）
};
// 生命周期同现数据 TSDF 的同步用法（TsdfReplayFuse）：
ExecuteDeferred(view, R, T, Stream&)   // 积分一帧
Finish()                               // 落地：读计数、按需降档、表满标志
ExtractMesh(Stream&)                   // 经典 MC；幂等，可重复调用
Clear / Reserve / Warmup
```

结果：`vertices`（xyz 交错，mm）、`vertexNormals`、`triangles`（索引）、`truncated`（缓冲溢出）、`regridHappened`、`tableFull`、各项计数。

### 5.2 表

沿用 `laser_cloud_tsdf_cuda` 的 26 B/槽 SoA（`key 8｜w 4｜weight 4｜nrm 4｜hits 2｜frame 4`）、20 位×3 带偏置键、64 位散列、线性探测（≤4096）、键锁位自旋、墓碑、合并式降档——**同一套机制，不另写一份**（实施时把公共部分提成 09 内部头，两算子共用；不改公共接口）。w 存毫米、夹到 ±τ。

### 5.3 积分（带截断带）

每点一线程。世界点 p、视线 u＝(t−p)/‖·‖（指向相机）。以 p 所在格为中心，遍历半径 r＝⌈τ/格⌉+1 的体素中心 c：

```
球窗：‖c−p‖² ≤ τ² + 格²                    // 沙盒「偏差 D-T2」：多留一格余量保 MC 角覆盖
横向：‖(c−p) − ((c−p)·u)u‖ ≤ 1.5×格         // 只刷视线两旁一条
wVal ＝ (c−p)·u，夹到 [−τ, +τ]               // 相机侧为负
wt   ＝ 1
更新：同面门 dot(n_old, u) ≥ 0 才更新；w、法向按 α＝1/(weight+1) 加权平均；weight 不封顶；hits 帧内去重
```

每个点写入的体素数：τ＝2 格时约 60～120 个（沙盒口径）。

**与沙盒的两处差异（登记）**：①保留同面门（沙盒靠 MC 角门兜；同面门在现数据 TSDF 与 Z6 上 261211 真机验证过防薄壁反面污染）；②w 不归一化（沙盒夹到 [−1,1]），等价。

### 5.4 导出门

MC 只用 `weight ≥ minWeight` 且 `hits ≥ minHitFrames` 的体素；不过门的角视同缺席，所在立方体被八角规则跳过。

### 5.5 经典 Marching Cubes（GPU）

```
以每个「三轴坐标均为 1 的倍数」的体素为锚（step＝1）
  查 8 个角（读者不取锁；收工是静止的，没有并发写）
  八角全有才继续；角间观察方向门：dot(n_锚, n_邻角) > −0.5
  立方体索引 → 棱表／三角表（Lorensen–Cline；表值取沙盒 tsdf_mc_tables.h，与 ZG 提取版一致）
  顶点＝棱上零交叉线性插值 t＝(0−a)/(b−a)，夹到 [0,1]
  顶点去重＝棱键（两角键有序混合）→ 原子哈希表登记顶点号（CAS 抢空槽，同键共享 → 无裂缝）
  退化过滤：L1 边长 < 1e−9 才丢
  绕向：朝相机侧（w<0 一侧），与视线法线口径一致（C7）
法线＝面片法向累加归一（沙盒口径）；零向量 → (0,0,1)
```

- 两遍：第一遍在设备上发射（顶点哈希＋三角原位写），第二遍压缩、下载。
- 缓冲溢出：停止发射、`truncated=true`、WARN 一次。
- 不限每立方体三角数（与 Z6 ShortV 的「每组 ≤3 面」不同）。

### 5.6 降档与容量

沿用合并式降档（格长×2，w 以毫米原样搬，`laser_cloud_tsdf_cuda_impl.cu:237-284`）。带截断带的体素数约为窄带的 2～3 倍：0.3 mm 档约 0.3～0.5 m²、0.1 mm 档约 0.04～0.06 m² 后开始降档（推算，实施时实测标定）。按裁定 2，靠降档解决；每次降档记 WARN、格长进日志。

### 5.7 时间与显存预算（推算，实施时实测）

| 项 | 估算 |
|---|---|
| 积分 | 5800 万点 × 约 100 个体素 ≈ 60 亿次原子更新 → GPU 秒级 |
| MC | 锚数≈在用槽数（数千万）× 8 次查找 → 秒级 |
| 表 | 2^26 × 26 B＝1.74 GB；可按定档估算与显存预算取更大（收工时扫描中的表已释放；261226 真机开会话时空闲 10.8 GB） |
| 输出缓冲 | 顶点 24 B、三角 12 B；按「在用槽数 × 0.6 顶点、× 1 三角」预留，上限可配 |

### 5.8 测试（TDD，09 算子级）

1. 合成平面／球：零交叉位置误差＜格长/10、法线夹角＜2°。
2. 帧序打乱结果相同（原子累加浮点次序不保证逐位，按排序点集容差 1e-3 比）。
3. `minHitFrames` 拦单帧噪点；`minWeight` 门。
4. 八角规则：窄覆盖边界不出假面（与 Z6 外推行为对照）。
5. 与沙盒 CPU 参照对拍：同一批合成帧（对拍时关同面门）——顶点集合合误差 ≤1e-3 mm、三角数一致。
6. 合成封闭体（球）抽壳后水密：边界边 0。
7. 降档后仍出同一平面；缓冲溢出标志；显存不足建表失败不崩。

---

## §6 07 编排

### 6.1 收工重放循环

`prepReplayFrame` 之后（`GlobalOptimObject.cpp:1344-1357` 的位置），把喂 `replayLaser_`（数据 TSDF 重放）与 `gpuFinalMesh`（Z6）的两处换成喂新算子：`ExecuteDeferred` → 立即 `Finish`（同步，同 `TsdfReplayFuse::fuse` 的用法，`:99-107`）。过门规则、优化位姿、dz 对齐、删除账过滤全部不变。光心收集沿用（视线法线用）。全部帧喂完后 `ExtractMesh`。

### 6.2 收工定档

沿用候选格长枚举（请求格长 ×1/2/3/4/5/6/8）与预算 4500 万槽（`modules/07_PipelineManager/pipelines/globaloptim/tsdf_grid_budget.h:34-54`）。**槽数估算要换成带截断带口径**：现在是「每点 8 个角去重」（`:14-15`），新口径＝带内体素去重。实施时先用沙盒 CPU 件在真机趟的原料上标定「带内体素数／8 角数」的系数 K，估算＝现口径 × K，K 初值 2.5〔待实测〕。

### 6.3 终版点云选源（接口保留，注明来龙去脉）

`pointcloud_final_source.h` 的接口保留：

- `FinalCloudSource` 增 `McVertices = 3`；**`TsdfReplay = 1`、`Z6Vertices = 2` 两个枚举值保留不删**，注释写明：它们是 261220 一期与 261226 三期全切的产物；261226 人工裁定「最后生成的抽壳用 TSDF＋MC，Z6 收工重放让位，数据 TSDF 不再出终版点云」后不再产生，保留只为旧日志、旧产物与旧用例可读。
- `chooseFinalCloud` 保留三级形态：① MC 顶点（成形且有采集光心）→ ② Z6 顶点（收工不再构 Z6，入参恒空，恒不命中）→ ③ 不替换。（人工裁定：第 2 级保留，恒不命中）
- 法线：仍用 `computeViewNormals`（视线法线）。头文件里「为什么是视线法线」的依据是 Z6 网格绕向不可靠；MC 网格的绕向由场的符号决定、可靠——是否改用网格法线留作后续议题，本次不动。

### 6.4 显示网格与落盘

MC 网格的顶点、三角经原通道 `out_.zgOrigVertsOcv/zgOrigTrisOcv` 推 3D 视图（`ScanWorkflow.cpp:836-843` 的 `pushFinalMesh`）；字段名保留，注释写明来源已换。PLY 落盘沿用 `writeZgMeshBinaryPly`（`GlobalOptimObject.cpp:1429-1430`），路径由配置给（§7）。

### 6.5 Z6 收工重放让位

收工不再创建 `gpuFinalMesh`（`LiveMeshGpuBuilder`，`:1220-1239`）与 CPU 后端 `zgOrigEng`，不再喂帧（`:1368-1414`）。类与代码保留。`LiveMeshSession`（扫描中预览）不受影响。

### 6.6 进度与日志

进度回调：85%「TSDF＋MC 抽壳」。日志对齐现有口径：

- `[GlobalOptim] 收工 TSDF＋MC: 格长=… 重放帧=… 在用槽=… 降档=… → 顶点=… 三角=… 耗时=…`
- `[GlobalOptim] 终版点云来源=MC 顶点: 点=… 格长=…`

### 6.7 测试（07）

`test_globaloptim`（现 46 例）中涉及数据 TSDF 重放选源与 Z6 顶点选源的用例改口径；新增：MC 顶点选源、回退链（MC 不成形 → 不替换并降级）、删除账在 MC 结果里生效（定案前后水位）、收工不再创建 Z6 构网器。

---

## §7 配置（缺省值均待人工批准）

**新节** `operators.tsdf_shell_mc`：`enabled`（建议缺省 `true`）、`truncFactor` 2.0、`lateralFactor` 1.5、`minHitFrames` 2、`minWeight` 0.25、`regridLoad` 0.6、`cornerRayGateDot` −0.5、`outPath`。

**沿用**：`zg_orig_fusion.autoFitGrid/gridBudgetSlots/gridMaxFactor/outPath`（定档与落盘）；`pointcloud_fusion.*`（扫描中的数据 TSDF）；`live_mesh_preview.*`（扫描中预览）。

**退役**（出现即告警、被忽略，沿用 `liveCloud/finalCloud` 的做法）：`zg_orig_fusion.backend/maxFrames` 及仅 CPU 后端读取的键。zg_orig_fusion.enabled 的含义改为「收工落盘 MC 网格」。outPath 缺省 rtifacts/tsdf_mc_mesh.ply。 

**回退开关**（保留一个版本期）：global_optim.finalSource = mc | legacy，缺省 mc；legacy＝回到本设计之前的行为（Z6 收工重放＋数据 TSDF 重放出终版点云），旧路径代码停用不删。

---

## §8 风险与开放项

| # | 风险 | 处置 |
|---|---|---|
| R1 | 容量：带截断带体素≈窄带 2～3 倍，大件更早降档变粗 | 裁定 2 接受；降档记 WARN、格长进日志 |
| R2 | 无雕刻：表面前方浮噪会成壳（浮片／双面） | `minHitFrames` 与后处理进门清扫兜一部分；雕刻列二期（沿视线、带内） |
| R3 | 同面门与 MC 角门并存，与沙盒不完全等价 | 对拍时关同面门；真机对比开关前后 |
| R4 | 收工后显示网格换成 MC 网格，观感与 LiveMesh 预览不同（无小洞、更光滑） | 真机目视 |
| R5 | 后处理滚球封装的种子球心未初始化（《开发进度》问题池 261226）仍在路径上 | 另案，人工批准后修 |
| R6 | 0.1 mm 档容量小，定档会选到粗格长 | 真机小件验证，看定档结果 |
| R7 | 新 09 公共头＝全量重编 | 实施前明示 |
| R8 | 回退链少一级（Z6 顶点不再有） | MC 不成形直接降到会话层快照并标降级 |
| R9 | 终版点云密度变化：MC 顶点间距≈格长 | 实测对比现零交叉点；后处理点距估计、滚球半径随之 |
| R10 | 定档估算系数 K 未标定 | 实施第一步先标定 |
| R11 | 收工时间预期变快（去掉 Z6 逐帧构网），未实测 | 真机计时对比 §1.5 |

---

## §9 顺序与停等点

```
设计批准【停】→ 实施计划（writing-plans）【停】→
09 算子 TDD → 编译绿 → ctest 全量绿【停·等拍板】→ 提交 →
07/02 接线 TDD → 编译绿 → ctest 全量绿【停·等拍板】→ 提交 →
真机验证（人工，只跑 Release）【停】→ 文档登记
```

真机验证清单与判读标准（人工执行）：

| 趟 | 看什么 | 通过标准 |
|---|---|---|
| 静止小件 | `终版点云来源=MC 顶点`、`收工 TSDF＋MC` 两行 | 无回退、无 error；顶点数与三角数和以往 Z6 同量级 |
| 移动扫描＋「暂停→圈删→续采」 | 删除账 | 已删区域不出现在 MC 网格与终版点云；重扫区域能出新点 |
| 0.1 mm 档小件 | 定档格长、降档 WARN | 不崩；格长有日志 |
| 后处理 | STL 朝向、三角数 | 与 261220 修复后的口径一致或更好 |
| 计时 | 收工总耗时 | 对比 §1.5 |

---

## §10 裁定记录

| 日期 | 事项 | 裁定 |
|---|---|---|
| 261226 | 设计意图 | 「显示用 livemesh，全局优化后是 tsdf+mc 生成最后的网格，把最后网格点云发给后处理」 |
| 261226 | 后处理吃点还是网格 | 要点 |
| 261226 | 0.1 mm 档容量 | 不会扫大面；靠降档 |
| 261226 | Z6 收工重放 | 让位 |
| 261226 | 数据 TSDF 出终版点云 | 不要；由 MC 出；接口保留，注明来龙去脉 |
| 261226 | 设计整体与 §11 六项 | 人工「按推荐执行」：显示网格用 MC 网格；`minHitFrames` 缺省 2；雕刻本次不做；回退链保留 Z6 顶点一级；配置节 `tsdf_shell_mc`、落盘 `artifacts/tsdf_mc_mesh.ply`；保留回退开关 `global_optim.finalSource`（缺省 `mc`）一个版本期 |

---

## §11 出稿时的待确认项（261226 人工「按推荐执行」，全部按建议定）

1. 收工后的显示网格就用这张 MC 网格，顶替原来 Z6 那张——**已定：是**。
2. `minHitFrames` 缺省——**已定：2**（离线验证过的配方是「最小权重 2」；本设计把「最小权重」拆成 `minWeight` 与 `minHitFrames` 两道门）。
3. 雕刻——**已定：本次不做**，留参数位，列二期。
4. 回退链——**已定：保留「Z6 顶点」这一级**（入参恒空、恒不命中），与「接口保留」一致。
5. 命名——**已定：配置节 `tsdf_shell_mc`，落盘 `artifacts/tsdf_mc_mesh.ply`**，`zg_orig_fusion.enabled` 的含义改为「收工落盘 MC 网格」。
6. 回退开关——**已定：保留一个版本期**，`global_optim.finalSource = mc | legacy`，缺省 `mc`；旧路径代码停用不删。
