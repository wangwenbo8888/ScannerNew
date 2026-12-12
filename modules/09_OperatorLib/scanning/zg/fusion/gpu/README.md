# zg/fusion/gpu — 融合域 GPU 编译单元（vfg_*）

M1 GPU 融合链（设计 §4）：Task 6 `vfg_table`（SoA 体素哈希表容器）、
Task 7 `vfg_fuse`＋`vfg_math`（K0 变换＋K1 泼溅出票——bit-exact 数学核心）、
Task 8 `vfg_sort`（K2 票据排序——cub radix stable，cub 编译隔离 TU）、
Task 9 K3 段边界＋秩中位（K3a 段表/scan 在 `vfg_sort`——复用 cub 隔离 TU；
K3b 中位核＋`medianVotes` host 在 `vfg_fuse`——纯设备代码零 cub 依赖，
保持快迭代）、Task 10 K5 场更新（`applyVotes` host＋`applyVotesKernel` 在
`vfg_fuse`——每段一线程 `vfgProbeClaim` CAS 占槽＋newly 分派的新格直写/
旧格单写 float 递推；递推两函数 `vfgVoteWeightNext`/`vfgVoteRecurseTsdf`
进 `vfg_math` 法典 float 域段——CPU `vf_impl.cpp:98-106` 逐字符镜像，
产线对拍见 `tests/test_zg_gpu_fusion.cpp` GpuFusion.ApplyVoteRecursion*）、
Task 11 `vfg_engine.{h,cpp}`（host 编排引擎——**纯 C++ TU**，经
`vfg_fuse.h` 引 cuda_runtime.h：单条 `cudaStreamNonBlocking` 流＋Table
（在线起步 4M 槽＋`kGrowLoadFactor=0.5` 自动扩容——Phase A 裁定见
`VfgTableSim.ProbeChainSimulation`）＋TicketStore/VoteStore＋pinned 点暂存；
每帧 [splat→sort→median→applyVotes→growIfNeeded]、错误粘性不回退 CPU；
pImpl 缝合见 `vf_impl.cpp`（门控留共用段）；M1 同步策略与 Task 13 优化
余量清单登记在 `vfg_engine.h` 头注；后续任务续建于此目录）。
Task 16 `vfg_mc`（M3 域 M1 活跃立方体枚举 mcGather——8 角存在性全过门
＋容量门前置）、Task 17 mcEmit（M2 发射核——cubeindex/插值/棱键/两道门/
绕向位→EdgeTicket/TriTicket 双仓；数学经 `vfg_math.h` M3 法典段）、
Task 18 `vfg_mc_compact.cu`（M3 归并 mcCompact——cub 编译隔离 TU〔K2/
K3a 先例，`vfg_mc.cu` 保持无 cub 快迭代〕：C1 棱票排序→C2 段边界＋代表
〔min 位模式确定性＋全同校验 OR 折叠防线→`kMcErrBlendNonIdempotent`〕
→C3 ×grid 世界化→C4 三角票复合键排序→C5 二分展开＋wound 换序→C6 法向
票据排序串行累加归一→C7 计数回读；MeshOut 输出仓＋grow-only scratch；
法向 K-ulp 受控偏差〔累入序=tri_rank 规范序〕登记 D4 材料）。

## 三条钉死纪律

1. **字符串字面量一律 ASCII**（中文只进注释）——nvcc 前端在 DBCS 代码页下
   会吞掉紧贴多字节字符的闭引号（Task 6 实证）。裸 nvcc 手工编译须自带
   `-Xcompiler=/utf-8`（CMake 已对构建内编译代传，此提醒仅针对绕过构建
   系统的手工复现命令）。

2. **kernel 数学只经 `vfg_math.h`**——设备代码禁写裸 double 运算。
   `vfg_math.h` 是 bit-exact 映射法典（CPU `vf_impl.cpp` ↔ CUDA `__d*_rn`
   左结合表达式逐行对照，每函数旁注 CPU 行号）；绕过它＝绕过唯一防呆
   形态，必然破坏与 CPU 的位级一致。`-fmad=false` 已由 CMake 对本目录
   `*.cu` per-TU 生效——那是外因保险，表达式形态必须走法典。

3. **原点格键 0 不支持**——`PackKey(0,0,0)＝0` 与表容器空槽哨兵冲突
   （`vfg_table.h` 头注登记）。扫描域外，设计已裁定可忽略；键 0 传入
   表容器＝未定义行为。

## 变更同步义务（见 vfg_math.h 头注 I-1 登记）

CPU 侧窗口数学在 `vf_impl.cpp` 有**两份内副本**（:62-90 per_frame_vote
分支／:111-143 plain 分支）。改动任一副本须同步：`vfg_math.h` 法典＋
`tests/test_zg_capacity_probe.cpp` countTickets 复刻件＋
`tests/test_zg_gpu_fusion.cpp` refSplatTickets 复刻件（plan 附录 C 同步
义务清单已扩充）。

CPU 侧 K5 递推有**两处**（Task 11·M6 补登记；行号截至 261123）：per_frame_vote
帧末聚合 `vf_impl.cpp:98-106`（权重先 `+=1` 后消费的时序与字面表达式形都是位级
契约）＋plain 分支逐点递推孪生副本 `vf_impl.cpp:167-173`（avg_fuse 路径
`e->weight += 1.0f; e->tsdf = (e->tsdf*(e->weight−1.0f)+sdf)/e->weight`——
同式逐字符；GPU 链只对拍 vote 路径〔设计 §2.1 裁定：vote 为 P0 默认〕，
改任一处仍须同步）。改动须同步：
`vfg_math.h` float 域段 `vfgVoteWeightNext`/`vfgVoteRecurseTsdf`（法典）
＋ `vfg_fuse.cu` applyVotesKernel 的 newly 分派＋
`tests/test_zg_gpu_fusion.cpp` CpuVoteCell 复刻件（Task 10 起）。
