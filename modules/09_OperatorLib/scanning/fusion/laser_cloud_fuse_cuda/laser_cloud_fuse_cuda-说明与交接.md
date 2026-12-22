> ⚠️ 本目录进度只写在这份文档：更新「现状/日志」须同批派生《开发进度.md》（头部滚动＋问题池），地图按结构变化定点刷——缺一即未完成；目标段与问题取舍由人定，AI 不自行发起更新（规范 §2.3）。

# laser_cloud_fuse_cuda · 激光点云融合（GPU）

## 1. 目标

- 功能：激光点云 GPU 体素融合（产线主用，常驻显存）——扫描实时融合＋收尾重融合共用，removePoints 服务编辑
- 方法/参数：fuseKernel 每点一线程＋atomicCAS/atomicAdd 饱和计数；voxelSize=0.5mm、初始 50M 槽、负载>70% 扩容 +10M
- 注意点：DeviceContext 指针 Clear()/析构后失效，下游每帧重取，勿跨帧持有

〔待人定稿〕——人确认前为 AI 代拟

## 2. 现状

- GPU 体素融合（产线主用、常驻显存）：达成｜主类 `LaserCloudFuseCuda`（laser_cloud_fuse_cuda.h）：fuseKernel 每点一线程，atomicCAS「占槽或查找」＋atomicAdd 统一饱和计数；LaserCloudFuseDeviceContext（d_keys/d_fusedXyz/d_fusedNormal）常驻显存跨帧持久，输入显存直连零 H2D 拷贝
- 扫描实时融合＋收尾重融合共用：达成｜在用：07 fivechain（FiveChainAdapter.fuse_、harness.voxelFuseOp_）＋globaloptim GlobalOptimObject（重融合）
- removePoints 服务编辑：达成｜removePoints 编辑账本（05 D4）＋ExecuteDeferred/Finish 滞后读；tests/test_laser_cloud_fuse_remove.cpp
- 方法参数 voxelSize=0.5mm、初始 50M 槽、负载>70% 扩容 +10M：达成｜代码实测：0.5mm/saturationThreshold=5/初始 50M 槽（2601021 裁定）＋每次固定 +10M Rehash（result 回带 rehash 耗时）；存量卡「2M 槽固定容量」口径已被取代（只报告）
- 性能/质量锚：达成｜~50M 点/秒、50K 点 <1ms；保留率 ≥0.5 Normal／0.1~0.5 Degraded／<0.1 Warning；表满/溢出点标 DELETE 不崩溃
- 约束（DeviceContext 指针 Clear()/析构后失效）：达成（已固化）｜下游每帧重取、勿跨帧持有已记陷阱与 AGENTS
- 独立验证：部分达成｜test_laser_cloud_fuse_cuda.cpp＋test_laser_cloud_fuse_remove.cpp 在，但本目录验证未独立挂账——随五链真机＋编辑账本链验证

## 3. 问题与方法

- 〔待定〕问题：本目录验证未独立开展（无独立挂账）｜方法：随五链真机验证＋编辑账本链验证｜提出 261102｜解决 —

## 4. 日志

- 261221｜`rehashGrow` 分配全检（二期步骤 1 做 Debug 全量 ctest 时发现本处风险，人工「现在修」）：**问题描述**——`rehashGrow` 的五处 `cudaMalloc` 均不查返回值：显存不足时空指针流入搬移内核＝崩溃；且扩容期间新旧两套表并存（峰值 80 B×容量），WDDM 下显存见底不是报错而是换页卡死（261213 真机 50M→70M 时 131 s）；**解决方案**——①余量预检：`cudaMemGetInfo` 空闲 < 需求（新容量×40 B）×1.25 即放弃扩容；②五处分配逐一检查，任一失败释放新块、保留旧表、置 `growExhausted_`（此后不再重试，`Clear/Reserve` 复位）并记一次 WARN；③`Finish` 在「已过扩容线却扩不了」时质量旗降为 Degraded；**行为**——扩不了时保留旧表继续融合，装不下的新体素按探测链上限丢弃（降级而非崩溃）；**测试结果**——新增 `GrowKeepsAllVoxelsAndRecordsEvents`（1024 槽、15 帧×200 体素：7 次扩容 1024→4608、3000 体素全保留、事件链吻合；此前扩容路径无自动化覆盖）；变异检查（让扩容恒失败）→ 用例变红、其余 9 条照过、进程不崩＝失败路径实证；Release 全量 ctest **140/140**（303 s）；Debug 全量 ctest **139/140**——唯一失败是与之无关的 `test_device_manager` 偶发卡死（见《开发进度.md》问题池〔08〕行，其后单独与经 ctest 各复跑 10 次全过）｜人工触发·AI 实施｜规范 §2.3
- 261102｜现状改目标达成对照制｜规范 §2.3
- 261102｜转四段新制：目标待人定稿；问题段自下一步+全局挂账迁入（均〔待定〕）｜规范 §2.3
- 261102｜现状段按存量参考卡颗粒度扩充（源：docs/存量档案/算子说明文档＋代码实测校准）｜—｜—
- 261102｜目标段升级：颗粒行＋量化锚（规范 §2.3 新规）｜人工触发·AI 代笔｜规范 §2.3
- 261102｜首次建立本说明（人工触发·AI 代笔，事实经代码实读核实）｜基线＝「现状」段｜—
