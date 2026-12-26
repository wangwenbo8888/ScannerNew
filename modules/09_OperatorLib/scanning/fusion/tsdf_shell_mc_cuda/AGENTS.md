# tsdf_shell_mc_cuda AGENTS — 收工「TSDF 接 MC」算子（GPU）

> 先读：本目录 [`tsdf_shell_mc_cuda-说明与交接.md`](tsdf_shell_mc_cuda-说明与交接.md)；模块入口 [`../../../AGENTS.md`](../../../AGENTS.md)；契约 [`docs/规范与模板/算子规范.md`]；设计 [`docs/plans/2026-12-26-收工TSDF接MC出点云-design.md`] §5。

## 一行速记

`TsdfShellMcCuda`：全局优化之后的收工融合——带截断带的 TSDF（表机制与数据 TSDF 共用 `../tsdf_hash_common.cuh`）＋经典 Marching Cubes 出网格；网格顶点＝终版点云（07 `ShellMcReplayFuse` 逐帧喂、收工抽一次壳；`global_optim.finalSource=mc`，缺省）。

## 本目录禁令

- 符号约定不可改：w＝dot(点−格点, 朝相机方向) ⇒ 相机侧 w<0；MC 的「内侧」＝w<0＝相机侧，面法向朝相机侧（与数据 TSDF 同一口径）——改积分式必须同步 `mcKernel` 与用例
- 带截断带不可改回窄带：每个点沿视线在 ±τ（τ＝truncFactor×格长）内写 w、横向 ≤lateralFactor×格长——经典 MC 要求立方体八角全有值，窄带直接套会开洞
- MC 口径不可改：八角全有才切；角间观察方向门（点积 > `cornerRayGateDot`）；顶点在棱上线性插值、按棱键共享（相邻立方体的同一条棱＝同一个顶点，无裂缝）；每立方体三角数按查表不限；绕向＝面法向朝相机侧
- 顶点哈希的槽号就是顶点暂存号（`compactKernel` 最后统一压缩）——不要改成「等别的线程写完」的自旋等待
- 命中帧数只在对齐同面门的更新里计（同帧多点只计 1 帧）；权重每次写入 +1、不封顶——导出门用 `minWeight`／`minHitFrames`
- 表满保护按「累计在用＋本帧新建」判（数据 TSDF 只比本帧新建数、实际不生效——本算子不沿用那个做法）
- 查表在 `tsdf_mc_tables.h`（沙盒原样拷入，ZG 角位序）；设备侧用 `__constant__` 镜像（构造时 `cudaMemcpyToSymbol`）。`kCornerOff` 的 12 条棱必须与 `kMcEdgeCorners` 逐条是立方体棱——查表只依赖这个图结构
- 公共头改动＝契约指纹变＝全量重编；NVCC 不接受 .cu 字符串里的非 ASCII（中文只放注释）
- 核参数一律按值传（`TsdfShellParamsDev`／`McBufDev`，各约 200 B），不写 `const T&`：NVCC 对引用型核参数处理有坑——引用被当成指针传进来、指的不是设备地址，一解引用即非法读（261226 Compute Sanitizer 实测；报错表现为下游 `cudaStreamSynchronize` 失败、上下文被污染后连 `cudaMemGetInfo` 都拿到 0）
- 通用契约/指纹红线见模块 AGENTS
