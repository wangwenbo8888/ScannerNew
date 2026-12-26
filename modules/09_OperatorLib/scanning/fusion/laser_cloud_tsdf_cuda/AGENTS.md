# laser_cloud_tsdf_cuda AGENTS — 数据 TSDF（GPU）

> 先读：本目录 [`laser_cloud_tsdf_cuda-说明与交接.md`](laser_cloud_tsdf_cuda-说明与交接.md)；模块入口 [`../../../AGENTS.md`](../../../AGENTS.md)；契约 [`docs/规范与模板/算子规范.md`]；设计 [`docs/plans/2026-12-20-点云融合切换TSDF-二期-design.md`] §6。

## 一行速记

`LaserCloudTsdfCuda`：扫描中的数据 TSDF——与首点融合同帧喂入的另一张 GPU 表，出零交叉表面点快照（`pointcloud_fusion.liveCloud=tsdf` 时启用，缺省关）。

## 本目录禁令

- 符号约定不可改：w＝dot(点−角点, 朝相机方向) ⇒ 相机侧 w<0，朝外法线＝−∇w（261222 由用例 5 校正）——改积分式必须同步 `extractKernel` 与用例
- 并发口径：积分线程只碰 pinned 统计缓冲的 [0]（4 字节），提取 [1]／擦除 [2]／降档 [3]；换设备指针的操作（降档／擦除）与提取经 `Impl::mtx_` 互斥——不得整块清统计缓冲
- 降档是合并式（`mergeKernel` pass 0..3），不是「只留偶数角点」——贴格点层的平面在纯抽取下整面消失
- 公共头改动＝契约指纹变＝全量重编；NVCC 不接受 .cu 字符串里的非 ASCII（中文只放注释）
- 通用契约/指纹红线见模块 AGENTS
