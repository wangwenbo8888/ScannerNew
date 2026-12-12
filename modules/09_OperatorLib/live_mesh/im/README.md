# im 库（实时构网）——拷贝档案

> 拷贝日期：261206。来源：`F:\JEAMMWARE261116\prodline_benchmark\ZG1206\operator_porting\realtime_meshing`
> （与 `prodline_benchmark\suanzi\ZG-realtime_meshing` 逐字节同源——261206 已核）。

## 冻结声明

**本目录源码一行不改**（保逐位对拍背书）。发现的任何问题登记到
`out\live_view\PROGRESS.md` §7，修法只允许在 view 侧的调用层做，不动这里。

## 拷贝核验（MD5，拷贝时逐文件比对源）

| 文件 | MD5 前 12 位 |
|---|---|
| include\im\im_api.h | D83ADC8995B4 |
| include\im\im_types.h | A4DF16D9E06B |
| src\im_core.cpp | FD8BC0660879 |
| src\im_core.h | 893E1C56BDA3 |
| src\im_impl.cpp | 366E048EAE9D |
| src\im_mc_tables.cpp | FE98CDA5A639 |

（placeholder.cpp 不拷——库构建不需要。）

## 验证背书（来自源工程 README，261204 收官）

真显卡实机对拍原厂 InstantMesh_vc140u 1.0.6.2：41 快照 3,058 三角＋215 点球面两遍逐位同；
3,800 随机差分场景 0 差；ctest 7/7、loadtest 13/13。

## 已知外观限制（登记不修）

原厂缺陷：每 cube 至多 3 个三角形（第 4/5 个静默丢）——显示上可能有小洞。属显示级瑕疵，
不修（修＝毁对拍背书）；登记于 PROGRESS。

## GPU 件拷贝核验（261207 二期 G0）

拷贝日期：261207 22:32。来源：`F:\JEAMMWARE261116\prodline_benchmark\ZG1206\operator_porting\realtime_meshing\realtime_meshing\src\gpu`
（上游 261207 14:06–19:14 新增的 GPU 净室重写，原厂 42 个显卡内核的 CUDA C++ 重写；说明见上游 `docs\GPU_README.md`）。
拷到 `src\gpu\`，**同样一行不改**（冻结声明同上）。**位置必须镜像上游**：`dev_smoke.cu` 有
`#include "../im_mc_tables.cpp"`，`im_gpu_host.cu` 有 `#include "../im_core.h"`，挪了位置编不了。
构建接法见 `..\..\CMakeLists.txt` 的「二期 G0」段。

| 文件 | 字节 | MD5 前 12 位 |
|---|---|---|
| blur_insert_keys.cu | 8,556 | 2E6DDF40FF6B |
| clear_offset_reorg.cu | 4,696 | EDDBDB396D1E |
| compact_count.cu | 2,937 | 7888C1E3DF6C |
| compact_utils.cu | 3,937 | 7204B1477BC1 |
| delete_cubes.cu | 3,540 | 43C21057BBAE |
| delete_invalid_ext.cu | 4,073 | 2BB8EA1B808D |
| delete_reorganize.cu | 4,007 | 5856E99C474A |
| dev_smoke.cu | 14,441 | BF5D7DDF2D1C |
| find_neighbors.cu | 9,342 | 1F8FD08990E3 |
| gpu_globals.cu | 408 | 0DFC3CCC0F5B |
| im_gpu_host.cu | 42,444 | 92EA8B5FC8E6 |
| im_gpu_kernels.h | 8,937 | 04D877DEF90E |
| im_gpu_types.h | 6,098 | AA7CE29252C1 |
| insert_frame_points.cu | 5,764 | A01230218DEE |
| insert_occupied.cu | 6,819 | B6F5E6E15BFC |
| insert_tri_cubes.cu | 4,192 | C8E531C6D873 |
| interp_sd.cu | 4,173 | F30BEC700EE4 |
| mc_shortv.cu | 6,603 | B6C00D282FB2 |
| reset_kernels.cu | 3,650 | 855B7CED95F3 |

19/19 与源逐文件 MD5 相同（17 个 .cu＋2 个 .h；上游 GPU_README 里写的"17 文件"没算两个头文件）。

### GPU 件依赖的共享文件（261207 与上游比对）

| 文件 | 结果 |
|---|---|
| src\im_mc_tables.cpp、src\im_core.cpp、src\im_impl.cpp、include\im\im_api.h、include\im\im_types.h | SAME（沙箱＝上游） |
| src\im_core.h | **沙箱为旧版** 893E1C56BDA3（261204）；上游现为 C66B7BF4D936（261207 17:28，只多两个诊断访问器 `RegionCt()`／`OccSlotCensus()`）。GPU 件用旧头文件编译通过（`im_gpu_host.cu` 不引用这两个新访问器），故**不换** |

### 本机构建与上游的对应（差异只在构建方式，源码零差异）

| 上游 `build_gpu_scratch\*.bat` | 本机 CMake（`view\CMakeLists.txt`「二期 G0」段） |
|---|---|
| CUDA 12.4 | 12.6（V12.6.85） |
| `-arch=sm_61`（GTX 1060） | `CUDA_ARCHITECTURES 75`（Quadro RTX 5000，算力 7.5） |
| `-rdc=true` | `CUDA_SEPARABLE_COMPILATION ON` |
| `--std=c++17` | 根清单 `CMAKE_CUDA_STANDARD 17` |
| `-cudart static` | `CUDA_RUNTIME_LIBRARY Static`（CMake 默认） |
| cl 默认 `/MT` | `MSVC_RUNTIME_LIBRARY MultiThreaded`（仅 `im_gpu_smoke`；`im_gpu` 库为 `/MD`，与它将来要链进的 zg_replay.exe 一致） |
| `dev_smoke.exe`（build_smoke.bat） | 目标 `im_gpu_smoke`（ctest 注册名同名） |
| 15 个核（build_e2e.bat 的公共部分） | 目标 `im_gpu`（STATIC，只装内核） |
| 宿主接线 im_gpu_host.cu | 上游没给头文件（`GpuMesh` 只定义在这个 .cu 里）→ 我方门面 `view\gpu_engine.cu` 用 `#include` 把它整体包进来编，编进 `zg_view_gpu` 库（261208 二期 G1，D17） |

### 本机验收（261207）

`im_gpu_smoke` 三趟 `ALL PASS`（五测：InsertTriCubes／MC case15／FindNeighbors／OccupiedRoundtrip／ExtendMerge），退出码 0；
`im_gpu.lib` 产出。证据：`out\live_view\evidence\261207\gpu\`。
**未在本机复跑**（探针源码与证据账本不在本机）：单帧对原厂 MATCH、520 随机场景、性能、空帧返回码——这些是上游在
GTX 1060 上的结果；本机 sm_75 上与原厂的数值一致性**未验证**。
**用法补记（261208 二期 G1 实测）**：上游 `GpuMesh::Initialize` **不上传** MC 查表常量（边表／三角表）——上游各个对拍
程序都是自己在跑之前传（`im_gpu_host.cu` 里 4 处同一段代码），上游 README 没写；不传则切不出任何三角。我方门面
（`view\gpu_engine.cu`）照同式在造发动机时传一次。二期接入与本机实数据验收见 `out\live_view\evidence\261208\g1\README.md`。
