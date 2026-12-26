# 收工「TSDF 接 MC」实施计划

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.
>
> **本仓纪律覆盖模板**（《`docs/规范与模板/AI工作纪律.md`》）：各任务末尾一律是**【停·等拍板】**——改代码 → 编译绿 → ctest 全量绿 → **停下等人工拍板** → 提交推送 → **停下汇报**。AI 不自行 `git commit/push`；不改 `build/bin/*/config/` 运行副本；目录《说明与交接》非人工明示不更新（Task 11 里新建算子的两件套是「落地登记」的一部分，随本计划一并报批）；**主程序（`LeadScannerK2.exe`）在跑、或 ctest 在跑时不得编译**。

**Goal:** 全局优化之后，用带截断带的 TSDF 融合优化后位姿的原料激光点，经经典 Marching Cubes 出网格；终版点云取 MC 顶点送后处理；Z6 的收工重放让位；数据 TSDF 不再出终版点云（选源接口保留并注明来龙去脉）。

**Architecture:** 09 新增 GPU 算子 `TsdfShellMcCuda`——表机制（开放寻址、键锁、墓碑、合并式降档）与数据 TSDF 共用一份设备代码，新增「带截断带积分核」与「经典 MC 核」。07 `GlobalOptimObject` 的收工重放里，数据 TSDF 重放消费者换成 `ShellMcReplayFuse`（同一个逐帧接口 `ILaserReplayFuse`），Z6 构网器与 CPU 后端在收工不再创建；终版点云选源增 `McVertices`，原 `TsdfReplay`／`Z6Vertices` 两个枚举值保留并注释来历。配置开关 `global_optim.finalSource = mc | legacy` 可回到旧行为。LiveMesh 显示链、扫描中的数据 TSDF、后处理链均不动。

**Tech Stack:** C++17、CUDA 运行时（原子操作、`__device__` 核）、OpenCV（`cv::cuda::GpuMat/Stream`）、nlohmann/json、gtest、CMake（VS 17 2022 / x64）、ctest。

**设计依据：** `docs/plans/2026-12-26-收工TSDF接MC出点云-design.md`（261226 人工「按推荐执行」，裁定见其 §10）。

**状态：** **已批准**（261226 人工选执行方式「本会话内逐任务做」）。执行方式：逐任务做，每个任务末尾【停·等拍板】——人工回「继续」才做下一个。各任务标题尾的〔已完成 日期〕是进度标记。

**行号基准：** 工作区（提交 `857e873`＋未提交的文档改动）。每个任务动手前先 `grep -n` 核对锚点行号——前面的任务会挪动后面文件里的行号，本计划给的是「改之前」的行号。

**计划里的代码是蓝本**：以编译和测试为准；实施中发现与计划不符的事实，先记进任务标题尾的〔实施补充〕，不改设计口径。

---

## 0. 开工前（只读，10 分钟）

1. 确认主程序没在跑：`Get-Process LeadScannerK2 -ErrorAction SilentlyContinue` 有输出 → 停。
2. 基线：Release 全量 ctest 应为 **144/144**（261226）。
3. 已查事实（写进汇报，不必再查）：
   - **09 的 CMake 全靠通配**（`modules/09_OperatorLib/CMakeLists.txt:8-45`）：`scanning/**/*.cpp`、`**/*.cu`、`**/*.h` 自动进库；`**/tests/test_*.cpp` 自动登记成同名 ctest 项（`:24-25`、`:196-227`）。新算子目录**不用改 CMake**。
   - **契约指纹**：09 目录下全部 `.h` 进指纹（新增公共头＝指纹变＝全量重编；exe 启动时校验指纹，不一致直接拒绝）。所以**公共头在 Task 2 一次写全，之后只改 `_impl.cu`／`_pimpl.h`／测试**——否则每改一次公共头就全量重编一次。
   - 09 测试的 CUDA 开关：`WITH_CUDA_TESTS`（0/1），测试文件用 `#if WITH_CUDA_TESTS` 包住（样板：`modules/09_OperatorLib/scanning/fusion/laser_cloud_tsdf_cuda/tests/test_laser_cloud_tsdf_cuda.cpp`）。
   - NVCC 规矩（数据 TSDF 的 AGENTS）：`.cu` 字符串里不能有非 ASCII（中文只放注释）。
   - 07 测试通配 `file(GLOB PM_TESTS CONFIGURE_DEPENDS tests/test_*.cpp)`：新增测试文件后若找不到目标，先 `cmake -S . -B build`。
   - 常用命令（仓库根；构建期间不要同时跑 ctest）：

     ```powershell
     cmake --build build --config Release --parallel 2                               # 全量
     ctest --test-dir build -C Release -R "test_tsdf_shell_mc_cuda|test_laser_cloud_tsdf_cuda" --output-on-failure
     ctest --test-dir build -C Release --output-on-failure --timeout 3600            # 全量，约 5 分钟
     cmake --build build --config Debug --parallel 2
     ```

   - 运行单个测试：`build\bin\Release\<测试名>.exe --gtest_filter=<套件>.<用例>`。
4. **约定（全任务通用）**
   - 格点是「节点」：下标 `(i,j,k)` 的位置＝`(i·格长, j·格长, k·格长)`（同数据 TSDF 与 Z6）。
   - 符号：相机侧 w＜0；「朝外」＝朝相机（与视线法线、数据 TSDF 的 −∇w 同向）。MC 绕向：面法向朝 w＜0 一侧。
   - 命中帧数：同一帧多点只计 1 帧，且只在对齐同面门的更新里计（数据 TSDF 把计数放在门外是已知偏差，新算子不沿用）。
   - 表满保护：按「累计在用数＋本帧新建数」判（数据 TSDF 核侧按本帧新建数判、实际不生效，是已知缺陷；新算子做对）。
   - MC 查表：拷贝沙盒 `sandbox/fullgpu_optimize/ops/scanning/fusion/tsdf_shell_fuse/tsdf_mc_tables.h`（Lorensen–Cline；来源注释写明取自 ZG DLL 逐字节提取版，与经典推导逐项一致）。角号与棱号的约定用该文件自带的 `kMcCornerOff`／`kMcEdgeCorners`。
5. **测试数据造法**（样板同数据 TSDF 单测）：相机在原点朝 +z 看，平面放 `z=300.3`；喂点用单位位姿，`feed()`＝`ExecuteDeferred`→`Finish`。带截断带的场里每个点写约 60～120 个节点，测试用小表 `slotCount = 1<<16` 起步。

---

## Task 1: 09 公共设备头 `tsdf_hash_common.cuh`（纯重构，行为零改动）

把数据 TSDF `_impl.cu` 里的键／散列／法向打包／降档合并核提成公共设备头，新算子与数据 TSDF 共用。**没有新测试**——验证手段是数据 TSDF 现有的 11 个用例在重构前后都绿。

**Files:**
- Create: `modules/09_OperatorLib/scanning/fusion/tsdf_hash_common.cuh`
- Modify: `modules/09_OperatorLib/scanning/fusion/laser_cloud_tsdf_cuda/laser_cloud_tsdf_cuda_impl.cu:9-51`（常量与设备函数）、`:244-284`（`mergeKernel`）
- Test（不改）: `modules/09_OperatorLib/scanning/fusion/laser_cloud_tsdf_cuda/tests/test_laser_cloud_tsdf_cuda.cpp`

**Step 1: 改前基线**——`cmake --build build --config Release --target test_laser_cloud_tsdf_cuda --parallel 2`，跑 `build\bin\Release\test_laser_cloud_tsdf_cuda.exe`，记下通过数（应为 11）。

**Step 2: 新建 `tsdf_hash_common.cuh`**——把 `_impl.cu:12-15、17、23-51` 原样搬入，`mergeKernel` 改成按参数结构体模板化：

```cuda
#pragma once
// tsdf_hash_common.cuh — GPU 体素哈希表的公共设备件（09 内部；不进公共契约）
// 被 laser_cloud_tsdf_cuda_impl.cu（数据 TSDF）与 tsdf_shell_mc_cuda_impl.cu（收工 TSDF＋MC）共同包含。
// 261226 自 laser_cloud_tsdf_cuda_impl.cu 原样提出（纯重构）。只被 .cu 包含，故可依赖 cuda_runtime.h。
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace calib {
namespace tsdfhash {

constexpr int64_t kBias = int64_t(1) << 19;          // 20 位有符号字段偏置（坐标 ±524,287 格）
constexpr unsigned long long kKeyMask = (1ull << 60) - 1;
constexpr unsigned long long kLock     = 1ull << 60; // 自旋锁位
constexpr unsigned long long kDead     = 1ull << 63; // 墓碑（擦除后保留占位，不破探测链）
constexpr int   kMaxProbe  = 4096;

// （packKey / unpackKey / hashKey / packNrm / unpackNrm / readKey 六个函数：原文照搬 _impl.cu:23-51）

/// 降档合并核（pass 0..3）……（原注释 _impl.cu:238-243 照搬）
/// ParamsDev 须有 keys/w/wt/nrm/hits/frame/capacity 字段（数据 TSDF 的 TsdfParamsDev 与收工 MC 的
/// TsdfShellParamsDev 都满足）。每个候选独立处理……
template <class ParamsDev>
__global__ void mergeKernel(ParamsDev p, unsigned long long* nk, float* nw, float* nwt,
                            unsigned int* nnm, unsigned short* nh, unsigned int* nf, int* count, int pass) {
    // 函数体＝原 _impl.cu:246-283 逐行照搬
}
} // namespace tsdfhash
} // namespace calib
```

**Step 3: 数据 TSDF `_impl.cu` 改用它**——删掉本地的那六个函数与五个常量、删掉本地 `mergeKernel`；在 `#include "laser_cloud_tsdf_cuda_pimpl.h"` 后加 `#include "../tsdf_hash_common.cuh"`，并在 `namespace calib { namespace {` 之后加一行 `using namespace tsdfhash;`。其余调用点一个字不改（`mergeKernel<<<...>>>(p, …)` 靠模板实参推导）。

**Step 4: 编译＋测试**——`cmake --build build --config Release --target test_laser_cloud_tsdf_cuda --parallel 2`，运行：11/11 通过，与 Step 1 相同。再跑 `test_fc_replay`（07，用数据 TSDF 的门控用例）：`ctest --test-dir build -C Release -R "test_fc_replay" --output-on-failure`，通过。

**【停·等拍板】** 提交说明：`refactor(09): 提出体素哈希公共设备头 tsdf_hash_common.cuh（数据 TSDF 行为零改动）`

---

## Task 2: 新算子公共头与参数（一次写全）

**Files:**
- Create: `modules/09_OperatorLib/scanning/fusion/tsdf_shell_mc_cuda/tsdf_shell_mc_cuda.h`
- Create: `modules/09_OperatorLib/scanning/fusion/tsdf_shell_mc_cuda/tsdf_shell_mc_cuda.cpp`（参数校验／JSON＋算子外壳转发）
- Create: `modules/09_OperatorLib/scanning/fusion/tsdf_shell_mc_cuda/tsdf_shell_mc_cuda_pimpl.h`
- Create: `modules/09_OperatorLib/scanning/fusion/tsdf_shell_mc_cuda/tsdf_shell_mc_cuda_impl.cu`（本任务只放构造／析构／`Clear`）
- Create: `modules/09_OperatorLib/scanning/fusion/tsdf_shell_mc_cuda/tsdf_mc_tables.h`（沙盒查表原样拷入）
- Create: `modules/09_OperatorLib/scanning/fusion/tsdf_shell_mc_cuda/tests/test_tsdf_shell_mc_cuda.cpp`
- Modify: `modules/09_OperatorLib/scanning/fusion/laser_cloud_tsdf_cuda.cpp`（无；仅参照其 `validate/toJson/fromJson` 写法）

**Step 1: 写失败测试**——新建测试文件（样板照数据 TSDF 单测的头 62 行：`#if WITH_CUDA_TESTS`、`smallParams`、`planePts`、`toGpu`、`feed`），本任务只放两个用例：

```cpp
// 2) 参数校验与 JSON 往返；缺省值＝人工裁定
TEST(TsdfShellMcCuda, ParamsValidateAndJson) {
    TsdfShellMcCudaParams p;
    EXPECT_EQ(p.minHitFrames, 2) << "人工裁定缺省 2";
    EXPECT_FLOAT_EQ(p.truncFactor, 2.0f);
    EXPECT_FLOAT_EQ(p.lateralFactor, 1.5f);
    EXPECT_FLOAT_EQ(p.cornerRayGateDot, -0.5f);
    auto q = TsdfShellMcCudaParams::fromJson(p.toJson());
    EXPECT_FLOAT_EQ(q.voxelSize, p.voxelSize);
    EXPECT_EQ(q.slotCount, p.slotCount);
    EXPECT_EQ(q.minHitFrames, p.minHitFrames);
    EXPECT_FLOAT_EQ(q.truncFactor, p.truncFactor);
    EXPECT_EQ(q.maxVertices, p.maxVertices);
    p.voxelSize = 0.f;                   EXPECT_THROW(p.validate(), std::invalid_argument);
    p = TsdfShellMcCudaParams{}; p.slotCount = 1000;                  // 非 2 的幂
    EXPECT_THROW(p.validate(), std::invalid_argument);
    p = TsdfShellMcCudaParams{}; p.truncFactor = 0.5f;   EXPECT_THROW(p.validate(), std::invalid_argument);
    p = TsdfShellMcCudaParams{}; p.minHitFrames = 0;    EXPECT_THROW(p.validate(), std::invalid_argument);
    p = TsdfShellMcCudaParams{}; p.maxVoxelSize = 0.1f; EXPECT_THROW(p.validate(), std::invalid_argument);
}
// 3) Finish 无在飞帧 → 失败；空输入 Deferred 失败
TEST(TsdfShellMcCuda, FinishWithoutPendingFails) {
    TsdfShellMcCuda op(smallParams());
    auto f = op.Finish();
    EXPECT_FALSE(f.success);
    EXPECT_FALSE(f.message.empty());
    cv::cuda::Stream s;
    cv::cuda::GpuMat empty;
    auto r = op.ExecuteDeferred(empty, cv::Matx33d::eye(), cv::Vec3d(0, 0, 0), s);
    EXPECT_FALSE(r.success);
}
```

测试辅助（文件内匿名命名空间；与数据 TSDF 单测同款，类型换成新算子）：

```cpp
TsdfShellMcCudaParams smallParams(float grid = 1.0f) {
    TsdfShellMcCudaParams p;
    p.voxelSize = grid;
    p.slotCount = 1u << 16;
    p.minHitFrames = 2;
    p.maxVertices = 1u << 20;
    p.maxTriangles = 1u << 20;
    return p;
}
TsdfShellMcCudaResult feed(TsdfShellMcCuda& op, const std::vector<cv::Point3f>& pts,
                           const cv::Matx33d& R = cv::Matx33d::eye(), const cv::Vec3d& t = cv::Vec3d(0, 0, 0)) {
    cv::cuda::Stream s;
    auto r = op.ExecuteDeferred(toGpu(pts), R, t, s);
    EXPECT_TRUE(r.success) << r.message;
    auto f = op.Finish();
    EXPECT_TRUE(f.success) << f.message;
    return f;
}
```

**Step 2: 确认编译失败**（头文件不存在）。

**Step 3: 写公共头**（一次写全，之后不再改）：

```cpp
#pragma once
// tsdf_shell_mc_cuda.h — 收工「TSDF 接 MC」算子（GPU）：带截断带的 TSDF 融合＋经典 Marching Cubes 抽壳
// 设计：docs/plans/2026-12-26-收工TSDF接MC出点云-design.md §5
//
// 用在收工重放（全局优化之后）：逐帧喂「设备系激光点＋优化后位姿」，全部帧喂完后一次 ExtractMesh。
// 表机制与数据 TSDF（laser_cloud_tsdf_cuda）共用（开放寻址、键锁、墓碑、合并式降档）；
// 积分是带截断带的：每个点沿视线在 ±τ（τ＝truncFactor×格长）范围内、横向 lateralFactor×格宽以内
// 的所有格点上写带符号距离（相机侧为负），加权平均——经典 MC 要求立方体八角全有值，窄带不行。
// 符号约定（不可改，同数据 TSDF）：w＝dot(点−格点, 朝相机方向) ⇒ 相机侧 w<0，朝外＝朝相机。
// 本算子不做图捕获；没有擦除接口（收工重放的删除靠原料点过滤，见 07 laser_edit_exclusion.h）。
#include <opencv2/core.hpp>
#include <nlohmann/json.hpp>
#include <memory>
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include "common/calib_types.h"
#include "common/result.h"
#include "common/scanner_api.h"
#include "common/version.h"

namespace calib {

struct TsdfShellMcCudaParams {
    float  voxelSize        = 0.5f;          // 初始格长 mm（07 传收工定档的格长）
    size_t slotCount        = 1ull << 26;    // 表容量（2 的幂）；26 B/槽
    float  truncFactor      = 2.0f;          // 截断距离 τ＝truncFactor×格长（沙盒／ZG 证据常数 2.0）
    float  lateralFactor    = 1.5f;          // 横向半窗＝lateralFactor×格长
    int    minHitFrames     = 2;             // 导出门：独立命中帧数（1..16）——人工裁定缺省 2
    float  minWeight        = 0.25f;         // 导出门：累计权重
    double regridLoad       = 0.60;          // 占用 > regridLoad×slotCount → 格长×2
    float  maxVoxelSize     = 1.0f;          // 降档上限
    float  cornerRayGateDot = -0.5f;         // MC 角间观察方向门（≈120°，沙盒／ZG 常数）
    size_t maxVertices      = 16000000;      // 输出缓冲上限
    size_t maxTriangles     = 24000000;

    void validate() const;
    nlohmann::json toJson() const;
    static TsdfShellMcCudaParams fromJson(const nlohmann::json& j);
};

struct TsdfShellMcCudaResult {
    bool success = false;
    std::string message;
    QualityFlag qualityFlag = QualityFlag::Normal;
    int inputCount = 0;
    int newSlotCount = 0;
    size_t slotCountInUse = 0;
    size_t capacity = 0;
    bool regridHappened = false;
    float voxelSizeAfter = 0.f;
    bool tableFull = false;
    double totalTimeMs = 0.0;
    TsdfShellMcCudaResult() = default;
    ~TsdfShellMcCudaResult() = default;
    TsdfShellMcCudaResult(TsdfShellMcCudaResult&&) = default;
    TsdfShellMcCudaResult& operator=(TsdfShellMcCudaResult&&) = default;
    TsdfShellMcCudaResult(const TsdfShellMcCudaResult&) = delete;
    TsdfShellMcCudaResult& operator=(const TsdfShellMcCudaResult&) = delete;
};

// ===== 算子规范 §4 状态模型 =====
// 状态类别: 自持久化
// 说明: 实例内部维护 TSDF 体素哈希累积器，跨 ExecuteDeferred/Finish 累积，Clear() 重置。
// 重置接口: Clear()
// 并发策略: 收工是单线程静止调用——ExecuteDeferred/Finish/ExtractMesh 限同一调用线程；内部互斥只防误用
// ==============================
class SCANNER_API TsdfShellMcCuda {
public:
    static constexpr const char* kLogTag = "02S-TsdfShellMcCuda";
    explicit TsdfShellMcCuda(const TsdfShellMcCudaParams& params = {});
    ~TsdfShellMcCuda();
    TsdfShellMcCuda(const TsdfShellMcCuda&) = delete;
    TsdfShellMcCuda& operator=(const TsdfShellMcCuda&) = delete;

    /// 带截断带积分一帧（只发射核＋异步 D2H 计数；不同步）：xyz＝1×n CV_32FC3 设备点（相机系）
    TsdfShellMcCudaResult ExecuteDeferred(const cv::cuda::GpuMat& xyz, const cv::Matx33d& R,
                                          const cv::Vec3d& T, cv::cuda::Stream& stream);
    /// 落地在飞帧：同步流、读计数、按需降档；无在飞帧 → success=false
    TsdfShellMcCudaResult Finish();
    /// 经典 Marching Cubes 抽壳并下载（阻塞到完成；幂等）。xyzInterleaved／nrmInterleaved＝3N 交错
    ///（顶点法线＝面片法向累加归一，朝相机）；triangles＝3M 顶点号。顶点数／三角数见 vertexCount()。
    ResultStatus extractMesh(std::vector<float>& xyzInterleaved, std::vector<float>* nrmInterleaved,
                             std::vector<uint32_t>& triangles, cv::cuda::Stream& stream);
    bool truncated() const noexcept;          // 最近一次 ExtractMesh 顶点或三角缓冲溢出（超出部分丢弃）
    size_t vertexCount() const noexcept;
    size_t triangleCount() const noexcept;

    void Clear() noexcept;
    void Destroy();
    size_t GetSlotCountInUse() const noexcept;
    size_t GetHashCapacity() const noexcept;
    float  GetVoxelSize() const noexcept;
    void   SetParams(const TsdfShellMcCudaParams& params);
    TsdfShellMcCudaParams GetParams() const;
private:
    struct Impl;
    std::unique_ptr<Impl> pImpl_;
};
OperatorInfo getTsdfShellMcCudaInfo();
} // namespace calib
```

**Step 4: 写 `.cpp`**（样板＝`laser_cloud_tsdf_cuda.cpp` 的三元组外壳与 `validate/toJson/fromJson`）：

```cpp
void TsdfShellMcCudaParams::validate() const {
    if (!(voxelSize > 0.f) || !(voxelSize <= 1000.f))
        throw std::invalid_argument("TsdfShellMcCudaParams: voxelSize must be in (0, 1000] mm");
    if (slotCount < 1024 || (slotCount & (slotCount - 1)) != 0)
        throw std::invalid_argument("TsdfShellMcCudaParams: slotCount must be a power of two >= 1024");
    if (!(truncFactor > 1.f && truncFactor <= 4.f))
        throw std::invalid_argument("TsdfShellMcCudaParams: truncFactor must be in (1, 4]");
    if (!(lateralFactor > 0.f && lateralFactor <= 4.f))
        throw std::invalid_argument("TsdfShellMcCudaParams: lateralFactor must be in (0, 4]");
    if (minHitFrames < 1 || minHitFrames > 16)
        throw std::invalid_argument("TsdfShellMcCudaParams: minHitFrames must be in [1, 16]");
    if (!(minWeight > 0.f))
        throw std::invalid_argument("TsdfShellMcCudaParams: minWeight must be > 0");
    if (!(regridLoad > 0.0 && regridLoad < 1.0))
        throw std::invalid_argument("TsdfShellMcCudaParams: regridLoad must be in (0, 1)");
    if (maxVoxelSize < voxelSize)
        throw std::invalid_argument("TsdfShellMcCudaParams: maxVoxelSize must be >= voxelSize");
    if (!(cornerRayGateDot > -1.f && cornerRayGateDot < 1.f))
        throw std::invalid_argument("TsdfShellMcCudaParams: cornerRayGateDot must be in (-1, 1)");
    if (maxVertices < 16 || maxTriangles < 16)
        throw std::invalid_argument("TsdfShellMcCudaParams: maxVertices/maxTriangles must be >= 16");
}
```

`toJson`／`fromJson` 逐字段（缺键取缺省）；非 `BUILD_CUDA` 构建时 `.cpp` 里外壳方法抛「CUDA 不可用」（同数据 TSDF 的 `#else` 分支写法）。

**Step 5: 拷入 MC 查表**——`Copy-Item sandbox\fullgpu_optimize\ops\scanning\fusion\tsdf_shell_fuse\tsdf_mc_tables.h modules\09_OperatorLib\scanning\fusion\tsdf_shell_mc_cuda\tsdf_mc_tables.h`，文件头加一行「261226 自沙盒原样拷入（表值来源见下）」。不改内容。

**Step 6: 写 `_pimpl.h` 与 `_impl.cu` 的骨架**（构造：显存预检、分配表与输出缓冲、`cudaMemcpyToSymbol` 拷 MC 表到设备常量、`Clear`；析构；`executeDeferred`／`finish`／`extractMesh` 本任务先返回失败「未实现」，Task 3／4 填实）。核参数结构：

```cpp
/// 核参数（按值传核；每帧由宿主现填）
struct TsdfShellParamsDev {
    const float* xyz = nullptr;            // 3n 相机系点
    int n = 0;
    double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    double t[3] = {0, 0, 0};
    unsigned long long* keys = nullptr;    // 位 0..59 格点键；bit60 锁；bit63 墓碑；0＝空槽
    float* w = nullptr;                    // 带符号距离 mm（夹到 ±τ）
    float* wt = nullptr;                   // 累计权重（每次写入 +1，不封顶）
    unsigned int* nrm = nullptr;           // 紧凑法向 3×10 bit（同面门与 MC 角门用）
    unsigned short* hits = nullptr;        // 独立命中帧数
    unsigned int* frame = nullptr;         // 最近命中帧号
    unsigned long long capacity = 0;
    float grid = 0.f, invGrid = 0.f;
    float trunc = 0.f;                     // τ（mm）
    float lateral = 0.f;                   // 横向半窗（mm）
    float minWeight = 0.25f;
    int minHits = 2;
    float cornerGate = -0.5f;
    unsigned int frameId = 0;
    int maxSlots = 0;                      // 容量×95%（累计在用＋本帧新建达此值不再新建）
    int inUseBase = 0;                     // 本帧开始时的累计在用数（宿主每帧 H2D）
    int* newSlots = nullptr;               // 统计：本帧新建数（原子累加，每帧清零）
};
```

显存预检口径同数据 TSDF（`_impl.cu:302-309`）：`needB = cap×26 + vCap×12 + maxVertices×24 + maxTriangles×12 + 64`，要求空闲 ≥ `needB×1.25`；`vCap`＝不小于 `2×maxVertices` 的最小 2 的幂。

**Step 7: 首次全量构建**（契约指纹变）——先报预计时长，再 `cmake --build build --config Release --parallel 2`；然后 `ctest --test-dir build -C Release -R "test_tsdf_shell_mc_cuda|test_laser_cloud_tsdf_cuda" --output-on-failure`。预期：新测试 2/2 通过；数据 TSDF 11/11。

**【停·等拍板】** 提交说明：`feat(09): 新算子 tsdf_shell_mc_cuda 公共头与参数（收工 TSDF 接 MC，Task 2）`

---

## Task 3: 带截断带积分

**Files:**
- Modify: `…/tsdf_shell_mc_cuda/tsdf_shell_mc_cuda_impl.cu`（积分核、`executeDeferred`、`finish`）
- Test: `…/tsdf_shell_mc_cuda/tests/test_tsdf_shell_mc_cuda.cpp`

**Step 1: 写失败测试**

```cpp
// 1) 带截断带积分：一格精度的整数格点平面上，每个点写到上下各两层格点——槽数 ≈ 点数×层数，远多于 8 角
TEST(TsdfShellMcCuda, IntegrateBandWritesMoreThanEightCorners) {
    TsdfShellMcCuda op(smallParams());
    const auto pts = planePts(1.0);                       // 13×13、间距 1、格长 1
    feed(op, pts);
    const size_t n = op.GetSlotCountInUse();
    EXPECT_GT(n, pts.size() * 8u) << "带截断带：每点写的格点数应多于 8";
    EXPECT_LT(n, pts.size() * 200u);
    feed(op, pts);
    EXPECT_EQ(op.GetSlotCountInUse(), n) << "同一批点第二遍：全部命中已有格点";
}
// 4) 位姿生效：同一片点平移 (100.5,0,0) 再喂 → 槽数明显增加
TEST(TsdfShellMcCuda, PoseMovesPoints) { /* 同数据 TSDF 用例 3，类型替换 */ }
```

**Step 2: 确认失败**（「未实现」）。

**Step 3: 写积分核**（`_impl.cu` 的匿名命名空间；`#include "../tsdf_hash_common.cuh"`，`using namespace tsdfhash;`）：

```cuda
constexpr int   kBlockSize = 256;
constexpr int   kStopPct   = 95;

/// 单个格点的读改写（键的锁位自旋）。已有格点：同面门 dot<0 拒绝；跨帧加权 w += (wVal−w)·α，
/// α＝1/(weight+1)（每次写入权重 1、不封顶——沙盒 tsdf_shell_fuse 的运行加权平均）；
/// 命中帧数在同面门之内计、同帧多点只计 1。新格点：占用达上限则放弃；否则 CAS 抢空槽初始化。
__device__ void updateSlotBand(TsdfShellParamsDev& p, unsigned long long key, float wVal,
                               float nx, float ny, float nz) {
    size_t pos = static_cast<size_t>(hashKey(key)) & (p.capacity - 1);
    for (int probe = 0; probe < kMaxProbe; ++probe) {
        const unsigned long long cur = readKey(p.keys, pos);
        if (cur != 0ull && (cur & kDead) == 0 && (cur & kKeyMask) == key) {
            const unsigned long long unlocked = cur & ~kLock;
            if (atomicCAS(&p.keys[pos], unlocked, unlocked | kLock) != unlocked) continue;
            float sx, sy, sz; unpackNrm(p.nrm[pos], sx, sy, sz);
            if (sx * nx + sy * ny + sz * nz >= 0.f) {
                const float wSum = p.wt[pos] + 1.f;
                const float alpha = 1.f / wSum;
                p.w[pos] += (wVal - p.w[pos]) * alpha;
                p.nrm[pos] = packNrm(sx + (nx - sx) * alpha, sy + (ny - sy) * alpha, sz + (nz - sz) * alpha);
                p.wt[pos] = wSum;
                if (p.frame[pos] != p.frameId) {
                    p.frame[pos] = p.frameId;
                    if (p.hits[pos] < 65535) ++p.hits[pos];
                }
            }
            __threadfence();
            atomicAnd(&p.keys[pos], ~kLock);
            return;
        }
        if (cur == 0ull) {
            // 表满保护按「累计在用＋本帧新建」判（数据 TSDF 只比本帧新建、实际不生效——本算子做对）
            if (p.inUseBase + atomicAdd(p.newSlots, 1) >= p.maxSlots) { atomicSub(p.newSlots, 1); return; }
            if (atomicCAS(&p.keys[pos], 0ull, key | kLock) == 0ull) {
                p.w[pos] = wVal; p.wt[pos] = 1.f; p.nrm[pos] = packNrm(nx, ny, nz);
                p.hits[pos] = 1; p.frame[pos] = p.frameId;
                __threadfence();
                atomicAnd(&p.keys[pos], ~kLock);
                return;
            }
            atomicSub(p.newSlots, 1);
            --probe;
            continue;
        }
        pos = (pos + 1) & (p.capacity - 1);
    }
}

/// 带截断带积分核：每点一线程。沿视线在半径 √(τ²+格²) 的球窗内、横向 ≤ lateral 的所有格点上写
/// w＝dot(点−格点, 朝相机) 夹到 ±τ（相机侧为负）。球窗比 τ 多留一格（沙盒「偏差 D-T2」：保 MC 角覆盖）。
__global__ void integrateBandKernel(TsdfShellParamsDev p) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.n) return;
    const double px = p.xyz[3 * i], py = p.xyz[3 * i + 1], pz = p.xyz[3 * i + 2];
    if (!(isfinite(px) && isfinite(py) && isfinite(pz))) return;
    const double wx = p.R[0] * px + p.R[1] * py + p.R[2] * pz + p.t[0];
    const double wy = p.R[3] * px + p.R[4] * py + p.R[5] * pz + p.t[1];
    const double wz = p.R[6] * px + p.R[7] * py + p.R[8] * pz + p.t[2];
    const double nx = p.t[0] - wx, ny = p.t[1] - wy, nz = p.t[2] - wz;     // 指向相机
    const double nl = sqrt(nx * nx + ny * ny + nz * nz);
    if (nl < 1e-12) return;
    const float fnx = static_cast<float>(nx / nl), fny = static_cast<float>(ny / nl), fnz = static_cast<float>(nz / nl);
    const double gx = wx * p.invGrid, gy = wy * p.invGrid, gz = wz * p.invGrid;
    const int cx = static_cast<int>(std::floor(gx)), cy = static_cast<int>(std::floor(gy)), cz = static_cast<int>(std::floor(gz));
    const int r = static_cast<int>(std::ceil(p.trunc * p.invGrid)) + 1;
    const double win2 = static_cast<double>(p.trunc) * p.trunc + static_cast<double>(p.grid) * p.grid;
    const double lat2Max = static_cast<double>(p.lateral) * p.lateral;
    for (int dz = -r; dz <= r; ++dz) {
        const double oz = (cz + dz) * p.grid - wz;
        for (int dy = -r; dy <= r; ++dy) {
            const double oy = (cy + dy) * p.grid - wy;
            for (int dx = -r; dx <= r; ++dx) {
                const double ox = (cx + dx) * p.grid - wx;
                const double d2 = ox * ox + oy * oy + oz * oz;
                if (d2 > win2) continue;                                   // 球窗
                const double along = ox * fnx + oy * fny + oz * fnz;       // (格点−点)·u
                if (d2 - along * along > lat2Max) continue;                // 只刷视线两旁一条
                float wVal = static_cast<float>(-along);                   // w＝dot(点−格点, u)
                if (wVal > p.trunc) wVal = p.trunc; else if (wVal < -p.trunc) wVal = -p.trunc;
                updateSlotBand(p, packKey(cx + dx, cy + dy, cz + dz), wVal, fnx, fny, fnz);
            }
        }
    }
}
```

**Step 4: 写宿主侧**（样板＝数据 TSDF `_impl.cu:353-410`）：
- `executeDeferred`：校验输入 → `fillParams` → `frameId_++` → 异步清 `d_stats_[0]`、异步把 `inUse_`（转 `int`）拷到 `d_stats_[1]`（`fillParams` 里 `p.inUseBase` 指向它）→ 发射积分核 → 异步 D2H `newSlots` → `pending_=true`。
- `finish`：同步流 → `inUse_ += newSlots` → 降档判定 `inUse_ > regridLoad×cap && grid < maxVoxelSize`（降档核本任务先用 Task 1 的 `tsdfhash::mergeKernel`，降档后 `grid×=2`、重算 `trunc/lateral`）→ `tableFull = inUse×100 ≥ cap×95` → 填结果。
- `d_stats_` 布局：`[0]` 本帧新建　`[1]` 本帧开始时累计在用　`[2][3]` 备用；pinned 镜像 `h_stats_`。

**Step 5: 编译＋测试**——`cmake --build build --config Release --target test_tsdf_shell_mc_cuda --parallel 2`；运行：新增 2 例通过，原 2 例仍过（4/4）。

**变异验证**（做完必做，各改一处、跑完改回）：①把 `if (d2 > win2) continue;` 改成恒不跳过 → 用例 1 的上界 `< 点数×200` 应失败；②把 `p.inUseBase +` 去掉 → Task 5 的表满用例会抓住（留到 Task 5 一起验）。

**【停·等拍板】** 提交说明：`feat(09): tsdf_shell_mc_cuda 带截断带积分核（Task 3）`

---

## Task 4: 经典 Marching Cubes 抽壳

**Files:**
- Modify: `…/tsdf_shell_mc_cuda/tsdf_shell_mc_cuda_impl.cu`（查找、MC 核、顶点哈希、法线、`extractMesh`）
- Modify: `…/tsdf_shell_mc_cuda/tsdf_shell_mc_cuda_pimpl.h`（MC 缓冲设备指针）
- Test: `…/tests/test_tsdf_shell_mc_cuda.cpp`

**Step 1: 写失败测试**

```cpp
// 5) 平面：喂 3 帧后出网格；顶点都落在 z≈300.3（±格长/10），法线≈−z（朝相机）
TEST(TsdfShellMcCuda, ExtractMeshPlanePositionAndNormal) {
    TsdfShellMcCuda op(smallParams(1.0f));
    for (int k = 0; k < 3; ++k) feed(op, planePts(0.5));
    std::vector<float> xyz, nrm; std::vector<uint32_t> tris;
    auto st = op.extractMesh(xyz, &nrm, tris, cv::cuda::Stream());
    ASSERT_TRUE(st.success) << st.message;
    ASSERT_GE(xyz.size() / 3, 100u);
    ASSERT_GE(tris.size() / 3, 100u);
    EXPECT_EQ(op.vertexCount(), xyz.size() / 3);
    EXPECT_EQ(op.triangleCount(), tris.size() / 3);
    for (size_t i = 0; i < xyz.size(); i += 3) {
        EXPECT_NEAR(xyz[i + 2], kPlaneZ, 0.1f) << "z=" << xyz[i + 2];
        EXPECT_LT(nrm[i + 2], -0.95f) << "法线朝相机（−z）";
        for (size_t k = 0; k < 3; ++k)
            EXPECT_LE(std::fabs(xyz[i + k]), 8.0f) << "不外推：顶点不超出数据范围";
    }
    for (uint32_t v : tris) EXPECT_LT(v, xyz.size() / 3);
}
// 6) minHitFrames：缺省 2——单帧不出顶点；两帧后出
TEST(TsdfShellMcCuda, MinHitFramesGatesSingleFrame) {
    TsdfShellMcCuda op(smallParams(1.0f));
    std::vector<float> xyz; std::vector<uint32_t> tris;
    feed(op, planePts(0.5));
    EXPECT_TRUE(op.extractMesh(xyz, nullptr, tris, cv::cuda::Stream()).success);
    EXPECT_TRUE(xyz.empty()) << "单帧：hits=1 < 2 不导出";
    feed(op, planePts(0.5));
    EXPECT_TRUE(op.extractMesh(xyz, nullptr, tris, cv::cuda::Stream()).success);
    EXPECT_FALSE(xyz.empty()) << "两帧后导出";
}
// 7) 帧序无关：左右两半先后的两种顺序 → 排序顶点集在 1e-2 内一致
TEST(TsdfShellMcCuda, FrameOrderIndependent) { /* 同数据 TSDF 用例 7 的写法：两半各喂 2 遍，比 sorted xyz */ }
// 8) 八角规则：一小片点 → 只切八角全有的立方体，顶点不越过数据带
TEST(TsdfShellMcCuda, EightCornerRuleNoPhantomFaces) {
    TsdfShellMcCuda op(smallParams(1.0f));
    std::vector<cv::Point3f> pts;                          // 3×3、间距 0.5
    for (double y = -1; y <= 1; y += 0.5) for (double x = -1; x <= 1; x += 0.5)
        pts.emplace_back(static_cast<float>(x), static_cast<float>(y), kPlaneZ);
    feed(op, pts); feed(op, pts);
    std::vector<float> xyz; std::vector<uint32_t> tris;
    ASSERT_TRUE(op.extractMesh(xyz, nullptr, tris, cv::cuda::Stream()).success);
    EXPECT_GT(tris.size() / 3, 0u);
    for (size_t i = 0; i < xyz.size(); i += 3) {
        EXPECT_LE(std::fabs(xyz[i]), 3.0f) << "x=" << xyz[i];
        EXPECT_LE(std::fabs(xyz[i + 1]), 3.0f) << "y=" << xyz[i + 1];
        EXPECT_NEAR(xyz[i + 2], kPlaneZ, 0.5f);
    }
}
// 9) 球壳水密：多姿态喂一个球面（半径 20、心 (0,0,100)、间距 0.5）→ 每条无向边恰被 2 个三角共享；
//    顶点半径误差 < 格长/2；法线朝外（背离球心＝朝各姿态的相机）
TEST(TsdfShellMcCuda, SphereShellWatertight) { /* 球面造数与水密判定见下方「测试数据」 */ }
```

「测试数据」——球面造数：`TsdfShellMcCudaParams p = smallParams(1.0f); p.minHitFrames = 1; p.slotCount = 1u << 22;`。姿态 14 个（方位角每 90°、俯仰角 −60°／0°／60°／再补两极），相机距球心 100、朝球心：`R = Ry(yaw)·Rx(pitch)`，`t = 球心 − R·(0,0,100)`。每个姿态取「外法线朝向相机（点积 > 0.2）」的点变到相机系 `q = Rᵀ(p − t)`，喂一遍。判定：三角的每条无向边出现次数全为 2；`|‖v−球心‖ − 20| < 0.5`；`dot(n, v−球心)/‖·‖ > 0.9`。

```cpp
// 10) 与 CPU 参照对拍：同一小平面（间距 0.5、喂 2 遍），CPU 按同公式重算（见测试文件内的参照实现）→
//     三角数相差 ≤1%，99% 的 GPU 顶点到最近 CPU 顶点距离 < 1e-2
TEST(TsdfShellMcCuda, MatchesCpuReferenceOnSmallPlane) { /* 参照实现见下方 */ }
```

CPU 参照（放测试文件匿名命名空间，约 120 行）：`std::map<std::array<int,3>, Node>` 存 `w/wt/n[3]/hits/frame`；`refSplat` 按 Task 3 的公式逐点写（视线 u＝−z，同面门、加权平均、命中计数的规则相同，法向不做 10 bit 量化）；`refMesh` 以每个格点为锚查八角（全有才切、角门 dot > −0.5）、按 `tsdfshell::kMcEdgeTable/kMcTriTable` 出三角、棱键去重。

**Step 2: 确认失败。**

**Step 3: 写设备代码**（`_impl.cu`）：

```cuda
__device__ __constant__ unsigned int dMcEdgeTable[256];
__device__ __constant__ int dMcTriTable[256][16];

/// 查格点 (x,y,z)：存在且非墓碑 → 取 w 与紧凑法向。读者不取锁（收工是静止的）
__device__ __forceinline__ bool lookupWN(const TsdfShellParamsDev& p, int x, int y, int z,
                                         float& w, unsigned int& nrm) {
    const unsigned long long key = packKey(x, y, z);
    size_t pos = static_cast<size_t>(hashKey(key)) & (p.capacity - 1);
    for (int probe = 0; probe < kMaxProbe; ++probe) {
        const unsigned long long cur = readKey(p.keys, pos);
        if (cur == 0ull) return false;
        if ((cur & kKeyMask) == key && !(cur & kDead)) { w = p.w[pos]; nrm = p.nrm[pos]; return true; }
        pos = (pos + 1) & (p.capacity - 1);
    }
    return false;
}
__device__ __forceinline__ unsigned long long mixEdgeKey(unsigned long long a, unsigned long long b) {
    return (a < b) ? (a * 0x9E3779B97F4A7C15ull ^ b) : (b * 0x9E3779B97F4A7C15ull ^ a);
}

/// MC 输出缓冲（设备指针＋上限）
struct McBufDev {
    unsigned long long* vkeys = nullptr;   // 顶点哈希：棱键 → 顶点号（vCap 槽，容量 ≥ 2×maxVertices）
    unsigned int* vidx = nullptr;          // 0xFFFFFFFF＝该键还没分到号
    size_t vCap = 0;
    float* verts = nullptr; float* vnrm = nullptr;
    unsigned int* tris = nullptr;
    size_t maxVertices = 0, maxTriangles = 0;
    int* cnt = nullptr;                    // [0] 顶点数 [1] 三角数 [2] 截断标志
};

/// 棱上顶点登记：同一棱键只登记一次（相邻立方体共享 → 无裂缝）。返回顶点号；缓冲满返回 0xFFFFFFFF
__device__ __forceinline__ unsigned int registerVertex(const McBufDev& m, unsigned long long ek,
                                                       float X, float Y, float Z) {
    size_t pos = static_cast<size_t>(hashKey(ek)) & (m.vCap - 1);
    for (int probe = 0; probe < kMaxProbe; ++probe) {
        const unsigned long long cur = readKey(m.vkeys, pos);
        if (cur == ek) {
            unsigned int v;
            while ((v = *reinterpret_cast<volatile unsigned int*>(&m.vidx[pos])) == 0xFFFFFFFFu) __threadfence();
            return v;
        }
        if (cur == 0ull) {
            const unsigned long long prev = atomicCAS(&m.vkeys[pos], 0ull, ek);
            if (prev == 0ull) {
                const unsigned int v = atomicAdd(&m.cnt[0], 1);
                if (v < m.maxVertices) { m.verts[3 * v] = X; m.verts[3 * v + 1] = Y; m.verts[3 * v + 2] = Z; }
                else atomicExch(&m.cnt[2], 1);
                __threadfence();
                atomicExch(&m.vidx[pos], v);
                return v;
            }
            if (prev == ek) {                                   // 另一线程刚抢到：等它写好顶点号
                unsigned int v;
                while ((v = *reinterpret_cast<volatile unsigned int*>(&m.vidx[pos])) == 0xFFFFFFFFu) __threadfence();
                return v;
            }
            continue;
        }
        pos = (pos + 1) & (m.vCap - 1);
    }
    return 0xFFFFFFFFu;
}

/// 棱上零交叉线性插值并登记顶点
__device__ __forceinline__ unsigned int vertexOnEdge(const TsdfShellParamsDev& p, const McBufDev& m,
                                                     const int cs[8][3], const float cw[8], int e) {
    const int c0 = tsdfshell::kMcEdgeCorners[e][0], c1 = tsdfshell::kMcEdgeCorners[e][1];
    const float a = cw[c0], b = cw[c1];
    float t = 0.5f;
    if (fabsf(b - a) > 1e-12f) t = (0.f - a) / (b - a);
    t = fminf(fmaxf(t, 0.f), 1.f);
    const float X = (cs[c0][0] + t * (cs[c1][0] - cs[c0][0])) * p.grid;
    const float Y = (cs[c0][1] + t * (cs[c1][1] - cs[c0][1])) * p.grid;
    const float Z = (cs[c0][2] + t * (cs[c1][2] - cs[c0][2])) * p.grid;
    const unsigned long long k0 = packKey(cs[c0][0], cs[c0][1], cs[c0][2]);
    const unsigned long long k1 = packKey(cs[c1][0], cs[c1][1], cs[c1][2]);
    return registerVertex(m, mixEdgeKey(k0, k1), X, Y, Z);
}

/// 经典 MC 核：每槽一线程。锚自身过门 → 查八角（全有才切；角间观察方向门）→ 查表出三角。
/// 不限每立方体三角数；绕向＝面法向朝相机侧（w<0 一侧），与视线法线口径一致。
__global__ void mcKernel(TsdfShellParamsDev p, McBufDev m) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.capacity) return;
    const unsigned long long cur = readKey(p.keys, i);
    if (cur == 0ull || (cur & kDead)) return;
    if (p.wt[i] < p.minWeight || p.hits[i] < p.minHits) return;
    int x, y, z; unpackKey(cur & kKeyMask, x, y, z);
    float fa, fb, fc; unpackNrm(p.nrm[i], fa, fb, fc);
    const float fl = sqrtf(fa * fa + fb * fb + fc * fc);
    if (fl > 1e-12f) { fa /= fl; fb /= fl; fc /= fl; } else { fa = fb = fc = 0.f; }
    int cs[8][3]; float cw[8]; bool inside[8];
    double io[3] = {0, 0, 0}, oo[3] = {0, 0, 0}; int ni = 0, no = 0;
    for (int c = 0; c < 8; ++c) {
        cs[c][0] = x + tsdfshell::kMcCornerOff[c][0];
        cs[c][1] = y + tsdfshell::kMcCornerOff[c][1];
        cs[c][2] = z + tsdfshell::kMcCornerOff[c][2];
        unsigned int nn = 0;
        if (!lookupWN(p, cs[c][0], cs[c][1], cs[c][2], cw[c], nn)) return;     // 八角全有才切
        if (c != 0 && fl > 1e-12f) {                                           // 角间观察方向门
            float na, nb, nc; unpackNrm(nn, na, nb, nc);
            const float nl = sqrtf(na * na + nb * nb + nc * nc);
            if (nl > 1e-12f && !((na * fa + nb * fb + nc * fc) / nl > p.cornerGate)) return;
        }
        inside[c] = cw[c] < 0.f;
        double* acc = inside[c] ? io : oo;
        (inside[c] ? ni : no) += 1;
        acc[0] += cs[c][0]; acc[1] += cs[c][1]; acc[2] += cs[c][2];
    }
    unsigned int ci = 0;
    for (int c = 0; c < 8; ++c) if (inside[c]) ci |= (1u << c);
    if (dMcEdgeTable[ci] == 0u || dMcEdgeTable[ci] == 0xFFu || dMcTriTable[ci][0] == 0xFF) return;
    const double dir[3] = {oo[0] / no - io[0] / ni, oo[1] / no - io[1] / ni, oo[2] / no - io[2] / ni};
    for (int k = 0; k + 2 < 16 && dMcTriTable[ci][k] != 0xFF; k += 3) {
        unsigned int v0 = vertexOnEdge(p, m, cs, cw, dMcTriTable[ci][k]);
        unsigned int v1 = vertexOnEdge(p, m, cs, cw, dMcTriTable[ci][k + 1]);
        unsigned int v2 = vertexOnEdge(p, m, cs, cw, dMcTriTable[ci][k + 2]);
        if (v0 == 0xFFFFFFFFu || v1 == 0xFFFFFFFFu || v2 == 0xFFFFFFFFu) continue;
        if (v0 == v1 || v1 == v2 || v0 == v2) continue;                        // 撞顶点＝退化
        if (v0 >= m.maxVertices || v1 >= m.maxVertices || v2 >= m.maxVertices) continue;
        const float ux = m.verts[3 * v1] - m.verts[3 * v0], uy = m.verts[3 * v1 + 1] - m.verts[3 * v0 + 1],
                    uz = m.verts[3 * v1 + 2] - m.verts[3 * v0 + 2];
        const float wx = m.verts[3 * v2] - m.verts[3 * v0], wy = m.verts[3 * v2 + 1] - m.verts[3 * v0 + 1],
                    wz = m.verts[3 * v2 + 2] - m.verts[3 * v0 + 2];
        const float nx = uy * wz - uz * wy, ny = uz * wx - ux * wz, nz = ux * wy - uy * wx;
        // 面法向朝相机侧（与 dir＝「w<0 侧 → w>0 侧」相反）：同向则交换
        if (nx * dir[0] + ny * dir[1] + nz * dir[2] > 0.f) { const unsigned int s = v1; v1 = v2; v2 = s; }
        const int idx = atomicAdd(&m.cnt[1], 1);
        if (idx < static_cast<int>(m.maxTriangles)) {
            m.tris[3 * idx] = v0; m.tris[3 * idx + 1] = v1; m.tris[3 * idx + 2] = v2;
        } else {
            atomicExch(&m.cnt[2], 1);
        }
    }
}
/// 面片法向累加到顶点（绕向已定，故法向朝相机）
__global__ void faceNormalKernel(const McBufDev& m) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m.maxTriangles || i >= static_cast<size_t>(m.cnt[1])) return;
    const unsigned int a = m.tris[3 * i], b = m.tris[3 * i + 1], c = m.tris[3 * i + 2];
    const float ux = m.verts[3 * b] - m.verts[3 * a], uy = m.verts[3 * b + 1] - m.verts[3 * a + 1],
                uz = m.verts[3 * b + 2] - m.verts[3 * a + 2];
    const float wx = m.verts[3 * c] - m.verts[3 * a], wy = m.verts[3 * c + 1] - m.verts[3 * a + 1],
                wz = m.verts[3 * c + 2] - m.verts[3 * a + 2];
    const float nx = uy * wz - uz * wy, ny = uz * wx - ux * wz, nz = ux * wy - uy * wx;
    for (unsigned int v : {a, b, c}) {
        atomicAdd(&m.vnrm[3 * v], nx); atomicAdd(&m.vnrm[3 * v + 1], ny); atomicAdd(&m.vnrm[3 * v + 2], nz);
    }
}
__global__ void normalizeNormalKernel(const McBufDev& m) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m.maxVertices || i >= static_cast<size_t>(m.cnt[0])) return;
    const float l = sqrtf(m.vnrm[3 * i] * m.vnrm[3 * i] + m.vnrm[3 * i + 1] * m.vnrm[3 * i + 1]
                        + m.vnrm[3 * i + 2] * m.vnrm[3 * i + 2]);
    if (l > 1e-20f) { m.vnrm[3 * i] /= l; m.vnrm[3 * i + 1] /= l; m.vnrm[3 * i + 2] /= l; }
}
```

**Step 4: 写 `extractMesh`**（持 `mtx_`；同一条流上）：清 `vkeys`、`vidx` 置 `0xFFFFFFFF`、`vnrm` 清零、`cnt` 清零 → `mcKernel<<<(cap+255)/256,256>>>` → `faceNormalKernel<<<(maxTriangles+255)/256,256>>>` → `normalizeNormalKernel<<<(maxVertices+255)/256,256>>>` → D2H `cnt` 并同步 → 按数下载 `verts`（3N）、`vnrm`（可空）、`tris`（3M）→ 更新 `vertexCount_/triangleCount_/truncated_`。任一 CUDA 调用失败 → `ResultStatus` 失败并带 `cudaGetErrorString`。

**Step 5: 编译＋测试**——新用例 6 个全过（文件内累计 10/10）。

**变异验证**：①去掉「八角全有才切」的 `return`（缺席角按 +1e6 外推）→ 用例 8 应失败；②绕向判断改成 `< 0` → 用例 5 的法线符号、用例 9 的朝外判定应失败；③`registerVertex` 里不去重（每次新分配）→ 用例 9 水密判定应失败。

**【停·等拍板】** 提交说明：`feat(09): tsdf_shell_mc_cuda 经典 Marching Cubes 抽壳核（Task 4）`

---

## Task 5: 降档、表满、缓冲溢出

**Files:** 同 Task 3／4（`_impl.cu` 的 `finish`／`regrid_`；`extractMesh` 的溢出口径）；测试文件。

**Step 1: 写失败测试**

```cpp
// 11) 自适应降档：占用超 regridLoad → 格长×2，降档后仍出同一平面
TEST(TsdfShellMcCuda, AdaptiveRegridDoublesGrid) {
    TsdfShellMcCudaParams p = smallParams(1.0f); p.slotCount = 1u << 12; p.maxVoxelSize = 4.0f;
    TsdfShellMcCuda op(p);
    auto f = feed(op, bigPlanePts());                       // 40×40、间距 1（同数据 TSDF 单测的 bigPlanePts）
    EXPECT_TRUE(f.regridHappened);
    EXPECT_FLOAT_EQ(op.GetVoxelSize(), 2.0f);
    for (int k = 0; k < 2; ++k) feed(op, bigPlanePts());
    std::vector<float> xyz; std::vector<uint32_t> tris;
    ASSERT_TRUE(op.extractMesh(xyz, nullptr, tris, cv::cuda::Stream()).success);
    ASSERT_FALSE(xyz.empty());
    for (size_t i = 0; i < xyz.size(); i += 3) EXPECT_NEAR(xyz[i + 2], kPlaneZ, 0.5f);
}
// 12) 表满：关闭降档、小表喂大平面 → tableFull；在用数不超容量；不崩
TEST(TsdfShellMcCuda, TableFullStopsByCumulativeInUse) {
    TsdfShellMcCudaParams p = smallParams(1.0f); p.slotCount = 1u << 10; p.maxVoxelSize = 1.0f;
    TsdfShellMcCuda op(p);
    auto f = feed(op, bigPlanePts());
    EXPECT_TRUE(f.tableFull);
    EXPECT_LE(op.GetSlotCountInUse(), p.slotCount * 95u / 100u + 1u);
}
// 13) 输出缓冲溢出：maxVertices 很小 → truncated=true，仍成功返回部分结果
TEST(TsdfShellMcCuda, TruncatedFlagWhenBuffersOverflow) {
    TsdfShellMcCudaParams p = smallParams(1.0f); p.maxVertices = 16; p.maxTriangles = 16;
    TsdfShellMcCuda op(p);
    for (int k = 0; k < 3; ++k) feed(op, planePts(0.5));
    std::vector<float> xyz; std::vector<uint32_t> tris;
    ASSERT_TRUE(op.extractMesh(xyz, nullptr, tris, cv::cuda::Stream()).success);
    EXPECT_TRUE(op.truncated());
    EXPECT_LE(xyz.size() / 3, 16u);
    EXPECT_LE(tris.size() / 3, 16u);
}
```

**Step 2: 确认失败**（Task 3 的 `finish` 若已接降档，用例 11 可能已过——以实际为准）。

**Step 3: 填实**——`regrid_`：分配新表六数组 → 四遍 `tsdfhash::mergeKernel<<<(cap+255)/256,256,0,s>>>(p, nk, nw, nwt, nnm, nh, nf, count, pass)` → 读回计数（≤0 或读回失败 → 释放新表、保留旧表、返回 false）→ 换指针、`grid_×=2`、`inUse_＝读回数`、重算 `trunc_/lateral_`。显存预检口径同数据 TSDF（新旧两套表并存、再留 25%）。

**Step 4: 编译＋测试**——全文件 13/13。

**变异验证**：去掉 `updateSlotBand` 里的 `p.inUseBase +` → 用例 12 的「在用数不超容量」应失败。

**【停·等拍板】** 提交说明：`feat(09): tsdf_shell_mc_cuda 降档／表满／缓冲溢出（Task 5）`

---

## Task 6: 07 纯逻辑——终版点云选源与收工定档系数

**Files:**
- Modify: `modules/07_PipelineManager/pipelines/pointcloud_final_source.h:72-135`
- Modify: `modules/07_PipelineManager/pipelines/globaloptim/tsdf_grid_budget.h:34-38、147-167`
- Create: `modules/07_PipelineManager/tests/test_final_cloud_source.cpp`（自动登记为 `test_final_cloud_source`）
- Modify: `modules/07_PipelineManager/tests/test_tsdf_grid_budget.cpp`（若不存在该文件则新建：合成一片点的 `TsdfCountFrame`）

**Step 1: 写失败测试**（`test_final_cloud_source.cpp`）

```cpp
// 设计 docs/plans/2026-12-26-收工TSDF接MC出点云-design.md §6.3
using namespace Scanner::pipeline;
static std::vector<double> cams() { return {0.0, 0.0, 0.0}; }

TEST(FinalCloudSource, McVerticesChosenWhenMeshWellFormed) {
    std::vector<float> v = {0, 0, 300, 1, 0, 300, 0, 1, 300};
    auto c = chooseFinalCloud(true, v, cams(), FinalCloudSource::McVertices, {}, {}, {});
    EXPECT_EQ(c.source, FinalCloudSource::McVertices);
    EXPECT_EQ(c.xyz.size(), 9u);
    EXPECT_EQ(c.nrm.size(), 9u);                         // 视线法线
    EXPECT_STREQ(finalCloudSourceName(c.source), "MC 顶点");
}
TEST(FinalCloudSource, FallsToNoneWhenMcEmpty) {
    auto c = chooseFinalCloud(true, {}, cams(), FinalCloudSource::McVertices, {}, {}, {});
    EXPECT_EQ(c.source, FinalCloudSource::None);
    EXPECT_NE(c.reason.find("MC"), std::string::npos);
}
TEST(FinalCloudSource, LegacySourcesStillReachable) {    // 旧枚举值保留：legacy 模式与旧用例仍可用
    std::vector<float> v = {0, 0, 300, 1, 0, 300, 0, 1, 300};
    EXPECT_EQ(chooseFinalCloud(true, v, cams(), FinalCloudSource::TsdfReplay, {}, {}, {}).source,
              FinalCloudSource::TsdfReplay);
    EXPECT_EQ(chooseFinalCloud(false, {}, {}, FinalCloudSource::McVertices, v, {0, 1, 2}, cams()).source,
              FinalCloudSource::Z6Vertices);
}
```

（定档）`test_tsdf_grid_budget.cpp` 增：同一批帧 `bandFactor=1.0` 选倍数 1、`bandFactor=2.5` 选倍数 2；`bandFactor<=0` 视同 1。

**Step 2: 确认失败。**

**Step 3: 改 `pointcloud_final_source.h`**

```cpp
/// 终版点云来源（GlobalOptimOutput.finalCloudSource）
enum class FinalCloudSource : uint8_t {
    None = 0,         // 未替换：02 保留仓库里的会话层快照，质量 Degraded
    TsdfReplay = 1,   // 〔保留值，不再产生〕261220 一期／261226 三期全切：收工重放里数据 TSDF 重放表的
                      // 零交叉表面点。261226 人工裁定「最后生成的抽壳用 TSDF＋MC，数据 TSDF 不再出
                      // 终版点云」后停用；保留只为旧日志、旧产物与旧用例可读。legacy 回退模式下仍会产生
    Z6Vertices = 2,   // 〔保留值，mc 模式下恒不命中〕261212 起 Z6 收工构网的顶点（原回退第 2 级）。
                      // 261226 人工裁定「Z6 收工重放让位」——收工不再构 Z6，入参恒空；级别保留
    McVertices = 3,   // 261226：收工「TSDF 接 MC」——带截断带 TSDF 经经典 Marching Cubes 出的网格顶点
};
```

`finalCloudSourceName` 增 `case McVertices: return "MC 顶点";`。`z6MeshWellFormed` 改名 `meshWellFormed`（保留 `z6MeshWellFormed` 的内联别名，旧调用点不动）。`chooseFinalCloud` 增第 4 个参数 `FinalCloudSource primarySource`（放在 `tsdfCamCenters` 之后），第 1 级的来源与日志文案跟着它走；文件头注释补一段「来龙去脉」（引设计 §6.3）。

**Step 4: 改 `tsdf_grid_budget.h`**——`TsdfGridBudgetConfig` 增 `double bandFactor = 1.0;  // 261226 收工 TSDF＋MC：槽数估算＝8 角口径 × 带内体素系数（07 传 2.5）`；`chooseTsdfGrid` 里 `c.slots = countTsdfSlots(frames, c.gridMm, budget)` 后加 `c.overBudget = static_cast<double>(c.slots) * std::max(1.0, cfg.bandFactor) > budget;`，`abortAbove` 相应放宽为 `budget / bandFactor`（计数在越过它时即停）。头注释补「为什么」。

**Step 5: 编译＋测试**——`cmake --build build --config Release --parallel 2`（07 改了头，依赖方重编）；`ctest -R "test_final_cloud_source|test_tsdf_grid_budget"` 通过；此时 `test_globaloptim` 里按旧签名调用 `chooseFinalCloud` 的地方会编不过——**本任务先把它们改成传 `FinalCloudSource::TsdfReplay`（行为不变）**，保持 46/46。

**【停·等拍板】** 提交说明：`feat(07): 终版点云选源增 McVertices（旧值保留并注明来历）＋收工定档带内体系数（Task 6）`

---

## Task 7: 07 接线——重放消费者换人、Z6 让位、回退开关

**Files:**
- Modify: `modules/07_PipelineManager/pipelines/globaloptim/GlobalOptimObject.h:55-63`（接口）、`:113-130`（Config）
- Modify: `modules/07_PipelineManager/pipelines/globaloptim/GlobalOptimObject.cpp:84-144`（适配器）、`:1154-1312`（定档、建表、建 Z6）、`:1344-1378`（喂帧）、`:1416-1545`（出网格、选源）
- Modify: `modules/07_PipelineManager/pipelines/scan/ScanPipeline.h/.cpp:232-266`（配置读取与访问器）
- Modify: `modules/02_Scanning/ScanWorkflow.cpp:496-509`（参数装配）
- Test: `modules/07_PipelineManager/tests/test_globaloptim.cpp`（46 例改口径＋新增）

**Step 1: 写失败测试**（`test_globaloptim.cpp` 新增 3 例；用现有注入缝 `attachTestLaserFuseFactory`）

```cpp
// 设计 docs/plans/2026-12-26-收工TSDF接MC出点云-design.md §6.3／§6.5／§6.7
TEST(GlobalOptim, McModeSelectsMcVerticesAndSkipsZ6) {
    // 注入假重放：extract 给 3 个点；extractMesh 给 3 顶点 1 三角。mc 模式（缺省）跑完：
    // finalCloudSource==McVertices；laserXyzFinal 3 点；out.zgOrigVertsOcv 为假网格的顶点（显示通道）；
    // 不产生 Z6（输出里 zgOrigFedFrames 相关字段为 0 / 日志无「Z6 GPU 全量帧终局构网已启用」）
}
TEST(GlobalOptim, McModeFallsBackToSnapshotWhenMeshEmpty) {
    // 假重放 extract 为空 → finalCloudSource==None、quality==Degraded；不替换
}
TEST(GlobalOptim, LegacySwitchRestoresOldBehavior) {
    // cfg.finalSourceLegacy=true：finalCloudSource==TsdfReplay（假重放给点时）——旧行为可达
}
```

原有 46 例逐个过：断言 `FinalCloudSource::TsdfReplay` 的 7 处、`Z6Vertices` 的 1 处、`zgOrigVertsOcv` 的 3 处——在 mc 缺省下按新口径改（假重放没实现 `extractMesh` 时显示通道为空是**预期**）；确需旧行为的用例显式设 `cfg.finalSourceLegacy = true`。

**Step 2: 确认失败。**

**Step 3: 接口与配置**（`GlobalOptimObject.h`）

```cpp
struct ILaserReplayFuse {
    virtual ~ILaserReplayFuse() = default;
    virtual bool fuse(const std::vector<float>& xyz, const double R[9], const double T[3]) = 0;
    virtual bool extract(std::vector<float>& xyzInterleaved) = 0;   // 终版点云（mc 模式＝MC 顶点）
    /// 261226 收工「TSDF 接 MC」：重放结束取网格（显示与落盘用）。缺省不支持（假重放与旧实现返回 false）
    virtual bool extractMesh(std::vector<float>& vertsInterleaved, std::vector<uint32_t>& tris) { return false; }
};
```

Config 增（放在 `tsdfMaxSurfacePoints` 之后，注释引设计）：

```cpp
// ── 261226 收工「TSDF 接 MC」（设计 §6／§7；02 自 config 注入）──
bool   finalSourceLegacy = false;        // true＝回到本设计之前的行为（Z6 收工重放＋数据 TSDF 重放出终版点云）——回退开关，保留一个版本期
bool   shellMcEnabled = true;
float  shellMcTruncFactor = 2.0f, shellMcLateralFactor = 1.5f;
int    shellMcMinHitFrames = 2;
float  shellMcMinWeight = 0.25f, shellMcRegridLoad = 0.6f, shellMcCornerRayGateDot = -0.5f;
double tsdfBandFactor = 2.5;             // 收工定档槽数估算：带内体素数／8 角数（推算值；真机实测后修正）
std::string shellMcOutPath = "artifacts/tsdf_mc_mesh.ply";
```

**Step 4: 适配器**（`GlobalOptimObject.cpp`，紧挨 `TsdfReplayFuse`；`TsdfReplayFuse` 原样保留、注释加一句「legacy 模式使用」）

```cpp
// 261226 收工「TSDF 接 MC」：带截断带 TSDF＋经典 MC 的重放适配器（同一逐帧接口）。
// extract＝MC 顶点（终版点云）；extractMesh＝网格（显示与落盘）。
class ShellMcReplayFuse final : public ILaserReplayFuse {
public:
    explicit ShellMcReplayFuse(const calib::TsdfShellMcCudaParams& p) : table_(p) {}
    bool fuse(const std::vector<float>& xyz, const double R[9], const double T[3]) override {
        // 与 TsdfReplayFuse::fuse 同构：host 视图 → upload → ExecuteDeferred → Finish；失败告警一次
    }
    bool extract(std::vector<float>& xyzInterleaved) override {
        std::vector<float> v; std::vector<uint32_t> t;
        return extractMesh(v, t) ? (xyzInterleaved = std::move(v), true) : false;
    }
    bool extractMesh(std::vector<float>& verts, std::vector<uint32_t>& tris) override {
        verts.clear(); tris.clear();
        try {
            const auto st = table_.extractMesh(verts, nullptr, tris, cv::cuda::Stream::Null());
            return st.success && !verts.empty() && !tris.empty();
        } catch (...) { verts.clear(); tris.clear(); return false; }
    }
    size_t slotsInUse() const noexcept override { return table_.GetSlotCountInUse(); }
private:
    calib::TsdfShellMcCuda table_;
};
```

**Step 5: 编排**（`GlobalOptimObject.cpp::run()`）
1. 定档：`TsdfGridBudgetConfig` 填 `bandFactor = cfg_.tsdfBandFactor`（mc 模式）；legacy 模式不填。
2. 建表（`:1276-1312`）：mc 模式按定档估计算 `slotCount`（口径同现在：不小于 1.25×估算的最小 2 的幂，夹在 [2^20, 2^26]，再过显存预算），`TsdfShellMcCudaParams`：`voxelSize = gridUse`、`maxVoxelSize = gridUse`（收工不降档——同现在重放表关降档的口径）、`minHitFrames = cfg_.shellMcMinHitFrames` 等；`replayLaser_ = std::make_unique<ShellMcReplayFuse>(params)`。构造失败 → 告警并记 `replayLaser_` 为空（走回退链）。
3. Z6 让位：`gpuFinalMesh`（`:1220-1239`）与 CPU 后端 `zgOrigEng` 的创建整体包进 `if (cfg_.finalSourceLegacy)`。喂帧处（`:1368-1414`）已有空指针守卫，不必改。
4. 重放结束（`:1504-1545`）：

```cpp
std::vector<float> tsdfReplayXyz;
const FinalCloudSource primary = cfg_.finalSourceLegacy ? FinalCloudSource::TsdfReplay : FinalCloudSource::McVertices;
if (replayLaser_) {
    if (cb) cb(85, "终局激光提取");
    if (!replayLaser_->extract(tsdfReplayXyz)) { /* 原告警 */ tsdfReplayXyz.clear(); }
    if (!cfg_.finalSourceLegacy) {
        if (cb) cb(88, "TSDF＋MC 抽壳");
        std::vector<float> gv; std::vector<uint32_t> gt;
        if (replayLaser_->extractMesh(gv, gt)) {
            tsdfFinalVerts = gv; tsdfFinalTris = gt;
            if (cfg_.zgOrigFusionEnabled) {          // 落盘（含义已改为「收工落盘 MC 网格」）＋显示通道
                const size_t nv = gv.size() / 3, nt = gt.size() / 3;
                const bool wrOk = writeZgMeshBinaryPly(cfg_.shellMcOutPath, gv.data(), nv, gt.data(), nt, false);
                out_.zgOrigMeshGenerated = wrOk; out_.zgOrigMeshPath = cfg_.shellMcOutPath;
                out_.zgOrigMeshVerts = nv; out_.zgOrigMeshTris = nt;
                out_.zgOrigVertsOcv = std::move(gv); out_.zgOrigTrisOcv = std::move(gt);
                JMW_LOG_INFO("07-GlobalOptim",
                    "[GlobalOptim] 收工 TSDF＋MC: 格长={:.3g}mm 顶点={} 三角={} 落盘{}({})",
                    gridUse, nv, nt, wrOk ? "成功" : "失败", cfg_.shellMcOutPath);
            }
        } else {
            JMW_LOG_WARN("07-GlobalOptim", "[GlobalOptim] 收工 TSDF＋MC 抽壳失败或为空");
        }
        if (auto* mc = dynamic_cast<const ShellMcReplayFuse*>(replayLaser_.get()))
            JMW_LOG_INFO("07-GlobalOptim", "[GlobalOptim] 收工 TSDF＋MC: 重放帧={} 在用槽={} 格长={:.3g}mm",
                         zgOrigFedFrames /*mc 模式下改记重放成功帧数*/, mc->slotsInUse(), gridUse);
    }
}
FinalCloudChoice pick = chooseFinalCloud(replayLaser_ && laserFuseFails == 0, std::move(tsdfReplayXyz),
                                         tsdfReplayCamCenters, primary, tsdfFinalVerts, tsdfFinalTris, tsdfCamCenters);
```

`switch (pick.source)` 增 `case McVertices` 的日志分支（「终版点云来源=MC 顶点: 点=… 格长=…」）。显示通道 `out_.zgOrigVertsOcv` 的字段注释改为「收工网格（261226 起来源＝MC；字段名沿用）」。

**Step 6: 配置读取**（`ScanPipeline.cpp`，紧挨 `zg_orig_fusion` 读取段；`global_optim` 节已存在则并入）

```cpp
shellMcEnabled_ = true; shellMcTruncFactor_ = 2.0f; shellMcLateralFactor_ = 1.5f; shellMcMinHitFrames_ = 2;
shellMcMinWeight_ = 0.25f; shellMcRegridLoad_ = 0.6f; shellMcCornerRayGateDot_ = -0.5f;
finalSourceLegacy_ = false; tsdfBandFactor_ = 2.5; shellMcOutPath_ = "artifacts/tsdf_mc_mesh.ply";
if (fcOpsLoaded_ && fcOpsJson_.contains("tsdf_shell_mc") && fcOpsJson_.at("tsdf_shell_mc").is_object()) {
    const auto& sj = fcOpsJson_.at("tsdf_shell_mc");
    shellMcEnabled_ = sj.value("enabled", true);
    shellMcTruncFactor_ = sj.value("truncFactor", 2.0f);
    shellMcLateralFactor_ = sj.value("lateralFactor", 1.5f);
    shellMcMinHitFrames_ = sj.value("minHitFrames", 2);
    shellMcMinWeight_ = sj.value("minWeight", 0.25f);
    shellMcRegridLoad_ = sj.value("regridLoad", 0.6);
    shellMcCornerRayGateDot_ = sj.value("cornerRayGateDot", -0.5f);
    shellMcOutPath_ = sj.value("outPath", shellMcOutPath_);
}
if (fcOpsLoaded_ && fcOpsJson_.contains("global_optim") && fcOpsJson_.at("global_optim").is_object()) {
    const auto fs = fcOpsJson_.at("global_optim").value("finalSource", std::string("mc"));
    finalSourceLegacy_ = (fs == "legacy");
    tsdfBandFactor_ = fcOpsJson_.at("global_optim").value("tsdfBandFactor", 2.5);
}
```

访问器照 `zgOrigFusion*()` 的样式加；`zg_orig_fusion.backend`、`maxFrames` 及仅 CPU 后端读取的键不再读取，读到时告警一次「已退役、被忽略」（同 `liveCloud/finalCloud` 的做法）。

**Step 7: 02 装配**（`ScanWorkflow.cpp:496-509` 之后）：

```cpp
goCfg.finalSourceLegacy = pipeline_->finalSourceLegacy();
goCfg.shellMcEnabled = pipeline_->shellMcEnabled();
goCfg.shellMcTruncFactor = pipeline_->shellMcTruncFactor();
goCfg.shellMcLateralFactor = pipeline_->shellMcLateralFactor();
goCfg.shellMcMinHitFrames = pipeline_->shellMcMinHitFrames();
goCfg.shellMcMinWeight = pipeline_->shellMcMinWeight();
goCfg.shellMcRegridLoad = pipeline_->shellMcRegridLoad();
goCfg.shellMcCornerRayGateDot = pipeline_->shellMcCornerRayGateDot();
goCfg.tsdfBandFactor = pipeline_->tsdfBandFactor();
goCfg.shellMcOutPath = pipeline_->shellMcOutPath();
```

**Step 8: 编译＋测试**——全量构建；`ctest -R "test_globaloptim|test_final_cloud_source"`：`test_globaloptim` 49/49（46 改口径＋3 新增）。

**【停·等拍板】** 提交说明：`feat(07/02): 收工重放接 TSDF＋MC——Z6 收工重放让位、终版点云取 MC 顶点、回退开关 global_optim.finalSource（Task 7）`

---

## Task 8: 02 与 app 的收口

**Files:**
- Modify: `modules/02_Scanning/ScanWorkflow.cpp:834-843`（日志文案）、`:812-832`（终版入仓日志：来源名走 `finalCloudSourceName`，已自动覆盖）
- Modify（若有引用）：`app/` 下引用 `zgOrigMesh*` 字段名的日志文案（`grep -n "Z6" app modules\02_Scanning modules\03_Rendering`）

**Step 1:** 把「Z6 原版复刻成品网格推 3D 显示」改成「收工网格推 3D 显示（来源见终局遍日志；261226 起缺省＝MC）」。不改字段名、不改行为。
**Step 2:** 全量构建；`ctest -R "test_scan_workflow|test_posture_pipeline|test_app"`（02 与 app 相关测试，按实际名字）通过。
**【停·等拍板】** 提交说明：`chore(02): 收工网格日志文案随来源更新（Task 8）`

---

## Task 9: 配置（源码配置；缺省值均已在计划批准时裁定）

**Files:** `config/fivechain_operators.json`

**Step 1:** `zg_orig_fusion` 节之后新增：

```json
"tsdf_shell_mc": {
  "_": "【261226 收工「TSDF 接 MC」】全局优化之后：带截断带的 TSDF 融合优化后位姿的原料激光点，经经典 Marching Cubes 出网格；终版点云取该网格的顶点，送后处理。Z6 的收工重放让位（扫描中的 LiveMesh 预览不动）；数据 TSDF 不再出终版点云。设计 docs/plans/2026-12-26-收工TSDF接MC出点云-design.md。改后重启软件生效",
  "_c_enabled": "开关。false＝不建收工 TSDF＋MC 表（终版点云走回退：保留会话层快照并降级）",
  "enabled": true,
  "_c_truncFactor": "截断距离＝truncFactor×格长（>1 且 ≤4；沙盒／ZG 证据常数 2.0）。经典 MC 要求立方体八角全有值，截断带越窄越容易开洞",
  "truncFactor": 2.0,
  "_c_lateralFactor": "横向半窗＝lateralFactor×格长（>0 且 ≤4）：每个点只刷视线两旁这一条",
  "lateralFactor": 1.5,
  "_c_minHitFrames": "导出门：独立命中帧数（1..16）。人工裁定缺省 2——单帧噪点不成面；1＝更密但噪声多",
  "minHitFrames": 2,
  "_c_minWeight": "导出门：累计权重（>0）",
  "minWeight": 0.25,
  "_c_regridLoad": "表占用超过该比例（0,1 开区间）即降档（格长×2）——0.1 mm 档不扫大面，容量不够靠降档（人工裁定）",
  "regridLoad": 0.6,
  "_c_cornerRayGateDot": "MC 角间观察方向门（−1,1）：立方体锚点与邻格的观察方向点积须大于它（≈120° 容限）——防正反两面缝成假面",
  "cornerRayGateDot": -0.5,
  "_c_outPath": "收工网格落盘路径（artifacts 下）",
  "outPath": "artifacts/tsdf_mc_mesh.ply"
},
```

`global_optim` 节（已有则并入）增：`"finalSource": "mc"`（说明：`mc`＝TSDF＋MC（缺省）；`legacy`＝回到 261226 之前的行为，回退开关，保留一个版本期）、`"tsdfBandFactor": 2.5`（收工定档槽数估算的带内体素系数，推算值，真机实测后修正）。

**Step 2:** `zg_orig_fusion` 节：删 `backend`、`maxFrames` 与仅 CPU 后端读取的键（`threads/neighborDistMm/radiusFactor/keyframeDivisor/keyframeAngleDeg/windowScale/allocAllBlocks/simdMode/rec*`），`_c_` 说明里写明「261226 随 Z6 收工重放让位退役；出现即告警、被忽略」；`enabled` 的说明改为「收工落盘 MC 网格」；`outPath` 不再使用（由 `tsdf_shell_mc.outPath` 接替）。
**Step 3:** JSON 校验：`Get-Content config\fivechain_operators.json -Raw | ConvertFrom-Json` 不报错；启动自检不依赖运行副本。
**【停·等拍板】** 提交说明：`config(operators): 新增 tsdf_shell_mc 节与 global_optim.finalSource；zg_orig_fusion 的 Z6 后端键退役（Task 9）`

---

## Task 10: 全量验证

1. 主程序没在跑 → `cmake --build build --config Release --parallel 2`（全量，0 error）。
2. `ctest --test-dir build -C Release --output-on-failure --timeout 3600` —— 预期 **145/145**（144＋`test_tsdf_shell_mc_cuda`；`test_final_cloud_source` 若为新增文件再 +1）。
3. Debug：`cmake --build build --config Debug --parallel 2`（0 error）；定向 `ctest --test-dir build -C Debug -R "test_tsdf_shell_mc_cuda|test_laser_cloud_tsdf_cuda|test_globaloptim|test_final_cloud_source" --output-on-failure --timeout 1800`（`test_device_manager` 在 Debug 下偶发挂起，不在本集合里）。
4. 汇报按《AI 工作纪律》§6 的格式：改了什么／为什么／怎么验证／风险。

**【停·等拍板】** 提交说明：`test: 收工 TSDF＋MC 全量验证（Release 全量 ctest、Debug 编译与定向测试）（Task 10）`

---

## Task 11: 文档落地与真机验证清单

1. 新算子两件套（随本计划一并报批）：`modules/09_OperatorLib/scanning/fusion/tsdf_shell_mc_cuda/tsdf_shell_mc_cuda-说明与交接.md`（四段：目标／现状／问题与方法／日志，样板＝数据 TSDF 的同名文档）与 `AGENTS.md`（一行速记＋本目录禁令：符号约定不可改；MC 八角规则与绕向口径不可改；公共头改动＝契约指纹变）。
2. 工程地图 §3 算子树登记 `tsdf_shell_mc_cuda`；§2 的设计行状态改「已批准·已实施」并登记本计划。
3. 《开发进度》① 区新增本项条目；问题池「最后生成的抽壳不是 MC」行改状态「已实施·待真机」。
4. **真机验证清单（人工执行，只跑 Release；AI 只给判读标准）**：

| 趟 | 看什么 | 通过标准 |
|---|---|---|
| 静止小件 | `终版点云来源=MC 顶点`、`收工 TSDF＋MC:` 两行 | 无回退、无 error；顶点数与三角数和以往 Z6 同量级 |
| 移动扫描＋「暂停→圈删→续采」 | 删除账 | 已删区域不出现在 MC 网格与终版点云；重扫区域能出新点 |
| 快扫一趟（看带覆盖） | MC 网格有无成片空洞 | 激光线之间不出空洞；出空洞则记录并调大 `lateralFactor` 复测 |
| 0.1 mm 档小件 | 定档格长、降档 WARN | 不崩；格长有日志 |
| 后处理 | STL 朝向、三角数 | 与 261220 修复后的口径一致或更好 |
| 计时 | 收工总耗时 | 对比设计 §1.5（612 s／153 s） |
| 在用槽数 vs 定档估算 | `收工 TSDF＋MC: 重放帧=… 在用槽=…` 与定档行的估算数 | 比值用来修正 `tsdfBandFactor` |

**【停·等拍板】** 提交说明：`docs: 收工「TSDF 接 MC」落地登记（09 两件套、地图、开发进度）＋真机验证清单（Task 11）`

---

## 取舍（出稿时定，随计划一并批准）

1. **不建 worktree**：在本工作区、当前分支实施（本仓一贯做法；主程序在跑时不编译）。
2. **Task 1 的纯重构单独提交**：先证明「提出公共头」行为零改动，再往上叠新算子——出问题好二分。
3. **雕刻不做**（人工裁定），所以表面前方浮噪靠 `minHitFrames=2` 与后处理进门清扫兜；真机若见浮片，再立二期。
4. **定档系数 2.5 是推算值**（平面几何：带内约 5 层格点 vs 8 角口径约 2 层），靠真机「在用槽数／估算数」的比值修正；不阻塞实施。
5. **`zgOrigVertsOcv/zgOrigTrisOcv` 字段名沿用**（显示通道与 app 引用不改），只改注释与日志——减少改动面；改名留到退役 Z6 收工代码时一并做。
6. **Z6 收工构网、数据 TSDF 重放的代码停用不删**（退役须人批）；`legacy` 开关保留一个版本期。
7. **公共头里 `maxVertices/maxTriangles` 缺省 1600 万／2400 万**（约 1.1 GB 显存）；07 可按定档估算在显存预算内调大。
8. **测试里的 CPU 参照只覆盖小平面**（约 120 行、放在测试文件内）：够抓原子操作与锁的错；球壳、帧序无关等性质用解析判据，不靠参照。
