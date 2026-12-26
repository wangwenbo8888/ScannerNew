#pragma once
// ============================================================================
// tsdf_shell_mc_cuda.h — 收工「TSDF 接 MC」算子（GPU）：带截断带的 TSDF 融合＋经典 Marching Cubes 抽壳
// 设计：docs/plans/2026-12-26-收工TSDF接MC出点云-design.md §5
//
// 用在收工重放（全局优化之后）：逐帧喂「设备系激光点＋优化后位姿」，全部帧喂完后一次 extractMesh。
// 表机制与数据 TSDF（laser_cloud_tsdf_cuda）共用（tsdf_hash_common.cuh：开放寻址、键锁、墓碑、合并式降档）；
// 积分是带截断带的：每个点沿视线在 ±τ（τ＝truncFactor×格长）范围内、横向 lateralFactor×格长以内的
// 所有格点上写带符号距离（相机侧为负），加权平均——经典 MC 要求立方体八角全有值，窄带不行。
// 符号约定（不可改，同数据 TSDF）：w＝dot(点−格点, 朝相机方向) ⇒ 相机侧 w<0，朝外＝朝相机。
// 本算子不做图捕获；没有擦除接口（收工重放的删除靠原料点过滤，见 07 laser_edit_exclusion.h）。
// ============================================================================
#include <opencv2/core.hpp>
#include <opencv2/core/cuda.hpp>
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

// ============================================================
// 参数
// ============================================================
struct TsdfShellMcCudaParams {
    float  voxelSize        = 0.5f;          // 初始格长 mm（07 传收工定档的格长）
    size_t slotCount        = 1ull << 26;    // 表容量（2 的幂）；26 B/槽 → 1.74 GB
    float  truncFactor      = 2.0f;          // 截断距离 τ＝truncFactor×格长（沙盒／ZG 证据常数 2.0）
    float  lateralFactor    = 1.5f;          // 横向半窗＝lateralFactor×格长（沙盒／ZG：1.5）
    int    minHitFrames     = 2;             // 导出门：独立命中帧数（1..16）——人工裁定缺省 2
    float  minWeight        = 0.25f;         // 导出门：累计权重（沿用数据 TSDF 口径）
    double regridLoad       = 0.60;          // 占用 > regridLoad×slotCount → 合并式降档（格长×2）
    float  maxVoxelSize     = 1.0f;          // 降档上限：到此格长后不再降；表满（95%）停止新建并告警
    float  cornerRayGateDot = -0.5f;         // MC 角间观察方向门（≈120° 容限；沙盒／ZG 常数）
    size_t maxVertices      = 16000000;      // 输出顶点缓冲上限
    size_t maxTriangles     = 24000000;      // 输出三角缓冲上限

    void validate() const;
    nlohmann::json toJson() const;
    static TsdfShellMcCudaParams fromJson(const nlohmann::json& j);
};

// ============================================================
// 结果（仅移动）
// ============================================================
struct TsdfShellMcCudaResult {
    bool success = false;
    std::string message;
    QualityFlag qualityFlag = QualityFlag::Normal;

    int inputCount = 0;            // ExecuteDeferred：本帧点数
    int newSlotCount = 0;          // Finish：本帧新建槽数
    size_t slotCountInUse = 0;     // Finish：表内活槽数
    size_t capacity = 0;
    bool regridHappened = false;   // Finish：本帧触发了降档
    float voxelSizeAfter = 0.f;    // Finish：降档后的格长（未降＝当前格长）
    bool tableFull = false;        // Finish：占用 ≥95%，新体素不再新建
    double totalTimeMs = 0.0;

    TsdfShellMcCudaResult() = default;
    ~TsdfShellMcCudaResult() = default;
    TsdfShellMcCudaResult(TsdfShellMcCudaResult&&) = default;
    TsdfShellMcCudaResult& operator=(TsdfShellMcCudaResult&&) = default;
    TsdfShellMcCudaResult(const TsdfShellMcCudaResult&) = delete;
    TsdfShellMcCudaResult& operator=(const TsdfShellMcCudaResult&) = delete;
};

// ============================================================
// 收工 TSDF＋MC 算子（GPU 体素哈希）
// ============================================================
// ===== 算子规范 §4 状态模型 =====
// 状态类别: 自持久化
// 说明: 实例内部维护 TSDF 体素哈希累积器，跨 ExecuteDeferred/Finish 累积并影响 extractMesh 结果，
//       通过 Clear() 重置。
// 重置接口: Clear()
// 并发策略: 收工重放是单线程静止调用——ExecuteDeferred/Finish/extractMesh 限同一调用线程；
//           内部互斥只防误用（降档会换设备指针）
// ==============================
class SCANNER_API TsdfShellMcCuda {
public:
    static constexpr const char* kLogTag = "02M-TsdfShellMcCuda";

    explicit TsdfShellMcCuda(const TsdfShellMcCudaParams& params = {});
    ~TsdfShellMcCuda();
    TsdfShellMcCuda(const TsdfShellMcCuda&) = delete;
    TsdfShellMcCuda& operator=(const TsdfShellMcCuda&) = delete;

    /// 带截断带积分一帧（只发射核＋异步 D2H 计数；不同步）：xyz＝1×n CV_32FC3 设备点（相机系），R/t＝位姿
    TsdfShellMcCudaResult ExecuteDeferred(const cv::cuda::GpuMat& xyz,
                                          const cv::Matx33d& R, const cv::Vec3d& T,
                                          cv::cuda::Stream& stream);
    /// 落地在飞帧：同步流、读计数、按需降档；无在飞帧 → success=false
    TsdfShellMcCudaResult Finish();

    /// 经典 Marching Cubes 抽壳并下载（阻塞到完成；幂等，可重复调用）。
    /// xyzInterleaved／nrmInterleaved＝3N 交错（顶点法线＝面片法向累加归一，朝相机；nrm 可为 nullptr）；
    /// triangles＝3M 顶点号。顶点数／三角数见 vertexCount()／triangleCount()；缓冲溢出见 truncated()。
    ResultStatus extractMesh(std::vector<float>& xyzInterleaved, std::vector<float>* nrmInterleaved,
                             std::vector<uint32_t>& triangles, cv::cuda::Stream& stream);
    bool truncated() const noexcept;          // 最近一次 extractMesh 顶点或三角缓冲溢出（超出部分丢弃）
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
