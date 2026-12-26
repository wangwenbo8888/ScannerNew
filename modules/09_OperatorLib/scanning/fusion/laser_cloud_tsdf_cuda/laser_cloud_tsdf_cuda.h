#pragma once
// ============================================================================
// laser_cloud_tsdf_cuda.h — 数据 TSDF（二期步骤 2「并行过渡」）
// 设计：docs/plans/2026-12-20-点云融合切换TSDF-二期-design.md §6（261221 修订）
//
// 与首点融合（laser_cloud_fuse_cuda）同帧、同位姿、同流喂入的第二张表：每点写所在格 8 个角
//（公式逐行镜像 live_mesh 的 VoxelTsdfAccumulator::ingestFrame——与屏幕所见同一场）；
// extractAndDownload 取零交叉表面点＋梯度法线（快照）；eraseRegions 定案清格。
// 扫描中格长自适应：占用 > regridLoad×容量 → 隔点降档（格长×2），小件保持界面分辨率。
// CUDA Graph：本算子不做图捕获，ExecuteDeferred 只发射核（缓冲全部预分配）。
// ============================================================================
#include <opencv2/core.hpp>
#include <opencv2/core/cuda.hpp>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>
#include <memory>
#include <cstdint>
#include <cstddef>
#include "common/calib_types.h"
#include "common/result.h"
#include "common/scanner_api.h"
#include "common/version.h"

namespace calib {

// ============================================================
// 参数
// ============================================================
struct LaserCloudTsdfCUDAParams {
    float  voxelSize        = 0.5f;        // 初始格长 mm（＝界面点云分辨率）
    size_t slotCount        = 1ull << 26;  // 表容量（2 的幂）；26 B/槽 → 1.74 GB
    int    minHitFrames     = 1;           // 独立命中帧数门（同 live_mesh_preview.minHitFrames）
    float  minWeight        = 0.25f;       // 导出权重门（同 Z6 kMinExportWeight）
    double regridLoad       = 0.60;        // 占用 > regridLoad×slotCount → 隔点降档（格长×2）
    float  maxVoxelSize     = 1.0f;        // 降档上限：到此格长后不再降；表满（95%）停止新建并告警
    size_t maxSurfacePoints = 16000000;    // 提取缓冲上限（×24 B）

    void validate() const;
    nlohmann::json toJson() const;
    static LaserCloudTsdfCUDAParams fromJson(const nlohmann::json& j);
};

// ============================================================
// 结果（仅移动）
// ============================================================
struct LaserCloudTsdfCudaResult {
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

    LaserCloudTsdfCudaResult() = default;
    ~LaserCloudTsdfCudaResult() = default;
    LaserCloudTsdfCudaResult(LaserCloudTsdfCudaResult&&) = default;
    LaserCloudTsdfCudaResult& operator=(LaserCloudTsdfCudaResult&&) = default;
    LaserCloudTsdfCudaResult(const LaserCloudTsdfCudaResult&) = delete;
    LaserCloudTsdfCudaResult& operator=(const LaserCloudTsdfCudaResult&) = delete;
};

// ============================================================
// 数据 TSDF 算子（GPU 体素哈希）
// ============================================================
// ===== 算子规范 §4 状态模型 =====
// 状态类别: 自持久化
// 说明: 实例内部维护 TSDF 体素哈希累积器，跨 Execute 调用累积并影响结果，通过 Clear() 重置。
// 重置接口: Clear()
// 并发策略: ExecuteDeferred/Finish 限融合线程；extractAndDownload/eraseRegions 限采集线程；
//           两组经内部互斥隔离「换设备指针」的操作（降档/擦除 vs 提取）
// ==============================
class SCANNER_API LaserCloudTsdfCuda {
public:
    static constexpr const char* kLogTag = "02C-LaserCloudTsdfCuda";

    explicit LaserCloudTsdfCuda(const LaserCloudTsdfCUDAParams& params = {});
    ~LaserCloudTsdfCuda();
    LaserCloudTsdfCuda(const LaserCloudTsdfCuda&) = delete;
    LaserCloudTsdfCuda& operator=(const LaserCloudTsdfCuda&) = delete;

    /// 积分一帧（只发射核＋异步 D2H 计数；不同步）：xyz＝1×n CV_32FC3 设备点（相机系），R/t＝位姿
    LaserCloudTsdfCudaResult ExecuteDeferred(const cv::cuda::GpuMat& xyz,
                                             const cv::Matx33d& R, const cv::Vec3d& T,
                                             cv::cuda::Stream& stream);
    /// 落地在飞帧：同步流、读计数、按需降档；无在飞帧 → success=false
    LaserCloudTsdfCudaResult Finish();

    /// 提取零交叉表面点＋梯度法线并下载（阻塞到完成）。xyz/nrmInterleaved＝3N 交错；
    /// nrmInterleaved 可为 nullptr。返回点数见 surfacePointCount()。
    ResultStatus extractAndDownload(std::vector<float>& xyzInterleaved,
                                    std::vector<float>* nrmInterleaved,
                                    cv::cuda::Stream& stream);
    size_t surfacePointCount() const noexcept;

    /// 只计数提取（261222）：扫全表数零交叉表面点、不下载点——点云层隐藏期（纯三角面预览）给点数读数做
    /// 节流刷新用；与 extractAndDownload 同一把互斥、同一个提取核，只是写入上限置 0。
    /// 成功后 count 与 surfacePointCount() 同步更新（同为「不超过 maxSurfacePoints 的可取点数」）。
    ResultStatus extractSurfaceCount(size_t& count, cv::cuda::Stream& stream);

    /// 定案擦除：清掉距任一 worldXyz ≤ max(tolMm, 格长) 的体素（墓碑，不破探测链）；返回擦除数
    size_t eraseRegions(const std::vector<float>& worldXyzInterleaved, float tolMm,
                        cv::cuda::Stream& stream);

    void Clear() noexcept;
    void Destroy();
    size_t GetSlotCountInUse() const noexcept;
    size_t GetHashCapacity() const noexcept;
    float  GetVoxelSize() const noexcept;
    void   SetParams(const LaserCloudTsdfCUDAParams& params);
    LaserCloudTsdfCUDAParams GetParams() const;

private:
    struct Impl;
    std::unique_ptr<Impl> pImpl_;
};

OperatorInfo getLaserCloudTsdfCudaInfo();

} // namespace calib
