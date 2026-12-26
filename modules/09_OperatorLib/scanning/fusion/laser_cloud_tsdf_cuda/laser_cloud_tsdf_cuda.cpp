#include "laser_cloud_tsdf_cuda.h"
#include "common/calib_logging.h"

#include <opencv2/core.hpp>
#include <opencv2/core/cuda.hpp>
#include <opencv2/core/cuda_stream_accessor.hpp>
#include <stdexcept>

using namespace calib;

OperatorInfo getLaserCloudTsdfCudaInfo() {
    return OperatorInfo{"LaserCloudTsdfCuda", SCANNER_VERSION_MAJOR, SCANNER_VERSION_MINOR, OperatorType::CUDA};
}

CALIB_DEFINE_LOG_TAG(02C, LaserCloudTsdfCuda);

// ============================================================
// Params
// ============================================================

void LaserCloudTsdfCUDAParams::validate() const {
    if (!(voxelSize > 0.0f) || voxelSize > 20.0f)
        throw std::invalid_argument("voxelSize must be in (0, 20]");
    if (slotCount < 1024 || (slotCount & (slotCount - 1)) != 0)
        throw std::invalid_argument("slotCount must be a power of two >= 1024");
    if (minHitFrames < 1 || minHitFrames > 16)
        throw std::invalid_argument("minHitFrames must be in [1, 16]");
    if (!(minWeight >= 0.0f))
        throw std::invalid_argument("minWeight must be >= 0");
    if (!(regridLoad > 0.0) || !(regridLoad < 1.0))
        throw std::invalid_argument("regridLoad must be in (0, 1)");
    if (maxVoxelSize < voxelSize)
        throw std::invalid_argument("maxVoxelSize must be >= voxelSize");
    if (maxSurfacePoints == 0)
        throw std::invalid_argument("maxSurfacePoints must be > 0");
}

nlohmann::json LaserCloudTsdfCUDAParams::toJson() const {
    nlohmann::json j;
    j["voxelSize"] = voxelSize;
    j["slotCount"] = slotCount;
    j["minHitFrames"] = minHitFrames;
    j["minWeight"] = minWeight;
    j["regridLoad"] = regridLoad;
    j["maxVoxelSize"] = maxVoxelSize;
    j["maxSurfacePoints"] = maxSurfacePoints;
    return j;
}

LaserCloudTsdfCUDAParams LaserCloudTsdfCUDAParams::fromJson(const nlohmann::json& j) {
    LaserCloudTsdfCUDAParams p;
    if (j.contains("voxelSize")) p.voxelSize = j.at("voxelSize").get<float>();
    if (j.contains("slotCount")) p.slotCount = j.at("slotCount").get<size_t>();
    if (j.contains("minHitFrames")) p.minHitFrames = j.at("minHitFrames").get<int>();
    if (j.contains("minWeight")) p.minWeight = j.at("minWeight").get<float>();
    if (j.contains("regridLoad")) p.regridLoad = j.at("regridLoad").get<double>();
    if (j.contains("maxVoxelSize")) p.maxVoxelSize = j.at("maxVoxelSize").get<float>();
    if (j.contains("maxSurfacePoints")) p.maxSurfacePoints = j.at("maxSurfacePoints").get<size_t>();
    return p;
}

// ============================================================
// BUILD_CUDA 实现
// ============================================================

#if BUILD_CUDA

#include "laser_cloud_tsdf_cuda_pimpl.h"

// ============================================================
// Constructor / Destructor
// ============================================================

LaserCloudTsdfCuda::LaserCloudTsdfCuda(const LaserCloudTsdfCUDAParams& params)
    : pImpl_(std::make_unique<Impl>(params))
{
}

LaserCloudTsdfCuda::~LaserCloudTsdfCuda() = default;

// ============================================================
// ExecuteDeferred / Finish
// ============================================================

LaserCloudTsdfCudaResult LaserCloudTsdfCuda::ExecuteDeferred(const cv::cuda::GpuMat& xyz,
                                                             const cv::Matx33d& R, const cv::Vec3d& T,
                                                             cv::cuda::Stream& stream) {
    return pImpl_->executeDeferred(xyz, R, T, cv::cuda::StreamAccessor::getStream(stream));
}

LaserCloudTsdfCudaResult LaserCloudTsdfCuda::Finish() {
    return pImpl_->finish();
}

// ============================================================
// 提取 / 擦除
// ============================================================

ResultStatus LaserCloudTsdfCuda::extractAndDownload(std::vector<float>& xyzInterleaved,
                                                    std::vector<float>* nrmInterleaved,
                                                    cv::cuda::Stream& stream) {
    if (!pImpl_) return ResultStatus::fail("LaserCloudTsdfCuda: destroyed");
    return pImpl_->extractAndDownload(xyzInterleaved, nrmInterleaved,
                                      cv::cuda::StreamAccessor::getStream(stream));
}

size_t LaserCloudTsdfCuda::surfacePointCount() const noexcept {
    return pImpl_ ? pImpl_->surfaceCount_.load(std::memory_order_relaxed) : 0;
}

ResultStatus LaserCloudTsdfCuda::extractSurfaceCount(size_t& count, cv::cuda::Stream& stream) {
    if (!pImpl_) return ResultStatus::fail("LaserCloudTsdfCuda: destroyed");
    return pImpl_->extractSurfaceCount(count, cv::cuda::StreamAccessor::getStream(stream));
}

size_t LaserCloudTsdfCuda::eraseRegions(const std::vector<float>& worldXyzInterleaved, float tolMm,
                                        cv::cuda::Stream& stream) {
    if (!pImpl_) return 0;
    return pImpl_->eraseRegions(worldXyzInterleaved, tolMm, cv::cuda::StreamAccessor::getStream(stream));
}

// ============================================================
// Clear / Destroy / getters
// ============================================================

void LaserCloudTsdfCuda::Clear() noexcept {
    if (pImpl_) pImpl_->clear(0);
}

void LaserCloudTsdfCuda::Destroy() {
    pImpl_.reset();
}

size_t LaserCloudTsdfCuda::GetSlotCountInUse() const noexcept {
    return pImpl_ ? pImpl_->inUse_.load(std::memory_order_relaxed) : 0;
}

size_t LaserCloudTsdfCuda::GetHashCapacity() const noexcept {
    return pImpl_ ? pImpl_->cap_ : 0;
}

float LaserCloudTsdfCuda::GetVoxelSize() const noexcept {
    return pImpl_ ? static_cast<float>(pImpl_->grid_) : 0.f;
}

void LaserCloudTsdfCuda::SetParams(const LaserCloudTsdfCUDAParams& params) {
    // 表容量/缓冲在构造期定死：SetParams 只接受容量与提取缓冲不变的参数，否则要求重建
    if (!pImpl_) return;
    params.validate();
    if (params.slotCount != pImpl_->params_.slotCount
        || params.maxSurfacePoints != pImpl_->params_.maxSurfacePoints)
        throw std::invalid_argument("LaserCloudTsdfCuda::SetParams: slotCount/maxSurfacePoints are fixed at construction");
    std::lock_guard<std::mutex> lk(pImpl_->mtx_);
    pImpl_->params_ = params;
    if (pImpl_->inUse_ == 0) {               // 空表才允许改初始格长
        pImpl_->grid_ = params.voxelSize;
        pImpl_->invGrid_ = 1.0 / pImpl_->grid_;
    }
}

LaserCloudTsdfCUDAParams LaserCloudTsdfCuda::GetParams() const {
    return pImpl_ ? pImpl_->params_ : LaserCloudTsdfCUDAParams{};
}

#else // !BUILD_CUDA

// ============================================================
// CUDA 不可用时的桩
// ============================================================

LaserCloudTsdfCuda::LaserCloudTsdfCuda(const LaserCloudTsdfCUDAParams& params) {
    params.validate();
    throw std::runtime_error("LaserCloudTsdfCuda: BUILD_CUDA is OFF");
}
LaserCloudTsdfCuda::~LaserCloudTsdfCuda() = default;

LaserCloudTsdfCudaResult LaserCloudTsdfCuda::ExecuteDeferred(const cv::cuda::GpuMat&, const cv::Matx33d&,
                                                             const cv::Vec3d&, cv::cuda::Stream&) {
    LaserCloudTsdfCudaResult r; r.success = false; r.message = "BUILD_CUDA is OFF"; return r;
}
LaserCloudTsdfCudaResult LaserCloudTsdfCuda::Finish() {
    LaserCloudTsdfCudaResult r; r.success = false; r.message = "BUILD_CUDA is OFF"; return r;
}
ResultStatus LaserCloudTsdfCuda::extractAndDownload(std::vector<float>& xyz, std::vector<float>* nrm,
                                                    cv::cuda::Stream&) {
    xyz.clear(); if (nrm) nrm->clear();
    return ResultStatus::fail("BUILD_CUDA is OFF");
}
size_t LaserCloudTsdfCuda::surfacePointCount() const noexcept { return 0; }
ResultStatus LaserCloudTsdfCuda::extractSurfaceCount(size_t& count, cv::cuda::Stream&) {
    count = 0;
    return ResultStatus::fail("BUILD_CUDA is OFF");
}
size_t LaserCloudTsdfCuda::eraseRegions(const std::vector<float>&, float, cv::cuda::Stream&) { return 0; }
void LaserCloudTsdfCuda::Clear() noexcept {}
void LaserCloudTsdfCuda::Destroy() {}
size_t LaserCloudTsdfCuda::GetSlotCountInUse() const noexcept { return 0; }
size_t LaserCloudTsdfCuda::GetHashCapacity() const noexcept { return 0; }
float LaserCloudTsdfCuda::GetVoxelSize() const noexcept { return 0.f; }
void LaserCloudTsdfCuda::SetParams(const LaserCloudTsdfCUDAParams& p) { p.validate(); }
LaserCloudTsdfCUDAParams LaserCloudTsdfCuda::GetParams() const { return LaserCloudTsdfCUDAParams{}; }

#endif // BUILD_CUDA
