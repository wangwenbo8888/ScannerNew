#include "tsdf_shell_mc_cuda.h"
#include "common/calib_logging.h"

#include <opencv2/core.hpp>
#include <opencv2/core/cuda.hpp>
#include <opencv2/core/cuda_stream_accessor.hpp>
#include <stdexcept>

using namespace calib;

OperatorInfo getTsdfShellMcCudaInfo() {
    return OperatorInfo{"TsdfShellMcCuda", SCANNER_VERSION_MAJOR, SCANNER_VERSION_MINOR, OperatorType::CUDA};
}

CALIB_DEFINE_LOG_TAG(02M, TsdfShellMcCuda);

// ============================================================
// Params
// ============================================================

void TsdfShellMcCudaParams::validate() const {
    if (!(voxelSize > 0.0f) || voxelSize > 20.0f)
        throw std::invalid_argument("voxelSize must be in (0, 20]");
    if (slotCount < 1024 || (slotCount & (slotCount - 1)) != 0)
        throw std::invalid_argument("slotCount must be a power of two >= 1024");
    if (!(truncFactor > 1.0f) || truncFactor > 4.0f)
        throw std::invalid_argument("truncFactor must be in (1, 4]");
    if (!(lateralFactor > 0.0f) || lateralFactor > 4.0f)
        throw std::invalid_argument("lateralFactor must be in (0, 4]");
    if (minHitFrames < 1 || minHitFrames > 16)
        throw std::invalid_argument("minHitFrames must be in [1, 16]");
    if (!(minWeight > 0.0f))
        throw std::invalid_argument("minWeight must be > 0");
    if (!(regridLoad > 0.0) || !(regridLoad < 1.0))
        throw std::invalid_argument("regridLoad must be in (0, 1)");
    if (maxVoxelSize < voxelSize)
        throw std::invalid_argument("maxVoxelSize must be >= voxelSize");
    if (!(cornerRayGateDot > -1.0f) || !(cornerRayGateDot < 1.0f))
        throw std::invalid_argument("cornerRayGateDot must be in (-1, 1)");
    if (maxVertices < 16 || maxTriangles < 16)
        throw std::invalid_argument("maxVertices/maxTriangles must be >= 16");
}

nlohmann::json TsdfShellMcCudaParams::toJson() const {
    nlohmann::json j;
    j["voxelSize"] = voxelSize;
    j["slotCount"] = slotCount;
    j["truncFactor"] = truncFactor;
    j["lateralFactor"] = lateralFactor;
    j["minHitFrames"] = minHitFrames;
    j["minWeight"] = minWeight;
    j["regridLoad"] = regridLoad;
    j["maxVoxelSize"] = maxVoxelSize;
    j["cornerRayGateDot"] = cornerRayGateDot;
    j["maxVertices"] = maxVertices;
    j["maxTriangles"] = maxTriangles;
    return j;
}

TsdfShellMcCudaParams TsdfShellMcCudaParams::fromJson(const nlohmann::json& j) {
    TsdfShellMcCudaParams p;
    if (j.contains("voxelSize")) p.voxelSize = j.at("voxelSize").get<float>();
    if (j.contains("slotCount")) p.slotCount = j.at("slotCount").get<size_t>();
    if (j.contains("truncFactor")) p.truncFactor = j.at("truncFactor").get<float>();
    if (j.contains("lateralFactor")) p.lateralFactor = j.at("lateralFactor").get<float>();
    if (j.contains("minHitFrames")) p.minHitFrames = j.at("minHitFrames").get<int>();
    if (j.contains("minWeight")) p.minWeight = j.at("minWeight").get<float>();
    if (j.contains("regridLoad")) p.regridLoad = j.at("regridLoad").get<double>();
    if (j.contains("maxVoxelSize")) p.maxVoxelSize = j.at("maxVoxelSize").get<float>();
    if (j.contains("cornerRayGateDot")) p.cornerRayGateDot = j.at("cornerRayGateDot").get<float>();
    if (j.contains("maxVertices")) p.maxVertices = j.at("maxVertices").get<size_t>();
    if (j.contains("maxTriangles")) p.maxTriangles = j.at("maxTriangles").get<size_t>();
    return p;
}

// ============================================================
// BUILD_CUDA 实现
// ============================================================

#if BUILD_CUDA

#include "tsdf_shell_mc_cuda_pimpl.h"

// ============================================================
// Constructor / Destructor
// ============================================================

TsdfShellMcCuda::TsdfShellMcCuda(const TsdfShellMcCudaParams& params)
    : pImpl_(std::make_unique<Impl>(params))
{
}

TsdfShellMcCuda::~TsdfShellMcCuda() = default;

// ============================================================
// ExecuteDeferred / Finish
// ============================================================

TsdfShellMcCudaResult TsdfShellMcCuda::ExecuteDeferred(const cv::cuda::GpuMat& xyz,
                                                      const cv::Matx33d& R, const cv::Vec3d& T,
                                                      cv::cuda::Stream& stream) {
    return pImpl_->executeDeferred(xyz, R, T, cv::cuda::StreamAccessor::getStream(stream));
}

TsdfShellMcCudaResult TsdfShellMcCuda::Finish() {
    return pImpl_->finish();
}

// ============================================================
// 抽壳
// ============================================================

ResultStatus TsdfShellMcCuda::extractMesh(std::vector<float>& xyzInterleaved,
                                          std::vector<float>* nrmInterleaved,
                                          std::vector<uint32_t>& triangles,
                                          cv::cuda::Stream& stream) {
    if (!pImpl_) return ResultStatus::fail("TsdfShellMcCuda: destroyed");
    return pImpl_->extractMesh(xyzInterleaved, nrmInterleaved, triangles,
                               cv::cuda::StreamAccessor::getStream(stream));
}

bool TsdfShellMcCuda::truncated() const noexcept {
    return pImpl_ ? pImpl_->truncated_.load(std::memory_order_relaxed) : false;
}

size_t TsdfShellMcCuda::vertexCount() const noexcept {
    return pImpl_ ? pImpl_->vertexCount_.load(std::memory_order_relaxed) : 0;
}

size_t TsdfShellMcCuda::triangleCount() const noexcept {
    return pImpl_ ? pImpl_->triangleCount_.load(std::memory_order_relaxed) : 0;
}

// ============================================================
// Clear / Destroy / getters
// ============================================================

void TsdfShellMcCuda::Clear() noexcept {
    if (pImpl_) pImpl_->clear(0);
}

void TsdfShellMcCuda::Destroy() {
    pImpl_.reset();
}

size_t TsdfShellMcCuda::GetSlotCountInUse() const noexcept {
    return pImpl_ ? pImpl_->inUse_.load(std::memory_order_relaxed) : 0;
}

size_t TsdfShellMcCuda::GetHashCapacity() const noexcept {
    return pImpl_ ? pImpl_->cap_ : 0;
}

float TsdfShellMcCuda::GetVoxelSize() const noexcept {
    return pImpl_ ? static_cast<float>(pImpl_->grid_) : 0.f;
}

void TsdfShellMcCuda::SetParams(const TsdfShellMcCudaParams& params) {
    // 表容量与输出缓冲在构造期定死：SetParams 只接受它们不变的参数，否则要求重建
    if (!pImpl_) return;
    params.validate();
    if (params.slotCount != pImpl_->params_.slotCount
        || params.maxVertices != pImpl_->params_.maxVertices
        || params.maxTriangles != pImpl_->params_.maxTriangles)
        throw std::invalid_argument("TsdfShellMcCuda::SetParams: slotCount/maxVertices/maxTriangles are fixed at construction");
    std::lock_guard<std::mutex> lk(pImpl_->mtx_);
    pImpl_->params_ = params;
    if (pImpl_->inUse_ == 0) {               // 空表才允许改初始格长
        pImpl_->grid_ = params.voxelSize;
        pImpl_->refreshDerived_();
    } else {
        pImpl_->refreshDerived_();           // 截断带与横向窗随参数变（格长不变）
    }
}

TsdfShellMcCudaParams TsdfShellMcCuda::GetParams() const {
    return pImpl_ ? pImpl_->params_ : TsdfShellMcCudaParams{};
}

#else // !BUILD_CUDA

// ============================================================
// CUDA 不可用时的桩
// ============================================================

TsdfShellMcCuda::TsdfShellMcCuda(const TsdfShellMcCudaParams& params) {
    params.validate();
    throw std::runtime_error("TsdfShellMcCuda: BUILD_CUDA is OFF");
}
TsdfShellMcCuda::~TsdfShellMcCuda() = default;

TsdfShellMcCudaResult TsdfShellMcCuda::ExecuteDeferred(const cv::cuda::GpuMat&, const cv::Matx33d&,
                                                      const cv::Vec3d&, cv::cuda::Stream&) {
    TsdfShellMcCudaResult r; r.success = false; r.message = "BUILD_CUDA is OFF"; return r;
}
TsdfShellMcCudaResult TsdfShellMcCuda::Finish() {
    TsdfShellMcCudaResult r; r.success = false; r.message = "BUILD_CUDA is OFF"; return r;
}
ResultStatus TsdfShellMcCuda::extractMesh(std::vector<float>& xyz, std::vector<float>* nrm,
                                          std::vector<uint32_t>& tris, cv::cuda::Stream&) {
    xyz.clear(); if (nrm) nrm->clear(); tris.clear();
    return ResultStatus::fail("BUILD_CUDA is OFF");
}
bool TsdfShellMcCuda::truncated() const noexcept { return false; }
size_t TsdfShellMcCuda::vertexCount() const noexcept { return 0; }
size_t TsdfShellMcCuda::triangleCount() const noexcept { return 0; }
void TsdfShellMcCuda::Clear() noexcept {}
void TsdfShellMcCuda::Destroy() {}
size_t TsdfShellMcCuda::GetSlotCountInUse() const noexcept { return 0; }
size_t TsdfShellMcCuda::GetHashCapacity() const noexcept { return 0; }
float TsdfShellMcCuda::GetVoxelSize() const noexcept { return 0.f; }
void TsdfShellMcCuda::SetParams(const TsdfShellMcCudaParams& p) { p.validate(); }
TsdfShellMcCudaParams TsdfShellMcCuda::GetParams() const { return TsdfShellMcCudaParams{}; }

#endif // BUILD_CUDA
