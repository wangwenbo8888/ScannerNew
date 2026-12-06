/**
 * @file laser_markingpoint_mask_separation_cuda.cpp
 * @brief 激光线与标记点掩膜分离算子 - 桥接实现（构造/析构/warmup/setParams）
 *
 * 本文件实现 pImpl 模式的桥接函数，不包含 CUDA 代码。
 */

#include "laser_markingpoint_mask_separation_cuda.h"
#include "laser_markingpoint_mask_separation_cuda_pimpl.h"
#include "common/calib_logging.h"
#include "common/calib_warmup_config.h"
#include <opencv2/core/cuda.hpp>
#include <stdexcept>

using namespace calib;

OperatorInfo getLaserMarkingSeparationCUDAInfo() {
    return OperatorInfo{"LaserMarkingSeparationCUDA", SCANNER_VERSION_MAJOR, SCANNER_VERSION_MINOR, OperatorType::CUDA};
}

CALIB_DEFINE_LOG_TAG(LaserMarkingSep, LaserMarkingSeparationCUDA);

LaserMarkingSeparationCUDA::LaserMarkingSeparationCUDA(
    const LaserMarkingSeparationParams& params)
    : pImpl_(std::make_unique<Impl>(params))
{
    CALIB_LOG_INFO("LaserMarkingSeparationCUDA initialized: threshold={}, "
                   "noiseErode={}, laserKill={}, markerKill={}, "
                   "laserEdgeDilate={}, markingEdgeDilate={}, adaptive={}",
                   params.threshold, params.noiseErodeSize, params.laserKillSize,
                   params.markerKillSize, params.laserEdgeDilateSize,
                   params.markingEdgeDilateSize, params.adaptive.enabled);
    if (params.adaptive.enabled)
        CALIB_LOG_INFO("LaserMarkingSeparationCUDA adaptive: k={} margin={} marginHigh(P85)={} cap={} tMin={} emaAlpha={} snapDelta={} stride={}",
                       params.adaptive.k, params.adaptive.margin, params.adaptive.marginHigh, params.adaptive.cap, params.adaptive.tMin,
                       params.adaptive.emaAlpha, params.adaptive.snapDelta, params.adaptive.stride);
    if (params.adaptive.enabled && atIsTiled(params.adaptive))
        CALIB_LOG_INFO("LaserMarkingSeparationCUDA adaptive tiles: grid={}x{} marginCref={}",
                       params.adaptive.gridX, params.adaptive.gridY, params.adaptive.marginCref);
}

bool LaserMarkingSeparationCUDA::ReadAdaptiveThresholdDiag(AdaptiveThresholdStats& out) const {
    return pImpl_->readAdaptiveDiag(out);
}

bool LaserMarkingSeparationCUDA::ReadAdaptiveTileThresholds(std::vector<int>& tileT, int& nX, int& nY) const {
    return pImpl_->readAdaptiveTilesDiag(tileT, nX, nY);
}

bool LaserMarkingSeparationCUDA::ReadAdaptiveCellThresholds(std::vector<int>& cellT, int& nX, int& nY) const {
    return pImpl_->readAdaptiveCellsDiag(cellT, nX, nY);
}

LaserMarkingSeparationCUDA::~LaserMarkingSeparationCUDA() = default;

LaserMarkingSeparationResult LaserMarkingSeparationCUDA::Execute(
    const cv::Mat& grayImage, cv::cuda::Stream& stream)
{
    CALIB_LOG_DEBUG("Execute() called: size={}x{}, type={}",
                    grayImage.cols, grayImage.rows, grayImage.type());

    if (grayImage.empty()) {
        CALIB_LOG_ERROR("Execute() failed: input image is empty");
        LaserMarkingSeparationResult result;
        result.success = false;
        result.message = "Input image is empty";
        return result;
    }

    if (grayImage.type() != CV_8UC1) {
        CALIB_LOG_ERROR("Execute() failed: input must be CV_8UC1, got type {}",
                        grayImage.type());
        LaserMarkingSeparationResult result;
        result.success = false;
        result.message = "Input must be CV_8UC1 grayscale image";
        return result;
    }

    return pImpl_->separate(grayImage, stream);
}

LaserMarkingSeparationResult LaserMarkingSeparationCUDA::Execute(
    const cv::Mat& grayImage)
{
    static thread_local cv::cuda::Stream defaultStream;
    return Execute(grayImage, defaultStream);
}

LaserMarkingSeparationResult LaserMarkingSeparationCUDA::Execute(
    const cv::cuda::GpuMat& d_grayImage, cv::cuda::Stream& stream)
{
    // 【速度优化】设备直输——免每帧二次 H2D（与 steger 同源帧）
    if (d_grayImage.empty()) {
        LaserMarkingSeparationResult result;
        result.success = false;
        result.message = "Device input image is empty";
        return result;
    }
    if (d_grayImage.type() != CV_8UC1) {
        LaserMarkingSeparationResult result;
        result.success = false;
        result.message = "Device input must be CV_8UC1 grayscale image";
        return result;
    }
    return pImpl_->separateDev(d_grayImage, stream);
}

// 【N-6·1a 三合一大图】裸发射口/结果壳/epoch/指针锚——转发 Impl
void LaserMarkingSeparationCUDA::EmitPipelineBody(
    const cv::cuda::GpuMat& d_grayImage, cv::cuda::Stream& stream) {
    pImpl_->emitPipelineBody(d_grayImage, stream);
}

LaserMarkingSeparationResult LaserMarkingSeparationCUDA::MakeShell() const {
    return pImpl_->makeShell();
}

uint64_t LaserMarkingSeparationCUDA::GetParamsEpoch() const {
    return pImpl_->paramsEpoch_;
}

const void* LaserMarkingSeparationCUDA::InputBufferPtr() const {
    return pImpl_->inputBufferPtr();
}
const void* LaserMarkingSeparationCUDA::LaserMaskPtr() const {
    return pImpl_->laserMaskPtr();
}
const void* LaserMarkingSeparationCUDA::MarkingMaskPtr() const {
    return pImpl_->markingMaskPtr();
}

void LaserMarkingSeparationCUDA::Destroy() {
    pImpl_.reset();
}

void LaserMarkingSeparationCUDA::Warmup(int rows, int cols) {
    CALIB_LOG_INFO("Warmup() called: rows={}, cols={}", rows, cols);
    pImpl_->warmup(rows, cols);
    CALIB_LOG_INFO("Warmup() completed");
}

void LaserMarkingSeparationCUDA::Warmup(const calib::WarmupConfig& config) {
    CALIB_LOG_INFO("Warmup(WarmupConfig) called: rows={}, cols={}",
                   config.rows, config.cols);
    Warmup(config.rows, config.cols);
}

void LaserMarkingSeparationCUDA::SetParams(
    const LaserMarkingSeparationParams& params)
{
    CALIB_LOG_INFO("SetParams() called: threshold={}, noiseErode={}, laserKill={}",
                   params.threshold, params.noiseErodeSize, params.laserKillSize);
    pImpl_->setParams(params);
}

const LaserMarkingSeparationParams& LaserMarkingSeparationCUDA::GetParams() const {
    return pImpl_->getParams();
}
