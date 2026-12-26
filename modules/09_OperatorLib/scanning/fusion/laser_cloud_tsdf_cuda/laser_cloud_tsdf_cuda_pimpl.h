#pragma once
// ============================================================================
// laser_cloud_tsdf_cuda_pimpl.h — 数据 TSDF 算子的私有实现（核参数＋Impl）
// 仅 BUILD_CUDA 下由 .cpp / _impl.cu 包含；不进公共契约。
// ============================================================================
#include "laser_cloud_tsdf_cuda.h"

#include <cuda_runtime.h>
#include <atomic>
#include <chrono>
#include <mutex>
#include <string>
#include <vector>

namespace calib {

/// 核参数（按值传核；每帧由宿主现填，无需 H2D）
struct TsdfParamsDev {
    const float* xyz = nullptr;            // 3n 相机系点
    int n = 0;
    double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    double t[3] = {0, 0, 0};
    // 表 SoA（26 B/槽）
    unsigned long long* keys = nullptr;   // 位 0..59 角点键；bit60 锁；bit63 墓碑；0＝空槽
    float* w = nullptr;                    // 符号距离 mm（w＝dot(点−角点, 朝相机)：相机侧为负、远离相机为正——同 Z6 ingestFrame）
    float* wt = nullptr;                   // 累计权重
    unsigned int* nrm = nullptr;           // 紧凑法向 3×10 bit 有符号（同面门用）
    unsigned short* hits = nullptr;        // 独立命中帧数
    unsigned int* frame = nullptr;         // 最近命中帧号（帧内去重计 hits）
    unsigned long long capacity = 0;       // 2 的幂
    float grid = 0.f, invGrid = 0.f;
    float minWeight = 0.25f;
    int minHits = 1;
    unsigned int frameId = 0;
    int maxSlots = 0;                      // 新建上限（占用达此值不再新建）
    int* newSlots = nullptr;               // 统计：本帧新建数（原子累加）
};

struct LaserCloudTsdfCuda::Impl {
    LaserCloudTsdfCUDAParams params_;
    double grid_ = 0.5, invGrid_ = 2.0;
    size_t cap_ = 0;
    unsigned long long* d_keys_ = nullptr;
    float* d_w_ = nullptr;
    float* d_wt_ = nullptr;
    unsigned int* d_nrm_ = nullptr;
    unsigned short* d_hits_ = nullptr;
    unsigned int* d_frame_ = nullptr;
    float* d_sx_ = nullptr;                // 表面点 xyz（3×maxSurfacePoints）
    float* d_sn_ = nullptr;                // 表面点法线（3×maxSurfacePoints）
    int* d_stats_ = nullptr;               // [0] 本帧新建 [1] 表面点数 [2] 擦除数 [3] 计数
    int* h_stats_ = nullptr;               // pinned 镜像
    unsigned int frameId_ = 0;
    std::atomic<size_t> inUse_{0};            // 活槽数（融合线程写；UI/采集线程读）
    std::atomic<size_t> surfaceCount_{0};     // 最近一次提取的点数（采集线程写；UI 线程读）
    bool pending_ = false;
    cudaStream_t pendStream_ = nullptr;
    int pendInput_ = 0;
    std::chrono::steady_clock::time_point pendT0_{};
    bool tableFullWarned_ = false;
    std::mutex mtx_;                       // 降档/擦除（换设备指针） vs 提取
    std::string lastError_;

    explicit Impl(const LaserCloudTsdfCUDAParams& p);
    ~Impl();
    bool allocateAll();
    void freeAll() noexcept;
    void fillParams(TsdfParamsDev& p) const;

    LaserCloudTsdfCudaResult executeDeferred(const cv::cuda::GpuMat& xyz, const cv::Matx33d& R,
                                             const cv::Vec3d& T, cudaStream_t s);
    LaserCloudTsdfCudaResult finish();
    bool regrid_(cudaStream_t s);           // 降档：格长×2（s＝已排干的融合流）；失败（显存不足/读回失败）保留旧表返回 false
    ResultStatus extractAndDownload(std::vector<float>& xyz, std::vector<float>* nrm, cudaStream_t s);
    ResultStatus extractSurfaceCount(size_t& count, cudaStream_t s);   // 只计数（写入上限 0）
    // 提取共用段（调用方持 mtx_）：清统计 [1] → 提取核 → 回读计数并同步；cap＝可写点上限
    bool extractCountCore_(cudaStream_t s, int cap, int& nOut);
    size_t eraseRegions(const std::vector<float>& worldXyz, float tolMm, cudaStream_t s);
    void clear(cudaStream_t s);
};

} // namespace calib
