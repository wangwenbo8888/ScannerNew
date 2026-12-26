#pragma once
// ============================================================================
// tsdf_shell_mc_cuda_pimpl.h — 收工「TSDF 接 MC」算子的私有实现（核参数＋MC 缓冲＋Impl）
// 仅 BUILD_CUDA 下由 .cpp / _impl.cu 包含；不进公共契约。
// ============================================================================
#include "tsdf_shell_mc_cuda.h"

#include <cuda_runtime.h>
#include <atomic>
#include <chrono>
#include <mutex>
#include <string>
#include <vector>

namespace calib {

/// 核参数（按值传核；每帧由宿主现填，无需 H2D）
struct TsdfShellParamsDev {
    const float* xyz = nullptr;            // 3n 相机系点
    int n = 0;
    double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    double t[3] = {0, 0, 0};
    // 表 SoA（26 B/槽；与数据 TSDF 同一套，见 tsdf_hash_common.cuh）
    unsigned long long* keys = nullptr;    // 位 0..59 格点键；bit60 锁；bit63 墓碑；0＝空槽
    float* w = nullptr;                    // 带符号距离 mm，夹到 ±τ（w＝dot(点−格点, 朝相机)：相机侧为负）
    float* wt = nullptr;                   // 累计权重（每次写入 +1，不封顶）
    unsigned int* nrm = nullptr;           // 紧凑法向 3×10 bit（同面门与 MC 角门用）
    unsigned short* hits = nullptr;        // 独立命中帧数
    unsigned int* frame = nullptr;         // 最近命中帧号（帧内去重计 hits）
    unsigned long long capacity = 0;       // 2 的幂
    float grid = 0.f, invGrid = 0.f;
    float trunc = 0.f;                     // τ（mm）＝ truncFactor×格长
    float lateral = 0.f;                   // 横向半窗（mm）＝ lateralFactor×格长
    float minWeight = 0.25f;
    int minHits = 2;
    float cornerGate = -0.5f;              // MC 角间观察方向门
    unsigned int frameId = 0;
    int maxSlots = 0;                      // 新建上限（容量×95%）
    int inUseBase = 0;                     // 本帧开始时的累计在用数——表满保护按「累计＋本帧新建」判
    int* newSlots = nullptr;               // 统计：本帧新建数（原子累加，每帧清零）
};

/// MC 输出缓冲（设备指针＋上限；按值传核）
struct McBufDev {
    unsigned long long* vkeys = nullptr;   // 顶点哈希：棱键 → 槽号即顶点暂存号（vCap 槽，≥2×maxVertices）
    unsigned int* vidx = nullptr;          // 压缩阶段：槽号 → 顶点号
    size_t vCap = 0;
    float* verts = nullptr;                // 稀疏顶点位置（下标＝vkeys 槽号，3×vCap）
    float* vnrm = nullptr;                 // 稀疏顶点法向累加（同上）
    float* vout = nullptr;                 // 紧凑顶点位置（下标＝顶点号，3×maxVertices）
    float* nout = nullptr;                 // 紧凑顶点法向
    unsigned int* tris = nullptr;          // 三角（顶点暂存号，3×maxTriangles）
    unsigned int* trisOut = nullptr;       // 三角（压缩后的顶点号，3×maxTriangles）
    size_t maxVertices = 0, maxTriangles = 0;
    int* cnt = nullptr;                    // [0] 顶点总数 [1] 三角总数 [2] 紧凑顶点数 [3] 截断标志 [4] 有效三角数
    int cornerOff[8][3] = {};              // 立方体角偏移（与查表配套的 ZG 位序，步长 1）
    int edgeCorners[12][2] = {};           // 棱 → 两端角号
};
constexpr int kMcStats = 5;

struct TsdfShellMcCuda::Impl {
    TsdfShellMcCudaParams params_;
    double grid_ = 0.5, invGrid_ = 2.0;
    float  trunc_ = 1.0f, lateral_ = 0.75f;
    size_t cap_ = 0, vCap_ = 0;
    // 表 SoA
    unsigned long long* d_keys_ = nullptr;
    float* d_w_ = nullptr;
    float* d_wt_ = nullptr;
    unsigned int* d_nrm_ = nullptr;
    unsigned short* d_hits_ = nullptr;
    unsigned int* d_frame_ = nullptr;
    // MC 输出
    unsigned long long* d_vkeys_ = nullptr;
    unsigned int* d_vidx_ = nullptr;
    float* d_verts_ = nullptr;
    float* d_vnrm_ = nullptr;
    float* d_vout_ = nullptr;
    float* d_nout_ = nullptr;
    unsigned int* d_tris_ = nullptr;
    unsigned int* d_trisOut_ = nullptr;
    int* d_stats_ = nullptr;               // [0] 本帧新建 [1][2] 备用 [3] 降档合并计数
    int* h_stats_ = nullptr;               // pinned 镜像
    int* d_mccnt_ = nullptr;               // MC 统计（kMcStats 个）
    int* h_mccnt_ = nullptr;               // pinned 镜像
    unsigned int frameId_ = 0;
    std::atomic<size_t> inUse_{0};
    std::atomic<size_t> vertexCount_{0};
    std::atomic<size_t> triangleCount_{0};
    std::atomic<bool> truncated_{false};
    bool pending_ = false;
    cudaStream_t pendStream_ = nullptr;
    int pendInput_ = 0;
    std::chrono::steady_clock::time_point pendT0_{};
    bool tableFullWarned_ = false;
    bool truncWarned_ = false;
    std::mutex mtx_;                       // 降档（换设备指针） vs 抽壳

    explicit Impl(const TsdfShellMcCudaParams& p);
    ~Impl();
    void freeAll() noexcept;
    void refreshDerived_();                 // 由 grid_ 与参数算 invGrid_／trunc_／lateral_
    void fillParams(TsdfShellParamsDev& p) const;
    void fillMcBuf(McBufDev& m) const;

    TsdfShellMcCudaResult executeDeferred(const cv::cuda::GpuMat& xyz, const cv::Matx33d& R,
                                          const cv::Vec3d& T, cudaStream_t s);
    TsdfShellMcCudaResult finish();
    bool regrid_(cudaStream_t s);          // 降档：格长×2（s＝已排干的流）；失败保留旧表返回 false
    ResultStatus extractMesh(std::vector<float>& xyz, std::vector<float>* nrm,
                             std::vector<uint32_t>& tris, cudaStream_t s);
    void clear(cudaStream_t s);
};

} // namespace calib
