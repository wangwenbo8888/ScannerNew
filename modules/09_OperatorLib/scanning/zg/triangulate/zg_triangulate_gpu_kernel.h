#pragma once
// ============================================================================
// zg_triangulate_gpu_kernel.h — Z1 GPU 内核发射器（内部头：仅
// zg_triangulate_gpu.{cpp,cu} 引；对外接口见 zg_triangulate_gpu.h）
// ============================================================================
// 设计：docs/plans/2026-11-25-zg-triangulate-gpu-design.md §2/§3
// 数值纪律：全程 double、算式与 zg_triangulate.cpp 同序；本 .cu 以 -fmad=false
// 编译（CMake per-source，同融合 GPU 件）；工程全局无 fast-math。
// ASCII 字面量纪律沿仓内 .cu 通例。
#include <cstddef>

#include <cuda_runtime.h>

namespace zg {
namespace zgtri {

/// 单数组寻址（复刻 cv::Mat::at(i0) 语义——显存匹配缓冲既有 1xN 也有后端原
/// 形状 Nx1，不可假设连续）：
///   addr(i) = data + (i/cols)*step + (i%cols)*elem
struct TriArray {
    const unsigned char* data = nullptr;
    size_t step = 0;   // 行距（字节；cv::cuda::GpuMat::step）
    int cols = 0;
};

/// 内核入参（host 预算后的双精度量；POD——按值传入 kernel）
struct TriKParams {
    double fb;                  // f*b_eff（host 同式预算，kernel 不重算）
    double f, cx, cy;
    double depth_lo, depth_hi;  // 深度带（开区间）
    double x_lo, x_hi;          // X 带（闭区间）
    double y_lo, y_hi;          // Y 带（闭区间）
    double incidence_lo, incidence_hi;   // 点扫描支路入射角门（开区间）
    double min_disparity_px;
    int point_scan;             // 0/1：点扫描支路
    int has_lines;              // 0/1：lines.data 有效
    int count;
    TriArray left, right, lines;   // CV_32FC2 / CV_32FC2 / CV_32SC1
};

/// 统计槽序（设备侧 unsigned 原子累加；n_input 由 host 直接置 count）
enum TriStatSlot {
    kStatKept = 0, kStatDepthOut, kStatXyOut, kStatNonfinite, kStatAngleOut,
    kStatCount
};

/// 设备统计缓冲字节数
constexpr size_t kTriStatBytes =
    static_cast<size_t>(kStatCount) * sizeof(unsigned int);

/// 发射 K1（stream 上异步入队；返回 cudaGetLastError）。
/// dPts＝28B x count 设备缓冲；dStats＝kStatCount 个 unsigned（调用方已清零）。
cudaError_t launchTriangulate(const TriKParams& kp, void* dPts,
                              unsigned int* dStats, cudaStream_t stream);

}  // namespace zgtri
}  // namespace zg
