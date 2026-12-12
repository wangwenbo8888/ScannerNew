// ============================================================================
// zg_triangulate_gpu.cu — Z1 三维化 GPU 内核＋发射器
// ============================================================================
// 语义金标准＝zg::triangulateZg（逐字节一致，设计 §2）：
//   d = uL - uR ；|d| >= min_disp（NaN 同拒→nonfinite）
//   Z = -fb/d ；X0 = (uL-cx)*Z/f ；Y0 = (v-cy)*Z/f ；(px,py,pz) = (-X0,-Y0,Z)
//   isfinite → 深度带(开) → X/Y 带(闭) → 点扫描支路（径向取 float 截断值）
//   线号 lid = li & 0xFF ；status = lid | 0x100
// 弃点写全零（status 有效位＝0：host 紧凑据此判保留）；计数原子累加。
// 数值纪律：全程 double；运算一律显式就近舍入内建函数（__dsub_rn/__dmul_rn/
// __ddiv_rn/__dadd_rn/__dsqrt_rn——仓内融合 GPU 件 vfg_math.h 同款先例）＋
// 本 TU -fmad=false；工程全局无 fast-math；double→float 用 __double2float_rn。
// ASCII 字面量纪律沿仓内 .cu 通例。
#include "zg/triangulate/zg_triangulate_gpu_kernel.h"

#include <cstddef>

namespace zg {
namespace zgtri {
namespace {

constexpr int kBlock = 256;

/// 28B 点设备镜像（与 zg::ZgFramePoint 同布局——host 侧 static_assert 钉死）
struct alignas(4) TriPointDev {
    float x, y, z;
    float nx, ny, nz;
    unsigned int status;
};
static_assert(sizeof(TriPointDev) == 28, "TriPointDev must be 28 bytes");

/// 有限性（库无关：x + (-x) 对有限值得 +0，对 Inf/NaN 得 NaN）
__device__ __forceinline__ bool triIsFinite(double x) {
    return __dadd_rn(x, -x) == 0.0;
}

/// cv::Mat::at(i0) 同义寻址（连续/单行/单列/一般四分支同一公式）
__device__ __forceinline__ const unsigned char* triElem(const TriArray& a, int i,
                                                        size_t elem) {
    const int r = i / a.cols;
    const int c = i - r * a.cols;
    return a.data + static_cast<size_t>(r) * a.step +
           static_cast<size_t>(c) * elem;
}

__global__ void triKernel(const TriKParams kp, TriPointDev* __restrict__ dPts,
                          unsigned int* __restrict__ dStats) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kp.count) return;

    TriPointDev fp;
    fp.x = 0.f; fp.y = 0.f; fp.z = 0.f;
    fp.nx = 0.f; fp.ny = 0.f; fp.nz = 0.f;
    fp.status = 0u;

    const float2 l = *reinterpret_cast<const float2*>(
        triElem(kp.left, i, sizeof(float2)));
    const float2 r = *reinterpret_cast<const float2*>(
        triElem(kp.right, i, sizeof(float2)));
    const double uL = static_cast<double>(l.x);
    const double v = static_cast<double>(l.y);
    const double uR = static_cast<double>(r.x);
    const double d = __dsub_rn(uL, uR);

    bool kept = false;
    do {
        if (!(fabs(d) >= kp.min_disparity_px)) {   // NaN or tiny disparity
            atomicAdd(&dStats[kStatNonfinite], 1u);
            break;
        }
        const double Z = __ddiv_rn(-kp.fb, d);
        const double X0 = __ddiv_rn(__dmul_rn(__dsub_rn(uL, kp.cx), Z), kp.f);
        const double Y0 = __ddiv_rn(__dmul_rn(__dsub_rn(v, kp.cy), Z), kp.f);
        const double px = -X0, py = -Y0, pz = Z;
        if (!(triIsFinite(px) && triIsFinite(py) && triIsFinite(pz))) {
            atomicAdd(&dStats[kStatNonfinite], 1u);
            break;
        }
        if (!(pz > kp.depth_lo && pz < kp.depth_hi)) {
            atomicAdd(&dStats[kStatDepthOut], 1u);
            break;
        }
        if (!(px >= kp.x_lo && px <= kp.x_hi)) {
            atomicAdd(&dStats[kStatXyOut], 1u);
            break;
        }
        if (!(py >= kp.y_lo && py <= kp.y_hi)) {
            atomicAdd(&dStats[kStatXyOut], 1u);
            break;
        }
        fp.x = __double2float_rn(px);
        fp.y = __double2float_rn(py);
        fp.z = __double2float_rn(pz);
        if (kp.point_scan) {
            // 点扫描支路：径向 (0,-y,-z) 归一＋入射角门（严格两端）
            const double rn1 = -static_cast<double>(fp.y);
            const double rn2 = -static_cast<double>(fp.z);
            const double m = __dsqrt_rn(
                __dadd_rn(__dmul_rn(rn1, rn1), __dmul_rn(rn2, rn2)));
            if (m > 1e-6) {
                const double dot = __ddiv_rn(rn2, m);
                if (!(dot > kp.incidence_lo && dot < kp.incidence_hi)) {
                    atomicAdd(&dStats[kStatAngleOut], 1u);
                    break;
                }
                fp.nx = 0.f;
                fp.ny = __double2float_rn(__ddiv_rn(rn1, m));
                fp.nz = __double2float_rn(__ddiv_rn(rn2, m));
            } else {
                atomicAdd(&dStats[kStatAngleOut], 1u);
                break;
            }
        } else {
            fp.nx = 0.f; fp.ny = 0.f; fp.nz = 1.f;   // 主路径占位
        }
        unsigned int lid = 0u;
        if (kp.has_lines) {
            const int li = *reinterpret_cast<const int*>(
                triElem(kp.lines, i, sizeof(int)));
            lid = static_cast<unsigned int>(li) & 0xFFu;   // byte0=line id
        }
        fp.status = lid | (1u << 8);                       // byte1=1 valid
        kept = true;
    } while (false);

    dPts[i] = fp;
    if (kept) atomicAdd(&dStats[kStatKept], 1u);
}

}  // namespace

cudaError_t launchTriangulate(const TriKParams& kp, void* dPts,
                              unsigned int* dStats, cudaStream_t stream) {
    if (kp.count <= 0) return cudaSuccess;
    const int blocks = (kp.count + kBlock - 1) / kBlock;
    triKernel<<<blocks, kBlock, 0, stream>>>(
        kp, static_cast<TriPointDev*>(dPts), dStats);
    return cudaGetLastError();
}

}  // namespace zgtri
}  // namespace zg
