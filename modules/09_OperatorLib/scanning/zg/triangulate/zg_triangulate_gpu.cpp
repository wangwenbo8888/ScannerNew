// ============================================================================
// zg_triangulate_gpu.cpp — Z1 GPU 算子 host 编排（pimpl；设备工作经发射器）
// ============================================================================
// 单帧管线（NULL 流；输入在上游已同步）：清零统计 → K1 → 两次异步 D2H
// （统计＋全部候选点 28B x N）→ 一次同步 → host 按有效位保序紧凑进 out。
// 缓冲 grow-only（设备＋pinned host——WDDM 下分页锁定分配贵，帧间复用），
// 稳态零分配。设备侧不做紧凑（省一次同步；host 紧凑 3 万点约 0.1ms）。
// 错误纪律：cudaOk 失败/输入非法＝fail()（log＋粘性）；后续 run 拒载返回
// false。不静默回退 CPU。ASCII 字面量纪律沿仓内通例。
#include "zg/triangulate/zg_triangulate_gpu.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>

#include <opencv2/core/cuda.hpp>

#include "common/calib_logging.h"
#include "zg/triangulate/zg_triangulate_gpu_kernel.h"

CALIB_DEFINE_LOG_TAG(09, ZgTriGpu)

namespace zg {
namespace {

constexpr size_t kPointBytes = sizeof(ZgFramePoint);   // 28（zg_types.h static_assert）
static_assert(kPointBytes == 28, "ZgFramePoint must be 28 bytes");

bool cudaOk(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        CALIB_LOG_ERROR("{}: {}", what, cudaGetErrorString(e));
        return false;
    }
    return true;
}

/// GpuMat → 内核数组描述（零拷贝视图；count 个元素须在场）
bool describe(const cv::cuda::GpuMat& m, int expectType, int count,
              const char* who, zgtri::TriArray* a) {
    if (m.empty() || m.type() != expectType ||
        static_cast<long long>(m.rows) * m.cols < count) {
        CALIB_LOG_ERROR(
            "ZgTriangulateGpu: {} must hold >= {} elements of type {}, "
            "got {} x {} type {}",
            who, count, expectType, m.rows, m.cols, m.type());
        return false;
    }
    a->data = m.ptr();
    a->step = m.step;
    a->cols = m.cols;
    return true;
}

}  // namespace

struct ZgTriangulateGpu::Impl {
    zgtri::TriKParams kp{};          // host 预算后的入参（count/lines 每帧填）
    void* dPts = nullptr;            // 28B x capPts（设备候选点）
    unsigned int* dStats = nullptr;  // kStatCount（设备统计）
    unsigned char* hPts = nullptr;   // pinned 28B x capPts
    unsigned int* hStats = nullptr;  // pinned kStatCount
    size_t capPts = 0;
    unsigned int err = 0;            // 粘性门（0＝健康）

    ~Impl() {
        // 释放路径检错（失败＝log 不抛——析构 noexcept 语境；仓内 dtor 纪律）
        if (dPts) cudaOk(cudaFree(dPts), "dtor free dPts");
        if (dStats) cudaOk(cudaFree(dStats), "dtor free dStats");
        if (hPts) cudaOk(cudaFreeHost(hPts), "dtor free pinned hPts");
        if (hStats) cudaOk(cudaFreeHost(hStats), "dtor free pinned hStats");
    }

    /// 粘性失败：what 非空时 log（细节已由 cudaOk/describe 打过则传 nullptr
    /// 免重复）＋置错位＋返回 false
    bool fail(const char* what) {
        if (what && *what)
            CALIB_LOG_ERROR("ZgTriangulateGpu: {}", what);
        err = 1;
        return false;
    }

    /// grow-only 扩容（设备＋pinned 成对；失败＝清理半成品＋false——细节已 log）
    bool ensure(int n) {
        if (capPts >= static_cast<size_t>(n)) return true;
        const size_t newCap =
            std::max<size_t>(static_cast<size_t>(n), capPts * 2);
        void* nd = nullptr;
        unsigned int* ns = nullptr;
        unsigned char* nh = nullptr;
        unsigned int* nhs = nullptr;
        const bool ok =
            cudaOk(cudaMalloc(&nd, kPointBytes * newCap), "dPts alloc") &&
            cudaOk(cudaMalloc(reinterpret_cast<void**>(&ns),
                              zgtri::kTriStatBytes), "dStats alloc") &&
            cudaOk(cudaHostAlloc(reinterpret_cast<void**>(&nh),
                                 kPointBytes * newCap, cudaHostAllocDefault),
                   "pinned hPts alloc") &&
            cudaOk(cudaHostAlloc(reinterpret_cast<void**>(&nhs),
                                 zgtri::kTriStatBytes, cudaHostAllocDefault),
                   "pinned hStats alloc");
        if (!ok) {
            if (nd) cudaFree(nd);
            if (ns) cudaFree(ns);
            if (nh) cudaFreeHost(nh);
            if (nhs) cudaFreeHost(nhs);
            return false;
        }
        // 旧区释放（新区已就绪；释放失败仅 log）
        if (dPts) cudaOk(cudaFree(dPts), "free old dPts");
        if (dStats) cudaOk(cudaFree(dStats), "free old dStats");
        if (hPts) cudaOk(cudaFreeHost(hPts), "free old pinned hPts");
        if (hStats) cudaOk(cudaFreeHost(hStats), "free old pinned hStats");
        dPts = nd; dStats = ns; hPts = nh; hStats = nhs;
        capPts = newCap;
        return true;
    }
};

ZgTriangulateGpu::ZgTriangulateGpu(const ZgTriangulateParams& p)
    : impl_(new Impl) {
    // b_eff / fb 同式预算（与 triangulateZg 同源同序——kernel 不重算）
    const double b_eff =
        (p.temp_c < 200.0)
            ? p.b_mm * (1.0 + (p.temp_c - p.temp_ref_c) *
                                p.temp_coef_per_mille / 1000.0)
            : p.b_mm;
    zgtri::TriKParams& kp = impl_->kp;
    kp.fb = p.f * b_eff;
    kp.f = p.f; kp.cx = p.cx; kp.cy = p.cy;
    kp.depth_lo = p.depth_lo; kp.depth_hi = p.depth_hi;
    kp.x_lo = p.x_lo; kp.x_hi = p.x_hi;
    kp.y_lo = p.y_lo; kp.y_hi = p.y_hi;
    kp.incidence_lo = p.incidence_lo; kp.incidence_hi = p.incidence_hi;
    kp.min_disparity_px = p.min_disparity_px;
    kp.point_scan = p.point_scan_mode ? 1 : 0;
    kp.has_lines = 0;
    kp.count = 0;
}

ZgTriangulateGpu::~ZgTriangulateGpu() = default;

bool ZgTriangulateGpu::run(const cv::cuda::GpuMat& dLeft,
                           const cv::cuda::GpuMat& dRight,
                           const cv::cuda::GpuMat* dLineIds, int count,
                           std::vector<ZgFramePoint>& out,
                           ZgTriangulateStats& st) {
    st = ZgTriangulateStats{};
    out.clear();
    if (!impl_->err && count < 0) impl_->fail("count < 0");
    if (impl_->err) return false;
    st.n_input = count;
    if (count == 0) return true;   // 空帧成功（不触碰缓冲）

    zgtri::TriKParams kp = impl_->kp;
    if (!describe(dLeft, CV_32FC2, count, "left", &kp.left) ||
        !describe(dRight, CV_32FC2, count, "right", &kp.right)) {
        return impl_->fail(nullptr);
    }
    kp.has_lines = (dLineIds != nullptr) ? 1 : 0;
    if (kp.has_lines &&
        !describe(*dLineIds, CV_32SC1, count, "lineIds", &kp.lines)) {
        return impl_->fail(nullptr);
    }
    kp.count = count;
    if (!impl_->ensure(count)) return impl_->fail(nullptr);
    const size_t ptsBytes = kPointBytes * static_cast<size_t>(count);

    if (!cudaOk(cudaMemsetAsync(impl_->dStats, 0, zgtri::kTriStatBytes, 0),
                "stats clear")) {
        return impl_->fail(nullptr);
    }
    if (!cudaOk(zgtri::launchTriangulate(kp, impl_->dPts, impl_->dStats, 0),
                "kernel launch")) {
        return impl_->fail(nullptr);
    }
    if (!cudaOk(cudaMemcpyAsync(impl_->hStats, impl_->dStats,
                                zgtri::kTriStatBytes,
                                cudaMemcpyDeviceToHost, 0),
                "stats D2H")) {
        return impl_->fail(nullptr);
    }
    if (!cudaOk(cudaMemcpyAsync(impl_->hPts, impl_->dPts, ptsBytes,
                                cudaMemcpyDeviceToHost, 0),
                "points D2H")) {
        return impl_->fail(nullptr);
    }
    if (!cudaOk(cudaStreamSynchronize(0), "stream sync")) {
        return impl_->fail(nullptr);
    }

    // 统计回填＋保序紧凑（有效位＝status bit 8）
    const unsigned int* s = impl_->hStats;
    st.n_kept = static_cast<int>(s[zgtri::kStatKept]);
    st.n_depth_out = static_cast<int>(s[zgtri::kStatDepthOut]);
    st.n_xy_out = static_cast<int>(s[zgtri::kStatXyOut]);
    st.n_nonfinite = static_cast<int>(s[zgtri::kStatNonfinite]);
    st.n_angle_out = static_cast<int>(s[zgtri::kStatAngleOut]);
    out.assign(static_cast<size_t>(st.n_kept), ZgFramePoint{});
    const auto* src = reinterpret_cast<const ZgFramePoint*>(impl_->hPts);
    size_t w = 0;
    for (int i = 0; i < count; ++i) {
        if (src[i].status & 0x100u) out[w++] = src[i];   // byte1=1 valid
    }
    return true;   // w == st.n_kept（同一内核同一判据）
}

bool ZgTriangulateGpu::healthy() const { return impl_->err == 0; }

}  // namespace zg
