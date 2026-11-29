// 261128 并入自沙盒 sandbox/sandbox_client_calib/src/renderer/distortion.cpp（客户端标定计算链并入主仓 09：
// 算法与沙盒一致，仅 include 路径/命名空间适配。此后以主仓为准——沙盒 C++ 计算链冻结）
// =============================================================================
// distortion.cpp -- 前向畸变（OpenCV 5 系数同式）＋逆畸变迭代解 D⁻¹（A-03 核心）
//
// R4B §1.2 步骤②：output(u) = ①(f·D⁻¹(x_u)+p)——物理前向是 D，渲染采样方向取 D⁻¹。
// 牛顿迭代（解析雅可比，对称阵）；收敛判据用像素域残差；未收敛按越界处理。
// 接口断言（测试侧 R-U01）：|D(D⁻¹(x))−x| < 1e-12px；D ≡ cv::projectPoints 畸变项。
// =============================================================================
#include "distortion.h"

#include <cmath>

namespace calib {
namespace laser {
using scal::CameraIntrinsics;  // 类型来自 09 client（并入适配）

namespace {

struct Coeffs {
    double k1 = 0, k2 = 0, p1 = 0, p2 = 0, k3 = 0;
};

inline Coeffs coeffsOf(const CameraIntrinsics& K) {
    Coeffs c;
    if (K.dist.size() > 0) c.k1 = K.dist[0];
    if (K.dist.size() > 1) c.k2 = K.dist[1];
    if (K.dist.size() > 2) c.p1 = K.dist[2];
    if (K.dist.size() > 3) c.p2 = K.dist[3];
    if (K.dist.size() > 4) c.k3 = K.dist[4];
    return c;
}

}  // namespace

cv::Point2d distortNormalized(const CameraIntrinsics& K, cv::Point2d xn) {
    const Coeffs c = coeffsOf(K);
    const double x = xn.x, y = xn.y;
    const double r2 = x * x + y * y;
    const double rad = 1.0 + c.k1 * r2 + c.k2 * r2 * r2 + c.k3 * r2 * r2 * r2;
    return {x * rad + 2.0 * c.p1 * x * y + c.p2 * (r2 + 2.0 * x * x),
            y * rad + c.p1 * (r2 + 2.0 * y * y) + 2.0 * c.p2 * x * y};
}

cv::Point2d distortPixel(const CameraIntrinsics& K, cv::Point2d idealPx) {
    const cv::Point2d xn((idealPx.x - K.cx) / K.fx, (idealPx.y - K.cy) / K.fy);
    const cv::Point2d d = distortNormalized(K, xn);
    return {K.fx * d.x + K.cx, K.fy * d.y + K.cy};
}

bool undistortPixel(const CameraIntrinsics& K, cv::Point2d distortedPx, cv::Point2d& idealPx,
                    double tolPx, int maxIter) {
    const Coeffs c = coeffsOf(K);
    const cv::Point2d xd((distortedPx.x - K.cx) / K.fx, (distortedPx.y - K.cy) / K.fy);

    // 初值 x_u⁰ = x_d；f(x)=distort(x)−x_d；牛顿步 Δ=−J⁻¹f
    double x = xd.x, y = xd.y;
    const double pxScale = 0.5 * (std::abs(K.fx) + std::abs(K.fy));
    double bestRes = 1e300;
    double bestX = x, bestY = y;

    for (int it = 0; it < maxIter; ++it) {
        const double r2 = x * x + y * y;
        const double rad = 1.0 + c.k1 * r2 + c.k2 * r2 * r2 + c.k3 * r2 * r2 * r2;
        const double g = 2.0 * c.k1 + 4.0 * c.k2 * r2 + 6.0 * c.k3 * r2 * r2;  // ∂rad/∂r²·r²…
        const double fx0 = x * rad + 2.0 * c.p1 * x * y + c.p2 * (r2 + 2.0 * x * x) - xd.x;
        const double fy0 = y * rad + c.p1 * (r2 + 2.0 * y * y) + 2.0 * c.p2 * x * y - xd.y;

        const double resPx = std::hypot(fx0, fy0) * pxScale;
        if (resPx < bestRes) {
            bestRes = resPx;
            bestX = x;
            bestY = y;
        }
        if (resPx < tolPx) break;

        // 对称雅可比
        const double J00 = rad + x * x * g + 2.0 * c.p1 * y + 6.0 * c.p2 * x;
        const double J01 = x * y * g + 2.0 * c.p1 * x + 2.0 * c.p2 * y;
        const double J11 = rad + y * y * g + 6.0 * c.p1 * y + 2.0 * c.p2 * x;
        const double det = J00 * J11 - J01 * J01;
        if (std::abs(det) < 1e-300) return false;  // 奇异（极端畸变区）→越界处理
        const double dx = (-J11 * fx0 + J01 * fy0) / det;
        const double dy = (J01 * fx0 - J00 * fy0) / det;
        const double step = std::hypot(dx, dy);
        x += dx;
        y += dy;
        if (step < 1e-17) break;  // 双精度步长地板
    }

    // 机器精度地板保护：牛顿已达步长地板时残差 ~eps·f（~2e-13px），仍视为收敛
    const double accept = std::max(tolPx, 8.0 * 2.220446049250313e-16 * pxScale);
    if (bestRes < accept) {
        idealPx = {K.fx * bestX + K.cx, K.fy * bestY + K.cy};
        return true;
    }
    return false;
}

}  // namespace laser
}  // namespace calib
