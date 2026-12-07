#pragma once
// ============================================================================
// fc_tv_image.h — 激光线主方向角（图像判 T/V 管号的候选特征；纯 OpenCV CPU，可单测）
//
// 261207 离线可行性（Python 原型，沙盒 newcal05 的 243 帧已查实管号）：T 管帧主方向角
// −74°~−56°、V 管帧 +45°~+59°，两类间隔 102°，全部分对——T/V 两管的线方向近似镜像，
// 是管子自身的属性，与工件形状、丢帧、历史都无关。本文件把该特征固化为 C++，用途
// 仅一处：T/V 管号诊断的第三个独立估计（只记录，不改行为）。真机上是否对各种工件
// 都稳，要靠诊断数据说话——当前证据只来自一个场景。
//
// 算法（与原型逐步一致，沙盒两帧可复现原型数值）：
//   1. 高斯模糊 σ=2（8 位）压噪
//   2. Sobel 3×3（CV_16S）求 gx、gy
//   3. 只在亮像素（gray > thr）上累加结构张量 Jxx=Σgx²、Jyy=Σgy²、Jxy=Σgx·gy
//   4. theta = ½·atan2(2Jxy, Jxx−Jyy)（度；图像坐标 x 右 y 下——即梯度主方向，
//      与线的方向相差 90°；T 帧 ≈ −60°、V 帧 ≈ +46°）
//      coherence = √((Jxx−Jyy)²+4Jxy²)/(Jxx+Jyy) ∈ [0,1]：方向一致性＝把握程度
//   5. 亮像素数 < minPx（或亮区无梯度）＝无效（valid=false）
//
// 降采样不可行：激光线只有 4~7 px 宽，1/4 分辨率面积平均后线被抹平，原型实测准确率
// 掉到 91.7%。必须全分辨率算——单线程约 10~20 ms/帧，**不得放在算子链线程上同步算**
//（帧周期 7.7 ms），由后台低优先级线程算（fc_tv_img_worker.h）。
// 纯函数、无共享状态：任意线程可调。
// ============================================================================
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>   // GaussianBlur / Sobel
#include <cmath>
#include <cstdint>

namespace scr {
namespace fc {

struct TvImageOrientation {
    double thetaDeg = 0.0;   // 主方向角（度）：负≈T 左斜（≈−60°）、正≈V 右斜（≈+46°）
    int brightPx = 0;        // 亮像素数（gray > thr）
    double coherence = 0.0;  // 方向一致性 [0,1]——低＝把握不足
    bool valid = false;      // brightPx >= minPx 且亮区有梯度
};

inline TvImageOrientation tvLineOrientation(const cv::Mat& gray, int thr = 200, int minPx = 200) {
    TvImageOrientation o;
    CV_Assert(gray.type() == CV_8UC1 && !gray.empty());
    cv::Mat bl, gx, gy;
    cv::GaussianBlur(gray, bl, cv::Size(), 2.0);
    cv::Sobel(bl, gx, CV_16S, 1, 0, 3);
    cv::Sobel(bl, gy, CV_16S, 0, 1, 3);
    int64_t jxx = 0, jyy = 0, jxy = 0;
    int npx = 0;
    for (int y = 0; y < gray.rows; ++y) {
        const uint8_t* g = gray.ptr<uint8_t>(y);
        const int16_t* px = gx.ptr<int16_t>(y);
        const int16_t* py = gy.ptr<int16_t>(y);
        for (int x = 0; x < gray.cols; ++x) {
            if (g[x] <= thr) continue;
            const int64_t a = px[x], b = py[x];
            jxx += a * a;
            jyy += b * b;
            jxy += a * b;
            ++npx;
        }
    }
    o.brightPx = npx;
    const double trace = static_cast<double>(jxx + jyy);
    if (npx < minPx || trace <= 0.0) return o;   // 亮像素太少／亮区完全平坦：无方向信息
    const double dxx = static_cast<double>(jxx - jyy);
    const double dxy = 2.0 * static_cast<double>(jxy);
    o.thetaDeg = 0.5 * std::atan2(dxy, dxx) * (180.0 / CV_PI);
    o.coherence = std::sqrt(dxx * dxx + dxy * dxy) / trace;
    o.valid = true;
    return o;
}

} // namespace fc
} // namespace scr
