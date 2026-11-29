// 261128 并入自沙盒 sandbox/sandbox_client_calib/src/camera/dot_detector.cpp（客户端标定计算链并入主仓 09：
// 算法与沙盒一致，仅 include 路径/命名空间适配。此后以主仓为准——沙盒 C++ 计算链冻结）
// dot_detector.cpp
#include "dot_detector.h"

#include <opencv2/core/cuda.hpp>
#include <opencv2/imgproc.hpp>   // 261123 refineDotCenters：threshold/findContours/fitEllipse
#include "mask_extract_cuda.h"
#include "region_analyze_cuda.h"
#include "image_split_cpu.h"
#include "zernike_edge_cpu.h"
#include "image_merge_cpu.h"
#include "ellipse_fit_cpu.h"

scal::DotDetectResult scal::detectDots(const cv::Mat& gray8u, const DotDetectParams& p) {
    DotDetectResult res;
    // 极性自适应：白底黑点（渲染器口径）自动反相；黑底亮点（真实相机口径）直通
    // 261121 修复：旧写法 `cv::Mat gray = gray8u; bitwise_not(gray8u, gray)` 中 dst 与
    // src 同缓冲（别名）＝就地反转——调用方帧被静默污染（marker 帧留存消费时暴露：
    // 白底黑点帧变黑底亮点帧，numberBoard OTSU_INV 全底成单块）。反相走独立缓冲。
    cv::Mat gray;
    bool invert = p.invert || (gray8u.empty() ? false : cv::mean(gray8u)[0] > 127.0);
    if (invert) cv::bitwise_not(gray8u, gray);
    else gray = gray8u;

    calib::MaskExtractParams mp;
    mp.threshold = p.maskThreshold;
    mp.erodeSize = p.erodeSize;
    mp.laserDilateSize = p.dilateSize;
    // R6批1: factory HEAD MaskExtractParams 已删 minArea/maxArea(小域过滤移至 ccl 侧)
    calib::MaskExtractCUDA maskOp(mp);
    cv::cuda::Stream stream;
    auto m = maskOp.Execute(gray, stream);
    if (!m.success || !m.d_cleanedMask) { res.message = "mask: " + m.message; return res; }

    calib::RegionAnalyzerParams rp;
    rp.minArea = p.minArea;
    rp.maxArea = p.maxArea;
    calib::RegionAnalyzerCUDA cclOp(rp);
    auto c = cclOp.Execute(m.d_cleanedMask, stream);
    if (!c.success) { res.message = "ccl: " + c.message; return res; }
    stream.waitForCompletion();
    // maskRatio：非零占比（帧类分离带）
    {
        cv::Mat hmask;
        m.d_cleanedMask->download(hmask);
        if (!hmask.empty()) {
            double nz = cv::countNonZero(hmask);
            res.maskRatio = nz / (hmask.rows * (double)hmask.cols);
        }
    }
    if (c.components.empty()) { res.message = "no components"; return res; }

    std::vector<cv::Rect> rects = c.toRectList();
    calib::ImageSplitCPU splitOp;
    auto sp = splitOp.Execute(gray, rects);
    if (!sp.success || sp.splitCount <= 0) { res.message = "split: " + sp.message; return res; }

    calib::ZernikeEdgeCPU zernOp;
    {  // 预平滑 σ 可调（默认 1.0；调优档经 DotDetectParams 注入）
        calib::ZernikeEdgeCPUParams zp;
        zp.gaussianSigma = p.zernikeSigma;
        zernOp.SetParams(zp);
    }
    std::vector<std::vector<calib::EdgePoint>> perSub;
    for (int k = 0; k < sp.splitCount; ++k) {
        auto z = zernOp.Execute(sp.splitImages[k]);
        if (!z.success || z.edgePoints.empty()) { perSub.push_back({}); continue; }
        perSub.push_back(std::move(z.edgePoints));
    }
    calib::ImageMergeCPU mergeOp;
    auto mg = mergeOp.Execute(perSub, rects);
    if (!mg.success || mg.mergedEdgeCount <= 0) { res.message = "merge: " + mg.message; return res; }

    calib::EllipseFitCPUParams ep;
    ep.minLongAxis = p.minLongAxis;
    ep.outputInliersOnly = false;
    calib::EllipseFitCPU fitOp(ep);
    auto groups = mg.splitByGroup();
    for (int k = 0; k < mg.groupCount; ++k) {
        if (k >= (int)groups.size() || groups[k].empty()) continue;
        auto f = fitOp.Execute(groups[k]);
        if (!f.success) continue;  // 坏点剔除（弧不全/形状闸）——空洞化，不进后续
        DetectedDot d;
        d.center = cv::Point2f(static_cast<float>(f.centerX), static_cast<float>(f.centerY));
        d.major = f.majorAxis; d.minor = f.minorAxis; d.angle = f.angle;
        if (k < (int)rects.size()) d.bbox = rects[k];
        res.dots.push_back(d);
        res.edgeGroups.push_back(groups[k]);
    }
    if (res.dots.size() < 6) { res.message = "too few dots: " + std::to_string(res.dots.size()); return res; }
    res.success = true;
    return res;
}

// ---------------------------------------------------------------------------
// 261123 亚像素中心细化（工厂 ZernikeEdge＋EllipseFit 的轻量替代）
// ---------------------------------------------------------------------------
std::vector<cv::Point2f> scal::refineDotCenters(const cv::Mat& gray,
                                          const std::vector<cv::Point2f>& centers,
                                          double radiusPx) {
    std::vector<cv::Point2f> refined = centers;   // 缺省＝原值（失败保底）
    if (gray.empty() || centers.empty() || radiusPx < 3.0) return refined;

    const int roiR = std::max(8, (int)std::ceil(radiusPx * 2.0));
    const double minContourArea = 3.14159 * radiusPx * radiusPx * 0.3;   // ≥30% 预计面积

    for (size_t i = 0; i < centers.size(); ++i) {
        const int x0 = std::max(0, (int)centers[i].x - roiR);
        const int y0 = std::max(0, (int)centers[i].y - roiR);
        const int x1 = std::min(gray.cols, (int)centers[i].x + roiR);
        const int y1 = std::min(gray.rows, (int)centers[i].y + roiR);
        if (x1 - x0 < 8 || y1 - y0 < 8) continue;   // ROI 太小（贴边点）

        const cv::Mat roi = gray(cv::Rect(x0, y0, x1 - x0, y1 - y0));

        // 局部 Otsu 二值化（亮/暗自适应）
        cv::Mat bin;
        cv::threshold(roi, bin, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);

        // 轮廓检测
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(bin, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
        if (contours.empty()) continue;

        // 取面积≥30% 预计且离中心最近的轮廓
        int best = -1;
        double bestDist = 1e300;
        for (size_t c = 0; c < contours.size(); ++c) {
            const double area = cv::contourArea(contours[c]);
            if (area < minContourArea) continue;
            const cv::Moments m = cv::moments(contours[c]);
            if (m.m00 < 1) continue;
            const double cx = m.m10 / m.m00;
            const double cy = m.m01 / m.m00;
            const double dx = cx - (centers[i].x - x0);
            const double dy = cy - (centers[i].y - y0);
            const double dist = std::sqrt(dx * dx + dy * dy);
            if (dist < bestDist) { bestDist = dist; best = (int)c; }
        }
        if (best < 0) continue;

        // 椭圆拟合（cv::fitEllipse ≥5 点）
        if (contours[best].size() < 5) continue;
        const cv::RotatedRect ell = cv::fitEllipse(contours[best]);
        refined[i] = cv::Point2f(
            (float)(x0 + ell.center.x), (float)(y0 + ell.center.y));
    }
    return refined;
}
