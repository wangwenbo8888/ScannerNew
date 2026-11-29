// 261128 并入自沙盒 sandbox/sandbox_client_calib/src/camera/dot_detector.h（客户端标定计算链并入主仓 09：
// 算法与沙盒一致，仅 include 路径/命名空间适配。此后以主仓为准——沙盒 C++ 计算链冻结）
// dot_detector.h -- M3 图像级圆点检测链（拷贝算子组装：mask→ccl→split→zernike→merge→ellipse_fit）
#pragma once
#include <opencv2/core.hpp>
#include <string>
#include <vector>
#include "calib_types.h"

namespace scal {

struct DotDetectParams {
    int maskThreshold = 80;
    int erodeSize = 5;
    int dilateSize = 3;
    int minArea = 60;
    int maxArea = 200000;
    bool invert = false;      // 渲染器白底黑点 → 检测前反相
    double minLongAxis = 4.0; // 椭圆形状闸（px）
    double zernikeSigma = 1.0;  // zernike 预平滑 σ（检测偏置调优）
};

struct DetectedDot {
    cv::Point2f center;
    double major = 0, minor = 0, angle = 0;
    cv::Rect bbox;
};

struct DotDetectResult {
    bool success = false;
    std::string message;
    std::vector<DetectedDot> dots;   // 顺序 = 连通域顺序（任意）
    double maskRatio = 0.0;          // 帧类分离带统计（A-10 留存）
    // 供 conic 链复用：每检测点的亚像素边缘组（大图坐标，任意序与 dots 对齐）
    std::vector<std::vector<calib::EdgePoint>> edgeGroups;
};

DotDetectResult detectDots(const cv::Mat& gray8u, const DotDetectParams& p = {});

// ---------------------------------------------------------------------------
// 261123 亚像素中心细化：blob 质心 → 局部 Otsu＋轮廓＋椭圆拟合（~0.1px 精度）。
// 工厂 ZernikeEdge＋EllipseFit 链的轻量替代——numberBoard 已解决"找点"，
// 此处只做"提精度"。对每个近似中心取局部 ROI、二值化、取最近轮廓、拟合椭圆。
// 失败的点保留原质心（不剔除——校准链容忍少量次优点）。
//   gray: 原始灰度图（CV_8UC1）
//   centers: numberBoard 输出的 blob 质心（近似中心）
//   radiusPx: 圆点在该帧的预计半径（像素；spec.dotRadiusMm × fx / distMm）
// 返回：细化后的中心（与输入一一对应；失败的点＝原值）
// ---------------------------------------------------------------------------
std::vector<cv::Point2f> refineDotCenters(const cv::Mat& gray,
                                          const std::vector<cv::Point2f>& centers,
                                          double radiusPx);

}  // namespace scal
