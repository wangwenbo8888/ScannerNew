// distortion.h -- 前向畸变（OpenCV 5 系数同式）＋逆畸变迭代解 D⁻¹（板门控 K0 理想像面路线用）
// 261128 并入自沙盒 src/renderer/distortion.cpp（渲染器本体不入库——计算链只用这两个函数）
#pragma once
#include "calibration/client/client_calib_types.h"

#include <opencv2/core.hpp>

namespace calib {
namespace laser {

cv::Point2d distortNormalized(const scal::CameraIntrinsics& K, cv::Point2d xn);
cv::Point2d distortPixel(const scal::CameraIntrinsics& K, cv::Point2d idealPx);
// 返回 false=未收敛；tolPx 像素域残差阈值
bool undistortPixel(const scal::CameraIntrinsics& K, cv::Point2d distortedPx,
                    cv::Point2d& idealPx, double tolPx = 1e-13, int maxIter = 20);

}  // namespace laser
}  // namespace calib
