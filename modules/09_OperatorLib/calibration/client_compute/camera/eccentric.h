// 261128 并入自沙盒 sandbox/sandbox_client_calib/src/camera/eccentric.h（客户端标定计算链并入主仓 09：
// 算法与沙盒一致，仅 include 路径/命名空间适配。此后以主仓为准——沙盒 C++ 计算链冻结）
// eccentric.h -- M3 偏心偏差补偿（迭代解析校正：估计位姿下投影真实圆心，A-11 前向模型口径）
#pragma once
#include <opencv2/core.hpp>
#include <vector>

namespace scal {

// 单点真值中心投影（全模型）——补偿算子的原子操作
cv::Point2f projectTrueCenter(const cv::Point3f& objBoard, const cv::Mat& rvec, const cv::Mat& tvec,
                              const cv::Mat& K, const cv::Mat& D);

// 逐视图补偿（前向模型口径）：预测每个圆的偏心偏差 δ̂=椭圆中心−真实圆心投影，从【原始检测】中减去
// —— 不能直接用"模型投影真实圆心"替代检测点：那是自证固定点（round2 完美复现 round1，补偿失效）
std::vector<std::vector<cv::Point2f>> eccentricCorrectedCenters(
    const std::vector<std::vector<cv::Point2f>>& rawPerView,
    const std::vector<std::vector<cv::Point3f>>& objPerView,  // 圆心（板系 z=0）
    double dotRadiusMm,
    const std::vector<cv::Mat>& rvecs, const std::vector<cv::Mat>& tvecs,
    const cv::Mat& K, const cv::Mat& D, int samples = 48);

}  // namespace scal
