// 261128 并入自沙盒 sandbox/sandbox_client_calib/src/camera/eccentric.cpp（客户端标定计算链并入主仓 09：
// 算法与沙盒一致，仅 include 路径/命名空间适配。此后以主仓为准——沙盒 C++ 计算链冻结）
// eccentric.cpp
#include "eccentric.h"
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

cv::Point2f scal::projectTrueCenter(const cv::Point3f& objBoard, const cv::Mat& rvec, const cv::Mat& tvec,
                                    const cv::Mat& K, const cv::Mat& D) {
    std::vector<cv::Point3f> o{objBoard};
    std::vector<cv::Point2f> p;
    cv::projectPoints(o, rvec, tvec, K, D, p);
    return p.empty() ? cv::Point2f() : p.front();
}

std::vector<std::vector<cv::Point2f>> scal::eccentricCorrectedCenters(
    const std::vector<std::vector<cv::Point2f>>& rawPerView,
    const std::vector<std::vector<cv::Point3f>>& objPerView,
    double dotRadiusMm,
    const std::vector<cv::Mat>& rvecs, const std::vector<cv::Mat>& tvecs,
    const cv::Mat& K, const cv::Mat& D, int samples) {
    std::vector<std::vector<cv::Point2f>> out(rawPerView.size());
    for (size_t v = 0; v < rawPerView.size(); ++v) {
        if (v >= rvecs.size() || v >= tvecs.size()) break;
        const auto& raw = rawPerView[v];
        const auto& obj = objPerView[v];
        std::vector<cv::Point2f> corrected(raw.size());
        for (size_t i = 0; i < raw.size() && i < obj.size(); ++i) {
            // 圆边界（板系）→ 全模型投影 → 拟合椭圆中心 − 真实圆心投影 = δ̂
            std::vector<cv::Point3f> ring;
            ring.reserve(samples);
            for (int s = 0; s < samples; ++s) {
                double a = 2.0 * CV_PI * s / samples;
                ring.emplace_back(obj[i].x + (float)(dotRadiusMm * std::cos(a)),
                                  obj[i].y + (float)(dotRadiusMm * std::sin(a)), 0.f);
            }
            std::vector<cv::Point2f> ringProj;
            cv::projectPoints(ring, rvecs[v], tvecs[v], K, D, ringProj);
            std::vector<cv::Point2f> ring2f(ringProj.begin(), ringProj.end());
            cv::RotatedRect ell = cv::fitEllipse(ring2f);
            cv::Point2f cProj = projectTrueCenter(obj[i], rvecs[v], tvecs[v], K, D);
            double dx = ell.center.x - cProj.x, dy = ell.center.y - cProj.y;
            corrected[i] = cv::Point2f((float)(raw[i].x - dx), (float)(raw[i].y - dy));
        }
        out[v] = std::move(corrected);
    }
    return out;
}
