// 261128 并入自沙盒 sandbox/sandbox_client_calib/src/camera/eccentricity_compensate.cpp（客户端标定计算链并入主仓 09：
// 算法与沙盒一致，仅 include 路径/命名空间适配。此后以主仓为准——沙盒 C++ 计算链冻结）
// =============================================================================
// eccentricity_compensate.cpp -- B2b 偏心补偿实现（§3.3 离散锥面法）
//
// projectPoints 隐式含畸变（补偿与 D 解耦）；fitEllipse 对精确二次曲线与采样
// 疏密无关（R3A 裁决确认）——m=24 与渲染器 512 点 oracle 中心差 ≤1e-3px。
// =============================================================================
#include "eccentricity_compensate.h"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <numeric>

namespace calib {
namespace camera {

cv::Point2d predictEccentricDelta(const cv::Matx33d& K, const std::vector<double>& D,
                                  const cv::Vec3d& rvec, const cv::Vec3d& tvec,
                                  cv::Point2d centerBoardMm, double radiusMm, int m) {
    cv::Mat Km(K);
    cv::Mat Dm = cv::Mat::zeros(1, 5, CV_64F);
    if (!D.empty()) {
        Dm = cv::Mat(1, static_cast<int>(D.size()), CV_64F);
        for (size_t i = 0; i < D.size(); ++i) Dm.at<double>(static_cast<int>(i)) = D[i];
    }
    // 圆周采样（板系 z=0 平面）
    std::vector<cv::Point3f> ring;
    ring.reserve(static_cast<size_t>(m) + 1);
    for (int i = 0; i < m; ++i) {
        double th = 2.0 * CV_PI * i / m;
        ring.emplace_back(static_cast<float>(centerBoardMm.x + radiusMm * std::cos(th)),
                          static_cast<float>(centerBoardMm.y + radiusMm * std::sin(th)), 0.0f);
    }
    std::vector<cv::Point3f> ctr = {cv::Point3f(static_cast<float>(centerBoardMm.x),
                                                static_cast<float>(centerBoardMm.y), 0.0f)};
    cv::Mat rv(3, 1, CV_64F), tv(3, 1, CV_64F);
    for (int i = 0; i < 3; ++i) {
        rv.at<double>(i) = rvec(i);
        tv.at<double>(i) = tvec(i);
    }
    std::vector<cv::Point2f> ringProj, ctrProj;
    cv::projectPoints(ring, rv, tv, Km, Dm, ringProj);
    cv::projectPoints(ctr, rv, tv, Km, Dm, ctrProj);
    cv::RotatedRect ell = cv::fitEllipse(ringProj);
    return cv::Point2d(ell.center.x - ctrProj[0].x, ell.center.y - ctrProj[0].y);
}

EccResult compensateEccentricity(const cv::Matx33d& K, const std::vector<double>& D,
                                 const BoardDef& board, const std::vector<EccViewObs>& views,
                                 int m) {
    EccResult out;
    const auto obj = board.boardPoints3D();
    out.corrected.reserve(views.size());
    out.deltas.reserve(views.size());
    std::vector<double> mag;
    for (auto& v : views) {
        if (v.observed.size() != obj.size()) {
            out.message = "view observed size != board point count";
            return out;
        }
        std::vector<cv::Point2f> corr(obj.size());
        std::vector<cv::Point2f> del(obj.size());
        for (size_t i = 0; i < obj.size(); ++i) {
            cv::Point2d d = predictEccentricDelta(
                K, D, v.rvec, v.tvec,
                cv::Point2d(obj[i].x, obj[i].y), board.radiusMm(), m);
            del[i] = cv::Point2f(static_cast<float>(d.x), static_cast<float>(d.y));
            corr[i] = cv::Point2f(v.observed[i].x - del[i].x, v.observed[i].y - del[i].y);
            mag.push_back(std::hypot(d.x, d.y));
        }
        out.corrected.push_back(std::move(corr));
        out.deltas.push_back(std::move(del));
    }
    if (!mag.empty()) {
        std::sort(mag.begin(), mag.end());
        out.stats.meanPx =
            std::accumulate(mag.begin(), mag.end(), 0.0) / static_cast<double>(mag.size());
        out.stats.p95Px = mag[std::min(mag.size() - 1, static_cast<size_t>(0.95 * (mag.size() - 1)))];
        out.stats.maxPx = mag.back();
        out.stats.pointCount = static_cast<long>(mag.size());
    }
    out.success = true;
    return out;
}

}  // namespace camera
}  // namespace calib
