// 261128 并入自沙盒 sandbox/sandbox_client_calib/src/camera/eccentricity_compensate.h（客户端标定计算链并入主仓 09：
// 算法与沙盒一致，仅 include 路径/命名空间适配。此后以主仓为准——沙盒 C++ 计算链冻结）
// =============================================================================
// eccentricity_compensate.h -- B2b 偏心偏差补偿（R4A §3.3 离散锥面法）
//
// 机理：椭圆中心 ≠ 圆心投影（典型 0.03~0.16px 系统 bias，R1D）；不补偿会被
//       calibrateCamera 吸收进 K/D。
// 方案：对每姿态每圆点（当前迭代 K/D/rvec/tvec、圆心物点 C、半径 R）：
//   1. 板面标架 n=R·ẑ（板系 e₁,e₂ 即 x/y 轴）
//   2. 圆周采样 Pᵢ=C+R·(cosθᵢ·e₁+sinθᵢ·e₂)，m=24
//   3. projectPoints（含畸变）→ fitEllipse → o_e；projectPoints(C) → o_c
//   4. δ=o_e−o_c；校正观测 c′=观测椭圆中心−δ
// 前向预测接口（δ̂_D）供 R-U02/N-U08 双 oracle 对拍（同一数学对象两种采样密度）。
// =============================================================================
#pragma once

#include "camera_types.h"

#include <opencv2/core.hpp>

#include <vector>

namespace calib {
namespace camera {

// δ̂_D：单圆前向预测（同姿态同圆 m 采样 projectPoints＋fitEllipse）
cv::Point2d predictEccentricDelta(const cv::Matx33d& K, const std::vector<double>& D,
                                  const cv::Vec3d& rvec, const cv::Vec3d& tvec,
                                  cv::Point2d centerBoardMm, double radiusMm, int m = 24);

struct EccViewObs {
    cv::Vec3d rvec, tvec;                       // 当前迭代位姿（calibrateCamera 输出）
    std::vector<cv::Point2f> observed;          // 行主序观测椭圆中心（原始系）
    // 观测须与 BoardDef.boardPoints3D() 行主序一一对应（洞=NaN 剔除由调用方保证）
};

struct EccStats {
    double meanPx = 0.0;
    double p95Px = 0.0;
    double maxPx = 0.0;
    long pointCount = 0;
};

struct EccResult {
    std::vector<std::vector<cv::Point2f>> corrected;  // per view per point（=obs−δ）
    std::vector<std::vector<cv::Point2f>> deltas;     // per view per point δ（留存）
    EccStats stats;
    bool success = false;
    std::string message;
};

// 批量补偿（纯函数三元组契约：K/D/位姿→校正中心）
EccResult compensateEccentricity(const cv::Matx33d& K, const std::vector<double>& D,
                                 const BoardDef& board, const std::vector<EccViewObs>& views,
                                 int m = 24);

}  // namespace camera
}  // namespace calib
