// 261128 并入自沙盒 sandbox/sandbox_client_calib/src/laser/pjc_wrapper.h（客户端标定计算链并入主仓 09：
// 算法与沙盒一致，仅 include 路径/命名空间适配。此后以主仓为准——沙盒 C++ 计算链冻结）
// =============================================================================
// pjc_wrapper.h -- L3 PJC 多线包装（R4A §2.3-L3，H-C23）
//
// 输入装配：lines[lineIdx][poseIdx]（矫正左相机系 3D 点）＋ f/主点←P1 3×3 派生
//   ＋ baseline=|P2(0,3)|/fx ＋ initialT←cfg（默认 {80,3,3}mm）。
// 算子参数＝R4A L3 口径＝ProjectorJointCalibParams 结构体默认：
//   minPoses=5 / minPointsPerPose=50 / maxIterations=100 / convergence=1e-8 /
//   planeFitInlierThresh=0.6 / curveDegree=3 / robustEnabled=true /
//   useBlockJtJ=true / enableRightTerm←cfg.pjcRightTerm（261129 人工批准启用；算子默认 false）/
//   anomalyRmsThreshold=0.15px（像素域 Sampson，A-09）。
// 编排断言：|fx′−fy′|/fx′<5e-4（G13/F-LAS-02，超限 Warning——根治须改公共头）。
// =============================================================================
#pragma once

#include "laser_params.h"
#include "projector_joint_calib.h"

#include <vector>

namespace calib {
namespace laser {

struct PJCWrapperDiagnostics {
    double fx = 0.0;               // ←P1(0,0)
    double fy = 0.0;               // ←P1(1,1)
    cv::Point2d principal{0.0, 0.0};
    double baselineMm = 0.0;       // |P2(0,3)|/fx
    double anisotropyRatio = 0.0;  // |fx−fy|/fx
    bool anisotropyWarning = false;// ≥5e-4（G13，Warning 级）
};

struct LaserPJCResult {
    MultiLineResult result;        // projectorT（矫正左系）＋emissionCurves＋诊断
    PJCWrapperDiagnostics diag;
};

// L3：多线联合求解（enableRightTerm←cfg.pjcRightTerm，仅 baseline>0）。opParams 缺省=算子默认=R4A 口径。
LaserPJCResult RunProjectorJointCalib(
    const std::vector<std::vector<PosePointSet>>& lines,
    const LaserStereoParams& sp, const LaserChainConfig& cfg,
    const ProjectorJointCalibParams& opParams = {});

}  // namespace laser
}  // namespace calib
