// 261128 并入自沙盒 sandbox/sandbox_client_calib/src/laser/pjc_wrapper.cpp（客户端标定计算链并入主仓 09：
// 算法与沙盒一致，仅 include 路径/命名空间适配。此后以主仓为准——沙盒 C++ 计算链冻结）
// =============================================================================
// pjc_wrapper.cpp -- L3 PJC 多线包装实现（f/主点←P1 派生＋initialT 注入）
// =============================================================================
#include "pjc_wrapper.h"

#include <cmath>

namespace calib {
namespace laser {

LaserPJCResult RunProjectorJointCalib(
    const std::vector<std::vector<PosePointSet>>& lines,
    const LaserStereoParams& sp, const LaserChainConfig& cfg,
    const ProjectorJointCalibParams& opParams) {
    LaserPJCResult out;

    // f/主点←P1 3×3 派生（X-2 终局：消费端口径）＋各向异性编排断言（G13）
    out.diag.fx = pjcFocalFromP1(sp.P1, &out.diag.fy);
    out.diag.principal = pjcPrincipalFromP1(sp.P1);
    out.diag.baselineMm = baselineMmFromP(sp.P1, sp.P2);
    out.diag.anisotropyRatio =
        std::abs(out.diag.fx - out.diag.fy) / std::abs(out.diag.fx);
    out.diag.anisotropyWarning = out.diag.anisotropyRatio >= 5e-4;  // Warning 级（F-LAS-02）

    // 输入装配：lines[lineIdx][poseIdx]（矫正左相机系）＋共享 initialT
    MultiLineInput in;
    in.lines = lines;
    in.f = out.diag.fx;
    in.principalPoint = out.diag.principal;
    in.initialT = cfg.initialT;            // 默认 {80,3,3}mm（可配；扰动实验 M4/Q3）
    in.baseline = out.diag.baselineMm;     // |P2(0,3)|/fx
    // F8 右目残差（261129 人工批准启用；算子默认仍 false）：仅 baseline>0 时生效（AGENTS 禁令），
    // baseline 恒由 P1/P2 派生。权重取算子默认（1px uR ≡ 1px Sampson）。
    in.enableRightTerm = cfg.pjcRightTerm && out.diag.baselineMm > 0.0;

    // opParams 缺省=ProjectorJointCalibParams 结构体默认=R4A L3 口径
    // （minPoses=5/minPointsPerPose=50/maxIter=100/conv=1e-8/planeFit=0.6/
    //  curveDegree=3/robust=true/useBlockJtJ=true/anomaly=0.15px）
    // R6批5（factory HEAD 版）：jacThreads 强制 1——多线程雅可比装配舍入序
    // 非确定，golden 双跑逐位一致要求串行路径（factory F7 任务内同款处置）。
    ProjectorJointCalibParams p = opParams;
    p.jacThreads = 1;
    // 261123 实机绑定鲁棒性：x 序跨站绑定碎片化——minPoses 可配（env
    // CALIB_MIN_POSES；算子下限 3）。合成路径缺省 5（R4A 口径）。
    if (cfg.pjcMinPoses >= 3) p.minPoses = cfg.pjcMinPoses;
    ProjectorJointCalib op(p);
    out.result = op.ExecuteMultiLine(in);
    return out;
}

}  // namespace laser
}  // namespace calib
