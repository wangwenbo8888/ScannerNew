#pragma once
// ============================================================================
// zg_types.h — zg_chain ZG 段共享数据契约（docs/02 §3 / docs/03 §1.4）
// ============================================================================
// 坐标系约定（docs/02 §3 坐标系审计）：
//   zg 链全程活在「ZG 传感器系」＝ fullgpu/OpenCV 相机系的 z 镜像系
//   （p_zg = (x_ocv, y_ocv, -z_ocv)，即 diag(1,1,-1)·p）。ZG 三维化公式
//   Z=-f·b/d、输出 (-X0,-Y0,Z) 直接落在本系；conic 标志点（OpenCV 系）
//   入场时镜像（zgMirrorOcvToZg），网格导出时镜像回 OpenCV 系。
//   位姿共轭 R' = M·R·M⁻¹ 保持正交（det=1），数学严格。
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace zg {

/// 28B/点，与 ZG FramePoint / tagPointNormal3f 布局一致
/// （vf_types.h L64 / pfit_types.h；docs/03 §1.4）
struct ZgFramePoint {
    float x = 0, y = 0, z = 0;      // ZG 传感器系（mm）
    float nx = 0, ny = 0, nz = 1;   // 主路径占位 (0,0,1)；点扫描支路=径向
    uint32_t status = 0;            // byte0=线号；byte1=1（有效）
};
static_assert(sizeof(ZgFramePoint) == 28, "ZgFramePoint must be 28 bytes");

/// OpenCV 相机系点 → ZG 传感器系（z 镜像）
inline cv::Vec3d mirrorOcvToZg(const cv::Vec3d& p) { return {p[0], p[1], -p[2]}; }
/// ZG 系 → OpenCV 系（同一线性映射，自反）
inline cv::Vec3d mirrorZgToOcv(const cv::Vec3d& p) { return {p[0], p[1], -p[2]}; }
/// 位姿共轭：R' = M·R·M（M=diag(1,1,-1)，M⁻¹=M）；t' = M·t
inline void conjugatePoseToZg(const double R[9], const double t[3],
                              double Ro[9], double to[3]) {
    // M·R·M：翻 R[2],R[5],R[6],R[7]（0 基：R[0][2],R[1][2],R[2][0],R[2][1]）
    for (int i = 0; i < 9; ++i) Ro[i] = R[i];
    Ro[2] = -Ro[2]; Ro[5] = -Ro[5]; Ro[6] = -Ro[6]; Ro[7] = -Ro[7];
    to[0] = t[0]; to[1] = t[1]; to[2] = -t[2];
}

/// 标志点观测（Z5 全局 BA 数据面；一个帧内标志点一条）
struct MarkerObservation {
    int globalId = -1;          // 全局标志点号（数据关联发号；-1=未入图）
    double px = 0, py = 0, pz = 0;   // sensor 系（ZG 系，mm）
    double leftU = 0, leftV = 0;     // 左目椭圆中心（矫正系 2D，备用 2D 残差）
    double rightU = 0, rightV = 0;   // 右目椭圆中心
};

/// 帧库记录（收工重放与 BA 的数据面；对齐 ZG「存全部帧、重放过闸帧」语义）
struct FrameArchiveRecord {
    int frame_id = -1;
    std::vector<float> pts_xyz;            // ZG 系 sensor xyz（喂 PF 真身）
    std::vector<ZgFramePoint> points;      // 完整 28B 帧点（留档）
    double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};   // 在线位姿（ZG 系 world←sensor）
    double t[3] = {0, 0, 0};
    double rms_mm = -1;                    // MA2 对齐 RMS（-1=hold/失败）
    int matched = 0;                       // MA2 匹配标志点数
    bool gate_passed = false;              // Z3 质量门判定
    std::vector<MarkerObservation> markerObs;   // 数据关联后观测（globalId>=0）
    // 【重建轮 P1·激光域终门】诊断字段（frames_diag 尾三列；laserGate: off/ok/bias/rms）
    double laser_rmed = 0, laser_rms = 0;
    std::string laser_gate = "off";
};

/// Z3 质量门判定
struct DispatchVerdict {
    bool pass = false;
    std::string reason;   // ok / too_few_markers / rms_gate / align_failed / no_points
};

/// 全局标志点（数据关联地图；Z6 标志点区域清理的半径来源）
struct GlobalMarkerEntry {
    int id = -1;
    double x = 0, y = 0, z = 0;    // ZG 系世界坐标
    double nx = 0, ny = 0, nz = 0; // 法向（conic）
    double radius = 0;             // conic circleFit 半径（mm）
    int obsCount = 0;              // 观测计数
};

/// 端到端统计（out/zg_chain_stats.json）
struct ZgChainStats {
    int framesTotal = 0;
    int framesGatePassed = 0;
    int framesHold = 0;
    int framesAligned = 0;
    long long pointsTriangulated = 0;      // Σ 过带通门点
    long long pointsPfFusedOnline = 0;     // Σ 在线 PF 接受点（InsertFrames 返回合计）
    int pfFusedFramesOnline = 0;
    int ma2Groups = 0;
    int globalMarkers = 0;
    // BA
    bool baRan = false;
    double baRmse3dBeforeMm = -1, baRmse3dAfterMm = -1;
    double baPoseShiftMedMm = -1, baPoseShiftP95Mm = -1, baPoseShiftMaxMm = -1;
    std::vector<int> baResidualHist10;     // 0.05mm×10 档（ZG 口径）
    double baSigma0 = -1;
    // 重放与网格
    int replayFrames = 0;
    long long replayPoints = 0;
    int meshVertices = 0, meshTriangles = 0;
    int meshTrisRemovedMarkerRegion = 0;
    int meshHolesFilled = 0;
    // 耗时（ms）
    double msTriangulate = 0, msAlign = 0, msDispatch = 0, msPfOnline = 0;
    double msBa = 0, msReplay = 0, msMesh = 0, msTotal = 0;
};

}  // namespace zg
