// client_calib_types.h -- 客户端标定核心类型（261123 从沙盒提取最小集；261128 同步新标准板口径）
//
// 来源：sandbox/sandbox_client_calib/src/renderer/calib_renderer.h（BoardSpec/CameraIntrinsics/StereoRig）
//      ＋src/capture/station_gate.h（RectCtx/StationTarget/GateReading/容差常量）
// 适配：命名空间 scal（与沙盒一致）；不依赖渲染器其他内容——纯数据形状。
// 消费方：board_numbering（检测）＋ board_config（板参数装载）＋ station_gate（门控）
//       ＋ client_capture_session（采集编排）＋ client_calib_adapter ＋ 01/app 编排层。
#pragma once
#include <opencv2/core.hpp>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace scal {

// ---------------------------------------------------------------------------
// 板定义（新标准板 261128：6×7＠35/45 双间距＋4 锚〔1 格位＋3 网格外〕＋3 缺孔；
// 旧板 9×11＠30＋5 格位锚兼容——bigDotMm 空/pitchX=pitchY=0 即旧口径）
// 板坐标系：网格几何中心为原点，x 沿列（cols）、y 沿行（rows），单位 mm
// ---------------------------------------------------------------------------
struct BoardSpec {
    int cols = 11;
    int rows = 9;
    double pitchMm = 30.0;             // 正方形间距（单值口径；双间距未设时的回退）
    double pitchXMm = 0.0;             // 261128 双间距：>0 生效，=0 回退 pitchMm
    double pitchYMm = 0.0;
    double pitchX() const { return pitchXMm > 0.0 ? pitchXMm : pitchMm; }
    double pitchY() const { return pitchYMm > 0.0 ? pitchYMm : pitchMm; }
    double dotRadiusMm = 6.0;
    std::vector<cv::Point2i> missingDots;  // (col,row) 被移除的圆点
    std::vector<cv::Point2i> bigDots;      // (col,row) 在格位上的大锚（非对称）
    std::vector<cv::Point2d> bigDotMm;     // 261128 网格外锚点（板系 mm；空＝旧板）
    double bigDotRadiusMm = 11.75;

    int pointCount() const { return cols * rows - static_cast<int>(missingDots.size()); }
    // 统一锚表（序＝格位 bigDots 后接网格外 bigDotMm）——指纹匹配/门控/PnP 的锚语义入口
    int anchorCount() const {
        return static_cast<int>(bigDots.size() + bigDotMm.size());
    }
    std::vector<cv::Point2d> anchorsMm() const {
        std::vector<cv::Point2d> v;
        v.reserve(bigDots.size() + bigDotMm.size());
        for (const auto& p : bigDots) v.push_back(dotAt(p.x, p.y));
        for (const auto& m : bigDotMm) v.push_back(m);
        return v;
    }
    bool isMissing(int col, int row) const {
        for (const auto& m : missingDots)
            if (m.x == col && m.y == row) return true;
        return false;
    }
    bool isBig(int col, int row) const {
        for (const auto& p : bigDots)
            if (p.x == col && p.y == row) return true;
        return false;
    }
    cv::Point2d dotAt(int col, int row) const {
        return {(col - (cols - 1) / 2.0) * pitchX(), (row - (rows - 1) / 2.0) * pitchY()};
    }
    std::vector<cv::Point2d> allDots() const {       // 行主序（row, col）
        std::vector<cv::Point2d> v;
        v.reserve(pointCount());
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c)
                if (!isMissing(c, r)) v.push_back(dotAt(c, r));
        return v;
    }
};

// ---------------------------------------------------------------------------
// 相机内参与畸变（OpenCV 5 系数序：k1,k2,p1,p2,k3）
// ---------------------------------------------------------------------------
struct CameraIntrinsics {
    double fx = 1836.0, fy = 1836.0;
    double cx = 844.0, cy = 722.0;
    std::vector<double> dist;

    CameraIntrinsics() = default;
    CameraIntrinsics(double fx_, double fy_, double cx_, double cy_,
                     std::vector<double> d = {})
        : fx(fx_), fy(fy_), cx(cx_), cy(cy_), dist(std::move(d)) {}
};

// 双目 rig（右相机在左系下的位姿）
struct StereoRig {
    CameraIntrinsics camL, camR;
    cv::Matx33d Rrl = cv::Matx33d::eye();
    cv::Vec3d trl{137.5, 0.0, 0.0};
};

// ---------------------------------------------------------------------------
// 校正口径上下文（方案 B：显示帧与用户重力帧对齐——竖直基线/竖拿设备时 mountRoll=90）
// ---------------------------------------------------------------------------
struct RectCtx {
    cv::Matx33d Q = cv::Matx33d::eye();
    cv::Vec3d CmidMm{0.0, 0.0, 0.0};
    bool valid = false;
};

inline RectCtx makeRectCtx(const cv::Matx33d& Rrl, const cv::Vec3d& trlMm,
                           double mountRollDeg = 0.0) {
    RectCtx r;
    const double nb = cv::norm(trlMm);
    if (nb < 1e-6) return r;
    const cv::Vec3d b = trlMm * (1.0 / nb);
    cv::Vec3d z(Rrl(0,2), Rrl(1,2), Rrl(2,2) + 1.0);
    const double nz = cv::norm(z);
    if (nz < 1e-6) return r;
    z = z * (1.0 / nz);
    cv::Vec3d y = z.cross(b);
    const double ny = cv::norm(y);
    if (ny < 1e-6) return r;
    y = y * (1.0 / ny);
    const cv::Vec3d x = y.cross(z);
    r.Q = cv::Matx33d(x(0),x(1),x(2), y(0),y(1),y(2), z(0),z(1),z(2));
    r.CmidMm = trlMm * 0.5;
    if (std::abs(mountRollDeg) > 1e-9) {
        const double a = mountRollDeg * CV_PI / 180.0, c = std::cos(a), s = std::sin(a);
        const cv::Matx33d Rz(c, -s, 0, s, c, 0, 0, 0, 1);
        r.Q = Rz * r.Q;
    }
    r.valid = true;
    return r;
}

// ---------------------------------------------------------------------------
// 一站目标（板在左相机系的期望位姿）
// ---------------------------------------------------------------------------
struct StationTarget {
    int id = 0;
    cv::Matx33d R = cv::Matx33d::eye();
    cv::Vec3d t{0.0, 0.0, 300.0};
    double zMm = 300.0;
    double tiltDeg = 0.0;
    double azimuthDeg = 0.0;
};

// ---------------------------------------------------------------------------
// 门控容差——261128 单判据（所见即所得，不搞多套）：
//   表盘绿 / hint「可截获」/ acceptor 触发同一标准。真机两轮 50 站实测：截获点全贴
//   容差边；±4°/±8mm 手持难达、±6°/±10mm 用户实测后要求恢复——最终 ±8°/±15mm（用户定）
// ---------------------------------------------------------------------------
inline constexpr double kGateTolMm = 15.0;       // 兼容旧名（＝截获容差）
inline constexpr double kGateTolDeg = 8.0;
inline constexpr double kCaptureTolMm = 15.0;    // 截获容差（单判据——全 UI 同口径）
inline constexpr double kCaptureTolDeg = 8.0;

// 门控读数（gateStation 输出）
struct GateReading {
    bool ok = false;
    std::string message;
    cv::Matx33d R = cv::Matx33d::eye();
    cv::Vec3d t{0.0, 0.0, 0.0};
    double distMm = 0.0, dDistMm = 0.0;
    double yawDeg = 0.0, pitchDeg = 0.0, rollDeg = 0.0;
    double dYawDeg = 0.0, dPitchDeg = 0.0, dRollDeg = 0.0;
    double dXMm = 0.0, dYMm = 0.0;
    bool inTol = false;                 // |dDist|≤kCaptureTolMm 且 |dYaw|,|dPitch|≤kCaptureTolDeg
    int dotsUsed = 0;
    // 261128 检测点回传（UI 实时显示用）：编号成功的全部点（像素坐标，标记帧原系）
    // ＋锚点下标（≥0＝统一锚表下标；-1＝网格小点）。编号失败为空。
    std::vector<cv::Point2f> dotCenters;
    std::vector<int> dotAnchorIdx;
    // 261128 网格位回传（与 dotCenters 同序；网格外锚点＝-1）——UI 棋盘图标绿"本帧检出的标志点"用
    std::vector<int> dotCol, dotRow;
    // 文字引导（中文动作指令，UI 直接显示；例 "再靠近 23mm"/"向左转 4.2°"/"已达标 ✓"）
    std::string distHint, yawHint, pitchHint;
};

}  // namespace scal
