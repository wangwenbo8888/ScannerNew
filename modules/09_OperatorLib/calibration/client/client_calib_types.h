// client_calib_types.h -- 客户端标定核心类型（261123 从沙盒 calib_renderer.h 提取最小集）
//
// 来源：sandbox/sandbox_client_calib/src/renderer/calib_renderer.h（BoardSpec/CameraIntrinsics/StereoRig）
// 适配：命名空间 scal（与沙盒一致）；不依赖渲染器其他内容——纯数据形状。
// 消费方：board_numbering（检测）＋ station_gate（门控）＋ 07 PipelineManager（编排）。
#pragma once
#include <opencv2/core.hpp>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace scal {

// ---------------------------------------------------------------------------
// 板定义（9×11＠30mm 圆点阵＋5 大锚；与 config/client_board.json 同构）
// 板坐标系：网格几何中心为原点，x 沿列（cols）、y 沿行（rows），单位 mm
// ---------------------------------------------------------------------------
struct BoardSpec {
    int cols = 11;
    int rows = 9;
    double pitchMm = 30.0;
    double dotRadiusMm = 6.0;
    std::vector<cv::Point2i> missingDots;
    std::vector<cv::Point2i> bigDots;
    double bigDotRadiusMm = 11.75;

    int pointCount() const { return cols * rows - static_cast<int>(missingDots.size()); }
    bool isMissing(int col, int row) const {
        for (const auto& m : missingDots)
            if (m.x == col && m.y == row) return true;
        return false;
    }
    bool isBig(int col, int row) const {
        for (const auto& b : bigDots)
            if (b.x == col && b.y == row) return true;
        return false;
    }
    cv::Point2d dotAt(int col, int row) const {
        return { (col - (cols - 1) / 2.0) * pitchMm,
                 (row - (rows - 1) / 2.0) * pitchMm };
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
    bool inTol = false;
    int dotsUsed = 0;
    std::string distHint, yawHint, pitchHint;
};

// 门控容差
inline constexpr double kGateTolMm = 15.0;
inline constexpr double kGateTolDeg = 8.0;

}  // namespace scal
