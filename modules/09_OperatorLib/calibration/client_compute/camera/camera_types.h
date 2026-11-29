// 261128 并入自沙盒 sandbox/sandbox_client_calib/src/camera/camera_types.h（客户端标定计算链并入主仓 09：
// 算法与沙盒一致，仅 include 路径/命名空间适配。此后以主仓为准——沙盒 C++ 计算链冻结）
// =============================================================================
// camera_types.h -- M3 相机链公共类型（R4A §2.2 B0~B5 / R4C §1）
//
//   TempSpec  ：温度口径单源对象（ref 25 / cte 23.6e-6 / ±10 / 0.2 → 恒 101 档，
//               D-10/A-05：相机四表固定 101 档，不随 CMTT/PLMT 降档）
//   BoardDef  ：圆点板定义（R4C §1.2 board 块；boardPoints3D=(c·s,r·s,0) 行主序，
//               与 intrinsic_calib_cpu.cpp generateObjectPoints 同构——B0 物点等价断言）
// =============================================================================
#pragma once

#include <opencv2/core.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace calib {
namespace camera {

// ---------------------------------------------------------------------------
// TempSpec —— 全链唯一温度口径（R4A §2.2-B0：五处消费断言单源；R4C §1.5 temperature 块）
// rangeMinC/rangeMaxC 为相对 referenceTempC 的增量（与三个温表算子参数语义一致）。
// ---------------------------------------------------------------------------
struct TempSpec {
    double refTempC = 25.0;
    double cte = 23.6e-6;
    double rangeMinC = -10.0;
    double rangeMaxC = 10.0;
    double stepC = 0.2;

    int tierCount() const {
        return static_cast<int>(std::lround((rangeMaxC - rangeMinC) / stepC)) + 1;
    }
    // 逐档温度（首档=ref+min … 末档=ref+max；双精度直接算，禁 for(temp+=step) 累加）
    std::vector<double> temperatures() const {
        const int n = tierCount();
        std::vector<double> t(n);
        for (int i = 0; i < n; ++i) t[i] = refTempC + rangeMinC + i * stepC;
        return t;
    }
    void validate() const {
        if (cte <= 0.0) throw std::invalid_argument("TempSpec::cte must be > 0");
        if (stepC <= 0.0) throw std::invalid_argument("TempSpec::stepC must be > 0");
        if (rangeMinC > rangeMaxC)
            throw std::invalid_argument("TempSpec: rangeMinC must be <= rangeMaxC");
        double k = (rangeMaxC - rangeMinC) / stepC;
        if (std::abs(k - std::round(k)) > 1e-9)
            throw std::invalid_argument("TempSpec: range not divisible by step");
        if (tierCount() > 1024) throw std::invalid_argument("TempSpec: tierCount > 1024");
    }
    // N-U13：config 与 handoff 逐字段精确一致（含 25.0 vs 22.5 拒绝）
    bool matches(const TempSpec& o) const {
        return refTempC == o.refTempC && cte == o.cte && rangeMinC == o.rangeMinC &&
               rangeMaxC == o.rangeMaxC && stepC == o.stepC;
    }
};

// ---------------------------------------------------------------------------
// BoardDef —— 圆点板（完整规则网格主口径 11×8=88；8×8 方阵为 N-U10b 变体板）
// 物点约定：行主序 (col·s, row·s, 0)，原点在 (0,0) 网格角——与拷贝算子
// intrinsic_calib 的 generateObjectPoints(coeff=0, plate_temp=20) 严格同构。
// ---------------------------------------------------------------------------
struct BoardDef {
    int cols = 11;
    int rows = 8;
    double spacingMm = 15.0;   // pitch
    double diameterMm = 6.0;   // 圆点直径（半径 r=3.0mm，R4A §2.5 boardSpec）
    double boardCte = 5.0e-6;  // 板材料 CTE（与结构 cte 严格分离，R4C §1.2）
    double referenceBoardTempC = 20.0;

    int pointCount() const { return cols * rows; }
    double radiusMm() const { return diameterMm * 0.5; }
    std::vector<cv::Point3f> boardPoints3D() const {
        std::vector<cv::Point3f> pts;
        pts.reserve(pointCount());
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c)
                pts.emplace_back(static_cast<float>(c * spacingMm),
                                 static_cast<float>(r * spacingMm), 0.0f);
        return pts;
    }
    void validate() const {
        if (cols < 4 || rows < 4) throw std::invalid_argument("BoardDef: cols/rows >= 4");
        if (spacingMm <= 0.0) throw std::invalid_argument("BoardDef: spacingMm > 0");
        if (diameterMm <= 0.0 || diameterMm >= spacingMm * 0.8)
            throw std::invalid_argument("BoardDef: 0 < diameterMm < 0.8*spacingMm");
    }
};

// 姿态观测（B1 输入）：一侧相机的无序检测中心 + 该姿态期望目标（targets 表）
struct PoseObservation {
    std::vector<cv::Point2d> centersL;  // 原始系椭圆中心（无序）
    std::vector<cv::Point2d> centersR;
    int targetHit = -1;                 // A5 命中目标序号（-1=未注入，首姿态全表搜索）
    double temperatureC = 25.0;         // CycleUnit.temperature
};

// 4×4 目标位姿（R4C §1.3：行主序齐次，左相机系）
using TargetPose = cv::Matx34d;  // [R|T]（末行 [0,0,0,1] 约定隐含）

inline double rotationAngleDeg(const cv::Matx33d& a, const cv::Matx33d& b) {
    cv::Matx33d r = a.t() * b;
    double tr = cv::trace(r);
    double c = (tr - 1.0) * 0.5;
    c = std::max(-1.0, std::min(1.0, c));
    return std::acos(c) * 180.0 / CV_PI;
}

}  // namespace camera
}  // namespace calib
