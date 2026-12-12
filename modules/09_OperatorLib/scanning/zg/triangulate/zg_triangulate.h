#pragma once
// ============================================================================
// zg_triangulate.h — Z1 三维化（EXE 内联三角化 FUN_14084a9a0 语义，docs/03 §1）
// ============================================================================
// 输入＝V5 匹配 2D 点对（矫正系）；输出＝28B ZgFramePoint（ZG 传感器系）。
// 主路径（表面扫描）：法向占位 (0,0,1)，门=深度带通+X/Y 带通+有限性。
// 点扫描支路（Match② 语义，默认关）：法向=径向 (0,-y,-z) 归一＋入射角带通。
#include <vector>

#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>

#include "common/scanner_api.h"
#include "zg/zg_types.h"

namespace zg {

struct ZgTriangulateParams {
    // 相机参数（由标定 P1/P2 派生；P1(0,0)=f, P1(0,2)=cx, P1(1,2)=cy,
    // b=-P2(0,3)/f —— mm）
    double f = 0, cx = 0, cy = 0, b_mm = 0;
    // 深度带通（ZG 系 z 为负；默认五档第一档 (−450,−200)，docs/03 §1.3）
    double depth_lo = -450.0, depth_hi = -200.0;
    // X/Y 带通（对输出坐标比较；ZG 实证 [−400,600]/[−500,500]）
    double x_lo = -400.0, x_hi = 600.0;
    double y_lo = -500.0, y_hi = 500.0;
    // 基线温度补偿：b_eff = b·(1+(T−T_ref)·k_t/1000)（ZG: T<200 生效）
    double temp_c = 25.0;
    double temp_ref_c = 25.0;
    double temp_coef_per_mille = 0.0;
    // 点扫描支路（Match② 语义）：法向=径向＋入射角带通 (0.08,0.7) 两端严格
    bool point_scan_mode = false;
    double incidence_lo = 0.08;
    double incidence_hi = 0.7;
    // 视差下限（|d| 低于此按非有限剔除，防除零爆炸）
    double min_disparity_px = 0.5;

    nlohmann::json toJson() const {
        return nlohmann::json{
            {"mode", point_scan_mode ? "point" : "surface"},
            {"depthLoMm", depth_lo},
            {"depthHiMm", depth_hi},
            {"xLo", x_lo},
            {"xHi", x_hi},
            {"yLo", y_lo},
            {"yHi", y_hi},
            {"tempC", temp_c},
            {"tempRefC", temp_ref_c},
            {"tempCoefPerMille", temp_coef_per_mille},
            {"incidenceLo", incidence_lo},
            {"incidenceHi", incidence_hi},
            {"minDisparityPx", min_disparity_px},
        };
    }

    static ZgTriangulateParams fromJson(const nlohmann::json& j,
                                        const ZgTriangulateParams& base = {}) {
        ZgTriangulateParams p = base;
        if (!j.is_object()) return p;
        const std::string mode = j.value("mode", p.point_scan_mode ? "point" : "surface");
        p.point_scan_mode = (mode == "point");
        p.depth_lo = j.value("depthLoMm", p.depth_lo);
        p.depth_hi = j.value("depthHiMm", p.depth_hi);
        p.x_lo = j.value("xLo", p.x_lo);
        p.x_hi = j.value("xHi", p.x_hi);
        p.y_lo = j.value("yLo", p.y_lo);
        p.y_hi = j.value("yHi", p.y_hi);
        p.temp_c = j.value("tempC", p.temp_c);
        p.temp_ref_c = j.value("tempRefC", p.temp_ref_c);
        p.temp_coef_per_mille = j.value("tempCoefPerMille", p.temp_coef_per_mille);
        p.incidence_lo = j.value("incidenceLo", p.incidence_lo);
        p.incidence_hi = j.value("incidenceHi", p.incidence_hi);
        p.min_disparity_px = j.value("minDisparityPx", p.min_disparity_px);
        return p;
    }
};

struct ZgTriangulateStats {
    int n_input = 0;
    int n_kept = 0;
    int n_depth_out = 0;
    int n_xy_out = 0;
    int n_nonfinite = 0;
    int n_angle_out = 0;   // 仅点扫描支路
};

/// 由标定 P1/P2 派生相机参数（f/cx/cy/b）
SCANNER_API ZgTriangulateParams paramsFromCalib(const cv::Mat& P1, const cv::Mat& P2);

/// 三维化主函数。
/// matchedLeft/matchedRight：N×1 CV_32FC2（left.x=uL,left.y=v；right.x=uR）
/// lineIds：N×1 CV_32SC1（可空 = 全 0 号线）
/// 返回过门点集（ZG 系 28B/点）
SCANNER_API std::vector<ZgFramePoint> triangulateZg(const cv::Mat& matchedLeft,
                                                    const cv::Mat& matchedRight,
                                                    const cv::Mat& lineIds, int count,
                                                    const ZgTriangulateParams& p,
                                                    ZgTriangulateStats& st);

}  // namespace zg
