// zg_triangulate.cpp — Z1 三维化实现（EXE 内联三角化语义，docs/03 §1）
//
// 公式（[伪码/14084a9a0] L300-378 实证；坐标系换算见 zg_types.h 头注）：
//   d = uL - uR                       （矫正系视差）
//   b_eff = b·(1+(T-T_ref)·k/1000)    （Z 尺度温度补偿）
//   Z_zg = -f·b_eff/d                 （ZG 系 z 负向前）
//   X0 = (uL-cx)·Z_zg/f ; Y0 = (v-cy)·Z_zg/f
//   输出 = (-X0, -Y0, Z_zg)           （EXE 写入翻转 L358-359）
// 门：Z∈(lo,hi)；px∈[x_lo,x_hi]；py∈[y_lo,y_hi]；isfinite（_dtest）。
#include "zg/triangulate/zg_triangulate.h"

#include <cmath>

namespace zg {

ZgTriangulateParams paramsFromCalib(const cv::Mat& P1, const cv::Mat& P2) {
    ZgTriangulateParams p;
    p.f = P1.at<double>(0, 0);
    p.cx = P1.at<double>(0, 2);
    p.cy = P1.at<double>(1, 2);
    const double tx = P2.at<double>(0, 3);   // 右目 P 的 x 平移（负值）
    p.b_mm = -tx / p.f;
    return p;
}

std::vector<ZgFramePoint> triangulateZg(const cv::Mat& matchedLeft,
                                        const cv::Mat& matchedRight,
                                        const cv::Mat& lineIds, int count,
                                        const ZgTriangulateParams& p,
                                        ZgTriangulateStats& st) {
    st = ZgTriangulateStats{};
    st.n_input = count;
    std::vector<ZgFramePoint> out;
    if (count <= 0) return out;
    out.reserve(static_cast<size_t>(count));

    // 基线温度补偿（ZG: 温度<200 才启用）
    const double b_eff =
        (p.temp_c < 200.0)
            ? p.b_mm * (1.0 + (p.temp_c - p.temp_ref_c) * p.temp_coef_per_mille / 1000.0)
            : p.b_mm;
    const double fb = p.f * b_eff;

    const bool hasLines = !lineIds.empty();
    for (int i = 0; i < count; ++i) {
        const cv::Vec2f l = matchedLeft.at<cv::Vec2f>(i);
        const cv::Vec2f r = matchedRight.at<cv::Vec2f>(i);
        const double uL = l[0], v = l[1], uR = r[0];
        const double d = uL - uR;
        if (!(std::fabs(d) >= p.min_disparity_px)) {   // NaN 或过小视差
            ++st.n_nonfinite;
            continue;
        }
        // 三角化（ZG 公式）
        const double Z = -fb / d;                       // ZG 系 z（负向前）
        const double X0 = (uL - p.cx) * Z / p.f;
        const double Y0 = (v - p.cy) * Z / p.f;
        const double px = -X0, py = -Y0, pz = Z;        // EXE 写入翻转
        if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz)) {
            ++st.n_nonfinite;                            // _dtest 有限性
            continue;
        }
        // 深度带通（开区间）
        if (!(pz > p.depth_lo && pz < p.depth_hi)) { ++st.n_depth_out; continue; }
        // X/Y 带通（闭区间）
        if (!(px >= p.x_lo && px <= p.x_hi)) { ++st.n_xy_out; continue; }
        if (!(py >= p.y_lo && py <= p.y_hi)) { ++st.n_xy_out; continue; }

        ZgFramePoint fp;
        fp.x = static_cast<float>(px);
        fp.y = static_cast<float>(py);
        fp.z = static_cast<float>(pz);
        if (p.point_scan_mode) {
            // Match② 语义支路（docs/03 §0 勘正#1）：径向法向＋入射角带通
            const double rn[3] = {0.0, -static_cast<double>(fp.y),
                                  -static_cast<double>(fp.z)};
            const double m = std::sqrt(rn[1] * rn[1] + rn[2] * rn[2]);
            if (m > 1e-6) {
                const double dot = rn[2] / m;   // 记录法向占位 (0,0,1)·unit(rn)
                if (!(dot > p.incidence_lo && dot < p.incidence_hi)) {
                    ++st.n_angle_out;
                    continue;
                }
                fp.nx = 0; fp.ny = static_cast<float>(rn[1] / m);
                fp.nz = static_cast<float>(rn[2] / m);
            } else {
                ++st.n_angle_out;
                continue;
            }
        } else {
            fp.nx = 0; fp.ny = 0; fp.nz = 1;    // 主路径占位
        }
        uint8_t lid = 0;
        if (hasLines) {
            const int li = lineIds.at<int>(i);
            lid = static_cast<uint8_t>(li & 0xFF);   // ZG byte0=线号
        }
        fp.status = (static_cast<uint32_t>(lid)) | (1u << 8);   // byte1=1 有效
        out.push_back(fp);
        ++st.n_kept;
    }
    return out;
}

}  // namespace zg
