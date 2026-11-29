// 261128 并入自沙盒 sandbox/sandbox_client_calib/src/laser/board_gate.cpp（客户端标定计算链并入主仓 09：
// 算法与沙盒一致，仅 include 路径/命名空间适配。此后以主仓为准——沙盒 C++ 计算链冻结）
// board_gate.cpp -- 板范围门控实现（设计文档 2026-11-21-板范围激光门控 §2/§3）
//
// makeBoardRegion：scal::numberBoard 五锚编号 → 板 mm→px 单应 →
//   spec 物理矩形（点阵极值±boardMarginMm）四角齐次投影 → quad（顺时针）。
//   缺圆点容忍继承 numberBoard（N2）；矩形取 spec 格位极值而非观测点集——缺点不缩。
//
// 单应来源两路（261121 G5 裁决）：
//   - 无 K0（nullptr 或 dist 空）：nr.boardToImg 五锚单应直接投影四角（现行为）。
//   - 有 K0：理想像面路线——观测中心 undistortPixel 前置逆畸变 → 板 mm↔理想 px
//     全对应 LS 单应（理想帧 D=0 下严格射形）→ 四角投影后再 distortPixel 回
//     原始畸变系。强畸变（如 k1=-0.30）下纯射影类不够（实测角误差 27~36px 地板），
//     产线阶段0初始 K/D 可用时此路线把残差压回质心级。
#include "board_gate.h"
#include "distortion.h"    // 前向/逆畸变像素（K0 理想象面路线）
#include "calibration/client/board_numbering.h"
#include "distortion.h"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include <cstdio>
#include <vector>

namespace calib { namespace laser {

BoardRegion makeBoardRegion(const cv::Mat& markerGray,
                            const scal::BoardSpec& spec,
                            double boardMarginMm, int minAreaPx,
                            const scal::CameraIntrinsics* K0) {
    BoardRegion reg;

    // 五锚编号：success 即得板 mm→px 单应；失败原样透传（前缀标记来源）
    const scal::NumberingResult nr = scal::numberBoard(markerGray, spec, minAreaPx);
    reg.dotsUsed = (int)nr.dots.size();
    if (!nr.success) {
        reg.message = "makeBoardRegion: " + nr.message;
        return reg;  // ok=false
    }

    // spec 物理矩形四角（板系，网格几何中心为原点＝dotAt 约定）
    const double hx = (spec.cols - 1) / 2.0 * spec.pitchX() + boardMarginMm;   // 261128 双间距板：X/Y 各取其距
    const double hy = (spec.rows - 1) / 2.0 * spec.pitchY() + boardMarginMm;
    const cv::Point2d cornerMm[4] = {
        {-hx, -hy}, {hx, -hy}, {hx, hy}, {-hx, hy}  // 顺时针：左上/右上/右下/左下
    };

    // ---- 单应选择：K0 理想像面路线 或 五锚单应直投 ---------------------------
    cv::Matx33d H = nr.boardToImg;
    bool useRefine = (K0 != nullptr && !K0->dist.empty());
    if (useRefine) {
        std::vector<cv::Point2d> boardPts, idealPts;
        int skipped = 0;
        for (const auto& d : nr.dots) {
            cv::Point2d ideal;
            if (!calib::laser::undistortPixel(*K0, cv::Point2d(d.center), ideal)) {
                ++skipped;  // 未收敛点跳过该对应（计数）
                continue;
            }
            boardPts.push_back(d.boardMm);   // 261128 统一入口：网格外锚无格位，坐标走 boardMm
            idealPts.push_back(ideal);
        }
        if ((int)boardPts.size() < 20) {
            char buf[128];
            std::snprintf(buf, sizeof(buf), "K0 refine: too few ideal points (%d used, %d skipped)",
                          (int)boardPts.size(), skipped);
            reg.message = std::string("makeBoardRegion: ") + buf;
            return reg;
        }
        const cv::Mat Hall = cv::findHomography(boardPts, idealPts, 0);  // 理想帧严格射形
        if (Hall.empty()) {
            reg.message = "makeBoardRegion: K0 refine homography failed";
            return reg;
        }
        H = cv::Matx33d(Hall);
    }

    // 单应齐次投影（板轴与像轴同向的位姿下即像面顺时针；门控只需闭合四边形）
    for (int i = 0; i < 4; ++i) {
        const cv::Vec3d h = H * cv::Vec3d(cornerMm[i].x, cornerMm[i].y, 1.0);
        if (h[2] == 0.0) {  // 方向退化（物理不可达，防御性拒绝）
            reg.message = "makeBoardRegion: 齐次除法退化（w=0）";
            return reg;
        }
        cv::Point2d p(h[0] / h[2], h[1] / h[2]);
        if (useRefine) p = calib::laser::distortPixel(*K0, p);  // 回原始畸变系
        reg.quad[i] = cv::Point2f((float)p.x, (float)p.y);
    }

    reg.ok = true;
    return reg;
}

// 板范围门控（Task 3）：闭合边界内（pointPolygonTest >= 0）保留，板外裁除；
// points/labels 同步压缩（保序）；无效 region（ok=false）透传不裁、返回 0。
int applyBoardGate(LaserFramePoints& fp, const BoardRegion& region) {
    if (!region.ok) return 0;

    const std::vector<cv::Point2f> quadContour(region.quad, region.quad + 4);
    std::vector<cv::Point2f> keptPts;
    std::vector<int> keptLabels;
    keptPts.reserve(fp.points.size());
    keptLabels.reserve(fp.labels.size());
    int dropped = 0;
    for (size_t i = 0; i < fp.points.size(); ++i) {
        if (cv::pointPolygonTest(quadContour, fp.points[i], false) >= 0) {
            keptPts.push_back(fp.points[i]);
            if (i < fp.labels.size()) keptLabels.push_back(fp.labels[i]);
        } else {
            ++dropped;
        }
    }
    fp.points = std::move(keptPts);
    fp.labels = std::move(keptLabels);
    return dropped;
}

}}  // namespace calib::laser
