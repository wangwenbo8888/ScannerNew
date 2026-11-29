// 261128 并入自沙盒 sandbox/sandbox_client_calib/src/laser/board_gate.h（客户端标定计算链并入主仓 09：
// 算法与沙盒一致，仅 include 路径/命名空间适配。此后以主仓为准——沙盒 C++ 计算链冻结）
// board_gate.h -- 板范围门控（v2.5 流水线 4-4b；设计文档 2026-11-21-板范围激光门控）
// makeBoardRegion: 循环首帧无激光标记点图 → numberBoard 五锚单应 → spec 物理矩形投影
//   K0 可选（261121 G5 裁决）：产线阶段0初始 K/D 提供时走理想像面路线
//   （前置 undistortPixel 拟合单应、四角投影后 distortPixel 回原始畸变系）。
// applyBoardGate: LaserFramePoints 板外点裁除（Task 3 实现）
#pragma once
#include "laser_chain.h"
#include "calibration/client/client_calib_types.h"

#include <opencv2/core.hpp>
#include <string>

namespace calib { namespace laser {

struct BoardRegion {
    bool ok = false;
    std::string message;
    cv::Point2f quad[4];   // 板范围四边形（原始畸变系，顺时针：左上/右上/右下/左下）
    int dotsUsed = 0;      // numberBoard 对齐点数（诊断透传）
};

// markerGray: 循环首帧无激光图（CV_8UC1 白底黑点）；boardMarginMm: 点阵极值外扩边距
// K0: 可选初始内参（阶段0，与 2-6/2-7 同源）；空指针或 dist 为空 → 五锚单应直投
BoardRegion makeBoardRegion(const cv::Mat& markerGray,
                            const scal::BoardSpec& spec,
                            double boardMarginMm, int minAreaPx = 20,
                            const scal::CameraIntrinsics* K0 = nullptr);

// 就地门控（Task 3）；本文件先行声明
int applyBoardGate(LaserFramePoints& fp, const BoardRegion& region);

}}  // namespace calib::laser
