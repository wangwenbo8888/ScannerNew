// 261128 同步自沙盒 sandbox/sandbox_client_calib（新标准板/PnP 消歧/单判据容差真机验证版）
// ——仅 include 路径与命名空间适配；算法与沙盒逐字一致
// board_numbering.h -- 锚点标志点编号（方案 A，设计文档 2026-11-21；261128 四锚泛化）
// OpenCV 原语：threshold(OTSU)+connectedComponentsWithStats 双面积带
// 指纹匹配：相邻锚对假设检验 → 相似变换板坐标架 → 格位指派
// 261128 新标准板支持：锚数 4..8（格位大点＋网格外 bigDotMm）、双间距网格、
//   N=4 时 H 精确拟合零残差 → 小点网格共识评分/门控兜底
#pragma once
#include <opencv2/core.hpp>
#include <string>
#include <vector>
#include "client_calib_types.h"

namespace scal {

struct NumberedDot {
    int col = -1, row = -1;      // 网格点有效；网格外锚点 = -1（坐标走 boardMm）
    cv::Point2f center{0.f, 0.f};
    bool big = false;
    // 261128 板系 mm（网格点=dotAt(col,row)；锚点=spec.anchorsMm()[k]）——
    // 配对/PnP 统一入口（消费方不再自行 dotAt 换算）
    cv::Point2d boardMm{0.0, 0.0};
    int anchorIdx = -1;          // ≥0 = 统一锚表下标（格位锚在前、网格外锚在后）
};

struct NumberingResult {
    bool success = false;
    std::string message;
    std::vector<NumberedDot> dots;
    std::vector<cv::Point2i> missing;   // (col,row) 空格位（板定义缺失∪未检出）
    int anchorHypotheses = 0;           // 通过校验的锚假设数（>1 = 歧义 fail）
    cv::Matx33d boardToImg = cv::Matx33d::eye();  // 板 mm→像素单应（success 时有效；锚单应精化或相似回退；失败为单位阵无意义）
};

NumberingResult numberBoard(const cv::Mat& gray8u, const scal::BoardSpec& spec,
                            int minAreaPx = 20);

}  // namespace scal
