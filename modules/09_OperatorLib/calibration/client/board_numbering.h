// board_numbering.h -- 五锚点标志点编号（方案 A，设计文档 2026-11-21）
// OpenCV 原语：threshold(OTSU)+connectedComponentsWithStats 双面积带
// 指纹匹配：相邻大点对假设检验 → 相似变换板坐标架 → 格位指派
#pragma once
#include <opencv2/core.hpp>
#include <string>
#include <vector>
#include "client_calib_types.h"

namespace scal {

struct NumberedDot {
    int col = -1, row = -1;
    cv::Point2f center{0.f, 0.f};
    bool big = false;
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
