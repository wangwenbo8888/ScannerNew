#pragma once
// photogram_report.h —— 标志点场报告算子（距离表/网格统计/13.25 物理真值检验）
//
// G2 网格门的数据面：相邻格点对（最近邻 10~15mm 频带）|d−nominal| 统计。
// nominal=13.25 为工业标定板设计节距（物理真值，不进平差——设计文档 §二）。
// 最近邻用 O(n²) 截断（~2e3 点 4e6 对，毫秒级）——数据规模下无需 KD 树。
#include "../photogram_types.h"
#include <tuple>
#include <vector>

namespace calib {

struct GridStat {
    int    nPairs = 0;            // 频带内相邻点对数
    double medianErr = 0.0;       // |d−nominal| 中位数（mm）
    double p95Err = 0.0;          // 95 分位（mm）
    double maxErr = 0.0;          // 最大（mm）
    double ratioWithin = 0.0;     // |err|≤tol 比例（tol 默认 0.02mm）
};

/// 网格统计：A/B 级点集内最近邻距离落入 [bandLo,bandHi] 的点对，对 nominal 的偏差。
/// 单点/零对 → nPairs=0（调用方判定）。
GridStat gridStatistics(const PhotogramResult& r, double nominal = 13.25,
                        double bandLo = 10.0, double bandHi = 15.0,
                        double tol = 0.02);

/// 编码点两两距离表（pointId 升序对，距离升序输出）。
std::vector<std::tuple<int, int, double>> distanceTable(const PhotogramResult& r);

} // namespace calib
