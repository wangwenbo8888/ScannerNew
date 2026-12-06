#pragma once
// ============================================================================
// marker_live_summary.h — 实时位姿下按 id 汇总标志点（纯逻辑，261206）
//
// 【为什么要】全局优化的位姿修正被验收门拒绝后，位姿回到实时值；标志点终版云原先跟着走
// 「GBA 失败兜底」的 5mm 体素重放——把配准失败帧的匿名观测（globalId<0：这些帧位姿
// 过期，观测放不准）一并摊进云。真机趟 4 得 378 点、趟 3 得 940 点，而真标志点只有
// 20 个。这份云经「末次快照落库」成为下一会话的续扫基准，净化后超过 150 点即被判
// 「脏账、零种子起步」——补片接不上。
//
// 【做什么】位姿固定为实时位姿（g = R_init·q + t_init），把逐帧标志点观测按 globalId
// 汇总：每个 id 一个点＝其全部观测世界坐标的逐轴中位数（对少数过期位姿等粗差稳健），
// 与 GBA 采用路径同为「每个 id 一个点」。globalId<0 不参与；非有限坐标的观测跳过。
// 已剔除编号与被输入门挡掉的观测由 FrameObsAccumulator::snapshot 出口先行过滤，本头
// 不重复判。
// ============================================================================
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <map>
#include <vector>

#include "pipelines/scan/ScanTypes.h"

namespace Scanner::pipeline {

/// 一个标志点在实时位姿下的汇总
struct LiveMarkerPoint {
    int    globalId = -1;
    size_t obsCount = 0;         // 该 id 的观测条数
    double X[3] = {0, 0, 0};     // 世界坐标：各轴中位数
    double spreadMm = 0.0;       // 各观测到 X 的距离的中位数（帧间一致性；日志用）
};

/// 中位数（偶数个取中间两个的平均）。v 会被重排
inline double medianOf(std::vector<double>& v) {
    const size_t n = v.size();
    const size_t h = n / 2;
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(h), v.end());
    double m = v[h];
    if (n % 2 == 0) {
        // nth_element 后 [0,h) 都不大于 v[h]——其最大者即第 h−1 小
        const double lo = *std::max_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(h));
        m = 0.5 * (lo + v[h]);
    }
    return m;
}

/// 按 globalId 汇总逐帧观测（位姿＝各帧实时位姿）。返回序：观测数降序、同数按 id 升序
///（下游近距合并保留先到者＝观测多者，与 GBA 路径按共视数降序同口径）
inline std::vector<LiveMarkerPoint> summarizeMarkersWithLivePoses(
    const std::vector<FrameObs>& obs) {
    std::map<int, std::vector<std::array<double, 3>>> byId;
    for (const auto& fo : obs) {
        for (const auto& mo : fo.markerObs) {
            if (mo.globalId < 0) continue;                 // 链断／配准失败帧的匿名观测
            std::array<double, 3> g = {0.0, 0.0, 0.0};
            bool finite = true;
            for (int r = 0; r < 3; ++r) {
                g[static_cast<size_t>(r)] =
                    fo.R_init[3 * r] * mo.xyz[0] + fo.R_init[3 * r + 1] * mo.xyz[1] +
                    fo.R_init[3 * r + 2] * mo.xyz[2] + fo.t_init[r];
                finite = finite && std::isfinite(g[static_cast<size_t>(r)]);
            }
            if (!finite) continue;
            byId[mo.globalId].push_back(g);
        }
    }
    std::vector<LiveMarkerPoint> out;
    out.reserve(byId.size());
    std::vector<double> axis, dist;
    for (auto& kv : byId) {
        LiveMarkerPoint p;
        p.globalId = kv.first;
        p.obsCount = kv.second.size();
        axis.resize(p.obsCount);
        for (int r = 0; r < 3; ++r) {
            for (size_t k = 0; k < p.obsCount; ++k) axis[k] = kv.second[k][static_cast<size_t>(r)];
            p.X[r] = medianOf(axis);
        }
        dist.resize(p.obsCount);
        for (size_t k = 0; k < p.obsCount; ++k) {
            double s = 0.0;
            for (int r = 0; r < 3; ++r) {
                const double d = kv.second[k][static_cast<size_t>(r)] - p.X[r];
                s += d * d;
            }
            dist[k] = std::sqrt(s);
        }
        p.spreadMm = medianOf(dist);
        out.push_back(p);
    }
    std::sort(out.begin(), out.end(), [](const LiveMarkerPoint& a, const LiveMarkerPoint& b) {
        if (a.obsCount != b.obsCount) return a.obsCount > b.obsCount;
        return a.globalId < b.globalId;
    });
    return out;
}

}  // namespace Scanner::pipeline
