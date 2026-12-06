#pragma once
// ============================================================================
// gba_pose_gate.h — 全局优化位姿修正量验收门（纯逻辑，261206）
//
// 【为什么要】实时位姿每次重定位都对齐标志点地图，全局优化只应做小修正（真机趟 2
// 实测最终位姿变化最大 0.3°/2.4mm，趟 3 最大 3.8°/15.9mm）。最终用于重放的位姿若
// 修正量离谱＝劣解——宁可放弃优化（沿用实时位姿重放）也不能拿去用。
//（261206 更正：曾据「按帧号配对」的分析误判趟 3 有 24% 帧被转 10°~45°——帧号在会话
// 中途续采后会从头重复，3283 帧只有 2383 个不重复帧号；按序配对后最终位姿变化如上）
//
// 【判据】对每个有优化解的帧，算优化位姿相对实时位姿（R_init/t_init）的旋转角与
// 平移量；任一项超限记「超限帧」。超限帧占有解帧的比例 > maxExceedFrac → 拒绝。
//   maxExceedFrac < 0 ＝关闭验收门；maxRotDeg / maxTransMm ≤ 0 ＝该项不限。
// 配对：优化输出与观测快照长度相同＝按序一一对应（frameId 在会话中途停采续采后
// 会从头重复——261206 真机趟 3：3283 帧只有 2383 个不重复帧号，按号配对会把 1/4 的
// 帧配错对象）；长度不同（关键帧子采样）才退回按 frameId。无解帧不计入分母。
// 位姿约定同 09 GlobalBA：世界系点 = R · 相机系点 + t。
// ============================================================================
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>

#include "pipelines/scan/ScanTypes.h"

namespace Scanner::pipeline {

struct GbaPoseGateConfig {
    double maxRotDeg = 10.0;      // 单帧修正旋转角上限（度）；≤0＝不限
    double maxTransMm = 50.0;     // 单帧修正平移上限（mm）；≤0＝不限
    double maxExceedFrac = 0.10;  // 允许「超限帧」占「有解帧」的比例上限；<0＝关闭验收门
};

struct GbaPoseGateReport {
    bool   reject = false;        // 超限帧占比超过上限＝劣解
    size_t solved = 0;            // 有优化解、参与了判定的帧数
    size_t exceed = 0;            // 超限帧数
    double exceedFrac = 0.0;      // exceed / solved
    double maxRotDeg = 0.0;       // 有解帧里的最大旋转角
    double maxTransMm = 0.0;      // 有解帧里的最大平移量
};

/// 优化位姿相对实时位姿的旋转角（度）：angle(R_opt · R_initᵀ)
inline double gbaPoseRotDeg(const cv::Matx33d& Ropt, const double Rinit[9]) {
    const cv::Matx33d Ri(Rinit[0], Rinit[1], Rinit[2],
                         Rinit[3], Rinit[4], Rinit[5],
                         Rinit[6], Rinit[7], Rinit[8]);
    const cv::Matx33d D = Ropt * Ri.t();
    double c = (D(0, 0) + D(1, 1) + D(2, 2) - 1.0) * 0.5;
    c = std::max(-1.0, std::min(1.0, c));
    return std::acos(c) * 180.0 / CV_PI;
}

/// 验收门判定。PoseRange＝任一元素带 R（可转 cv::Matx33d）/ t（可转 cv::Vec3d）的序列
///（如 std::vector<calib::FramePose>——模板化以免本头文件依赖 09 公共头）。
/// 配对：长度相同＝按序一一对应（frameId 在会话中途停采续采后会从头重复，不可依赖
/// ——261206 真机趟 3：3283 帧只有 2383 个不重复帧号）；长度不同（关键帧子采样后
/// 优化输出只是子集）才退回按 frameId 配对。无解帧不计入分母。
template <class PoseRange>
GbaPoseGateReport gbaPoseGate(const PoseRange& optPoses, const std::vector<FrameObs>& obs,
                              const GbaPoseGateConfig& cfg) {
    const bool byIndex = optPoses.size() == obs.size();
    std::unordered_map<uint64_t, std::pair<cv::Matx33d, cv::Vec3d>> byId;
    if (!byIndex) {
        byId.reserve(optPoses.size());
        for (const auto& p : optPoses)
            byId[p.frameId] = {cv::Matx33d(p.R), cv::Vec3d(p.t)};
    }
    GbaPoseGateReport r;
    size_t i = 0;
    for (const auto& fo : obs) {
        ++i;
        cv::Matx33d Ropt;
        cv::Vec3d topt;
        if (byIndex) {
            Ropt = cv::Matx33d(optPoses[i - 1].R);
            topt = cv::Vec3d(optPoses[i - 1].t);
        } else {
            const auto it = byId.find(fo.frameId);
            if (it == byId.end()) continue;            // 无解帧不计
            Ropt = it->second.first;
            topt = it->second.second;
        }
        const double rot = gbaPoseRotDeg(Ropt, fo.R_init);
        const double dt = cv::norm(topt - cv::Vec3d(fo.t_init[0], fo.t_init[1], fo.t_init[2]));
        ++r.solved;
        r.maxRotDeg = std::max(r.maxRotDeg, rot);
        r.maxTransMm = std::max(r.maxTransMm, dt);
        const bool over = (cfg.maxRotDeg > 0.0 && rot > cfg.maxRotDeg) ||
                          (cfg.maxTransMm > 0.0 && dt > cfg.maxTransMm);
        if (over) ++r.exceed;
    }
    r.exceedFrac = r.solved > 0
                       ? static_cast<double>(r.exceed) / static_cast<double>(r.solved)
                       : 0.0;
    r.reject = cfg.maxExceedFrac >= 0.0 && r.solved > 0 && r.exceedFrac > cfg.maxExceedFrac;
    return r;
}

/// 验收门判定的位姿输入适配（out_.poses 元素：double R[9] + double t[3]，行主存）——
/// 按序与观测快照一一对应
template <class PoseArray>
GbaPoseGateReport gbaPoseGatePoses(const PoseArray& poses, const std::vector<FrameObs>& obs,
                                   const GbaPoseGateConfig& cfg) {
    struct View {
        uint64_t frameId = 0;                         // 占位：按序配对时不读
        cv::Matx33d R;
        cv::Vec3d t;
    };
    std::vector<View> v;
    if (poses.size() != obs.size()) return {};        // 长度不同＝不可按序配对：不判
    v.reserve(poses.size());
    for (const auto& p : poses) {
        View x;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) x.R(a, b) = p.R[3 * a + b];
        x.t = cv::Vec3d(p.t[0], p.t[1], p.t[2]);
        v.push_back(x);
    }
    return gbaPoseGate(v, obs, cfg);
}

} // namespace Scanner::pipeline
