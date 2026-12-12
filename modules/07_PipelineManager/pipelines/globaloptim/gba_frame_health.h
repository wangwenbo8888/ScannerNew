#pragma once
// ============================================================================
// gba_frame_health.h — 261212 自 zg_chain 沙盒移植：BA 后逐帧体检（纯逻辑）
// ----------------------------------------------------------------------------
// 对齐沙盒 zg/globalba/zg_ba_post.h 的 baPostResidualPass：
//   GBA 优化回写位姿和全局标志点后，做一遍逐观测三维残差统计：
//     sensor 系预测 = Rᵀ · (X_global − t)
//     r = ‖pred − obs‖₂
//   对每帧统计有效观测数 n 与帧内 RMS = sqrt(Σr² / n)：
//     若 n < replayMinObs 或 RMS > replayResidMm → 标为隔离（不参与激光重放）
// 缺省 enabled=false（原产线行为零变化）。纯头文件无 GPU/OSG 依赖，可无头单测。
// ============================================================================
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "base/types.h"
#include "pipelines/scan/FrameObsAccumulator.h"
#include "scanning/global_optim/global_ba_cpu.h"

namespace Scanner::pipeline {

struct GbaFrameHealthConfig {
    bool   enabled = false;          // 总开关（默认关＝零回归）
    double replayResidMm = 2.0;      // 帧内标志点三维残差 RMS 上限（mm；产线 3 阶多项式平滑口径建议 ≥2.0）
    int    replayMinObs = 0;         // 帧内有效全局标志点观测下限（0＝不因少观测误杀已过融合门的激光帧）
    double maxQuarantineFrac = 0.5;  // 故障安全率帽：拟隔离帧占比超此上限时自动撤销隔离防清空整趟点云（0＝不限）
};

struct GbaFrameHealthResult {
    std::vector<uint8_t> quarantined;   // 与 obs 等长：1＝隔离（不进重放），0＝通过
    size_t evaluatedFrames = 0;
    size_t quarantinedCount = 0;
    size_t rawQuarantinedCount = 0;     // 触发故障安全前的拟隔离帧数
    bool   trippedFailsafe = false;     // 是否触发了故障安全率帽撤销
    double rmse3dMm = -1.0;
};

inline GbaFrameHealthResult evaluateGbaFrameHealth(
    const std::vector<FrameObs>& obs,
    const std::vector<Scanner::Pose>& poses,
    const std::vector<calib::GlobalMarker>& gbaMarkers,
    const GbaFrameHealthConfig& cfg) {
    GbaFrameHealthResult res;
    res.quarantined.assign(obs.size(), 0);
    if (!cfg.enabled || obs.empty() || poses.size() != obs.size() || gbaMarkers.empty()) {
        return res;
    }

    std::unordered_map<int, const calib::GlobalMarker*> markerById;
    markerById.reserve(gbaMarkers.size() * 2);
    for (const auto& m : gbaMarkers) {
        markerById[m.globalId] = &m;
    }

    double sumSqAll = 0.0;
    size_t cntAll = 0;

    for (size_t i = 0; i < obs.size(); ++i) {
        const auto& fo = obs[i];
        const auto& po = poses[i];
        double sumSq = 0.0;
        int cnt = 0;
        for (const auto& mo : fo.markerObs) {
            if (mo.globalId < 0) continue;
            const auto it = markerById.find(mo.globalId);
            if (it == markerById.end()) continue;
            const auto* gm = it->second;
            // sensor 系预测 = Rᵀ·(X − t)
            const double gx = gm->X.x - po.t[0];
            const double gy = gm->X.y - po.t[1];
            const double gz = gm->X.z - po.t[2];
            const double px = po.R[0] * gx + po.R[3] * gy + po.R[6] * gz;
            const double py = po.R[1] * gx + po.R[4] * gy + po.R[7] * gz;
            const double pz = po.R[2] * gx + po.R[5] * gy + po.R[8] * gz;
            const double dx = px - mo.xyz[0];
            const double dy = py - mo.xyz[1];
            const double dz = pz - mo.xyz[2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (!std::isfinite(r2)) continue;
            sumSq += r2;
            ++cnt;
            sumSqAll += r2;
            ++cntAll;
        }
        ++res.evaluatedFrames;
        const double rms = (cnt > 0) ? std::sqrt(sumSq / static_cast<double>(cnt)) : -1.0;
        const bool badObs = (cfg.replayMinObs > 0 && cnt < cfg.replayMinObs);
        const bool badRms = (cnt > 0 && rms > cfg.replayResidMm);
        if (badObs || badRms) {
            res.quarantined[i] = 1;
            ++res.quarantinedCount;
        }
    }
    if (cntAll > 0) {
        res.rmse3dMm = std::sqrt(sumSqAll / static_cast<double>(cntAll));
    }
    res.rawQuarantinedCount = res.quarantinedCount;
    // 故障安全率帽（261212 修复 P3：防止门限过严把整趟 99% 点云清光）
    if (cfg.maxQuarantineFrac > 0.0 && res.evaluatedFrames > 0) {
        const double frac = static_cast<double>(res.quarantinedCount) /
                            static_cast<double>(res.evaluatedFrames);
        if (frac > cfg.maxQuarantineFrac) {
            res.quarantined.assign(obs.size(), 0);
            res.quarantinedCount = 0;
            res.trippedFailsafe = true;
        }
    }
    return res;
}

}  // namespace Scanner::pipeline
