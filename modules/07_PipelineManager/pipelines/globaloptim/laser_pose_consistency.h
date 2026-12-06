#pragma once
// ============================================================================
// laser_pose_consistency.h — 激光重放位姿一致性门（体素膨胀；纯逻辑，261206）
//
// 【为什么要】真机趟 4（15:06）：关闭会话的激光重放把同一批 780 万原料点按全局优化位姿
// 重新融合，得到 392 万点；按实时位姿（扫描中实际融合用的）只有 186 万点——修正位姿每
// 10 帧变化 0.4~1.2mm，同一表面上的点被摊进两倍多的体素格＝人工报「全局优化后蹦出来
// 很多点、位置也不对」。既有验收门只看修正幅度（10°/50mm），该趟最大 7.45°/34.7mm
// 刚好通过。
//
// 【做什么】对参与重放的同一批原料点，分别按实时位姿与修正位姿求「占据的体素格数」
//（量化与 09 融合算子同一口径：floor(g/voxel)，g = R·q + t）。正确的修正只会让不同帧
// 看到的同一处表面更重合——格数不变或变少，整体刚体变换也只带栅格重新对齐的百分之几
// 抖动；帧间不自洽的修正让各帧的点彼此错开，格数膨胀。膨胀率超过上限＝位姿修正不可信，
// 放弃优化位姿（沿实时位姿重放＝扫描中看到的点云）。
//
// 纯逻辑：无 CUDA、无全局态；原料点不足（< minPoints）不判定。
// ============================================================================
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "pipelines/globaloptim/laser_edit_exclusion.h"   // cellKey（与融合算子同一量化）

namespace Scanner::pipeline {

/// 一帧参与重放的原料：相机系点（交错 3n float）＋实时位姿与修正位姿（位姿约定同融合
/// 算子：g = R·q + t，R 行主存）
struct LaserVoxelFrame {
    double R0[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    double t0[3] = {0, 0, 0};
    double R1[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    double t1[3] = {0, 0, 0};
    const std::vector<float>* xyz = nullptr;
};

struct LaserVoxelInflationReport {
    bool valid = false;        // 原料点不足（< minPoints）或无激光帧＝不判定
    size_t frames = 0;         // 参与统计的帧数
    size_t points = 0;         // 原料点数
    size_t voxLive = 0;        // 实时位姿下的融合格数
    size_t voxOpt = 0;         // 修正位姿下的融合格数
    double ratio = 1.0;        // voxOpt / voxLive（voxLive=0 时记 1）
};

/// 同一批原料点按一组位姿（optimized=false 实时／true 修正）融合后占据的体素格数；
/// 跳过空指针帧。体素非正 → 0
inline size_t countLaserVoxels(const std::vector<LaserVoxelFrame>& frames, bool optimized,
                               double voxelMm) {
    if (!(voxelMm > 0.0)) return 0;
    size_t total = 0;
    for (const auto& f : frames)
        if (f.xyz) total += f.xyz->size() / 3;
    std::vector<uint64_t> keys;
    keys.reserve(total);
    const double inv = 1.0 / voxelMm;
    for (const auto& f : frames) {
        if (!f.xyz) continue;
        const double* R = optimized ? f.R1 : f.R0;
        const double* t = optimized ? f.t1 : f.t0;
        const std::vector<float>& p = *f.xyz;
        const size_t n = p.size() / 3;
        for (size_t k = 0; k < n; ++k) {
            const double qx = p[3 * k], qy = p[3 * k + 1], qz = p[3 * k + 2];
            keys.push_back(LaserEditExclusion::cellKey(
                R[0] * qx + R[1] * qy + R[2] * qz + t[0],
                R[3] * qx + R[4] * qy + R[5] * qz + t[1],
                R[6] * qx + R[7] * qy + R[8] * qz + t[2], inv));
        }
    }
    std::sort(keys.begin(), keys.end());
    return static_cast<size_t>(std::unique(keys.begin(), keys.end()) - keys.begin());
}

/// 膨胀率报告：原料点少于 minPoints（小样本格数抖动大）不判定
inline LaserVoxelInflationReport laserVoxelInflation(const std::vector<LaserVoxelFrame>& frames,
                                                     double voxelMm, size_t minPoints) {
    LaserVoxelInflationReport r;
    for (const auto& f : frames) {
        if (!f.xyz || f.xyz->empty()) continue;
        ++r.frames;
        r.points += f.xyz->size() / 3;
    }
    if (r.frames == 0 || r.points < minPoints || !(voxelMm > 0.0)) return r;
    r.voxLive = countLaserVoxels(frames, false, voxelMm);
    r.voxOpt = countLaserVoxels(frames, true, voxelMm);
    if (r.voxLive == 0) return r;
    r.ratio = static_cast<double>(r.voxOpt) / static_cast<double>(r.voxLive);
    r.valid = true;
    return r;
}

struct LaserPoseVoxelGateConfig {
    bool   enabled = false;        // 门开关（缺省关＝原行为）
    double maxInflate = 0.05;      // 允许的格数膨胀率上限（voxOpt/voxLive − 1）
    size_t minPoints = 20000;      // 原料点少于本数不判定
};

struct LaserPoseVoxelGateReport {
    LaserVoxelInflationReport inflation;
    bool reject = false;
};

/// 门判定：门关＝不统计不判定（报告为空、不拒绝）；门开＝统计膨胀率，超过上限才拒绝
inline LaserPoseVoxelGateReport laserPoseVoxelGate(const std::vector<LaserVoxelFrame>& frames,
                                                   double voxelMm,
                                                   const LaserPoseVoxelGateConfig& cfg) {
    LaserPoseVoxelGateReport g;
    if (!cfg.enabled || !(voxelMm > 0.0)) return g;
    g.inflation = laserVoxelInflation(frames, voxelMm, cfg.minPoints);
    g.reject = g.inflation.valid && g.inflation.ratio > 1.0 + cfg.maxInflate;
    return g;
}

}  // namespace Scanner::pipeline
