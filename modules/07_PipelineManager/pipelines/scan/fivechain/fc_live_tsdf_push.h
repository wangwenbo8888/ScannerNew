#pragma once
// ============================================================================
// fc_live_tsdf_push.h — 数据 TSDF 快照 → UI 块（纯逻辑）
// 二期步骤 2「并行过渡」；设计 docs/plans/2026-12-20-点云融合切换TSDF-二期-design.md §6.4
//
// 快照是「整表替换」语义（无下标、无增量游标）：
//   已删位置集按位置过滤（FcDeletedPositions::isDeleted，不看下标水位——首点路径靠
//   「登记时的融合点数」划界，快照没有稳定下标，故逐点按位置判）；
//   再按滤后点数做 UI 步长抽稀（fcUiPushStride 同口径：ceil(n/max)）；
//   法线保持三元组（CloudViewHandle::hostLaserNormal＝const float* n×3，与首点路径一致）。
// ============================================================================
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "pipelines/scan/fivechain/fc_session_resume.h"   // FcDeletedPositions

namespace Scanner::pipeline::fc {

struct TsdfPushStats {
    size_t keptBeforeStride = 0;   // 滤掉已删位置后的点数
    size_t stride = 1;             // UI 步长（fcUiPushStride）
};

/// 提取节流判定（261222；全量快照与「点云层隐藏时的只计数」共用同一口径）：
/// 从未提取过（last 为零值）或距上次提取 ≥ minIntervalMs → 到期
inline bool tsdfExtractDue(std::chrono::steady_clock::time_point now,
                           std::chrono::steady_clock::time_point last,
                           int64_t minIntervalMs) {
    if (last.time_since_epoch().count() == 0) return true;
    return std::chrono::duration_cast<std::chrono::milliseconds>(now - last).count() >= minIntervalMs;
}

/// xyz/nrm＝3N 交错（点数取两者较小者）；deleted 可空。输出 outXyz/outNrm＝3M 交错、逐点对齐。
/// 顺序＝先滤已删位置、再对留下的序列按步长抽稀（采样均匀；261222 实现时按用例「先滤后抽」口径修正）。
inline TsdfPushStats composeTsdfPush(const std::vector<float>& xyz, const std::vector<float>& nrm,
                                     const FcDeletedPositions* deleted, size_t maxUiPts,
                                     std::vector<float>& outXyz, std::vector<float>& outNrm) {
    TsdfPushStats st;
    outXyz.clear();
    outNrm.clear();
    const size_t n = std::min(xyz.size(), nrm.size()) / 3;
    const bool filter = deleted && !deleted->empty();
    std::vector<size_t> kept;
    kept.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        if (filter && deleted->isDeleted(xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2])) continue;
        kept.push_back(i);
    }
    st.keptBeforeStride = kept.size();
    st.stride = fcUiPushStride(kept.size(), maxUiPts);
    for (size_t k = 0; k < kept.size(); k += st.stride) {
        const size_t i = kept[k];
        outXyz.insert(outXyz.end(), {xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]});
        outNrm.insert(outNrm.end(), {nrm[3 * i], nrm[3 * i + 1], nrm[3 * i + 2]});
    }
    return st;
}

} // namespace Scanner::pipeline::fc
