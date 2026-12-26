#pragma once
// ============================================================================
// replay_count_frames.h — 收工重放的「本帧投不投」结果与数格枚举（纯逻辑）
// 设计：docs/plans/2026-12-20-点云融合切换TSDF-二期-design.md §5（收工定档）
//
// 数格（收工定档）与重放共用同一套「本帧投不投、投哪些点」判定——判定的入参与出参在这里，
// 数格那一遍的枚举也在这里（重放那一遍在 GlobalOptimObject::run 里逐帧记账，不走本函数）。
//
// 【为什么单独成函数（261226 真机第 3 趟）】数格循环原先把 ReplayFramePrep 写在循环外面，
// 而 editEmpty（整帧落在删除区）／editDropped 这些标志从不清零：第一个被删空的帧把 editEmpty
// 置位之后，后面所有帧都被当成空帧跳过——有未定案圈选删除的那趟只数到 1 帧 12,320 点（实放 959 帧），
// 收工表按这个估算建成 100 万槽，重放中降档两次，0.1 mm 档出的是 0.4 mm 网格。
// 教训：prep 必须每帧新起一份。
// ============================================================================
#include <cstddef>
#include <cstdint>
#include <vector>

namespace Scanner::pipeline {

/// 某一帧的重放投喂判定结果（由调用方的 prepReplayFrame 填写）
struct ReplayFramePrep {
    const std::vector<float>* xyz = nullptr;   // 将投喂的点（可能指向调用方的过滤缓冲）
    const double* R = nullptr;
    double t[3] = {0.0, 0.0, 0.0};
    bool dzApplied = false;                     // 本帧做了 dz 对齐
    bool dzNoData = false;                      // 开了 dz 对齐但本帧无可用 dz
    bool editDropped = false;                   // 有原料点被删除账本过滤掉
    size_t editDroppedCount = 0;
    bool editEmpty = false;                     // 整帧原料都在被删格里
};

enum class ReplayFrameSkip : uint8_t { None, Quarantined, NoSlot, Gated, DzDropped };

/// 数格枚举：对 0..frameCount-1 每帧调用 prepReplayFrame(i, prep)，放行且有点的帧交给 store(prep)。
/// prep 每帧新起一份——标志不得跨帧残留（见文件头）。
template <class PrepFn, class Store>
inline void forEachCountedFrame(size_t frameCount, PrepFn&& prepReplayFrame, Store&& store) {
    for (size_t i = 0; i < frameCount; ++i) {
        ReplayFramePrep prep;
        if (prepReplayFrame(i, prep) != ReplayFrameSkip::None) continue;
        if (!prep.xyz || prep.xyz->empty() || prep.editEmpty) continue;
        store(prep);
    }
}

} // namespace Scanner::pipeline
