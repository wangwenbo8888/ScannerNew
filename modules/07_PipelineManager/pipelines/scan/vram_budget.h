#pragma once
// ============================================================================
// vram_budget.h — 显存预算（三期全切 §7；人工裁定 261226：上限取总显存的 0.8 倍）。纯逻辑。
//
// 规则：任一由框架发起的显存分配，分配之后空闲显存不得低于总显存的 (1−kVramCapFraction)；
// 不满足就取更小的档或放弃。框架在**建表之前**按它选好表容量与提取缓冲，再告诉 09 算子建多大的表
//——算子零改动（算子构造函数自带的「再留 25%」检查保留，作最后一道防线）。
// 不在本规则之内：算子内部的瞬时分配（数据 TSDF 降档换表，约 1 秒）由算子自带的余量预检约束；
// 实时三角面的四档选档阈值（已留出 3 GB 以上）。
// ============================================================================
#include <cstddef>

namespace Scanner::pipeline {

constexpr double kVramCapFraction      = 0.80;        // 上限＝总显存的 0.8 倍
constexpr size_t   kTsdfSlotBytes      = 26;          // 数据 TSDF 每槽字节数（09 算子 SoA：8+4+4+4+2+4）
constexpr size_t   kTsdfSurfacePtBytes = 24;          // 每个表面点（xyz＋法线）字节数
constexpr size_t   kMinTsdfSlots       = 1ull << 20;  // 预算不足时表容量的下限（约 26 MB）
constexpr size_t   kMinTsdfSurfacePts  = 1ull << 16;  // 提取缓冲的下限

/// 分配 needB 之后，空闲显存仍不低于总显存的 (1−capFraction) 才允许。
/// 取不到总显存（totalB=0）或连需求都装不下 → false。
inline bool vramAllocAllowed(size_t freeB, size_t totalB, size_t needB, double capFraction) {
    if (totalB == 0 || freeB < needB) return false;
    const size_t reserveB = static_cast<size_t>((1.0 - capFraction) * static_cast<double>(totalB));
    return freeB - needB >= reserveB;
}

/// 数据 TSDF 建表参数在预算内的选择：从请求的表容量（2 的幂）与提取缓冲（表面点数）出发，
/// 先把表逐次减半到 minSlots，表已最小再把缓冲减半到 minSurface，取第一组允许的；都不允许 → false。
/// 裕量 1.25：与 09 算子构造函数的余量检查同口径——框架选得的算子一定建得起来。
struct TsdfVramFit { size_t slotCount = 0; size_t maxSurfacePoints = 0; };
inline bool chooseTsdfCapacityWithinBudget(size_t reqSlots, size_t reqSurface,
                                           size_t freeB, size_t totalB, TsdfVramFit& out) {
    size_t cap = reqSlots, surf = reqSurface;
    for (;;) {
        const size_t bytes = cap * kTsdfSlotBytes + surf * kTsdfSurfacePtBytes + 64;
        const size_t needB = bytes + bytes / 4;
        if (vramAllocAllowed(freeB, totalB, needB, kVramCapFraction)) {
            out.slotCount = cap;
            out.maxSurfacePoints = surf;
            return true;
        }
        if (cap > kMinTsdfSlots) { cap >>= 1; continue; }
        if (surf > kMinTsdfSurfacePts) { surf >>= 1; continue; }
        return false;
    }
}

constexpr size_t kMaxTsdfSlots = 1ull << 26;        // 实时表与重放表的容量上限

/// 收工重放表的请求容量（设计 §6.4）：不小于 1.25×估算槽数的最小 2 的幂，夹在 [kMinTsdfSlots, kMaxTsdfSlots]；
/// 估算未知（estSlots ≤ 0）→ kMaxTsdfSlots
inline size_t tsdfSlotsForEstimated(double estSlots) {
    if (!(estSlots > 0.0)) return kMaxTsdfSlots;
    const double want = 1.25 * estSlots;
    size_t p = kMinTsdfSlots;
    while (static_cast<double>(p) < want && p < kMaxTsdfSlots) p <<= 1;
    return p;
}

} // namespace Scanner::pipeline
