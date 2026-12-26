#pragma once
// ============================================================================
// vram_budget.h — 显存预算（三期全切 §7；人工裁定 261226：上限取总显存的 0.8 倍）。纯逻辑。
//
// 规则：任一由框架发起的显存分配，分配之后空闲显存不得低于总显存的 (1−kVramCapFraction)；
// 不满足就取更小的档或放弃。框架在**建表之前**按它选好表容量与提取缓冲，再告诉 09 算子建多大的表
//——算子零改动（算子构造函数自带的「再留 25%」检查保留，作最后一道防线）。
// 不在本规则之内：算子内部的瞬时分配（数据 TSDF 与收工 mc 表的降档换表，约 1 秒）由算子自带的余量预检约束；
// 实时三角面的四档选档阈值（已留出 3 GB 以上）。
// ============================================================================
#include <algorithm>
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

// ============================================================================
// 261226 收工「TSDF 接 MC」（设计 docs/plans/2026-12-26-收工TSDF接MC出点云-design.md §6.4）：
// mc 模式下框架还给 Marching Cubes 的输出缓冲定额——它们与表一起常驻显存，加起来比表本身还大
//（16 GB 机器按 4500 万槽的预算约 6 GB）。不定额的话，大扫描会在算子构造函数的余量检查上整表建不起来，
// 终版直接掉到「保留会话层快照」。
// 口径与 09 算子 TsdfShellMcCuda::Impl 构造函数的分配逐项对应（算子的「再留 25%」检查保留作最后防线）：
//   表 cap×26 B ＋ 顶点哈希 vCap×36 B（vCap＝≥2×maxVertices 的最小 2 的幂：棱键 8＋压缩号 4＋位置 12＋法线累加 12）
//   ＋ 顶点输出 maxVertices×24 B（xyz＋法线）＋ 三角 maxTriangles×24 B（暂存号与压缩号各一份）
// 输出缓冲按带内估算槽数 est 定：顶点≈0.6 est、三角≈1.0 est（表面立方体≈带内体素的 1/4～1/5、每立方体约
// 2 面、每面约半个顶点——留了近 2 倍余量），夹在 [下限, 上限]；真机按 truncated 标志与「顶点数／估算数」修正。
// ============================================================================
constexpr size_t kMcVhashSlotBytes = 36;            // 顶点哈希每槽字节数
constexpr size_t kMcVertexBytes     = 24;            // 每顶点输出（xyz＋法线）
constexpr size_t kMcTriangleBytes   = 24;            // 每三角输出（暂存号三角＋压缩号三角）
constexpr size_t kMinMcVertices     = 1ull << 20;    // 输出缓冲的下限
constexpr size_t kMinMcTriangles    = 1ull << 21;
constexpr size_t kMaxMcVertices     = 64ull << 20;   // 输出缓冲的上限
constexpr size_t kMaxMcTriangles    = 96ull << 20;
constexpr double kMcVertsPerSlot    = 0.6;           // 带内估算槽数 → 顶点数
constexpr double kMcTrisPerSlot     = 1.0;           // 带内估算槽数 → 三角数

/// 顶点哈希容量：≥2×maxVertices 的最小 2 的幂（下限 1024）——与 09 算子 Impl 构造函数同一式
inline size_t mcVhashCapacity(size_t maxVertices) {
    size_t p = 1024;
    const size_t topBit = size_t(1) << (sizeof(size_t) * 8 - 1);
    const size_t want = maxVertices > topBit ? ~size_t(0) : maxVertices * 2;
    while (p < want && (p & topBit) == 0) p <<= 1;
    return p;
}

/// MC 输出缓冲的字节数（顶点哈希＋顶点输出＋三角）
inline size_t mcBufferBytes(size_t maxVertices, size_t maxTriangles) {
    return mcVhashCapacity(maxVertices) * kMcVhashSlotBytes
         + maxVertices * kMcVertexBytes + maxTriangles * kMcTriangleBytes;
}

/// 输出缓冲按带内估算槽数定额（顶点≈0.6 est、三角≈1.0 est，夹在上下限之间）。
/// 取整用「＋0.5 再截断」：0.6 不是二进制有限小数，1000 万×0.6＝5999999.999…，直接截断会少 1
inline void mcBufferSizesForEstimated(double estSlots, size_t& maxVertices, size_t& maxTriangles) {
    const double est = estSlots > 1.0 ? estSlots : 1.0;
    auto clampSize = [](double v, size_t lo, size_t hi) {
        return static_cast<size_t>(std::min(std::max(v + 0.5, static_cast<double>(lo)),
                                            static_cast<double>(hi)));
    };
    maxVertices  = clampSize(est * kMcVertsPerSlot, kMinMcVertices, kMaxMcVertices);
    maxTriangles = clampSize(est * kMcTrisPerSlot, kMinMcTriangles, kMaxMcTriangles);
}

/// mc 模式一张表连缓冲的总字节数
inline size_t mcTotalBytes(size_t slotCount, size_t maxVertices, size_t maxTriangles) {
    return slotCount * kTsdfSlotBytes + mcBufferBytes(maxVertices, maxTriangles) + 128;
}

struct McVramFit { size_t slotCount = 0; size_t maxVertices = 0; size_t maxTriangles = 0; };

/// 显存预算换算成 mc 模式的「带内槽数预算」：预算内连缓冲一起装得下的最大 est。
/// 每个 2 的幂的表容量对应一段 est（见 tsdfSlotsForEstimated，上界＝cap/1.25），自大到小试各容量的
/// 上界，第一个装得下的即返回；连最小表＋最小缓冲都装不下 → 0（＝没有可用预算）。
///（只试各容量的上界，可能漏掉「大一号的表＋偏小的 est」这种组合——差一档表容量，够用）
inline long long mcSlotBudgetFromVram(size_t freeB, size_t totalB) {
    for (size_t cap = kMaxTsdfSlots; cap >= kMinTsdfSlots; cap >>= 1) {
        const double estMax = static_cast<double>(cap) / 1.25;
        size_t maxV = 0, maxT = 0;
        mcBufferSizesForEstimated(estMax, maxV, maxT);
        const size_t bytes = mcTotalBytes(cap, maxV, maxT);
        if (vramAllocAllowed(freeB, totalB, bytes + bytes / 4, kVramCapFraction))
            return static_cast<long long>(estMax);
    }
    return 0;
}

/// mc 模式建表参数在预算内的选择：表＝tsdfSlotsForEstimated(est)、缓冲按 est。
/// 估算未知（定档关），或估算规模在显存里装不下 → 按显存预算反推的规模（mcSlotBudgetFromVram）定表与
/// 缓冲——两者同步缩，不偏袒任何一方：只减表会让几 GB 的缓冲拖着一个最小表（网格被白白降到极粗）；
/// 只减缓冲会让网格出随机空洞。表小于扫描实际所需时，重放中由降档兜底（格长×2，网格完整但变粗）。
/// 连最小表＋最小缓冲都装不下 → false。
inline bool chooseMcCapacityWithinBudget(double estSlots, size_t freeB, size_t totalB, McVramFit& out) {
    const long long vramBudget = mcSlotBudgetFromVram(freeB, totalB);
    if (vramBudget <= 0) return false;
    const double est = (estSlots > 0.0 && estSlots <= static_cast<double>(vramBudget))
        ? estSlots : static_cast<double>(vramBudget);
    out.slotCount = tsdfSlotsForEstimated(est);
    mcBufferSizesForEstimated(est, out.maxVertices, out.maxTriangles);
    return true;
}

} // namespace Scanner::pipeline
