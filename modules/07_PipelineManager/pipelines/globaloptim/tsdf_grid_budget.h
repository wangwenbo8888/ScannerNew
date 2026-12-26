#pragma once
// ============================================================================
// tsdf_grid_budget.h — 收工定档（纯逻辑；无 09 依赖）
// 设计：docs/plans/2026-12-20-点云融合切换TSDF-二期-design.md §5
//
// 背景：Z6 收工重放按请求格长建表；Z6 的 TSDF 表到 85% 容量（2^26 槽 → 约 5,704 万体素）
// 即静默停止新建体素（live_mesh_engine.cu:488，无日志）。按 261220 R1 实测、以该趟真实扫描的
// Z6 网格面积（671,582 mm²）标定，0.1 mm 约 340 槽/mm²，只装得下约 17 万 mm² 表面（约 41×41 cm）
// ——扫稍大的物体，终版点云会静默丢掉后扫的区域。
//
// 做法：建表前按「将要投喂的同一批帧」数各候选格长（请求格长 × 1/2/3/4/5/6/8）下的 TSDF
// 槽数，取第一个装得下预算的（最细）；全超则取最粗候选。请求格长是上限。
//
// 槽数口径与 Z6 VoxelTsdfAccumulator::ingestFrame 一致：每个点写 floor(w/grid) 所在格的
// 8 个角，槽数＝角点 voxel 去重数（R1 实测用的就是这一口径，与真机日志逐数对上）。
// ============================================================================
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>

namespace Scanner::pipeline {

/// 将投喂的一帧：设备系点（3n 个 float，**不持有内存**）＋位姿（OpenCV 世界系；R 行主序 9、t 3）
struct TsdfCountFrame {
    const float* xyz = nullptr;
    int n = 0;
    double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    double t[3] = {0, 0, 0};
};

struct TsdfGridBudgetConfig {
    bool autoFit = true;                 // false＝不数格，按请求格长直接建表（回到旧行为）
    long long budgetSlots = 45000000LL;  // 槽数预算（Z6 有效上限 5,704 万的 79%）
    int maxFactor = 8;                   // 候选格长＝请求格长 × {1,2,3,4,5,6,8} 中 ≤ maxFactor 者
    // 261226 收工「TSDF 接 MC」（设计 §6.2）：槽数估算的带内体系数。countTsdfSlots 数的是「每点 8 个角」
    // 的窄带口径；带截断带的积分每个点写两侧各约 τ 个格，带内体素数≈窄带的 bandFactor 倍（平面几何推算
    // 2.5，真机按「在用槽数／估算数」修正）。估算＝窄带数 × bandFactor 与预算比；≤1 时与原行为相同
    double bandFactor = 1.0;
};

struct TsdfGridCandidate {
    int factor = 1;
    double gridMm = 0.0;
    long long slots = 0;                 // 未超预算：实数；超预算：越过预算时的计数（> budget）
    bool overBudget = false;
};

/// 候选倍数表（升序）：{1,2,3,4,5,6,8} 截到 maxFactor；maxFactor<1 时按 1
inline std::vector<int> tsdfGridFactors(int maxFactor) {
    std::vector<int> out;
    const int cap = std::max(1, maxFactor);
    for (int f : {1, 2, 3, 4, 5, 6, 8})
        if (f <= cap) out.push_back(f);
    return out;
}

/// 数 gridMm 下 frames 的 TSDF 槽数。计数一旦越过 abortAbove 立即停（各线程尽快退出），
/// 返回值 > abortAbove 即表示超限。frames 为空或 gridMm<=0 → 0。
/// 多线程：按帧交错分给 min(硬件线程数, 16) 个 std::thread；临时哈希表 2^20..2^27 槽（≤1 GB）。
inline long long countTsdfSlots(const std::vector<TsdfCountFrame>& frames, double gridMm,
                                long long abortAbove) {
    if (frames.empty() || !(gridMm > 0.0)) return 0;
    constexpr uint64_t kEmpty = 0;                    // 值初始化即空槽，省一遍 1 GB 的置位
    // 表容量按「点数封顶」取：槽数不可能超过 8×点数；小扫描不必分配 1 GB（实测省 ~220 ms）
    size_t nPts = 0;
    for (const auto& f : frames) nPts += static_cast<size_t>(std::max(0, f.n));
    const long long maxKeys =
        std::max<long long>(1, std::min<long long>(abortAbove, static_cast<long long>(nPts) * 8));
    size_t cap = size_t(1) << 20;
    const size_t want = static_cast<size_t>(maxKeys) * 3;
    while (cap < (size_t(1) << 27) && cap < want) cap <<= 1;
    const size_t mask = cap - 1;
    std::vector<std::atomic<uint64_t>> table(cap);    // 0＝空

    // 角点坐标 → 64 位散列（直接存散列值：4500 万键撞 64 位的概率 ~1e-11，可忽略）
    auto hashCell = [](int64_t x, int64_t y, int64_t z) -> uint64_t {
        uint64_t k = static_cast<uint64_t>(x) * 0x9E3779B97F4A7C15ull
                   ^ (static_cast<uint64_t>(y) * 0xC2B2AE3D27D4EB4Full)
                   ^ (static_cast<uint64_t>(z) * 0x165667B19E3779F9ull);
        k ^= k >> 29;
        k *= 0xBF58476D1CE4E5B9ull;
        k ^= k >> 32;
        return k ? k : 1;
    };

    std::atomic<long long> count{0};
    std::atomic<bool> stopFlag{false};
    auto insert = [&](uint64_t key) {
        size_t pos = static_cast<size_t>(key) & mask;
        for (;;) {
            const uint64_t cur = table[pos].load(std::memory_order_acquire);
            if (cur == key) return;                   // 已有
            if (cur == kEmpty) {
                uint64_t expected = kEmpty;
                if (table[pos].compare_exchange_weak(expected, key, std::memory_order_acq_rel)) {
                    count.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
                continue;                            // 被别的线程抢先写入：重读本槽
            }
            pos = (pos + 1) & mask;
        }
    };

    const int nThreads = static_cast<int>(
        std::min<size_t>(16, std::max(1u, std::thread::hardware_concurrency())));
    const double invGrid = 1.0 / gridMm;
    auto worker = [&](int tid) {
        for (size_t fi = static_cast<size_t>(tid); fi < frames.size();
             fi += static_cast<size_t>(nThreads)) {
            if (stopFlag.load(std::memory_order_relaxed)) return;
            const TsdfCountFrame& f = frames[fi];
            if (!f.xyz || f.n <= 0) continue;
            // 与 Z6 ingestFrame 同一串算式（double）
            const double r00 = f.R[0], r01 = f.R[1], r02 = f.R[2], t0 = f.t[0];
            const double r10 = f.R[3], r11 = f.R[4], r12 = f.R[5], t1 = f.t[1];
            const double r20 = f.R[6], r21 = f.R[7], r22 = f.R[8], t2 = f.t[2];
            for (int i = 0; i < f.n; ++i) {
                if ((i & 1023) == 0 && count.load(std::memory_order_relaxed) > abortAbove) {
                    stopFlag.store(true, std::memory_order_relaxed);
                    return;
                }
                const double px = f.xyz[3 * i], py = f.xyz[3 * i + 1], pz = f.xyz[3 * i + 2];
                if (!(std::isfinite(px) && std::isfinite(py) && std::isfinite(pz))) continue;
                const double wx = r00 * px + r01 * py + r02 * pz + t0;
                const double wy = r10 * px + r11 * py + r12 * pz + t1;
                const double wz = r20 * px + r21 * py + r22 * pz + t2;
                const int64_t cx = static_cast<int64_t>(std::floor(wx * invGrid));
                const int64_t cy = static_cast<int64_t>(std::floor(wy * invGrid));
                const int64_t cz = static_cast<int64_t>(std::floor(wz * invGrid));
                for (int dz = 0; dz <= 1; ++dz)
                    for (int dy = 0; dy <= 1; ++dy)
                        for (int dx = 0; dx <= 1; ++dx)
                            insert(hashCell(cx + dx, cy + dy, cz + dz));
            }
        }
    };
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(nThreads - 1));
    for (int t = 1; t < nThreads; ++t) threads.emplace_back(worker, t);
    worker(0);
    for (auto& th : threads) th.join();
    return count.load(std::memory_order_relaxed);
}

/// 候选从细到粗逐档数，返回第一个不超预算的格长；全超则返回最粗候选。
/// 永不细于 reqGridMm。frames 为空或 reqGridMm 非法 → 原样返回 reqGridMm（trace 清空）。
inline double chooseTsdfGrid(double reqGridMm, const std::vector<TsdfCountFrame>& frames,
                             const TsdfGridBudgetConfig& cfg,
                             std::vector<TsdfGridCandidate>* trace = nullptr) {
    std::vector<TsdfGridCandidate> local;
    std::vector<TsdfGridCandidate>& tr = trace ? *trace : local;
    tr.clear();
    if (!(reqGridMm > 0.0) || frames.empty()) return reqGridMm;
    double chosen = reqGridMm;
    const long long budget = std::max<long long>(1LL, cfg.budgetSlots);
    const double band = std::max(1.0, cfg.bandFactor);
    // 带内体素数越过预算即停：窄带计数越过 budget/band 就等价于超预算
    const long long abortAbove = std::max<long long>(1LL, static_cast<long long>(
        static_cast<double>(budget) / band));
    for (int f : tsdfGridFactors(cfg.maxFactor)) {
        TsdfGridCandidate c;
        c.factor = f;
        c.gridMm = std::round(reqGridMm * f * 10000.0) / 10000.0;   // 0.3 而非 0.30000000000000004
        c.slots = countTsdfSlots(frames, c.gridMm, abortAbove);
        c.overBudget = c.slots > abortAbove;
        chosen = c.gridMm;
        tr.push_back(c);
        if (!c.overBudget) break;
    }
    return chosen;
}

} // namespace Scanner::pipeline
