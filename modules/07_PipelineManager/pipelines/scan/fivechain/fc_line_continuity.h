#pragma once
// ============================================================================
// fc_line_continuity.h — 261213 沿单条激光线 3D 深度连续性切段门（纯逻辑）
//
// 背景（探针 diagnostics/fc_probe_261213/cycle_0160..0201 实证）：
//   1. 原整帧单平面门（linePlaneGateMm=15）把高出桌面 30~50mm 的真实立体工件顶面误砍；
//   2. 在工件竖直台阶单目遮挡边（如 cycle_0201 uL=1318..1338）及光滑表面二次反射处，
//      每条激光线会蹦出 2~6 点的跨线错配段（dZ=+5.5~+36.7mm），贴在真表面附近逃过单平面门。
//
// 做法：
//   按 lineId（0..255）分桶（输入点本身按极线行序递增，桶内天然有序），沿每条激光线
//   计算相邻点 3D 欧氏距离：超过 jumpMm 即切新段；凡孤立短段点数 < minRunPts 全部剔除，
//   并在原缓冲就地压缩（同时同步压缩 ids，以便后续可选门继续使用）。
//   - 真实立体工件（即使高出桌面 50mm）：每条线在顶面连续 40~300 点，100% 保留；
//   - 台阶遮挡错配 / 反光碎段（2~6 点且与邻段跳变 >3.5mm）：100% 精准剔除。
// ============================================================================
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace Scanner::pipeline::fc {

struct LineContinuityResult {
    int kept = 0;
    int pruned = 0;
    int runsTotal = 0;
    int runsKept = 0;
};

/// 就地压缩 xyz[3*n]（与可选 ids[n]），按 lineId 沿线做 3D 跳变切段并剔除短碎段。
/// jumpMm <= 0 或 minRunPts <= 1 或 n == 0 时原样不动。
inline LineContinuityResult filterLineContinuity3D(float* xyz, int* ids, int n,
                                                   float jumpMm, int minRunPts) {
    LineContinuityResult res;
    if (!xyz || !ids || n <= 0) return res;
    if (!(jumpMm > 0.0f) || minRunPts <= 1) {
        res.kept = n;
        return res;
    }

    constexpr int kMaxBuckets = 256;
    uint32_t counts[kMaxBuckets] = {};
    for (int i = 0; i < n; ++i) {
        const int lid = ids[i] & 0xFF;
        ++counts[lid];
    }

    uint32_t offsets[kMaxBuckets + 1] = {};
    for (int b = 0; b < kMaxBuckets; ++b) offsets[b + 1] = offsets[b] + counts[b];

    std::vector<int> order(static_cast<size_t>(n));
    uint32_t cursor[kMaxBuckets];
    for (int b = 0; b < kMaxBuckets; ++b) cursor[b] = offsets[b];
    for (int i = 0; i < n; ++i) {
        const int lid = ids[i] & 0xFF;
        order[cursor[lid]++] = i;
    }

    const float jump2 = jumpMm * jumpMm;
    std::vector<uint8_t> keep(static_cast<size_t>(n), 0);

    for (int b = 0; b < kMaxBuckets; ++b) {
        const uint32_t beg = offsets[b];
        const uint32_t end = offsets[b + 1];
        if (beg == end) continue;
        uint32_t rBeg = beg;
        while (rBeg < end) {
            uint32_t rEnd = rBeg + 1;
            while (rEnd < end) {
                const int p0 = order[rEnd - 1];
                const int p1 = order[rEnd];
                const float dx = xyz[3 * p1 + 0] - xyz[3 * p0 + 0];
                const float dy = xyz[3 * p1 + 1] - xyz[3 * p0 + 1];
                const float dz = xyz[3 * p1 + 2] - xyz[3 * p0 + 2];
                if (dx * dx + dy * dy + dz * dz > jump2) break;
                ++rEnd;
            }
            ++res.runsTotal;
            if (static_cast<int>(rEnd - rBeg) >= minRunPts) {
                ++res.runsKept;
                for (uint32_t k = rBeg; k < rEnd; ++k) keep[static_cast<size_t>(order[k])] = 1;
            }
            rBeg = rEnd;
        }
    }

    int w = 0;
    for (int i = 0; i < n; ++i) {
        if (!keep[static_cast<size_t>(i)]) {
            ++res.pruned;
            continue;
        }
        if (w != i) {
            xyz[3 * w + 0] = xyz[3 * i + 0];
            xyz[3 * w + 1] = xyz[3 * i + 1];
            xyz[3 * w + 2] = xyz[3 * i + 2];
            ids[w] = ids[i];
        }
        ++w;
    }
    res.kept = w;
    return res;
}

}  // namespace Scanner::pipeline::fc
