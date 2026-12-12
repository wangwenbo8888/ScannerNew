// zfo_inputs.cpp — 【261130 原版复刻引擎 ZFO】按扫描线排序（与转储工具 zfo_dump.cpp 的串线同一算法）。
#include "zfo/zfo_inputs.h"

#include <cmath>
#include <unordered_map>

namespace zfo {

void OrderAlongScanLines(const float* xyz, int n, std::vector<int>& order, float maxStep) {
    order.clear();
    if (n < 3) {
        for (int i = 0; i < n; ++i) order.push_back(i);
        return;
    }
    std::unordered_map<long long, std::vector<int>> grid;
    grid.reserve(size_t(n) * 2);
    // 格子边长取 max(1 mm, maxStep)：步长以内的邻居必在 ±1 格内。【261201 更正】此前格子固定 1 mm，maxStep＞1 mm 时
    // 超出邻格的点根本查不到，步长实际上限在约 2 mm（调参键 origChainStepMm 因此不起作用）。maxStep≤1 mm 时格子不变，
    // 排序结果与此前逐位相同。
    const float cell = (maxStep > 1.0f) ? maxStep : 1.0f;
    for (int i = 0; i < n; ++i) {
        const long long kx = (long long)std::floor(xyz[3 * i] / cell), ky = (long long)std::floor(xyz[3 * i + 1] / cell),
                       kz = (long long)std::floor(xyz[3 * i + 2] / cell);
        grid[(kx * 1000003 + ky) * 1000003 + kz].push_back(i);
    }
    std::vector<char> used(size_t(n), 0);
    order.reserve(size_t(n));
    auto nearest = [&](int from) {
        double best = maxStep;
        int bestJ = -1;
        const long long kx = (long long)std::floor(xyz[3 * from] / cell), ky = (long long)std::floor(xyz[3 * from + 1] / cell),
                       kz = (long long)std::floor(xyz[3 * from + 2] / cell);
        for (int dx = -1; dx <= 1; ++dx)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dz = -1; dz <= 1; ++dz) {
                    const auto it = grid.find(((kx + dx) * 1000003 + (ky + dy)) * 1000003 + (kz + dz));
                    if (it == grid.end()) continue;
                    for (int j : it->second) {
                        if (used[j]) continue;
                        const double ex = double(xyz[3 * j]) - xyz[3 * from], ey = double(xyz[3 * j + 1]) - xyz[3 * from + 1],
                                     ez = double(xyz[3 * j + 2]) - xyz[3 * from + 2];
                        const double d2 = ex * ex + ey * ey + ez * ez;
                        if (d2 < best * best) { best = std::sqrt(d2); bestJ = j; }
                    }
                }
        return bestJ;
    };
    std::vector<int> fwd, bwd;
    for (int i = 0; i < n; ++i) {
        if (used[i]) continue;
        fwd.clear();
        bwd.clear();
        int cur = i;
        used[i] = 1;
        fwd.push_back(i);
        while (true) {
            const int j = nearest(cur);
            if (j < 0) break;
            used[j] = 1;
            fwd.push_back(j);
            cur = j;
        }
        cur = i;
        while (true) {
            const int j = nearest(cur);
            if (j < 0) break;
            used[j] = 1;
            bwd.push_back(j);
            cur = j;
        }
        for (auto it = bwd.rbegin(); it != bwd.rend(); ++it) order.push_back(*it);
        for (int j : fwd) order.push_back(j);
    }
}

}  // namespace zfo
