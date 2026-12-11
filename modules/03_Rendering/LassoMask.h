#pragma once
// ============================================================================
// LassoMask.h — 圈选多边形栅格化掩码（纯函数；261118 P2-13）
//
// 职责：把闭合多边形一次扫描线填充（even-odd，与旧逐点射线奇偶同判定式）
// 成降采样位掩码，逐顶点判断从 O(N·E) 降为 O(1) 查表——Catmull-Rom 平滑后
// 边数可达数千（800 控制点×10 采样），百万顶点×数千边的旧路径秒级冻结，
// 掩码版 <100ms。
// 降采样 shift=2（边界差 ≤2 物理像素——圈选手感无感；4K 视口掩码 ≈2MB）。
// 依赖仅 std——无 Qt/OSG，可单测（tests/test_lasso_mask.cpp）。
// 261211 自 sandbox/ui_render_bench 回迁产线（随 collectLassoHits 整体走）。
// ============================================================================
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace Scanner::render {

struct LassoMask {
    int w = 0, h = 0;               // 掩码分辨率（视口边各 ÷ 2^shift）
    int shift = 2;                  // 降采样因子（0=全分辨率）
    std::vector<uint8_t> cells;     // 行主序 w×h（1=多边形内）

    /// 屏幕像素坐标查表（域外恒 false）
    bool lookup(double sx, double sy) const {
        if (w <= 0 || h <= 0) return false;
        const double s = static_cast<double>(1 << shift);
        const int c = static_cast<int>(std::floor(sx / s));
        const int r = static_cast<int>(std::floor(sy / s));
        if (c < 0 || r < 0 || c >= w || r >= h) return false;
        return cells[static_cast<size_t>(r) * static_cast<size_t>(w) +
                     static_cast<size_t>(c)] != 0;
    }
};

/// even-odd 扫描线填充。px/py＝多边形顶点（屏幕像素坐标，同旧
/// isPointInPolygon2D 的射线判定式：(py[i]>sy) != (py[j]>sy)）；
/// vpw/vph＝视口物理像素——掩码尺寸＝各边 ÷2^shift 向下取整（至少 1）
inline void buildLassoMask(const std::vector<double>& px,
                           const std::vector<double>& py,
                           int vpw, int vph, int shift, LassoMask& out)
{
    out.shift = shift;
    const double s = static_cast<double>(1 << shift);
    out.w = std::max(1, static_cast<int>(vpw / s));
    out.h = std::max(1, static_cast<int>(vph / s));
    out.cells.assign(static_cast<size_t>(out.w) * static_cast<size_t>(out.h), 0);

    const size_t n = px.size();
    if (n < 3 || py.size() != n) return;   // 退化多边形＝全掩码空

    std::vector<double> xs;
    xs.reserve(64);
    for (int r = 0; r < out.h; ++r) {
        const double sy = (r + 0.5) * s;   // 行中心的屏幕像素 y
        xs.clear();
        for (size_t i = 0, j = n - 1; i < n; j = i++) {
            const double y0 = py[i], y1 = py[j];
            if ((y0 > sy) == (y1 > sy)) continue;   // 不跨越该行
            const double t = (sy - y0) / (y1 - y0);
            xs.push_back(px[i] + t * (px[j] - px[i]));
        }
        std::sort(xs.begin(), xs.end());
        uint8_t* row = &out.cells[static_cast<size_t>(r) * out.w];
        for (size_t k = 0; k + 1 < xs.size(); k += 2) {
            // 中心 (c+0.5)*s ∈ [xs[k], xs[k+1]] 的列
            int c0 = static_cast<int>(std::ceil(xs[k] / s - 0.5));
            int c1 = static_cast<int>(std::floor(xs[k + 1] / s - 0.5));
            if (c0 < 0) c0 = 0;
            if (c1 > out.w - 1) c1 = out.w - 1;
            for (int c = c0; c <= c1; ++c) row[c] = 1;
        }
    }
}

} // namespace Scanner::render
