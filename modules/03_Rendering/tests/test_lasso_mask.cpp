// ============================================================================
// test_lasso_mask.cpp — 圈选掩码纯函数单测（261118 P2-13 先行）
// 261211 自 sandbox/ui_render_bench 回迁产线——对齐 test_render_sanity 风格
// ============================================================================
#include <gtest/gtest.h>

#include <vector>

#include "LassoMask.h"

using Scanner::render::LassoMask;
using Scanner::render::buildLassoMask;

namespace {
LassoMask buildPoly(const std::vector<double>& px, const std::vector<double>& py,
                    int vpw, int vph, int shift = 2) {
    LassoMask m;
    buildLassoMask(px, py, vpw, vph, shift, m);
    return m;
}
} // namespace

TEST(LassoMask, SquareInsideOutside) {
    // 100×100 正方形（全分辨率 shift=0——判定语义与旧逐点射线奇偶一致）
    const LassoMask m = buildPoly({10, 110, 110, 10}, {10, 10, 110, 110}, 200, 200, 0);
    EXPECT_TRUE(m.lookup(60, 60));    // 中心在内
    EXPECT_TRUE(m.lookup(15, 100));   // 近边在内
    EXPECT_FALSE(m.lookup(5, 60));    // 左外
    EXPECT_FALSE(m.lookup(150, 60));  // 右外
    EXPECT_FALSE(m.lookup(60, 150));  // 下外
    EXPECT_FALSE(m.lookup(60, 5));    // 上外
}

TEST(LassoMask, Triangle) {
    const LassoMask m = buildPoly({0, 100, 50}, {0, 0, 100}, 200, 200, 0);
    EXPECT_TRUE(m.lookup(50, 30));    // 三角形内部
    EXPECT_FALSE(m.lookup(90, 80));   // 斜边外
    EXPECT_FALSE(m.lookup(5, 60));    // 左侧外
}

TEST(LassoMask, ConcaveUShape) {
    // U 形（凹多边形——even-odd 语义；开口朝 +y）：缺口中央必为外
    const std::vector<double> px = {0, 200, 200, 130, 130, 70, 70, 0};
    const std::vector<double> py = {0, 0, 180, 180, 60, 60, 180, 180};
    const LassoMask m = buildPoly(px, py, 200, 200, 0);
    EXPECT_TRUE(m.lookup(35, 100));   // 左臂内（x<70，y 60~180）
    EXPECT_TRUE(m.lookup(165, 100));  // 右臂内（x>130）
    EXPECT_FALSE(m.lookup(100, 120)); // U 缺口＝外（x 70~130 且 y>60）
    EXPECT_FALSE(m.lookup(100, 165)); // 缺口深处＝外
    EXPECT_TRUE(m.lookup(100, 30));   // 底部横梁内（y<60 全宽）
}

TEST(LassoMask, DegeneratePolygonAllFalse) {
    // <3 顶点＝全空掩码
    const LassoMask m = buildPoly({10, 110}, {10, 10}, 200, 200, 0);
    EXPECT_FALSE(m.lookup(60, 60));
    EXPECT_FALSE(m.lookup(10, 10));
}

TEST(LassoMask, LookupOutOfBoundsFalse) {
    const LassoMask m = buildPoly({10, 110, 110, 10}, {10, 10, 110, 110}, 200, 200, 0);
    EXPECT_FALSE(m.lookup(-5, 60));    // 负坐标（视口外）
    EXPECT_FALSE(m.lookup(60, -5));
    EXPECT_FALSE(m.lookup(250, 60));   // 超掩码尺寸
    EXPECT_FALSE(m.lookup(60, 250));
}

TEST(LassoMask, DownsampledAgreesOnInterior) {
    // 半分辨率（shift=2）与全分辨率在"远离边界 ≥2×步长"的点上一致
    const LassoMask full = buildPoly({10, 610, 610, 10}, {10, 10, 610, 610}, 800, 600, 0);
    const LassoMask half = buildPoly({10, 610, 610, 10}, {10, 10, 610, 610}, 800, 600, 2);
    EXPECT_TRUE(full.lookup(300, 300));
    EXPECT_TRUE(half.lookup(300, 300));
    EXPECT_FALSE(full.lookup(700, 300));
    EXPECT_FALSE(half.lookup(700, 300));
    EXPECT_TRUE(half.lookup(50, 550));   // 内部近角（远离边界 >4px）
    EXPECT_FALSE(half.lookup(5, 300));   // x=5 在正方形外（边界 10，距 5px）
}

TEST(LassoMask, ViewportScaleNoOverflow) {
    // 4K 物理视口量级＋数千边（模拟 Catmull-Rom 800 控制点×10 采样圆）
    std::vector<double> px, py;
    const int edges = 8000;
    const double cx = 1920.0, cy = 1030.0, r = 900.0;
    for (int i = 0; i < edges; ++i) {
        const double a = 2.0 * 3.14159265358979323846 * i / edges;
        px.push_back(cx + r * std::cos(a));
        py.push_back(cy + r * std::sin(a));
    }
    const LassoMask m = buildPoly(px, py, 3840, 2060, 2);
    EXPECT_TRUE(m.lookup(cx, cy));
    EXPECT_FALSE(m.lookup(30, 30));       // 圆外（角部）
    // 行填充不越界（右端 clamp 生效）：极右列查表不崩
    EXPECT_NO_FATAL_FAILURE(m.lookup(3839, cy));
}
