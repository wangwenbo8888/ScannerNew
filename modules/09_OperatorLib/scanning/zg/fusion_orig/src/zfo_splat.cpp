// zfo_splat.cpp — 【261129 原版复刻引擎 ZFO】阶段 4 铺开：线段、权重、角点窗口。
// 依据：docs/plans/orig-port/05-stages-and-weights.md §2.6/§2.7；对账：tests/test_zfo_parity.cpp。
#include "zfo/zfo_splat.h"

#include <cmath>
#include <limits>

namespace zfo {

namespace {
constexpr float kNegInf = -std::numeric_limits<float>::infinity();

inline float Min(float a, float b) { return (a < b) ? a : b; }
inline float Max(float a, float b) { return (a > b) ? a : b; }

/// sgn(v) = (v>0) − (0>v)
inline double Sgn(float v) { return (v > 0.0f ? 1.0 : 0.0) - (0.0f > v ? 1.0 : 0.0); }

/// 原版的下标换算：lo = (int)(0.5·sgn(v) + (double)(v·invGrid))，远离零取整（先截断再加 ±0.5）
inline int IndexLow(float v, float invGrid) {
    return static_cast<int>(0.5 * Sgn(v) + static_cast<double>(v * invGrid));
}
}  // namespace

SplatParams MakeSplatParams(float grid, float coef, float wparam, float radius2, float o18sq, float o34, int n,
                            float windowScale) {
    SplatParams P;
    P.grid = grid;
    // 【261201 调参键】铺开窗口倍数：判定半径 R（gridCoef，上下文门与权重衰减都用它）与枚举半径 r 一起放大；
    // windowScale＝1.0f 时乘法精确，结果与原版逐位相同
    P.gridCoef = grid * coef * windowScale;
    P.r = P.gridCoef * wparam;
    P.coef = coef;
    P.wparam = wparam;
    // vcomiss/jbe：radius² <= O[0x18]² 取 radius²，否则取 O[0x18]²（NaN 取 NaN）
    P.minR2 = !(radius2 > o18sq) ? radius2 : o18sq;
    P.invGrid = static_cast<float>(1.0 / static_cast<double>(grid));
    P.invO34 = static_cast<float>(1.0 / static_cast<double>(o34));
    P.n = n;
    return P;
}

std::vector<SegmentRecord> SplatSegments(const Pnf* pts, const float* T, const float* S, const float* Z, const float* R,
                                         int begin, int count, int n, const SplatParams& P) {
    std::vector<SegmentRecord> out;
    const float minR2 = P.minR2, o34 = P.invO34;
    for (int i = 0; i < count; ++i) {
        const int idx = begin + i;
        if (idx >= n - 1) continue;
        if (T[3 * i] == kNegInf || T[3 * (i + 1)] == kNegInf) continue;      // NaN 不算 −∞
        const Pnf& a = pts[i];
        const Pnf& b = pts[i + 1];
        const float dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
        const float d2 = (dx * dx + dy * dy) + dz * dz;
        if (!(d2 <= minR2)) continue;                                        // minR2 < d2 或任一 NaN → 跳过
        if (a.x == 0.0f && a.y == 0.0f && a.z == 0.0f && b.x == 0.0f && b.y == 0.0f && b.z == 0.0f) continue;
        const float sc = S[idx];
        float m = sc;
        if (idx < 1 || idx >= n - 2) {
            if (sc <= -1e-9f) m = Min(sc, S[idx + 1]);
        } else if (sc <= -1e-9f || S[idx + 1] <= -1e-9f || S[idx - 1] <= -1e-9f || S[idx + 2] <= -1e-9f) {
            m = Min(Min(Min(sc, S[idx - 1]), S[idx + 1]), S[idx + 2]);
        }
        SegmentRecord rec;
        rec.p0[0] = a.x; rec.p0[1] = a.y; rec.p0[2] = a.z;
        rec.p1[0] = b.x; rec.p1[1] = b.y; rec.p1[2] = b.z;
        for (int c = 0; c < 3; ++c) { rec.t0[c] = T[3 * i + c]; rec.t1[c] = T[3 * (i + 1) + c]; }
        // 权重：s = mean(深度)/O[0x34]，d = mean(图像项)，v = 0（EXE 传空）
        const float s = static_cast<float>(0.5 * static_cast<double>(Z[i] + Z[i + 1])) * o34;
        const float aa = static_cast<float>(-1.38 * static_cast<double>(s * s));
        const float dm = static_cast<float>(0.5 * static_cast<double>(R[i] + R[i + 1]));
        const float bb = static_cast<float>(-0.125 * static_cast<double>(dm));
        const float pen = 0.0f;
        // 权重下限 1e-6（0x1807CE2B2，常量 0x358637BD；05 号笔记 §2.7 写的 1e-12 是误读，上下文实现者对账时更正）
        rec.w = Max(1e-6f, std::exp(((bb + aa) + pen) + m));
        rec.pen = pen;
        rec.minScore = m;
        out.push_back(rec);
    }
    return out;
}

std::vector<CornerRecord> SplatCorners(const SegmentRecord& s, const SplatParams& P) {
    std::vector<CornerRecord> out;
    float r = P.r;
    if (s.minScore < -1e-9f) r = r * std::exp(static_cast<float>(static_cast<double>(s.minScore) * 0.0001));
    const float invGrid = P.invGrid, grid = P.grid;
    float lo[3], hi[3];
    for (int c = 0; c < 3; ++c) {
        lo[c] = Min(s.p0[c] - r, s.p1[c] - r);
        hi[c] = Max(s.p0[c] + r, s.p1[c] + r);
    }
    const int ix0 = IndexLow(lo[0], invGrid), ix1 = IndexLow(hi[0], invGrid) + 1;
    const int iy0 = IndexLow(lo[1], invGrid), iy1 = IndexLow(hi[1], invGrid) + 1;
    const int iz0 = IndexLow(lo[2], invGrid), iz1 = IndexLow(hi[2], invGrid) + 1;
    if (ix0 >= ix1) return out;
    for (int ix = ix0; ix < ix1; ++ix)
        for (int iz = iz0; iz < iz1; ++iz)
            for (int iy = iy0; iy < iy1; ++iy) {
                CornerRecord c;
                c.xyz[0] = static_cast<float>(ix) * grid;
                c.xyz[1] = static_cast<float>(iy) * grid;
                c.xyz[2] = static_cast<float>(iz) * grid;
                c.ix = ix; c.iy = iy; c.iz = iz;
                out.push_back(c);
            }
    return out;
}

}  // namespace zfo
