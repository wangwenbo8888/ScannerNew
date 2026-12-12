// zfo_reconstruct_cubes.cpp — 【261130 原版复刻引擎 ZFO】MC 表登记、阈值表、每键汇总（取立方）
// 依据：docs/plans/orig-port/04-reconstruct.md §4.14～§4.15、§5.1～§5.2；01-entry-store.md ②-16/②-17；
//       伪码 pf_audit\pseudo_all（1807fafb0 / 1807fc160 / 1807f9dd0 / 1807f49e0 / 1807f4d10 / 1807f52d0 / 1807f5420 /
//       18079aba0 / 18079bc50 / 18079b030 / 18079a510 / 18079a600）与 zfo_re\04\pseudo_extra\180840b10；
//       反汇编 zfo_impl\reconstruct\agg_dis.txt（0x180840B10 各调用点的实参）。实参含义以反汇编为准：
//       FUN_1807FAFB0/FC160/F9DD0 的 (g, c, s38＝−16, s40, P, 轴向量, 桶, w2, w1, A＝数组2, B＝数组5, C＝数组4, D＝数组3,
//       |v|, d·n, n, T, out)。
#include <algorithm>
#include <cmath>
#include <limits>
#include <set>

#include "zfo/zfo_reconstruct_detail.h"

namespace zfo {
namespace recon {

namespace {

constexpr float kInf = std::numeric_limits<float>::infinity();

}  // namespace

/// 0x1807F4720：d＝n·m（不翻转 n），out＝round((pos − d·n)·inv)·scale；返回 d。
/// 精度按反汇编（04b B4）：m＝(float)((double)Sa·(1/(double)Σw))；d＝(my·ny＋mx·nx)＋mz·nz（float）；
/// 取整＝cvttsd2si((double)sgn·0.5＋(double)(x·inv))
float SnapFoot(const Rec& r, const Entry& e, float scale, float inv, float* out) {
    const double invW = 1.0 / static_cast<double>(e.sumW);
    const float m[3] = {static_cast<float>(static_cast<double>(e.Sa[0]) * invW), static_cast<float>(static_cast<double>(e.Sa[1]) * invW),
                        static_cast<float>(static_cast<double>(e.Sa[2]) * invW)};
    const float d = m[1] * r.n[1] + m[0] * r.n[0] + m[2] * r.n[2];
    out[0] = r.pos[0] - d * r.n[0];
    out[1] = r.pos[1] - d * r.n[1];
    out[2] = r.pos[2] - d * r.n[2];
    for (int a = 0; a < 3; ++a) {
        const float x = inv * out[a];
        const int sg = (0.0f < x) - (x < 0.0f);
        out[a] = static_cast<float>(static_cast<int>(static_cast<double>(sg) * 0.5 + static_cast<double>(x))) * scale;
    }
    return d;
}

/// 0x1807A2240：登记到 P ± (h,h,h) 的 8 个键。第一个键的取整用 float 算，其余七个用 double 算（原版如此）
void Register8(float g, const float* P, Mem mem, McTable& mc) {
    const float h = g * 0.5f;
    const float inv = 1.0f / h;
    static const int8_t s[8][3] = {{-1, -1, -1}, {1, -1, -1}, {-1, 1, -1}, {-1, -1, 1}, {1, 1, -1}, {1, -1, 1}, {-1, 1, 1}, {1, 1, 1}};
    for (int k = 0; k < 8; ++k) {
        int kk[3];
        for (int a = 0; a < 3; ++a) {
            const float v = (s[k][a] < 0 ? -h : h) + P[a];
            const int sg = (0.0f < v) - (v < 0.0f);
            if (k == 0) kk[a] = static_cast<int>(static_cast<float>(sg) * 0.5f + inv * v);
            else kk[a] = static_cast<int>(static_cast<double>(sg) * 0.5 + static_cast<double>(inv * v));
        }
        mc[MakeKey(kk[0], kk[1], kk[2])].push_back(mem);
    }
}

namespace {


/// 0x18079D960：取 |分量| 最大的坐标轴单位向量（并列取后者：x 须严格最大）
void DominantAxis(const float* v, float* out) {
    out[0] = out[1] = out[2] = 0.0f;
    const float ax = std::fabs(v[0]), ay = std::fabs(v[1]), az = std::fabs(v[2]);
    if (ax <= ay || ax <= az) {
        if (ay <= az) out[2] = 1.0f; else out[1] = 1.0f;
    } else {
        out[0] = 1.0f;
    }
}

// ---------------------------------------------------------------------------------------------
// 阈值表 T（0x18079BC50 → 0x18079A600 ×4、0x18079A510、0x18079B030）
// ---------------------------------------------------------------------------------------------
double ThrPoly(float g, int idx) {
    const float g2 = g * g;
    switch (idx) {
        case 0:
            if (5.0f <= g) return 0.08;
            if (0.65f <= g)
                return ((std::pow(g, 5.0f) * 4.90092816272188e-05 - std::pow(g, 4.0f) * 0.000319259609956792) + std::pow(g, 3.0f) * 0.000543513089736963) +
                       (g2 * 0.00259341014331911 - g * 0.0014250385182277) + 0.000765394790655052;
            if (0.2f <= g) return 0.001;
            return 4e-05 / ((static_cast<double>(g) - 0.2) * (static_cast<double>(g) - 0.2) * 9.33333333333334 + 0.04);
        case 1:
            if (5.0f <= g) return 1.0;
            if (2.0f <= g)
                return ((std::pow(g, 5.0f) * 0.00179140698749417 - std::pow(g, 4.0f) * 0.0240250180166543) + std::pow(g, 3.0f) * 0.098638317209392) -
                       g2 * 0.0828915074117461 + g * 0.0318267556713429 + 0.00102363487266996;
            if (0.57f <= g) return std::pow(g, 3.0f) * 0.0413180229524928 - g2 * 0.0405386432820907 + g * 0.0123943588240409 + 0.00682191020720146;
            if (0.2f <= g) return 0.008;
            return 0.00032039119999999996 / ((static_cast<double>(g) - 0.2) * (static_cast<double>(g) - 0.2) * 33.8212463304265 + 0.04);
        case 2:
            if (4.0f <= g) return 1.5;
            if (0.5f <= g)
                return ((std::pow(g, 2.0f) * 0.00628571428571449 - std::pow(g, 3.0f) * 0.0795238095238113) + g2 * 0.370000000000005) - g * 0.247619047619053 +
                       0.0508571428571446;
            if (0.2f <= g) return 0.01;
            return 0.0004 / ((static_cast<double>(g) - 0.2) * (static_cast<double>(g) - 0.2) * 33.7777777777778 + 0.04);
        default:
            if (4.0f <= g) return 5.0;
            if (1.0f <= g)
                return ((std::pow(g, 4.0f) * 0.22952380952381 - std::pow(g, 3.0f) * 1.87857142857143) + g2 * 5.03333333333333) - g * 3.89285714285714 +
                       1.50857142857143;
            if (g < 0.4f) {
                if (0.3f <= g) return 0.3;
                if (g < 0.05f) return 5e-05 / ((static_cast<double>(g) - 0.05) * (static_cast<double>(g) - 0.05) * 1.5625 + 0.0025);
                return std::pow(g, 3.0f) * 32.6666666666667 - g2 * 12.1 + g * 1.84333333333334 - 0.046;
            }
            return std::pow(g, 3.0f) * 2.58333333333332 - g2 * 8.57499999999997 + g * 9.14166666666664 - 2.14999999999999;
    }
}

/// 0x18079A510
double ThrA510(float g) {
    if (4.0f <= g || 1.0f <= g) return 0.8;
    if (0.3f <= g)
        return std::pow(g, 3.0f) * 0.173392214771865 - g * g * 0.19875328821678 + g * 0.0744568974257352 + 0.00089603634264928;
    if (0.2f <= g) return 0.0100268994297;
    return 0.0004 / ((static_cast<double>(g) - 0.2) * (static_cast<double>(g) - 0.2) * 1.7777777777778 + 0.04);
}

struct ThrTable {
    double T[18];                        // +0x00..+0x88
    double epsG;                         // +0x88（T[17]）
    double sigma;                        // +0x90（0.01）
    int maxBins;                         // +0x98（100，未用）
    int nBins = 0, nSeg = 0;             // 直方图箱数、分段数（诊断）
    float c = 0.0f;                      // min(1, 键均值最大值)（诊断）
    std::vector<std::pair<float, float>> bins;   // +0xA0：每箱 {T, σ}
};

/// 0x18079BC50 ＋ 0x18079B030：由格子尺寸与全体 MC 表键上的 |数组2| 直方图得到阈值表
ThrTable BuildThrTable(const Work& w, const McTable& mc) {
    ThrTable t;
    const float g = w.g;
    double ad[4];
    for (int k = 0; k < 4; ++k) ad[k] = ThrPoly(g, k);
    t.T[4] = 1.0;
    t.T[0] = ad[0];
    t.T[1] = ad[1] * t.T[4];
    t.T[2] = ad[2] * t.T[4];
    t.T[3] = ad[3] * t.T[4];
    const double dVar4 = (ad[2] * ad[2]) / 0.0001;
    const double dVar1 = ad[2] - ad[3] * t.T[4];
    t.T[5] = ((t.T[0] * t.T[0]) / 0.1 - t.T[0] * t.T[0]) / ((t.T[0] - t.T[1]) * (t.T[0] - t.T[1]));
    t.T[6] = (dVar4 - ad[2] * ad[2]) / (dVar1 * dVar1);
    t.T[11] = 0.5;
    const double dVar3 = ThrA510(g);
    t.T[8] = 1.0;
    t.T[7] = dVar3;
    t.T[12] = dVar3;
    t.T[9] = 0.05;
    t.T[10] = 0.05;
    t.T[16] = 0.5;
    t.T[13] = 1.0;
    t.T[14] = 0.05;
    t.T[15] = 0.05;
    if (0.11f < g) t.epsG = (1.99f <= g) ? 0.003 : 1e-3;
    else t.epsG = 1e-4;
    t.T[17] = t.epsG;
    t.sigma = 0.01;
    t.maxBins = 100;
    // 0x18079B030 主体：每个键的 |数组2| 均值/最小/最大（OpenMP 内核 0x18083B0A0 的串行版）
    const size_t nKeys = mc.size();
    std::vector<float> meanL(nKeys, 0.0f), minL(nKeys, 0.0f), maxL(nKeys, 0.0f);
    {
        size_t i = 0;
        for (const auto& kv : mc) {
            float sum = 0.0f, mx = kInf, mn = -kInf;     // xmm2 = −inf（最大值累加器）、xmm3 = +inf（最小值累加器）
            mx = -kInf; mn = kInf;
            const size_t cnt = kv.second.size();
            for (const Mem& m : kv.second) {
                const int32_t idx = m.l2 < 0 ? w.ent[size_t(m.ent)].idx4 : w.l2[size_t(m.l2)].idx4;
                const float v = std::fabs(w.a2[size_t(idx)]);
                sum += v;
                mx = std::max(v, mx);
                mn = std::min(v, mn);
            }
            if (cnt >= 1) {
                meanL[i] = sum / static_cast<float>(cnt);
                minL[i] = mn;
                maxL[i] = mx;
            }
            ++i;
        }
    }
    float maxMean = -kInf;
    for (size_t i = 0; i < nKeys; ++i) maxMean = std::max(meanL[i], maxMean);
    const float c = std::min(1.0f, maxMean);
    const int nBins = static_cast<int>(static_cast<double>(c) / t.epsG + 1.0);
    std::vector<float> centers(size_t(nBins) + 1, 0.0f);
    for (int i = 0; i <= nBins; ++i) centers[size_t(i)] = static_cast<float>(static_cast<double>(i) * t.epsG);
    std::vector<std::pair<float, float>> acc(size_t(nBins) + 1, {0.0f, 0.0f});
    std::vector<int> counts(size_t(nBins) + 1, 0);
    for (size_t i = 0; i < nKeys; ++i) {
        for (int b = 0; b < nBins; ++b) {
            if (centers[size_t(b)] <= meanL[i] && meanL[i] < centers[size_t(b) + 1]) {
                ++counts[size_t(b)];
                acc[size_t(b)].first += minL[i];
                acc[size_t(b)].second += maxL[i];
            }
        }
    }
    // 分段：累加到 ≥ 100 个键为一段
    std::vector<int> remap(size_t(nBins), 0);
    struct Seg { float cnt, mn, mx; };
    std::vector<Seg> segs;
    float X = 0.0f, Y = 0.0f;
    int cnt = 0, lastCnt = 0;
    bool fresh = false;
    bool first = true;
    for (int b = 0; b < nBins; ++b) {
        remap[size_t(b)] = static_cast<int>(segs.size());
        int probe;
        if (b == 0 || fresh) {
            cnt = counts[size_t(b)];
            X = acc[size_t(b)].first;
            Y = acc[size_t(b)].second;
            first = true;
            lastCnt = cnt;
            probe = cnt;
        } else {
            probe = lastCnt;
        }
        if (probe < 100) {
            fresh = false;
            if (!first) {
                cnt += counts[size_t(b)];
                X += acc[size_t(b)].first;
                Y += acc[size_t(b)].second;
            } else {
                cnt = counts[size_t(b)];
                X = acc[size_t(b)].first;
                Y = acc[size_t(b)].second;
                first = false;
            }
            lastCnt = cnt;
            if (cnt < 100) continue;
        }
        segs.push_back({static_cast<float>(cnt), X, Y});
        X = 0.0f; Y = 0.0f;
        fresh = true;
        cnt = lastCnt;
    }
    const int nSeg = static_cast<int>(segs.size());
    t.nBins = nBins; t.nSeg = nSeg; t.c = c;
    for (int b = 0; b < nBins; ++b) {
        if (nSeg < 2) remap[size_t(b)] = 0;
        else if (nSeg - 1 <= remap[size_t(b)]) remap[size_t(b)] = nSeg - 2;
    }
    for (Seg& s : segs) {
        if (0.0f < s.cnt) {
            // 04b ★I（0x18079B9DE vdivss xmm1,xmm10,xmm0；xmm10＝1.0）：除数是 1.0/cnt，不乘 c（c 只进 nBins）
            const float k = 1.0f / s.cnt;
            s.mn = k * s.mn;
            s.mx = k * s.mx;
        }
    }
    t.bins.assign(size_t(nBins) + 1, {0.0f, 0.0f});
    for (int b = 0; b < nBins; ++b) t.bins[size_t(b)] = acc[size_t(b)];
    for (int b = 0; b < nBins; ++b) {
        if (nSeg <= b) break;
        t.bins[size_t(b)] = {segs[size_t(remap[size_t(b)])].mn, segs[size_t(remap[size_t(b)])].mx};
    }
    for (int b = 0; b < nBins; ++b) {
        const float tt = static_cast<float>(static_cast<double>(t.bins[size_t(b)].first) * t.T[4]);
        const float uu = static_cast<float>(static_cast<double>(t.bins[size_t(b)].second) * t.T[4]);
        const double d = static_cast<double>(tt - uu);
        t.bins[size_t(b)].first = tt;
        t.bins[size_t(b)].second = static_cast<float>(((static_cast<double>(tt * tt)) / t.sigma - static_cast<double>(tt * tt)) / (d * d));
    }
    return t;
}

/// 0x18079ABA0：有理衰减的组合。a1＝数组2[i]（wgt 的主因子）、meanA＝|数组2| 均值（选箱）、a2＝数组5[i]、a3＝数组3[i]
double SimRational(const ThrTable& t, double maxA, double a1, double meanA, double meanvx, double a2, double meanvy, double a3) {
    double T4 = t.T[4];
    const double m = maxA * T4;
    double p7 = meanvy;
    double sig = meanvy;   // dVar9 初值＝param_7（选箱失败时沿用）
    double out;
    double dVar2 = 1.0;
    auto lookup = [&]() {
        const int idx = static_cast<int>(meanA / t.epsG);
        if (idx >= 0 && idx < static_cast<int>(t.bins.size())) { p7 = t.bins[size_t(idx)].first; sig = t.bins[size_t(idx)].second; }
    };
    if (m < t.T[3]) {
        double dVar5 = t.T[2];
        if (m < t.T[2]) {
            if (m < t.T[1] && t.T[0] <= m) {
                dVar5 = 1.0;
                if (t.T[0] < std::fabs(m)) {
                    double d = t.T[0] - std::fabs(m);
                    dVar5 = (t.T[0] * t.T[0]) / (d * d * t.T[5] + t.T[0] * t.T[0]);
                }
                lookup();
                double dVar6 = std::fabs(std::fabs(a1) * T4);
                if (p7 < dVar6) {
                    double d = p7 - dVar6;
                    dVar6 = (p7 * p7) / (d * d * sig + p7 * p7);
                } else dVar6 = 1.0;
                return (1.0 - dVar6) * dVar5 + (1.0 - dVar5);
            }
            return 1.0;
        }
        double dVar4 = 1.0, dVar10 = 1.0, dVar3 = 1.0;
        double dVar8 = std::fabs(T4 * meanvy);
        if (t.T[9] < dVar8) { dVar8 = t.T[9] - dVar8; dVar4 = (t.T[9] * t.T[9]) / (dVar8 * dVar8 * t.T[10] + t.T[9] * t.T[9]); }
        if (dVar5 < std::fabs(m)) { double d = dVar5 - std::fabs(m); dVar10 = (dVar5 * dVar5) / (d * d * t.T[6] + dVar5 * dVar5); }
        if (t.T[7] < std::fabs(T4 * meanvx)) { double d = t.T[7] - std::fabs(T4 * meanvx); dVar3 = (t.T[7] * t.T[7]) / (d * d * t.T[8] + t.T[7] * t.T[7]); }
        double dVar8b = std::fabs(T4 * a3);
        double dVar7 = (1.0 - dVar4 * t.T[11]) * (1.0 - dVar10) + dVar3 * dVar4 * t.T[11];
        if (t.T[14] < dVar8b) { dVar8b = t.T[14] - dVar8b; dVar2 = (t.T[14] * t.T[14]) / (dVar8b * dVar8b * t.T[15] + t.T[14] * t.T[14]); }
        dVar2 = dVar2 * t.T[16];
        lookup();
        out = dVar7;
    } else {
        double dVar4 = 1.0, dVar8 = 1.0;
        double dVar7 = std::fabs(T4 * meanvy);
        if (t.T[9] < dVar7) { dVar7 = t.T[9] - dVar7; dVar8 = (t.T[9] * t.T[9]) / (dVar7 * dVar7 * t.T[10] + t.T[9] * t.T[9]); }
        if (t.T[7] < std::fabs(T4 * meanvx)) { double d = t.T[7] - std::fabs(T4 * meanvx); dVar4 = (t.T[7] * t.T[7]) / (d * d * t.T[8] + t.T[7] * t.T[7]); }
        double dVar10 = std::fabs(T4 * a3);
        dVar7 = dVar4 * dVar8 * t.T[11] + (1.0 - dVar8 * t.T[11]);
        if (t.T[14] < dVar10) { dVar10 = t.T[14] - dVar10; dVar2 = (t.T[14] * t.T[14]) / (dVar10 * dVar10 * t.T[15] + t.T[14] * t.T[14]); }
        dVar2 = dVar2 * t.T[16];
        lookup();
        out = dVar7;
    }
    double dVar4t = 1.0, dVar8t = 1.0;
    if (t.T[12] < std::fabs(T4 * a2)) { double d = t.T[12] - std::fabs(T4 * a2); dVar8t = (t.T[12] * t.T[12]) / (d * d * t.T[13] + t.T[12] * t.T[12]); }
    double dVar6 = std::fabs(std::fabs(a1) * T4);
    if (p7 < dVar6) { double d = p7 - dVar6; dVar4t = (p7 * p7) / (d * d * sig + p7 * p7); }
    return (((1.0 - dVar2) * dVar4t + dVar8t * dVar2) * out + 1.0) - out;
}

/// 取某条目引用的记录
inline const Rec& MemRec(const Work& w, Mem m) { return w.rec[size_t(m.l2 < 0 ? w.ent[size_t(m.ent)].idx4 : w.l2[size_t(m.l2)].idx4)]; }
inline const Entry& MemEnt(const Work& w, Mem m) { return m.l2 < 0 ? w.ent[size_t(m.ent)] : w.l2[size_t(m.l2)]; }

}  // namespace

/// 【261201 只增】对账用：阈值表每箱 {T, σ}（04b I1 的单元测试）
std::vector<std::pair<float, float>> ThrTableBins(const Work& w, const McTable& mc) { return BuildThrTable(w, mc).bins; }

/// 单条目／单组的简单权重（04 §5.2 式(5)）：snapped 尺度 h、t＝|P − snapped|/h。累加进 out
void SimpleAccum(const Work& w, const std::vector<Mem>& members, const F3& P, float h, float invG, float c, CornerRec& out) {
    for (Mem m : members) {
        const Entry& e = MemEnt(w, m);
        const Rec& r = MemRec(w, m);
        const float d = (r.pos[1] - P[1]) * r.n[1] + (r.pos[0] - P[0]) * r.n[0] + (r.pos[2] - P[2]) * r.n[2];
        const float dn[3] = {d * r.n[0], d * r.n[1], d * r.n[2]};
        float snapped[3];
        const float d0 = SnapFoot(r, e, h, invG, snapped);
        const float d0g = d0 * invG;
        const double dist = std::sqrt((static_cast<double>(P[1]) - static_cast<double>(snapped[1])) * (static_cast<double>(P[1]) - static_cast<double>(snapped[1])) +
                                      (static_cast<double>(P[0]) - static_cast<double>(snapped[0])) * (static_cast<double>(P[0]) - static_cast<double>(snapped[0])) +
                                      (static_cast<double>(P[2]) - static_cast<double>(snapped[2])) * (static_cast<double>(P[2]) - static_cast<double>(snapped[2])));
        const double t2 = 1.0 - (dist / static_cast<double>(h)) * (dist / static_cast<double>(h));
        float wgt = std::exp(-(d0g * d0g * c));
        wgt = wgt * static_cast<float>(t2 * t2);
        out.w += wgt;
        out.V1[0] += dn[0] * wgt; out.V1[1] += dn[1] * wgt; out.V1[2] += dn[2] * wgt;
        out.V2[0] += r.n[0] * wgt; out.V2[1] += r.n[1] * wgt; out.V2[2] += r.n[2] * wgt;
    }
}

/// 简单路径的取值（0x180840B10 行 734～740）：nhat＝unit(V2/w)；1/w 的除法在 double 里做；flag 用 V1/w（puVar10[4..6]）
void SimpleFinalize(CornerRec& out) {
    float nhat[3];
    UnitMeanNormal(out.V2.v, out.w, nhat);
    const double invW = 1.0 / static_cast<double>(out.w);
    const float vx = static_cast<float>(static_cast<double>(out.V1[0]) * invW);
    const float vy = static_cast<float>(static_cast<double>(out.V1[1]) * invW);
    const float vz = static_cast<float>(static_cast<double>(out.V1[2]) * invW);
    out.flag = (0.0f <= vy * nhat[1] + vx * nhat[0] + vz * nhat[2]) ? 1 : 0;
}

namespace {

/// 一般路径的取值（0x1807FAFB0 末尾）：1/w 用 float 除法
void GeneralFinalize(CornerRec& out) {
    float nhat[3];
    UnitMeanNormal(out.V2.v, out.w, nhat);
    const float invW = 1.0f / out.w;
    out.flag = (0.0f <= out.V1[1] * invW * nhat[1] + out.V1[0] * invW * nhat[0] + out.V1[2] * invW * nhat[2]) ? 1 : 0;
}

/// 多条目一般路径（0x1807FAFB0 / 0x1807FC160 / 0x1807F9DD0 的公共部分；按 0x1807FC160 反汇编逐行核对）。
/// axis＝桶（或组）的最小特征向量（决定投影轴），s40＝其最小特征值（float），mask 非空时只对未翻转的条目取 minV。
/// 原版的量（全部来自 FC160 的寄存器跟踪）：
///   A＝数组2、B＝数组5、C＝数组4、D＝数组3；maxD＝max(D)（有符号）→ simple 判定与 SimRational 第二参数；
///   meanA＝mean|A|、meanB＝mean(B)、meanC＝mean(C) → SimRational 的 param_4/5/7；SimRational 的 param_8＝C[i]；
///   rmsD＝sqrtf(Σ|d·n|²/n)；dx＝rmsD·invG−0.5 → simple 的第三个条件 0.2＜|dx|，角度支的 e＝exp(−100·dx²)
void AggregateGeneral(const Work& w, const std::vector<Mem>& members, const ThrTable& T, const F3& P, const float* axis, float s40,
                      const std::vector<uint8_t>* mask, float g, float c, float s38, CornerRec& out) {
    const float invG = 1.0f / g;
    float u[3];
    DominantAxis(axis, u);
    const size_t n = members.size();
    std::vector<float> w1(n), w2(n), A(n), B(n), C(n), D(n), vlen(n);
    std::vector<F3> dn(n), nn(n), vv(n);
    // 反汇编 0x1807FC160：三个极值都从调用方传入的 ∓∞ 起（xmm3＝−inf、xmm2＝+inf）；
    // [rbp−18h]＝max(数组3)（有符号，vmaxss xmm12,xmm7(数组3),…）、[rbp−1Ch]/[rbp+18h]/[rbp−20h]＝max/min/Σ|数组2|
    float maxD = -kInf;
    float maxA = -kInf, minA = kInf;
    float sumAbsA = 0.0f, sumB = 0.0f, sumC = 0.0f, sumD2 = 0.0f;
    bool anyPos = false;
    for (size_t i = 0; i < n; ++i) {
        const Entry& e = MemEnt(w, members[i]);
        const Rec& r = MemRec(w, members[i]);
        const int idx = e.idx4;
        const float Av = w.a2[size_t(idx)], Bv = w.a5[size_t(idx)], Cv = w.a4[size_t(idx)], Dv = w.a3[size_t(idx)];
        const float d = (r.pos[1] - P[1]) * r.n[1] + (r.pos[0] - P[0]) * r.n[0] + (r.pos[2] - P[2]) * r.n[2];
        dn[i] = F3{{d * r.n[0], d * r.n[1], d * r.n[2]}};
        nn[i] = F3{{r.n[0], r.n[1], r.n[2]}};
        float snapped[3];
        const float d0 = SnapFoot(r, e, g, invG, snapped);
        const float w1v = ((d0 * invG) * d0) * invG;                 // fVar25*fVar48*fVar25*fVar48
        const double dist = std::sqrt((static_cast<double>(P[1]) - static_cast<double>(snapped[1])) * (static_cast<double>(P[1]) - static_cast<double>(snapped[1])) +
                                      (static_cast<double>(P[0]) - static_cast<double>(snapped[0])) * (static_cast<double>(P[0]) - static_cast<double>(snapped[0])) +
                                      (static_cast<double>(P[2]) - static_cast<double>(snapped[2])) * (static_cast<double>(P[2]) - static_cast<double>(snapped[2])));
        const double tt = 1.0 - (dist / static_cast<double>(g)) * (dist / static_cast<double>(g));
        const float w2v = static_cast<float>(tt * tt);
        // v＝(m + snapped − P) 去掉沿 u 的分量
        const float invW = 1.0f / e.sumW;
        float v[3];
        v[1] = (invW * e.Sa[1] + snapped[1]) - P[1];
        v[2] = (invW * e.Sa[2] + snapped[2]) - P[2];
        v[0] = (invW * e.Sa[0] + snapped[0]) - P[0];
        const float dot = v[1] * u[1] + v[0] * u[0] + v[2] * u[2];
        v[0] -= dot * u[0]; v[1] -= dot * u[1]; v[2] -= dot * u[2];
        const float lv = std::sqrt(v[1] * v[1] + v[0] * v[0] + v[2] * v[2]);
        w1[i] = w1v; w2[i] = w2v; A[i] = Av; B[i] = Bv; C[i] = Cv; D[i] = Dv; vlen[i] = lv; vv[i] = F3{{v[0], v[1], v[2]}};
        maxD = std::max(maxD, Dv);                                // vmaxss xmm12,xmm7(数组3),[rbp−18h]
        const float aAbs = std::fabs(Av);
        if (maxA < aAbs) maxA = aAbs;
        if (aAbs < minA) minA = aAbs;
        sumAbsA += aAbs;
        sumB += Bv; sumC += Cv;                                    // [rbp−6Ch] += xmm9(数组5)、[rbp−68h] += xmm10(数组4)
        sumD2 += dn[i][1] * dn[i][1] + dn[i][0] * dn[i][0] + dn[i][2] * dn[i][2];   // Σ|d·n|²
        if (0.0f < Av) anyPos = true;
    }
    const float fn = static_cast<float>(static_cast<long long>(n));
    const float meanA = sumAbsA / fn, meanB = sumB / fn, meanC = sumC / fn;
    const float rmsD = std::sqrt(sumD2 / fn);                      // sqrtf(Σ|d·n|²/n)
    const float dx = rmsD * invG - 0.5f;                           // xmm4＝xmm2−0.5
    const double dMaxD = static_cast<double>(maxD);
    const bool simple = (dMaxD * T.T[4] < T.T[2]) || (0.9848077 < static_cast<double>(s40)) ||
                        (0.2f < std::fabs(dx)) || anyPos;
    if (simple) {
        for (size_t i = 0; i < n; ++i) {
            const float sim = static_cast<float>(SimRational(T, dMaxD, static_cast<double>(A[i]), static_cast<double>(meanA), static_cast<double>(meanB),
                                                              static_cast<double>(B[i]), static_cast<double>(meanC), static_cast<double>(C[i])));
            float wgt = sim * std::exp(-(w1[i] * c)) * w2[i];
            out.w += wgt;
            out.V1[0] += dn[i][0] * wgt; out.V1[1] += dn[i][1] * wgt; out.V1[2] += dn[i][2] * wgt;
            out.V2[0] += nn[i][0] * wgt; out.V2[1] += nn[i][1] * wgt; out.V2[2] += nn[i][2] * wgt;
        }
    } else {
        double ang = 1.0;
        const double as40 = std::fabs(static_cast<double>(s40));
        if (0.8660254037844386 < as40) ang = 0.7499999999999999 / ((0.8660254037844386 - as40) * (0.8660254037844386 - as40) * 13681.947864377078 + 0.7499999999999999);
        const double k = static_cast<double>(s38) * ang;
        // e＝exp(−100·(rmsD·invG − 0.5)²)（反汇编：xmm2＝(double)xmm4、xmm1＝xmm2·[1809C5F68]、xmm0＝xmm1·xmm2 → exp）
        const double dxv = static_cast<double>(dx);
        const double e = std::exp(dxv * -100.0 * dxv);
        float minV = kInf;
        for (size_t i = 0; i < n; ++i) {
            if (mask && !(*mask)[i]) continue;
            minV = std::min(minV, vlen[i]);
        }
        for (size_t i = 0; i < n; ++i) {
            const float dd = (vlen[i] - minV) * invG;
            const double q = static_cast<double>(dd * dd) * k;
            float ang_ = std::exp(static_cast<float>(q));
            ang_ = static_cast<float>(static_cast<double>(ang_) * e + 1.0 - e);
            const float sim = static_cast<float>(SimRational(T, dMaxD, static_cast<double>(A[i]), static_cast<double>(meanA), static_cast<double>(meanB),
                                                              static_cast<double>(B[i]), static_cast<double>(meanC), static_cast<double>(C[i])));
            float wgt = sim * std::exp(-(w1[i] * c)) * ang_ * w2[i];
            out.w += wgt;
            out.V1[0] += dn[i][0] * wgt; out.V1[1] += dn[i][1] * wgt; out.V1[2] += dn[i][2] * wgt;
            out.V2[0] += nn[i][0] * wgt; out.V2[1] += nn[i][1] * wgt; out.V2[2] += nn[i][2] * wgt;
        }
    }
    (void)minA;
    GeneralFinalize(out);
}

/// 桶（或组）上的 Σn⊗n/cnt 特征分解（0x180840B10 开头 / FC160 / F9DD0 各自做一遍）。diag 升序；FC160 读 diag[2]（最大特征值）作 s40（反汇编 0x1807FC505：[rax+10h]）
void NormalTensor(const Work& w, const std::vector<Mem>& members, double* V, double* diag) {
    double M[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (Mem m : members) {
        const Rec& r = MemRec(w, m);
        const double x = r.n[0], y = r.n[1], z = r.n[2];
        M[0] += x * x; M[1] += y * x; M[3] += y * x;
        M[2] += z * x; M[6] += z * x;
        M[4] += y * y; M[5] += z * y; M[7] += z * y;
        M[8] += z * z;
    }
    const double inv = 1.0 / static_cast<double>(members.size());
    for (int i = 0; i < 9; ++i) M[i] *= inv;
    EigSortedAscending(M, V, diag, 1e-3);
}

/// 0x1807F49E0：按法线与三个特征向量的最大 |点积| 及符号分到 6 组；返回 {组号, 所选特征向量下标}
std::pair<int, int> AssignGroup(const float* const* ev, const Rec& r) {
    double dd[3];
    for (int k = 0; k < 3; ++k) dd[k] = static_cast<double>(r.n[1] * ev[k][1] + r.n[0] * ev[k][0] + r.n[2] * ev[k][2]);
    int kk = -1;
    double best = -1000.0;
    if (-1000.0 < std::fabs(dd[0])) { kk = 0; best = std::fabs(dd[0]); }
    if (best < std::fabs(dd[1])) { kk = 1; best = std::fabs(dd[1]); }
    if (best < std::fabs(dd[2])) kk = 2;
    return {(dd[kk] < 0.0) ? 2 * kk + 1 : 2 * kk, kk};
}

/// 0x1807F4D10：组 g∈{4,5} 的「面朝外」修正。对面组里存在法线一致（|n·n| > 0.9848）且比本组最近邻更近的邻居
/// （下标 > 0）且本组大小 > 1 → 翻转该条目的记录法线并把它移到对面组。返回被翻转的成员（按桶顺序的掩码）
std::vector<uint8_t> RefineGroup(Work& w, std::vector<std::vector<Mem>>& groups, int g, const std::vector<Mem>& bucket) {
    const bool gIs4 = (g == 4);
    std::vector<uint8_t> flipped(bucket.size(), 1);               // 1＝保留（原版 auStackX_10 初值）
    std::vector<Mem>& grp = groups[size_t(g)];
    const size_t nG = grp.size();
    std::vector<Mem> keep;
    for (size_t mi = 0; mi < nG; ++mi) {
        const Mem mm = grp[mi];
        const Rec& rm = MemRec(w, mm);
        float best = kInf;
        int bestOther = -1;
        float minOwn = kInf;
        for (int gj = 4; gj <= 5; ++gj) {
            const bool own = (gj == g);
            for (size_t j = 0; j < groups[size_t(gj)].size(); ++j) {
                if (own && j == mi) continue;
                const Rec& rj = MemRec(w, groups[size_t(gj)][j]);
                const float d = std::fabs((rj.pos[1] - rm.pos[1]) * rm.n[1] + (rj.pos[0] - rm.pos[0]) * rm.n[0] + (rj.pos[2] - rm.pos[2]) * rm.n[2]);
                const float dot = rj.n[1] * rm.n[1] + rj.n[0] * rm.n[0] + rj.n[2] * rm.n[2];
                if (d < best && 0.9848077f < std::fabs(dot)) {
                    best = d;
                    if (!own) bestOther = static_cast<int>(j);
                }
                if (own) minOwn = std::min(minOwn, d);
            }
        }
        // 原版：g＝4 时看「最佳在对面组」（0 < iVar20）；g＝5 时看「最佳在对面组且本组没有」——两者都等价于最佳在对面组
        const bool flip = (0 < bestOther) && (best < minOwn) && (1 < static_cast<int>(nG));
        if (flip) {
            Rec& rw = w.rec[size_t(MemEnt(w, mm).idx4)];
            rw.n[0] = -rw.n[0]; rw.n[1] = -rw.n[1]; rw.n[2] = -rw.n[2];
            groups[size_t(gIs4 ? 5 : 4)].push_back(mm);
            for (size_t b = 0; b < bucket.size(); ++b) if (bucket[b].ent == mm.ent && bucket[b].l2 == mm.l2) flipped[b] = 0;
        } else {
            keep.push_back(mm);
        }
    }
    grp.swap(keep);
    return flipped;
}

/// 0x1807F52D0：组成员记录位置的平均
void GroupMeanPos(const Work& w, const std::vector<Mem>& grp, float* out) {
    out[0] = out[1] = out[2] = 0.0f;
    for (Mem m : grp) {
        const Rec& r = MemRec(w, m);
        out[0] += r.pos[0]; out[1] += r.pos[1]; out[2] += r.pos[2];
    }
    const float n = static_cast<float>(static_cast<long long>(grp.size()));
    out[0] /= n; out[1] /= n; out[2] /= n;
}

}  // namespace

void RegisterMcTable(const Work& w, McTable& mc) {
    const int nRec = w.nRec();
    const float g = w.g;
    const float invG = 1.0f / g;
    for (int i = 0; i < w.nEnt(); ++i) {
        if (i == w.exclEntry) continue;
        const Entry& e = w.ent[size_t(i)];
        if (e.cnt > 1 && e.idx4 < nRec && w.rec[size_t(e.idx4)].valid) {   // 04b F1：count>1（0x1807F9C60 cmp byte [+1],1; jbe）
            float P[3];
            SnapFoot(w.rec[size_t(e.idx4)], e, g, invG, P);
            Register8(g, P, Mem{i, -1}, mc);
        }
        if (e.next >= 0) {
            const Entry& e2 = w.l2[size_t(e.next)];
            if (e2.cnt > 1 && e2.idx4 < nRec && w.rec[size_t(e2.idx4)].valid) {
                float P[3];
                SnapFoot(w.rec[size_t(e2.idx4)], e2, g, invG, P);
                Register8(g, P, Mem{i, e.next}, mc);
            }
        }
    }
}

void ExtractCubes(Work& w, const McTable& mc, std::unordered_map<uint64_t, CubeRec>& Q) {
    if (mc.empty()) return;
    const ThrTable T = BuildThrTable(w, mc);
    const float g = w.g;
    const float h = g * 0.5f;
    const float invG = 1.0f / g;
    constexpr float c = 1.0f;          // Reconstruct 传给每键汇总的高斯系数（[0x1809C5AF0]）
    constexpr float s38 = -16.0f;      // 每键汇总的参数（0xC1800000）
    for (const auto& kv : mc) {
        const uint64_t key = kv.first;
        const std::vector<Mem>& bucket = kv.second;
        const int cnt = static_cast<int>(bucket.size());
        int k[3];
        DecodeKeyAbs(static_cast<int64_t>(key), k);
        const F3 P{{static_cast<float>(k[0]) * h, static_cast<float>(k[1]) * h, static_cast<float>(k[2]) * h}};
        CubeRec cube;
        ReconstructStats* st = w.stats;
        if (st) { ++st->cubes; st->mcMembers += cnt; }
        if (cnt < 2) {
            if (cnt == 1) {
                if (st) ++st->cubesSingle;
                SimpleAccum(w, bucket, P, h, invG, c, cube.main);
                SimpleFinalize(cube.main);
            }
        } else {
            float e0[3], e1[3], e2[3];
            double diag[3];
            {
                double V[9];
                NormalTensor(w, bucket, V, diag);
                // 原版把 V 的三列（特征向量）抄进 ctx+0xC0/0xCC/0xD8：e0＝最小特征值的方向
                for (int c = 0; c < 3; ++c) {
                    e0[c] = static_cast<float>(V[c * 3 + 0]);
                    e1[c] = static_cast<float>(V[c * 3 + 1]);
                    e2[c] = static_cast<float>(V[c * 3 + 2]);
                }
            }
            const float* ev[3] = {e0, e1, e2};
            std::vector<std::vector<Mem>> groups(6);
            std::set<int> ks;
            for (Mem m : bucket) {
                const std::pair<int, int> gk = AssignGroup(ev, MemRec(w, m));
                ks.insert(gk.second);
                groups[size_t(gk.first)].push_back(m);
            }
            bool twoSurf = !groups[4].empty() && !groups[5].empty();
            std::vector<uint8_t> mask;
            if (twoSurf) {
                RefineGroup(w, groups, 4, bucket);
                mask = RefineGroup(w, groups, 5, bucket);     // F9DD0 用的是最后一次修正的掩码
                twoSurf = !groups[4].empty() && !groups[5].empty();
            }
            int nGroups = 0;
            for (int gi = 0; gi < 6; ++gi) if (!groups[size_t(gi)].empty()) ++nGroups;
            if (st && twoSurf) ++st->cubesTwoSurf;
            if (nGroups < 2) {
                if (st) ++st->cubesOneGroup;
                AggregateGeneral(w, bucket, T, P, e0, static_cast<float>(diag[2]), nullptr, g, c, s38, cube.main);
            } else if (nGroups == 2 && ks.size() < 2) {
                if (st) ++st->cubesTwoGroupsSimple;
                int seen = 0;
                for (int gi = 0; gi < 6; ++gi) {
                    if (groups[size_t(gi)].empty()) continue;
                    if (seen == 0) {
                        SimpleAccum(w, groups[size_t(gi)], P, h, invG, c, cube.main);
                        SimpleFinalize(cube.main);
                    } else {
                        cube.hasAlt = true;
                        SimpleAccum(w, groups[size_t(gi)], P, h, invG, c, cube.alt);
                        SimpleFinalize(cube.alt);
                    }
                    ++seen;
                }
            } else if (nGroups == 2) {
                if (st) ++st->cubesTwoGroups;
                int seen = 0;
                for (int gi = 0; gi < 6; ++gi) {
                    if (groups[size_t(gi)].empty()) continue;
                    double V[9], dg[3];
                    NormalTensor(w, groups[size_t(gi)], V, dg);
                    float axis[3] = {static_cast<float>(V[0]), static_cast<float>(V[3]), static_cast<float>(V[6])};
                    if (seen == 0) AggregateGeneral(w, groups[size_t(gi)], T, P, axis, static_cast<float>(dg[2]), nullptr, g, c, s38, cube.main);
                    else { cube.hasAlt = true; AggregateGeneral(w, groups[size_t(gi)], T, P, axis, static_cast<float>(dg[2]), nullptr, g, c, s38, cube.alt); }
                    ++seen;
                }
            } else {
                if (st) ++st->cubesMulti;
                AggregateGeneral(w, bucket, T, P, e0, static_cast<float>(diag[2]), twoSurf ? &mask : nullptr, g, c, s38, cube.main);
            }
            if (twoSurf) {
                float S4[3], S5[3], n4[3] = {0, 0, 0}, n5[3] = {0, 0, 0};
                GroupMeanPos(w, groups[4], S4);
                GroupMeanPos(w, groups[5], S5);
                for (Mem m : groups[4]) { const Rec& r = MemRec(w, m); n4[0] += r.n[0]; n4[1] += r.n[1]; n4[2] += r.n[2]; }
                for (Mem m : groups[5]) { const Rec& r = MemRec(w, m); n5[0] += r.n[0]; n5[1] += r.n[1]; n5[2] += r.n[2]; }
                const float l4 = std::sqrt(n4[1] * n4[1] + n4[0] * n4[0] + n4[2] * n4[2]);
                const float l5 = std::sqrt(n5[1] * n5[1] + n5[0] * n5[0] + n5[2] * n5[2]);
                for (int a = 0; a < 3; ++a) { n4[a] /= l4; n5[a] /= l5; }
                const float d4 = std::fabs((S4[1] - P[1]) * n4[1] + (S4[0] - P[0]) * n4[0] + (S4[2] - P[2]) * n4[2]);
                const float d5 = std::fabs((S5[1] - P[1]) * n5[1] + (S5[0] - P[0]) * n5[0] + (S5[2] - P[2]) * n5[2]);
                const float hi = std::max(d4, d5), lo = std::min(d4, d5);
                if (1e-08f < lo && 2.0f < hi / lo) {
                    // 0x1807F5420：按到两个面的距离与法线一致性重新分组到组 2／组 3
                    groups[2] = groups[4];
                    groups[3] = groups[5];
                    for (int gi = 0; gi < 6; ++gi) {
                        if (gi == 4 || gi == 5) continue;
                        for (Mem m : groups[size_t(gi)]) {
                            const Rec& r = MemRec(w, m);
                            const float e4 = std::fabs((r.pos[1] - S4[1]) * n4[1] + (r.pos[0] - S4[0]) * n4[0] + (r.pos[2] - S4[2]) * n4[2]);
                            const float e5 = std::fabs((r.pos[1] - S5[1]) * n5[1] + (r.pos[0] - S5[0]) * n5[0] + (r.pos[2] - S5[2]) * n5[2]);
                            const float kk = -4.0f / ((e5 + e4) * (e5 + e4));
                            const float dot4 = r.n[0] * n4[0] + r.n[1] * n4[1] + r.n[2] * n4[2];
                            const float s4 = std::exp(kk * e4 * e4) * 0.5f + ((dot4 * 0.5f + 0.5f) * 0.5f);
                            const float s5 = std::exp(kk * e5 * e5);
                            if (s4 <= s5) groups[3].push_back(m); else groups[2].push_back(m);
                        }
                        groups[size_t(gi)].clear();
                    }
                    if (!groups[2].empty()) {
                        SimpleAccum(w, groups[2], P, h, invG, c, cube.main);
                        SimpleFinalize(cube.main);
                    } else {
                        double V[9], dg[3];
                        NormalTensor(w, groups[2], V, dg);
                        float axis[3] = {static_cast<float>(V[0]), static_cast<float>(V[3]), static_cast<float>(V[6])};
                        AggregateGeneral(w, groups[2], T, P, axis, static_cast<float>(dg[2]), nullptr, g, c, s38, cube.main);
                    }
                    if (!groups[3].empty()) cube.hasAlt = true;
                    if (groups[3].empty()) {
                        if (cube.hasAlt) SimpleFinalize(cube.alt);
                    } else {
                        double V[9], dg[3];
                        NormalTensor(w, groups[3], V, dg);
                        float axis[3] = {static_cast<float>(V[0]), static_cast<float>(V[3]), static_cast<float>(V[6])};
                        AggregateGeneral(w, groups[3], T, P, axis, static_cast<float>(dg[2]), nullptr, g, c, s38, cube.alt);
                    }
                }
            }
        }
        if (st) {
            if (cube.hasAlt) ++st->cubesAlt;
            if (cube.main.flag != 0) ++st->cubesFlagSet;
            st->thrBins = T.nBins; st->thrSegs = T.nSeg; st->thrC = T.c;
            st->mcKeys = static_cast<int>(mc.size());
        }
        Q[key] = cube;
    }

}

}  // namespace recon
}  // namespace zfo
