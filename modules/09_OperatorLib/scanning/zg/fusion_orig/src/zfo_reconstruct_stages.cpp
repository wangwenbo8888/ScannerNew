// zfo_reconstruct_stages.cpp — 【261130 原版复刻引擎 ZFO】构网阶段 0～15 的工作函数、邻域 gather、显卡密度筛选的处理器版
// 依据：docs/plans/orig-port/04-reconstruct.md §4（阶段算法）、03-hash-and-density.md §3.2（5 个密度内核的 PTX 语义）；
//       1.6.0 反汇编（zfo_impl\reconstruct\ 下 pcaNormal_dis / gather_dis / stage1_*_dis / stage13_dis*）与伪码
//       （pf_audit\pseudo_all、zfo_re\04\pseudo_extra*）。与笔记不同的地方以反汇编为准，注释里说明。
// 阶段 1（0x1807F00E0，第二层一致性）只处理「表 C 对偶条目」（f8 ≥ 0）——本存储不建模表 C、参考数据里 f8 恒为 −1，
// 因此是空步（反汇编 stage1_voxel_dis.txt 开头：f8 < 0 直接返回）。
#include <algorithm>
#include <cmath>
#include <limits>

#include "zfo/zfo_reconstruct_detail.h"

namespace zfo {
namespace recon {

// ---------------------------------------------------------------------------------------------
// 键
// ---------------------------------------------------------------------------------------------
uint64_t MakeKey(int kx, int ky, int kz) {
    auto enc = [](int k) -> uint64_t {
        const int64_t s = k;
        uint64_t u = static_cast<uint64_t>(s);
        if (k < 0) u = static_cast<uint64_t>((s ^ (s >> 63)) - (s >> 63)) | 0x80000u;
        return u;
    };
    return ((enc(kx) << 20) | enc(ky)) << 20 | enc(kz);
}

void DecodeKeyAbs(int64_t key, int out[3]) {
    const uint64_t a = static_cast<uint64_t>(key < 0 ? -key : key);
    uint32_t f[3];
    f[2] = static_cast<uint32_t>(a & 0xFFFFFu);
    f[1] = static_cast<uint32_t>((a >> 20) & 0xFFFFFu);
    f[0] = static_cast<uint32_t>(static_cast<uint32_t>(a >> 40) & 0xFFFFFu);
    for (int i = 0; i < 3; ++i) out[i] = (f[i] > 0x80000u) ? -static_cast<int>(f[i] & 0x7FFFFu) : static_cast<int>(f[i]);
}

/// fmix64（显卡密度筛选的键哈希，03 §3.2；k＝0 → 0）
uint64_t Fmix64(uint64_t k) {
    k ^= k >> 33; k *= 0xFF51AFD7ED558CCDull;
    k ^= k >> 33; k *= 0xC4CEB9FE1A85EC53ull;
    k ^= k >> 33;
    return k;
}

/// 显卡密度筛选的点表键：每轴 20 位符号-幅值，(x<<40 | y<<20 | z)
uint64_t DensityKey(int x, int y, int z) {
    auto enc = [](int k) -> uint64_t { return k < 0 ? (static_cast<uint64_t>(-static_cast<int64_t>(k)) | 0x80000u) : static_cast<uint64_t>(k); };
    return (enc(y) << 20) | (enc(x) << 40) | enc(z);
}

// ---------------------------------------------------------------------------------------------
// 小函数
// ---------------------------------------------------------------------------------------------
/// Entry 的均值 m＝Sa/sumW。原版（0x18079DA20 snap、0x18079E020 project、0x1807EC570 snapToMean、0x1807EDDF0 阶段 9）
/// 一律在 double 里算：`vcvtss2sd sumW → vdivsd 1/sumW → vcvtss2sd Sa → vmulsd → vcvtsd2ss`。【261201】此前复刻件用纯 float
/// （`1.0f/sumW`、`Sa*inv`），末位不同。注意聚合函数 FC160/FAFB0 的 v 向量用的 m 是 float（`vdivss`，0x1807FC810），不要混用。
inline void MeanOf(const Entry& e, float m[3]) {
    const double inv = 1.0 / static_cast<double>(e.sumW);
    m[0] = static_cast<float>(static_cast<double>(e.Sa[0]) * inv);
    m[1] = static_cast<float>(static_cast<double>(e.Sa[1]) * inv);
    m[2] = static_cast<float>(static_cast<double>(e.Sa[2]) * inv);
}

/// 1/g：原版 `vcvtsd2ss(1.0 / (double)g)`（snap/snapToMean 的 xmm12/xmm8）；g＝0.5 时与 float 无差
inline float InvScale(float g) { return static_cast<float>(1.0 / static_cast<double>(g)); }

float Snap(const Rec& r, const Entry& e, float scale, float* out) {
    float n[3] = {r.n[0], r.n[1], r.n[2]};
    const float invS = InvScale(scale);
    float m[3];
    MeanOf(e, m);
    if (Dot(m, n) < 0.0f) { n[0] = -n[0]; n[1] = -n[1]; n[2] = -n[2]; }
    const float d = Dot(m, n);
    out[0] = r.pos[0] - d * n[0];
    out[1] = r.pos[1] - d * n[1];
    out[2] = r.pos[2] - d * n[2];
    out[0] = static_cast<float>(RoundHalfAway(invS * out[0])) * scale;
    out[1] = static_cast<float>(RoundHalfAway(invS * out[1])) * scale;
    out[2] = static_cast<float>(RoundHalfAway(invS * out[2])) * scale;
    return d;
}

void Project(Rec& r, Entry& e, const float* in) {
    float n[3] = {r.n[0], r.n[1], r.n[2]};
    float m[3];
    MeanOf(e, m);
    float d = Dot(m, n);
    if (d < 0.0f) { n[0] = -n[0]; n[1] = -n[1]; n[2] = -n[2]; }
    d = Dot(m, n);
    r.pos[0] = d * n[0] + in[0];
    r.pos[1] = d * n[1] + in[1];
    r.pos[2] = d * n[2] + in[2];
    if (0.0f <= Dot(n, e.u)) {
        e.flags |= 1;
    } else {
        n[0] = -n[0]; n[1] = -n[1]; n[2] = -n[2];
        e.flags &= static_cast<uint8_t>(~1u);
    }
    r.n[0] = n[0]; r.n[1] = n[1]; r.n[2] = n[2];
}

void UnitMeanNormal(const float* V2, float w, float* out) {
    const double inv = 1.0 / static_cast<double>(w);
    out[0] = static_cast<float>(static_cast<double>(V2[0]) * inv);
    out[1] = static_cast<float>(static_cast<double>(V2[1]) * inv);
    out[2] = static_cast<float>(static_cast<double>(V2[2]) * inv);
    const float ss = (out[1] * out[1] + out[0] * out[0]) + out[2] * out[2];
    if (static_cast<double>(ss) > 0.0) {
        const double d = 1.0 / std::sqrt(static_cast<double>(ss));
        out[0] = static_cast<float>(static_cast<double>(out[0]) * d);
        out[1] = static_cast<float>(static_cast<double>(out[1]) * d);
        out[2] = static_cast<float>(static_cast<double>(out[2]) * d);
    }
}

double DistAlong(const float* a, const float* b, const float* n0) {
    float n[3] = {n0[0], n0[1], n0[2]};
    float d = (b[1] - a[1]) * n[1] + (b[0] - a[0]) * n[0] + (b[2] - a[2]) * n[2];
    if (d < 0.0f) { n[0] = -n[0]; n[1] = -n[1]; n[2] = -n[2]; }
    d = (b[1] - a[1]) * n[1] + (b[0] - a[0]) * n[0] + (b[2] - a[2]) * n[2];
    return static_cast<double>(d);
}

// ---------------------------------------------------------------------------------------------
// 工作区
// ---------------------------------------------------------------------------------------------
namespace {
inline uint64_t PackCoord(int x, int y, int z) {
    return (uint64_t(static_cast<uint32_t>(x) & 0x1FFFFFu) << 42) | (uint64_t(static_cast<uint32_t>(y) & 0x1FFFFFu) << 21) |
           uint64_t(static_cast<uint32_t>(z) & 0x1FFFFFu);
}
inline uint64_t Mix(uint64_t k) {
    k ^= k >> 33; k *= 0xFF51AFD7ED558CCDull;
    k ^= k >> 33; k *= 0xC4CEB9FE1A85EC53ull;
    k ^= k >> 33;
    return k;
}
}  // namespace

void Work::BuildIndex(const VoxelStore& store) {
    const int n = static_cast<int>(store.entries().size());
    keyOf.resize(size_t(3) * n);
    voxLin.assign(size_t(n), -1);
    uint64_t cap = 16;
    while (cap < static_cast<uint64_t>(n) * 2) cap <<= 1;
    hmask = cap - 1;
    hk.assign(size_t(cap), 0);
    hv.assign(size_t(cap), -1);
    for (int i = 0; i < n; ++i) {
        int k[3];
        store.VoxelKeyOf(i, k);
        keyOf[size_t(3) * i] = k[0]; keyOf[size_t(3) * i + 1] = k[1]; keyOf[size_t(3) * i + 2] = k[2];
        uint64_t s = Mix(PackCoord(k[0], k[1], k[2])) & hmask;
        while (hk[s] != 0) s = (s + 1) & hmask;
        hk[s] = PackCoord(k[0], k[1], k[2]) | (1ull << 63);
        hv[s] = i;
    }
    // 「最后一个有效体素」：原版按块号×512＋块内线性号取最大者；这里块号按 (bx,by,bz) 的字典序编号
    // （LoadSnapshot 按键排序扫描时首次出现的顺序），取线性号最大的条目
    int64_t best = -1;
    for (int i = 0; i < n; ++i) {
        const int bx = keyOf[size_t(3) * i] >> 3, by = keyOf[size_t(3) * i + 1] >> 3, bz = keyOf[size_t(3) * i + 2] >> 3;
        const int64_t lin = VoxelStore::Linear(0, keyOf[size_t(3) * i], keyOf[size_t(3) * i + 1], keyOf[size_t(3) * i + 2]) +
                            (static_cast<int64_t>(static_cast<uint32_t>(bx) & 0x1FFFFF) << 42) +
                            (static_cast<int64_t>(static_cast<uint32_t>(by) & 0x1FFFFF) << 21) + (static_cast<uint32_t>(bz) & 0x1FFFFF);
        voxLin[i] = lin;
        if (best < 0 || lin > voxLin[best]) best = i;
    }
    exclEntry = static_cast<int32_t>(best);
}

int32_t Work::FindVoxel(int x, int y, int z) const {
    const uint64_t key = PackCoord(x, y, z);
    uint64_t s = Mix(key) & hmask;
    for (;;) {
        const uint64_t k = hk[s];
        if (k == 0) return -1;
        if (k == (key | (1ull << 63))) return hv[s];
        s = (s + 1) & hmask;
    }
}

// ---------------------------------------------------------------------------------------------
// gather（0x1807A0870：W×W×W 窗，返回邻居记录；0x1807A1660 内联版：3×3×3，门只看 e.u·nb.n）
// ---------------------------------------------------------------------------------------------
namespace {

struct Nb {
    int32_t ent;   // 邻居条目下标
    int32_t l2;    // −1＝主条目，否则 l2_ 下标
};

/// 0x1807A0870：门＝cnt>1 ∧ valid ∧ thr < nb.n·r.n ∧ thr < nb.n·ce.u（r、ce 为中心的记录与条目——第二层条目用它自己的 u）
void GatherRecs(const Work& w, int ei, const Entry& ce, const Rec& r, int W, int R, float thr, double invW2, std::vector<Nb>& out) {
    out.clear();
    const int cx = w.keyOf[size_t(3) * ei], cy = w.keyOf[size_t(3) * ei + 1], cz = w.keyOf[size_t(3) * ei + 2];
    const int nIter = W * W * W;
    for (int i = 0; i < nIter; ++i) {
        const int dx = i % W - R;
        const int dy = (i / W) % W - R;
        const int dz = static_cast<int>(static_cast<double>(i) * invW2) - R;
        const int32_t nb = w.FindVoxel(Work::NbCoord(cx, dx), Work::NbCoord(cy, dy), Work::NbCoord(cz, dz));
        if (nb < 0) continue;
        const Entry& ne = w.ent[size_t(nb)];
        if (ne.cnt > 1) {
            const Rec& nr = w.rec[size_t(ne.idx4)];
            if (nr.valid && thr < Dot(nr.n, r.n) && thr < Dot(nr.n, ce.u)) out.push_back({nb, -1});
        }
        if (ne.next >= 0) {
            const Entry& n2 = w.l2[size_t(ne.next)];
            if (n2.cnt > 1) {
                const Rec& nr = w.rec[size_t(n2.idx4)];
                if (nr.valid && thr < Dot(nr.n, r.n) && thr < Dot(nr.n, ce.u)) out.push_back({nb, ne.next});
            }
        }
    }
}

/// 0x1807A0420：同样 3×3×3，输出邻居记录下标与相对中心的整数方向（ce＝中心条目，门用它的 u）
void GatherIdxDir(const Work& w, int ei, const Entry& ce, const Rec& r, float thr, std::vector<Nb>& out, std::vector<int32_t>& dir) {
    out.clear(); dir.clear();
    const int cx = w.keyOf[size_t(3) * ei], cy = w.keyOf[size_t(3) * ei + 1], cz = w.keyOf[size_t(3) * ei + 2];
    const Entry& e = ce;
    const double invW2 = 1.0 / 9.0;
    for (int i = 0; i < 27; ++i) {
        const int dx = i % 3 - 1;
        const int dy = (i / 3) % 3 - 1;
        const int dz = static_cast<int>(static_cast<double>(i) * invW2) - 1;
        const int32_t nb = w.FindVoxel(Work::NbCoord(cx, dx), Work::NbCoord(cy, dy), Work::NbCoord(cz, dz));
        if (nb < 0) continue;
        const Entry& ne = w.ent[size_t(nb)];
        if (ne.cnt > 1) {
            const Rec& nr = w.rec[size_t(ne.idx4)];
            if (nr.valid && thr < Dot(nr.n, r.n) && thr < Dot(nr.n, e.u)) { out.push_back({nb, -1}); dir.insert(dir.end(), {dx, dy, dz}); }
        }
        if (ne.next >= 0) {
            const Entry& n2 = w.l2[size_t(ne.next)];
            if (n2.cnt > 1) {
                const Rec& nr = w.rec[size_t(n2.idx4)];
                if (nr.valid && thr < Dot(nr.n, r.n) && thr < Dot(nr.n, e.u)) { out.push_back({nb, ne.next}); dir.insert(dir.end(), {dx, dy, dz}); }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// 阶段 0：0x1807EC7B0。planarMid＝planar 判据的中间特征值门（【261201 R2】原版 1.0，迹恒 1 → 恒假；可调）
// ---------------------------------------------------------------------------------------------
void PcaNormal(Entry& e, Rec& r, float tau2, double planarMid) {
    if (e.cnt <= 1) return;
    const float nn = (r.n[0] * r.n[0] + r.n[1] * r.n[1]) + r.n[2] * r.n[2];
    if (!(nn <= 0.0f)) return;    // 原版：0 < nn 或 NaN → 返回
    const float ix[3] = {static_cast<float>(static_cast<int>(r.pos[0])), static_cast<float>(static_cast<int>(r.pos[1])),
                         static_cast<float>(static_cast<int>(r.pos[2]))};
    const double inv = 1.0 / static_cast<double>(e.sumW);
    const float m[3] = {static_cast<float>(static_cast<double>(e.Sa[0]) * inv), static_cast<float>(static_cast<double>(e.Sa[1]) * inv),
                        static_cast<float>(static_cast<double>(e.Sa[2]) * inv)};
    float n[3] = {0.0f, 0.0f, 0.0f};
    if (!r.valid && !(e.flags & 0x10)) {
        double A[9] = {e.Sbb[0] * inv, e.Sbb[1] * inv, e.Sbb[2] * inv, e.Sbb[1] * inv, e.Sbb[3] * inv, e.Sbb[4] * inv,
                       e.Sbb[2] * inv, e.Sbb[4] * inv, e.Sbb[5] * inv};
        double V[9], val[3], evMax[3], evMin[3];
        EigMaxMidMin(A, V, val, 1e-6, 100, evMax, evMin);     // 反汇编：eps＝[0x1809C59D0]＝1e-6，迭代 100
        const bool planar = (val[1] > planarMid) && (val[1] * 0.5 > val[2]);   // 【261201 R2】1.0 → w.T.pca0PlanarMid
        n[0] = static_cast<float>(evMin[0]); n[1] = static_cast<float>(evMin[1]); n[2] = static_cast<float>(evMin[2]);
        if (!planar) {
            const double mx = static_cast<double>(e.Sa[0]) * inv, my = static_cast<double>(e.Sa[1]) * inv, mz = static_cast<double>(e.Sa[2]) * inv;
            const double B[9] = {e.Saa[0] * inv - mx * mx, e.Saa[1] * inv - my * mx, e.Saa[2] * inv - mz * mx,
                                 e.Saa[1] * inv - mx * my, e.Saa[3] * inv - my * my, e.Saa[4] * inv - mz * my,
                                 e.Saa[2] * inv - mx * mz, e.Saa[4] * inv - my * mz, e.Saa[5] * inv - mz * mz};
            EigMaxVector(B, V, val, 1e-6, evMax);             // 输出覆盖 evMax 槽（原版第 7 参复用）
            const double c0 = evMax[1] * evMin[2] - evMax[2] * evMin[1];
            const double c1 = evMax[2] * evMin[0] - evMin[2] * evMax[0];
            const double c2 = evMax[0] * evMin[1] - evMax[1] * evMin[0];
            float cx = static_cast<float>(c0), cy = static_cast<float>(c1), cz = static_cast<float>(c2);
            const float cc = (cy * cy + cx * cx) + cz * cz;
            if (cc > 0.0f) {
                const float k = 1.0f / std::sqrt(cc);
                cx *= k; cy *= k; cz *= k;
            }
            n[0] = cx; n[1] = cy; n[2] = cz;
        }
    }
    float d = Dot(m, n);
    if (d < 0.0f) { n[0] = -n[0]; n[1] = -n[1]; n[2] = -n[2]; }
    if (Dot(n, e.u) >= 0.0f) {
        e.flags |= 1;
    } else {
        n[0] = -n[0]; n[1] = -n[1]; n[2] = -n[2];
        e.flags &= static_cast<uint8_t>(~1u);
    }
    r.n[0] = n[0]; r.n[1] = n[1]; r.n[2] = n[2];
    d = Dot(m, n);
    if (d < 0.0f) { n[0] = -n[0]; n[1] = -n[1]; n[2] = -n[2]; }
    d = Dot(m, n);
    r.pos[0] = ix[0] + d * n[0];
    r.pos[1] = ix[1] + d * n[1];
    r.pos[2] = d * n[2] + ix[2];
    const float msq = (m[0] * m[0] + m[1] * m[1]) + m[2] * m[2];
    r.valid = !(msq >= tau2);                                  // setb：NaN 也置 1
}

// ---------------------------------------------------------------------------------------------
// 阶段 2 的法线重估：0x1807A1660（3×3×3 内联 gather，门＝cnt>1 ∧ thr < e.u·nb.n，含中心）
// ---------------------------------------------------------------------------------------------
void ReestimateNormal(Work& w, Entry& e, Rec& r, int ei) {
    constexpr float kThr = -0.17365f;                          // [0x1809C5EE0]
    const double kGauss = w.T.s2Gauss;                         // 【261201 R2】原版常数 0x40F0DC33C1EFB7F3＝69059.234847754051（ReconstructTuning 默认）
    const int cx = w.keyOf[size_t(3) * ei], cy = w.keyOf[size_t(3) * ei + 1], cz = w.keyOf[size_t(3) * ei + 2];
    const double invW2 = 1.0 / 9.0;                            // 0x3FBC71C71C71C71C
    Rec out[54];
    int cnt = 0;
    float sumN[3] = {0.0f, 0.0f, 0.0f};
    for (int i = 0; i < 27; ++i) {
        const int dx = i % 3 - 1;
        const int dy = (i / 3) % 3 - 1;
        const int dz = static_cast<int>(static_cast<double>(i) * invW2) - 1;
        const int32_t nb = w.FindVoxel(Work::NbCoord(cx, dx), Work::NbCoord(cy, dy), Work::NbCoord(cz, dz));
        if (nb < 0) continue;
        const Entry& ne = w.ent[size_t(nb)];
        if (ne.cnt > 1) {
            const Rec& nr = w.rec[size_t(ne.idx4)];
            if (kThr < Dot(e.u, nr.n)) {
                out[cnt++] = nr;
                sumN[0] += nr.n[0]; sumN[1] += nr.n[1]; sumN[2] += nr.n[2];
            }
        }
        if (ne.next >= 0) {
            const Entry& n2 = w.l2[size_t(ne.next)];
            if (n2.cnt > 1) {
                const Rec& nr = w.rec[size_t(n2.idx4)];
                if (kThr < Dot(e.u, nr.n)) {
                    out[cnt++] = nr;
                    sumN[0] += nr.n[0]; sumN[1] += nr.n[1]; sumN[2] += nr.n[2];
                }
            }
        }
    }
    if (cnt < 3) return;
    // invCnt＝(float)(1.0/(double)(float)cnt)（0x1807A1B51～1B5E：vcvtsi2ss→vcvtss2sd→vdivsd→vcvtsd2ss）
    const float invCnt = static_cast<float>(1.0 / static_cast<double>(static_cast<float>(cnt)));
    float nbar[3] = {sumN[0] * invCnt, sumN[1] * invCnt, sumN[2] * invCnt};
    if (0.0f < nbar[1] * nbar[1] + nbar[0] * nbar[0] + nbar[2] * nbar[2]) {
        const double d = 1.0 / std::sqrt(static_cast<double>(nbar[1] * nbar[1] + nbar[0] * nbar[0] + nbar[2] * nbar[2]));
        nbar[0] = static_cast<float>(static_cast<double>(nbar[0]) * d);
        nbar[1] = static_cast<float>(static_cast<double>(nbar[1]) * d);
        nbar[2] = static_cast<float>(static_cast<double>(nbar[2]) * d);
    }
    double best = -100.0;
    double sw = 0.0;
    float sn[3] = {0.0f, 0.0f, 0.0f};
    for (int i = 0; i < cnt; ++i) {
        const double c = static_cast<double>(nbar[1] * out[i].n[1] + nbar[0] * out[i].n[0] + nbar[2] * out[i].n[2]);
        if (best < c) best = c;
        const double wt = std::exp(-((1.0 - c) * (1.0 - c) * kGauss));
        sn[0] = static_cast<float>(static_cast<double>(out[i].n[0]) * wt + static_cast<double>(sn[0]));
        sn[1] = static_cast<float>(static_cast<double>(out[i].n[1]) * wt + static_cast<double>(sn[1]));
        sn[2] = static_cast<float>(static_cast<double>(out[i].n[2]) * wt + static_cast<double>(sn[2]));
        sw += wt;
    }
    if (sw < 1e-8) {
        const double k = 1.0 / ((1.0 - best) * (1.0 - best));
        sn[0] = sn[1] = sn[2] = 0.0f;
        sw = 0.0;
        for (int i = 0; i < cnt; ++i) {
            const double c = 1.0 - static_cast<double>(nbar[1] * out[i].n[1] + nbar[0] * out[i].n[0] + nbar[2] * out[i].n[2]);
            const double wt = std::exp(-(c * c * k));
            sn[0] = static_cast<float>(static_cast<double>(out[i].n[0]) * wt + static_cast<double>(sn[0]));
            sn[1] = static_cast<float>(static_cast<double>(out[i].n[1]) * wt + static_cast<double>(sn[1]));
            sn[2] = static_cast<float>(static_cast<double>(out[i].n[2]) * wt + static_cast<double>(sn[2]));
            sw += wt;
        }
    }
    const double invSw = 1.0 / sw;
    float n[3];
    n[0] = static_cast<float>(static_cast<double>(sn[0]) * invSw);
    n[1] = static_cast<float>(static_cast<double>(sn[1]) * invSw);
    n[2] = static_cast<float>(static_cast<double>(sn[2]) * invSw);
    if (0.0f < n[1] * n[1] + n[0] * n[0] + n[2] * n[2]) {
        const double d = 1.0 / std::sqrt(static_cast<double>(n[1] * n[1] + n[0] * n[0] + n[2] * n[2]));
        n[0] = static_cast<float>(static_cast<double>(n[0]) * d);
        n[1] = static_cast<float>(static_cast<double>(n[1]) * d);
        n[2] = static_cast<float>(static_cast<double>(n[2]) * d);
    }
    const double invW = 1.0 / static_cast<double>(e.sumW);
    const float md = static_cast<float>(static_cast<double>(e.Sa[1]) * invW) * n[1] + static_cast<float>(static_cast<double>(e.Sa[0]) * invW) * n[0] +
                     static_cast<float>(static_cast<double>(e.Sa[2]) * invW) * n[2];
    if (md < 0.0f) { n[0] = -n[0]; n[1] = -n[1]; n[2] = -n[2]; }
    if (Dot(n, e.u) >= 0.0f) {
        e.flags |= 1;
    } else {
        n[0] = -n[0]; n[1] = -n[1]; n[2] = -n[2];
        e.flags &= static_cast<uint8_t>(~1u);
    }
    const float nold[3] = {r.n[0], r.n[1], r.n[2]};
    r.n[0] = n[0]; r.n[1] = n[1]; r.n[2] = n[2];
    if (cnt > 6) e.flags |= 0x10;
    // 0x1807A1F98：`cmp eax, [0x180A0DF90]`——.data 里的静态 int，文件镜像值 20（14 00 00 00），全 .text 只有这一处引用、无人写入。
    // 04 笔记写 count>15 是错的。【261201】
    if (StableNormalBit(Dot(n, nold), e.cnt)) e.flags |= 0x40;
}

// ---------------------------------------------------------------------------------------------
// 阶段 3 的两层合并：0x1807AF990
// ---------------------------------------------------------------------------------------------
bool MergeTwoLayer(Entry& e, Entry& e2, std::vector<Rec>& rec) {
    if (e2.cnt == 0) return false;
    Rec& r1 = rec[size_t(e.idx4)];
    Rec& r2 = rec[size_t(e2.idx4)];
    if (!r1.valid || !r2.valid) return false;
    const float dy = r2.pos[1] - r1.pos[1];
    const float dx = r2.pos[0] - r1.pos[0];
    const float dz = r2.pos[2] - r1.pos[2];
    const float along = std::fabs(dx * r1.n[0] + dy * r1.n[1] + dz * r1.n[2]);
    const float len = std::sqrt(dx * dx + dy * dy + dz * dz);
    const float dir[3] = {dx / len, dy / len, dz / len};
    const bool cond1 = (0.0f < dir[0] * r1.n[0] + dir[1] * r1.n[1] + dir[2] * r1.n[2]) &&
                       ((r2.n[0] * dir[0] + r2.n[1] * dir[1] + dir[2] * r2.n[2] < 0.0f) || (dir[0] * e2.u[0] + dir[1] * e2.u[1] + dir[2] * e2.u[2] < 0.0f));
    const bool cond2 = (along < 0.1) || (static_cast<double>(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]) < 0.01);
    if (!(cond1 || cond2)) return false;
    e.sumW += e2.sumW;
    for (int a = 0; a < 3; ++a) e.Sa[a] = e2.Sa[a] + e.Sa[a];
    for (int a = 0; a < 6; ++a) { e.Sbb[a] = e2.Sbb[a] + e.Sbb[a]; e.Saa[a] = e2.Saa[a] + e.Saa[a]; }
    // cnt：原版是字节加法（0x1807AFC33～C49，`add al,[rdi+1]`，结果 ≠ 0xFF 才写回；＝ 0xFF 时保留旧值）
    const uint8_t s = static_cast<uint8_t>(e.cnt + e2.cnt);
    if (s != 0xff) e.cnt = s;
    const float dNew = e2.u[0] * r1.n[0] + r1.n[1] * e2.u[1] + r1.n[2] * e2.u[2];
    const float dOld = r1.n[1] * e.u[1] + r1.n[0] * e.u[0] + r1.n[2] * e.u[2];
    if (std::fabs(static_cast<double>(dOld)) < std::fabs(static_cast<double>(dNew)) && (0.0f <= dNew || !(e.flags & 0x40))) {
        e.u[0] = e2.u[0]; e.u[1] = e2.u[1]; e.u[2] = e2.u[2];
    }
    e2.cnt = 0; e2.sumW = 0.0f;
    for (int a = 0; a < 3; ++a) e2.Sa[a] = 0.0f;
    for (int a = 0; a < 6; ++a) { e2.Sbb[a] = 0.0f; e2.Saa[a] = 0.0f; }
    e2.flags &= static_cast<uint8_t>(~(0x04u | 0x10u | 0x40u));   // 0x1807AFCF3～D06：btr 2、btr 4、btr 6
    r2.valid = 0;
    return true;
}

// ---------------------------------------------------------------------------------------------
// 条目自身 PCA 法线：0x1807A0090（阶段 10 用）
// ---------------------------------------------------------------------------------------------
void OwnNormal(const Entry& e, float out[3]) {
    if (e.cnt <= 1) return;
    const double inv = 1.0 / static_cast<double>(e.sumW);
    const float mf[3] = {static_cast<float>(static_cast<double>(e.Sa[0]) * inv), static_cast<float>(static_cast<double>(e.Sa[1]) * inv),
                         static_cast<float>(static_cast<double>(e.Sa[2]) * inv)};
    double A[9] = {e.Sbb[0] * inv, e.Sbb[1] * inv, e.Sbb[2] * inv, e.Sbb[1] * inv, e.Sbb[3] * inv, e.Sbb[4] * inv,
                   e.Sbb[2] * inv, e.Sbb[4] * inv, e.Sbb[5] * inv};
    double V[9], val[3], evMax[3], evMin[3];
    EigMaxMidMin(A, V, val, 1e-3, 10, evMax, evMin);
    const bool planar = (val[1] > 0.05) && (val[1] * 0.5 > val[2]);
    out[0] = static_cast<float>(evMin[0]); out[1] = static_cast<float>(evMin[1]); out[2] = static_cast<float>(evMin[2]);
    if (planar) return;
    const double mx = static_cast<double>(mf[0]), my = static_cast<double>(mf[1]), mz = static_cast<double>(mf[2]);
    double B[9] = {e.Saa[0] * inv - mx * mx, e.Saa[1] * inv - my * mx, e.Saa[2] * inv - mz * mx,
                   e.Saa[1] * inv - mx * my, e.Saa[3] * inv - my * my, e.Saa[4] * inv - mz * my,
                   e.Saa[2] * inv - mx * mz, e.Saa[4] * inv - my * mz, e.Saa[5] * inv - mz * mz};
    EigMaxVector(B, V, val, 1e-6, evMin);                      // 输出覆盖 evMin 槽
    const double c0 = evMax[1] * evMin[2] - evMax[2] * evMin[1];
    const double c1 = evMax[2] * evMin[0] - evMin[2] * evMax[0];
    const double c2 = evMin[1] * evMax[0] - evMax[1] * evMin[0];
    float c[3] = {static_cast<float>(c0), static_cast<float>(c1), static_cast<float>(c2)};
    const float cc = c[1] * c[1] + c[0] * c[0] + c[2] * c[2];
    if (0.0f < cc) {
        const float k = 1.0f / std::sqrt(cc);
        c[0] *= k; c[1] *= k; c[2] *= k;
    }
    out[0] = c[0]; out[1] = c[1]; out[2] = c[2];
}

// ---------------------------------------------------------------------------------------------
// 邻域 PCA 拟合：0x1807A1FE0（阶段 10 用）。cnt ≤ 2 返回 false。
// ---------------------------------------------------------------------------------------------
bool PcaFit(const Rec* pts, int cnt, const float* c, double* ev) {
    if (cnt <= 2) return false;
    double A[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = 0; i < cnt; ++i) {
        const float* p = pts[i].pos;
        const float dx = p[0] - c[0], dy = p[1] - c[1], dz = p[2] - c[2];
        A[0] += static_cast<double>(dx * dx);
        A[1] += static_cast<double>(dx * dy); A[3] = A[1];
        A[2] += static_cast<double>(dz * dx); A[6] = A[2];
        A[4] += static_cast<double>(dy * dy);
        A[5] += static_cast<double>(dz * dy); A[7] = A[5];
        A[8] += static_cast<double>(dz * dz);
    }
    const double inv = static_cast<double>(static_cast<float>(1.0 / static_cast<double>(static_cast<float>(cnt))));
    for (int i = 0; i < 9; ++i) A[i] *= inv;
    double V[9], diag[3];
    EigSortedAscending(A, V, diag, 1e-3);
    ev[0] = V[0]; ev[1] = V[3]; ev[2] = V[6];
    return true;
}

// ---------------------------------------------------------------------------------------------
// 阶段 10：0x1807EE050
// ---------------------------------------------------------------------------------------------
/// 阶段 10 的逐条目：0x1807EE050。返回 false＝未到「正常完成点」（主条目此时不再处理第二层）。
/// 失败时的无效化（反汇编控制流）：邻居数 0 或 pcaFit 失败 → valid=0（主、第二层都是）；特征向量非有限或 |v|²=0 →
/// 只有主条目 valid=0，第二层直接跳到下一条（goto 下一条，不无效化）
bool Stage10Entry(Work& w, int ei, Entry& e, std::vector<Nb>& nbs, bool isL2) {
    Rec& r = w.rec[size_t(e.idx4)];
    const int R = Stage10Radius(w);                             // 【261201 R2】g≥0.39 时取 w.T.s10RadiusCells（见 detail.h）
    const int W = 2 * R + 1;
    const double invW2 = 1.0 / static_cast<double>(W * W);
    GatherRecs(w, ei, e, r, W, R, 0.0f, invW2, nbs);           // 门限 0（反汇编 ctx+0xA8＝0）
    const int cnt = static_cast<int>(nbs.size());
    if (cnt == 0) { r.valid = 0; return false; }
    float mean[3] = {0.0f, 0.0f, 0.0f};
    std::vector<Rec> pts(nbs.size());
    for (size_t i = 0; i < nbs.size(); ++i) {
        const Rec& nr = w.rec[size_t(nbs[i].l2 < 0 ? w.ent[size_t(nbs[i].ent)].idx4 : w.l2[size_t(nbs[i].l2)].idx4)];
        pts[i] = nr;
        mean[0] += nr.pos[0]; mean[1] += nr.pos[1]; mean[2] += nr.pos[2];
    }
    const double dInv = 1.0 / static_cast<double>(cnt);
    mean[0] = static_cast<float>(static_cast<double>(mean[0]) * dInv);
    mean[1] = static_cast<float>(static_cast<double>(mean[1]) * dInv);
    mean[2] = static_cast<float>(static_cast<double>(mean[2]) * dInv);
    double ev[3];
    if (!PcaFit(pts.data(), cnt, mean, ev)) { r.valid = 0; return false; }
    float v[3] = {static_cast<float>(ev[0]), static_cast<float>(ev[1]), static_cast<float>(ev[2])};
    for (int a = 0; a < 3; ++a) if (!std::isfinite(v[a])) { if (!isL2) r.valid = 0; return false; }
    const float vv = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if (!(vv > 0.0f)) { if (!isL2) r.valid = 0; return false; }
    float n0[3] = {0.0f, 0.0f, 0.0f};
    OwnNormal(e, n0);
    const float len = std::sqrt(vv);
    float n[3] = {v[0] / len, v[1] / len, v[2] / len};
    if (Dot(n, e.u) < 0.0f) { n[0] = -n[0]; n[1] = -n[1]; n[2] = -n[2]; }
    const float n0len = std::sqrt(n0[1] * n0[1] + n0[0] * n0[0] + n0[2] * n0[2]);
    float u0[3] = {n0[0] / n0len, n0[1] / n0len, n0[2] / n0len};
    if (Dot(u0, e.u) < 0.0f) { u0[0] = -u0[0]; u0[1] = -u0[1]; u0[2] = -u0[2]; }
    const float score = Dot(u0, n);
    w.a5[size_t(e.idx4)] = score;
    if (score >= w.T.s10ScoreOwn) { r.n[0] = u0[0]; r.n[1] = u0[1]; r.n[2] = u0[2]; }   // 【261201 R2】0.8 → w.T.s10ScoreOwn
    else { r.n[0] = n[0]; r.n[1] = n[1]; r.n[2] = n[2]; }
    return true;
}

// ---------------------------------------------------------------------------------------------
// 阶段 11 的 PCA 平面：0x18079EDC0。对邻居法线做切向投影 q＝(I−n0n0ᵀ)n_i 后 PCA；输出 f＝±λ_max（acc1 定号）、x＝±λ_mid（acc2 定号），
// 数组 6＝λ_mid 的特征向量（列 1）。【261201 纠正】之前把 f/x 与 λ_mid/λ_max 的对应关系弄反了（反汇编 0x18079FF7B 起：param_4←diagTmp[2]、param_5←diagTmp[1]）
// ---------------------------------------------------------------------------------------------
void PcaPlane(const Work& w, const Rec& r, const Rec* pts, int cnt, float* fOut, float* xOut, float* e2Out) {
    const double n0[3] = {static_cast<double>(r.n[0]), static_cast<double>(r.n[1]), static_cast<double>(r.n[2])};
    double P[9];
    P[0] = 1.0 - n0[0] * n0[0]; P[4] = 1.0 - n0[1] * n0[1]; P[8] = 1.0 - n0[2] * n0[2];
    P[1] = P[3] = 0.0 - n0[0] * n0[1];
    P[2] = P[6] = 0.0 - n0[0] * n0[2];
    P[5] = P[7] = 0.0 - n0[1] * n0[2];
    std::vector<double> q(size_t(3) * cnt, 0.0);
    double mean[3] = {0.0, 0.0, 0.0};
    for (int i = 0; i < cnt; ++i) {
        const double nx = static_cast<double>(pts[i].n[0]), ny = static_cast<double>(pts[i].n[1]), nz = static_cast<double>(pts[i].n[2]);
        const double qx = nx * P[0] + ny * P[3] + nz * P[6];
        const double qy = nx * P[1] + ny * P[4] + nz * P[7];
        const double qz = nx * P[2] + ny * P[5] + nz * P[8];
        q[size_t(3) * i] = qx; q[size_t(3) * i + 1] = qy; q[size_t(3) * i + 2] = qz;
        mean[0] += qx; mean[1] += qy; mean[2] += qz;
    }
    const double dcnt = static_cast<double>(cnt);
    mean[0] /= dcnt; mean[1] /= dcnt; mean[2] /= dcnt;
    double xx = 0, xy = 0, xz = 0, yy = 0, yz = 0, zz = 0;
    for (int i = 0; i < cnt; ++i) {
        const double dx = q[size_t(3) * i] - mean[0], dy = q[size_t(3) * i + 1] - mean[1], dz = q[size_t(3) * i + 2] - mean[2];
        xx = xx + dx * dx;
        xy = xy + dy * dx;
        xz = xz + dz * dx;
        yy = yy + dy * dy;
        yz = yz + dz * dy;
        zz = zz + dz * dz;
    }
    const double inv = 1.0 / dcnt;
    xx *= inv; xy *= inv; xz *= inv; yy *= inv; yz *= inv; zz *= inv;
    double M[9] = {xx, xy, xz, xy, yy, yz, xz, yz, zz};
    double V[9], diag[3];
    EigSortedAscending(M, V, diag, 1e-3);
    const double e1[3] = {V[1], V[4], V[7]};                      // 列 1（λ_mid 的特征向量）
    const double e2[3] = {V[2], V[5], V[8]};                      // 列 2（λ_max 的特征向量）
    // 阶段 11 把 param_9（本函数的列 1，r13）存入数组 6；param_8（列 2，r12）只是调用方的局部量（反汇编 0x18079F52F～0x18079F5BF）
    e2Out[0] = static_cast<float>(e1[0]); e2Out[1] = static_cast<float>(e1[1]); e2Out[2] = static_cast<float>(e1[2]);
    double P1[9], P2[9];
    P1[0] = 1.0 - e1[0] * e1[0]; P1[4] = 1.0 - e1[1] * e1[1]; P1[8] = 1.0 - e1[2] * e1[2];
    P1[1] = P1[3] = 0.0 - e1[0] * e1[1]; P1[2] = P1[6] = 0.0 - e1[2] * e1[0]; P1[5] = P1[7] = 0.0 - e1[2] * e1[1];
    P2[0] = 1.0 - e2[0] * e2[0]; P2[4] = 1.0 - e2[1] * e2[1]; P2[8] = 1.0 - e2[2] * e2[2];
    P2[1] = P2[3] = 0.0 - e2[0] * e2[1]; P2[2] = P2[6] = 0.0 - e2[2] * e2[0]; P2[5] = P2[7] = 0.0 - e2[2] * e2[1];
    const double c0[3] = {static_cast<double>(r.pos[0]), static_cast<double>(r.pos[1]), static_cast<double>(r.pos[2])};
    double acc1 = 0.0, acc2 = 0.0;
    for (int i = 0; i < cnt; ++i) {
        const double nx = static_cast<double>(pts[i].n[0]), ny = static_cast<double>(pts[i].n[1]), nz = static_cast<double>(pts[i].n[2]);
        // w = P1·n，归一化
        double wx = nx * P1[0] + ny * P1[3] + nz * P1[6];
        double wy = nx * P1[1] + ny * P1[4] + nz * P1[7];
        double wz = nx * P1[2] + ny * P1[5] + nz * P1[8];
        {
            const double len = std::sqrt(wx * wx + wz * wz + wy * wy);
            const double k = 1.0 / len;
            wx *= k; wy *= k; wz *= k;
        }
        double dx = c0[0] - static_cast<double>(pts[i].pos[0]), dy = c0[1] - static_cast<double>(pts[i].pos[1]), dz = c0[2] - static_cast<double>(pts[i].pos[2]);
        double ux = dx * P1[0] + dy * P1[3] + dz * P1[6];
        double uy = dx * P1[1] + dy * P1[4] + dz * P1[7];
        double uz = dx * P1[2] + dy * P1[5] + dz * P1[8];
        {
            const double len = std::sqrt(ux * ux + uy * uy + uz * uz);
            const double k = 1.0 / len;
            ux *= k; uy *= k; uz *= k;
        }
        double s[3];
        if (ux * e2[0] + uz * e2[2] + uy * e2[1] <= 0.0) { s[0] = -e2[0]; s[1] = -e2[1]; s[2] = -e2[2]; }
        else { s[0] = e2[0]; s[1] = e2[1]; s[2] = e2[2]; }
        acc1 = (s[2] * wz + s[1] * wy) + s[0] * wx + acc1;
        // v = P2·n，归一化
        double vx = nx * P2[0] + ny * P2[3] + nz * P2[6];
        double vy = nx * P2[1] + ny * P2[4] + nz * P2[7];
        double vz = nx * P2[2] + ny * P2[5] + nz * P2[8];
        {
            const double len = std::sqrt(vx * vx + vz * vz + vy * vy);
            const double k = 1.0 / len;
            vx *= k; vy *= k; vz *= k;
        }
        dx = c0[0] - static_cast<double>(pts[i].pos[0]); dy = c0[1] - static_cast<double>(pts[i].pos[1]); dz = c0[2] - static_cast<double>(pts[i].pos[2]);
        ux = dx * P2[0] + dy * P2[3] + dz * P2[6];
        uy = dx * P2[1] + dy * P2[4] + dz * P2[7];
        uz = dx * P2[2] + dy * P2[5] + dz * P2[8];
        {
            const double len = std::sqrt(ux * ux + uy * uy + uz * uz);
            const double k = 1.0 / len;
            ux *= k; uy *= k; uz *= k;
        }
        if (ux * e1[0] + uz * e1[2] + uy * e1[1] <= 0.0) { s[0] = -e1[0]; s[1] = -e1[1]; s[2] = -e1[2]; }
        else { s[0] = e1[0]; s[1] = e1[1]; s[2] = e1[2]; }
        acc2 = acc2 + (s[1] * vy + s[2] * vz + s[0] * vx);
    }
    double f = diag[2], x = diag[1];                              // 反汇编 0x18079FF7B～0x18079FFAF：param_4 ← ±diagTmp[2]（λ_max）、param_5 ← ±diagTmp[1]（λ_mid）
    if (!(0.0 < acc1)) f = -f;                                     // vcomisd xmm9(acc1),0；jbe → 取反
    if (acc2 <= 0.0) x = -x;                                       // vcomisd xmm12(acc2),0；ja → 不取反
    *fOut = static_cast<float>(f);
    *xOut = static_cast<float>(x);
}

// ---------------------------------------------------------------------------------------------
// 显卡密度筛选（03 §3.2）的处理器版：键＝floor(p·rcp(g))，fmix64，线性探查，27 邻域
// ---------------------------------------------------------------------------------------------
struct KeyTable {
    uint64_t cap = 0;
    std::vector<uint64_t> keys;   // 空槽 = ~0ull
    std::vector<int32_t> vals;
    void Init(size_t n) {
        cap = 0x80000u;
        while (cap < static_cast<uint32_t>(static_cast<float>(n) / 0.8f)) cap <<= 1;
        keys.assign(size_t(cap), ~0ull);
        vals.assign(size_t(cap), -1);
    }
    static uint64_t Hash(uint64_t k, uint64_t cap) { return Fmix64(k) & (cap - 1); }
    void Insert(uint64_t key, int32_t i) {
        uint64_t s = Hash(key, cap);
        while (keys[s] != ~0ull && keys[s] != key) s = (s + 1) & (cap - 1);
        keys[s] = key;
        vals[s] = i;                                             // 普通写：最大下标胜出
    }
    int32_t Lookup(uint64_t key) const {
        uint64_t s = Hash(key, cap);
        while (keys[s] != key) {
            if (keys[s] == ~0ull) return -1;
            s = (s + 1) & (cap - 1);
        }
        return vals[s];
    }
};

}  // namespace

/// 显卡密度筛选：返回数组 1（按记录下标）。ptsIdx/ptsPos/nid 为 0x1808262D0 组装的点表。
void GpuDensityFilter(float g, const std::vector<int32_t>& ptsIdx, const std::vector<F3>& ptsPos, const std::vector<uint8_t>& nid,
                      std::vector<float>& arr1) {
    const int n = static_cast<int>(ptsIdx.size());
    std::vector<float> density(static_cast<size_t>(n), 0.0f);
    if (n == 0) { arr1.assign(arr1.size(), 0.0f); return; }
    const float rcp = 1.0f / g;                                 // rcp.approx.ftz：2 的幂格长下精确
    std::vector<int> ix(n), iy(n), iz(n);
    KeyTable tab;
    tab.Init(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        ix[i] = static_cast<int>(std::floor(ptsPos[size_t(i)][0] * rcp));
        iy[i] = static_cast<int>(std::floor(ptsPos[size_t(i)][1] * rcp));
        iz[i] = static_cast<int>(std::floor(ptsPos[size_t(i)][2] * rcp));
        tab.Insert(DensityKey(ix[i], iy[i], iz[i]), i);
    }
    const float kInv9 = 0.111111112f;                           // 0f3DE38E39
    for (int i = 0; i < n; ++i) {
        float best = -999999.0f;
        for (int k = 0; k < 27; ++k) {
            const int nx = ix[i] - 1 + k % 3, ny = iy[i] - 1 + (k / 3) % 3, nz = iz[i] - 1 + static_cast<int>(static_cast<float>(k) * kInv9);
            const int32_t v = tab.Lookup(DensityKey(nx, ny, nz));
            if (v == -1 || nid[size_t(v)] != nid[size_t(i)]) continue;
            const float dx = ptsPos[size_t(i)][0] - ptsPos[size_t(v)][0];
            const float dy = ptsPos[size_t(i)][1] - ptsPos[size_t(v)][1];
            const float dz = ptsPos[size_t(i)][2] - ptsPos[size_t(v)][2];
            const double d = std::sqrt(std::fma(static_cast<double>(dz), static_cast<double>(dz),
                                                std::fma(static_cast<double>(dx), static_cast<double>(dx), static_cast<double>(dy) * static_cast<double>(dy))));
            const float df = static_cast<float>(d);
            if (df > best) best = df;
        }
        density[size_t(i)] = (best < 0.0f) ? 0.0f : best;
    }
    std::vector<float> filtered(density);
    for (int i = 0; i < n; ++i) {
        float sum = 0.0f;
        int cnt = 0;
        for (int k = 0; k < 27; ++k) {
            const int nx = ix[i] - 1 + k % 3, ny = iy[i] - 1 + (k / 3) % 3, nz = iz[i] - 1 + static_cast<int>(static_cast<float>(k) * kInv9);
            const int32_t v = tab.Lookup(DensityKey(nx, ny, nz));
            if (v == -1) continue;
            sum += density[size_t(v)];
            ++cnt;
        }
        if (cnt == 0) continue;                                  // 不写：保持原值
        filtered[size_t(i)] = sum / static_cast<float>(cnt);
    }
    std::fill(arr1.begin(), arr1.end(), 0.0f);
    for (int j = 0; j < n; ++j) arr1[size_t(ptsIdx[size_t(j)])] = filtered[size_t(j)];
}

namespace {

/// 阶段 11 的逐条目：0x1807EEB20。返回 0＝cnt<3（记录置无效，第二层也跳过）；1＝正常完成
int Stage11Entry(Work& w, int ei, Entry& e, std::vector<Nb>& nbs) {
    Rec& r = w.rec[size_t(e.idx4)];
    GatherRecs(w, ei, e, r, 3, 1, -0.17365f, 1.0 / 9.0, nbs);
    const int cnt = static_cast<int>(nbs.size());
    if (cnt < 3) { r.valid = 0; return 0; }
    std::vector<Rec> pts(nbs.size());
    for (size_t i = 0; i < nbs.size(); ++i) pts[i] = w.rec[size_t(nbs[i].l2 < 0 ? w.ent[size_t(nbs[i].ent)].idx4 : w.l2[size_t(nbs[i].l2)].idx4)];
    float f = 0.0f, x = 0.0f;
    F3 e2v{{0.0f, 0.0f, 0.0f}};
    PcaPlane(w, r, pts.data(), cnt, &f, &x, e2v.v);
    w.a4[size_t(e.idx4)] = static_cast<float>(std::fabs(static_cast<double>(x / f)));
    w.a2[size_t(e.idx4)] = w.a1[size_t(e.idx4)] * f;
    w.a6[size_t(e.idx4)] = e2v;
    return 1;
}

/// SSE 的 maxss/minss 语义：第一操作数是 NaN → 返回第二操作数；第二操作数是 NaN → 返回它（NaN）；否则比较
inline float SseMax(float a, float b) { return std::isnan(a) ? b : (a > b ? a : b); }
inline float SseMin(float a, float b) { return std::isnan(a) ? b : (a < b ? a : b); }

/// 阶段 13 的循环体：0x1807EF020 的邻居统计（主条目与第二层共用；累加器跨条目延续）
void Stage13Loop(Work& w, const Entry& e, const std::vector<Nb>& nbs, const std::vector<int32_t>& dir,
                 float& maxV, float& minV, float& bestS, float& worstS, float& a, float& b, bool progressive) {
    const int idx = e.idx4;
    for (size_t j = 0; j < nbs.size(); ++j) {
        const int32_t nbRec = nbs[j].l2 < 0 ? w.ent[size_t(nbs[j].ent)].idx4 : w.l2[size_t(nbs[j].l2)].idx4;
        const float v = w.a2[size_t(nbRec)];
        maxV = SseMax(v, maxV);                                  // vmaxss xmm12,xmm11,xmm12
        minV = SseMin(v, minV);                                  // vminss xmm13,xmm11,xmm13
        const int dx = dir[3 * j], dy = dir[3 * j + 1], dz = dir[3 * j + 2];
        if (dx == 0 && dy == 0 && dz == 0) continue;
        const float fdx = static_cast<float>(dx), fdy = static_cast<float>(dy), fdz = static_cast<float>(dz);
        const float len = std::sqrt((fdy * fdy + fdx * fdx) + fdz * fdz);     // sqrtf((fdy² + fdx²) + fdz²)
        const float ux = fdx / len, uy = fdy / len, uz = fdz / len;
        const F3& t = w.a6[size_t(nbRec)];
        const float s = (ux * t[0] + uy * t[1]) + uz * t[2];
        // 04b ★A（0x1807EF434 movss xmm0,[rsi+rdi*4]，rsi＝params[8]＝&数组2）：中心量是数组2[outIdx]，不是数组4
        const float centre = w.a2[size_t(idx)];
        if (s > bestS) { a = std::fabs(centre - v); bestS = s; }
        if (worstS > s) { b = std::fabs(centre - v); worstS = s; }
        if (progressive) w.a5[size_t(idx)] = SseMax(a, b);
    }
}

/// 阶段 15 的吸附：0x1807EC570——out＝round((pos − m)/g)·g
void SnapToMean(const Rec& r, const Entry& e, float g, float* out) {
    float m[3];
    MeanOf(e, m);
    const float invS = InvScale(g);
    out[0] = r.pos[0] - m[0];
    out[1] = r.pos[1] - m[1];
    out[2] = r.pos[2] - m[2];
    out[0] = static_cast<float>(RoundHalfAway(out[0] * invS)) * g;
    out[1] = static_cast<float>(RoundHalfAway(out[1] * invS)) * g;
    out[2] = static_cast<float>(RoundHalfAway(out[2] * invS)) * g;
}

int CountValid(const Work& w) {
    int c = 0;
    for (const Rec& r : w.rec) c += (r.valid != 0);
    return c;
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// 主流程：预处理 a/b ＋ 阶段 0～15
// ---------------------------------------------------------------------------------------------
void RunStages(Work& w) {
    const int nRec = w.nRec();
    w.tau2 = 0.75f * w.g * w.g;
    const float g = w.g;
    auto runStage0 = [&]() {
        for (int i = 0; i < w.nEnt(); ++i) {
            Entry& e = w.ent[size_t(i)];
            if (e.idx4 < 0 || e.idx4 >= nRec) continue;
            PcaNormal(e, w.rec[size_t(e.idx4)], w.tau2, w.T.pca0PlanarMid);
            if (e.next >= 0) {
                Entry& e2 = w.l2[size_t(e.next)];
                if (e2.idx4 >= 0 && e2.idx4 < nRec) PcaNormal(e2, w.rec[size_t(e2.idx4)], w.tau2, w.T.pca0PlanarMid);
            }
        }
    };
    runStage0();                                                // 预处理 a：阶段 0
    if (w.onStage) w.onStage(w, "pre-a");
    if (w.stats) w.stats->validAfterStage0 = CountValid(w);
    if (w.onStage) w.onStage(w, "stage0");
    // 预处理 b：阶段 1 只处理表 C 对偶条目（f8 ≥ 0）；本存储无表 C → 空
    runStage0();                                                // 步 1：阶段 0 再跑一遍（幂等）
    std::vector<Nb> nbs;
    std::vector<int32_t> dirs;
    // 步 2：阶段 2（A 区间）
    for (int i = 0; i < w.nEnt(); ++i) {
        if (i == w.exclEntry) continue;
        Entry& e = w.ent[size_t(i)];
        if (e.idx4 < 0 || e.idx4 >= nRec) continue;
        Rec& r = w.rec[size_t(e.idx4)];
        if (e.cnt != 0 && r.valid) {
            float tmp[3];
            Snap(r, e, g, tmp);
            ReestimateNormal(w, e, r, i);
            Project(r, e, tmp);
        }
        if (e.next >= 0) {
            Entry& e2 = w.l2[size_t(e.next)];
            if (e2.idx4 < 0 || e2.idx4 >= nRec) continue;
            Rec& r2 = w.rec[size_t(e2.idx4)];
            if (e2.cnt != 0 && r2.valid) {
                float tmp[3];
                Snap(r2, e2, g, tmp);
                ReestimateNormal(w, e2, r2, i);
                Project(r2, e2, tmp);
            }
        }
    }
    if (w.onStage) w.onStage(w, "stage2");
    // 步 3：阶段 3（A 区间）
    for (int i = 0; i < w.nEnt(); ++i) {
        if (i == w.exclEntry) continue;
        Entry& e = w.ent[size_t(i)];
        if (e.idx4 < 0 || e.idx4 >= nRec) continue;
        Rec& r = w.rec[size_t(e.idx4)];
        if (!(e.cnt != 0 && r.valid)) continue;
        float tmp[3];
        Snap(r, e, g, tmp);
        if (e.next >= 0) MergeTwoLayer(e, w.l2[size_t(e.next)], w.rec);
        Project(r, e, tmp);
    }
    if (w.onStage) w.onStage(w, "stage3");
    // 步 5：阶段 5（A 区间）
    for (int i = 0; i < w.nEnt(); ++i) {
        if (i == w.exclEntry) continue;
        Entry& e = w.ent[size_t(i)];
        if (e.idx4 < 0 || e.idx4 >= nRec) continue;
        auto do5 = [&](Entry& ee) {
            Rec& r = w.rec[size_t(ee.idx4)];
            if (!(ee.cnt != 0 && r.valid)) return;
            float tmp[3];
            Snap(r, ee, g, tmp);
            Project(r, ee, tmp);
        };
        do5(e);
        if (e.next >= 0) do5(w.l2[size_t(e.next)]);
    }
    if (w.stats) w.stats->validAfterPre = CountValid(w);
    if (w.onStage) w.onStage(w, "pre");
    // 中间：数组 1～6、点表、显卡密度筛选（03 §3.3）
    w.a1.assign(size_t(nRec), 0.0f); w.a2.assign(size_t(nRec), 0.0f); w.a3.assign(size_t(nRec), 0.0f);
    w.a4.assign(size_t(nRec), 0.0f); w.a5.assign(size_t(nRec), 0.0f); w.a6.assign(size_t(nRec), F3{{0, 0, 0}});
    {
        std::vector<int32_t> ptsIdx;
        std::vector<F3> ptsPos;
        std::vector<uint8_t> nid;
        auto push = [&](const Entry& e) {
            if (!(e.idx4 >= 0 && e.idx4 < nRec)) return;
            const Rec& r = w.rec[size_t(e.idx4)];
            if (!r.valid) return;
            ptsIdx.push_back(e.idx4);
            ptsPos.push_back(F3{{r.pos[0], r.pos[1], r.pos[2]}});
            nid.push_back(static_cast<uint8_t>(e.flags & 1));
        };
        for (int i = 0; i < w.nEnt(); ++i) {
            const Entry& e = w.ent[size_t(i)];
            push(e);
            if (e.next >= 0 && w.l2[size_t(e.next)].cnt != 0) push(w.l2[size_t(e.next)]);
        }
        GpuDensityFilter(g, ptsIdx, ptsPos, nid, w.a1);
        if (w.stats) w.stats->nPoints = static_cast<int>(ptsIdx.size());
    }
    // 步 9：阶段 9（B 区间）
    auto stage9 = [&](Entry& e) {
        Rec& r = w.rec[size_t(e.idx4)];
        if (!(e.cnt > 1 && r.valid)) return;
        float tmp[3];
        Snap(r, e, g, tmp);
        float m[3];
        MeanOf(e, m);
        r.pos[0] = m[0] + tmp[0]; r.pos[1] = m[1] + tmp[1]; r.pos[2] = m[2] + tmp[2];
        e.flags &= static_cast<uint8_t>(~0x40u);
        r.valid = !(((m[1] * m[1] + m[0] * m[0]) + m[2] * m[2]) >= w.tau2);
    };
    for (int i = 0; i < w.nEnt(); ++i) {
        Entry& e = w.ent[size_t(i)];
        if (e.idx4 < 0 || e.idx4 >= nRec) continue;
        stage9(e);
        if (e.next >= 0) {
            Entry& e2 = w.l2[size_t(e.next)];
            if (e2.idx4 >= 0 && e2.idx4 < nRec) stage9(e2);
        }
    }
    if (w.stats) w.stats->validAfterStage9 = CountValid(w);
    if (w.onStage) w.onStage(w, "stage9");
    // 步 10：阶段 10（A 区间；params[0].hi 改写成 R）。【261201 R2】R 与 Stage10Entry 同源（Stage10Radius(w)）
    {
        const int R = Stage10Radius(w);
        w.tau2 = static_cast<float>(R);
        auto ok10 = [&](const Entry& e) { return e.cnt != 0 && e.idx4 < nRec && w.rec[size_t(e.idx4)].valid && !(e.flags & 0x40); };
        for (int i = 0; i < w.nEnt(); ++i) {
            if (i == w.exclEntry) continue;
            Entry& e = w.ent[size_t(i)];
            if (e.idx4 < 0 || e.idx4 >= nRec) continue;
            // 主条目不过入口检查（cnt==0、无效、锁定）→ 原版直接跳到第二层；主条目失败（cnt/拟合/非有限）→ 下一条
            if (ok10(e) && !Stage10Entry(w, i, e, nbs, false)) continue;
            if (e.next >= 0) {
                Entry& e2 = w.l2[size_t(e.next)];
                if (e2.idx4 >= 0 && e2.idx4 < nRec && ok10(e2)) Stage10Entry(w, i, e2, nbs, true);
            }
        }
    }
    if (w.stats) w.stats->validAfterStage10 = CountValid(w);
    if (w.onStage) w.onStage(w, "stage10");
    // 步 11：阶段 11（A 区间）
    for (int i = 0; i < w.nEnt(); ++i) {
        if (i == w.exclEntry) continue;
        Entry& e = w.ent[size_t(i)];
        if (e.idx4 < 0 || e.idx4 >= nRec) continue;
        int st = 1;
        if (e.cnt != 0 && w.rec[size_t(e.idx4)].valid) st = Stage11Entry(w, i, e, nbs);
        if (st == 0) continue;                                  // 主条目 cnt<3 → 第二层不处理
        if (e.next >= 0) {
            Entry& e2 = w.l2[size_t(e.next)];
            if (e2.idx4 >= 0 && e2.idx4 < nRec && e2.cnt != 0 && w.rec[size_t(e2.idx4)].valid) Stage11Entry(w, i, e2, nbs);
        }
    }
    if (w.stats) w.stats->validAfterStage11 = CountValid(w);
    if (w.onStage) w.onStage(w, "stage11");
    w.tau2 = 1.0f;                                              // params[0].hi ← 1（阶段 11 开头）
    // 步 13：阶段 13（A 区间）
    for (int i = 0; i < w.nEnt(); ++i) {
        if (i == w.exclEntry) continue;
        Entry& e = w.ent[size_t(i)];
        if (e.idx4 < 0 || e.idx4 >= nRec) continue;
        float a = 10240000.0f, b = 10240000.0f;                 // 原版 xmm14/xmm15 的初值＝(float)表 A 行长 10,240,000
        float bestS = -std::numeric_limits<float>::infinity();
        float worstS = std::numeric_limits<float>::infinity();
        if (e.cnt != 0 && w.rec[size_t(e.idx4)].valid) {
            GatherIdxDir(w, i, e, w.rec[size_t(e.idx4)], -0.17365f, nbs, dirs);
            float maxV = -std::numeric_limits<float>::infinity(), minV = std::numeric_limits<float>::infinity();
            Stage13Loop(w, e, nbs, dirs, maxV, minV, bestS, worstS, a, b, false);
            w.a3[size_t(e.idx4)] = maxV - minV;
            w.a5[size_t(e.idx4)] = SseMax(a, b);   // vmaxss xmm1,xmm14,xmm15
        }
        if (e.next >= 0) {
            Entry& e2 = w.l2[size_t(e.next)];
            if (e2.idx4 >= 0 && e2.idx4 < nRec && e2.cnt != 0 && w.rec[size_t(e2.idx4)].valid) {
                GatherIdxDir(w, i, e2, w.rec[size_t(e2.idx4)], -0.17365f, nbs, dirs);
                float maxV = -std::numeric_limits<float>::infinity(), minV = std::numeric_limits<float>::infinity();
                // bestS/worstS/a/b 从主条目延续（原版第二层分支不重置 xmm9 与 [rsp+20h]）
                Stage13Loop(w, e2, nbs, dirs, maxV, minV, bestS, worstS, a, b, true);
                w.a3[size_t(e2.idx4)] = maxV - minV;
            }
        }
    }
    // 步 15：阶段 15（B 区间）只跑一遍——调度器伪码依次派发阶段 0xe、0xf、0x10、0x11 各一次（04 §1.3 写的「×2」不对）；
    // 第二遍也不幂等：pos = round((pos−m)/g)·g + (n·m)n 会把 m 有垂直于 n 分量的条目再挪一格（面落在体素面上时正是如此）
    auto stage15 = [&](Entry& e) {
        Rec& r = w.rec[size_t(e.idx4)];
        if (!(e.cnt > 1 && r.valid)) return;
        float tmp[3];
        SnapToMean(r, e, g, tmp);
        Project(r, e, tmp);
    };
    for (int i = 0; i < w.nEnt(); ++i) {
        Entry& e = w.ent[size_t(i)];
        if (e.idx4 < 0 || e.idx4 >= nRec) continue;
        stage15(e);
        if (e.next >= 0) {
            Entry& e2 = w.l2[size_t(e.next)];
            if (e2.idx4 >= 0 && e2.idx4 < nRec) stage15(e2);
        }
    }
    if (w.stats) w.stats->validAfterStage15 = CountValid(w);
    if (w.onStage) w.onStage(w, "stage15");
    // 步 18.5：【261201 R2 新增】阶段 16：位置邻域平均（MC 表登记之前）。默认 avgRadiusCells=0 → 整步跳过（逐位不变）
    if (w.T.avgRadiusCells > 0) Stage16AverageOffset(w, w.T);
    if (w.onStage) w.onStage(w, "stage16");
}

// ---------------------------------------------------------------------------------------------
// 【261201 R2 新增】阶段 16：位置邻域平均（R2_spec §3、R1-B §2(i)）。原版没有这一步；默认关（avgRadiusCells=0）。
// 对每个 cnt>1 ∧ valid 的输出记录 i（主条目与第二层各一次；不按 A 区间排除——这是纯 gather，不复制原版的区间怪癖）：
//   · 邻居：以 i 所在体素为中心、半径 R＝avgRadiusCells 格的立方窗 W＝2R+1（与 GatherRecs 同样的 (dx,dy,dz) 次序与 NbCoord），
//     门同阶段 2：cnt>1 ∧ valid（含自己与同体素的另一层）；
//   · 法线门 Dot(n_i, n_j) > avgNormalGate；台阶门 |d_j − d_i| < avgMaxDeltaMm，其中 d＝m·n＝(pos − 基点)·n，基点＝pos − d·n
//     （阶段 15 之后基点就是 SnapToMean 落到的格点，也是 SnapFoot 用的格点；m、n 不动）；
//   · 权重：avgKernelSigmaMm ≤ 0 → 均匀 1；否则 w_j＝exp(−(|p_j−p_i|/σ)²)（double，距离用改写前的位置）；
//   · 邻居数（含自己）≥ avgMinNeighbors 才改写：d̄＝Σ w_j d_j / Σ w_j（double 累加），pos_i ← 基点_i ＋ d̄·n_i（double 算、一次舍入到 float）；
//     否则保留原值（逐位不动）。
// 两遍 Jacobi：第一遍只读邻居、把全部 d̄ 与基点算到临时数组；第二遍统一写回 → 与线程数无关、逐位可复现。
// ---------------------------------------------------------------------------------------------
void Stage16AverageOffset(Work& w, const ReconstructTuning& T) {
    const int R = T.avgRadiusCells;
    if (R <= 0 || w.ent.empty()) return;
    const int W16 = 2 * R + 1;                                 // 立方窗边长（格）：1→3×3×3，2→5×5×5
    const double invW2 = 1.0 / static_cast<double>(W16 * W16);
    const int nRec = w.nRec();
    std::vector<double> dbar(size_t(nRec), 0.0);
    std::vector<float> base(size_t(3) * nRec, 0.0f);
    std::vector<uint8_t> rewrite(size_t(nRec), 0);
    const float sigma = T.avgKernelSigmaMm;
    const double invSigma2 = (sigma > 0.0f) ? 1.0 / (static_cast<double>(sigma) * static_cast<double>(sigma)) : 0.0;
    // 第一遍：只读邻居，算每个记录的 d̄（不写 pos）
    auto one = [&](int ei, const Entry& ce, const Rec& r) {
        const int idx = ce.idx4;
        float m[3];
        MeanOf(ce, m);
        const float* n = r.n;
        const float di = Dot(m, n);
        const double px = r.pos[0], py = r.pos[1], pz = r.pos[2];
        const int cx = w.keyOf[size_t(3) * ei], cy = w.keyOf[size_t(3) * ei + 1], cz = w.keyOf[size_t(3) * ei + 2];
        double sw = 0.0, sd = 0.0;
        int count = 0;
        auto take = [&](const Entry& ne, const Rec& nr) {
            if (!(T.avgNormalGate < Dot(n, nr.n))) return;             // 法线门（与阶段 2 同向写法：门 < 点积；NaN 不过）
            float mj[3];
            MeanOf(ne, mj);
            const float dj = Dot(mj, nr.n);
            if (!(std::fabs(dj - di) < T.avgMaxDeltaMm)) return;       // 台阶门（严格小于；NaN 不过）
            double wt = 1.0;
            if (sigma > 0.0f) {
                const double ex = static_cast<double>(nr.pos[0]) - px, ey = static_cast<double>(nr.pos[1]) - py,
                             ez = static_cast<double>(nr.pos[2]) - pz;
                wt = std::exp(-(ex * ex + ey * ey + ez * ez) * invSigma2);
            }
            sw += wt;
            sd += wt * static_cast<double>(dj);
            ++count;
        };
        for (int i = 0; i < W16 * W16 * W16; ++i) {
            const int dx = i % W16 - R;
            const int dy = (i / W16) % W16 - R;
            const int dz = static_cast<int>(static_cast<double>(i) * invW2) - R;
            const int32_t nb = w.FindVoxel(Work::NbCoord(cx, dx), Work::NbCoord(cy, dy), Work::NbCoord(cz, dz));
            if (nb < 0) continue;
            const Entry& ne = w.ent[size_t(nb)];
            if (ne.cnt > 1) {
                const Rec& nr = w.rec[size_t(ne.idx4)];
                if (nr.valid) take(ne, nr);
            }
            if (ne.next >= 0) {
                const Entry& n2 = w.l2[size_t(ne.next)];
                if (n2.cnt > 1) {
                    const Rec& nr = w.rec[size_t(n2.idx4)];
                    if (nr.valid) take(n2, nr);
                }
            }
        }
        if (count < T.avgMinNeighbors || !(sw > 0.0)) return;         // 邻居不足（或权重非正/非有限）：保留原值
        dbar[size_t(idx)] = sd / sw;
        base[size_t(3) * idx] = r.pos[0] - di * n[0];
        base[size_t(3) * idx + 1] = r.pos[1] - di * n[1];
        base[size_t(3) * idx + 2] = r.pos[2] - di * n[2];
        rewrite[size_t(idx)] = 1;
    };
    for (int i = 0; i < w.nEnt(); ++i) {
        const Entry& e = w.ent[size_t(i)];
        if (e.idx4 >= 0 && e.idx4 < nRec && e.cnt > 1 && w.rec[size_t(e.idx4)].valid) one(i, e, w.rec[size_t(e.idx4)]);
        if (e.next >= 0) {
            const Entry& e2 = w.l2[size_t(e.next)];
            if (e2.idx4 >= 0 && e2.idx4 < nRec && e2.cnt > 1 && w.rec[size_t(e2.idx4)].valid) one(i, e2, w.rec[size_t(e2.idx4)]);
        }
    }
    // 第二遍：统一写回 pos ＝ 基点 ＋ d̄·n（double 算，一次舍入）
    for (int k = 0; k < nRec; ++k) {
        if (!rewrite[size_t(k)]) continue;
        Rec& r = w.rec[size_t(k)];
        const double d = dbar[size_t(k)];
        for (int a = 0; a < 3; ++a)
            r.pos[a] = static_cast<float>(static_cast<double>(base[size_t(3) * k + a]) + d * static_cast<double>(r.n[a]));
    }
}

}  // namespace recon
}  // namespace zfo
