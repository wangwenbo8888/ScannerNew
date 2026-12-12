// zfo_integrate_refine.cpp — 【261129 原版复刻引擎 ZFO】BIG-A 的三段邻域细化（收集、批求解、重定稿）。
// ----------------------------------------------------------------------------
// 依据：docs/plans/orig-port/02c-biga-stages.md §2.1～§2.6；反汇编文本（Temp\opencode\zfo_impl\integrate\）：
//   · dis_1807B24A0.txt（收集：自己在 list[0]，12 方向 visitNeighbor，均值＝inv·sum，cnt>1 时法线均值双精度归一化）
//   · dis_1807B0120.txt（访问邻居：欧氏 mod 8、同块／跨块、count>1（暂存 >2）、dot(e->view,n_j) > −0.17365 且 ≠ 0）
//   · dis_1807E80D0.txt（重定稿：d=(double)(n·m)、pos=格点·g＋n·d、d<0 翻 n、bit0＝(0<=n·view)（NaN 算真）、
//     bit4 nFound>6&&cnt>5、暂存 nFound<4→valid=0、bit6 双精度阈值）
//   · dis_1807E6B80.txt（标量求解器：expf、Quake rsqrt 两步牛顿、(float)(1.0/(double)wsum)、逐项回退）
//   · dis_1807E75F0.txt＋dis_1807E8840.txt（AVX 批 8：8 个 lane 全算、整批回退、vdivps、vrsqrtps＋一步牛顿、查表 exp）
//   · 常数：-0.17365f[0x1809C5EE0]、4332.674f＝0x45876564、-1e8f[0x1809C5FA0]、1e-8(double)[0x1809C59B0]、
//     1e-8f[0x1809C61A0]、0.99999f/0.9999f 的双精度[0x1809C5CC0/CB8]；查表 exp 的 K1/K2/表由 0x180798430 在
//     运行时填：K1＝1024f/logf(2f)、K2＝logf(2f)·(1/1024f)、tbl[j]＝bits(powf(2f, j·(1/1024f)))&0x7FFFFF，
//     clamp ±88[0x180A68500/520]、0x1FC00、0x3FF、1.0（都是 ucrtbase 的 logf/powf，与本机同库）。
// vrsqrtps 用本机提取的硬件表逐位复刻（zfo_integrate_rsqrt_table.h）。
// ============================================================================
#if defined(_MSC_VER)
#pragma float_control(precise, on, push)
#pragma fp_contract(off)
#endif
#include "zfo/zfo_integrate_refine.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#include "zfo/zfo_integrate_rsqrt_table.h"

namespace zfo {

RefineTraceFn g_refineTrace = nullptr;
RefineSolveTraceFn g_refineSolveTrace = nullptr;
RefineSolveOutTraceFn g_refineSolveOutTrace = nullptr;
bool g_refineFallback = false;
RefineFlushTraceFn g_refineFlushTrace = nullptr;

namespace {

constexpr uint8_t kFlTowardCam = 0x01, kFlFixed = 0x10, kFlLocked = 0x40;
constexpr uint32_t kBitsDotMin = 0xBE31D14Eu;       // -0.17365f
constexpr uint32_t kBitsCoef = 0x45876564u;         // 4332.674f
constexpr uint32_t kBitsDmaxInit = 0xCCBEBC20u;     // -1e8f
constexpr double kWsumMin = 1e-8;                   // [0x1809C59B0]
constexpr float kWsumMinF = 1e-8f;                  // [0x1809C61A0]
constexpr double kQ1 = 0.99998998641967773;         // [0x1809C5CC0] ＝ (double)0.99999f
constexpr double kQ2 = 0.99989998340606689;         // [0x1809C5CB8] ＝ (double)0.9999f

/// 12 个方向 (dx,dy,dz)，顺序固定【0x1807B24A0】
const int kDirs[12][3] = {{0, -1, 0}, {0, 0, -1}, {0, 0, 1}, {0, 1, 0},   {-1, 1, 1},  {-1, 1, -1},
                          {-1, 0, 0}, {-1, -1, 1}, {1, -1, -1}, {1, -1, 1}, {1, 0, 0},   {1, 1, -1}};

inline float FromBits(uint32_t b) {
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}
inline uint32_t BitsOf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
inline float Neg(float f) { return FromBits(BitsOf(f) ^ 0x80000000u); }   // vxorps 符号位翻转

/// 欧氏 mod 8【0x1807B0120】：余数 0..7，商＝floor(v/8)（照原版公式；输入域 [−1, 8]）
inline int EuclidMod8(int v, int* q) {
    if (v < 0) {
        const int c = (v >> 31) & 7;
        const int t = v + c;
        *q = (t >> 3) - 1;
        return ((t & 7) - c) + 8;
    }
    if (v > 7) {
        *q = v >> 3;
        return v & 7;
    }
    *q = 0;
    return v;
}

/// 查表式向量 exp 的标量逐 lane 复刻【0x1807E8840】；常数由 0x180798430 的算法在本机构造
struct ExpTable {
    float k1, k2;
    uint32_t tbl[1024];
    ExpTable() {
        const float ln2 = std::logf(2.0f);
        k1 = 1024.0f / ln2;
        k2 = ln2 * (1.0f / 1024.0f);
        for (int j = 0; j < 1024; ++j) {
            const float p = std::powf(2.0f, static_cast<float>(j) * (1.0f / 1024.0f));
            tbl[j] = BitsOf(p) & 0x7FFFFFu;
        }
    }
};
const ExpTable& ExpTbl() {
    static const ExpTable t;
    return t;
}

/// 一次 exp(x)【0x1807E8840】：|x|>88 → 夹到 ±88；n＝rne(x·K1)；r＝x−n·K2；result＝(r＋1)·scale
inline float ExpAvx(float x) {
    if ((BitsOf(x) & 0x7FFFFFFFu) > 0x42B00000u) {       // vpcmpgtd(|x|, 88.0f 的位型)
        x = std::fmin(x, 88.0f);                           // vminps：NaN 取第二操作数
        x = std::fmax(x, -88.0f);                          // vmaxps：同上
    }
    const ExpTable& T = ExpTbl();
    const float t = x * T.k1;
    const int32_t n = static_cast<int32_t>(std::nearbyint(t));   // vcvtps2dq（当前舍入＝最近偶数）
    const uint32_t i = static_cast<uint32_t>(n) + 0x1FC00u;      // vpaddd
    const uint32_t scale = T.tbl[static_cast<uint32_t>(n) & 0x3FFu] | ((i >> 10) << 23);
    const float nf = static_cast<float>(n);
    const float r = x - nf * T.k2;
    return (r + 1.0f) * FromBits(scale);
}

/// VRSQRTPS 的软件复刻（本机硬件表）：结果只依赖 (指数, 尾数高 10 位)
inline float HwRsqrt(float x) {
    const uint32_t b = BitsOf(x);
    const uint32_t e = b >> 23;
    if (e == 255u) {                                       // inf／NaN：+inf→0，NaN→NaN
        if (b & 0x7FFFFFu) return std::numeric_limits<float>::quiet_NaN();
        if (b & 0x80000000u) return std::numeric_limits<float>::quiet_NaN();
        return 0.0f;
    }
    if (b & 0x80000000u) return std::numeric_limits<float>::quiet_NaN();   // 负数→NaN
    if (e == 0u) return std::numeric_limits<float>::infinity();            // 非规格数→+inf（本机实测）
    const uint32_t m = (b >> 13) & 0x3FFu;
    const uint32_t ex = 127u + 63u - ((e + 1u) >> 1);
    return FromBits((ex << 23) | (e & 1u ? zfo_rsqrt::kRsqrtMant1[m] : zfo_rsqrt::kRsqrtMant0[m]));
}

/// Quake 平方根倒数首猜【sar ecx,1; sub eax,ecx】
inline float QRsqrt(float s) {
    const uint32_t bits = BitsOf(s);
    const uint32_t half = (bits >> 1) | (bits & 0x80000000u);
    return FromBits(0x5F3759DFu - half);
}

struct VisitCtx {
    VoxelStore* store;       // layer2() 没有 const 版本，这里用非 const 指针（只读）
    const float* nref;      // 参考方向（＝e->view）
    float* sum;             // Σpos, Σn
    float* nb;              // 邻居数（不含自己）
    int* cnt;               // 邻域表长度（含自己）
    Rec* list;
    int32_t* listEntry;     // 诊断：每条记录来自哪个条目
    int32_t curEntry;       // 当前正在访问的邻居条目（主条目下标；第二层为 −2−l2 下标）
    int lx, ly, lz;
    int32_t base;
};

/// tryAdd【0x1807B0120】：dot＝(n.y·r.n.y＋n.x·r.n.x)＋n.z·r.n.z；> −0.17365 且 ≠ 0 才收
inline void TryAdd(const VisitCtx& c, const Rec& r) {
    const float dot = (c.nref[1] * r.n[1] + c.nref[0] * r.n[0]) + c.nref[2] * r.n[2];
    const float kDotMin = FromBits(kBitsDotMin);
    if (!(dot > kDotMin) || dot == 0.0f) return;
    Rec& dst = c.list[*c.cnt];
    if (c.listEntry) c.listEntry[*c.cnt] = c.curEntry;
    dst.pos[0] = r.pos[0];
    dst.pos[1] = r.pos[1];
    dst.pos[2] = r.pos[2];
    dst.n[0] = r.n[0];
    dst.n[1] = r.n[1];
    dst.n[2] = r.n[2];
    c.sum[0] = r.pos[0] + c.sum[0];
    c.sum[1] = r.pos[1] + c.sum[1];
    c.sum[2] = r.pos[2] + c.sum[2];
    c.sum[3] = r.n[0] + c.sum[3];
    c.sum[4] = r.n[1] + c.sum[4];
    c.sum[5] = r.n[2] + c.sum[5];
    *c.nb = *c.nb + 1.0f;
    *c.cnt = *c.cnt + 1;
}

/// 访问一个邻居体素【0x1807B0120】
void VisitNeighbor(VisitCtx& c, int dx, int dy, int dz) {
    int cx = 0, cy = 0, cz = 0;
    const int lx = EuclidMod8(c.lx + dx, &cx);
    const int ly = EuclidMod8(c.ly + dy, &cy);
    const int lz = EuclidMod8(c.lz + dz, &cz);
    int64_t linear;
    if (cx == 0 && cy == 0 && cz == 0) {
        linear = static_cast<int64_t>(c.base) + (ly + lz * 8) * 8 + lx;
    } else {
        linear = c.store->NeighborLinear(c.base, cx, cy, cz, lx, ly, lz);   // 块邻居表：邻块不存在 → −2
        if (linear < 0) return;
    }
    if (linear < 0) return;
    const int32_t hidx = c.store->At(linear);
    if (hidx < 0) return;
    const Entry& e = c.store->entries()[hidx];
    const std::vector<Rec>& recs = c.store->recs();
    const std::vector<Entry>& l2 = c.store->layer2();
    c.curEntry = hidx;
    if (e.cnt > 1) TryAdd(c, recs[size_t(e.idx4)]);
    if (e.next >= 0 && l2[size_t(e.next)].cnt > 1) { c.curEntry = -2 - e.next; TryAdd(c, recs[size_t(l2[size_t(e.next)].idx4)]); }
    if (e.f8 >= 0 && e.f8 < static_cast<int32_t>(l2.size())) {
        const Entry& s = l2[size_t(e.f8)];
        if (s.cnt > 2) { c.curEntry = -2 - e.f8; TryAdd(c, recs[size_t(s.idx4)]); }
    }
}

}  // namespace

void GatherNeighborhood(VoxelStore& store, const Entry& e, const RefineItem& it, Neighborhood& out) {
    const Rec& self = store.recs()[size_t(it.outIdx)];
    Rec& s0 = out.list[0];
    s0 = Rec();                                            // 第 7 个 dword 原版不拷；复刻件清零
    s0.pos[0] = self.pos[0];
    s0.pos[1] = self.pos[1];
    s0.pos[2] = self.pos[2];
    s0.n[0] = self.n[0];
    s0.n[1] = self.n[1];
    s0.n[2] = self.n[2];
    float sum[6] = {self.pos[0], self.pos[1], self.pos[2], self.n[0], self.n[1], self.n[2]};
    int cnt = 1;
    float nb = 0.0f;
    VisitCtx c{&store, e.u, sum, &nb, &cnt, out.list, out.listEntry, it.hashIdx, it.lx, it.ly, it.lz, it.base};
    out.listEntry[0] = it.hashIdx;
    for (int d = 0; d < 12; ++d) VisitNeighbor(c, kDirs[d][0], kDirs[d][1], kDirs[d][2]);
    out.nFound = cnt;
    out.nNb = nb;
    float mp[3] = {self.pos[0], self.pos[1], self.pos[2]};
    float mn[3] = {self.n[0], self.n[1], self.n[2]};
    if (cnt > 1) {
        const float inv = static_cast<float>(1.0 / static_cast<double>(nb));
        mp[0] = inv * sum[0];
        mp[1] = inv * sum[1];
        mp[2] = inv * sum[2];
        mn[0] = inv * sum[3];
        mn[1] = inv * sum[4];
        mn[2] = inv * sum[5];
        const float len2 = (mn[1] * mn[1] + mn[0] * mn[0]) + mn[2] * mn[2];
        if (static_cast<double>(len2) > 0.0) {
            const double rl = 1.0 / std::sqrt(static_cast<double>(len2));
            mn[0] = static_cast<float>(static_cast<double>(mn[0]) * rl);
            mn[1] = static_cast<float>(static_cast<double>(mn[1]) * rl);
            mn[2] = static_cast<float>(static_cast<double>(mn[2]) * rl);
        }
    }
    out.meanPos[0] = mp[0];
    out.meanPos[1] = mp[1];
    out.meanPos[2] = mp[2];
    out.meanN[0] = mn[0];
    out.meanN[1] = mn[1];
    out.meanN[2] = mn[2];
}

namespace {

/// 单项 d＝(ref.y·n.y＋ref.x·n.x)＋ref.z·n.z
inline float DotRef(const float ref[3], const Rec& r) { return (ref[1] * r.n[1] + ref[0] * r.n[0]) + ref[2] * r.n[2]; }

/// 标量版细化求解【0x1807E6B80】（批 1：只看 list[0..nFound)、mean[0].n）
void RefineSolveScalar(const Rec* list, int nFound, const Rec& mean, float out[3]) {
    const float rx = mean.n[0], ry = mean.n[1], rz = mean.n[2];
    const float coef = FromBits(kBitsCoef);
    float dmax = FromBits(kBitsDmaxInit);
    float wsum = 0.0f, ax = 0.0f, ay = 0.0f, az = 0.0f;   // ax＝Σw·n.x, ay＝Σw·n.y, az＝Σw·n.z
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1) {
            if (!(wsum < kWsumMin)) break;                 // 回退判据（双精度比较 [0x1809C59B0]）
            wsum = 0.0f;
            ax = ay = az = 0.0f;
        }
        for (int j = 0; j < nFound; ++j) {
            const Rec& r = list[j];
            const float d = (ry * r.n[1] + rx * r.n[0]) + rz * r.n[2];
            if (pass == 0 && dmax < d) dmax = d;
            const float t = 1.0f - d;
            const float w = std::expf(-(t * t) * (pass == 0 ? coef : dmax));
            wsum = wsum + w;
            ay = ay + w * r.n[1];
            az = az + w * r.n[2];
            ax = ax + w * r.n[0];
        }
    }
    const float inv = static_cast<float>(1.0 / static_cast<double>(wsum));
    const float nx = ax * inv, ny = ay * inv, nz = az * inv;
    float L = (ny * ny + nx * nx) + nz * nz;
    if (!(0.0f < L)) L = 1.0f;
    float r = QRsqrt(L);
    r = (1.5f - (L * 0.5f) * r * r) * r;
    const float k = r * 0.5f;
    r = (k + r) - ((k * r) * r) * L;
    out[0] = r * nx;
    out[1] = r * ny;
    out[2] = r * nz;
}

}  // namespace

void RefineSolve(int mode, const Rec* list, const int32_t* nFound, const int32_t* listStart, const Rec* mean, int n, float out[kRefineCap][3]) {
    if (mode == 0) {
        // 标量版：批 1，listStart 恒为 0
        for (int k = 0; k < n; ++k) RefineSolveScalar(list + listStart[k], nFound[k], mean[k], out[k]);
        return;
    }
    // AVX 批 8：8 个 lane 全算（含 k≥n 的残留 lane——它们的 nFound/listStart/mean 是上一批留下的）
    const float coef = FromBits(kBitsCoef);
    const float dmaxInit = FromBits(kBitsDmaxInit);
    int maxN = 0;
    for (int k = 0; k < kRefineCap; ++k) maxN = std::max(maxN, nFound[k]);
    float dmax[kRefineCap], wsum[kRefineCap], ax[kRefineCap], ay[kRefineCap], az[kRefineCap];
    for (int k = 0; k < kRefineCap; ++k) { dmax[k] = dmaxInit; wsum[k] = 0.0f; ax[k] = ay[k] = az[k] = 0.0f; }
    bool needAny = false;
    for (int pass = 0; pass < 2; ++pass) {
        for (int j = 0; j < maxN; ++j) {
            const float jf = static_cast<float>(j);
            for (int k = 0; k < kRefineCap; ++k) {
                const bool active = jf < static_cast<float>(nFound[k]);
                const Rec& r = list[listStart[k] + j];
                float d = DotRef(mean[k].n, r);
                if (pass == 0 && !active) d = dmaxInit;              // vblendvps：未激活 lane 的 d 置 −1e8
                if (pass == 0 && d > dmax[k]) dmax[k] = d;           // vcmpgtps
                const float t = 1.0f - d;
                const float w0 = (pass == 0) ? ExpAvx((t * t) * -1.0f * coef) : ExpAvx((t * t) * -1.0f * dmax[k]);
                const float w = active ? w0 : FromBits(BitsOf(w0) & 0x0u);   // vandps 掩码：未激活 → +0
                wsum[k] = wsum[k] + w;
                ay[k] = ay[k] + w * r.n[1];
                az[k] = az[k] + w * r.n[2];
                ax[k] = ax[k] + w * r.n[0];
            }
        }
        if (pass == 0) {
            // 整批回退判据：任一 lane (wsum<1e-8f)∧(nFound≥1) → 全部 lane 重置并重跑（系数换成各自的 dmax）
            for (int k = 0; k < kRefineCap; ++k) {
                const bool need = (wsum[k] < kWsumMinF) && (static_cast<float>(nFound[k]) >= 1.0f);
                if (need) needAny = true;
            }
            if (!needAny) break;
            for (int k = 0; k < kRefineCap; ++k) { wsum[k] = 0.0f; ax[k] = ay[k] = az[k] = 0.0f; }
        }
    }
    g_refineFallback = needAny;
    for (int k = 0; k < kRefineCap; ++k) {
        const float inv = 1.0f / wsum[k];                              // vdivps（单精度）
        const float nx = ax[k] * inv, ny = ay[k] * inv, nz = az[k] * inv;
        const float L0 = (ny * ny + nx * nx) + nz * nz;
        const float L = (L0 > 0.0f) ? L0 : 1.0f;                      // vcmpgtps/vblendvps（NaN → 1）
        const float r0 = HwRsqrt(L);
        const float kq = r0 * 0.5f;
        const float r = (kq + r0) - (((kq * r0) * r0) * L);           // 一步牛顿
        out[k][0] = r * nx;
        out[k][1] = r * ny;
        out[k][2] = r * nz;
    }
}

int RefineBatch(VoxelStore& store, RefineCtx& ctx, const Rec* list, const RefineBatchRec* batch, int n, float g, int mode, int thread, int stage) {
    if (n <= 0) return 0;
    // 0x1807E8110：批记录拆进 N 的并行数组（只重写 k<n 的 lane；k≥n 保留上一批的残留值）
    for (int k = 0; k < n; ++k) {
        Rec& m = ctx.mean[k];
        m.pos[0] = batch[k].meanPos[0];
        m.pos[1] = batch[k].meanPos[1];
        m.pos[2] = batch[k].meanPos[2];
        m.n[0] = batch[k].meanN[0];
        m.n[1] = batch[k].meanN[1];
        m.n[2] = batch[k].meanN[2];
        m.valid = 1;
        ctx.nFound[k] = batch[k].nFound;
        ctx.listStart[k] = batch[k].listStart;
    }
    float out[kRefineCap][3];
    RefineSolve(mode, list, ctx.nFound, ctx.listStart, ctx.mean, n, out);
    if (g_refineSolveTrace) g_refineSolveTrace(thread, stage, g_refineFallback, ctx.nFound, ctx.listStart, n);
    if (g_refineSolveOutTrace) g_refineSolveOutTrace(thread, stage, n, ctx.nFound, ctx.listStart, out);
    int done = 0;
    std::vector<Entry>& ents = store.entries();
    std::vector<Entry>& l2 = store.layer2();
    std::vector<Rec>& recs = store.recs();
    for (int k = 0; k < n; ++k) {
        const RefineBatchRec& b = batch[k];
        const RefineItem& it = b.it;
        Entry* main = &ents[size_t(it.hashIdx)];
        Entry* e = main;
        Entry* s = nullptr;
        if (it.vis0) {
            if (main->next < 0) continue;
            e = &l2[size_t(main->next)];
        } else if (it.usedStore) {
            if (main->f8 >= 0) {
                if (main->f8 >= static_cast<int32_t>(l2.size())) continue;
                s = &l2[size_t(main->f8)];
                e = s;
            }
        }
        Rec& r = recs[size_t(it.outIdx)];
        float nrm[3] = {out[k][0], out[k][1], out[k][2]};
        const double inv = 1.0 / static_cast<double>(e->sumW);
        const float mx = static_cast<float>(static_cast<double>(e->Sa[0]) * inv);
        const float my = static_cast<float>(static_cast<double>(e->Sa[1]) * inv);
        const float mz = static_cast<float>(static_cast<double>(e->Sa[2]) * inv);
        const float d = (nrm[1] * my + nrm[0] * mx) + nrm[2] * mz;
        const float px = static_cast<float>(static_cast<double>(nrm[0]) * static_cast<double>(d));
        const float py = static_cast<float>(static_cast<double>(nrm[1]) * static_cast<double>(d));
        const float pz = static_cast<float>(static_cast<double>(nrm[2]) * static_cast<double>(d));
        r.pos[0] = static_cast<float>(it.x) * g + px;
        r.pos[1] = static_cast<float>(it.y) * g + py;
        r.pos[2] = static_cast<float>(it.z) * g + pz;
        const bool flip = 0.0 > d;
        if (flip) {
            nrm[0] = Neg(nrm[0]);
            nrm[1] = Neg(nrm[1]);
            nrm[2] = Neg(nrm[2]);
        }
        const float f = (nrm[1] * e->u[1] + nrm[0] * e->u[0]) + nrm[2] * e->u[2];
        const bool face = !(f < 0.0f);                    // vcomiss xmm13(0),xmm0(f); setbe：0<=f（NaN 亦真）
        if (!face) {
            nrm[0] = Neg(nrm[0]);
            nrm[1] = Neg(nrm[1]);
            nrm[2] = Neg(nrm[2]);
        }
        if (face) e->flags |= kFlTowardCam;
        else e->flags &= static_cast<uint8_t>(~kFlTowardCam);
        r.n[0] = nrm[0];
        r.n[1] = nrm[1];
        r.n[2] = nrm[2];
        if (b.nFound > 6 && e->cnt > 5) e->flags |= kFlFixed;
        if (it.usedStore && s && b.nFound < 4) r.valid = 0;
        const double q = static_cast<double>((r.n[1] * nrm[1] + r.n[0] * nrm[0]) + r.n[2] * nrm[2]);
        if ((q > kQ1 && e->cnt > 10) || (e->cnt > 15 && q > kQ2)) e->flags |= kFlLocked;
        ++done;
    }
    return done;
}

}  // namespace zfo

#if defined(_MSC_VER)
#pragma float_control(pop)
#endif
