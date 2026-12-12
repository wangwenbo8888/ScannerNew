// zfo_reconstruct_mesh.cpp — 【261130 原版复刻引擎 ZFO】生成网格、梯度投影、重排、法线、导出
// 依据：docs/plans/orig-port/04-reconstruct.md §4.16～§4.19、§5.3；伪码 pf_audit\pseudo_all（1807e3670 / 1807e4020 /
//       1807a2d00 / 18079e370 / 18079e720 / 18083b570 / 1807e4b50 / 1807e2eb0 / 1807e31d0 / 1807e3520）；反汇编
//       zfo_re\04\cache\d_1807E3670_1807E4020.txt。MC 两张表逐字节取自原版（zg/fusion/src/vf_mc_tables.h）。
#include <algorithm>
#include <array>
#include <cmath>
#include <unordered_map>
#include <utility>

#include "../../fusion/src/vf_mc_tables.h"
#include "zfo/zfo_reconstruct_detail.h"
#include "zfo/zfo_reconstruct.h"

namespace zfo {
namespace recon {

constexpr float kUnwritten = 10000001.0f;     // 顶点槽「未写」标记 0x4B189681

void RegularizeBranch(const float P[3], const float Pn[3], float val, float valn, float out[3], int* br) {
    // 四个分支的次序（反汇编）：|val|<1e-5 → P；否则 |valn|<1e-5 → Pn；否则 |val−valn|<1e-5 → P；否则插值
    if (!(1e-05f <= std::fabs(0.0f - val))) {
        out[0] = P[0]; out[1] = P[1]; out[2] = P[2]; *br = 0;
    } else if (!(1e-05f <= std::fabs(0.0f - valn))) {
        out[0] = Pn[0]; out[1] = Pn[1]; out[2] = Pn[2]; *br = 1;
    } else if (!(1e-05f <= std::fabs(val - valn))) {
        out[0] = P[0]; out[1] = P[1]; out[2] = P[2]; *br = 2;
    } else {
        const float t = (0.0f - val) / (valn - val);
        out[0] = (Pn[0] - P[0]) * t + P[0];
        out[1] = (Pn[1] - P[1]) * t + P[1];
        out[2] = (Pn[2] - P[2]) * t + P[2];
        *br = 3;
    }
}

namespace {

struct Vtx {
    int64_t key = 0;
    float pos[3] = {kUnwritten, kUnwritten, kUnwritten};
};

struct Builder {
    float h = 0.25f;
    std::vector<Vtx> verts;                                   // 按首次出现顺序
    std::unordered_map<int64_t, uint32_t> slotOf;             // 顶点键 → verts 下标
    std::vector<std::array<int64_t, 3>> tris;                 // 以顶点键表示的三角形（已按原版反序存放）
    uint32_t Slot(int64_t key) {
        auto it = slotOf.find(key);
        if (it != slotOf.end()) return it->second;
        const uint32_t id = static_cast<uint32_t>(verts.size());
        verts.push_back(Vtx{key, {kUnwritten, kUnwritten, kUnwritten}});
        slotOf.emplace(key, id);
        return id;
    }
};

}  // namespace

/// 0x1807A2D00：按键查找角记录。门 n̄·n̄0 > −0.5；有第二表面且 (dot<dot' ∧ dot<0) ∨ dist'<dist 时取 alt，顶点键取 −key
bool LookupCorner(int kx, int ky, int kz, float h, const float* n0, const float* S0, const std::unordered_map<uint64_t, CubeRec>& Q,
                  CornerRec& out, int64_t& outKey) {
    const uint64_t key = MakeKey(kx, ky, kz);
    const auto it = Q.find(key);
    if (it == Q.end()) return false;
    const CubeRec& cr = it->second;
    outKey = static_cast<int64_t>(key);
    float nbar[3];
    UnitMeanNormal(cr.main.V2.v, cr.main.w, nbar);
    const double dot = static_cast<double>(nbar[1] * n0[1] + nbar[0] * n0[0] + nbar[2] * n0[2]);
    const float inv = 1.0f / cr.main.w;
    float S[3];
    S[0] = h * static_cast<float>(kx) + cr.main.V1[0] * inv;
    S[2] = static_cast<float>(kz) * h + cr.main.V1[2] * inv;
    S[1] = static_cast<float>(ky) * h + cr.main.V1[1] * inv;
    const double dist = DistAlong(S0, S, n0);
    bool ok = (-0.5 < dot);
    if (ok) out = cr.main;
    if (cr.hasAlt) {
        float nbar2[3];
        UnitMeanNormal(cr.alt.V2.v, cr.alt.w, nbar2);
        const double dot2 = static_cast<double>(nbar2[1] * n0[1] + nbar2[0] * n0[0] + nbar2[2] * n0[2]);
        const double invA = 1.0 / static_cast<double>(cr.alt.w);
        float S2[3];
        S2[0] = h * static_cast<float>(kx) + static_cast<float>(static_cast<double>(cr.alt.V1[0]) * invA);
        S2[2] = static_cast<float>(kz) * h + static_cast<float>(static_cast<double>(cr.alt.V1[2]) * invA);
        S2[1] = static_cast<float>(ky) * h + static_cast<float>(static_cast<double>(cr.alt.V1[1]) * invA);
        const double dist2 = DistAlong(S0, S2, n0);
        if (-0.5 < dot2 && ((dot < dot2 && dot < 0.0) || dist2 < dist)) {
            out = cr.alt;
            ok = true;
            outKey = -static_cast<int64_t>(key);
        }
    }
    return ok;
}

/// 0x18079E370：棱插值。t＝fA/(fA−fB)，f＝(V1/w)·unit(V2/w)；锚点键＝|V1/w| 小的一端
void EdgeVertex(int64_t keyA, int64_t keyB, const CornerRec& A, const CornerRec& B, float h, float* pos, int64_t& outKey) {
    int ka[3], kb[3];
    DecodeKeyAbs(keyA, ka);
    DecodeKeyAbs(keyB, kb);
    const float pA[3] = {static_cast<float>(ka[0]) * h, static_cast<float>(ka[1]) * h, static_cast<float>(ka[2]) * h};
    const float pB[3] = {static_cast<float>(kb[0]) * h, static_cast<float>(kb[1]) * h, static_cast<float>(kb[2]) * h};
    const float invA = 1.0f / A.w, invB = 1.0f / B.w;
    const float mA[3] = {A.V1[0] * invA, A.V1[1] * invA, A.V1[2] * invA};
    const float mB[3] = {B.V1[0] * invB, B.V1[1] * invB, B.V1[2] * invB};
    float uA[3], uB[3];
    UnitMeanNormal(A.V2.v, A.w, uA);
    UnitMeanNormal(B.V2.v, B.w, uB);
    const float fA = mA[1] * uA[1] + mA[0] * uA[0] + mA[2] * uA[2];
    const float fB = mB[1] * uB[1] + mB[0] * uB[0] + mB[2] * uB[2];
    const float t = fA / (fA - fB);
    const float s = 1.0f - t;
    pos[0] = s * pA[0] + t * pB[0];
    pos[1] = s * pA[1] + t * pB[1];
    pos[2] = s * pA[2] + t * pB[2];
    const float nA = mA[1] * mA[1] + mA[0] * mA[0] + mA[2] * mA[2];
    const float nB = mB[1] * mB[1] + mB[0] * mB[0] + mB[2] * mB[2];
    outKey = (nB <= nA) ? keyB : keyA;
}

/// 顶点槽的混合（0x1807E3670 的临界区）：槽未写（三个分量都是 10000001）→ 直接写；否则 pos←(pos＋新)·0.5
void BlendVertex(float* pos, const float* p) {
    if (pos[0] == kUnwritten && pos[1] == kUnwritten && pos[2] == kUnwritten) {
        pos[0] = p[0]; pos[1] = p[1]; pos[2] = p[2];
    } else {
        pos[0] = (pos[0] + p[0]) * 0.5f;
        pos[1] = (pos[1] + p[1]) * 0.5f;
        pos[2] = (pos[2] + p[2]) * 0.5f;
    }
}

/// 三角形的退化过滤：三个顶点键两两不同，且三对顶点的 L1 距离（double）都 ≥ 1e-6
bool TriangleNonDegenerate(const int64_t* vk, const float (*p)[3]) {
    if (!(vk[0] != vk[1] && vk[0] != vk[2] && vk[1] != vk[2])) return false;
    auto l1 = [&](int a, int b) {
        return (std::fabs(static_cast<double>(p[a][1] - p[b][1])) + std::fabs(static_cast<double>(p[a][0] - p[b][0]))) +
               std::fabs(static_cast<double>(p[a][2] - p[b][2]));
    };
    return (1e-6 <= l1(0, 1)) && (1e-6 <= l1(0, 2)) && (1e-6 <= l1(1, 2));
}

namespace {

/// Bourke 棱 → 两端角（0x18079E720 的 switch）
constexpr int kEdgeCorners[12][2] = {{0, 1}, {1, 2}, {2, 3}, {3, 0}, {4, 5}, {5, 6}, {6, 7}, {7, 4}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};

/// 0x1807E3670 / 0x1807E4020：以 key0 为角 0（记录 rec0）的 MC 一遍
void McPass(Builder& M, const std::unordered_map<uint64_t, CubeRec>& Q, int64_t key0, const CornerRec& rec0) {
    float n0[3];
    UnitMeanNormal(rec0.V2.v, rec0.w, n0);
    int k[3];
    DecodeKeyAbs(key0, k);
    const float h = M.h;
    const float inv0 = 1.0f / rec0.w;
    const float S0[3] = {h * static_cast<float>(k[0]) + rec0.V1[0] * inv0, static_cast<float>(k[1]) * h + rec0.V1[1] * inv0,
                         static_cast<float>(k[2]) * h + rec0.V1[2] * inv0};
    const int kx = k[0], ky = k[1], kz = k[2];
    int cubeIndex = (rec0.flag == 0) ? 1 : 0;
    // 角序（04 §5.3）：Bourke 的 x↔y 互换；c0=(0,0,0),c1=(0,1,0),c2=(1,1,0),c3=(1,0,0),c4=(0,0,1),c5=(0,1,1),c6=(1,1,1),c7=(1,0,1)
    static const int dc[7][3] = {{0, 2, 0}, {2, 2, 0}, {2, 0, 0}, {0, 0, 2}, {0, 2, 2}, {2, 2, 2}, {2, 0, 2}};
    CornerRec rec[8];
    int64_t keys[8];
    rec[0] = rec0;
    keys[0] = key0;
    for (int c = 1; c < 8; ++c) {
        if (!LookupCorner(kx + dc[c - 1][0], ky + dc[c - 1][1], kz + dc[c - 1][2], h, n0, S0, Q, rec[c], keys[c])) return;
        if (rec[c].flag == 0) cubeIndex |= 1 << c;
    }
    if (kEdgeTable[cubeIndex] == 0 || kEdgeTable[cubeIndex] == 0xFF || kTriTable[cubeIndex][0] == 0xFF) return;
    const int* tt = kTriTable[cubeIndex];
    for (int t = 0; tt[t] != 0xFF; t += 3) {
        float p[3][3];
        int64_t vk[3];
        for (int j = 0; j < 3; ++j) {
            const int e = tt[t + j];
            const int ca = kEdgeCorners[e][0], cb = kEdgeCorners[e][1];
            EdgeVertex(keys[ca], keys[cb], rec[ca], rec[cb], h, p[j], vk[j]);
        }
        if (!TriangleNonDegenerate(vk, p)) continue;
        for (int j = 0; j < 3; ++j) BlendVertex(M.verts[M.Slot(vk[j])].pos, p[j]);
        M.tris.push_back({vk[2], vk[1], vk[0]});               // 原版按 (v2, v1, v0) 存
    }
}

/// 0x1807E4B50：沿三轴 ±2 的轴向差分
void Gradient(const Builder& M, const std::unordered_map<uint64_t, CubeRec>& Q, const int* k, const float* P, const float* n0, const float* val, float* grad) {
    const float h = M.h;
    for (int a = 0; a < 3; ++a) {
        int km[3], kp[3];
        for (int i = 0; i < 3; ++i) { km[i] = k[i]; kp[i] = k[i]; }
        km[a] -= 2; kp[a] += 2;
        CornerRec rm, rp;
        int64_t keym, keyp;
        float dM = 0.0f, dP = 0.0f, wM = 0.0f, wP = 0.0f;
        const bool okM = LookupCorner(km[0], km[1], km[2], h, n0, P, Q, rm, keym);
        if (okM) {
            float nm[3];
            UnitMeanNormal(rm.V2.v, rm.w, nm);
            wM = rm.w;
            dM = static_cast<float>((nm[1] * rm.V1[1] + nm[0] * rm.V1[0] + nm[2] * rm.V1[2]) / rm.w - *val);
        }
        const bool okP = LookupCorner(kp[0], kp[1], kp[2], h, n0, P, Q, rp, keyp);
        if (okP) {
            float np_[3];
            UnitMeanNormal(rp.V2.v, rp.w, np_);
            wP = rp.w;
            dP = static_cast<float>(*val - (np_[1] * rp.V1[1] + np_[0] * rp.V1[0] + np_[2] * rp.V1[2]) / rp.w);
        }
        if (!okM) {
            if (okP) grad[a] = dP;
        } else {
            bool set = false;
            if (okP) {
                if (-1e-06f < dP * dM || std::fabs(n0[a]) < 0.57f) {
                    grad[a] = (wP * dP + wM * dM) / (wP + wM);
                    set = true;
                } else if (n0[a] * dM <= n0[a] * dP) {
                    grad[a] = dP;
                    set = true;
                }
            }
            if (!set) grad[a] = dM;
        }
    }
}

/// 0x1807E4A30 → 0x18083B570：梯度投影（flag＝真时；EXE 传 true）
void RegularizeMesh(Builder& M, const std::unordered_map<uint64_t, CubeRec>& Q, ReconstructStats* st) {
    if (M.verts.empty()) return;
    const float h = M.h;
    const size_t nv = M.verts.size();
    for (size_t i = 0; i < nv; ++i) {
        const int64_t key = M.verts[i].key;
        const int64_t absKey = key < 0 ? -key : key;
        const auto it = Q.find(static_cast<uint64_t>(absKey));
        if (it == Q.end()) continue;
        const CubeRec& cr = it->second;
        float n0[3] = {0.0f, 0.0f, 0.0f};
        float val = 0.0f;
        if (key < 1) {
            if (cr.hasAlt) {
                UnitMeanNormal(cr.alt.V2.v, cr.alt.w, n0);
                val = (n0[0] * cr.alt.V1[0] + n0[1] * cr.alt.V1[1] + n0[2] * cr.alt.V1[2]) / cr.alt.w;
            }
        } else {
            UnitMeanNormal(cr.main.V2.v, cr.main.w, n0);
            val = (n0[0] * cr.main.V1[0] + n0[1] * cr.main.V1[1] + n0[2] * cr.main.V1[2]) / cr.main.w;
        }
        int k[3];
        DecodeKeyAbs(absKey, k);
        const float P[3] = {static_cast<float>(k[0]) * h, static_cast<float>(k[1]) * h, static_cast<float>(k[2]) * h};
        float grad[3] = {0.0f, 0.0f, 0.0f};
        Gradient(M, Q, k, P, n0, &val, grad);
        // 主轴＝|grad| 最大者（并列取后者：z 优先于 y 优先于 x）；code＝±轴号（grad > 0 为正）
        int axis, code;
        const float ax = std::fabs(grad[0]), ay = std::fabs(grad[1]), az = std::fabs(grad[2]);
        if (ax <= ay || ax <= az) {
            if (ay <= az) { axis = 2; code = (0.0f < grad[2]) ? 3 : -3; }
            else { axis = 1; code = (0.0f < grad[1]) ? 2 : -2; }
        } else {
            axis = 0;
            code = (0.0f < grad[0]) ? 1 : -1;
        }
        int step;
        if (val <= 0.0f) step = (code > 0) ? -2 : 2;
        else step = (code > 0) ? 2 : -2;
        if (st) ++st->regAttempts;
        int kn[3] = {k[0], k[1], k[2]};
        kn[axis] += step;
        CornerRec rn;
        int64_t keyn;
        if (!LookupCorner(kn[0], kn[1], kn[2], h, n0, P, Q, rn, keyn)) { if (st) ++st->regLookupFail; continue; }
        const float Pn[3] = {static_cast<float>(kn[0]) * h, static_cast<float>(kn[1]) * h, static_cast<float>(kn[2]) * h};
        float nn[3];
        UnitMeanNormal(rn.V2.v, rn.w, nn);
        const float valn = (nn[0] * rn.V1[0] + nn[1] * rn.V1[1] + nn[2] * rn.V1[2]) / rn.w;
        if (!(val * valn < 1e-06f)) { if (st) ++st->regValProdFail; continue; }
        // 四个分支的次序（反汇编）：|val|<1e-5 → P；否则 |valn|<1e-5 → Pn；否则 |val−valn|<1e-5 → P；否则插值
        float out[3];
        int br;
        RegularizeBranch(P, Pn, val, valn, out, &br);
        if (st) { if (br == 1) ++st->regBrPn; else if (br == 3) ++st->regBrInterp; else ++st->regBrP; }
        M.verts[i].pos[0] = out[0]; M.verts[i].pos[1] = out[1]; M.verts[i].pos[2] = out[2];
    }
}

}  // namespace

/// 0x1807E31D0 的累加部分（【261201 R2】从步 24 抽出，R2 平滑也要先算一次顶点法线；算术与次序不变）：
/// 每个三角形的面法向 n＝e2×e1（e1＝b−a，e2＝c−a，float）按三角形序累加到三个顶点（面积加权）
void AccumulateFaceNormals(const std::vector<float>& v, const std::vector<uint32_t>& tri, std::vector<float>& N) {
    const size_t nv = v.size() / 3;
    N.assign(nv * 3, 0.0f);
    const auto V = [&](uint32_t idx, int c) { return v[3 * size_t(idx) + size_t(c)]; };
    for (size_t i = 0; i < tri.size() / 3; ++i) {
        const uint32_t a = tri[3 * i], b = tri[3 * i + 1], c = tri[3 * i + 2];
        const float e1[3] = {V(b, 0) - V(a, 0), V(b, 1) - V(a, 1), V(b, 2) - V(a, 2)};
        const float e2[3] = {V(c, 0) - V(a, 0), V(c, 1) - V(a, 1), V(c, 2) - V(a, 2)};
        const float n[3] = {e2[2] * e1[1] - e2[1] * e1[2], e2[0] * e1[2] - e2[2] * e1[0], e2[1] * e1[0] - e2[0] * e1[1]};
        for (const uint32_t id : {a, b, c})
            for (int t = 0; t < 3; ++t) N[3 * size_t(id) + size_t(t)] += n[t];
    }
}

/// 步 22～25：生成网格（含梯度投影）→ 重排 → 【R2：smoothIters>0 时顶点保形平滑】→ 法线 → 导出
void BuildMesh(const std::unordered_map<uint64_t, CubeRec>& Q, float g, bool regularize, MeshOut& out, ReconstructStats* stats,
               const ReconstructTuning& T) {
    Builder M;
    M.h = g * 0.5f;
    for (const auto& kv : Q) {
        const CubeRec& cr = kv.second;
        // 0x1807E2C60 → 0x18083B420：表里每个键都跑一遍主记录（不按 flag 筛；全 1/全 0 的立方查表为空自然无三角形），
        // 有第二表面记录指针时再跑一遍 −key 的 alt 记录（0x1807E4020）
        const int64_t key = static_cast<int64_t>(kv.first);
        McPass(M, Q, key, cr.main);
        if (cr.hasAlt) McPass(M, Q, -key, cr.alt);
    }
    if (stats) { stats->mcPassCubes = static_cast<int>(Q.size()); stats->trisRaw = static_cast<int>(M.tris.size()); }
    if (regularize) RegularizeMesh(M, Q, stats);
    // 步 23：重排（顶点编号＝首次出现顺序）
    const size_t nv = M.verts.size();
    out.v.resize(nv * 3);
    for (size_t i = 0; i < nv; ++i) {
        out.v[3 * i] = M.verts[i].pos[0];
        out.v[3 * i + 1] = M.verts[i].pos[1];
        out.v[3 * i + 2] = M.verts[i].pos[2];
    }
    out.tri.resize(M.tris.size() * 3);
    for (size_t i = 0; i < M.tris.size(); ++i)
        for (int j = 0; j < 3; ++j) out.tri[3 * i + j] = M.slotOf.at(M.tris[i][size_t(j)]);
    // 步 23.5：【261201 R2 新增】MC 之后、法线之前的顶点保形平滑（Taubin）。默认 smoothIters=0 不进（逐位不变）
    if (T.smoothIters > 0 && nv > 0) TaubinSmoothMesh(T, out.v, out.tri);
    // 步 24：法线 0x1807E31D0
    std::vector<float> N;
    AccumulateFaceNormals(out.v, out.tri, N);
    out.nrm.resize(nv * 3);
    for (size_t i = 0; i < nv; ++i) {
        const float len = std::sqrt(N[3 * i + 2] * N[3 * i + 2] + N[3 * i] * N[3 * i] + N[3 * i + 1] * N[3 * i + 1]);
        if (1e-06 <= static_cast<double>(len)) {
            out.nrm[3 * i] = N[3 * i] / len;
            out.nrm[3 * i + 1] = N[3 * i + 1] / len;
            out.nrm[3 * i + 2] = N[3 * i + 2] / len;
        } else {
            out.nrm[3 * i] = 0.0f; out.nrm[3 * i + 1] = 0.0f; out.nrm[3 * i + 2] = 1.0f;
        }
    }
}

// 【261201 R2 新增】顶点保形平滑（Taubin；R2_spec §4、R1-B §2(ii)）。原版没有这一步；默认 smoothIters=0 不进。
//   · 邻接：由三角形表的无向边（去重、排序）建 CSR——每个顶点的邻居集合按顶点号升序（排序后的边 (x,y) 依次追加：x<y 的边
//     (x,i) 先于 (i,y) 进 i 的表，各自升序）；
//   · 顶点法线：AccumulateFaceNormals（面积加权面法向累加）先算一次、迭代中不更新；|N|<1e-6 → (0,0,1)（与步 24 的输出法线同口径）；
//   · 每轮两步（Taubin）κ＝λ、μ：对每个顶点 p ← p ＋ κ·(mean_q − p)，mean_q＝邻居位置的平均（double 累加、邻居按 CSR 次序）；
//     smoothAlongNormal 时位移只沿法线：Δ ← n·((mean_q − p)·n)。没有邻居的顶点不动；
//   · Jacobi 双缓冲（全部读 p、写 q，再交换）；位置在 double 里迭代，结束后一次舍入回 float → 逐位可复现、与线程数无关。
void TaubinSmoothMesh(const ReconstructTuning& T, std::vector<float>& v, const std::vector<uint32_t>& tri) {
    const int iters = T.smoothIters;
    if (iters <= 0) return;
    const size_t nv = v.size() / 3, nt = tri.size() / 3;
    if (nv == 0) return;
    // 邻接 CSR
    std::vector<std::pair<uint32_t, uint32_t>> edges;
    edges.reserve(3 * nt);
    auto addEdge = [&](uint32_t x, uint32_t y) {
        if (x == y) return;
        if (y < x) std::swap(x, y);
        edges.emplace_back(x, y);
    };
    for (size_t i = 0; i < nt; ++i) {
        const uint32_t a = tri[3 * i], b = tri[3 * i + 1], c = tri[3 * i + 2];
        addEdge(a, b); addEdge(b, c); addEdge(c, a);
    }
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
    std::vector<uint32_t> off(size_t(nv) + 1, 0);
    for (const auto& e : edges) { ++off[size_t(e.first) + 1]; ++off[size_t(e.second) + 1]; }
    for (size_t i = 0; i < nv; ++i) off[i + 1] += off[i];
    std::vector<uint32_t> nbr(edges.size() * 2);
    std::vector<uint32_t> cur(off.begin(), off.begin() + nv);
    for (const auto& e : edges) { nbr[cur[size_t(e.first)]++] = e.second; nbr[cur[size_t(e.second)]++] = e.first; }
    // 顶点法线（先算一次、迭代中不更新）
    std::vector<float> N;
    AccumulateFaceNormals(v, tri, N);
    std::vector<double> nrm(size_t(3) * nv);
    for (size_t i = 0; i < nv; ++i) {
        const float len = std::sqrt(N[3 * i + 2] * N[3 * i + 2] + N[3 * i] * N[3 * i] + N[3 * i + 1] * N[3 * i + 1]);
        if (1e-06 <= static_cast<double>(len)) {
            nrm[3 * i] = static_cast<double>(N[3 * i] / len);
            nrm[3 * i + 1] = static_cast<double>(N[3 * i + 1] / len);
            nrm[3 * i + 2] = static_cast<double>(N[3 * i + 2] / len);
        } else {
            nrm[3 * i] = 0.0; nrm[3 * i + 1] = 0.0; nrm[3 * i + 2] = 1.0;
        }
    }
    // 状态（double）与迭代
    std::vector<double> p(size_t(3) * nv), q(size_t(3) * nv);
    for (size_t i = 0; i < size_t(3) * nv; ++i) p[i] = static_cast<double>(v[i]);
    const double lam = static_cast<double>(T.smoothLambda), mu = static_cast<double>(T.smoothMu);
    for (int it = 0; it < iters; ++it) {
        for (int half = 0; half < 2; ++half) {
            const double kappa = (half == 0) ? lam : mu;
            for (size_t i = 0; i < nv; ++i) {
                const size_t i3 = size_t(3) * i;
                const uint32_t b0 = off[i], b1 = off[i + 1];
                if (b0 == b1) { q[i3] = p[i3]; q[i3 + 1] = p[i3 + 1]; q[i3 + 2] = p[i3 + 2]; continue; }
                double sx = 0.0, sy = 0.0, sz = 0.0;
                for (uint32_t k = b0; k < b1; ++k) {
                    const size_t j3 = size_t(3) * nbr[k];
                    sx += p[j3]; sy += p[j3 + 1]; sz += p[j3 + 2];
                }
                const double deg = static_cast<double>(b1 - b0);
                double dx = sx / deg - p[i3], dy = sy / deg - p[i3 + 1], dz = sz / deg - p[i3 + 2];
                if (T.smoothAlongNormal) {
                    const double s = dx * nrm[i3] + dy * nrm[i3 + 1] + dz * nrm[i3 + 2];
                    dx = s * nrm[i3]; dy = s * nrm[i3 + 1]; dz = s * nrm[i3 + 2];
                }
                q[i3] = p[i3] + kappa * dx;
                q[i3 + 1] = p[i3 + 1] + kappa * dy;
                q[i3 + 2] = p[i3 + 2] + kappa * dz;
            }
            p.swap(q);
        }
    }
    for (size_t i = 0; i < size_t(3) * nv; ++i) v[i] = static_cast<float>(p[i]);
}

}  // namespace recon
}  // namespace zfo
