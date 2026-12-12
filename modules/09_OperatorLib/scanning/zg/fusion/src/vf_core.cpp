// vf_core.cpp -- voxel hash + TSDF + classic table-driven Marching Cubes.
//
// R1 audit (261110, D = PointFusion_vc140u.dll 1.6.0.1112): the
// triangulation is the classic Lorensen-Cline table MC, byte-identical to
// the D-side tables (edgeTable @ RVA 0x9BE020, triTable @ RVA 0xA06CF0,
// both extracted verbatim below). The former constructive Marching
// Tetrahedra implementation was a registered deviation and has been
// replaced by this table form to match D exactly (vertices only on the
// 12 cube edges; cube gating edgeTable!=0 && !=0xFF && triTable row
// non-empty; per-triangle degenerate filter: pairwise L1 distance
// >= 1e-6, from the 5.5 pseudocode of FUN_1807e39a0 L216-238).
// Watertight correctness is locked by the sphere test.
#include "vf_core.h"
#include "vf_mc_tables.h"

#include <algorithm>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <queue>

namespace vfm {

uint64_t PackKey(int32_t x, int32_t y, int32_t z) {
    const uint64_t xs = static_cast<uint32_t>(x) & 0xFFFFF;
    const uint64_t ys = static_cast<uint32_t>(y) & 0xFFFFF;
    const uint64_t zs = static_cast<uint32_t>(z) & 0xFFFFF;
    return xs | (ys << 20) | (zs << 40);
}

void UnpackKey(uint64_t key, int32_t& x, int32_t& y, int32_t& z) {
    auto s = [](uint64_t v) -> int32_t {
        if (v & 0x80000) return static_cast<int32_t>(v | 0xFFF00000);
        return static_cast<int32_t>(v);
    };
    x = s(key & 0xFFFFF);
    y = s((key >> 20) & 0xFFFFF);
    z = s((key >> 40) & 0xFFFFF);
}

VoxelHash::VoxelHash(int) {}

VoxelEntry* VoxelHash::Find(uint64_t key) {
    auto it = map_.find(key);
    return it == map_.end() ? nullptr : &it->second;
}

VoxelEntry* VoxelHash::Insert(uint64_t key) { return &map_[key]; }

void VoxelHash::SoftDelete(uint64_t key) {
    auto it = map_.find(key);
    if (it == map_.end()) return;
    VoxelEntry keep;  // evidenced semantics: clear content, keep the key
    keep.key = it->second.key;
    it->second = keep;
}

size_t VoxelHash::ActiveCount() const {
    size_t n = 0;
    for (const auto& kv : map_) n += kv.second.valid ? 1 : 0;
    return n;
}

bool KeyframeGate(const double Rp[9], const double tp[3], const double R[9],
                  const double t[3], double grid) {
    // D-evidenced form: the SQUARED displacement (accumulated in double,
    // converted to float) is compared STRICTLY GREATER against the float
    // division grid / 15 -- no square root, the threshold stays linear.
    // R4 (261111): the InsertFrames path gate is the insf kernel inline
    // gate RVA 0x7F6DA1-0x7F6DBD: divisor = (int)[impl+0x7B64] (vcvtsi2ssl)
    // = Options copy #1 field +0xDC, default ctor value 15 (0x825680:
    // movl $0xf,0xdc(%rcx) @0x82583C, applied at 0x8247AA); threshold =
    // vdivss(grid_f, 15.0f). The x0.0625f multiply is D's separate
    // point-mode gate 0x7F7100 (caller 0x7F8C62) -- NOT the InsertFrames
    // path A models. 5.5 pseudocode FUN_1807f6ed0 L102-108 shows the older
    // constant x0.0625 form (version drift: 1.6.0 moved it to an Options
    // field with default 15).
    const double dsq = (t[0] - tp[0]) * (t[0] - tp[0]) +
                       (t[1] - tp[1]) * (t[1] - tp[1]) +
                       (t[2] - tp[2]) * (t[2] - tp[2]);
    const float thr = static_cast<float>(grid) /
                      static_cast<float>(kKeyframeDispDivisor);
    if (static_cast<float>(dsq) > thr) return true;
    // D-evidenced rotation gate (RVA 0x7F71FB-0x7F7252, Ghidra listing):
    // the acos INPUT is the raw dot product of the FIRST ROWS of the
    // current and previous keyframe rotation matrices (three vmulsd
    // products: cur[0][0]*prev[0][0] + cur[0][1]*prev[0][1] +
    // cur[0][2]*prev[0][2]; current pose @+0x1016, backup @+0x1036,
    // row-major with translation in the last column -- cross-verified via
    // the displacement loads reading t.z from pose double #11) -- i.e. the
    // angle between the sensor x-axes, NOT the full rotation angle, and
    // with NO (tr-1)/2 normalization and NO clamp (|dot|>1 yields NaN ->
    // comparison false -> gated, same in D). The angle in DEGREES
    // (acos * 180.0 / pi, converted to float) is compared strictly
    // greater against 0.05f -- 0.05 DEGREES, not radians.
    // R2 (261111): D's pi literal is the 10-digit 3.1415926535 (double
    // @ RVA 0x9C5D48, raw 0x400921FB54411744; 5.5 pseudocode
    // FUN_1807f6ed0 L109 shows the same literal) and the ops run as
    // mul-then-div -- match both exactly.
    const double rowdot = Rp[0] * R[0] + Rp[1] * R[1] + Rp[2] * R[2];
    const float deg = static_cast<float>(
        std::acos(rowdot) * 180.0 / 3.1415926535);
    return deg > static_cast<float>(kKeyframeRotGateDeg);
}

namespace {

// Tables kEdgeTable/kTriTable come from vf_mc_tables.h (D byte-exact).
// R2 (261111): D/5.5 cube corner numbering, key-space step 2. The bit->corner
// offset map below is the D bit order derived from the corner-lookup call
// sequence -- 5.5 FUN_1807e39a0 L140-192 (lookup(F2,F1+2,F0) -> bit1,
// (F2+2,F1+2,F0) -> bit2, (F2+2,F1,F0) -> bit3, (F2,F1,F0+2) -> bit4,
// (F2,F1+2,F0+2) -> bit5, (F2+2,F1+2,F0+2) -> bit6, (F2+2,F1,F0+2) -> bit7;
// the lookup packs key = arg1<<40|arg2<<20|arg3, so in key-field deltas
// (F0,F1,F2)) and cross-verified instruction-by-instruction in D 1.6.0.1112
// (MC kernel 0x7E3670-0x7E4240: lea edx,[r14+2]/lea ecx,[rdi+2]/add esi,2
// argument patterns with bit weights 2/4/8/0x10/0x20/0x40/0x80). This is
// NOT the classic Bourke bit order (Bourke puts +x on bit1); using D's
// tables with Bourke's order triangulates a different cubeindex -> the
// former map was a math divergence fixed in R2.
//   bit0:(0,0,0)  bit1:(0,2,0)  bit2:(0,2,2)  bit3:(0,0,2)
//   bit4:(2,0,0)  bit5:(2,2,0)  bit6:(2,2,2)  bit7:(2,0,2)   (on (x,y,z)=(F0,F1,F2))
// 【D-T4" 261121】角偏移 {0,2}→{0,1}：立方体棱长从 2 格改 1 格，每体素
// 当锚时边对边铺满空间无重叠（同 tsdf_shell_fuse mcCornerStep=1 口径）。
// D 原版步长 2 依托稠密 GPU 积分（角必在覆盖带内）；稀疏泼溅下步长 2 的
// 远角（离锚 2 格）越覆盖带开洞（D-T4 同源教训）。配合锚点格点化已撤
// （步长 1 无需——每格恰好一套立方体，天然无重叠）。
constexpr int kCornerOff[8][3] = {{0, 0, 0}, {0, 1, 0}, {0, 1, 1}, {0, 0, 1},
                                  {1, 0, 0}, {1, 1, 0}, {1, 1, 1}, {1, 0, 1}};
// edge -> corner pair (edge e cut iff the two corners straddle iso).
// Numerically identical in D: 5.5 FUN_18079e6b0 switch(edge 0..11) slot
// pairs {0,1},{1,2},{2,3},{3,0},{4,5},{5,6},{6,7},{7,4},{0,4},{1,5},{2,6},
// {3,7} (D 0x79E720 jump table @0x79EA38).
constexpr int kEdgeCorners[12][2] = {{0, 1}, {1, 2}, {2, 3}, {3, 0},
                                     {4, 5}, {5, 6}, {6, 7}, {7, 4},
                                     {0, 4}, {1, 5}, {2, 6}, {3, 7}};

// D corner-usability ray gate: constant kCornerRayGate lives in
// vf_types.h with the other D-evidenced constants.
struct Corner {
    int32_t x, y, z;
};

double SdfAt(VoxelHash& hash, const Corner& c, const double u_center[3],
             bool neighbor, bool& found) {
    VoxelEntry* e = hash.Find(PackKey(c.x, c.y, c.z));
    if (e && e->valid) {
        // D gate: neighbor entries must observe from a direction within
        // ~120 deg of the center voxel's last-write observation ray
        // (dot > -0.5, strictly; zero/unstored rays pass with dot = 0).
        if (neighbor && (u_center[0] != 0.0 || u_center[1] != 0.0 ||
                         u_center[2] != 0.0)) {
            const double un[3] = {e->px, e->py, e->pz};
            const double ln = std::sqrt(un[0] * un[0] + un[1] * un[1] +
                                        un[2] * un[2]);
            // R6 (261112): gate when the ray is nonzero OR NaN. D's unit()
            // helper (FUN_18079e130/0x79E1A0: normalize only if |v|^2 > 0)
            // leaves a NaN ray unnormalized, so dot = NaN and the gate
            // vcomisd (0x7A2F5B/0x7A306A vs -0.5 @0x9C5F20) is unordered ->
            // jbe taken -> corner UNUSABLE. Zero vectors skip the gate on
            // both sides (|v|^2 = 0 -> not normalized -> dot = 0 > -0.5).
            if (!(ln <= 1e-12)) {
                const double dot = (un[0] * u_center[0] + un[1] * u_center[1] +
                                    un[2] * u_center[2]) / ln;
                if (!(dot > kCornerRayGate)) {
                    found = false;
                    return 1.0;
                }
            }
        }
        found = true;
        return e->tsdf;
    }
    found = false;
    // unobserved voxel: read as far OUTSIDE (+1). Reading 0 would put the
    // isosurface exactly through unobserved space and produce phantom
    // sheets (KinectFusion semantics: weight-0 voxels stay off-surface).
    return 1.0;
}

}  // namespace

Mesh MarchingCubes(VoxelHash& hash, float iso) {
    Mesh mesh;
    // R2 (261111): vertex bookkeeping follows D. Every emitted vertex is
    // keyed by its ANCHOR CORNER's packed voxel key -- the edge endpoint
    // with the smaller |tsdf| (D interp 0x79E370 tail: sumB<=sumA -> B key,
    // sumA/sumB = |v1/w|^2 = sdf^2; 5.5 FUN_18079e300 L96-102). A repeated
    // anchor key does NOT create a second vertex: the stored position is
    // blended to (old + new) * 0.5 (D kernel 0x1800006d4-0x180000850: map
    // slot sentinel 10000001.0f@0x9C5EB4 -> first write, else
    // (old+new)*0.5f@0x9C59F0; 5.5 FUN_1807e39a0 L246-288). Triangles whose
    // three anchor keys are not pairwise distinct are skipped (D
    // 0x180000585-0x1800005a9: cmp/je on the three key outs; 5.5 L216-220),
    // THEN the L1 degenerate filter runs on the RAW interp positions.
    std::map<uint64_t, uint32_t> vid;

    std::vector<uint64_t> keys;
    keys.reserve(hash.Map().size());
    for (const auto& kv : hash.Map())
        if (kv.second.valid) keys.push_back(kv.first);

    for (uint64_t key : keys) {
        int32_t kx, ky, kz;
        UnpackKey(key, kx, ky, kz);
        // 【D-T4" 锚点格点化 261121】角偏移{0,2}（棱长2格）＋锁偶数
        // → 单一网格单层壳（消灭 8 层重叠夹层）；2 格棱长＝粗插值天然平滑
        // center entry (corner 0) = the iterated voxel; its unit
        // observation ray gates the 7 neighbor lookups (D form:
        // unit(entry) . unit(center) > -0.5)
        const VoxelEntry* center = hash.Find(key);
        double u_center[3] = {0, 0, 0};
        if (center && center->valid) {
            u_center[0] = center->px;
            u_center[1] = center->py;
            u_center[2] = center->pz;
            const double lc = std::sqrt(u_center[0] * u_center[0] +
                                        u_center[1] * u_center[1] +
                                        u_center[2] * u_center[2]);
            if (lc > 1e-12) {
                u_center[0] /= lc;
                u_center[1] /= lc;
                u_center[2] /= lc;
            } else {
                u_center[0] = u_center[1] = u_center[2] = 0.0;
            }
        }
        Corner cs[8];
        double sdf[8];
        bool inside[8];
        bool found[8];
        int any_found = 0;
        for (int i = 0; i < 8; ++i) {
            cs[i] = {kx + kCornerOff[i][0], ky + kCornerOff[i][1],
                     kz + kCornerOff[i][2]};
            sdf[i] = SdfAt(hash, cs[i], u_center, i != 0, found[i]);
            any_found += found[i] ? 1 : 0;
            inside[i] = sdf[i] < iso;  // sign reading (inside = negative)
        }
        // mesh only FULLY OBSERVED cubes (KinectFusion semantics; 5.5
        // FUN_1807e39a0 chains all 8 corner lookups and skips the cube
        // on any miss -- in D a miss is a hash miss OR a failed -0.5
        // ray gate): cut edges never touch an unusable corner, so
        // phantom sheets at the coverage boundary are impossible
        if (any_found != 8) continue;

        unsigned int cubeindex = 0;
        for (int i = 0; i < 8; ++i)
            if (inside[i]) cubeindex |= (1u << i);
        // D/5.5 cube gate: edgeTable[ci] != 0 && edgeTable[ci] != 0xff
        // && triTable row non-empty (5.5 FUN_1807e39a0 L193-195;
        // D 0x180000437-0x180000464)
        if (kEdgeTable[cubeindex] == 0 || kEdgeTable[cubeindex] == 0xff ||
            kTriTable[cubeindex][0] == 0xFF)
            continue;

        // raw edge-crossing computation (linear zero crossing, D-equal:
        // D's projective form t = dotA/(dotA-dotB) with dot = sdf reduces
        // to the same vertex as (iso-a)/(b-a) at iso = 0)
        struct Vtx {
            uint64_t anchor;
            uint32_t idx;
            float x, y, z;   // raw interp position (filter side)
        };
        auto vertexOnEdge = [&](int e, Vtx& v) {
            const int c0 = kEdgeCorners[e][0], c1 = kEdgeCorners[e][1];
            const double a = sdf[c0], b = sdf[c1];
            double t = 0.5;
            if (std::fabs(b - a) > 1e-12) t = (iso - a) / (b - a);
            t = std::max(0.0, std::min(1.0, t));
            v.x = float(cs[c0].x + t * (cs[c1].x - cs[c0].x));
            v.y = float(cs[c0].y + t * (cs[c1].y - cs[c0].y));
            v.z = float(cs[c0].z + t * (cs[c1].z - cs[c0].z));
            // 【zg_chain 端点吸附 261127】交点离端点中 |tsdf−iso| 较小的一端
            // 更近、且该端 |tsdf−iso| < kMcSnapEps 时，顶点落到该端点：位置＝
            // 格点、键＝格点键^盐——同一格点各棱共用一个顶点（其间的小三角由
            // 下文锚碰撞门滤除）。判定只依赖棱两端 tsdf（相邻立方体结论一致）。
            // 根因/误差上界见 vf_types.h kMcSnapEps 注；GPU vfg_mc.cu
            // mcVertexOnEdge 同式镜像。
            const double da = std::fabs(a - iso), db = std::fabs(b - iso);
            if (da <= db ? da < kMcSnapEps : db < kMcSnapEps) {
                const Corner& cn = (da <= db) ? cs[c0] : cs[c1];
                v.x = float(cn.x);
                v.y = float(cn.y);
                v.z = float(cn.z);
                v.anchor = PackKey(cn.x, cn.y, cn.z) ^ kMcSnapKeySalt;
                v.idx = 0;  // assigned at registration time
                return;
            }
            // 【zg_chain D-MC1' 偏差修正 261120】原 D/5.5 锚角键（=|tsdf| 较小
            // 端点键）在稀疏单面数据上相邻立方体锚角判定频繁不一致 → 同一物
            // 理棱出双顶点 → 网格碎片化（实测 89 万顶点坐标全唯一、1.6 万连
            // 通域）。改棱键：两端点键有序混合（次序无关），同棱必同键共享；
            // 稠密多帧数据下与锚角键等价收敛。同 tsdf_shell_fuse D-MC1。
            const uint64_t k0 = PackKey(cs[c0].x, cs[c0].y, cs[c0].z);
            const uint64_t k1 = PackKey(cs[c1].x, cs[c1].y, cs[c1].z);
            v.anchor = (k0 < k1) ? (k0 * 0x9E3779B97F4A7C15ull ^ k1)
                                 : (k1 * 0x9E3779B97F4A7C15ull ^ k0);
            v.idx = 0;  // assigned at registration time
        };
        auto registerVertex = [&](Vtx& v) {
            auto it = vid.find(v.anchor);
            if (it != vid.end()) {
                // D map blend: stored = (stored + new) * 0.5 (per
                // component, float); every triangle referencing this
                // anchor sees the blended position
                v.idx = it->second;
                mesh.vertices[3 * v.idx] =
                    (mesh.vertices[3 * v.idx] + v.x) * 0.5f;
                mesh.vertices[3 * v.idx + 1] =
                    (mesh.vertices[3 * v.idx + 1] + v.y) * 0.5f;
                mesh.vertices[3 * v.idx + 2] =
                    (mesh.vertices[3 * v.idx + 2] + v.z) * 0.5f;
            } else {
                v.idx = uint32_t(mesh.vertices.size() / 3);
                mesh.vertices.push_back(v.x);
                mesh.vertices.push_back(v.y);
                mesh.vertices.push_back(v.z);
                vid.emplace(v.anchor, v.idx);
            }
        };

        // per-cube geometric orientation: triangles from the table are
        // wound consistently; enforce OUTWARD winding w.r.t. this
        // rebuild's sign polarity (inside = sdf < iso) by comparing the
        // face normal against (outside centroid - inside centroid)
        double io[3] = {0, 0, 0}, oo[3] = {0, 0, 0};
        int ni = 0, no = 0;
        for (int i = 0; i < 8; ++i) {
            double* acc = inside[i] ? io : oo;
            (inside[i] ? ni : no) += 1;
            acc[0] += cs[i].x;
            acc[1] += cs[i].y;
            acc[2] += cs[i].z;
        }
        const double dir[3] = {oo[0] / no - io[0] / ni,
                               oo[1] / no - io[1] / ni,
                               oo[2] / no - io[2] / ni};

        for (int k = 0; k < 16; k += 3) {
            const int e0 = kTriTable[cubeindex][k];
            if (e0 == 0xFF) break;
            const int e1 = kTriTable[cubeindex][k + 1];
            const int e2 = kTriTable[cubeindex][k + 2];
            Vtx v0, v1, v2;
            vertexOnEdge(e0, v0);
            vertexOnEdge(e1, v1);
            vertexOnEdge(e2, v2);
            // D anchor-collision filter FIRST (0x180000585-0x1800005a9):
            // skip the triangle when any two vertices anchor to the
            // same corner (their blended vertex would collapse it)
            if (v0.anchor == v1.anchor || v0.anchor == v2.anchor ||
                v1.anchor == v2.anchor)
                continue;
            // degenerate-triangle filter (5.5 FUN_1807e39a0 L216-238;
            // D const 1e-6 double @0x9C59D0): emit only when all three
            // pairwise L1 distances of the RAW positions >= 1e-6
            const double l1_01 = std::fabs(double(v1.x) - v0.x) +
                                 std::fabs(double(v1.y) - v0.y) +
                                 std::fabs(double(v1.z) - v0.z);
            const double l1_02 = std::fabs(double(v2.x) - v0.x) +
                                 std::fabs(double(v2.y) - v0.y) +
                                 std::fabs(double(v2.z) - v0.z);
            const double l1_12 = std::fabs(double(v2.x) - v1.x) +
                                 std::fabs(double(v2.y) - v1.y) +
                                 std::fabs(double(v2.z) - v1.z);
            if (l1_01 < 1e-6 || l1_02 < 1e-6 || l1_12 < 1e-6) continue;
            // register/blend into the vertex map (D runs the map ops
            // only after both filters pass, under the critical section)
            registerVertex(v0);
            registerVertex(v1);
            registerVertex(v2);
            // orientation: flip to outward (see note above); decided on
            // the EMITTED (blended) vertex positions so winding stays
            // consistent with the geometry the indices reference
            uint32_t a = v0.idx, b = v1.idx, c = v2.idx;
            const float* p0 = &mesh.vertices[3 * a];
            const float* p1 = &mesh.vertices[3 * b];
            const float* p2 = &mesh.vertices[3 * c];
            const double ux = double(p1[0]) - p0[0], uy = double(p1[1]) - p0[1],
                         uz = double(p1[2]) - p0[2];
            const double wx = double(p2[0]) - p0[0], wy = double(p2[1]) - p0[1],
                         wz = double(p2[2]) - p0[2];
            const double nx = uy * wz - uz * wy, ny = uz * wx - ux * wz,
                         nz = ux * wy - uy * wx;
            if (nx * dir[0] + ny * dir[1] + nz * dir[2] < 0)
                std::swap(b, c);
            mesh.indices.push_back(a);
            mesh.indices.push_back(b);
            mesh.indices.push_back(c);
        }
    }

    // per-tet geometric orientation already yields outward winding; the
    // face-normal accumulation follows directly (evidenced post-pass)
    const size_t nt = mesh.indices.size() / 3;
    mesh.normals.assign(mesh.vertices.size(), 0.0f);
    for (size_t i = 0; i < nt; ++i) {
        const uint32_t a = mesh.indices[3 * i], b = mesh.indices[3 * i + 1],
                       c = mesh.indices[3 * i + 2];
        const float ax = mesh.vertices[3 * b] - mesh.vertices[3 * a];
        const float ay = mesh.vertices[3 * b + 1] - mesh.vertices[3 * a + 1];
        const float az = mesh.vertices[3 * b + 2] - mesh.vertices[3 * a + 2];
        const float bx = mesh.vertices[3 * c] - mesh.vertices[3 * a];
        const float by = mesh.vertices[3 * c + 1] - mesh.vertices[3 * a + 1];
        const float bz = mesh.vertices[3 * c + 2] - mesh.vertices[3 * a + 2];
        const float nx = ay * bz - az * by;
        const float ny = az * bx - ax * bz;
        const float nz = ax * by - ay * bx;
        for (uint32_t v : {a, b, c}) {
            mesh.normals[3 * v] += nx;
            mesh.normals[3 * v + 1] += ny;
            mesh.normals[3 * v + 2] += nz;
        }
    }
    for (size_t v = 0; v < mesh.normals.size() / 3; ++v) {
        const float n = std::sqrt(mesh.normals[3 * v] * mesh.normals[3 * v] +
                                  mesh.normals[3 * v + 1] * mesh.normals[3 * v + 1] +
                                  mesh.normals[3 * v + 2] * mesh.normals[3 * v + 2]);
        if (n < 1e-20f) {
            mesh.normals[3 * v] = 0;
            mesh.normals[3 * v + 1] = 0;
            mesh.normals[3 * v + 2] = 1;  // evidenced degenerate convention
        } else {
            mesh.normals[3 * v] /= n;
            mesh.normals[3 * v + 1] /= n;
            mesh.normals[3 * v + 2] /= n;
        }
    }
    return mesh;
}

}  // namespace vfm
