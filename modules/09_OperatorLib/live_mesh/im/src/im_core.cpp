// im_core.cpp -- CPU-equivalent pipeline of InstantMeshGPU, R2 rewrite
// (261111). Stage semantics are instruction-level derivations from the 42
// decompressed device kernels (docs/r1_evidence) and the host pipeline
// FUN_180765570 (frame staging) / FUN_180764fd0 (meshing):
//
//   LoadFrame      -- a790: record staging + voxel-key hash (first wins).
//   Blur           -- BlurVoxelPointsKernel: for each record (key>=1,
//                     w1<1e6): acc = n; for the 6 face neighbours in PTX
//                     order (x-1,x+1,y-1,y+1,z-1,z+1): pick the neighbour
//                     cell's A/B vertex by dot(own n, nbr n) (B if
//                     dB>0 && dB>dA else A if dA>0); acc += 0.5*n; finally
//                     normalize. Normals only -- weights untouched.
//   InterpSD       -- InterpSDKernel + ResetSDKernel: seeds sd=w, dominant
//                     axis (x only if |x|>|y| && |x|>|z|, else y if |y|>|z|,
//                     else z -- PTX strict-> tie order x<y<z), step
//                     = sign(n_axis*w), neighbour from the FRAME voxel-key
//                     hash, d1/d2 (d2=-99999 when nbr w2>=1e6),
//                     w' = d1<d2 ? nbr w2 : nbr w1, gates (w'*w>0 || d1<=0
//                     -> keep seed), sd = |n_axis| * ((w/|w-w'|) * grid)
//                     (PTX multiply order). ResetSD copies sd back into the
//                     record w fields.
//   InsertIntoMesh -- InsertFramePointsKernel: key<1 skip; if w2 valid and
//                     dot(n1,n2) > -0.3: (s<t: one-way copy B->A) then
//                     w2 <- 1e6 (consume). Positions pos = grid*(x,y,z)+w*n
//                     with the POST-INTERP w (sd) and blurred n. New mesh
//                     cells allocate pool slots per valid group; existing
//                     cells overwrite in place (group A never re-allocates
//                     a lost slot; group B does -- factory asymmetry); a
//                     valid B slot whose record w2 went invalid gets its
//                     stored normal zeroed (BB11_33).
//   BuildRecord..  -- FindNeighborsKernel: slot0/8 = own vertex {idx, sd,
//                     n} from the record; slots 1..7/9..15 = the cell at
//                     each +offset (PTX order (0,1,0),(1,1,0),(1,0,0),
//                     (0,0,1),(0,1,1),(1,1,1),(1,0,1)): pick its A/B vertex
//                     by dot(ref n, nbr normal) (ref = own blurred n1 for
//                     group A, n2 for group B; missing B dot = -1e6);
//                     gates dot > 1e-6 (A) / dot > 0.1 (B); fed corner
//                     sd = dot(pos - grid*nbrOrigin, n); unfed corner
//                     idx=-1, sd = +-1e6 by sign of (own sd -
//                     dot(cornerDir, ref n)*grid).
//   EmitRecordMC   -- MarchingCubesShortVKernel: classic tables (iso=0,
//                     sd<0 sets the bit), ShortV snap (smaller |sd| wins,
//                     NO interpolation), triTable rows (255 terminator),
//                     <= 3 triangles per group cube, stored reversed
//                     (e2,e1,e0), degenerate rows skipped. TWO cubes per
//                     record (group A slots 0..7, group B slots 8..15).
//
// 261204 S-GPU (live GTX 1060 comparison, evidence
// audit_campaign_261203B\S_GPU_6_realtime_meshing\): the pipeline is MULTI-PASS
// and STATEFUL across frames --
//   LoadFrame   -- a790 + e05/e06: later duplicate cube keys in one frame are
//                  invalidated (key=0, w1=w2=1e6). The original picks the
//                  survivor by GPU atomic order; the rebuild keeps the lowest
//                  record index (D-18).
//   Construct   -- fd0: 4 MC passes write 4*n persistent CubeTriangles slots
//                  (region 1 ExtendZ, 2 ExtendX, 3 ExtendY, 0 main; launch
//                  order), merged per key by e03/e04 (count of non-negative
//                  tri[k][0], overwrite only when the new count is greater),
//                  then InsertOccupiedCubeTrianglesKernel (e04) registers each
//                  cube in a persistent occupied-cube store (per-slot in-place
//                  update / allocation / invalidation), DeleteEmpty-
//                  CubeTrianglesKernel2 (e06) releases cubes whose surface
//                  vanished, and the triangle array is compacted. Early MC
//                  exits write only tri[0][0] = -1, so tri[1..2][0] keep the
//                  previous frame's values (stale slots are reproduced).
//   DeleteCubes -- dc00/df30/f2d0/d850: vertex flags -> swap compaction
//                  (tail survivors fill front holes) -> VertexEntry remap ->
//                  entry-level triangle deletion (any triangle touching a
//                  deleted vertex removes its whole cube) -> compaction. When
//                  grid < 0.2f the 5x5x5 neighbourhood is deleted as well.
//   DeleteCubeTrianglesOnly -- cfe0/d230: releases the cube entries and
//                  compacts; vertices are untouched.
#include "im_core.h"

#include <algorithm>
#include <cmath>

namespace im {

namespace {

inline float Dot3(const float a[3], const float b[3]) {
    // GPU PTX (e07/e11/e12/e16): mul y + fma x + fma z
    return std::fmaf(a[2], b[2], std::fmaf(a[0], b[0], a[1] * b[1]));
}

// classic corner order of the DEVICE slot table: slot0 = own origin vertex,
// slot1..7 = the cell at the +offset. bit i of cubeIndex reads slot
// perm[i] (verified in the MC kernel), so classic corner c sits at grid
// offset kCornerOff[c] below. The classic edge/tri tables remain valid
// under this labeling (every kEdgeEnds pair spans a real cube edge).
constexpr int kCornerOff[8][3] = {{0, 1, 0}, {1, 1, 0}, {1, 0, 0}, {0, 0, 0},
                                   {0, 1, 1}, {1, 1, 1}, {1, 0, 1}, {0, 0, 1}};
constexpr int kEdgeEnds[12][2] = {{0, 1}, {1, 2}, {2, 3}, {3, 0},
                                  {4, 5}, {5, 6}, {6, 7}, {7, 4},
                                  {0, 4}, {1, 5}, {2, 6}, {3, 7}};
// slot -> neighbour cell offset (device slot order; slot0 = own)
constexpr int kSlotDir[8][3] = {{0, 0, 0}, {0, 1, 0}, {1, 1, 0}, {1, 0, 0},
                                {0, 0, 1}, {0, 1, 1}, {1, 1, 1}, {1, 0, 1}};
// the 6 face neighbours in BlurVoxelPoints PTX order
constexpr int kBlurDirs[6][3] = {{-1, 0, 0}, {1, 0, 0}, {0, -1, 0},
                                 {0, 1, 0},  {0, 0, -1}, {0, 0, 1}};

}  // namespace

void VoxelMC::Reset() {
    records_.clear();
    frame_hash_.clear();
    cells_.clear();
    pool_.clear();
    normals_.clear();
    mesh_ = MeshBuffers{};
    tris_.clear();
    ct_.clear();
    tri_hash_.clear();
    occ_cubes_.clear();
}

void VoxelMC::ResetDisplay() {
    // 0x180765690 -> FUN_18076f640(impl+0x70), R5 correction of the R4-3
    // scope: the launches are ResetTriHashEntry(HashEntry*) +
    // ResetVertexCounter(int*,int*,int) + **ResetVertexHashKernel**
    // (NOT ResetCubeVertices -- stub 0x18076f6b0 via cudaLaunchKernel in
    // FUN_18076ff30 L42, bound in the __cudaRegisterFunction table L38 to
    // _Z21ResetVertexHashKernelP11VertexEntryi). ResetVertexHash wipes the
    // CROSS-FRAME VertexEntry bucket store at sub-object +0x48 (size check:
    // ctor FUN_18076c7b0 allocates param[8]*param[7]*16B = 20*(n/5)*16B and
    // the kernel clears n(+0xac)*20 entries of {key=0, idxA=idxB=-1}), the
    // bucket counters at +0x50 and the 4-byte allocation cursor at +0x58 --
    // the SAME +0x48 array fd0 step 3 feeds to InsertFramePointsKernel
    // (FUN_18076ed10 first arg). So cells do NOT survive; what survives is
    // the staged frame (records_/frame_hash_ = VoxelPoint array impl+0x28 +
    // load-side key hash on the +0x10 sub-object, untouched by f640) and
    // the pool DATA as unreachable residue (cursor reset -> fresh ids 0..n;
    // clearing the CPU pool mirrors that exactly).
    cells_.clear();
    pool_.clear();
    normals_.clear();
    mesh_ = MeshBuffers{};
    tris_.clear();
    occ_cubes_.clear();
}

void VoxelMC::LoadFrame(const PointRecord* pts, int n) {
    records_.clear();
    frame_hash_.clear();
    if (!pts || n <= 0) return;  // 0x18076a8b1: only the frame count is zeroed (-1); no staging
    tri_hash_.clear();  // ResetTriCubesKernel in InsertFramePoints (0x18076a790)
    records_.assign(pts, pts + n);
    // InsertCubeKeys + ClearDumpCubes (e05/e06): first record per key wins;
    // any later record with a duplicate key is invalidated (key=0, w1=w2=1e6).
    for (int i = 0; i < n; ++i) {
        if (records_[i].key < 1) continue;
        if (!frame_hash_.emplace(records_[i].key, i).second) {
            records_[i].key = 0;
            records_[i].w1 = kValidBound;
            records_[i].w2 = kValidBound;
        }
    }
}

const MeshCell* VoxelMC::FindCell(uint64_t key) const {
    auto it = cells_.find(key);
    return it == cells_.end() ? nullptr : &it->second;
}

void VoxelMC::Blur() {
    for (auto& rec : records_) {
        if (rec.key < 1) continue;
        if (!ValidW(rec.w1)) continue;
        int32_t x, y, z;
        UnpackCube(rec.key, x, y, z);
        float acc1[3] = {rec.n1[0], rec.n1[1], rec.n1[2]};
        const bool blurB = ValidW(rec.w2);
        float acc2[3] = {rec.n2[0], rec.n2[1], rec.n2[2]};
        for (int d = 0; d < 6; ++d) {
            auto it = cells_.find(PackCube(x + kBlurDirs[d][0], y + kBlurDirs[d][1],
                                           z + kBlurDirs[d][2]));
            if (it == cells_.end()) continue;
            const MeshCell& c = it->second;
            if (c.idxA < 0) continue;  // neighbour needs a valid A vertex
            const float dA1 = Dot3(rec.n1, c.nA);
            const float dB1 = (c.idxB >= 0) ? Dot3(rec.n1, c.nB) : kMissingDotNbr;
            if (dB1 > 0.0f && dB1 > dA1) {
                for (int k = 0; k < 3; ++k) acc1[k] += kBlurWeight * c.nB[k];
            } else if (dA1 > 0.0f) {
                for (int k = 0; k < 3; ++k) acc1[k] += kBlurWeight * c.nA[k];
            }
            if (!blurB) continue;      // group B needs own w2 < 1e6 AND idxA
            const float dA2 = Dot3(rec.n2, c.nA);
            const float dB2 = (c.idxB >= 0) ? Dot3(rec.n2, c.nB) : kMissingDotNbr;
            if (dB2 > 0.0f && dB2 > dA2) {
                for (int k = 0; k < 3; ++k) acc2[k] += kBlurWeight * c.nB[k];
            } else if (dA2 > 0.0f) {
                for (int k = 0; k < 3; ++k) acc2[k] += kBlurWeight * c.nA[k];
            }
        }
        const float len1 = std::sqrt(
            std::fmaf(acc1[2], acc1[2], std::fmaf(acc1[1], acc1[1], acc1[0] * acc1[0])));
        rec.n1[0] = acc1[0] / len1;
        rec.n1[1] = acc1[1] / len1;
        rec.n1[2] = acc1[2] / len1;
        if (blurB) {
            const float len2 = std::sqrt(
                std::fmaf(acc2[2], acc2[2], std::fmaf(acc2[1], acc2[1], acc2[0] * acc2[0])));
            rec.n2[0] = acc2[0] / len2;
            rec.n2[1] = acc2[1] / len2;
            rec.n2[2] = acc2[2] / len2;
        }
    }
}

void VoxelMC::InterpSD() {
    // two-phase: the device runs ResetSD as a separate kernel AFTER
    // InterpSD, so every interpolation reads the ORIGINAL weight fields
    std::vector<float> sd(records_.size() * 2);
    for (size_t r = 0; r < records_.size(); ++r) {
        const PointRecord& rec = records_[r];
        float sd1 = rec.w1;  // out[] seeded before the key gate
        float sd2 = rec.w2;
        if (rec.key >= 1) {
            for (int g = 0; g < 2; ++g) {
                float& sdo = g == 0 ? sd1 : sd2;
                const float w = g == 0 ? rec.w1 : rec.w2;
                const float* n = g == 0 ? rec.n1 : rec.n2;
                if (!ValidW(w)) continue;
                // dominant axis: x only if strictly greater than both;
                // else y if strictly greater than z; else z (PTX BB7_5..8)
                const float ax = std::fabs(n[0]), ay = std::fabs(n[1]),
                            az = std::fabs(n[2]);
                int axis;
                float nmax;
                if (ax > ay && ax > az) {
                    axis = 0; nmax = ax;
                } else if (ay > az) {
                    axis = 1; nmax = ay;
                } else {
                    axis = 2; nmax = az;
                }
                const float step = (n[axis] * w > 0.0f) ? 1.0f : -1.0f;
                int32_t x, y, z;
                UnpackCube(rec.key, x, y, z);
                if (axis == 0) x += int(step);
                else if (axis == 1) y += int(step);
                else z += int(step);
                auto it = frame_hash_.find(PackCube(x, y, z));
                if (it == frame_hash_.end()) continue;
                const PointRecord& nbr = records_[it->second];
                if (!ValidW(nbr.w1)) continue;  // neighbour w1 gate
                const float d1 = Dot3(n, nbr.n1);
                const float d2 = ValidW(nbr.w2) ? Dot3(n, nbr.n2) : kMissingDot;
                const float wp = (d1 < d2) ? nbr.w2 : nbr.w1;
                // facing gate, X1-07 NaN-polarity fix (e07 BB7_29/BB7_58):
                // the device tests setp.gtu.f32 (w'*w, 0) || setp.leu.f32
                // (d1, 0) -- UNORDERED compares, so NaN in either product
                // SKIPS the interpolation (seed kept). The ordered C form
                // "wp*w > 0 || d1 <= 0" would fall through on NaN. Proceed
                // only when w'*w <= 0 (finite) AND d1 > 0 (finite):
                // !(x <= 0) is true for x > 0 OR NaN, !(d1 > 0) for d1 <= 0
                // OR NaN -- exactly the GTU/LEU skip predicate.
                if (!(wp * w <= 0.0f) || !(d1 > 0.0f)) continue;
                const float diff = w - wp;
                const float ad = std::fabs(diff);
                // PTX order: |n| * ((w / |w-w'|) * grid)
                sdo = nmax * ((w / ad) * grid_);
            }
        }
        sd[2 * r] = sd1;
        sd[2 * r + 1] = sd2;
    }
    for (size_t r = 0; r < records_.size(); ++r) {  // ResetSDKernel
        records_[r].w1 = sd[2 * r];
        records_[r].w2 = sd[2 * r + 1];
    }
}

void VoxelMC::InsertIntoMesh(int vtx_cap) {
    for (auto& rec : records_) {
        if (rec.key < 1) continue;
        // normalization block (InsertFramePointsKernel BB11_2..8)
        if (ValidW(rec.w2) && Dot3(rec.n1, rec.n2) > kNormalGate) {
            if (rec.s < rec.t) {  // one-way copy B -> A (device never moves A to B)
                rec.w1 = rec.w2;
                rec.n1[0] = rec.n2[0];
                rec.n1[1] = rec.n2[1];
                rec.n1[2] = rec.n2[2];
            }
            rec.w2 = kValidBound;  // group B consumed (0x49742400)
        }
        int32_t x, y, z;
        UnpackCube(rec.key, x, y, z);
        const float ox = float(x) * grid_, oy = float(y) * grid_,
                    oz = float(z) * grid_;
        MeshCell& cell = cells_[rec.key];
        const bool fresh = !cell.created;
        cell.created = true;
        auto alloc = [&](void) -> int {
            const int id = int(pool_.size() / 3);
            if (id >= vtx_cap) return -1;
            pool_.resize(size_t(id + 1) * 3, 0.f);
            normals_.resize(size_t(id + 1) * 3, 0.f);
            return id;
        };
        if (fresh) {
            if (ValidW(rec.w1)) {
                const int id = alloc();
                cell.idxA = id;
                if (id >= 0) {
                    normals_[3 * id + 0] = rec.n1[0];
                    normals_[3 * id + 1] = rec.n1[1];
                    normals_[3 * id + 2] = rec.n1[2];
                    pool_[3 * id + 0] = std::fmaf(rec.n1[0], rec.w1, ox);
                    pool_[3 * id + 1] = std::fmaf(rec.n1[1], rec.w1, oy);
                    pool_[3 * id + 2] = std::fmaf(rec.n1[2], rec.w1, oz);
                }
            }
            if (ValidW(rec.w2)) {
                const int id = alloc();
                cell.idxB = id;
                if (id >= 0) {
                    normals_[3 * id + 0] = rec.n2[0];
                    normals_[3 * id + 1] = rec.n2[1];
                    normals_[3 * id + 2] = rec.n2[2];
                    pool_[3 * id + 0] = std::fmaf(rec.n2[0], rec.w2, ox);
                    pool_[3 * id + 1] = std::fmaf(rec.n2[1], rec.w2, oy);
                    pool_[3 * id + 2] = std::fmaf(rec.n2[2], rec.w2, oz);
                }
            }
        } else {
            // existing entry: A overwrites in place, never re-allocates a
            // lost slot (BB11_27/29); B re-allocates when -1 (BB11_35).
            // X1-07: BB11_29 also RESETS a stale out-of-capacity idxA to
            // -1 ((u32)idxA >= cap -> entry+8 = -1) -- mirrored here.
            if (cell.idxA >= 0 && cell.idxA >= vtx_cap) cell.idxA = -1;
            if (cell.idxA >= 0 && cell.idxA < vtx_cap && ValidW(rec.w1)) {
                normals_[3 * cell.idxA + 0] = rec.n1[0];
                normals_[3 * cell.idxA + 1] = rec.n1[1];
                normals_[3 * cell.idxA + 2] = rec.n1[2];
                pool_[3 * cell.idxA + 0] = std::fmaf(rec.n1[0], rec.w1, ox);
                pool_[3 * cell.idxA + 1] = std::fmaf(rec.n1[1], rec.w1, oy);
                pool_[3 * cell.idxA + 2] = std::fmaf(rec.n1[2], rec.w1, oz);
            }
            if (!ValidW(rec.w2)) {
                // BB11_33: a valid B slot gets its stored normal zeroed
                if (cell.idxB >= 0 && cell.idxB < vtx_cap) {
                    normals_[3 * cell.idxB + 0] = 0.f;
                    normals_[3 * cell.idxB + 1] = 0.f;
                    normals_[3 * cell.idxB + 2] = 0.f;
                }
            } else {
                if (cell.idxB < 0) cell.idxB = alloc();
                if (cell.idxB >= 0 && cell.idxB < vtx_cap) {
                    normals_[3 * cell.idxB + 0] = rec.n2[0];
                    normals_[3 * cell.idxB + 1] = rec.n2[1];
                    normals_[3 * cell.idxB + 2] = rec.n2[2];
                    pool_[3 * cell.idxB + 0] = std::fmaf(rec.n2[0], rec.w2, ox);
                    pool_[3 * cell.idxB + 1] = std::fmaf(rec.n2[1], rec.w2, oy);
                    pool_[3 * cell.idxB + 2] = std::fmaf(rec.n2[2], rec.w2, oz);
                } else if (cell.idxB >= vtx_cap) {
                    cell.idxB = -1;
                }
            }
        }
        cell.nA[0] = cell.idxA >= 0 ? normals_[3 * cell.idxA + 0] : 0.f;
        cell.nA[1] = cell.idxA >= 0 ? normals_[3 * cell.idxA + 1] : 0.f;
        cell.nA[2] = cell.idxA >= 0 ? normals_[3 * cell.idxA + 2] : 0.f;
        cell.nB[0] = cell.idxB >= 0 ? normals_[3 * cell.idxB + 0] : 0.f;
        cell.nB[1] = cell.idxB >= 0 ? normals_[3 * cell.idxB + 1] : 0.f;
        cell.nB[2] = cell.idxB >= 0 ? normals_[3 * cell.idxB + 2] : 0.f;
        if (cell.idxA >= 0 && cell.idxA < int(pool_.size() / 3)) {
            cell.posA[0] = pool_[3 * cell.idxA + 0];
            cell.posA[1] = pool_[3 * cell.idxA + 1];
            cell.posA[2] = pool_[3 * cell.idxA + 2];
        }
        if (cell.idxB >= 0 && cell.idxB < int(pool_.size() / 3)) {
            cell.posB[0] = pool_[3 * cell.idxB + 0];
            cell.posB[1] = pool_[3 * cell.idxB + 1];
            cell.posB[2] = pool_[3 * cell.idxB + 2];
        }
    }
}

void VoxelMC::BuildRecordCorners(int i, int g, Corner out[8]) const {
    BuildRecordCornersShifted(i, g, 0, 0, 0, 3, out);
}

void VoxelMC::BuildRecordCornersShifted(int i, int g, int dx, int dy, int dz,
                                        int anchor_classic, Corner out[8]) const {
    const PointRecord& rec = records_[i];
    for (int c = 0; c < 8; ++c) {
        out[c].sd = 0.f;
        out[c].idx = -1;
        out[c].n[0] = out[c].n[1] = out[c].n[2] = 0.f;
    }
    if (rec.key < 1) return;
    auto cit = cells_.find(rec.key);
    if (cit == cells_.end()) return;
    const MeshCell& own = cit->second;
    if (own.idxA < 0) return;
    const int ownIdx = g == 0 ? own.idxA : own.idxB;
    if (ownIdx < 0) return;
    const float ownW = g == 0 ? rec.w1 : rec.w2;
    const float* refN = g == 0 ? rec.n1 : rec.n2;
    const float gate = g == 0 ? kCornerGateA : kCornerGateB;

    out[anchor_classic].idx = ownIdx;
    out[anchor_classic].sd = ownW;
    out[anchor_classic].n[0] = refN[0];
    out[anchor_classic].n[1] = refN[1];
    out[anchor_classic].n[2] = refN[2];

    int32_t x, y, z;
    UnpackCube(rec.key, x, y, z);
    const int32_t ox_i = x + dx, oy_i = y + dy, oz_i = z + dz;
    for (int c = 0; c < 8; ++c) {
        if (c == anchor_classic) continue;
        const int* dir = kCornerOff[c];
        const int32_t cx = ox_i + dir[0];
        const int32_t cy = oy_i + dir[1];
        const int32_t cz = oz_i + dir[2];
        auto it = cells_.find(PackCube(cx, cy, cz));
        bool fed = false;
        if (it != cells_.end()) {
            const MeshCell& nbr = it->second;
            if (nbr.idxA >= 0) {
                const float dA = Dot3(refN, nbr.nA);
                const float dB = (nbr.idxB >= 0) ? Dot3(refN, nbr.nB)
                                                 : kMissingDotNbr;
                const bool useB = (dB > dA);
                const float best = useB ? dB : dA;
                if (best > gate) {
                    const int vid = useB ? nbr.idxB : nbr.idxA;
                    const float* vn = useB ? nbr.nB : nbr.nA;
                    const float* vp = useB ? nbr.posB : nbr.posA;
                    const float ox = float(cx) * grid_;
                    const float oy = float(cy) * grid_;
                    const float oz = float(cz) * grid_;
                    out[c].idx = vid;
                    out[c].n[0] = vn[0]; out[c].n[1] = vn[1]; out[c].n[2] = vn[2];
                    out[c].sd = (vp[0] - ox) * vn[0] + (vp[1] - oy) * vn[1] +
                                (vp[2] - oz) * vn[2];
                    fed = true;
                }
            }
        }
        if (!fed) {
            // FindNeighbors* PTX BB12_33 / BB13_35: offset relative to anchor (x,y,z)
            const float rel_x = float(cx - x);
            const float rel_y = float(cy - y);
            const float rel_z = float(cz - z);
            const float probe = ownW -
                                (rel_x * refN[0] + rel_y * refN[1] +
                                 rel_z * refN[2]) * grid_;
            out[c].sd = (probe < 0.0f) ? -kFallbackSd : kFallbackSd;
        }
    }
}

void VoxelMC::EmitRecordMC(int i) {
    // Diagnostic single-pass emitter (unit-test surface only). The device
    // pipeline is the 4-pass merge in Construct(); this helper appends to
    // tris_ without touching the persistent occupied-cube store.
    Corner corners[8];
    for (int g = 0; g < 2; ++g) {
        const PointRecord& rec = records_[i];
        const float w = g == 0 ? rec.w1 : rec.w2;
        if (!ValidW(w)) continue;
        BuildRecordCorners(i, g, corners);
        int cubeIndex = 0;
        for (int c = 0; c < 8; ++c)
            if (corners[c].sd < 0.0f) cubeIndex |= (1 << c);
        if (cubeIndex == 0 || cubeIndex == 255) continue;
        const unsigned edges = kEdgeTable[cubeIndex];
        int edgeVert[12];
        for (int e = 0; e < 12; ++e) {
            edgeVert[e] = -1;
            if (!(edges & (1u << e))) continue;
            const int a = kEdgeEnds[e][0], b = kEdgeEnds[e][1];
            edgeVert[e] = (std::fabs(corners[a].sd) < std::fabs(corners[b].sd))
                              ? corners[a].idx
                              : corners[b].idx;
        }
        const short* row = kTriTable[cubeIndex];
        int written = 0;
        for (int k = 0; k + 2 < 16 && written < 3; k += 3) {
            if (row[k] == 255 || row[k + 1] == 255 || row[k + 2] == 255) break;
            if (row[k] < 0 || row[k] > 11 || row[k + 1] < 0 || row[k + 1] > 11 ||
                row[k + 2] < 0 || row[k + 2] > 11)
                break;
            const int v0 = edgeVert[row[k]];
            const int v1 = edgeVert[row[k + 1]];
            const int v2 = edgeVert[row[k + 2]];
            if (v0 < 0 || v1 < 0 || v2 < 0) continue;
            if (v0 == v1 || v0 == v2 || v1 == v2) continue;
            tris_.push_back(v2);
            tris_.push_back(v1);
            tris_.push_back(v0);
            ++written;
        }
    }
}

void VoxelMC::CompactTriangles(const std::vector<bool>& dead) {
    const size_t ntri = tris_.size() / 3;
    std::vector<int32_t> newpos(ntri, -1);
    std::vector<int32_t> keep;
    keep.reserve(tris_.size());
    int32_t next = 0;
    for (size_t t = 0; t < ntri; ++t) {
        if (t < dead.size() && dead[t]) continue;
        newpos[t] = next++;
        keep.push_back(tris_[3 * t + 0]);
        keep.push_back(tris_[3 * t + 1]);
        keep.push_back(tris_[3 * t + 2]);
    }
    tris_.swap(keep);
    for (auto& kv : occ_cubes_) {
        OccCube& oc = kv.second;
        for (int k = 0; k < 3; ++k) {
            if (oc.slotA[k] >= 0 && size_t(oc.slotA[k]) < newpos.size())
                oc.slotA[k] = newpos[oc.slotA[k]];
            if (oc.slotB[k] >= 0 && size_t(oc.slotB[k]) < newpos.size())
                oc.slotB[k] = newpos[oc.slotB[k]];
        }
    }
}

int VoxelMC::Construct(int vtx_cap, int tri_cap) {
    Blur();
    InterpSD();
    InsertIntoMesh(vtx_cap);
    if (vtx_cap <= VertexCount()) return 1;  // fd0 step-4 gate: meshing skipped
    // fd0 step 13 -> FUN_18076a6e0 -> FUN_18076a8d0 (0x18076a90b "test ebx, ebx;
    // jle 0x18076a9f6" -> -1) -> a6e0 returns -1 - 10 -> fd0 returns -1200 - 11:
    // a frame staged with 0 points is refused by the tri-hash merge launch.
    // (Live original: InsertFramePoints(n=0) = -1 then Construct = -1211.)
    // RigelScan never reaches it: count<=0 skips the call and Insert!=0 skips
    // Construct (0x140838500 / 0x140838528, 0x14087a045 / 0x14087a07a).
    if (records_.empty()) return -1211;

    // 261204 S-GPU (0x180764fd0..0x18076526a + e03/e04/e06/e09/e10/e12..e15 PTX):
    // 1. 4 MC passes write into persistent 4*n CubeTriangles regions:
    //      region 1 [n, 2n):   ExtendZ (0, 0,-1), anchor classic c=7 (slot 4)
    //      region 2 [2n, 3n):  ExtendX (-1,0, 0), anchor classic c=2 (slot 3)
    //      region 3 [3n, 4n):  ExtendY (0,-1, 0), anchor classic c=0 (slot 1)
    //      region 0 [0, n):    main    (0, 0, 0), anchor classic c=3 (slot 0)
    //    On early exit (cubeIndex==0/255 or invalid anchor/w), e09/e10 write ONLY
    //    tri[0][0] = -1, preserving tri[1][0], tri[2][0] from VRAM (zero on first
    //    use, stale on subsequent frames).
    // 2. InsertTriCubes (region 0) + InsertTriCubesExtend (regions 1, 2, 3) merge
    //    duplicate ckeys into the first ct slot via count_nonneg() and zero the
    //    duplicate slot's key (e04 BB4_17).
    // 3. InsertOccupiedCubeTrianglesKernel (0..4n-1) persists occupied cubes in
    //    occ_cubes_ (HashEntry store) with per-slot in-place update/alloc/free;
    //    DeleteEmptyCubeTrianglesKernel2 (0..4n-1) deletes entries whose groups
    //    both became empty; triangle compaction removes dead slots.
    const int n = int(records_.size());
    if (int(ct_.size()) < 4 * n) ct_.resize(size_t(4 * n));

    auto eval_cube = [&](int i, int g, int dx, int dy, int dz, int anchor_c,
                         TriGroup& out_grp) {
        const PointRecord& rec = records_[i];
        const float w = g == 0 ? rec.w1 : rec.w2;
        if (!ValidW(w)) {
            out_grp.v[0][0] = -1;
            return;
        }
        Corner corners[8];
        BuildRecordCornersShifted(i, g, dx, dy, dz, anchor_c, corners);
        if (corners[anchor_c].idx < 0) {
            out_grp.v[0][0] = -1;
            return;
        }
        int cubeIndex = 0;
        for (int c = 0; c < 8; ++c)
            if (corners[c].sd < 0.0f) cubeIndex |= (1 << c);
        if (cubeIndex == 0 || cubeIndex == 255) {
            out_grp.v[0][0] = -1;
            return;
        }
        const unsigned edges = kEdgeTable[cubeIndex];
        int edgeVert[12];
        for (int e = 0; e < 12; ++e) {
            edgeVert[e] = -1;
            if (!(edges & (1u << e))) continue;
            const int a = kEdgeEnds[e][0], b = kEdgeEnds[e][1];
            edgeVert[e] = (std::fabs(corners[a].sd) < std::fabs(corners[b].sd))
                              ? corners[a].idx
                              : corners[b].idx;
        }
        const short* row = kTriTable[cubeIndex];
        int written = 0;
        for (int k = 0; k + 2 < 16 && written < 3; k += 3) {
            if (row[k] == 255 || row[k + 1] == 255 || row[k + 2] == 255) break;
            if (row[k] < 0 || row[k] > 11 || row[k + 1] < 0 || row[k + 1] > 11 ||
                row[k + 2] < 0 || row[k + 2] > 11)
                break;
            const int v0 = edgeVert[row[k]];
            const int v1 = edgeVert[row[k + 1]];
            const int v2 = edgeVert[row[k + 2]];
            if (v0 < 0 || v1 < 0 || v2 < 0) continue;
            if (v0 == v1 || v0 == v2 || v1 == v2) continue;
            out_grp.v[written][0] = v2;
            out_grp.v[written][1] = v1;
            out_grp.v[written][2] = v0;
            ++written;
        }
        for (int k = written; k < 3; ++k) out_grp.v[k][0] = -1;
    };

    // Pass table in host launch order: region -> {dx, dy, dz, anchor_classic}
    const int regions[4][5] = {
        {1, 0, 0, -1, 7},   // ExtendZ -> ct[n .. 2n-1]
        {2, -1, 0, 0, 2},   // ExtendX -> ct[2n .. 3n-1]
        {3, 0, -1, 0, 0},   // ExtendY -> ct[3n .. 4n-1]
        {0, 0, 0, 0, 3},    // main    -> ct[0 .. n-1]
    };
    for (int p = 0; p < 4; ++p) {
        const int reg = regions[p][0];
        const int dx = regions[p][1], dy = regions[p][2], dz = regions[p][3];
        const int ac = regions[p][4];
        const int base = reg * n;
        for (int i = 0; i < n; ++i) {
            CubeTrianglesSlot& slot = ct_[base + i];
            if (records_[i].key < 1) {
                slot.key = 0;
                continue;
            }
            int32_t x, y, z;
            UnpackCube(records_[i].key, x, y, z);
            const uint64_t ckey = PackCube(x + dx, y + dy, z + dz);
            slot.key = ckey;
            if (ckey < 1) continue;
            eval_cube(i, 0, dx, dy, dz, ac, slot.A);
            eval_cube(i, 1, dx, dy, dz, ac, slot.B);
        }
    }

    // e03 InsertTriCubesKernel (region 0) + e04 InsertTriCubesExtendKernel (regions 1..3)
    // tri_hash_ persists across Construct calls until the next LoadFrame (ResetTriCubesKernel).
    for (int i = 0; i < n; ++i) {
        if (ct_[i].key < 1) continue;
        tri_hash_.emplace(ct_[i].key, i);
    }
    for (int reg = 1; reg <= 3; ++reg) {
        const int base = reg * n;
        for (int i = 0; i < n; ++i) {
            const int idx = base + i;
            if (ct_[idx].key < 1) continue;
            auto it = tri_hash_.find(ct_[idx].key);
            if (it == tri_hash_.end()) {
                tri_hash_.emplace(ct_[idx].key, idx);
            } else {
                CubeTrianglesSlot& dst = ct_[it->second];
                const CubeTrianglesSlot& src = ct_[idx];
                const int oldA = dst.A.count_nonneg();
                const int newA = src.A.count_nonneg();
                if (newA > oldA && newA >= 1) {
                    for (int k = 0; k < newA; ++k)
                        for (int j = 0; j < 3; ++j) dst.A.v[k][j] = src.A.v[k][j];
                }
                const int oldB = dst.B.count_nonneg();
                const int newB = src.B.count_nonneg();
                if (newB > oldB && newB >= 1) {
                    for (int k = 0; k < newB; ++k)
                        for (int j = 0; j < 3; ++j) dst.B.v[k][j] = src.B.v[k][j];
                }
                ct_[idx].key = 0;  // e04 BB4_17: duplicate merged, clear key
            }
        }
    }

    // e04 InsertOccupiedCubeTrianglesKernel + e06 DeleteEmptyCubeTrianglesKernel2
    // Both iterate 0 .. 4*n-1 (0x18076524a shl r8d, 2 -> 0x18076ef90).
    std::vector<bool> dead(tris_.size() / 3, false);
    bool any_dead = false;
    int alloc_counter = int(tris_.size() / 3);
    auto alloc_tri = [&](const int32_t tv[3]) -> int32_t {
        const int id = alloc_counter++;
        if (id < tri_cap) {
            tris_.push_back(tv[0]);
            tris_.push_back(tv[1]);
            tris_.push_back(tv[2]);
            dead.push_back(false);
            return id;
        }
        return -1;
    };

    for (int idx = 0; idx < 4 * n; ++idx) {
        const CubeTrianglesSlot& cs = ct_[idx];
        if (cs.key < 1) continue;
        const bool hasA = (cs.A.v[0][0] >= 0);
        const bool hasB = (cs.B.v[0][0] >= 0);
        if (!hasA && !hasB) continue;
        auto it = occ_cubes_.find(cs.key);
        if (it == occ_cubes_.end()) {
            OccCube oc;
            if (hasA) {
                for (int k = 0; k < 3; ++k) {
                    if (cs.A.v[k][0] >= 0) {
                        const int32_t id = alloc_tri(cs.A.v[k]);
                        if (id >= 0) oc.slotA[k] = id;
                    }
                }
            }
            if (hasB) {
                for (int k = 0; k < 3; ++k) {
                    if (cs.B.v[k][0] >= 0) {
                        const int32_t id = alloc_tri(cs.B.v[k]);
                        if (id >= 0) oc.slotB[k] = id;
                    }
                }
            }
            occ_cubes_.emplace(cs.key, oc);
        } else {
            OccCube& oc = it->second;
            auto update_grp = [&](bool has, const TriGroup& tg, int32_t slots[3]) {
                if (!has) {
                    for (int k = 0; k < 3; ++k) {
                        if (slots[k] >= 0) {
                            dead[size_t(slots[k])] = true;
                            any_dead = true;
                            slots[k] = -1;
                        }
                    }
                } else {
                    for (int k = 0; k < 3; ++k) {
                        if (tg.v[k][0] >= 0) {
                            if (slots[k] >= 0) {
                                tris_[size_t(3 * slots[k] + 0)] = tg.v[k][0];
                                tris_[size_t(3 * slots[k] + 1)] = tg.v[k][1];
                                tris_[size_t(3 * slots[k] + 2)] = tg.v[k][2];
                            } else {
                                const int32_t id = alloc_tri(tg.v[k]);
                                if (id >= 0) slots[k] = id;
                            }
                        } else if (slots[k] >= 0) {
                            dead[size_t(slots[k])] = true;
                            any_dead = true;
                            slots[k] = -1;
                        }
                    }
                }
            };
            update_grp(hasA, cs.A, oc.slotA);
            update_grp(hasB, cs.B, oc.slotB);
        }
    }

    for (int idx = 0; idx < 4 * n; ++idx) {
        const CubeTrianglesSlot& cs = ct_[idx];
        if (cs.key < 1) continue;
        if (cs.A.v[0][0] >= 0 || cs.B.v[0][0] >= 0) continue;
        auto it = occ_cubes_.find(cs.key);
        if (it != occ_cubes_.end()) {
            const OccCube& oc = it->second;
            for (int k = 0; k < 3; ++k) {
                if (oc.slotA[k] >= 0) { dead[size_t(oc.slotA[k])] = true; any_dead = true; }
                if (oc.slotB[k] >= 0) { dead[size_t(oc.slotB[k])] = true; any_dead = true; }
            }
            occ_cubes_.erase(it);
        }
    }

    if (any_dead) CompactTriangles(dead);
    mesh_.vertices = pool_;
    mesh_.indices = tris_;
    if (tri_cap <= TriangleCount()) return 2;  // fd0 step-15 gate
    return 0;
}

void VoxelMC::DeleteCubeTrianglesOnly(const uint64_t* keys, int nkeys) {
    // X2-04 (0x18076cfe0 -> 0x18076d230): e17 DeleteEmptyCubeTrianglesByKeyKernel
    // -> e07 ReSetInvalidTrianglesKernel -> e08 ClearInvalidCubeTrianglePtrsKernel.
    // Releases the requested cubes' HashEntry slots and compacts the triangle array.
    if (!keys || nkeys < 1) return;
    std::vector<bool> dead(tris_.size() / 3, false);
    bool any = false;
    for (int i = 0; i < nkeys; ++i) {
        auto it = occ_cubes_.find(keys[i]);
        if (it == occ_cubes_.end()) continue;
        const OccCube& oc = it->second;
        for (int k = 0; k < 3; ++k) {
            if (oc.slotA[k] >= 0 && size_t(oc.slotA[k]) < dead.size()) dead[size_t(oc.slotA[k])] = true;
            if (oc.slotB[k] >= 0 && size_t(oc.slotB[k]) < dead.size()) dead[size_t(oc.slotB[k])] = true;
        }
        occ_cubes_.erase(it);
        any = true;
    }
    if (!any) return;
    CompactTriangles(dead);
    mesh_.indices = tris_;
}

bool VoxelMC::DeleteCubes(const uint64_t* keys, int nkeys) {
    // 261204 S-GPU (0x18076dc00 -> 0x18076df30 -> 0x18076f2d0 -> 0x18076d850):
    // 1. DeleteVerticesByKeyKernel (e20): flag idxA/idxB as -1, release VertexEntry.
    // 2. CounterVertexLeft (e25) + GetValidIdxsBack (e26) + GetInvalidIdxsFront (e27)
    //    + ReorganizeVertices (e28): swap surviving vertices at >= new_nv into front
    //    holes < new_nv (map[a] = b + 1 for moved vertices, 0 unmoved, -1 deleted).
    // 3. UpdateBucketVertexEntry (e24): remap surviving VertexEntry idxA/idxB.
    // 4. DeleteInvalidTrianglesKernel (e29): scan every HashEntry; if ANY of its 6
    //    triangle slots references a vertex with map[v] < 0, delete the ENTIRE cube
    //    entry; otherwise remap surviving triangle vertex ids in place.
    // 5. ReSetInvalid + GetValidTriangles + ReorganizeTri: compact triangle buffer.
    const int nv = VertexCount();
    if (!keys || nkeys < 1 || nv < 1) return false;
    std::vector<int32_t> flags(size_t(nv), 0);
    bool any = false;
    // 1. DeleteVerticesByKeyKernel (e20) + when grid_ < 0.199999f (0x3e4ccc8a,
    //    0x18076dd74 comiss/seta -> 0x18076e058..0x18076e125) DeleteVerticesOffsetByKeyKernel
    //    (e22) over the 5x5x5 neighborhood dx,dy,dz in [-2, +2].
    constexpr float kFineGridDeleteThreshold = 0.19999899f;  // 0x3e4ccc8a
    const bool expand_5x5x5 = (kFineGridDeleteThreshold > grid_);
    auto erase_key = [&](uint64_t k) {
        auto it = cells_.find(k);
        if (it == cells_.end()) return;
        if (it->second.idxA >= 0 && it->second.idxA < nv) flags[size_t(it->second.idxA)] = -1;
        if (it->second.idxB >= 0 && it->second.idxB < nv) flags[size_t(it->second.idxB)] = -1;
        cells_.erase(it);
        any = true;
    };
    for (int i = 0; i < nkeys; ++i) {
        erase_key(keys[i]);
        if (expand_5x5x5 && keys[i] >= 1) {
            int32_t kx, ky, kz;
            UnpackCube(keys[i], kx, ky, kz);
            for (int dz = -2; dz <= 2; ++dz)
                for (int dy = -2; dy <= 2; ++dy)
                    for (int dx = -2; dx <= 2; ++dx) {
                        if (dx == 0 && dy == 0 && dz == 0) continue;
                        erase_key(PackCube(kx + dx, ky + dy, kz + dz));
                    }
        }
    }
    if (!any) return false;

    int deleted = 0;
    for (int i = 0; i < nv; ++i)
        if (flags[size_t(i)] < 0) ++deleted;
    const int new_nv = nv - deleted;

    std::vector<int32_t> valid_back;
    std::vector<int32_t> invalid_front;
    for (int i = nv - 1; i >= new_nv; --i)
        if (flags[size_t(i)] >= 0) valid_back.push_back(i);
    for (int i = 0; i < new_nv; ++i)
        if (flags[size_t(i)] < 0) invalid_front.push_back(i);

    const size_t nswap = std::min(valid_back.size(), invalid_front.size());
    for (size_t j = 0; j < nswap; ++j) {
        const int32_t a = valid_back[j];
        const int32_t b = invalid_front[j];
        for (int k = 0; k < 3; ++k) {
            pool_[size_t(3 * b + k)] = pool_[size_t(3 * a + k)];
            normals_[size_t(3 * b + k)] = normals_[size_t(3 * a + k)];
        }
        flags[size_t(a)] = b + 1;  // e28 map convention: moved a -> b stores b+1
    }
    pool_.resize(size_t(new_nv) * 3);
    normals_.resize(size_t(new_nv) * 3);

    // e24 UpdateBucketVertexEntry + refresh cached mirrors
    for (auto& kv : cells_) {
        MeshCell& c = kv.second;
        if (c.idxA >= 0 && c.idxA < nv) {
            if (flags[size_t(c.idxA)] >= 1) c.idxA = flags[size_t(c.idxA)] - 1;
            else if (flags[size_t(c.idxA)] < 0) c.idxA = -1;
        }
        if (c.idxB >= 0 && c.idxB < nv) {
            if (flags[size_t(c.idxB)] >= 1) c.idxB = flags[size_t(c.idxB)] - 1;
            else if (flags[size_t(c.idxB)] < 0) c.idxB = -1;
        }
        if (c.idxA >= 0) {
            c.nA[0] = normals_[size_t(3 * c.idxA)]; c.nA[1] = normals_[size_t(3 * c.idxA) + 1];
            c.nA[2] = normals_[size_t(3 * c.idxA) + 2];
            c.posA[0] = pool_[size_t(3 * c.idxA)]; c.posA[1] = pool_[size_t(3 * c.idxA) + 1];
            c.posA[2] = pool_[size_t(3 * c.idxA) + 2];
        }
        if (c.idxB >= 0) {
            c.nB[0] = normals_[size_t(3 * c.idxB)]; c.nB[1] = normals_[size_t(3 * c.idxB) + 1];
            c.nB[2] = normals_[size_t(3 * c.idxB) + 2];
            c.posB[0] = pool_[size_t(3 * c.idxB)]; c.posB[1] = pool_[size_t(3 * c.idxB) + 1];
            c.posB[2] = pool_[size_t(3 * c.idxB) + 2];
        }
    }

    // e29 DeleteInvalidTrianglesKernel: entry-level deletion if any slot hits a deleted vertex
    std::vector<bool> dead(tris_.size() / 3, false);
    bool any_dead = false;
    for (auto it = occ_cubes_.begin(); it != occ_cubes_.end();) {
        OccCube& oc = it->second;
        bool kill = false;
        auto check_slot = [&](int32_t t) {
            if (t < 0 || size_t(t) >= dead.size()) return;
            for (int k = 0; k < 3; ++k) {
                const int32_t v = tris_[size_t(3 * t + k)];
                if (v < 0 || v >= nv || flags[size_t(v)] < 0) { kill = true; return; }
            }
        };
        for (int k = 0; k < 3 && !kill; ++k) check_slot(oc.slotA[k]);
        for (int k = 0; k < 3 && !kill; ++k) check_slot(oc.slotB[k]);
        if (kill) {
            for (int k = 0; k < 3; ++k) {
                if (oc.slotA[k] >= 0 && size_t(oc.slotA[k]) < dead.size()) {
                    dead[size_t(oc.slotA[k])] = true; any_dead = true;
                }
                if (oc.slotB[k] >= 0 && size_t(oc.slotB[k]) < dead.size()) {
                    dead[size_t(oc.slotB[k])] = true; any_dead = true;
                }
            }
            it = occ_cubes_.erase(it);
        } else {
            auto remap_slot = [&](int32_t t) {
                if (t < 0 || size_t(t) >= dead.size()) return;
                for (int k = 0; k < 3; ++k) {
                    int32_t& v = tris_[size_t(3 * t + k)];
                    if (v >= 0 && v < nv && flags[size_t(v)] >= 1) v = flags[size_t(v)] - 1;
                }
            };
            for (int k = 0; k < 3; ++k) remap_slot(oc.slotA[k]);
            for (int k = 0; k < 3; ++k) remap_slot(oc.slotB[k]);
            ++it;
        }
    }
    if (any_dead) CompactTriangles(dead);
    mesh_.vertices = pool_;
    mesh_.indices = tris_;
    return true;
}

}  // namespace im
