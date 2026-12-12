// im_core.h -- CPU-equivalent of the InstantMeshGPU pipeline, re-derived
// from CUDA PTX (R1 261110) and RESTRUCTURED to the evidenced host pipeline
// (R2 261111). The device work is driven by two host functions:
//   InsertFramePoints (0x180765570 / FUN_18076a790 body)  -- frame staging:
//     memcpy 48B records, ResetRemoveDumpHashBucket(100000),
//     InsertCubeKeys (voxel-key hash), ClearDumpCubes, ResetTriCubes.
//     NO meshing here.
//   ConstructAndUpdateTriangles (0x180765590 -> FUN_180764fd0) -- meshing:
//     1 BlurVoxelPoints   (6 face neighbours, facing-dot pick, 0.5 weight,
//                          normals only, then normalize)
//     2 InterpSD + ResetSD (TSDF interp, out[] copied back into w1/w2)
//     3 InsertFramePointsKernel (VertexEntry slots, positions, gates)
//       [capacity gate -> return 1]
//     4 FindNeighbors(+Extend X/Y/Z) corner fill (origin-cell vertices,
//       facing gates 1e-6 / 0.1, +-1e6 extrapolation fallback)
//       interleaved with MarchingCubesShortVExtend passes (GPU partitioning)
//     5 MarchingCubesShortVKernel (classic tables, iso=0, ShortV snap,
//       TWO cubes per record: group A slots 0..7 and group B slots 8..15,
//       <= 3 triangles each, reversed winding, degenerate rejection)
//       [capacity gate -> return 2]
//     6 InsertTriCubes(+Extend) merge by key, InsertOccupiedCubeTriangles
//       (persistent cube -> triangle-slot store), DeleteEmptyCubeTriangles2,
//       triangle compaction. State survives frames (261204 S-GPU; see the
//       block comment at the top of im_core.cpp).
#pragma once

#include <map>
#include <vector>

#include "im/im_types.h"

namespace im {

struct MeshBuffers {
    std::vector<float> vertices;    // float3 pool (global vertex array)
    std::vector<int32_t> indices;   // int3 triangles (vertex ids)
};

// VertexEntry equivalent -- one mesh cell, persistent across frames until
// Release/Reset (the device hash is never cleared by the frame path).
struct MeshCell {
    int32_t idxA = -1, idxB = -1;   // vertex pool slots (per group)
    bool created = false;           // entry exists in the VertexEntry hash
    float nA[3] = {0, 0, 0};        // insert-time normals (arrays on device)
    float nB[3] = {0, 0, 0};
    float posA[3] = {0, 0, 0};      // insert-time positions
    float posB[3] = {0, 0, 0};
};

class VoxelMC {
public:
    explicit VoxelMC(float grid) : grid_(grid) {}

    void Reset();                    // full state clear (Release face)
    // R5 (0x180765690 semantics, correcting R4-3): ResetDisplayTriangles
    // launches ResetTriHashEntry + ResetVertexCounter + ResetVertexHash
    // (registration-table binding, R4's "ResetCubeVertices" was a param-
    // count guess that lost to the stub->name table). ResetVertexHash
    // clears the CROSS-FRAME VertexEntry bucket store (key=0/idx=-1), the
    // bucket counters and the allocation cursor, so cells do NOT survive.
    // The staged frame records and the load-side key hash DO survive; the
    // next Construct re-inserts and rebuilds the mesh from them.
    void ResetDisplay();             // clears cells+pool+tri display side

    // ---- frame staging (exported InsertFramePoints semantics) ----
    // Keeps a mutable copy of the 48B records + the frame voxel-key map
    // (first record per key wins, like the bucket scan of InsertCubeKeys).
    void LoadFrame(const PointRecord* pts, int n);

    // ---- meshing (ConstructAndUpdateTriangles semantics) ----
    // Returns 0 ok; 1 = vertex capacity reached (meshing skipped);
    // 2 = triangle capacity reached (post-run gate of fd0).
    int Construct(int vtx_cap, int tri_cap);

    // stage helpers (unit-test surface, source-faithful)
    void Blur();                     // normals only, 6 face neighbours
    void InterpSD();                 // TSDF interp, writes sd into record w
    void InsertIntoMesh(int vtx_cap);// VertexEntry + pool + positions
    struct Corner {
        float sd = 0.f;
        int32_t idx = -1;
        float n[3] = {0, 0, 0};
    };
    // group g corner data of record i (FindNeighbors model): fills 8
    // corners in CLASSIC table order -- corner c3 = the own vertex, every
    // other corner c is fed by the mesh cell at own + kCornerOff[c]
    void BuildRecordCorners(int rec, int g, Corner out[8]) const;
    // 261204 S-GPU: generalized shifted-origin corner fill for ExtendZ/X/Y passes
    // (0x1807650a0..0x18076521a: passes (0,0,0,c=3), (0,0,-1,c=7), (-1,0,0,c=2), (0,-1,0,c=0))
    void BuildRecordCornersShifted(int rec, int g, int dx, int dy, int dz,
                                   int anchor_classic, Corner out[8]) const;
    // emit the triangles of one record (two MC cubes); appends to tris_
    void EmitRecordMC(int rec);

    bool DeleteCubes(const uint64_t* keys, int nkeys);  // cell removal

    // X2-04 (re-derivation of the 0x1807655b0 bool==0 face): cfe0 ->
    // d230 launches e17 DeleteEmptyCubeTrianglesByKeyKernel (per requested
    // key: inactivates the cube's tri-hash entry -- key=0, count=-2, 5
    // slots=-3 -- and collects the deleted triangle ids), e07
    // ReSetInvalidTrianglesKernel zeroes those triangles, then e08
    // ClearInvalidCubeTrianglePtrsKernel (single thread) subtracts the
    // deleted count from the GLOBAL triangle counter, tail-fills the holes
    // and remaps the hash slots. cfe0's tail reads the global counter back
    // into +0xd8 and RETURNS it -- so bool==0 is a DELETE-triangles op
    // (vertices/cells untouched), *out = post-delete triangle count. Miss
    // keys and already-inactivated entries are no-ops; the e17 param_6
    // scratch buffer cfe0 mallocs is a dead parameter (never read by the
    // kernel). X1-07's "count-only query" reading is overturned.
    void DeleteCubeTrianglesOnly(const uint64_t* keys, int nkeys);

    int TriangleCount() const { return int(tris_.size() / 3); }
    int VertexCount() const { return int(pool_.size() / 3); }
    const MeshBuffers& mesh() const { return mesh_; }
    int MeshCellCount() const { return int(cells_.size()); }
    int FrameCount() const { return int(records_.size()); }
    const PointRecord& Record(int i) const { return records_[i]; }
    const std::vector<PointRecord>& records() const { return records_; }
    const MeshCell* FindCell(uint64_t key) const;

    float Grid() const { return grid_; }

private:
    float grid_;
    std::vector<PointRecord> records_;        // staged frame (mutable copy)
    std::map<uint64_t, int> frame_hash_;      // key -> record idx (first wins)
    std::map<uint64_t, MeshCell> cells_;      // VertexEntry store (persistent)
    std::vector<float> pool_;                 // vertex position array
    std::vector<float> normals_;              // normal array (insert-time)
    MeshBuffers mesh_;
    std::vector<int32_t> tris_;

    // 261204 S-GPU: persistent CubeTriangles (4*N slots, alloc 0x18076a440)
    // and persistent HashEntry occupied-cube store (0x18076ef90 / e04 / e06 / e29)
    struct TriGroup {
        int32_t v[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
        int count_nonneg() const {
            return (v[0][0] >= 0 ? 1 : 0) + (v[1][0] >= 0 ? 1 : 0) +
                   (v[2][0] >= 0 ? 1 : 0);
        }
    };
    struct CubeTrianglesSlot {
        uint64_t key = 0;
        TriGroup A;
        TriGroup B;
    };
    struct OccCube {
        int32_t slotA[3] = {-1, -1, -1};
        int32_t slotB[3] = {-1, -1, -1};
    };
    std::vector<CubeTrianglesSlot> ct_;
    std::map<uint64_t, int> tri_hash_;        // Reset only in Reset()/LoadFrame() (ResetTriCubesKernel in a790)
    std::map<uint64_t, OccCube> occ_cubes_;

    void CompactTriangles(const std::vector<bool>& dead);
};

// Paul Bourke style tables extracted VERBATIM from the device copy
// embedded in the DLL's PTX (edgeTableDev[1024]/triTableDev[16384]);
// R2 verified: both tables equal the first-principles classic tables
// (edge table derived from corner signs: 256/256 identical).
extern const unsigned short kEdgeTable[256];
extern const short kTriTable[256][16];

}  // namespace im
