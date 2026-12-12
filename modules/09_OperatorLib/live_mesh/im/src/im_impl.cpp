// im_impl.cpp -- exported members of ZGAPI_InstantMesh, R2 rewrite
// (261111). Frame staging (InsertFramePoints) and meshing
// (ConstructAndUpdateTriangles) are now split exactly as in the source:
// the export 0x180765570 stages the frame (memcpy + hash maintenance)
// while 0x180765590 -> FUN_180764fd0 runs Blur/InterpSD/Insert/
// FindNeighbors/MC. Interface signatures follow the 23-entry DLL export
// table (see im_api.h).
#include "im/im_api.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "im_core.h"

namespace {

struct Impl {
    float grid = 0.5f;        // ctor default 0x3f000000 (evidenced)
    int frame_cap = 500000;   // Impl+0x04/+0x14 family: max frame points
                              // (bench thread allocates 24M/48B = 500k)
    int tri_cap = 0;          // triangle buffer capacity (Alloc face)
    int tri_count = 0;        // +0xd8
    int vtx_count = 0;        // +0xdc
    int tri_cap2 = INT_MAX;   // +0xec (min partner of +0xd8)
    int vtx_cap2 = INT_MAX;   // +0xf0 (min partner of +0xdc)
    int maxtv_slot04 = 0;     // impl+0x04 scratch of GetMaxTVNum (D-17)
    int maxtv_slot08 = 0;     // impl+0x08 scratch of GetMaxTVNum (D-17)
    bool allocated = false;   // Initialize/FUN_18076a440 allocation face
    im::VoxelMC mc{0.5f};
};

Impl* P(void* p) { return static_cast<Impl*>(p); }
const Impl* PC(const void* p) { return static_cast<const Impl*>(p); }

int ClampMin(int v, int cap) { return cap < v ? cap : v; }

}  // namespace

ZGAPI_InstantMesh::ZGAPI_InstantMesh() : m_impl(new Impl()) {}
ZGAPI_InstantMesh::~ZGAPI_InstantMesh() { delete P(m_impl); }
ZGAPI_InstantMesh& ZGAPI_InstantMesh::operator=(const ZGAPI_InstantMesh&) {
    return *this;
}
void ZGAPI_InstantMesh::autoclassinit2(unsigned int) {}

bool ZGAPI_InstantMesh::Initialize(const float& grid_size) {
    // FUN_180764f10: grid stored at +0x00, hash structure (re)built at
    // capacity Impl+0x04, then construct params {n/5, 10, 10, 3, 20}.
    // The HASP licence check at the head (FUN_1807645e0, exit(0) on
    // failure) is NOT replicated (D-4, authorization domain).
    // Export 0x1807653f0: returns false only for a null impl.
    Impl* im = P(m_impl);
    im->grid = grid_size;
    im->mc = im::VoxelMC(grid_size);
    im->allocated = true;
    return true;
}

float ZGAPI_InstantMesh::GetGridSize() { return PC(m_impl)->grid; }

void ZGAPI_InstantMesh::Release() {
    // 0x180765400: frees device buffers; the impl object survives and
    // InsertFramePoints keeps its code path (no "uninitialized" flip)
    Impl* im = P(m_impl);
    im->mc.Reset();
    im->tri_count = 0;
    im->vtx_count = 0;
}

void ZGAPI_InstantMesh::AllocTriangleMemoryGPU(int capacity) {
    // void(int) -> export 0x1807654c0 -> FUN_18076c600(sub, capacity):
    //   sub+0x7c = impl+0xEC = capacity          (triangle cap)
    //   sub+0x80 = impl+0xF0 = capacity*6/5      (VERTEX cap -- X1-07)
    // and the export tail stores an 8-byte zero at impl+0xd8, clearing
    // BOTH counters (+0xd8 triangles AND +0xdc vertices -- X1-07: the
    // previous rebuild only reset the triangle counter).
    Impl* im = P(m_impl);
    im->tri_cap = capacity;
    im->tri_cap2 = capacity;
    im->vtx_cap2 = (capacity * 6) / 5;
    im->tri_count = 0;
    im->vtx_count = 0;
}

bool ZGAPI_InstantMesh::SetTriangleMemoryGPU(void* vbo, void* ibo,
                                             int vbo_bytes, void* cbo,
                                             int ibo_bytes) {
    // GL interop face (D-2: CPU-buffer equivalent), export 0x180765430 ->
    // FUN_18076fa00(sub, param_6/12, param_4/12):
    //   sub+0x7c = impl+0xEC = ibo_bytes/12  (triangle cap; this is also
    //                                          what GetMaxTriangleNum
    //                                          returns -- byte-verified
    //                                          "mov eax,[rax+0xEC]")
    //   sub+0x80 = impl+0xF0 = vbo_bytes/12  (VERTEX cap -- X1-07: the
    //                                          min partner of +0xdc that
    //                                          the old rebuild never set)
    // Export returns bool (0x180765430).
    (void)cbo;
    Impl* im = P(m_impl);
    im->tri_cap = ibo_bytes / 12;
    im->tri_cap2 = ibo_bytes / 12;
    im->vtx_cap2 = vbo_bytes / 12;
    (void)vbo;
    (void)ibo;
    return true;
}

int ZGAPI_InstantMesh::GetMaxTriangleNum() { return PC(m_impl)->tri_cap; }
int ZGAPI_InstantMesh::GetMaxFrameCubeNum() {
    return im::kHashResetCapacity;  // 100000 bucket count
}
void ZGAPI_InstantMesh::GetMaxTVNum(const uint64_t& t, const uint64_t& v,
                                    int& a, int& b) {
    // R4 correction of the R3-2 constants (radare2 + BigInt numeric proof):
    // export 0x1807653e0 -> forwarder 0x180764e50, MEMORY-BUDGETED estimate.
    // Disassembly (0x180764e50, byte-level):
    //   a = b = 0 unconditionally; impl+0x08 = 0;
    //   if (*t != 0 && *v != 0)             <- VALUE test (cmp qword [rdx],rax)
    //     impl+0x04 = (u32)*v;
    //     used = 696*(u32)*v + 83'794'340   (FUN_18076a3f0 = 696v + 20*0x3FEE15)
    //     rem  = *t - used - 136'314'880 (sub rcx, 0x8200000);
    //     if (rem > 0):
    //       q = rem / 1'300'000   (imul 0x339f48b36adaed95; sar 0x12 -- magic
    //                               verified against 8 numeric probes = /1.3e6,
    //                               NOT /100000 as R3 recorded; Ghidra pseudocode
    //                               line "/ 1300000" was CORRECT)
    //       a = q*10000 (imul 0x2710); b = (a*11)/10 (imul 0xb; 0x66666667 magic)
    //       impl+0x08 = a/2 (cdq;sub;sar 1);
    // R4-1: divisor 100000 -> 1300000; R4-2: null test on VALUES not refs.
    Impl* im = P(m_impl);
    a = 0;
    b = 0;
    im->maxtv_slot08 = 0;
    if (t == 0 || v == 0) return;           // reference-null guard (CPU side)
    if (t != 0ull && v != 0ull) {           // source: *t != 0 && *v != 0
        im->maxtv_slot04 = static_cast<int>(static_cast<uint32_t>(v));
        const uint64_t used =
            696ull * static_cast<uint32_t>(v) + 83794340ull;
        const int64_t rem = static_cast<int64_t>(t) - static_cast<int64_t>(used) -
                            0x8200000ll;
        if (rem > 0) {
            const int64_t q = rem / 1300000;
            a = static_cast<int>(q * 10000);
            b = static_cast<int>((static_cast<int64_t>(a) * 11) / 10);
            im->maxtv_slot08 = a / 2;
        }
    }
}

int ZGAPI_InstantMesh::GetRealTriangleNum() {
    const Impl* im = PC(m_impl);
    return ClampMin(im->tri_count, im->tri_cap2);  // min(+0xd8, +0xec)
}
int ZGAPI_InstantMesh::GetVertexPointNum() {
    const Impl* im = PC(m_impl);
    return ClampMin(im->vtx_count, im->vtx_cap2);  // min(+0xdc, +0xf0)
}

int ZGAPI_InstantMesh::InsertFramePoints(const void* points48b, int n) {
    // 0x180765570 / FUN_18076a790: frame staging only.
    //   [impl+0x150] = n (before the arg checks); impl null -> 1;
    //   bad args/n<1 -> -1 (after zeroing the frame count at +0x18);
    //   n <- min(n, Impl+0x14); memcpy n*0x30; ResetRemoveDumpHashBucket
    //   (100000 buckets) -> InsertCubeKeys -> ClearDumpCubes ->
    //   ResetTriCubes. NO meshing (that is ConstructAndUpdateTriangles).
    Impl* im = P(m_impl);
    // 0x18076a8b1: bad args / n<1 only zero the frame count (+0x18) -> the
    // previously staged frame is no longer live; no staging, no ResetTriCubes.
    if (!points48b || n < 1) {
        im->mc.LoadFrame(nullptr, 0);
        return -1;
    }
    const int capped = im->frame_cap < n ? im->frame_cap : n;
    im->mc.LoadFrame(static_cast<const im::PointRecord*>(points48b), capped);
    return 0;
}

int ZGAPI_InstantMesh::ConstructAndUpdateTriangles() {
    // 0x180765590 -> FUN_180764fd0: the meshing pipeline with its
    // evidenced return codes (1 = vertex capacity gate, 2 = triangle
    // capacity gate; -100..-1300 CUDA families have no CPU analog).
    Impl* im = P(m_impl);
    const int rc = im->mc.Construct(im->vtx_cap2, im->tri_cap2);
    // X1-07: on the device +0xdc (vertex count) is read back from the
    // allocation cursor DURING FUN_18076ed10, i.e. BEFORE the fd0 step-4
    // vertex gate reads it -- the mirror is unconditional. +0xd8 (tri
    // count) is only refreshed by the MC/counter stages; when the vertex
    // gate fires (rc 1) MC never ran and TriangleCount() still reports
    // the PREVIOUS mesh, which is exactly the untouched +0xd8.
    im->tri_count = im->mc.TriangleCount();
    im->vtx_count = im->mc.VertexCount();
    return rc;
}

int ZGAPI_InstantMesh::UpdateDisplayTriangles(int tag, ImProgressCb cb) {
    // cb(param_2, +0xd8); returns +0xd8 (0x180765650); impl null -> 0
    const Impl* im = PC(m_impl);
    const int tris = im->tri_count;
    if (cb) cb(tag, tris);
    return tris;
}

void ZGAPI_InstantMesh::ResetDisplayTriangles(ImProgressCb cb) {
    // R5 correction of the R4-3 scope: 0x180765690 -> FUN_18076f640(
    // impl+0x70) launches ResetTriHashEntry + ResetVertexCounter +
    // ResetVertexHash (R4 recorded ResetCubeVertices -- the registration
    // table L38 binds the 2-arg stub 0x18076f6b0 launched by FUN_18076ff30
    // to _Z21ResetVertexHashKernelP11VertexEntryi instead). ResetVertexHash
    // wipes the cross-frame VertexEntry bucket store (+0x48, 16B entries
    // key=0/idxA/B=-1), the bucket counters (+0x50) and the allocation
    // cursor (+0x58); plus the 4-byte cudaMemset and the MC sub-object
    // +0x68 slot. Cells/pool do NOT survive -- the staged frame records
    // (VoxelPoint array) and the load-side key hash do; the next Construct
    // rebuilds from them. Tail call cb(0,0) when non-null.
    Impl* im = P(m_impl);
    im->mc.ResetDisplay();
    im->tri_count = 0;
    im->vtx_count = 0;
    if (cb) cb(0, 0);
}

int ZGAPI_InstantMesh::DeleteCubeTrisByKey(const uint64_t* keys,
                                           const int& nkeys,
                                           int& out_triangles, bool with_vertices) {
    // 0x1807655b0, X2-04 re-derivation (overturns the X1-07 bool==0
    // "count-only query" reading; the earlier R1 F-12 "count check" is
    // doubly wrong):
    //  bool==0 (triangles only): the cfe0 chain DELETES the requested
    //    cubes' triangles (e17 entry inactivation + id collection, e07
    //    zeroing, e08 compaction + global-count correction); its tail
    //    reads the device global triangle counter back into +0xd8 and
    //    returns it, so *out = the POST-DELETE triangle count. Bad args
    //    (keys==0 || n<1) return the +0xd8 mirror WITHOUT deleting.
    //    cfe0's negative CUDA error codes (-1..-8) pass through the
    //    export's "js" check raw (no CPU analog); the export then returns
    //    min(+0xdc, +0xf0) -- the vertex side is untouched by this path.
    //  bool==1 (re-dig): *out = +0xd8 first; early-out (keys==0 ||
    //    n < 1 || +0xdc < 1) returns the RAW +0xdc; the df30/f2d0/d850
    //    chain rebuilds and the tail sets *out = +0xd8 and returns the
    //    RAW +0xdc -- the min() clamp belongs to the bool==0 path only.
    Impl* im = P(m_impl);
    if (!with_vertices) {
        if (!keys || nkeys < 1) {
            // cfe0 head (0x76d214 "mov eax,[rcx+0x68]"): +0xd8 mirror
            out_triangles = im->tri_count;
        } else {
            im->mc.DeleteCubeTrianglesOnly(keys, nkeys);
            // cfe0 tail: *(sub+0x00) device counter -> +0xd8, returned
            im->tri_count = im->mc.TriangleCount();
            out_triangles = im->tri_count;
        }
        return ClampMin(im->vtx_count, im->vtx_cap2);
    }
    out_triangles = im->tri_count;
    if (!keys || nkeys < 1 || im->vtx_count < 1) return im->vtx_count;
    // 261204 S-GPU (0x18076dc00 -> 0x18076df30 -> 0x18076f2d0 -> 0x18076d850):
    // Surgical vertex deletion + swap-compaction + entry-level invalid-triangle
    // deletion + triangle compaction. Original does NOT re-run Construct().
    im->mc.DeleteCubes(keys, nkeys);
    im->tri_count = im->mc.TriangleCount();
    im->vtx_count = im->mc.VertexCount();
    out_triangles = im->tri_count;
    return im->vtx_count;  // raw +0xdc (X1-07: no clamp on this path)
}

int ZGAPI_InstantMesh::GetTrianglesCPU(void* indices, void* vertices,
                                       int& count) {
    // 261204 S-GPU (0x18076ebf0 exact arg order):
    //   arg 1 = indices (int3, nTri = +0x68 slots copied first at 0x18076ec30)
    //   arg 2 = vertices (float3, *count = min(+0x58, +0x80) copied second at 0x18076ecaf)
    //   return = +0x68 (tri_count); if !indices || tri_count==0 || !vertices -> count=0.
    const Impl* im = PC(m_impl);
    const auto& m = im->mc.mesh();
    count = 0;
    const int ntri = im->tri_count;
    if (!indices || ntri <= 0 || !vertices) return ntri;
    const int avail_idx = int(m.indices.size());
    const int copy_idx = std::min(ntri * 3, avail_idx);
    if (copy_idx > 0) {
        std::memcpy(indices, m.indices.data(), size_t(copy_idx) * sizeof(int32_t));
    }
    const int nv = ClampMin(im->vtx_count, im->vtx_cap2);
    const int nv_avail = int(m.vertices.size() / 3);
    const int nv_copy = std::min(nv, nv_avail);
    if (nv_copy > 0) {
        std::memcpy(vertices, m.vertices.data(), size_t(nv_copy) * 3 * sizeof(float));
    }
    count = nv;
    return ntri;
}

int ZGAPI_InstantMesh::CopyData2CPU() {
    // 0x1807656d0 -> FUN_18076cbc0: device buffers -> host (alloc 0x28-
    // stride and 0x10-stride host arrays, cudaMemcpy D2H, cudaFree).
    // CPU rebuild: data already resident -> state transition only.
    // Return codes: 0 ok / -4 when either buffer is unallocated.
    return PC(m_impl)->allocated ? 0 : -4;
}

int ZGAPI_InstantMesh::CopyData2GPU() {
    // 0x1807656f0 -> FUN_18076ce00: host -> device mirror of the above.
    return PC(m_impl)->allocated ? 0 : -4;
}

void ZGAPI_InstantMesh::SaveInstantMesh() {
    // FUN_180764810: fixed ./instant_mesh.obj; header comments; vertex
    // count line = nTri*3; triangle count line = nTri; per triangle 3 "v"
    // rows expanded from the index triple; trailing "f i-1 i i+1" rows
    // sequential 1-based; invalid indices logged+skipped.
    const Impl* im = PC(m_impl);
    const auto& m = im->mc.mesh();
    const int ntri = im->tri_count;
    const int ntri_cap = ClampMin(ntri, im->tri_cap2);
    FILE* fp = std::fopen("instant_mesh.obj", "w");
    if (!fp) return;
    std::fprintf(fp, "# InstantMesh\n# vertex count: %d\n# triangle count: %d\n",
                 ntri_cap * 3, ntri_cap);
    for (int i = 0; i < ntri_cap; ++i) {
        if (3 * i + 2 >= int(m.indices.size())) continue;
        const int a = m.indices[3 * i], b = m.indices[3 * i + 1],
                  c = m.indices[3 * i + 2];
        if (a < 0 || b < 0 || c < 0) continue;  // logged+skipped (evidenced)
        for (int v = 0; v < 3; ++v) {
            const int id = (v == 0) ? a : (v == 1) ? b : c;
            std::fprintf(fp, "v %g %g %g\n", m.vertices[3 * id],
                         m.vertices[3 * id + 1], m.vertices[3 * id + 2]);
        }
    }
    for (int i = 1; i <= ntri_cap; ++i)
        std::fprintf(fp, "f %d %d %d\n", 3 * i - 2, 3 * i - 1, 3 * i);
    std::fclose(fp);
}

void ZGAPI_InstantMesh::RunInstantMesh(const char* path, ImProgressCb cb) {
    // 0x180765810 + thread body 0x180765960: load text points (fscanf
    // "%lld" + "%f %f %f %f" + "%f %f" per record, 11 fields), 10 timed
    // rounds: per round FUN_18076a790 (staging) + FUN_180764fd0
    // (meshing), then cb(round, raw +0xd8 count). Rounds 1001..1010.
    Impl* im = P(m_impl);
    if (!path) return;
    FILE* fp = std::fopen(path, "r");
    if (!fp) return;
    std::vector<im::PointRecord> pts;
    im::PointRecord r{};
    while (true) {
        long long k = 0;  // source format string is %lld (RVA 0x8e4a54)
        float f[10];
        if (std::fscanf(fp, "%lld %f %f %f %f %f %f %f %f %f %f", &k,
                        &f[0], &f[1], &f[2], &f[3], &f[4], &f[5], &f[6],
                        &f[7], &f[8], &f[9]) != 11)
            break;
        r.key = uint64_t(k);
        r.w1 = f[0]; r.n1[0] = f[1]; r.n1[1] = f[2]; r.n1[2] = f[3];
        r.s = f[4];
        r.w2 = f[5]; r.n2[0] = f[6]; r.n2[1] = f[7]; r.n2[2] = f[8];
        r.t = f[9];
        pts.push_back(r);
    }
    std::fclose(fp);
    // X1-07 (FUN_180765960 thread body, lines 103-113): the benchmark
    // thread re-initializes with grid 0x3f000000 (0.5f) and runs the
    // f640 reset chain (ResetTriHashEntry + ResetVertexCounter +
    // ResetVertexHash) ONCE before the rounds -- the benchmark starts
    // from a clean display state on a 0.5 grid regardless of the
    // object's earlier configuration.
    {
        float bench_grid = 0.5f;
        Initialize(bench_grid);
        ResetDisplayTriangles(nullptr);
    }
    for (int round = 1001; round <= 1001 + im::kBenchmarkRounds - 1; ++round) {
        InsertFramePoints(pts.data(), int(pts.size()));
        ConstructAndUpdateTriangles();
        if (cb) cb(round, P(m_impl)->tri_count);  // raw +0xd8 (unclamped)
    }
}
