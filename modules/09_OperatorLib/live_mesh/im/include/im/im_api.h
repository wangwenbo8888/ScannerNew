// im_api.h -- exported interface of the InstantMesh_vc140u rebuild.
// R1 (261110): signatures aligned to the 5.5 pseudocode evidence.
// R2 (261111): full 23-export table re-verified against the DLL export
// directory (PE names read from the binary); six signatures corrected:
//   Initialize            ?Initialize@@QEAA_NAEBM@Z    bool(const float&)
//   SetTriangleMemoryGPU  ?...QEAA_NPEAX0H0H@Z         bool(void*,void*,int,void*,int)
//   GetMaxTVNum           ?...QEAAXAEB_K0AEAH1@Z       void(const u64&,const u64&,int&,int&)
//   ResetDisplayTriangles ?...QEAAXP6AXHH@Z@Z          void(cb) [cb(0,0) at end]
//   ConstructAndUpdateTriangles ?...QEAAHXZ            int() [fd0 codes]
//   CopyData2CPU/GPU      ?...QEAAHXZ                  int() [added]
#pragma once

#include <cstdint>

#ifdef _WIN32
#  define IM_EXPORT __declspec(dllexport)
#else
#  define IM_EXPORT __attribute__((visibility("default")))
#endif

typedef void (*ImProgressCb)(int round, int triangle_count);

class IM_EXPORT ZGAPI_InstantMesh {
public:
    ZGAPI_InstantMesh();
    ~ZGAPI_InstantMesh();
    ZGAPI_InstantMesh& operator=(const ZGAPI_InstantMesh&);

    bool Initialize(const float& grid_size);   // default grid 0.5 in ctor
    float GetGridSize();
    void Release();

    void AllocTriangleMemoryGPU(int capacity);  // triangle buffer capacity
    // 261204 S-GPU (RigelScan 0x140834ec0 + export 0x180765430 -> FUN_18076fa00):
    // the software passes (&indexBufferId, &normalBufferId, triCap*12,
    // &positionBufferId, vtxCap*12); the 5th argument / 12 is stored at
    // impl+0xEC (triangle gate / GetMaxTriangleNum), the 3rd / 12 at impl+0xF0
    // (vertex gate). Parameter names below keep the historical order:
    // arg1/arg2/arg4 are pointers to the three GL buffer ids (ignored on CPU,
    // D-2), arg3 = impl+0xF0*12 (vertex capacity bytes),
    // arg5 = impl+0xEC*12 (triangle capacity bytes).
    bool SetTriangleMemoryGPU(void* vbo, void* ibo, int vbo_bytes,
                              void* cbo, int ibo_bytes);  // GL interop face
    int GetMaxTriangleNum();
    int GetMaxFrameCubeNum();
    // Memory-budgeted capacity estimate (0x180764e50): RigelScan calls it with
    // t = free - 0.2*total VRAM bytes and v = 200000; a = (t - 696*v -
    // 83794340 - 136314880)/1300000*10000 (0 when not positive), b = a*11/10;
    // v also fixes the per-frame cube capacity (impl+0x04) and a/2 the hash
    // bucket budget (impl+0x08 -> c_hashParams via cudaMemcpyToSymbol at 0x18076c996).
    void GetMaxTVNum(const uint64_t& t, const uint64_t& v, int& a, int& b);
    int GetRealTriangleNum();             // min(raw, capacity)
    int GetVertexPointNum();              // min(raw, capacity)

    /// Per-frame entry: n voxel points at 48 B each (layout per PTX/doc).
    /// Stages the frame only (memcpy + voxel-key hash reset/insert +
    /// ClearDumpCubes + ResetTriCubes -- 0x180765570 body); the meshing
    /// itself runs in ConstructAndUpdateTriangles (FUN_180764fd0).
    /// Error codes: 1 impl null (never here); -1 null/n<1; -2 copy;
    /// -10/-14/-20 kernel families; 0 on success.
    int InsertFramePoints(const void* points48b, int n);

    /// Meshing pipeline (FUN_180764fd0): Blur -> InterpSD+ResetSD ->
    /// InsertFramePointsKernel -> FindNeighbors(+Ext) -> MC(+Ext).
    /// Returns 0 ok; 1 vertex-capacity gate; 2 triangle-capacity gate;
    /// -100..-1300 kernel families; -10000 impl null.
    int ConstructAndUpdateTriangles();

    /// cb(user_tag, current triangle count); returns the triangle count.
    int UpdateDisplayTriangles(int tag, ImProgressCb cb);
    void ResetDisplayTriangles(ImProgressCb cb);

    /// Batch cube-key delete: nkeys keys; *out_triangles = triangle count
    /// after the re-dig; return value = vertex count (impl+0xdc side).
    int DeleteCubeTrisByKey(const uint64_t* keys, const int& nkeys,
                            int& out_triangles, bool with_vertices);

    /// Copy out (0x18076ebf0): indices (int3, nTri = return value) FIRST,
    /// vertices (float3, *count = min(vtx_count, vtx_cap)) SECOND.
    int GetTrianglesCPU(void* indices, void* vertices, int& count);

    /// Host<->host buffer migration faces (FUN_18076cbc0 / FUN_18076ce00):
    /// on CPU both are state transitions; 0 ok, -4 when unallocated.
    int CopyData2CPU();
    int CopyData2GPU();

    /// Write ./instant_mesh.obj (fixed name; v rows expanded 3 per
    /// triangle, f rows sequential 1-based -- OBJ writer FUN_180764810).
    void SaveInstantMesh();

    /// Benchmark entry: load the text point file, run the pipeline 10
    /// rounds (callback rounds are 1001..1010, raw +0xd8 count), report
    /// per round. Per source the thread re-formats a per-round file name
    /// (VoxelPoint%d.txt pattern); the rebuild reloads the one file.
    void RunInstantMesh(const char* path, ImProgressCb cb);

    void autoclassinit2(unsigned int size);

private:
    void* m_impl;
};
