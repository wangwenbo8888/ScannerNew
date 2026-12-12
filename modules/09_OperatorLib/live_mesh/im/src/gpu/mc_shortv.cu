// mc_shortv.cu -- clean-room reimplementation of e09/e10
// (MarchingCubesShortVKernel / MarchingCubesShortVExtendKernel;
// 261207 decode in docs/gpu_decode_mc_shortv.md).
//
// "ShortV" = snap-to-nearest-corner marching cubes: a crossing edge takes
// the global vertex id of its endpoint whose |sd| is SMALLER (no edge
// interpolation). Corner-bit order, edge/corner pairs, reversed int3
// stores, 3-triangles-per-group cap and -1 padding all follow the PTX.
//
// Device tables (edgeTableDev[256] u32 / triTableDev[256][16] i32) are
// byte-identical to the DLL's embedded tables (im_mc_tables.cpp verbatim
// extract); host wiring cudaMemcpyToSymbol's them at init.
#include "im_gpu_types.h"
#include <cstdio>

namespace imgpu {

__device__ __constant__ unsigned int edgeTableDev[256];
__device__ __constant__ int triTableDev[256][16];

namespace {

// slot (CubeVertex entry) -> geometric offset within the cube
// (PTX-verified: e12 walk table)
struct Off { int x, y, z; };
__device__ constexpr Off kSlotOff[8] = {{0, 0, 0}, {0, 1, 0}, {1, 1, 0}, {1, 0, 0},
                             {0, 0, 1}, {0, 1, 1}, {1, 1, 1}, {1, 0, 1}};
// corner bit order: slot1->1, 2->2, 3->4, 0->8, 5->16, 6->32, 7->64, 4->128
__device__ constexpr int kSlotBit[8] = {8, 1, 2, 4, 128, 16, 32, 64};
// edge -> the two candidate slots (pick smaller |sd|)
__device__ constexpr int kEdgeEnds[12][2] = {{1, 2}, {2, 3}, {3, 0},  {0, 1},
                                  {5, 6}, {6, 7}, {7, 4},  {4, 5},
                                  {1, 5}, {2, 6}, {3, 7},  {0, 4}};

// PTX gates are setp.geu.f32: w >= 1e6 OR unordered (NaN) -> skip group.
__device__ __forceinline__ bool WGateHit(float w) {
    return (w >= 1000000.0f) || (w != w);
}

__device__ __forceinline__ int CaseBits(const CubeVertex* block) {
    int c = 0;
#pragma unroll
    for (int s = 0; s < 8; ++s)
        if (block[s].sd < 0.0f) c |= kSlotBit[s];
    return c;
}

__device__ __forceinline__ int PickVert(const CubeVertex* block, int e) {
    const int a = kEdgeEnds[e][0], b = kEdgeEnds[e][1];
    return (fabsf(block[a].sd) < fabsf(block[b].sd)) ? block[a].idx
                                                     : block[b].idx;
}

// Walk the tri table for one group; returns count written (max 3);
// writes triangles reversed {v2,v1,v0} into dst[0..2][3] and pads the
// unused slots' first vertex with -1.
__device__ int EmitTriGroup(int caseIdx, const int (&ev)[12],
                            int32_t* group /* 3 slots x 3 ints */) {
    int written = 0;
    for (int k = 0; k + 2 < 16 && triTableDev[caseIdx][k] != 255; k += 3) {
        if (written > 2) break;  // PTX: count > 2 -> skip (cap at 3)
        const int e0 = triTableDev[caseIdx][k];
        const int e1 = triTableDev[caseIdx][k + 1];
        const int e2 = triTableDev[caseIdx][k + 2];
        const int v2 = ev[e2], v1 = ev[e1], v0 = ev[e0];
        if (v2 < 0 || v1 < 0 || v0 < 0) continue;
        if (v2 == v1 || v2 == v0 || v1 == v0) continue;
        int32_t* t = group + written * 3;
        t[0] = v2;  // reversed order per PTX (slot+8 gets the +2 edge)
        t[1] = v1;
        t[2] = v0;
        ++written;
    }
    for (int k = written; k < 3; ++k) group[k * 3 + 0] = -1;
    return written;
}

__device__ void EvalAndStore(CubeTriangles* rec, const CubeVertex* block,
                             int group /*0=A,1=B*/) {
    const int c = CaseBits(block);
    if (c == 0 || c == 255) {
        rec->tri[group * 3][0] = -1;
        return;
    }
    const unsigned edges = edgeTableDev[c];
    int ev[12];
#pragma unroll
    for (int e = 0; e < 12; ++e)
        ev[e] = (edges & (1u << e)) ? PickVert(block, e) : -1;
    EmitTriGroup(c, ev, &rec->tri[group * 3][0]);
}

}  // namespace

// e09 base: key copied verbatim; w1/w2 >= 1e6 gates; probes at cv[i*16].
__global__ void MarchingCubesShortVKernel(void* /*mc*/, const CubeVertex* cv,
                                          const PointRecord* vp,
                                          CubeTriangles* ct, int n,
                                          float /*iso (dead in PTX)*/) {
    const int stride = (int)(gridDim.x * blockDim.x);
    for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); i < n;
         i += stride) {
        const uint64_t key = vp[i].key;
        if ((int64_t)key <= 0) {  // PTX BB9_3
            ct[i].key = 0ull;
            continue;
        }
        ct[i].key = key;  // verbatim copy
        const CubeVertex* block = cv + (size_t)i * 16;
        // group A
        if (!WGateHit(vp[i].w1)) {
            if (block[0].idx >= 0) EvalAndStore(&ct[i], block, 0);
            else ct[i].tri[0][0] = -1;
        } else {
            ct[i].tri[0][0] = -1;
        }
        // group B
        if (!WGateHit(vp[i].w2)) {
            if (block[8].idx >= 0) EvalAndStore(&ct[i], block + 8, 1);
            else ct[i].tri[3][0] = -1;
        } else {
            ct[i].tri[3][0] = -1;
        }
    }
}

// e10 Extend: key decoded, shifted (dx,dy,dz), re-encoded; probes at
// cv[i*16 + cvOff] / cv[i*16 + cvOff + 8]; NO w gates (PTX-verified).
__global__ void MarchingCubesShortVExtendKernel(
    void* /*mc*/, const CubeVertex* cv, const PointRecord* vp,
    CubeTriangles* ct, int n, float /*iso (dead in PTX)*/, int dx, int dy,
    int dz, int cvOff) {
    const int stride = (int)(gridDim.x * blockDim.x);
    for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); i < n;
         i += stride) {
        const uint64_t key = vp[i].key;
        if ((int64_t)key <= 0) {
            ct[i].key = 0ull;
            continue;
        }
        int32_t x, y, z;
        UnpackCube(key, x, y, z);
        ct[i].key = PackCube(x + dx, y + dy, z + dz);
        const CubeVertex* block = cv + (size_t)i * 16;
        if ((cv + (size_t)i * 16 + cvOff)->idx >= 0)
            EvalAndStore(&ct[i], block, 0);
        else
            ct[i].tri[0][0] = -1;
        if ((cv + (size_t)i * 16 + cvOff + 8)->idx >= 0)
            EvalAndStore(&ct[i], block + 8, 1);
        else
            ct[i].tri[3][0] = -1;
    }
}

// host-side table upload (same TU as the symbol definitions)
void UploadMCTables(const unsigned int* edge, const int tri[256][16]) {
    cudaError_t e1 = cudaMemcpyToSymbol(edgeTableDev, edge,
                                        256 * sizeof(unsigned int));
    cudaError_t e2 = cudaMemcpyToSymbol(triTableDev, tri,
                                        256 * 16 * sizeof(int));
    std::printf("UploadMCTables: edge=%d tri=%d edge[1]=0x%x tri15=%d\n",
                (int)e1, (int)e2, edge[1], (int)tri[15][0]);
}

}  // namespace imgpu
