// compact_utils.cu -- clean-room reimplementation of the compact/scan
// utility kernels e26/e27/e09G/e07R/e25 (261207 PTX decode).
// All operate on int index/flag arrays with atomic slot assignment;
// collection order follows the PTX scan direction and slot arithmetic.
#include "im_gpu_types.h"

namespace imgpu {

// e26: walk i downward from startArr[0]-1-gtid; a[i] >= 0 -> out[cnt++] = i
__global__ void GetValidIdxsBackKernel(const int* a, const int* startArr,
                                       int n, int* cnt, int* out) {
    const int total = (int)(gridDim.x * blockDim.x);
    const int begin = startArr[0] - 1;
    for (int i = begin - (int)(blockIdx.x * blockDim.x + threadIdx.x);
         i >= 0; i -= total) {
        if (i < n && a[i] >= 0) {
            const int slot = atomicAdd(&cnt[0], 1);
            out[slot] = i;
        }
    }
}

// e27: walk i upward from gtid; a[i] < 0 -> out[(n-1) - ++cnt] = i
__global__ void GetInvalidIdxsFrontKernel(const int* a, const int* nArr,
                                          int n, int* cnt, int* out) {
    const int total = (int)(gridDim.x * blockDim.x);
    const int limit = nArr[0];
    for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); i < limit;
         i += total) {
        if (a[i] <= -1) {
            const int c = atomicAdd(&cnt[0], 1);
            out[n - 1 - c] = i;
        }
    }
}

// e09G: collect valid triangle indices from [p1[0]-p2[0], p1[0]):
// valid = tri.v0 >= 0 && tri.v0 + tri.v1 >= 1 (PTX p2/p3 pair)
__global__ void GetValidTrianglesKernel(int* p1, int* triData,
                                        int* p2arr, int* cnt, int* out) {
    const int total = (int)(gridDim.x * blockDim.x);
    const int limit = p1[0];
    const int start = limit - p2arr[0];
    for (int i = start + (int)(blockIdx.x * blockDim.x + threadIdx.x);
         i < limit; i += total) {
        const int v0 = triData[3 * i + 0];
        if (v0 < 0) continue;
        const int v1 = triData[3 * i + 1];
        if (v1 < 0 || v0 + v1 < 1) continue;
        const int slot = atomicAdd(&cnt[0], 1);
        out[slot] = i;
    }
}

// e07R: mark triangles dead: tris[idx[k]] = {0,0,0} (PTX mov.u32 %r11, 0)
__global__ void ReSetInvalidTrianglesKernel(const int* idxs, const int* nArr,
                                            int3* tris) {
    const int total = (int)(gridDim.x * blockDim.x);
    const int limit = nArr[0];
    for (int k = (int)(blockIdx.x * blockDim.x + threadIdx.x); k < limit;
         k += total) {
        const int t = idxs[k];
        tris[t] = make_int3(0, 0, 0);
    }
}

// e25: single block counts negative (dead) flags over n entries
__global__ void CounterVertexLeftKernel(const int* flags, int* out, int n) {
    const int total = (int)(gridDim.x * blockDim.x);
    if (total != gridDim.x * blockDim.x) return;  // PTX: single-block launch
    if (n < 1) return;
    // PTX is one thread summing with 4-way unroll; value-identical here
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        int dead = 0;
        for (int i = 0; i < n; ++i)
            dead += (flags[i] >> 31) & 1;
        out[0] = dead;
    }
}

}  // namespace imgpu

// e18: gather the three vertex float3s of each "dead-flagged" triangle:
// per i < n: v = tris[i] (int3); out[3i..3i+2] = {pos[v.x], pos[v.y],
// pos[v.z]}. The dead source is param p3 (int* count base) — the PTX
// reads one u32 per thread (r10 = p3[i]) and copies unconditionally;
// the caller pre-fills the range with dead triangle ids.
__global__ void GetInvalidTrianglesKernel(float3* out, int3* tris,
                                          float3* pos, int* ids, int n) {
    const int total = (int)(gridDim.x * blockDim.x);
    for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); i < n;
         i += total) {
        const int3 t = tris[i];
        out[3 * i + 0] = pos[t.x];
        out[3 * i + 1] = pos[t.y];
        out[3 * i + 2] = pos[t.z];
    }
}
