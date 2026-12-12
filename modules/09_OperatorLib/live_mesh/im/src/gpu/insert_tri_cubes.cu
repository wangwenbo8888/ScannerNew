// insert_tri_cubes.cu -- clean-room reimplementation of e03/e04
// (InsertTriCubesKernel / InsertTriCubesExtendKernel; 261207 decode in
// docs/gpu_decode_inserttricubes.md).
//
// Registry: 100000 buckets x 40 slots of TriEntry{key, triIdx}.
// Hash: (x*73856093)^(y*19349669)^(z*83492791) mod 100000 (positive).
// Extend variant additionally merges duplicate cube keys in-place:
// per group (A: slots 0..2, B: slots 3..5 of the 80-byte record) the side
// with MORE valid slots (first vertex >= 0) wins; the duplicate record's
// key is then zeroed (consumed) -- the incremental-update write side.
#include "im_gpu_types.h"

namespace imgpu {

namespace {
constexpr int kTriBuckets = 100000;  // PTX literal
constexpr int kTriSlots = 40;        // bucket full -> drop (old >= 40)
}  // namespace

__global__ void InsertTriCubesKernel(CubeTriangles* ct, TriEntry* te,
                                     int* cnt, int n) {
    const int stride = (int)(gridDim.x * blockDim.x);
    for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); i < n;
         i += stride) {
        const uint64_t key = ct[i].key;
        if ((int64_t)key < 1) continue;
        int32_t x, y, z;
        UnpackCube(key, x, y, z);
        const int b = PosModBucket(HashCube(x, y, z), kTriBuckets);
        const int slot = atomicAdd(&cnt[b], 1);
        if (slot > kTriSlots - 1) continue;  // PTX: old > 39 -> drop
        // PTX re-reads the key after the atomic; mirror that (freshness).
        const uint64_t key2 = ct[i].key;
        const int dst = b * kTriSlots + slot;
        te[dst].key = key2;
        te[dst].triIdx = i;
    }
}

// count of valid (first-vertex >= 0) slots in one 3-slot group
__device__ __forceinline__ int CountGroup(const int32_t (*g)[3]) {
    int c = 0;
#pragma unroll
    for (int k = 0; k < 3; ++k)
        if (g[k][0] >= 0) ++c;
    return c;
}

__global__ void InsertTriCubesExtendKernel(CubeTriangles* ct, TriEntry* te,
                                           int* cnt, int base, int n) {
    const int stride = (int)(gridDim.x * blockDim.x);
    for (int s = (int)(blockIdx.x * blockDim.x + threadIdx.x); s < n;
         s += stride) {
        const int i = base + s;
        const uint64_t key = ct[i].key;
        if ((int64_t)key < 1) continue;
        int32_t x, y, z;
        UnpackCube(key, x, y, z);
        const int b = PosModBucket(HashCube(x, y, z), kTriBuckets);

        // duplicate scan over min(cnt[b], 40) registered entries
        int found = -1;
        const int lim = min(kTriSlots, cnt[b]);
        for (int k = 0; k < lim; ++k) {
            const TriEntry& e = te[b * kTriSlots + k];
            if (e.key == key) {
                found = e.triIdx;
                break;
            }
        }

        if (found < 0) {
            // first sight: register like the base kernel
            const int slot = atomicAdd(&cnt[b], 1);
            if (slot > kTriSlots - 1) continue;
            const uint64_t key2 = ct[i].key;
            const int dst = b * kTriSlots + slot;
            te[dst].key = key2;
            te[dst].triIdx = i;
            continue;
        }

        // duplicate: merge groups into the FIRST record, keep whichever
        // group holds more valid slots, then consume the new record.
        CubeTriangles& oldr = ct[found];
        CubeTriangles& newr = ct[i];
        const int oldA = CountGroup(oldr.tri);
        const int newA = CountGroup(newr.tri);
        if (newA >= 1 && newA > oldA) {
#pragma unroll
            for (int k = 0; k < newA; ++k) {
                oldr.tri[k][0] = newr.tri[k][0];
                oldr.tri[k][1] = newr.tri[k][1];
                oldr.tri[k][2] = newr.tri[k][2];
            }
        }
        const int oldB = CountGroup(oldr.tri + 3);
        const int newB = CountGroup(newr.tri + 3);
        if (newB >= 1 && newB > oldB) {
#pragma unroll
            for (int k = 0; k < newB; ++k) {
                oldr.tri[3 + k][0] = newr.tri[3 + k][0];
                oldr.tri[3 + k][1] = newr.tri[3 + k][1];
                oldr.tri[3 + k][2] = newr.tri[3 + k][2];
            }
        }
        newr.key = 0ull;  // consumed (PTX BB4_17)
    }
}

}  // namespace imgpu
