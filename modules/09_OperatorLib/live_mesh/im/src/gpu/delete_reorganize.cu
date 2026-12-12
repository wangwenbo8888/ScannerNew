// delete_reorganize.cu -- clean-room reimplementation of e20
// (DeleteVerticesByKey), e28 (ReorganizeVertices) and e10
// (ReorganizeTri) -- the deletion/remap trio (261207 PTX decode).
#include "im_gpu_types.h"

namespace imgpu {

// e20: for each query key (stride-8 array: {u64 key} pairs): hash into
// the ve hash (c_hashParams.veBuckets, clamp >= 21 -> 20), scan slots;
// matching entries get idxA/idxB >= 0 atomically exchanged to -1 in the
// vertex mark array, then the entry is cleared (key = 0, idxA/idxB -1).
__global__ void DeleteVerticesByKeyKernel(const uint64_t* keys, int n,
                                          int* mark, VertexEntry* ve,
                                          int* bucketCnt, int* dead) {
    const int total = (int)(gridDim.x * blockDim.x);
    for (int q = (int)(blockIdx.x * blockDim.x + threadIdx.x); q < n;
         q += total) {
        const uint64_t key = keys[q];
        if ((int64_t)key < 1) continue;
        int32_t x, y, z;
        UnpackCube(key, x, y, z);
        const int b = PosModBucket(HashCube(x, y, z),
                                   c_hashParams.veBuckets);
        int cc = bucketCnt[b];
        if (cc >= 21) {
            bucketCnt[b] = cc;  // PTX stores the clamped-read value back
        }
        if (cc < 1) continue;
        for (int k = 0; k < cc; ++k) {
            VertexEntry& e = ve[b * 20 + k];
            if (e.key != key) continue;
            if (e.idxA >= 0) atomicExch(&mark[e.idxA], -1);
            if (e.idxB >= 0) atomicExch(&mark[e.idxB], -1);
            e.key = 0ull;
            atomicExch(&e.idxA, -1);
            atomicExch(&e.idxB, -1);
            atomicAdd(&dead[0], 1);
        }
    }
}

// e28: two-pointer vertex compaction. Walk i upward; read a = ref[i] and
// b = ref[n-1-i]; when a > b the pair swaps (positions 12B both ways and
// ref[a] = b + 1). Count bound from p1[0].
__global__ void ReorganizeVerticesKernel(float* posA, float* posB, int n,
                                         int* ref, const int* limitArr,
                                         int* p6) {
    const int total = (int)(gridDim.x * blockDim.x);
    const int limit = p6[0];
    (void)limitArr;
    for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); i < limit;
         i += total) {
        const int a = ref[i];
        const int b = ref[n - 1 - i];
        if (a <= b) continue;
        // swap vertex a (from A arrays) with vertex b (from B arrays)
        float3 va = *(float3*)(posA + 3 * a);
        float3 vb = *(float3*)(posB + 3 * b);
        *(float3*)(posB + 3 * b) = va;
        *(float3*)(posA + 3 * a) = vb;
        ref[a] = b + 1;
    }
}

// e10: triangle tail-compaction. Thread 0: delta = p2[0] - p1[0] stored
// to p2. All threads: for i < p1[0]: when idx[i] >= delta, take a slot
// from the atomic tail counter (dec), move the int3 triangle there, and
// patch the HashEntry m2 slot (bucket = slot/8 via the PTX /8 addressing)
// to the new position.
__global__ void ReorganizeTriKernel(HashEntry* he, int* p1, int* p2,
                                    int3* tris, int* idxs, int* tailCnt,
                                    int* posArr, int) {
    const int total = (int)(gridDim.x * blockDim.x);
    if ((int)(blockIdx.x * blockDim.x + threadIdx.x) == 0) {
        p2[0] = p2[0] - p1[0];
    }
    __syncthreads();
    const int limit = p1[0];
    const int delta = p2[0];
    for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); i < limit;
         i += total) {
        const int t = idxs[i];
        if (t < delta) continue;
        const int slot = atomicAdd(&tailCnt[0], -1) - 1;
        if (slot < 0) continue;
        tris[slot] = tris[t];
        posArr[t] = slot;  // remap record (host consumed)
        // HashEntry patch: absolute slot -> bucket = slot/8 (PTX /8+mod8
        // addressing with 40-byte bucket stride), field +12 (m2)
        const int entryIdx = slot >> 3;
        he[entryIdx].m2 = slot;
        (void)he;
    }
}

}  // namespace imgpu
