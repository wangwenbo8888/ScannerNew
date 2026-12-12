// clear_offset_reorg.cu -- clean-room reimplementation of e08
// (ClearInvalidCubeTrianglePtrs: tail-compaction of {0,0,0}-marked
// triangles with HashEntry m2 patch), e22 (DeleteVerticesOffsetByKey:
// like e20 but the query cube key gets an int3 offset applied before
// hashing) and e23 (ReOrgnizeVertexIdxs: single-block two-pointer
// swap compaction of a vertex index array with position moves).
#include "im_gpu_types.h"

namespace imgpu {

// e08: thread 0: delta = p1[0] - p2[0] -> p1[0]; then walk i downward
// from count-1: when tri[i] word0 == 0 && word1 == 0 (dead marker) and
// i > delta, take a tail slot (atomic dec) and move tris[tail] into the
// hole, patching the HashEntry m2 (absolute slot /8, field +12) to the
// survivor's original index.
__global__ void ClearInvalidCubeTrianglePtrsKernel(HashEntry* he, int* p1,
                                                   int* p2, int3* tris,
                                                   int* tailCnt, int* idxs,
                                                   int*) {
    const int total = (int)(gridDim.x * blockDim.x);
    if ((int)(blockIdx.x * blockDim.x + threadIdx.x) == 0) {
        p1[0] = p1[0] - p2[0];
    }
    __syncthreads();
    const int delta = p1[0];
    const int count = p2[0];
    for (int i = count - 1 - (int)(blockIdx.x * blockDim.x + threadIdx.x);
         i >= 0; i -= total) {
        // dead check: word0 == 0 && word1 == 0 (PTX BB8_5 chain)
        if (tris[i].x != 0) continue;
        if (tris[i].y != 0) continue;
        if (i <= delta) continue;
        const int slot = atomicAdd(&tailCnt[0], -1) - 1;
        if (slot < 0) continue;
        tris[i] = tris[slot];
        // HashEntry patch: survivor's old position -> new home
        const int entryIdx = slot >> 3;
        he[entryIdx].m2 = i;
        idxs[slot] = i;
    }
}

// e22: per query key: decode, add offset (ox,oy,oz), re-encode, hash,
// clear matching ve entry's idxA/idxB into the mark array and zero the
// entry (mirrors e20 with the offset step inserted).
__global__ void DeleteVerticesOffsetByKeyKernel(const uint64_t* keys, int n,
                                                int* mark, VertexEntry* ve,
                                                int* bucketCnt, int3 offset,
                                                int* dead) {
    const int total = (int)(gridDim.x * blockDim.x);
    for (int q = (int)(blockIdx.x * blockDim.x + threadIdx.x); q < n;
         q += total) {
        const uint64_t key = keys[q];
        if ((int64_t)key < 1) continue;
        int32_t x, y, z;
        UnpackCube(key, x, y, z);
        // PTX adds with negative-mark guard: clamp shift for -2^20 keys
        int32_t qx = (x + offset.x > -1) ? x + offset.x
                                          : -((-(x + offset.x)) | 0x80000);
        int32_t qy = (y + offset.y > -1) ? y + offset.y
                                          : -((-(y + offset.y)) | 0x80000);
        int32_t qz = (z + offset.z > -1) ? z + offset.z
                                          : -((-(z + offset.z)) | 0x80000);
        const uint64_t qk = PackCube(qx, qy, qz);
        const int b = PosModBucket(HashCube(qx, qy, qz),
                                   c_hashParams.veBuckets);
        int cc = bucketCnt[b];
        if (cc >= 21) cc = 20;
        if (cc < 1) continue;
        for (int k = 0; k < cc; ++k) {
            VertexEntry& e = ve[b * 20 + k];
            if (e.key != qk) continue;
            if (e.idxA >= 0) atomicExch(&mark[e.idxA], -1);
            if (e.idxB >= 0) atomicExch(&mark[e.idxB], -1);
            e.key = 0ull;
            atomicExch(&e.idxA, -1);
            atomicExch(&e.idxB, -1);
            atomicAdd(&dead[0], 1);
        }
    }
}

// e23: single block (PTX guard ntid*ctaid == tid only). Two pointers i
// (up from 0) and j (down from n-1): ref[j] >= 0 -> j--; ref[i] < 0 ->
// i++; when both wrong, swap vertices i<->j (pos 12B both ways) and
// ref[j] = i + 1, advance both. The n bound comes from param p1.
__global__ void ReOrgnizeVertexIdxsKernel(float* posA, float* posB, int* ref,
                                          int* p1, int n) {
    if (gridDim.x * blockIdx.x != 0) return;  // single block
    int i = 0, j = n - 1;
    while (j >= i) {
        if (ref[j] > -1) { --j; continue; }
        if (ref[i] >= 0) { ++i; continue; }
        if (j <= i) break;
        // swap positions i <-> j
        const float3 vi = *(float3*)(posA + 3 * i);
        const float3 vj = *(float3*)(posB + 3 * j);
        *(float3*)(posB + 3 * j) = vi;
        *(float3*)(posA + 3 * i) = vj;
        ref[j] = i + 1;
        ++i;
        --j;
    }
    (void)p1;
}

}  // namespace imgpu
