// delete_cubes.cu -- clean-room reimplementation of e17
// (DeleteEmptyCubeTrianglesByKey: query-key driven) and e06
// (DeleteEmptyCubeTrianglesKernel2: automatic, both-groups-dead driven).
// Shared semantics: find the cube's HashEntry (bucketsMain x 10 slots,
// 40B), collect its live triangle-slot indices (m2/+12 and v[0..4])
// into an out array via an atomic cursor, then reset the entry
// {key=0, cnt=0, m2=-2, v=-3 x5} and the query/record key to 0.
// e06 additionally requires BOTH group heads (tri[0].x, tri[3].x) < 0
// (PTX: or of the two slot addresses == 0).
#include "im_gpu_types.h"

namespace imgpu {

namespace {
// shared body: locate + collect + reset; returns slots found
__device__ int DeleteEntryByKey(const uint64_t key, const HashEntry* he,
                                int* out, int* outCnt) {
    int32_t x, y, z;
    UnpackCube(key, x, y, z);
    const int b =
        PosModBucket(HashCube(x, y, z), c_hashParams.bucketsMain);
    HashEntry* base = (HashEntry*)he + (size_t)b * 10;
    for (int k = 0; k < 10; ++k) {
        HashEntry& e = base[k];
        if (e.key != key) continue;
        if (e.m2 == -2) continue;  // already dead: keep scanning
        // m2 != -3 -> live triangle slot
        if (e.m2 != -3) {
            const int slot = atomicAdd(&outCnt[0], 1);
            out[slot] = e.m2;
        }
#pragma unroll
        for (int j = 0; j < 5; ++j) {
            if (e.v[j] != -3) {
                const int slot = atomicAdd(&outCnt[0], 1);
                out[slot] = e.v[j];
            }
        }
        // reset entry (PTX tail: key=0, +8=0, m2=-2, v=-3 x5)
        e.key = 0ull;
        e.cnt = 0;
        e.m2 = -2;
        e.v[0] = e.v[1] = e.v[2] = e.v[3] = e.v[4] = -3;
        return 1;
    }
    return 0;
}
}  // namespace

// e17: one query per thread (keys is a u64 array, stride 8B per the
// PTX mul 8 index); matched entries are freed, their triangle slots
// collected for the caller's compaction pass.
__global__ void DeleteEmptyCubeTrianglesByKeyKernel(const uint64_t* keys,
                                                    int n, HashEntry* he,
                                                    int* out, int* outCnt,
                                                    int*, int*) {
    const int total = (int)(gridDim.x * blockDim.x);
    for (int q = (int)(blockIdx.x * blockDim.x + threadIdx.x); q < n;
         q += total) {
        const uint64_t key = keys[q];
        if ((int64_t)key < 1) continue;
        DeleteEntryByKey(key, he, out, outCnt);
    }
}

// e06k2: automatic variant over the CubeTriangles store (n records):
// skip key < 1; skip when either group head (tri[0].x / tri[3].x) is
// >= 0; delete the entry + zero the record key (PTX tail rewrites
// [%rd4] = 0 after the entry reset).
__global__ void DeleteEmptyCubeTrianglesKernel2(CubeTriangles* ct, int n,
                                                HashEntry* he, int* out,
                                                int* outCnt, int*, int*) {
    const int total = (int)(gridDim.x * blockDim.x);
    for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); i < n;
         i += total) {
        CubeTriangles& r = ct[i];
        const uint64_t key = r.key;
        if ((int64_t)key < 1) continue;
        if (r.tri[0][0] >= 0) continue;  // group A alive
        if (r.tri[3][0] >= 0) continue;  // group B alive
        if (DeleteEntryByKey(key, he, out, outCnt)) {
            r.key = 0ull;  // PTX: st.global.u64 [%rd2], 0
        }
    }
}

}  // namespace imgpu
