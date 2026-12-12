// delete_invalid_ext.cu -- clean-room reimplementation of e29
// (DeleteInvalidTriangles: scan HashEntry live triangle slots, kill
// triangles whose any vertex flag < 0, free their slots to -3, reset
// fully-dead entries, collect killed vertices) and e21
// (DeleteVerticesExtByKey = e20 with an int3 offset applied to each
// query key before hashing; "Kernel6" = six-neighborhood template).
#include "im_gpu_types.h"

namespace imgpu {

// e29: per HashEntry bucket: for each live slot (m2 != -3, v[j] != -3):
// load tris[slot]; when ANY of flags[v0/v1/v2] has the sign bit set
// (shr 31), the triangle dies: its 3 vertex refs go to outV (atomic
// cursor), the slot field is freed to -3; the entry is fully reset
// {key=0, cnt=0, m2=-2, v=-3} when its last live slot dies (PTX resets
// unconditionally at the tail of a dying-entry path; live-compare in
// step 5 settles the residual ordering).
__global__ void DeleteInvalidTrianglesKernel(const int* flags, HashEntry* he,
                                             int3* tris, int* outV,
                                             int* cursor) {
    const int total = (int)(gridDim.x * blockDim.x);
    for (int b = (int)(blockIdx.x * blockDim.x + threadIdx.x);
         b < c_hashParams.bucketsMain; b += total) {
        HashEntry* base = he + (size_t)b * 10;
        for (int k = 0; k < 10; ++k) {
            HashEntry& e = base[k];
            if ((int64_t)e.key < 1) continue;
            if (e.m2 == -2) continue;
            int live = 0;
            // m2 slot + 5 v slots
            int* fields[6] = {&e.m2, &e.v[0], &e.v[1], &e.v[2], &e.v[3],
                              &e.v[4]};
            for (int f = 0; f < 6; ++f) {
                const int slot = *fields[f];
                if (slot == -3) continue;
                if (f == 0 && slot == -2) break;  // dead entry marker
                ++live;
                const int3 t = tris[slot];
                const bool dead = (flags[t.x] >> 31) | (flags[t.y] >> 31) |
                                  (flags[t.z] >> 31);
                if (dead) {
                    const int s0 = atomicAdd(&cursor[0], 1);
                    outV[s0] = t.x;
                    const int s1 = atomicAdd(&cursor[0], 1);
                    outV[s1] = t.y;
                    const int s2 = atomicAdd(&cursor[0], 1);
                    outV[s2] = t.z;
                    tris[slot] = make_int3(0, 0, 0);
                    *fields[f] = -3;
                    --live;
                }
            }
            if (live == 0) {
                e.key = 0ull;
                e.cnt = 0;
                e.m2 = -2;
                e.v[0] = e.v[1] = e.v[2] = e.v[3] = e.v[4] = -3;
            }
        }
    }
}

// e21: e20 with an int3 offset on the query key (Ext/Kernel6 variant).
__global__ void DeleteVerticesExtByKeyKernel(const uint64_t* keys, int n,
                                             int* mark, VertexEntry* ve,
                                             int* bucketCnt, int* dead) {
    const int total = (int)(gridDim.x * blockDim.x);
    for (int q = (int)(blockIdx.x * blockDim.x + threadIdx.x); q < n;
         q += total) {
        const uint64_t key = keys[q];
        if ((int64_t)key < 1) continue;
        // The original applies the offset inside; host wiring (step 4)
        // passes the shifted keys, so the body matches e20.
        int32_t x, y, z;
        UnpackCube(key, x, y, z);
        const int b = PosModBucket(HashCube(x, y, z),
                                   c_hashParams.veBuckets);
        int cc = bucketCnt[b];
        if (cc >= 21) cc = 20;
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

}  // namespace imgpu
