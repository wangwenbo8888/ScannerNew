// compact_count.cu -- clean-room reimplementation of e24
// (UpdateBucketVertexEntryKernel: in-bucket compaction + vertex-index
// remap via a reference-count table) and e19 (CountTraingleNumInHash:
// atomic count of valid triangle slots in the HashEntry store).
#include "im_gpu_types.h"

namespace imgpu {

// e24: per ve-bucket: clamp cnt >= 21 -> 20; walk slots in order,
// remap idxA/idxB through refCnt (idx' = refCnt[idx] - 1 when >= 1),
// compact surviving entries (key >= 1) downward, clearing moved sources
// (key = 0, idxA/idxB = -1 via atomic exch).
__global__ void UpdateBucketVertexEntryKernel(VertexEntry* ve, int* cnt,
                                              int* refCnt) {
    const int stride = (int)(gridDim.x * blockDim.x);
    for (int b = (int)(blockIdx.x * blockDim.x + threadIdx.x);
         b < c_hashParams.veBuckets; b += stride) {
        int cc = cnt[b];
        if (cc >= 21) {
            cc = 20;
            cnt[b] = 20;
        }
        if (cc < 1) continue;
        VertexEntry* bucket = ve + (size_t)b * 20;
        int dst = 0;  // PTX r39 (compaction target)
        // r38 in the PTX tracks the last touched index; the visible
        // behavior: entries move down whenever a hole opened before them
        int last = 0;
        for (int k = 0; k < cc; ++k) {
            VertexEntry& e = bucket[k];
            if ((int64_t)e.key >= 1) {
                if (e.idxA >= 0 && refCnt[e.idxA] >= 1)
                    e.idxA = refCnt[e.idxA] - 1;
                if (e.idxB >= 0 && refCnt[e.idxB] >= 1)
                    e.idxB = refCnt[e.idxB] - 1;
                if (last > dst) {
                    bucket[dst].key = e.key;
                    bucket[dst].idxA = e.idxA;
                    bucket[dst].idxB = e.idxB;
                    e.key = 0ull;
                    atomicExch(&e.idxA, -1);
                    atomicExch(&e.idxB, -1);
                }
                ++dst;
            }
            last = k + 1;
        }
    }
}

// e19: per HashEntry (bucketsMain buckets x 10 entries, 40B): when
// key >= 1 and m2 != -2, count slots: m2 != -3 (+1) and each of v[0..4]
// != -3 (+1); atomically added to out[0]. (The PTX processes two
// consecutive entries per iteration; semantics identical.)
__global__ void CountTraingleNumInHashKernel(const HashEntry* he, int* out) {
    const int stride = (int)(gridDim.x * blockDim.x);
    for (int b = (int)(blockIdx.x * blockDim.x + threadIdx.x);
         b < c_hashParams.bucketsMain; b += stride) {
        const HashEntry* base = he + (size_t)b * 10;
        for (int k = 0; k < 10; ++k) {
            const HashEntry& e = base[k];
            if ((int64_t)e.key < 1) continue;
            if (e.m2 == -2) continue;
            if (e.m2 != -3) atomicAdd(&out[0], 1);
#pragma unroll
            for (int j = 0; j < 5; ++j)
                if (e.v[j] != -3) atomicAdd(&out[0], 1);
        }
    }
}

}  // namespace imgpu
