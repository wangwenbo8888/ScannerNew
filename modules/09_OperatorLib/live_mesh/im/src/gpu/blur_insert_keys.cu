// blur_insert_keys.cu -- clean-room reimplementation of e16
// (BlurVoxelPointsKernel) and e05/e06 (InsertCubeKeysKernel +
// ClearDumpCubesKernel). Math cross-checked against the live-compared
// CPU rebuild (im_core.cpp Blur / LoadFrame) and the PTX constants in
// include/im/im_types.h.
//
// Blur: normal smoothing over the 6 face neighbours (PTX order
// x-1,x+1,y-1,y+1,z-1,z+1). Neighbour normals come from the vertex
// arrays via the VertexEntry hash (idxA/idxB). Side pick: B if
// dB > 0 && dB > dA, else A if dA > 0; missing idxB -> dot = -1e6.
// acc starts at own n, adds 0.5 * neighbour n, then normalizes.
// Group B runs only when own w2 < 1e6.
//
// InsertCubeKeys (frame key hash, first record per key wins; later
// duplicates are invalidated: key = 0, w1 = w2 = 1e6).
#include "im_gpu_types.h"

namespace imgpu {

namespace {
constexpr float kBlurWeight = 0.5f;        // 0x3F000000
constexpr float kMissingDotNbr = -1e6f;    // 0xC9742400
constexpr float kValidBound = 1e6f;        // 0x49742400
__device__ constexpr int kBlurDirs[6][3] = {{-1, 0, 0}, {1, 0, 0},  {0, -1, 0},
                                 {0, 1, 0},  {0, 0, -1}, {0, 0, 1}};

__device__ __forceinline__ float dot3f(const float* a, const float* b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
}  // namespace

// e16: ve = vertex-entry hash, cnt = bucket counters, nrm = vertex
// normals (indexed by ve idxA/idxB), card updated in place.
__global__ void BlurVoxelPointsKernel(const VertexEntry* ve, const int* cnt,
                                      const float* pos, const float* nrm,
                                      PointRecord* card, int n,
                                      float /*grid unused*/) {
    const int stride = (int)(gridDim.x * blockDim.x);
    for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); i < n;
         i += stride) {
        PointRecord& r = card[i];
        if ((int64_t)r.key < 1) continue;
        if (r.w1 >= kValidBound) continue;  // invalid own A
        int32_t x, y, z;
        UnpackCube(r.key, x, y, z);
        float acc1[3] = {r.n1[0], r.n1[1], r.n1[2]};
        const bool blurB = !(r.w2 >= kValidBound);
        float acc2[3] = {r.n2[0], r.n2[1], r.n2[2]};
#pragma unroll
        for (int d = 0; d < 6; ++d) {
            const int32_t qx = x + kBlurDirs[d][0], qy = y + kBlurDirs[d][1],
                          qz = z + kBlurDirs[d][2];
            const uint64_t qk = PackCube(qx, qy, qz);
            const int nb = PosModBucket(HashCube(qx, qy, qz),
                                        c_hashParams.veBuckets);
            int cc = cnt[nb];
            if (cc >= 21) cc = 20;
            const VertexEntry* ves = nullptr;
            for (int k = 0; k < cc; ++k) {
                const VertexEntry& e = ve[nb * 20 + k];
                if (e.key == qk) {
                    if (e.idxA >= 0) ves = &e;
                    break;
                }
            }
            if (!ves) continue;
            const float* nA = nrm + 3 * ves->idxA;
            // A-group accumulation (selector = own n1)
            {
                const float dA = dot3f(r.n1, nA);
                const float dB = (ves->idxB < 0)
                                     ? kMissingDotNbr
                                     : dot3f(r.n1, nrm + 3 * ves->idxB);
                if (dB > 0.0f && dB > dA) {
                    const float* nB = nrm + 3 * ves->idxB;
                    acc1[0] += kBlurWeight * nB[0];
                    acc1[1] += kBlurWeight * nB[1];
                    acc1[2] += kBlurWeight * nB[2];
                } else if (dA > 0.0f) {
                    acc1[0] += kBlurWeight * nA[0];
                    acc1[1] += kBlurWeight * nA[1];
                    acc1[2] += kBlurWeight * nA[2];
                }
            }
            if (!blurB) continue;
            {
                const float dA = dot3f(r.n2, nA);
                const float dB = (ves->idxB < 0)
                                     ? kMissingDotNbr
                                     : dot3f(r.n2, nrm + 3 * ves->idxB);
                if (dB > 0.0f && dB > dA) {
                    const float* nB = nrm + 3 * ves->idxB;
                    acc2[0] += kBlurWeight * nB[0];
                    acc2[1] += kBlurWeight * nB[1];
                    acc2[2] += kBlurWeight * nB[2];
                } else if (dA > 0.0f) {
                    acc2[0] += kBlurWeight * nA[0];
                    acc2[1] += kBlurWeight * nA[1];
                    acc2[2] += kBlurWeight * nA[2];
                }
            }
        }
        const float len1 = sqrtf(fmaf(acc1[2], acc1[2],
                                      fmaf(acc1[1], acc1[1],
                                           acc1[0] * acc1[0])));
        r.n1[0] = acc1[0] / len1;
        r.n1[1] = acc1[1] / len1;
        r.n1[2] = acc1[2] / len1;
        if (blurB) {
            const float len2 = sqrtf(fmaf(acc2[2], acc2[2],
                                          fmaf(acc2[1], acc2[1],
                                               acc2[0] * acc2[0])));
            r.n2[0] = acc2[0] / len2;
            r.n2[1] = acc2[1] / len2;
            r.n2[2] = acc2[2] / len2;
        }
    }
}

// 
// e05: register every card's cube key; overflow chains allocated from a
// 10000-slot pool via global counter + per-bucket CAS anchor (PTX BB5_4:
// atomicAdd(ovfCnt) <= 9999 -> cas(head20, -1, newIdx); the re-read head
// may race -- both writers land in the winner's bucket20, matching the
// original's benign last-writer-wins behavior).
__global__ void InsertCubeKeysKernel(KeyBucket* kb, KeyBucket20* kb20,
                                     int* ovfCnt, PointRecord* card, int n) {
    const int stride = (int)(gridDim.x * blockDim.x);
    for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); i < n;
         i += stride) {
        const uint64_t key = card[i].key;
        int32_t x, y, z;
        UnpackCube(key, x, y, z);
        const int b = PosModBucket(HashCube(x, y, z), 100000);
        const int slot = atomicAdd(&kb[b].cnt, 1);
        if (slot < 10) {
            kb[b].idx[slot] = i;
            kb[b].key[slot] = card[i].key;  // re-read after atomic (PTX)
            continue;
        }
        int head = kb[b].head20;
        if (head <= -1) {
            const int nid = atomicAdd(ovfCnt, 1);
            if (nid > 9999) continue;
            atomicCAS(&kb[b].head20, -1, nid);
            head = kb[b].head20;  // PTX re-reads after the CAS
        }
        const int ovf = slot - 10;
        if (ovf > 19) continue;
        kb20[head].idx[ovf] = i;
        kb20[head].key[ovf] = card[i].key;
    }
}

// e06: invalidate later duplicate keys within each bucket chain. A card
// is dumped (key=0, w1=w2=1e6) when its key equals ANY earlier key in the
// same bucket: primary slots compare only earlier primary slots; overflow
// slots compare all 10 primary keys plus earlier overflow keys.
__global__ void ClearDumpCubesKernel(const KeyBucket* kb,
                                     const KeyBucket20* kb20,
                                     PointRecord* card) {
    const int stride = (int)(gridDim.x * blockDim.x);
    for (int b = (int)(blockIdx.x * blockDim.x + threadIdx.x); b < 100000;
         b += stride) {
        const int cnt = kb[b].cnt;
        if (cnt < 2) continue;
        // primary slots
        const int n1 = min(10, cnt);
        for (int j = 1; j < n1; ++j) {
            const uint64_t kj = kb[b].key[j];
            bool dup = false;
            for (int t = 0; t < j; ++t)
                if (kj == kb[b].key[t]) { dup = true; break; }
            if (dup) {
                PointRecord& r = card[kb[b].idx[j]];
                r.key = 0ull;
                r.w1 = kValidBound;
                r.w2 = kValidBound;
            }
        }
        // overflow slots
        const int head = kb[b].head20;
        if (head < 0) continue;
        const int n2 = min(20, cnt - 10);
        for (int j = 0; j < n2; ++j) {
            const uint64_t kj = kb20[head].key[j];
            bool dup = false;
            for (int t = 0; t < 10; ++t)
                if (kj == kb[b].key[t]) { dup = true; break; }
            if (!dup)
                for (int t = 0; t < j; ++t)
                    if (kj == kb20[head].key[t]) { dup = true; break; }
            if (dup) {
                PointRecord& r = card[kb20[head].idx[j]];
                r.key = 0ull;
                r.w1 = kValidBound;
                r.w2 = kValidBound;
            }
        }
    }
}

}  // namespace imgpu
