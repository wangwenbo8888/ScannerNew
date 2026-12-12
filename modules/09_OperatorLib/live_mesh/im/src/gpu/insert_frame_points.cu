// insert_frame_points.cu -- clean-room reimplementation of e11
// InsertFramePointsKernel (261207 decode + EVIDENCE_G6 §13 merge rules).
//
// Per card (key >= 1):
//   1. cv block anchors cv[i*16+0/+8].idx = -1 (set twice, PTX BB11_2/8)
//   2. normalize/merge: if w2 < 1e6 and dot(n1,n2) > -0.3:
//      if s < t copy B->A (w1/w = w2 fields, n1 = n2); w2 = 1e6 (consume)
//   3. mesh-cell hash (VertexEntry, veBuckets x 20, clamp >=21 -> 20):
//      scan for card key -> slot, else atomicAdd-register a new entry
//      (slot > 19 dropped); new entries start idxA = idxB = -1
//   4. A side: existing entry updates in place when 0 <= idxA < cap and
//      w1 < 1e6 (strict LT; idxA >= cap resets to -1, BB11_29); fresh
//      entry allocates idxA = atomicAdd(vtxCounter) when w1 < 1e6 and
//      resets to -1 at cap. Writes nrm[idx] = n, pool[idx] =
//      fma(n, w, grid*(x,y,z)); cv[i*16+0].idx = idxA.
//   5. B side (both paths): w2 < 1e6: idxB < 0 -> allocate; -1 < idxB
//      < cap -> write + cv[i*16+8].idx; else reset -1. w2 >= 1e6:
//      0 <= idxB < cap -> nrm[idxB] = 0 (BB11_33).
//   6. if both cv anchors still <= -1 -> card.key = 0 (dump).
#include "im_gpu_types.h"

namespace imgpu {

namespace {
constexpr float kNormalGate = -0.3f;  // 0xBE99999A
constexpr float kValidBound = 1e6f;
}  // namespace

__global__ void InsertFramePointsKernel(
    VertexEntry* ve, int* bucketCnt, float* pool, float* nrm,
    VertexEntry* vtxCounterAsVe,  // PTX type-puns the vertex counter
    int cap, PointRecord* card, CubeVertex* cv, int n, float grid) {
    int* vtxCounter = (int*)vtxCounterAsVe;
    const int stride = (int)(gridDim.x * blockDim.x);
    for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); i < n;
         i += stride) {
        PointRecord& r = card[i];
        if ((int64_t)r.key < 1) continue;
        CubeVertex* blk = cv + (size_t)i * 16;
        blk[0].idx = -1;
        blk[8].idx = -1;

        // ---- normalize / merge (B consumed into A)
        if (!(r.w2 >= kValidBound)) {  // w2 valid (GEU-inverse)
            const float d = r.n1[0] * r.n2[0] + r.n1[1] * r.n2[1] +
                            r.n1[2] * r.n2[2];
            if (d > kNormalGate) {  // PTX: skip when <= -0.3 (LEU)
                if (r.s < r.t) {    // one-way copy B -> A
                    r.w1 = r.w2;
                    r.n1[0] = r.n2[0];
                    r.n1[1] = r.n2[1];
                    r.n1[2] = r.n2[2];
                }
                r.w2 = kValidBound;  // consumed
            }
        }

        blk[0].idx = -1;
        blk[8].idx = -1;

        int32_t x, y, z;
        UnpackCube(r.key, x, y, z);
        const float ox = (float)x * grid, oy = (float)y * grid,
                    oz = (float)z * grid;
        const int b = PosModBucket(HashCube(x, y, z),
                                   c_hashParams.veBuckets);
        int cc = bucketCnt[b];
        if (cc >= 21) {
            cc = 20;
            bucketCnt[b] = 20;
        }
        int slot = -1;
        for (int k = 0; k < cc; ++k) {
            if (ve[b * 20 + k].key == r.key) {
                slot = k;
                break;
            }
        }

        if (slot < 0) {
            // fresh cell registration
            const int s2 = atomicAdd(&bucketCnt[b], 1);
            if (s2 <= 19) {
                ve[b * 20 + s2].key = r.key;
                ve[b * 20 + s2].idxA = -1;
                ve[b * 20 + s2].idxB = -1;
                slot = s2;
            }
        }
        if (slot < 0) continue;  // bucket full: card contributes nothing

        VertexEntry& cell = ve[b * 20 + slot];

        // ---- A side
        {
            int idxA = cell.idxA;
            if (idxA < 0) {
                // fresh A slot: allocate from the pool counter (BB11_18)
                if (r.w1 < kValidBound) {  // strict LT (NaN: no alloc)
                    idxA = atomicAdd(vtxCounter, 1);
                    cell.idxA = idxA;
                }
            }
            if (idxA >= 0) {
                if (idxA < cap && r.w1 < kValidBound) {
                    nrm[3 * idxA + 0] = r.n1[0];
                    nrm[3 * idxA + 1] = r.n1[1];
                    nrm[3 * idxA + 2] = r.n1[2];
                    pool[3 * idxA + 0] = fmaf(r.n1[0], r.w1, ox);
                    pool[3 * idxA + 1] = fmaf(r.n1[1], r.w1, oy);
                    pool[3 * idxA + 2] = fmaf(r.n1[2], r.w1, oz);
                    blk[0].idx = cell.idxA;  // PTX re-reads after writes
                } else if (idxA >= cap) {
                    cell.idxA = -1;  // BB11_21/29 stale reset
                }
            }
        }

        // ---- B side (both fresh and existing)
        if (r.w2 < kValidBound) {
            int idxB = cell.idxB;
            if (idxB <= -1) {
                idxB = atomicAdd(vtxCounter, 1);
                cell.idxB = idxB;
            }
            if (idxB > -1 && idxB < cap) {
                nrm[3 * idxB + 0] = r.n2[0];
                nrm[3 * idxB + 1] = r.n2[1];
                nrm[3 * idxB + 2] = r.n2[2];
                pool[3 * idxB + 0] = fmaf(r.n2[0], r.w2, ox);
                pool[3 * idxB + 1] = fmaf(r.n2[1], r.w2, oy);
                pool[3 * idxB + 2] = fmaf(r.n2[2], r.w2, oz);
                blk[8].idx = cell.idxB;
            } else if (idxB >= cap) {
                cell.idxB = -1;
            }
        } else {
            const int idxB = cell.idxB;
            if (idxB >= 0 && idxB < cap) {
                nrm[3 * idxB + 0] = 0.0f;
                nrm[3 * idxB + 1] = 0.0f;
                nrm[3 * idxB + 2] = 0.0f;
            }
        }

        // ---- dump when both anchors dead
        if (blk[0].idx <= -1 && blk[8].idx <= -1) r.key = 0ull;
    }
}

}  // namespace imgpu
