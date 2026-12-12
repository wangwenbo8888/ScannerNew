// find_neighbors.cu -- clean-room reimplementation of e12/e13/e14/e15
// (FindNeighborsKernel + ExtendZ/X/Y; 261207 decode in
// docs/gpu_decode_findneighbors.md and ..._extend.md).
//
// Per card: the 16-slot CubeVertex block is filled for ONE cube:
//   base     : cube (x, y, z)     anchor slots 0/8   walks slots 1..7
//   ExtendZ  : cube (x, y, z-1)   anchor slots 4/12  walks 0,1,2,3,5,6,7
//   ExtendX  : cube (x-1, y, z)   anchor slots 3/11  walks 0,1,2,4,5,6,7
//   ExtendY  : cube (x, y-1, z)   anchor slots 1/9   walks 0,2,3,4,5,6,7
// Anchor slots copy the precomputed vertex idx from the source block
// (cv[i*16 + srcOff] entries 0/8) then overwrite sd/n with the card's
// w1/n1 (A) and w2/n2 (B). Each walk queries the cube whose corner-0 is
// the shared corner position, picks the neighbor side (idxA/idxB) whose
// normal has the larger dot with the selector normal, gated:
//   A side: dot > 1e-6   B side: dot > 0.1   missing idxB -> dot = -1e6
// Fallback sd = w - n . slotOff * grid, clamped to +/-1e6 by sign.
#include "im_gpu_types.h"

namespace imgpu {

namespace {

struct Off { int x, y, z; };
__device__ constexpr Off kSlotOff[8] = {{0, 0, 0}, {0, 1, 0}, {1, 1, 0}, {1, 0, 0},
                             {0, 0, 1}, {0, 1, 1}, {1, 1, 1}, {1, 0, 1}};
constexpr float kGateA = 1e-6f;       // PTX 0x358637BD
constexpr float kGateB = 0.1f;        // PTX 0x3DCCCCCD
constexpr float kMissingDot = -1e6f;  // PTX 0xC9742400
constexpr float kFallbackSd = 1e6f;   // PTX 0x49742400

__device__ __forceinline__ float dot3c(const float* a, const float* b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

// fallback: sd = w - n . off * grid, clamped to +/-1e6 by sign.
// The card's own sd (w) and n live in dst[0] / dst[8] after overwrite.
__device__ __forceinline__ void FallbackSd(CubeVertex* e, float w,
                                           const float* n, int s,
                                           float grid, int shx, int shy,
                                           int shz) {
    // offset = corner - CARD cube = slotOff + virtual shift
    const Off o{kSlotOff[s].x + shx, kSlotOff[s].y + shy,
                kSlotOff[s].z + shz};
    const float probe =
        w - ((float)o.x * n[0] + (float)o.y * n[1] + (float)o.z * n[2]) *
                  grid;
    e->sd = (probe < 0.0f) ? -kFallbackSd : kFallbackSd;
}

struct WalkIO {
    const VertexEntry* ve;
    int* bucketCnt;
    const float* pos;  // float3 arrays passed as flat float*
    const float* nrm;
    float grid;
};

// fill corner pair (slot s, slot s+8) from the neighbor cube at (qx,qy,qz)
// selector normals = the ANCHOR slot's overwritten n1/n2 (PTX e13 reads
// [%rd7+88/92/96] = anchor slot n, NOT slot 0 -- 261207 e2e diagnosis)
__device__ void WalkSlot(const WalkIO& io, CubeVertex* dst, const CubeVertex* selA,
                         const CubeVertex* selB, int s, int32_t qx,
                         int32_t qy, int32_t qz, bool bSideOk, int shx,
                         int shy, int shz) {
    // ---- bucket lookup (shared by both sides)
    const uint64_t qkey = PackCube(qx, qy, qz);
    const int nb =
        PosModBucket(HashCube(qx, qy, qz), c_hashParams.veBuckets);
    int cnt = io.bucketCnt[nb];
    if (cnt >= 21) {  // PTX: >=21 -> clamp, store back 20
        cnt = 20;
        io.bucketCnt[nb] = 20;
    }
    const VertexEntry* ves = nullptr;
    for (int k = 0; k < cnt; ++k) {
        const VertexEntry& e = io.ve[nb * 20 + k];
        if (e.key == qkey) {
            if (e.idxA >= 0) ves = &e;  // PTX: idxA<0 -> no candidate
            break;
        }
    }

    const float ox = (float)qx * io.grid, oy = (float)qy * io.grid,
                oz = (float)qz * io.grid;

    // ---- A side (slot s): selector = dst[0].n (= card n1), gate kGateA
    CubeVertex* ea = dst + s;
    ea->idx = -1;
    bool aOk = false;
    if (ves) {
        const float dA = dot3c(selA->n, io.nrm + 3 * ves->idxA);
        const float dB = (ves->idxB < 0)
                             ? kMissingDot
                             : dot3c(selA->n, io.nrm + 3 * ves->idxB);
        const bool useB = dB > dA;
        if ((useB ? dB : dA) > kGateA) {
            const int vid = useB ? ves->idxB : ves->idxA;
            const float* n = io.nrm + 3 * vid;
            const float* p = io.pos + 3 * vid;
            ea->idx = vid;
            ea->n[0] = n[0]; ea->n[1] = n[1]; ea->n[2] = n[2];
            ea->sd = (p[0] - ox) * n[0] + (p[1] - oy) * n[1] +
                     (p[2] - oz) * n[2];
            aOk = true;
        }
    }
    if (!aOk) FallbackSd(ea, selA->sd, selA->n, s, io.grid, shx, shy, shz);

    // ---- B side (slot s+8): selector = dst[8].n (= card n2), gate kGateB
    CubeVertex* eb = dst + s + 8;
    eb->idx = -1;
    bool bOk = false;
    if (bSideOk && ves) {
        const float dA = dot3c(selB->n, io.nrm + 3 * ves->idxA);
        const float dB = (ves->idxB < 0)
                             ? kMissingDot
                             : dot3c(selB->n, io.nrm + 3 * ves->idxB);
        const bool useB = dB > dA;
        if ((useB ? dB : dA) > kGateB) {
            const int vid = useB ? ves->idxB : ves->idxA;
            const float* n = io.nrm + 3 * vid;
            const float* p = io.pos + 3 * vid;
            eb->idx = vid;
            eb->n[0] = n[0]; eb->n[1] = n[1]; eb->n[2] = n[2];
            eb->sd = (p[0] - ox) * n[0] + (p[1] - oy) * n[1] +
                     (p[2] - oz) * n[2];
            bOk = true;
        }
    }
    if (!bOk) FallbackSd(eb, selB->sd, selB->n, s, io.grid, shx, shy, shz);
}

// shared body; sh = virtual-origin shift; anchor = anchor slot (A side)
template <int SHX, int SHY, int SHZ, int ANCHOR, bool W2GATE>
__device__ void FindNeighborsBody(const VertexEntry* ve, int* bucketCnt,
                                  const float* pos, const float* nrm,
                                  const PointRecord* card, CubeVertex* cv,
                                  int n, float grid, int srcOff) {
    const int stride = (int)(gridDim.x * blockDim.x);
    WalkIO io{ve, bucketCnt, pos, nrm, grid};
    for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); i < n;
         i += stride) {
        const uint64_t key = card[i].key;
        if ((int64_t)key < 1) continue;
        const CubeVertex* src = cv + ((size_t)i * 16 + srcOff);
        if (src[0].idx < 0) continue;  // source anchor invalid -> skip card

        CubeVertex* dst = cv + (size_t)i * 16;
        // anchor copy (20B each, idx preserved), then sd/n overwrite
        CubeVertex* aA = dst + ANCHOR;
        CubeVertex* aB = dst + ANCHOR + 8;
        aA->idx = src[0].idx;
        aB->idx = src[8].idx;
        const PointRecord& r = card[i];
        aA->sd = r.w1;
        aA->n[0] = r.n1[0]; aA->n[1] = r.n1[1]; aA->n[2] = r.n1[2];
        aB->sd = r.w2;
        aB->n[0] = r.n2[0]; aB->n[1] = r.n2[1]; aB->n[2] = r.n2[2];

        // B-side walks: base = src[8].idx >= 0; variants additionally
        // require card.w2 < 1e6 (strict; NaN fails -> no B walks)
        const bool bSideOk =
            W2GATE ? (src[8].idx >= 0 && r.w2 < 1000000.0f)
                   : (src[8].idx >= 0);

        int32_t x, y, z;
        UnpackCube(key, x, y, z);
        const int32_t ox = x + SHX, oy = y + SHY, oz = z + SHZ;

#pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (s == ANCHOR) continue;
            WalkSlot(io, dst, aA, aB, s, ox + kSlotOff[s].x,
                     oy + kSlotOff[s].y, oz + kSlotOff[s].z, bSideOk,
                     SHX, SHY, SHZ);
        }
    }
}

}  // namespace

// e12 base: signature (ve, cnt, pos, nrm, card, cv, <dead>, n, grid, off)
__global__ void FindNeighborsKernel(
    VertexEntry* ve, int* bucketCnt, float3* pos, float3* nrm,
    const PointRecord* card, CubeVertex* cv, void* /*dead u64*/, int n,
    float grid, int srcOff) {
    FindNeighborsBody<0, 0, 0, 0, false>(
        ve, bucketCnt, (const float*)pos, (const float*)nrm, card, cv, n,
        grid, srcOff);
}

// e13 ExtendZ (same signature as base)
__global__ void FindNeighborsExtendZKernel(
    VertexEntry* ve, int* bucketCnt, float3* pos, float3* nrm,
    const PointRecord* card, CubeVertex* cv, void* /*dead u64*/, int n,
    float grid, int srcOff) {
    FindNeighborsBody<0, 0, -1, 4, true>(
        ve, bucketCnt, (const float*)pos, (const float*)nrm, card, cv, n,
        grid, srcOff);
}

// e14 ExtendX (extra int = anchor slot, PTX param_10)
__global__ void FindNeighborsExtendXKernel(
    VertexEntry* ve, int* bucketCnt, float3* pos, float3* nrm,
    const PointRecord* card, CubeVertex* cv, void* /*dead u64*/, int n,
    float grid, int srcOff, int anchorSlot) {
    FindNeighborsBody<-1, 0, 0, 3, true>(
        ve, bucketCnt, (const float*)pos, (const float*)nrm, card, cv, n,
        grid, srcOff);
    (void)anchorSlot;  // PTX passes 3; specialization encodes it
}

// e15 ExtendY (extra int = anchor slot)
__global__ void FindNeighborsExtendYKernel(
    VertexEntry* ve, int* bucketCnt, float3* pos, float3* nrm,
    const PointRecord* card, CubeVertex* cv, void* /*dead u64*/, int n,
    float grid, int srcOff, int anchorSlot) {
    FindNeighborsBody<0, -1, 0, 1, true>(
        ve, bucketCnt, (const float*)pos, (const float*)nrm, card, cv, n,
        grid, srcOff);
    (void)anchorSlot;
}

}  // namespace imgpu
