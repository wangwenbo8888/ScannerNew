// interp_sd.cu -- clean-room reimplementation of e07 InterpSDKernel
// (261207 PTX decode; two-stage signed-distance refinement).
//
// For each card (A side; B side mirrors with w2/n2):
//   seeds (unconditional): out[2i] = w1, out[2i+1] = w2
//   gate: key >= 1, w < 1e6 (GEU: NaN also skips)
//   major axis = argmax |n|; step dir = sign(n_axis * w);
//   neighbor cube = own key shifted one cell along that axis.
//   lookup order: HashBucket (128B, 10 slots) then HashBucket20 overflow
//   (240B, 20 slots) via bucket.head20 >= 0 and only if primary missed.
//   nbr side pick: d1 = n . nbr.n1, d2 = n . nbr.n2 (or -1e5 if nbr.w2
//   >= 1e6); w_nbr = (d1 < d2) ? nbr.w2 : nbr.w1.
//   accept gate: d1 > 0 AND w * w_nbr <= 0 (PTX GTU/LEU pair).
//   result: out[side] = |n_axis| * (w / |w - w_nbr|) * grid.
#include "im_gpu_types.h"

namespace imgpu {

namespace {

constexpr int kKeyBuckets = 100000;     // PTX literal
constexpr float kMissingD2 = -100000.0f;  // 0xC7C35000

// returns card index of the cube with key qk, or -1
__device__ int FindKey(const KeyBucket* kb, const KeyBucket20* kb20,
                       uint64_t qk, int b) {
    const KeyBucket& B = kb[b];
    const int n1 = min(10, B.cnt);
    for (int k = 0; k < n1; ++k)
        if (B.key[k] == qk) return B.idx[k];
    if (B.head20 < 0) return -1;
    const int n2 = min(20, B.cnt - 10);
    const KeyBucket20& B2 = kb20[B.head20];
    for (int k = 0; k < n2; ++k)
        if (B2.key[k] == qk) return B2.idx[k];
    return -1;
}

// one side's refinement; returns refined sd or leaves seed untouched
__device__ void InterpSide(float w, const float* n, uint64_t key,
                           const KeyBucket* kb, const KeyBucket20* kb20,
                           const PointRecord* card, float grid, float& out) {
    if (w >= 1000000.0f || w != w) return;  // GEU gate
    int32_t x, y, z;
    UnpackCube(key, x, y, z);
    // major axis + step direction
    const float ax = fabsf(n[0]), ay = fabsf(n[1]), az = fabsf(n[2]);
    int axis; float na;
    if (ax > ay && ax > az) {
        axis = 0; na = ax;
    } else if (ay > az) {
        axis = 1; na = ay;
    } else {
        axis = 2; na = az;
    }
    const float s = (n[axis] * w > 0.0f) ? 1.0f : -1.0f;  // PTX sign select
    const int32_t step = (s > 0.0f) ? 1 : -1;
    int32_t qx = x, qy = y, qz = z;
    if (axis == 0) qx += step;
    else if (axis == 1) qy += step;
    else qz += step;
    const uint64_t qk = PackCube(qx, qy, qz);
    const int b = PosModBucket(HashCube(qx, qy, qz), kKeyBuckets);
    const int j = FindKey(kb, kb20, qk, b);
    if (j < 0) return;
    const PointRecord& nbr = card[j];
    const float nw1 = nbr.w1;
    if (nw1 >= 1000000.0f || nw1 != nw1) return;
    const float d1 = n[0] * nbr.n1[0] + n[1] * nbr.n1[1] + n[2] * nbr.n1[2];
    float d2 = kMissingD2;
    if (!(nbr.w2 >= 1000000.0f))  // GEU-inverse: NaN -> use default too
        d2 = n[0] * nbr.n2[0] + n[1] * nbr.n2[1] + n[2] * nbr.n2[2];
    const float w_nbr = (d1 < d2) ? nbr.w2 : nbr.w1;
    // accept: d1 > 0 AND w * w_nbr <= 0
    const float t = w_nbr * w;
    if (t > 0.0f || t != t) return;   // GTU skip
    if (!(d1 > 0.0f)) return;         // LEU skip
    const float denom = fabsf(w - w_nbr);
    // PTX multiply order: f51 = (w/|w-w'|) * grid; f52 = |n_axis| * f51
    out = na * ((w / denom) * grid);
}

}  // namespace

__global__ void InterpSDKernel(PointRecord* card, KeyBucket* kb,
                               KeyBucket20* kb20, float* out, int n,
                               float grid) {
    const int stride = (int)(gridDim.x * blockDim.x);
    for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); i < n;
         i += stride) {
        // seeds first (PTX stores both before any gate)
        float a = card[i].w1, b = card[i].w2;
        out[2 * i] = a;
        out[2 * i + 1] = b;
        const uint64_t key = card[i].key;
        if ((int64_t)key < 1) continue;
        InterpSide(card[i].w1, card[i].n1, key, kb, kb20, card, grid, a);
        InterpSide(card[i].w2, card[i].n2, key, kb, kb20, card, grid, b);
        out[2 * i] = a;
        out[2 * i + 1] = b;
    }
}

}  // namespace imgpu
