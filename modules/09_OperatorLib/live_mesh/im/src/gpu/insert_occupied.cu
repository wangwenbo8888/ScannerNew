// insert_occupied.cu -- clean-room reimplementation of e04
// InsertOccupiedCubeTrianglesKernel (261207 PTX decode; 911 lines).
//
// Persists occupied cubes into the HashEntry store (bucketsMain x 10
// slots of 40B). Per CubeTriangles record (0..4n):
//   key < 1 -> skip. Hash -> bucket -> scan 10 entries:
//   HIT  (key match, m2 != -2): evict every live slot field (m2 and
//        v[0..4] != -3) to the out array via an atomic cursor and set
//        the field -3; then insert the record's live triangles into
//        the freed fields (see INSERT below).
//   MISS: claim the first m2 == -2 entry via CAS -2 -> -1 (loser
//        aborts); winner writes {cnt=0, key}, sets m2/v = -3 x6, then
//        INSERT.
//   INSERT: for each live triangle slot of the record (gate: group
//   head tri[0].x >= 0 for A slots 0..2; tri[3].x >= 0 for B slots
//   3..5; per-slot gate slot.x > -1):
//     slot = atomicAdd(triCursor); if slot >= capacity -> the slot id
//     goes to the overflow out array; else tris[slot] = the record's
//     int3 and the field = slot. If the target field was occupied
//     ( != -3 ), its old value is evicted to the out array first.
// Triangle slot cursor and capacity come from the two int* params
// (cursor array + per-call bound); the three int3* params are the
// record triangle mirror arrays used when capacity is exceeded.
#include "im_gpu_types.h"

namespace imgpu {

namespace {
__device__ __forceinline__ void EvictField(int* field, int* out,
                                           int* cursor) {
    const int old = *field;
    if (old == -3) return;
    const int s = atomicAdd(&cursor[0], 1);
    out[s] = old;
    *field = -3;
}

__device__ __forceinline__ bool InsertSlot(int* field, const int3& t,
                                           int* trisFlat, int* triCursor,
                                           int cap, int* ovfOut,
                                           int* ovfCnt, int recSlotId) {
    if (t.x <= -1) return false;  // per-slot gate: head > -1
    const int slot = atomicAdd(&triCursor[0], 1);
    if (slot < cap) {
        trisFlat[3 * slot + 0] = t.x;
        trisFlat[3 * slot + 1] = t.y;
        trisFlat[3 * slot + 2] = t.z;
        // field was -3 (freed by the update path) -> store slot id
        *field = slot;
    } else {
        // capacity exceeded: record id goes to the overflow out array
        const int s = atomicAdd(&ovfCnt[0], 1);
        ovfOut[s] = recSlotId;
        *field = -3;
    }
    return true;
}
}  // namespace

__global__ void InsertOccupiedCubeTrianglesKernel(
    CubeTriangles* ct, int n, HashEntry* he, int3* tris, int* triCursor,
    int* evictOut, int* evictCnt, int* ovfOut, int* ovfCnt, int cap) {
    const int total = (int)(gridDim.x * blockDim.x);
    for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); i < n;
         i += total) {
        const CubeTriangles& r = ct[i];
        const uint64_t key = r.key;
        if ((int64_t)key < 1) continue;
        int32_t x, y, z;
        UnpackCube(key, x, y, z);
        const int b = PosModBucket(HashCube(x, y, z),
                                   c_hashParams.bucketsMain);
        HashEntry* base = he + (size_t)b * 10;

        // ---- claim loop: scan -> hit? update. miss? CAS the first free
        // entry; a CAS LOSS means another key just claimed that slot in
        // this bucket -> RESCAN (an insertion loop, not an abort: the
        // lattice keys collide far above the birthday estimate -- 497
        // collide pairs for 1237 keys at 1M buckets, measured 261207 --
        // so aborting would drop a third of the records; the original
        // must retry to reach the full 2372 slot output).
        HashEntry* e = nullptr;
        for (;;) {
            HashEntry* hit = nullptr;
            HashEntry* freeEntry = nullptr;
            for (int k = 0; k < 10; ++k) {
                HashEntry& q = base[k];
                if (q.key == key) {
                    if (q.m2 == -2) continue;  // dead: keep scanning
                    hit = &q;
                    break;
                }
                if (!freeEntry && q.m2 == -2) freeEntry = &q;
            }
            if (hit) {
                e = hit;
                break;
            }
            const bool aAlive = r.tri[0][0] >= 0;
            const bool bAlive = r.tri[3][0] >= 0;
            if (!aAlive && !bAlive) break;  // CPU: both-dead -> skip
            if (!freeEntry) break;          // bucket full: drop
            if (atomicCAS(&freeEntry->m2, -2, -1) == -2) {
                freeEntry->cnt = 0;
                freeEntry->key = key;
                freeEntry->m2 = -3;
                freeEntry->v[0] = freeEntry->v[1] = freeEntry->v[2] = -3;
                freeEntry->v[3] = freeEntry->v[4] = -3;
                e = freeEntry;
                break;
            }
            // lost the race to another key: rescan this bucket
        }
        if (!e) continue;

        // per-slot positional accumulate (CPU authority update_grp):
        //   incoming live + field free  -> alloc new slot
        //   incoming live + field set   -> OVERWRITE tris[field] in place
        //   incoming dead + field set   -> collect old slot (-> {0,0,0})
        int* fields[6] = {&e->m2, &e->v[0], &e->v[1], &e->v[2], &e->v[3],
                          &e->v[4]};
        const bool grpAlive[2] = {r.tri[0][0] >= 0, r.tri[3][0] >= 0};
#pragma unroll
        for (int s = 0; s < 6; ++s) {
            const int g = s / 3;
            int* f = fields[s];
            if (!grpAlive[g]) {
                if (*f >= 0) {  // incoming dead: mark existing tri dead
                    const int id = *f;
                    const int out = atomicAdd(&evictCnt[0], 1);
                    evictOut[out] = id;
                    *f = -3;
                }
                continue;
            }
            const int3 t = make_int3(r.tri[s][0], r.tri[s][1], r.tri[s][2]);
            if (t.x <= -1) {
                if (*f >= 0) {
                    const int id = *f;
                    const int out = atomicAdd(&evictCnt[0], 1);
                    evictOut[out] = id;
                    *f = -3;
                }
                continue;
            }
            if (*f >= 0) {
                // positional overwrite in place: keep the slot id
                tris[*f] = t;
            } else {
                const int slot = atomicAdd(&triCursor[0], 1);
                if (slot < cap) {
                    tris[slot] = t;  // tris is int3*: slot-th triangle
                    *f = slot;
                } else {
                    const int out = atomicAdd(&ovfCnt[0], 1);
                    ovfOut[out] = s;
                    *f = -3;
                }
            }
        }
    }
}

}  // namespace imgpu
