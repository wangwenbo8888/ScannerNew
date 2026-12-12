// im_gpu_types.h -- device-side structure layouts for the clean-room GPU
// rebuild of the InstantMesh (realtime_meshing) operator.
// Every offset is pinned by PTX evidence; see docs/gpu_layout_spec.md and
// docs/gpu_decode_*.md (261207). Byte-exact: do NOT reorder fields.
#pragma once
#include <cstdint>

namespace imgpu {

// ---- 20-bit x 3 sign-magnitude cube key -------------------------------
inline __device__ uint32_t enc20(int32_t v) {
    // positive -> v ; negative -> |v| | 0x80000  (PTX: abs | 524288)
    return (v >= 0) ? (uint32_t)v
                    : ((uint32_t)(v < 0 ? -v : v) | 0x80000u);
}
inline __device__ uint64_t PackCube(int32_t x, int32_t y, int32_t z) {
    return ((uint64_t)enc20(x) << 40) | ((uint64_t)enc20(y) << 20) |
           (uint64_t)enc20(z);
}
inline __device__ int32_t dec20(uint32_t v) {
    // PTX: if (v > 0x80000) v = -(v & 0x7FFFF)
    return (v > 0x80000u) ? -(int32_t)(v & 0x7FFFFu) : (int32_t)v;
}
inline __device__ void UnpackCube(uint64_t key, int32_t& x, int32_t& y,
                                  int32_t& z) {
    x = dec20((uint32_t)(key >> 40) & 0xFFFFFu);
    y = dec20((uint32_t)(key >> 20) & 0xFFFFFu);
    z = dec20((uint32_t)key & 0xFFFFFu);
}

// ---- spatial hash (InsertTriCubes family; PTX-verified) ----------------
inline __device__ int32_t HashCube(int32_t x, int32_t y, int32_t z) {
    return (x * 73856093) ^ (y * 19349669) ^ (z * 83492791);
}
// positive modulo via multiply trick; we use 64-bit equivalent of the
// PTX mul-hi sequence -- value-identical for all int32 inputs.
inline __device__ int32_t PosModBucket(int32_t h, int32_t buckets) {
    int32_t r = h % buckets;          // PTX rem + sign fix (C99 % matches)
    return (r < 0) ? r + buckets : r;
}

// ---- structures --------------------------------------------------------
#pragma pack(push, 4)

// 48-byte card (VoxelPoint). e11-verified offsets.
struct PointRecord {
    uint64_t key;      // +0x00
    float w1;          // +0x08
    float n1[3];       // +0x0C
    float s;           // +0x18
    float w2;          // +0x1C
    float n2[3];       // +0x20
    float t;           // +0x2C
};                     // 48B
static_assert(sizeof(PointRecord) == 48, "PointRecord layout");

// 16-byte cube-key -> (idxA, idxB) hash entry. e03/e12-verified.
struct VertexEntry {
    uint64_t key;      // +0x00
    int32_t idxA;      // +0x08
    int32_t idxB;      // +0x0C
};                     // 16B
static_assert(sizeof(VertexEntry) == 16, "VertexEntry layout");

// 16-byte triangle-slot registry entry (InsertTriCubes). e03/e04-verified.
struct TriEntry {
    uint64_t key;      // +0x00
    int32_t triIdx;    // +0x08
    int32_t pad;       // +0x0C (slot stride is 16B; tail unused)
};                     // 16B
static_assert(sizeof(TriEntry) == 16, "TriEntry layout");

// 80-byte per-cube triangle record. e03/e04/e09/e10-verified.
struct CubeTriangles {
    uint64_t key;      // +0x00  cube key; <1 = empty
    int32_t tri[6][3]; // +0x08 A group (slots 0..2), +0x2C B group (3..5)
};                     // 80B
static_assert(sizeof(CubeTriangles) == 80, "CubeTriangles layout");

// 20-byte per-corner MC entry. e09/e10/e12-verified.
struct CubeVertex {
    int32_t idx;       // +0x00  global vertex id, <0 = none
    float sd;          // +0x04  signed plane distance
    float n[3];        // +0x08  plane normal
};                     // 20B
static_assert(sizeof(CubeVertex) == 20, "CubeVertex layout");

// 40-byte hash entry for the triangle registry (ResetTriHashEntry e01).
struct HashEntry {
    uint64_t key;      // +0x00
    int32_t cnt;       // +0x08  reset to 0
    int32_t m2;        // +0x0C  reset to -2
    int32_t v[5];      // +0x10  reset to -3 (5 words)
    int32_t pad;       // +0x28  (stride 40B; tail untouched)
};                     // 40B
static_assert(sizeof(HashEntry) == 40, "HashEntry layout");

#pragma pack(pop)

// 128-byte primary cube-key bucket (e07/e05/e06-verified)
struct KeyBucket {
    int32_t cnt;        // +0x00
    int32_t head20;     // +0x04  overflow chain anchor (-1 = none)
    int32_t idx[10];    // +0x08
    uint64_t key[10];   // +0x30
};
static_assert(sizeof(KeyBucket) == 128, "KeyBucket 128B");
// 240-byte overflow bucket (e07/e05-verified)
struct KeyBucket20 {
    int32_t idx[20];    // +0x00
    uint64_t key[20];   // +0x50
};
static_assert(sizeof(KeyBucket20) == 240, "KeyBucket20 240B");
// 128-byte mesh bucket (first 8 bytes consumed by reset)
struct HashBucket {
    int32_t cnt;        // +0x00
    int32_t head;       // +0x04
    uint8_t rest[120];
};
static_assert(sizeof(HashBucket) == 128, "HashBucket 128B");

// host-side mirror of c_hashParams (symbol-uploaded; offsets per spec §1)
struct HashParams {
    int32_t bucketsMain;   // +0x00
    int32_t bucketsMutex;  // +0x04  (ResetBucketMutex range)
    int32_t grid;          // +0x08
    int32_t capA;          // +0x0C
    int32_t capB;          // +0x10  (CorrectTriangleCounter clamp)
    int32_t cntB;          // +0x14
    int32_t cntC;          // +0x18
    int32_t veBuckets;     // +0x1C  = +0x1C in upload; e12 reads +28(0x1C)
    int32_t veBuckets2;    // +0x20
};
extern __device__ __constant__ HashParams c_hashParams;  // def in gpu_globals.cu

// grid-stride loop bound helper (PTX pattern: gtid < n guard, stride =
// gridDim.x * blockDim.x)
inline __device__ void GridStride(int& i, int n) {
    i += (int)(gridDim.x * blockDim.x);
    (void)n;
}


// ---- host-side mirrors of the device key helpers (for tests) --------
inline uint32_t enc20h(int32_t v) {
    return (v >= 0) ? (uint32_t)v : ((uint32_t)(v < 0 ? -v : v) | 0x80000u);
}
inline uint64_t PackCubeHost(int32_t x, int32_t y, int32_t z) {
    return ((uint64_t)enc20h(x) << 40) | ((uint64_t)enc20h(y) << 20) |
           (uint64_t)enc20h(z);
}
inline int32_t HashCubeHost(int32_t x, int32_t y, int32_t z) {
    return (x * 73856093) ^ (y * 19349669) ^ (z * 83492791);
}
inline int32_t PosModBucketHost(int32_t h, int32_t buckets) {
    int32_t r = h % buckets;
    return (r < 0) ? r + buckets : r;
}
}  // namespace imgpu
