// im_types.h -- shared constants of the InstantMesh_vc140u rebuild.
// R1 (261110): field semantics re-derived from CUDA PTX evidence
// (InsertFramePointsKernel / InterpSDKernel / MarchingCubesShortVKernel)
// plus the text loader FUN_180764680.
// R2 (261111): key packing corrected to the sign-magnitude convention
// (pack: v<0 -> 0x80000|-v, unpack: v>0x80000 -> -(v&0x7FFFF)) -- Insert,
// InterpSD and FindNeighbors all decode/encode this way (PTX abs.s64+or /
// neg.s32+selp idioms). New constants for the R2 pipeline (Blur weights,
// corner gates, fallback sd) from BlurVoxelPointsKernel/FindNeighborsKernel.
#pragma once

#include <cstddef>
#include <cstdint>

namespace im {

constexpr int kPointRecordSize = 48;      // 0x30 B/point (evidenced)
// validity gate (loader FUN_180764680 L32-34 + PTX setp.geu 1e6):
// first component of each float4 (w1 @+0x08, w2 @+0x1C) is valid iff < 1e6.
// 999999 itself IS valid; 1e6 and beyond are invalid.
constexpr float kValidBound = 1e6f;
constexpr int kHashResetCapacity = 100000;  // hash bucket count (InterpSD inline %100000)
constexpr int kBenchmarkRounds = 10;        // uVar17 = 1001..1010
constexpr float kNormalGate = -0.3f;        // dot(n1,n2) > -0.3 gate (PTX 0fBE99999A)
constexpr float kMissingDot = -99999.0f;    // PTX 0fC7C35000 (InterpSD missing n2)
constexpr float kCornerGateA = 1e-6f;       // FindNeighbors group-A corner gate (0f358637BD)
constexpr float kCornerGateB = 0.1f;        // FindNeighbors group-B corner gate (0f3DCCCCCD)
constexpr float kBlurWeight = 0.5f;         // BlurVoxelPoints neighbor weight (0f3F000000)
constexpr float kFallbackSd = 1e6f;         // unfed corner |sd| (0x49742400/0xC9742400)
constexpr float kMissingDotNbr = -1e6f;     // FindNeighbors/Blur missing-B dot (0fC9742400)

/// 48-byte voxel point record -- PTX-exact layout:
///   +0x00 u64  cube key = (x<<40)|(y<<20)|z, 20-bit sign-magnitude per axis
///   +0x08 float w1   +0x0C..+0x14 float3 n1   (group A: weight + normal)
///   +0x18 float s    (swap selector)
///   +0x1C float w2   +0x20..+0x28 float3 n2   (group B)
///   +0x2C float t    (swap threshold)
/// vertex position (insert kernel fma chains, run AFTER InterpSD/ResetSD in
/// the fd0 pipeline so the weight field already holds the interp'd sd):
/// pos = grid*(x,y,z) + w * n  with the blurred normal.
struct alignas(16) PointRecord {
    uint64_t key;                 // +0x00 pre-packed cube key (evidenced)
    float w1;                     // +0x08
    float n1[3];                  // +0x0C
    float s;                      // +0x18
    float w2;                     // +0x1C
    float n2[3];                  // +0x20
    float t;                      // +0x2C
};
static_assert(sizeof(PointRecord) == kPointRecordSize, "48B/point pinned");
static_assert(offsetof(PointRecord, w1) == 0x08, "w1 @+0x08");
static_assert(offsetof(PointRecord, n1) == 0x0C, "n1 @+0x0C");
static_assert(offsetof(PointRecord, s) == 0x18, "s @+0x18");
static_assert(offsetof(PointRecord, w2) == 0x1C, "w2 @+0x1C");
static_assert(offsetof(PointRecord, n2) == 0x20, "n2 @+0x20");
static_assert(offsetof(PointRecord, t) == 0x2C, "t @+0x2C");

// PTX-exact validity: only the two leading float4 scalars are gated,
// each valid iff strictly below 1e6 (999999 sentinel itself is VALID).
inline bool ValidW(float w) { return w < kValidBound; }

// cube key packing -- PTX sign-magnitude convention (R2):
//   key low 20 <-> z, key>>20 <-> y, key>>40 <-> x; axis field v means
//   +v when v <= 0x80000, else -(v & 0x7FFFF). Pack mirrors this:
//   v >= 0 -> v, v < 0 -> 0x80000 | (-v).
inline uint64_t PackCube(int32_t x, int32_t y, int32_t z) {
    auto enc = [](int32_t v) -> uint64_t {
        return (v < 0) ? (uint64_t(-v) | 0x80000u) : uint64_t(v);
    };
    return enc(z) | (enc(y) << 20) | (enc(x) << 40);
}
inline void UnpackCube(uint64_t key, int32_t& x, int32_t& y, int32_t& z) {
    auto dec = [](uint64_t v) -> int32_t {
        return (v > 0x80000u) ? -int32_t(v & 0x7FFFFu) : int32_t(v);
    };
    z = dec(key & 0xFFFFF);
    y = dec((key >> 20) & 0xFFFFF);
    x = dec((key >> 40) & 0xFFFFF);
}

}  // namespace im
