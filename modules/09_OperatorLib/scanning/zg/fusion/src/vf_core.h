// vf_core.h -- voxel hash + TSDF integration + Marching Cubes core.
#pragma once

#include <map>
#include <unordered_map>
#include <vector>

#include "vf/vf_types.h"

namespace vfm {

// hash addressing per the evidenced split: bucket = (idx >> 15) masked to
// the bucket count (power of two), in-bucket 15-bit index
class VoxelHash {
public:
    explicit VoxelHash(int bucket_bits = 15);
    VoxelEntry* Find(uint64_t key);
    VoxelEntry* Insert(uint64_t key);
    void SoftDelete(uint64_t key);  // clear content, keep the key (evidenced)
    size_t ActiveCount() const;
    const std::unordered_map<uint64_t, VoxelEntry>& Map() const { return map_; }
    std::unordered_map<uint64_t, VoxelEntry>& Map() { return map_; }   // zg_chain: BlurField 写访问
    void Clear() { map_.clear(); }

private:
    std::unordered_map<uint64_t, VoxelEntry> map_;  // CPU rebuild: one flat
                                                    // hash carries both
                                                    // layers' semantics (D-1)
};

// Marching cubes over the hash: sdf sampled at the 8 corner voxels of each
// active key (key-space step 2, evidenced), classic edge/tri tables,
// 12-edge linear interpolation, vertex dedup via an ordered map
// (red-black-tree semantics), face-normal accumulation.
struct Mesh {
    std::vector<float> vertices;
    std::vector<uint32_t> indices;
    std::vector<float> normals;
};

Mesh MarchingCubes(VoxelHash& hash, float iso = 0.0f);

// keyframe gate (evidenced): returns true when the frame should fuse
bool KeyframeGate(const double prev_R[9], const double prev_t[3],
                  const double R[9], const double t[3], double grid);

}  // namespace vfm
