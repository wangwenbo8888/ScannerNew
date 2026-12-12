// zfo_store.cpp — 【261129 原版复刻引擎 ZFO】体素条目存储与预分配。
// 依据：docs/plans/orig-port/01-entry-store.md ①、②-14（预分配 0x1807EBCC0 的伪码逐行核对）；测试：tests/test_zfo_parity.cpp（ZfoStore.*）。
#include "zfo/zfo_store.h"

namespace zfo {

namespace {
constexpr int32_t kFree = -2;
inline int Mod8(int v) { const int r = v & 7; return r < 0 ? r + 8 : r; }   // 非负余数（原版 v & 0x80000007 带符号修正）
}  // namespace

int64_t VoxelStore::Linear(int32_t off, int x, int y, int z) {
    return int64_t(off) + Mod8(x) + 8 * (Mod8(y) + 8 * Mod8(z));
}

int32_t VoxelStore::At(int64_t linear) const {
    const auto it = tableA_.find(linear);
    return it == tableA_.end() ? kFree : it->second;
}

int VoxelStore::Preallocate(const uint64_t* voxels, const int32_t* hIndex, int count, float grid, const float* weights, int* dualOut) {
    int created = 0;
    if (dualOut) *dualOut = 0;
    for (int j = 0; j < count; ++j) {
        const int32_t off = hIndex[j];
        if (off < 0) continue;                                    // −2：本帧没分到块 → 这条记录本帧不积分
        int k[3];
        DecodeVoxel(voxels[j], k);
        const int64_t linear = Linear(off, k[0], k[1], k[2]);
        if (At(linear) < 0) {
            Rec r;
            r.pos[0] = static_cast<float>(k[0]) * grid;
            r.pos[1] = static_cast<float>(k[1]) * grid;
            r.pos[2] = static_cast<float>(k[2]) * grid;
            recs_.push_back(r);
            Entry e;                                              // flags=cnt=0, idx4=记录下标, f8=−1, 其余 0
            e.idx4 = static_cast<int32_t>(recs_.size()) - 1;
            entries_.push_back(e);
            tableA_[linear] = static_cast<int32_t>(entries_.size()) - 1;
            voxelOf_.insert(voxelOf_.end(), k, k + 3);
            blockCoord_.emplace(off >> 9, std::array<int32_t, 3>{int32_t(k[0] >> 3), int32_t(k[1] >> 3), int32_t(k[2] >> 3)});
            blockIdOf_.emplace(PackBlock(k[0] >> 3, k[1] >> 3, k[2] >> 3), off >> 9);
            ++created;
        }
        (void)weights;
    }
    return created;
}

int64_t VoxelStore::NeighborLinear(int64_t linear, int dx, int dy, int dz, int lx, int ly, int lz) const {
    const auto it = blockCoord_.find(int32_t(linear >> 9));
    if (it == blockCoord_.end()) return kFree;
    const auto nb = blockIdOf_.find(PackBlock(it->second[0] + dx, it->second[1] + dy, it->second[2] + dz));
    if (nb == blockIdOf_.end()) return kFree;
    return (int64_t(nb->second) << 9) + lx + 8 * (ly + 8 * lz);
}

void VoxelStore::LoadSnapshot(const std::vector<int32_t>& keys, const std::vector<Entry>& entries, const std::vector<Rec>& recs) {
    Clear();
    entries_ = entries;
    recs_ = recs;
    voxelOf_ = keys;
    int32_t nextBlock = 0;
    for (size_t i = 0; i < entries_.size(); ++i) {
        const int bx = keys[3 * i] >> 3, by = keys[3 * i + 1] >> 3, bz = keys[3 * i + 2] >> 3;
        int32_t blockId;
        const uint64_t pk = PackBlock(bx, by, bz);
        auto it = blockIdOf_.find(pk);
        if (it == blockIdOf_.end()) {
            blockId = nextBlock++;
            blockIdOf_.emplace(pk, blockId);
            blockCoord_.emplace(blockId, std::array<int32_t, 3>{bx, by, bz});
        } else {
            blockId = it->second;
        }
        tableA_[Linear(blockId << 9, keys[3 * i], keys[3 * i + 1], keys[3 * i + 2])] = int32_t(i);
    }
}

void VoxelStore::Clear() {
    entries_.clear();
    l2_.clear();
    recs_.clear();
    voxelOf_.clear();
    tableA_.clear();
    blockCoord_.clear();
    blockIdOf_.clear();
}

}  // namespace zfo
