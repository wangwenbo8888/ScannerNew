// zfo_hash.cpp — 【261129 原版复刻引擎 ZFO】体素块哈希表（处理器版）。
// 依据：docs/plans/orig-port/03-hash-and-density.md §1.5/§2.4/§2.6～2.9；测试：tests/test_zfo_parity.cpp（ZfoHash.*）。
#include "zfo/zfo_hash.h"

namespace zfo {

namespace {
constexpr int32_t kFree = -2;

inline int DecAxis(uint32_t e) {
    // 笔记 H-02 / 处理器侧 0x1807EBCC0：if (0x80000 < f) f = -(f & 0x7ffff)；否则保持 f（0x80000 本身＝+524288）
    return (e > 0x80000u) ? -int(e & 0x7FFFFu) : int(e);
}
inline uint32_t EncAxis(int v) {
    return (v < 0) ? (uint32_t(-v) | 0x80000u) : uint32_t(v);
}
/// floorDiv(v, 8)：负数向 −∞（PTX 的 (v−7+7)>>3 等价于算术右移）
inline int FloorDiv8(int v) { return v >> 3; }
}  // namespace

uint64_t EncodeVoxel(const int k[3]) {
    return (uint64_t(EncAxis(k[0]) & 0xFFFFFu) << 40) | (uint64_t(EncAxis(k[1]) & 0xFFFFFu) << 20) | uint64_t(EncAxis(k[2]) & 0xFFFFFu);
}

void DecodeVoxel(uint64_t v, int k[3]) {
    k[0] = DecAxis(uint32_t((v >> 40) & 0xFFFFFu));
    k[1] = DecAxis(uint32_t((v >> 20) & 0xFFFFFu));
    k[2] = DecAxis(uint32_t(v & 0xFFFFFu));
}

uint32_t HashBlock(int bx, int by, int bz, uint32_t numBuckets) {
    // 原版内核按体素编号的字段顺序相乘：低位字段×73856093、中位×19349669、高位×83492791；
    // 而体素编号的低位字段是 z、高位是 x（01 号笔记＋转储实测），故乘数按 (z, y, x) 对应。
    const uint32_t h = uint32_t(bz) * 73856093u ^ uint32_t(by) * 19349669u ^ uint32_t(bx) * 83492791u;
    return h % numBuckets;
}

BlockHash::BlockHash(uint32_t numBuckets, bool oneInsertPerBucket)
    : numBuckets_(numBuckets ? numBuckets : 1u), oneInsertPerBucket_(oneInsertPerBucket) {
    blocks_.reserve(1 << 16);
}

void BlockHash::Reset() {
    blocks_.clear();
    nextBlock_ = 0;
}

int32_t BlockHash::blockId(int bx, int by, int bz) const {
    const auto it = blocks_.find(Pack(bx, by, bz));
    return it == blocks_.end() ? int32_t(-1) : it->second;
}

void BlockHash::NeighborOffsets(int bx, int by, int bz, int32_t out[26]) const {
    for (int k = 0; k < 26; ++k) {
        const int kk = (k < 13) ? k : k + 1;                       // 跳过中心 13
        const int dx = kk % 3 - 1, dy = (kk / 3) % 3 - 1, dz = kk / 9 - 1;
        const int32_t id = blockId(bx + dx, by + dy, bz + dz);
        out[k] = (id < 0) ? kFree : (id << 9);
    }
}

void BlockHash::ProcessFrame(const uint64_t* voxels, int count, int32_t* hIndex,
                             std::vector<int32_t>* hCompact, std::vector<int32_t>* hNeighbors) {
    std::unordered_set<uint32_t> insertedThisFrame;                 // 本帧已插入过的桶（原版的桶互斥锁，每次启动清零）
    std::unordered_set<uint64_t> touched;                          // 本帧 getIndex 命中的块（压缩列表，无重复）
    std::vector<uint64_t> touchedOrder;
    if (insertedThisFrame.bucket_count() < size_t(count / 2 + 1)) insertedThisFrame.reserve(size_t(count / 2 + 1));
    touched.reserve(size_t(count / 2 + 1));
    for (int i = 0; i < count; ++i) {
        int k[3];
        DecodeVoxel(voxels[i], k);
        const int bx = FloorDiv8(k[0]), by = FloorDiv8(k[1]), bz = FloorDiv8(k[2]);
        const uint64_t packed = Pack(bx, by, bz);
        auto it = blocks_.find(packed);
        if (it == blocks_.end()) {
            // 新块：本桶本帧已有插入 → 放弃（原版抢锁失败者的行为）
            const uint32_t bucket = HashBlock(bx, by, bz, numBuckets_);
            if (oneInsertPerBucket_ && !insertedThisFrame.insert(bucket).second) {
                hIndex[i] = kFree;
                continue;
            }
            insertedThisFrame.insert(bucket);
            it = blocks_.emplace(packed, nextBlock_++).first;
        }
        const int32_t off = it->second << 9;
        hIndex[i] = off;
        if (touched.insert(packed).second) touchedOrder.push_back(packed);
    }
    if (hCompact) {
        hCompact->clear();
        hCompact->reserve(touchedOrder.size());
        for (uint64_t p : touchedOrder) hCompact->push_back(blocks_[p] << 9);
    }
    if (hNeighbors) {
        hNeighbors->clear();
        hNeighbors->reserve(touchedOrder.size() * 26);
        int32_t nb[26];
        for (uint64_t p : touchedOrder) {
            // 21 位补码 → 符号扩展
            const int bx = int32_t(uint32_t(p >> 42) << 11) >> 11;
            const int by = int32_t(uint32_t(p >> 21) << 11) >> 11;
            const int bz = int32_t(uint32_t(p) << 11) >> 11;
            NeighborOffsets(bx, by, bz, nb);
            hNeighbors->insert(hNeighbors->end(), nb, nb + 26);
        }
    }
}

void BlockHash::LookupOnly(const uint64_t* voxels, int count, int32_t* out) const {
    for (int i = 0; i < count; ++i) {
        int k[3];
        DecodeVoxel(voxels[i], k);
        const int32_t id = blockId(FloorDiv8(k[0]), FloorDiv8(k[1]), FloorDiv8(k[2]));
        out[i] = (id < 0) ? kFree : (id << 9);
    }
}

}  // namespace zfo
