#pragma once
// ============================================================================
// zfo_hash.h — 【261129 原版复刻引擎 ZFO】体素块哈希表（原版在显卡上做的 12 个内核的处理器版）
// ----------------------------------------------------------------------------
// 依据：docs/plans/orig-port/03-hash-and-density.md（PTX＋反汇编）。
// 原版结构：Teschner 空间哈希 H＝(x·73856093 ⊕ y·19349669 ⊕ z·83492791) mod 1,200,000，每桶 10 槽
// ＋溢出链（maxIter 7）；块＝8³ 体素；offset＝块号<<9；ENTRY_FREE＝−2。处理器积分只把 offset
// 当线性地址用，从不按键查表（笔记 §2.15），所以内部槽/链布局不可观察。可观察的三条规则：
//   ① 每个体素输出「所在块的 offset 或 −2」；② offset＝512×块号，块号单调、不回收、跨帧稳定；
//   ③ 本帧触及块集合（h_compact）及其 26 邻居的 offset（h_neighbors）。
// 原版唯一的竞争（笔记 §2.4）：同一帧两个新块落到同一桶时，抢到锁的那个被分配，另一个本帧
// 放弃（其体素得 −2，记录本帧不积分）。**谁抢到锁由显卡线程调度决定**（261130 用参考数据实测：
// 第 0 帧原版丢 290 个体素/25 个块；「先到先得」「后到先得」两种规则各只能预测对约 58%——跨线程
// 块的先后看调度），不可复现。复刻件默认**全部分配**（oneInsertPerBucket＝false）：这是原版代码
// 的意图，被丢的块下一帧也会补上；置 true 时按记录扫描序「先到先得」模拟丢块，供对照。
// ============================================================================
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace zfo {

/// 体素编号编解码【0x180798C80；笔记 03 H-01/02，位序按 01 号笔记与转储实测更正】：
/// 位 0～19＝z、20～39＝y、40～59＝x；负数＝幅值|0x80000
uint64_t EncodeVoxel(const int k[3]);
void DecodeVoxel(uint64_t v, int k[3]);

/// 块哈希【H-10】：32 位回绕乘法后异或，再对 numBuckets 取模（无符号）
uint32_t HashBlock(int bx, int by, int bz, uint32_t numBuckets);

/// 处理器版体素块哈希表
class BlockHash {
public:
    explicit BlockHash(uint32_t numBuckets = 1200000u, bool oneInsertPerBucket = false);

    /// 清表（SetGrid/ClearAll 的 resetHash）：块号计数归零
    void Reset();

    /// 一帧的显卡作业【H-20】：alloc → getIndex →（要邻居时）compactify → getNeighborblocks → copyoccupy。
    /// voxels：本帧全部记录的体素编号（按线程顺序拼接＝扫描序）；hIndex[i] 得到 offset 或 −2。
    /// wantNeighbors 时输出 hCompact（触及块的 offset，按首次命中顺序）与 hNeighbors（每块 26 个，−2＝无）。
    void ProcessFrame(const uint64_t* voxels, int count, int32_t* hIndex,
                      std::vector<int32_t>* hCompact = nullptr, std::vector<int32_t>* hNeighbors = nullptr);

    /// 只查不分配（getIndexOnly）：未分配块 → −2
    void LookupOnly(const uint64_t* voxels, int count, int32_t* out) const;

    uint32_t numBuckets() const { return numBuckets_; }
    int32_t blockCount() const { return nextBlock_; }
    /// 块坐标 → 块号（不存在返回 −1）
    int32_t blockId(int bx, int by, int bz) const;
    /// 26 邻居 offset（k<13 ? k : k+1 → (dx,dy,dz)），写入 out[26]
    void NeighborOffsets(int bx, int by, int bz, int32_t out[26]) const;

private:
    static uint64_t Pack(int bx, int by, int bz) {
        return (uint64_t(uint32_t(bx) & 0x1FFFFFu) << 42) | (uint64_t(uint32_t(by) & 0x1FFFFFu) << 21) | uint64_t(uint32_t(bz) & 0x1FFFFFu);
    }
    uint32_t numBuckets_;
    bool oneInsertPerBucket_;
    std::unordered_map<uint64_t, int32_t> blocks_;   // packed block coords → block id
    int32_t nextBlock_ = 0;
};

}  // namespace zfo
