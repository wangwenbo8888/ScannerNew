#pragma once
// ============================================================================
// zfo_store.h — 【261129 原版复刻引擎 ZFO】体素条目存储、输出记录、预分配
// ----------------------------------------------------------------------------
// 依据：docs/plans/orig-port/01-entry-store.md ①-1～①-3（字段表）、②-14（预分配 0x1807EBCC0）。
// 原版：条目 96 字节存放在 Impl+0x7450 的分块双端队列里；输出记录 28 字节在 *(Impl+0x73F8) 向量；
// 表 A（Impl+0x48..）按「线性体素号」存条目下标（−2＝空）：
//   linear = 块号·512 + mod8(x) + 8·mod8(y) + 64·mod8(z)，块号 = 显卡哈希表给的 offset>>9。
// 复刻件用下标代替指针：entries_ 下标＝原版条目下标；第二层条目放 l2_，entry.next 是 l2_ 下标（−1＝无）。
// 对账口径（01 §⑥-3）：按键配对，条目下标/idx4 不比。
// ============================================================================
#include <array>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "zfo/zfo_hash.h"

namespace zfo {

#pragma pack(push, 1)
/// 体素条目（原版 96 字节，字段偏移与原版相同）
struct Entry {
    uint8_t flags = 0;     // +0x00：bit0 法线朝向、bit2 已有参考视线、bit4 法线已定、bit6 法线锁定
    uint8_t cnt = 0;       // +0x01：观测计数
    uint8_t pad2 = 0;      // +0x02（原版不初始化）
    uint8_t pad3 = 0;      // +0x03
    int32_t idx4 = -1;     // +0x04：输出记录下标（−1＝没有）
    int32_t f8 = -1;       // +0x08：表 C 对偶条目下标（−1＝没有）
    float sumW = 0.0f;     // +0x0C：Σw
    float u[3] = {0, 0, 0};      // +0x10：参考视线方向（相机→格点，单位）
    float Sa[3] = {0, 0, 0};     // +0x1C：Σw·a
    float Sbb[6] = {0, 0, 0, 0, 0, 0};   // +0x28：Σw·b⊗b（xx, xy, xz, yy, yz, zz）
    float Saa[6] = {0, 0, 0, 0, 0, 0};   // +0x40：Σw·a⊗a（同序）
    int32_t next = -1;     // +0x58：第二层条目（l2_ 下标，−1＝无）；原版此处是 8 字节指针
    int32_t pad5C = 0;     // +0x5C：占位，保持 96 字节
};
/// 输出记录（原版 28 字节）
struct Rec {
    float pos[3] = {0, 0, 0};    // +0x00：创建时 K·g；预处理后 K·g + (m·n)n
    float n[3] = {0, 0, 0};      // +0x0C：法线（计数 ≥ 2 后算主成分写入）
    uint8_t valid = 0;           // +0x18：预处理里 |m|² < τ² 置 1
    uint8_t del = 0;             // +0x19：待删除
    uint8_t pad[2] = {0, 0};
};
#pragma pack(pop)
static_assert(sizeof(Entry) == 96, "Entry layout must match the original 96-byte entry");
static_assert(sizeof(Rec) == 28, "Rec layout must match the original 28-byte record");

namespace entry_flags {
constexpr uint8_t kNormalTowardCam = 0x01;   // bit0
constexpr uint8_t kHasRef = 0x04;            // bit2
constexpr uint8_t kNormalFixed = 0x10;       // bit4
constexpr uint8_t kNormalLocked = 0x40;      // bit6
}  // namespace entry_flags

/// 体素条目存储＋输出记录＋表 A
class VoxelStore {
public:
    /// 表 A：线性体素号 → 条目下标（−2＝空）。原版是按 10,240,000 分行的 int32 数组，这里用哈希表。
    int32_t At(int64_t linear) const;
    /// 线性体素号：off＝块 offset（块号<<9），(x,y,z)＝体素整数坐标
    static int64_t Linear(int32_t off, int x, int y, int z);

    /// 预分配【译：0x1807EBCC0】。对每条记录 j（按给定顺序）：off＝hIndex[j]；off<0 跳过；新体素则
    /// 压入记录 {pos＝(x·g, y·g, z·g), n＝0, valid＝0} 与条目 {idx4＝记录下标, f8＝−1, 其余 0}，表 A 指向它。
    /// 记录的 +0x24 标志字节非零时的「对偶条目」（表 C）在全部参考数据里从未出现，这里不实现（返回其计数）。
    /// 返回新建体素数；dualOut（可空）统计带对偶标志的记录数。
    int Preallocate(const uint64_t* voxels, const int32_t* hIndex, int count, float grid, const float* weights = nullptr, int* dualOut = nullptr);

    std::vector<Entry>& entries() { return entries_; }
    const std::vector<Entry>& entries() const { return entries_; }
    std::vector<Rec>& recs() { return recs_; }
    const std::vector<Rec>& recs() const { return recs_; }
    std::vector<Entry>& layer2() { return l2_; }
    /// 条目 idx 对应的体素整数坐标（预分配时从记录的体素编号解出；对账按键配对用）
    void VoxelKeyOf(int32_t idx, int out[3]) const {
        out[0] = voxelOf_[3 * size_t(idx)];
        out[1] = voxelOf_[3 * size_t(idx) + 1];
        out[2] = voxelOf_[3 * size_t(idx) + 2];
    }
    /// 邻居体素的线性号：从 linear 所在块出发偏移 (dx,dy,dz) 个块再加块内偏移 (lx,ly,lz)；块不存在返回 −2。
    /// 原版经「每块 26 邻居 offset 表」做同样的事（03 号笔记 §3.4）。
    int64_t NeighborLinear(int64_t linear, int dx, int dy, int dz, int lx, int ly, int lz) const;
    /// 从条目快照直接装载（对账用：把原版的条目/记录装进 store，再跑我们的构网）
    void LoadSnapshot(const std::vector<int32_t>& keys /*3 per entry*/, const std::vector<Entry>& entries, const std::vector<Rec>& recs);
    void Clear();                                     // ClearVoxelData：条目/记录/第二层/表 A 清空

private:
    std::vector<Entry> entries_;
    std::vector<Entry> l2_;
    std::vector<Rec> recs_;
    std::vector<int32_t> voxelOf_;                    // 每条目 3 个 int32
    std::unordered_map<int64_t, int32_t> tableA_;     // 线性号 → 条目下标
    std::unordered_map<int32_t, std::array<int32_t, 3>> blockCoord_;   // 块号 → 块坐标
    std::unordered_map<uint64_t, int32_t> blockIdOf_;                  // 块坐标（打包）→ 块号
    static uint64_t PackBlock(int bx, int by, int bz) {
        return (uint64_t(uint32_t(bx) & 0x1FFFFFu) << 42) | (uint64_t(uint32_t(by) & 0x1FFFFFu) << 21) | uint64_t(uint32_t(bz) & 0x1FFFFFu);
    }
};

}  // namespace zfo
