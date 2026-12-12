#pragma once
// ============================================================================
// vfg_table.h — 【M1 Task 6】融合域 GPU SoA 体素哈希表容器（设计 §4.1）
// ============================================================================
// 开放寻址 SoA（与 LaserCloudFuseCuda 同族）：
//   槽 ＝ { u64 key(0=空槽哨兵); f32 tsdf; f32 weight }，容量非 2 的幂（u64 取余探测）。
//
// —— 键语义（与 CPU vf_core.cpp:24-29 逐位同）——
//   键＝PackKey 20bit 补码：xs | (ys<<20) | (zs<<40)，每轴 20bit 掩码，
//   解包对 0x80000 位符号扩展（设备侧见 vfg_table.cuh 的 vfgPackKey/vfgUnpackKey）。
//   ⚠ PackKey(0,0,0)＝0 与空槽哨兵冲突 → **原点格不支持**（扫描域外，设计已
//   裁定可忽略；与 InstantMesh e05 例外同域）。键 0 传入本容器＝未定义行为。
//
// —— 确定性合同（设计 §3/§4.1）——
//   · 探测：h = vfgHash64(key) % cap（同族 LaserCloudFuseCuda 先例：先混合后
//     取余——纯 key%cap 是 PackKey 轴的线性映射，相邻体素键相邻落位会产生
//     超长探测簇；混合器为纯函数，布局确定性不受影响），
//     线性回绕 h,h+1,...，**上限 kMaxProbes=128 探测**（Task 11 Phase A 裁定，
//     见 ErrorBits 下常量注）——超限＝可观测硬错（置 sticky
//     错误旗标 kErrProbeOverflow，绝不静默）。
//   · 扩容：occupied > kGrowLoadFactor(0.5)×cap → cap += growBy（默认 +8M，
//     调用方按在线 4M/收工 16M 场景自行设定容量与增量——容器不硬编码
//     sizing 策略）。0.7→0.5＝Task 11 Phase A 裁定（0.7 负载下 12M 键最长簇
//     破 32 探测窗的统计不相容修正）。
//     实现＝compact 活跃键 → cub radix 按 key 升序排序 → 新表**升序逐键重插**
//     （单线程顺序 replay kernel）→ 重放后布局＝键集合的确定函数。
//   · 规范序导出 canonicalExport：按 key 升序的 {key,tsdf,weight} 紧凑数组
//     （D2H）——GPU 自复现 byte 级的载体（设计 §2.4-6：**原始槽数组布局不作
//     复现对象**）；也是 M1 Task 12 对拍工具的地基。
//
// —— 错误态纪律（照 Task 1 骨架 allocFailed_ 先例）——
//   sticky：置位后 tableUpsert/tableFind/tableGrowIfNeeded/canonicalExport 入口
//   查位拒载（返回 false）；tableClear 复位（新起始）；tableDestroy 释放一切。
//   分配失败＝CALIB_LOG_ERROR ＋ 空表＋错误位（不 throw——上层按容量判空降级）。
//
// —— 调用方契约 ——
//   · 本头文件的 host 接口全部同步语义（默认流＋返回前同步）；K0-K5 生产路径
//     直接调 vfg_table.cuh 设备探测函数（自带流纪律）。
//   · 同一 tableUpsert 批内重复键＝调用方契约违规（值未定义，槽计数仍唯一）。
// ============================================================================
#include <cstddef>
#include <cstdint>
#include <vector>

namespace vfg {

// —— sticky 错误位（可叠加）——
enum ErrorBits : uint32_t {
    kErrNone          = 0,
    kErrAlloc         = 1u << 0,   // cudaMalloc/临时缓冲分配失败（空表）
    kErrCuda          = 1u << 1,   // CUDA API/内核发射失败
    kErrProbeOverflow = 1u << 2,   // 设备侧探测超限（kMaxProbes 上限，硬错）
};

// —— 探测/扩容政策常量（host 合同头——Task 11 Phase A 裁定，仿真证据见
//    tests/test_zg_gpu_fusion.cpp VfgTableSim.ProbeChainSimulation＋plan 附录 C）——
// 12M 键顺序仿真（产线口径空间游程键流）：α=0.5 最长簇 56（并发无序探测
// 尾部 ×1.2 → 68；锚点交叉核对 197k@50%＝34≈Task 10 实测 28）。建议起点
// 「kMaxProbes=64＋α=0.5」被仿真证伪（56×1.2×1.5=102>64）；α=1/3 虽只需
// 44，但 12M 键需 36M 槽（576MB）且扩容梯多两跳——裁定：**kMaxProbes=128
// ＋α=0.5**（102≤128，余量 25%；表 24M 槽＝384MB 贴设计 §4.5 预算）。
// 判定门＝ceil(maxSeq×1.2)×1.5 ≤ kMaxProbes（仿真常驻回归）。
constexpr uint32_t kMaxProbes = 128;
constexpr double kGrowLoadFactor = 0.5;   // occupied > 0.5×cap → cap += growBy

/// 规范序导出记录（16B 紧凑无填充，可直接 memcmp 做 byte 级对拍）
struct CanonicalRecord {
    uint64_t key;
    float tsdf;
    float weight;
};
static_assert(sizeof(CanonicalRecord) == 16, "CanonicalRecord 须 16B 紧凑");

struct Table {
    uint64_t* keys = nullptr;    // 0=空槽；PackKey 20bit 补码
    float* tsdf = nullptr;
    float* weight = nullptr;
    size_t capacity = 0;         // 非 2 的幂（取余探测）
    size_t occupied = 0;         // host 镜像（滞后读：操作内部 tablePollState 刷新）
    // —— 设备侧状态（host 勿直改；poll 同步刷新镜像）——
    unsigned long long* d_count = nullptr;   // 设备侧占用计数（CAS 占槽原子累加）
    uint32_t* d_error = nullptr;             // 设备 sticky 错误旗标
    // —— 错误态：sticky flag（见头注释纪律）——
    uint32_t error = 0;
    // —— 扩容参数（调用方设定；默认 +8M 槽）——
    size_t growBy = size_t(8) << 20;
};

/// CUDA 设备可用性（缺席→测试 GTEST_SKIP 用；不置任何错误态）。
/// 命中时副作用＝cudaSetDevice(0)：绑定 0 号设备上下文（多卡场景调用方须知）。
bool cudaAvailable();

/// 建表：cudaMalloc 全检（keys/tsdf/weight/d_count/d_error＋keys 清零）。
/// cap<1 或分配失败 → CALIB_LOG_ERROR ＋ 空表（capacity=0）＋ error 置位。
Table tableCreate(size_t cap);

/// 释放全部设备内存并复位为空表（空表/错误态下安全）。
void tableDestroy(Table&);

/// 清表：keys memset 0 ＋ 计数/错误旗标复位（保容量保指针）。
void tableClear(Table&);

/// 批量插入或覆盖（host 数组 H2D；键已存在→覆盖 tsdf/weight，不占新槽）。
/// 内部：poll → 拒错 → 上传 → upsertKernel（CAS 占槽＋单写）→ poll。
/// 不自动扩容（sizing 策略归调用方——收 K5 帧序编排放 tableGrowIfNeeded）。
bool tableUpsert(Table&, const uint64_t* keys, const float* tsdf,
                 const float* weight, size_t n);

/// 批量查找（D2H 读回）。foundOut/tsdfOut/weightOut 均可空；miss 时输出不写。
/// 探测超限＝硬错（返回 false＋置位）；查不到≠错误（found=false）。
bool tableFind(Table&, const uint64_t* keys, size_t n, float* tsdfOut,
               float* weightOut, bool* foundOut);

/// 扩容策略：occupied > kGrowLoadFactor(0.5)×cap 时 cap += growBy（内部
/// while 直至负载≤0.5；Task 11 Phase A 裁定——12M 键仿真证据见
/// VfgTable.ProbeChainSimulation）。
/// 实现＝compact → cub radix 升序 → 新表升序逐键重插（布局确定）。
/// 无需扩容＝直通 true；错误 sticky 拒载。
bool tableGrowIfNeeded(Table&);

/// 规范序导出：compact → cub radix 按 key 升序 → gather 成 CanonicalRecord[]
/// → D2H。空表→0 记录 true。这是 byte 级自复现与 M1 对拍的地基。
bool canonicalExport(Table&, std::vector<CanonicalRecord>& out);

/// D2H 同步刷新 occupied/error 镜像（返回 occupied）。诊断/编排用；
/// 上述操作内部已含 poll，常规调用方无须显式调。
size_t tablePollState(Table&);

/// 错误位→诊断文本（静态串，勿 free）
const char* errorText(uint32_t bits);

/// PackKey host 侧端口（与 vf_core.cpp:24-29 逐位同；测试对拍用）。
/// 设备侧版本见 vfg_table.cuh（K0 消费）。
inline uint64_t packKey(int32_t x, int32_t y, int32_t z) {
    const uint64_t xs = static_cast<uint32_t>(x) & 0xFFFFF;
    const uint64_t ys = static_cast<uint32_t>(y) & 0xFFFFF;
    const uint64_t zs = static_cast<uint32_t>(z) & 0xFFFFF;
    return xs | (ys << 20) | (zs << 40);
}

}  // namespace vfg
