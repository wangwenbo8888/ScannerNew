#pragma once
// ============================================================================
// vfg_mc.h — 【M3 Task 16＋Task 17＋Task 18】M3 域：M1 活跃立方体枚举
//            mcGather＋M2 发射核 mcEmit＋M3 归并 mcCompact（host API）
// ============================================================================
// 语义（设计 §2.3；CPU 金标准 vf_core.cpp:203-245 MarchingCubes 锚枚举段的
// 设备镜像——数学本体一行不改的对照源）：
//   · 1 槽/线程 grid-stride 扫表（空槽早退——GPU 模式 key!=0 即 valid，
//     无软删）；unpack 锚格 (kx,ky,kz)。
//   · 8 角存在性探测：vfgProbeFind(vfgPackKey(kx+off[i]))——角偏移 D 位序
//     表与 vf_core.cpp:128-129 kCornerOff 逐位同（步长 1＝D-T4" 261121
//     裁定）。**vote 模式射线门已删**（设计 §2.1：射线恒 (0,0,1) 恒过门＝
//     死门——只查存在性；miss＝整立跳，「未观测角读 +1」在全过门下是
//     死值）。found==8 才发活跃键（CPU :245 any_found!=8 continue 同义）。
//   · 发键：slotIdx=atomicAdd(d_count,1)——**序非确定**（原子发槽；Task 18
//     排序吸收，本层合同＝集合语义）。**容量门前置**：slotIdx>=cap →
//     atomicOr 设备哨兵（硬错，绝不静默）＋atomicSub 回退（count 只计
//     成功的）＋不写。
//   · 活跃数上界＝occupied（每占用槽至多一个锚）——容量由调用方管理
//     （收工编排建议 cap=occupied；容量不足＝设备哨兵硬错，绝不静默截断）。
//
// —— 错误纪律（照 vfg_table/vfg_fuse 先例：sticky＋log，不 throw）——
//   · 列表侧：容量溢出置 kMcErrOverflow（设备哨兵→host 粘性镜像）；分配/
//     CUDA 失败置 kMcErrAlloc/kMcErrCuda。置位后 mcGather 入口拒载；
//     activeListClear 复位（新起始）；activeListDestroy 释放一切。
//   · 表侧：探测超限经 vfgProbeFind 自动置表位 kErrProbeOverflow——
//     mcGather 返回前 poll 聚合后拒载，并镜像 kMcErrProbeOverflow 到列表
//     位（诊断保真——applyVotes 遗留 M2 同款裁定）。
//   · ⚠ 原点格键 0＝空槽哨兵（vfg_table.h 登记）——不支持的既有约束沿用。
//
// host 接口同步语义（发射 stream＋返回前同步该流）——沿 vfg_fuse.h 惯例。
// ============================================================================
#include <cuda_runtime.h>  // cudaStream_t

#include <cstddef>
#include <cstdint>
#include <vector>

#include "vfg_fuse.h"    // VoteSegment（C2 段表布局复用——K3a 单一定义）
#include "vfg_table.h"   // vfg::Table

namespace vfg {

/// sticky 错误位（可叠加；纪律同 ErrorBits/SplatErrorBits）
enum McErrorBits : uint32_t {
    kMcErrNone = 0,
    kMcErrAlloc = 1u << 0,          ///< 活跃列表/票据仓分配失败（粘性）
    kMcErrCuda = 1u << 1,           ///< CUDA API/内核失败（粘性）
    kMcErrOverflow = 1u << 2,       ///< 活跃写槽 ≥cap（设备哨兵转发；粘性硬错）
    kMcErrProbeOverflow = 1u << 3,  ///< 表侧探测超限镜像（诊断保真）
    kMcErrEdgeOverflow = 1u << 4,   ///< 【Task 17】棱票写槽 ≥cap（粘性硬错）
    kMcErrTriOverflow = 1u << 5,    ///< 【Task 17】三角票写槽 ≥cap（粘性硬错）
    kMcErrBlendNonIdempotent = 1u << 6,  ///< 【Task 18】C2 段内 pos 位模式不全同（防线硬错）
    kMcErrEkeyMiss = 1u << 7,       ///< 【Task 18】C5 ekey 二分 miss（防御硬错——发射同构下不可达）
};

/// 错误位→诊断文本（静态串，勿 free）——照 errorText/splatErrorText 先例
/// （多位置位时报首个命中位；完整位形以调用侧十六进制打印为准）
const char* mcErrorText(uint32_t bits);

/// M3 活跃立方体列表（host 侧；容量调用方管理——上界＝occupied）
struct ActiveList {
    uint64_t* d_keys = nullptr;   ///< 活跃锚键数组（设备；发射序非确定）
    unsigned* d_count = nullptr;  ///< 活跃计数 u32（设备；只计成功写入）
    uint32_t* d_error = nullptr;  ///< 设备 sticky 错误旗标（容量溢出哨兵）
    size_t cap = 0;               ///< 容量（锚数计）
    uint32_t error = 0;           ///< host sticky 镜像（置位后 mcGather 拒载）
};

/// 建列表：分配 d_keys/d_count/d_error（全清零）。cap<1 或分配失败 →
/// log＋粘性错误＋false（tableCreate 先例）。
bool activeListCreate(ActiveList&, size_t cap);

/// 释放全部设备内存并复位为空列表（空列表/错误态安全）
void activeListDestroy(ActiveList&);

/// 清列表：计数/错误旗标复位（保容量保指针——粘性错误的新起始）
void activeListClear(ActiveList&);

/// 当前活跃数（D2H 同步；错误态/未建 → SIZE_MAX）
size_t activeListCount(const ActiveList&);

/// D2H 取前 count 个活跃键（同步；count>cap 或错误态 → false）
bool activeListDownload(const ActiveList&, size_t count,
                        std::vector<uint64_t>& out);

/// 【M3 Task 16】M1 活跃立方体枚举：表内 8 角全过（存在性）的锚键原子
/// 发入活跃列表（核语义见头注释；实现见 vfg_mc.cu）。前置：表/列表健康
/// （双 sticky 门——列表位＋表位 poll 后查）。活跃计数经 activeListCount
/// 读。空表＝零锚直通 true（扫表无命中）。
bool mcGather(Table&, ActiveList&, cudaStream_t stream);

// ============================================================
// 【M3 Task 17】M2 发射核 mcEmit——票据结构＋双票据仓＋host API
// ============================================================
// 语义（设计 §2.3/§4.2＋plan Task 17；CPU 金标准 vf_core.cpp:247-375 发射
// 段的设备镜像——每步旁注 CPU 行号，数学一律经 vfg_math.h M3 法典段）：
//   · 每活跃锚一线程（核直读活跃计数——发射前无写者）；8 角**重查**取
//     tsdf（M1 未缓存 tsdf；链全 8 探测＝CPU :233-245「chains all 8」，
//     miss＝未过门整跳〔读 +1.0＝CPU SdfAt :174-178 口径〕，超限＝表位
//     哨兵已置 host poll 后硬错）。
//   · inside[i]＝sdf[i]<0.0（CPU :238，iso=0）；cubeindex＝Σinside[i]<<i
//     （D 位序＝kMcCornerOff 位权，CPU :247-249）；表门三联
//     edgeTable[ci]∈{0,0xFF} 或 triTable[ci][0]==0xFF 拒（CPU :253-255）。
//   · io/oo 质心 double（i 升序累加——加法序＝位级契约，CPU :311-322）；
//     dir＝oo/no−io/ni。
//   · 三角循环 k∈{0,3,6,9,12}——**全 5 槽**（CPU :324；禁抄 InstantMesh
//     第 4/5 三角丢弃缺陷）；vertexOnEdge（t 插值＋clamp＋D-MC1' 棱键，
//     CPU :265-283）；**锚碰撞门先**（三棱键两两不等，CPU :333-338）、
//     **L1 退化门后**（三对曼哈顿 ≥1e-6，raw pos，CPU :339-351）；
//     wound 位＝(u×w)·dir<0（CPU :357-371——raw pos 判定：设计 §2.3 顶点
//     混合幂等性 (p+p)·0.5=p 下与 CPU 注册后位置判定等价）。
//   · 发射：3×EdgeTicket{ekey, raw pos}＋1×TriTicket{cubeKey=锚键,
//     slot=k/3（表位不压实）, wound, ekey[3]（表序）}；游标原子分配＋
//     **容量门前置硬错**（超限 atomicSub 回退＋设备哨兵——count 只计成
//     功的；Task 16 先例）。发射序非确定（Task 18 排序吸收——层合同＝
//     集合语义）；容量上界：棱 15×活跃数、三角 5×活跃数（调用方管理）。
//   · 溢出残票：棱票发后才试三角票——三角票溢出时该三角棱票已写（孤
//     票）。硬错下输出整体作废，不构成合同缺口。
//
// —— 错误纪律（照 mcGather：sticky＋镜像；各仓位独立保真）——
//   · 棱仓位 kMcErrEdgeOverflow／三角仓位 kMcErrTriOverflow：各自设备
//     哨兵→host 粘性镜像（一仓溢出不毒化另一仓——诊断保真）。
//   · 表侧探测超限：poll 后镜像 kMcErrProbeOverflow 到**两仓**（发射整
//     体失败，两输出俱不可用）；CUDA API 失败同理置两仓 kMcErrCuda。
//   · 输入侧死态（表/列表 sticky 或 not-ready）：置**死组件自身**位后拒
//     载——健康方不毒化（mcGather 先例）。置位后 mcEmit 入口拒载；
//     edgeStoreClear/triStoreClear 复位（新起始）。
//   · 表数据（edgeTable/triTable）：include 产线头 ../src/vf_mc_tables.h
//     （单一事实源——搬不抄），设备 __constant__ 镜像首调一次 H2D（失败
//     ＝粘性硬错）。
// ============================================================

/// M3 棱票据（24B）：ekey＝D-MC1' 棱键（两端点键有序混合——同棱必同键，
/// 跨立方体共享顶点的合同锚）；(px,py,pz)＝raw 插值位置（key 空间 float
/// ——CPU :271-273 同式截转；幂等口径＝注册后位置）。_pad 写 0 不读。
struct EdgeTicket {
    uint64_t ekey;
    float px, py, pz;
    uint32_t _pad;
};
static_assert(sizeof(EdgeTicket) == 24, "EdgeTicket 须 24B 紧凑");

/// M3 三角票据（40B）：cubeKey＝锚格键；slot＝triTable 三角槽位 k/3
/// （0..4——过滤跳槽不压实，保留表位溯源；Task 18 按 (cubeKey,slot) 全序
/// 展开）；wound＝绕向位（1＝(u×w)·dir<0——展开时换后两 ekey 序）；
/// ekey[3]＝三顶点棱键（表序）。_pad/pad2 写 0 不读。
/// （设计 §4.2 标注 48B 系算术笔误：字段逐一相加 8+1+1+2+4+24＝40，
///  自然对齐后仍 40——以本 static_assert 为准。）
struct TriTicket {
    uint64_t cubeKey;
    uint8_t slot;
    uint8_t wound;
    uint16_t _pad;
    uint32_t pad2;
    uint64_t ekey[3];
};
static_assert(sizeof(TriTicket) == 40, "TriTicket 须 40B 紧凑");

/// M3 棱票据仓（host 侧 grow-only；跨帧复用——容量只增不减，扩容经
/// Destroy+Create 重建；参考 TicketStore 先例）。错误纪律同 ActiveList。
struct EdgeStore {
    using Ticket = EdgeTicket;
    EdgeTicket* d = nullptr;      ///< 票据数组（设备）
    unsigned* d_count = nullptr;  ///< 票数 u32（只计成功写入）
    uint32_t* d_error = nullptr;  ///< 设备 sticky 错误旗标（溢出哨兵）
    size_t cap = 0;               ///< 容量（票数计）
    uint32_t error = 0;           ///< host sticky 镜像（置位后 mcEmit 拒载）
};

/// M3 三角票据仓（同上）
struct TriStore {
    using Ticket = TriTicket;
    TriTicket* d = nullptr;
    unsigned* d_count = nullptr;
    uint32_t* d_error = nullptr;
    size_t cap = 0;
    uint32_t error = 0;
};

/// 建仓（×2）：分配 d/d_count/d_error（全清零）。cap<1 或分配失败 →
/// log＋粘性错误＋false（activeListCreate 同款）。
bool edgeStoreCreate(EdgeStore&, size_t cap);
bool triStoreCreate(TriStore&, size_t cap);

/// 释放全部设备内存并复位（空仓/错误态安全）
void edgeStoreDestroy(EdgeStore&);
void triStoreDestroy(TriStore&);

/// 清仓（×2）：计数/错误旗标复位（保容量保指针——粘性错误的新起始）
void edgeStoreClear(EdgeStore&);
void triStoreClear(TriStore&);

/// 当前票数（×2；D2H 同步；错误态/未建 → SIZE_MAX）
size_t edgeStoreCount(const EdgeStore&);
size_t triStoreCount(const TriStore&);

/// D2H 取前 count 笔（×2；同步；count>cap 或错误态 → false）
bool edgeStoreDownload(const EdgeStore&, size_t count,
                       std::vector<EdgeTicket>& out);
bool triStoreDownload(const TriStore&, size_t count,
                      std::vector<TriTicket>& out);

/// 【M3 Task 17】M2 发射：活跃列表每锚一线程——cubeindex＋插值＋棱键＋
/// 两道门＋绕向位 → 3×EdgeTicket＋1×TriTicket 原子发入双仓（核语义见上
/// 节注释；实现见 vfg_mc.cu）。前置：表/列表/两仓健康（sticky 门——表位
/// poll 后查）；计数经 edgeStoreCount/triStoreCount 读（返回时已同步）。
/// 空活跃列表＝零票直通 true。建议容量：棱 15×活跃数、三角 5×活跃数。
bool mcEmit(Table&, ActiveList&, EdgeStore&, TriStore&, cudaStream_t stream);

// ============================================================
// 【M3 Task 18】M3 归并 mcCompact——排序→顶点表→索引→法向（host API）
// ============================================================
// 语义（设计 §3.4.8＋plan Task 18〔规格审查修正版〕；CPU 金标准
// vf_core.cpp:285-413 注册/绕向/法向段＋vf_impl.cpp:401-402 Reconstruct 尾
// 世界化的设备镜像）——七个子趟：
//   · C1 棱票排序：cub SortPairs（key＝ekey u64 升序 stable；value＝
//     EdgeTicket 24B 纯搬运——K2 先例；begin/end_bit 全 64、临时缓冲共用
//     纪律照 vfg_sort.cu）。段内并列序非确定是**良性**的：C2 代表取 min
//     （序无关）。**store 输入零改动**（排序结果落 MeshOut scratch——
//     mcCompact 幂等可重入，双跑确定性不依赖 store 内部序）。
//   · C2 段边界＋代表（K3a 同款：flag＋cub ExclusiveSum＋compact 得段表
//     ——VoteSegment 布局＋末段哨兵同式）；每段一线程扫段（段＝共享同棱
//     的相邻立方体票数，棱由 ≤4 立方体共享）：
//     —— 代表＝段内 pos 位模式字典序最小者（(fbits(px),fbits(py),
//        fbits(pz)) 三元组全序取 min——多重集固定 → min 确定，**不依赖
//        段内并列序/两写恒同**〔Task 17 规格审查 ⚠-1 义务〕）；
//     —— 全同校验（防线）：段内任一票对代表的三分量位偏差 ≠0 →
//        kMcErrBlendNonIdempotent 硬错。实现＝对代表的位偏差 XOR 取值＋
//        **OR 折叠**累积：纯 XOR 折叠在 {p,p',p,p'} 偶重差异模式下互相
//        消没（漏检）——OR 组合子检测严格更强（含 XOR 可检出全部情形，
//        且无误报——全同时每项偏差恒 0）。
//     ⚠⚠【Task 18 实测裁定登记——防线前提修正】设计前提「实践恒同 ~2⁻⁴⁷」
//     仅对**同棱双重舍入**成立（实测 702 切棱两角色序位级全同 0 例偏差）；
//     但 **D-MC1' ekey 存在异棱结构性碰撞**（混合式 (min·M)^max 在 20bit
//     格点键空间的碰撞——与舍入无关）：实测原位球壳 36≤r²≤64 含 1 对
//     （(−2,2,−6)-(−1,2,−6) vs (2,−3,5)-(3,−3,5) 同键）；类平面场
//     （slab，产线 TSDF 面形态）~10⁻³/棱碰撞率（3659 棱 6 例）。CPU 金
//     标准对此**静默合并＋发射序混合**（unordered_map 序——位级不可复
//     现）；本防线按规格**硬错**（不静默）→ 含碰撞场 mcCompact 失败＝
//     预期行为。生产影响（Task 19/20 前须重裁）：碰撞场 GPU Reconstruct
//     将拒产——候选重裁：①防线降级为容忍＋代表＋计数登记（对齐 CPU 合
//     并语义，计数仍相等——本实现 rep=min 已确定性兼容该裁定）②ekey 加
//     宽（第二独立混合——破坏 CPU 计数对拍，须连 CPU 同改）。测试侧
//     前置扫描（runMeshParity）拦碰撞场并报机理。
//     —— 段代表写 keypos[段号]（key 空间）；**顶点 vid＝段号＝ekey 升序
//        秩**（Get 五件套的顶点序合同——ekey 全序直接满足）。
//   · C3 世界化：d_verts＝keypos×grid（CPU vf_impl.cpp:401-402 `v *= g`
//     字面形——float×float；grid＝opt.grid_size **float 原值**；
//     vfgMcWorldComp）。
//   · C4 三角票排序：复合键 u64＝(cubeKey<<3)|slot（slot≤4 三位、
//     cubeKey 60 位→63 位无碰撞；(锚,槽) 每票唯一→键唯一，序确定不依赖
//     stable）。升序＝(锚键,表槽) 全序合同；tri_rank＝排序序号＝**规范
//     三角序**。
//   · C5 展开：每排序三角票一线程——3 ekey 在 C2 唯一 ekey 数组二分→
//     idx 三元组（miss＝kMcErrEkeyMiss 防御硬错——棱票/三角票发射同构下
//     不可达，绝不静默）；wound=1 → 换后两 idx 序（本头 Task 17 节约定＝
//     CPU :370-371 swap(b,c) 同决策）；写 d_indices[3·tri_rank]。面法向
//     （float 叉积 vfgMcFaceNormal，输入＝key 空间代表位置＝CPU 注册后
//     位置幂等口径）×3 法向票据 {key=(vid<<32)|tri_rank, n}。
//   · C6 法向：票据按 (vid,tri_rank) 排序（键唯一）→ 每顶点一线程组内
//     串行累加（0.0f 起＝CPU assign(0.0f) 位级同源）＋vfgMcNormalFinalize
//     归一（n<1e-20f→(0,0,1) 原条件照抄）。**K-ulp 受控偏差登记（D4
//     材料）**：累入序＝tri_rank 规范序 ≠ CPU 发射序（锚迭代序）→ 法向
//     差数 ulp（单锚场两侧同槽序→位级同；多锚场实测见测例输出）。
//   · C7 计数 host 镜像（nseg 回读已于 C2 内完成——scan[n-1]+flags[n-1]
//     D2H 同式；C7 仅 vertCount=nseg/triCount=nT 落 MeshOut 供
//     meshOutDownload 拼装一次 D2H：verts+normals+indices）。
//
// —— 错误纪律（照 mcEmit：sticky＋设备哨兵→host 镜像；绝不静默）——
//   · mcCompact 自段错误落 **MeshOut**（输出组件位）：kMcErrBlendNon-
//     idempotent（C2 全同校验）/kMcErrEkeyMiss（C5 防御）/kMcErrAlloc/
//     kMcErrCuda。输入侧死态（仓 sticky/not-ready）置**死组件自身**位后
//     拒载——健康方不毒化（mcEmit 先例）；表侧 sticky poll 后镜像 mo
//     （诊断保真）。置位后 mcCompact 入口拒载；meshOutClear 复位。
//   · 容量：输出/scratch 全在 mcCompact 内 grow-only 配给（计数在本段
//     内确定——无调用方容量上界管理面；分配失败＝kMcErrAlloc 硬错）。
//     显存峰值优化（in-place ping-pong 化排序副本）登记 Task 28 探针。
// ============================================================

/// M3 法向票据（C5 产出、C6 消费的内部中间产物——MeshOut scratch 载体）：
/// key＝(vid<<32)|tri_rank（vid＝C2 段号、tri_rank＝C4 序号——键唯一，
/// 排序确定不依赖 stable）；(nx,ny,nz)＝面法向（vfgMcFaceNormal——同一
/// 三角的三票据同值）。_pad 写 0 不读。
struct NormalTicket {
    uint64_t key;
    float nx, ny, nz;
    uint32_t _pad;
};
static_assert(sizeof(NormalTicket) == 24, "NormalTicket 须 24B 紧凑");

/// M3 输出仓（host 侧；scratch grow-only 跨帧复用——TicketStore K2/K3
/// scratch 同款纪律）。d_verts/d_normals/d_indices＋counts 为 Task 19
/// 收工 D2H 的数据面（meshOutDownload 一次拼装）；scratch 字段归 mcCompact
/// 内部配给（调用方勿手动动）。
struct MeshOut {
    float* d_verts = nullptr;        ///< 世界系顶点 3f/顶点（vid=ekey 升序秩）
    float* d_normals = nullptr;      ///< 法向 3f/顶点（C6）
    uint32_t* d_indices = nullptr;   ///< 三角索引 3u32/三角（规范三角序）
    uint32_t* d_error = nullptr;     ///< 设备 sticky 哨兵（C2 全同/C5 miss）
    size_t vertCap = 0;              ///< 顶点面元素容量（float 计＝3×顶点数；d_verts/d_normals/d_keypos 同尺）
    size_t triCap = 0;               ///< 三角面元素容量（3×三角数；d_indices u32 计、法向票据/键按票据计）
    size_t vertCount = 0;            ///< host 镜像（mcCompact 填；顶点数计）
    size_t triCount = 0;             ///< host 镜像（mcCompact 填；三角数计）
    uint32_t error = 0;              ///< host sticky 镜像（置位后 mcCompact 拒载）
    // —— 归并 scratch（grow-only；mcCompact 内部配给）——
    uint64_t* d_ekeys_in = nullptr;       ///< C1 键抽取（AoS 票→连续 u64）
    uint64_t* d_ekeys_out = nullptr;      ///< C1 排序键输出
    EdgeTicket* d_edges_sorted = nullptr; ///< C1 排序棱票（store 输入不改）
    size_t edge_sort_cap = 0;
    uint32_t* d_eflags = nullptr;         ///< C2 段首旗标
    uint32_t* d_escan = nullptr;          ///< C2 旗标 exclusive scan（＝段下标）
    VoteSegment* d_esegs = nullptr;       ///< C2 段表（+1 哨兵段——K3a 同式）
    uint64_t* d_uniq = nullptr;           ///< C2 唯一 ekey 数组（升序——C5 二分）
    float* d_keypos = nullptr;            ///< C2 段代表 key 空间位置（C3/C6 输入）
    size_t seg_cap = 0;
    uint64_t* d_tkeys_in = nullptr;       ///< C4 复合键抽取
    uint64_t* d_tkeys_out = nullptr;      ///< C4 排序复合键输出
    TriTicket* d_tris_sorted = nullptr;   ///< C4 排序三角票
    size_t tri_sort_cap = 0;
    NormalTicket* d_nt = nullptr;         ///< C5 法向票据（tri_rank 序）
    NormalTicket* d_nt_sorted = nullptr;  ///< C6 排序法向票据
    uint64_t* d_nt_keys_in = nullptr;     ///< C6 键抽取
    uint64_t* d_nt_keys_out = nullptr;    ///< C6 排序键输出
    void* d_cub_tmp = nullptr;            ///< cub 临时（三排序＋scan 共用；查询按实际 n——K2 纪律）
    size_t cub_tmp_bytes = 0;
};

/// 建仓：分配 d_error（清零）。失败＝粘性错误＋false（activeListCreate 先例）
bool meshOutCreate(MeshOut&);

/// 释放全部设备内存并复位（空仓/错误态安全）
void meshOutDestroy(MeshOut&);

/// 清仓：设备哨兵 memset＋计数/错误位复位（保容量保指针——新起始；
/// memset 失败＝粘性 kMcErrCuda——activeListClear 同款纪律）
void meshOutClear(MeshOut&);

/// 一次 D2H 拼装 verts+normals+indices（C7；同步默认流——mcCompact 返回
/// 时已同步。错误态/not-ready/计数超容 → false）
bool meshOutDownload(const MeshOut&, std::vector<float>& verts,
                     std::vector<float>& normals,
                     std::vector<uint32_t>& indices);

/// host 票据注入（×2）：H2D＋计数置 n（固定输入序的测试/确定性重放入口
/// ——ticketStoreUpload 先例；n>cap＝kMcErrOverflow 粘性硬错——mc 仓扩容
/// 走 Destroy+Create 重建，见 EdgeStore 头注；n==0＝清计数直通）。
bool edgeStoreUpload(EdgeStore&, const EdgeTicket* h, size_t n);
bool triStoreUpload(TriStore&, const TriTicket* h, size_t n);

/// 【M3 Task 18】M3 归并：EdgeStore＋TriStore → 世界系顶点/法向/三角索引
/// （C1-C7 子趟语义见上节注释；实现见 vfg_mc_compact.cu——cub 编译隔离
/// TU〔vfg_sort.cu 先例〕，vfg_mc.cu 保持无 cub 快迭代）。grid＝世界化
/// 尺度（float 原值——C3）。前置：表/两仓/MeshOut 健康（sticky 门——表位
/// poll 后查）；票数经 edgeStoreCount/triStoreCount 已定（mcEmit 同步语义
/// 返回后）。空棱仓＝空网格直通 true（vertCount=triCount=0——零三角网格
/// 的法向仍按退化约定逐顶点 (0,0,1)，与 CPU 零累加路径位级同）。返回前
/// 同步该流。
bool mcCompact(Table& t, float grid, EdgeStore& es, TriStore& tst, MeshOut& mo,
               cudaStream_t stream);

}  // namespace vfg
