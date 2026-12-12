#pragma once
// ============================================================================
// zfo_integrate.h — 【261129 原版复刻引擎 ZFO】积分本体：BIG-A（0x1807B2FB0，每帧线程池路径）
// ----------------------------------------------------------------------------
// 依据：docs/plans/orig-port/02c-biga-stages.md（BIG-A 完整流程、三段邻域细化、规则表）、
// 02b-integration-core.md（加 0x1807B1A00、判断 0x1807AF760、两层合并 0x1807AF990、同帧合并
// 0x1807AFD60/0x1807B2140、定稿 0x1807B0BB0、一致性替换 0x1807B09C0 的逐条译文与调用约定）、
// 02a-integration-dataflow.md §2.4～2.5/§6.3（线程 B 作业块、预分配、切片、串行语义）、
// 01-entry-store.md ①-3（条目字段）。
// 2025.3 EXE 的 InsertFrames 路径（O[4]=1）：线程 B 先串行「预分配」（0x1807EBCC0），再由积分池对
// 「上一帧」的观测记录跑 BIG-A——每条记录走闸门→加→（入 B1 批 | 立即定稿）→入 N1；之后每条记录末尾
// 按序检查 N1→B1→N2→B2→N3 批满即处理；只有加，没有减、没有老化。Options 只用 [3]/[6]/[7]，默认全 0。
// 工人间的次序：原版 12 个池工人并发，但参考机的有效并发数是 8（12 个分片里 8 个先跑、4 个等工人空出来；细化读的是
// 邻居「当时」的法线，跨工人的先后会改变细化的末位）；IntegrateParams::schedule/workers/tailCost 给出一种确定的交错（默认池模型）。
// 片内严格照 BIG-A 自身的批处理次序。
// 对账口径（检查工具 zfo_check integrate，R2 真实档案 12 帧；块哈希竞争隔离后）：第 1～9 帧全部逐位相同
// （41390／70143／111492／133059／136091／176864／189549／202079／233708 条），第 10／11 帧差 25／72 条
// （0.01%／0.03%，全在新扫到的稠密区域、都含跨分片邻居、累加量逐位相同）；S4 第 1 帧 3829 条里 3827 条逐位相同
// （差的是 2 个 bit0，原版自身两遍第 1 帧也有 3 个 flags 不同）。生产哈希（全部分配）下 R2 第 1 帧共同键全同，
// 第 2 帧起共同键上的差异全部源自键集合差（原版显卡块分配竞争丢的块，zfo_hash，不在本模块）。
// ============================================================================
#include <cstdint>
#include <memory>
#include <vector>

#include "zfo/zfo_store.h"
#include "zfo/zfo_types.h"

namespace zfo {

struct IntegrateParams {
    float grid = 0.5f;      // Impl+0x00（g）
    float tau2 = 0.0f;      // Impl+0x18（本帧自适应半径²；BIG-A 的球窗不用它——见 IntegrateFrame 注释里的 τ²）
    int threads = 12;       // 工作线程数（原版每线程一份工作区 P，批与细化都按线程独立进行）
    uint8_t opt3 = 0;       // Options[3]
    uint8_t opt6 = 0;       // Options[6]
    uint8_t opt7 = 0;       // Options[7]
    /// 相机位置【Impl+0x40F0/0x4110/0x4130 ＝ 上一次关键帧位姿的平移，float】：视线 u＝unit(cam − K·g)。
    /// 由调用方按帧给出（对账时＝被积分那一帧的位姿平移）。
    float cam[3] = {0.0f, 0.0f, 0.0f};
    /// 求解器走哪条路（池对象按 CPUID 选，现代机器＝2）：0＝标量（特征分解 0x1807AAA10、细化 0x1807E6B80）；
    /// 2＝AVX 批 8（特征分解 0x1807ACA90、细化 0x1807E75F0 查表 exp）。本机原版为 2。
    int simdMode = 2;
    /// 工人间的处理次序（原版 12 个工人并发；细化读的是邻居「当时」的法线，所以跨工人的先后会影响细化的末位）：
    /// 0＝串行（工人 0..n−1 依次、片内记录升序；02a §6.3 的建议语义）；
    /// 1＝等速推进（第 i 步各线程处理第 i 条记录；跑完自己分片的线程立刻进 TAIL）；
    /// 2＝线程池模型（默认）：workers 个池工人按提交顺序领取分片，每条记录占 1 个「记录时间」，分片 t 要等某个工人
    ///    跑完上一个分片（记录＋tailCost）才开始；第 s 步各线程处理到 min(count_t, s−start_t)；某线程在本步跑完
    ///    分片就在本步末尾进 TAIL。原版参考机的有效并发数实测为 8（12 个分片里 8 个先跑、4 个等工人空出来）：
    ///    R2 第 1～9 帧逐位相同、第 10／11 帧差 25／72 条；S4 第 1 帧 3829 条里 3827 条逐位相同（12 个全同时跑是 3717，串行是 3134）。
    /// 3＝同 2，但跑完分片立刻进 TAIL（同一步内排在其他线程的本步记录之前；诊断用）。
    int schedule = 2;
    /// 仅 schedule＝2／3：池的并发工人数（≥threads 时全部分片同时开始）
    int workers = 8;
    /// 仅 schedule＝2／3：工人跑完一个分片（含 TAIL）后要再过多少个「记录时间」才空出来接下一个分片
    int tailCost = 16;
    /// 仅 schedule＝2／3：各线程的相对推进速率（threads 个，可空＝全 1）。给出时第 s 步线程 t 处理到 min(count_t, ⌊s·rate_t⌋)；
    /// 用来模拟原版各线程进度的快慢差（对账诊断），生产调用留空。
    const float* threadRates = nullptr;
    /// 仅 schedule＝2／3 且 threadRates 为空：各线程的起始偏移（threads 个「记录时间」，可空＝按 workers/tailCost 的池仿真）。
    /// 第 s 步线程 t 处理到 min(count_t, s−start_t)；start_t<0 按 0（对账诊断）。
    const int* threadStart = nullptr;
};

struct IntegrateStats {
    int records = 0;        // 处理的记录数（off<0 的跳过不计）
    int skippedNoBlock = 0; // h_index<0
    int added = 0;          // 加（第一层＋第二层）
    int addedLayer2 = 0;    // 其中并入第二层（新建或已有）
    int judgeRejected = 0;  // 判断返回不可见（vis=0）
    int judgeDropped = 0;   // doAdd≠0（斜视带）→ 整条丢弃
    int droppedTwoLayer = 0;// 两层判定一致且第二层要加 → 丢弃
    int mergedLayers = 0;   // 两层合并
    int mergedSameFrame = 0;// 同帧合并
    int batched = 0;        // 入 B1 批的项数
    int finalized = 0;      // 定稿次数（finalizeObs 调用数，含细化前的）
    int refined = 0;        // 细化（0x1807E80D0）重定稿的项数
    int validCount = 0;     // 本帧末 valid 的输出记录数（＝Impl+0x747C 的等价量，按全表统计）
};

// ----------------------------------------------------------------------------
// 规则函数（纯函数；浮点次序与精度照机器码，供 IntegrateFrame 与单测共用）
// ----------------------------------------------------------------------------
/// 加的 16 次累加＋计数＋参考视线首写＋首次建输出记录【0x1807B1A00 第一层路径；0x1807B2140、
/// 0x1807E9A80、0x1807E9DC0 共用同一组运算】。recs＝输出记录表（V）；u＝本帧视线。
void AddAccumulate(Entry& e, std::vector<Rec>& recs, const Obs& rec, const float u[3], float grid);

/// 加【0x1807B1A00】：firstLayer＝true 并入 e；false 并入第二层（无则建并首加【0x1807E9A80】——原版
/// 受 Impl+0x7518 控制，实测为 1；有则并入【0x1807E9DC0】）。eIdx＝store.entries() 下标。
/// 返回 e 实际落入的条目（第一层或第二层）或 nullptr。
Entry* Add(VoxelStore& store, int32_t eIdx, const Obs& rec, const float u[3], bool firstLayer, float grid);

/// 判断（可见性闸门）【0x1807AF760】。返回 vis；doAdd＝落在斜视带；hasView＝条目已有参考视线。
bool Judge(const Entry& e, const Rec* recsBegin, const float u[3], bool* doAdd, bool* hasView);

/// 两层合并【0x1807AF990】：e2＝e->second 所指条目。recsBegin＝V.begin。
bool MergeTwoLayer(Entry& e, Entry& e2, Rec* recsBegin);

/// 同帧合并【0x1807AFD60】：e2＝对偶条目（表 C）。成立则把 e2 并入 e，e2 整条清零只留 idx4/f8/next。
bool MergeSameFrame(Entry& e, Entry& e2, Rec* recsBegin);

/// 法线一致性替换【0x1807B09C0】（BIG-A 用）：flag＝(e.flags & 0x10)!=0。
/// flag==0：候选按 e->view 定向后写入 r->n（原版此处 view 的 y/z 错位，照抄）；
/// flag!=0：与 r->n 的 |点积| < 0.99 才替换并清 bit4。
void CheckNormal(Entry& e, Rec& r, float nx, float ny, float nz, bool flag);

/// 法线锁定【0x1807B0AB0】（BIG-B 用；InsertFrames 路径不走，保留以便逐条对账）。
void LockNormal(Entry& e, Rec& r, float nx, float ny, float nz);

/// 输出记录定稿【0x1807B0BB0】：pos＝格点·g＋(m·n)n、按 m 与 u 定向、bit0、球窗 valid；
/// counter＝Impl+0x747C（可空），valid 翻转时 ±1。tau2＝球窗 τ²（原版传 Impl+0x1C＝0.75·g²）。
void FinalizeObs(Entry& e, Rec& r, const int32_t vox[3], const float u[3], float scale, float tau2, int32_t* counter);

/// 视线【0x1807B3B43～0x1807B3BB4】：u＝unit(cam − K·g)，len²＝((dy²+dx²)+dz²)，len 不防护。
void ViewDir(const float cam[3], int x, int y, int z, float g, float u[3]);

/// 20 位符号-幅值解码【dec20】：f>0x80000 → −(f&0x7FFFF)
inline int32_t Dec20(uint32_t f) { return f > 0x80000u ? -int32_t(f & 0x7FFFFu) : int32_t(f); }

// ----------------------------------------------------------------------------
// 把一帧的观测记录按原版线程分片积分进 store【0x1807EBCC0 预分配 → 工人 0..n−1 各跑 0x1807B2FB0】。
// recs：全部记录（按线程 0..threads−1 顺序拼接）；counts[t]：线程 t 的记录数；hIndex[j]：记录 j 的体素所在块
// offset（−2＝本帧没分到块 → 跳过）。原版各线程并发、结果依赖时序；这里按 P.schedule 选一种确定的交错
// （默认线程池模型：workers＝8 个工人按提交顺序领取分片），片内按记录顺序、批处理次序照 BIG-A。
// 球窗 τ²：原版 BIG-A 传给 finalizeObs 的是 Impl+0x1C＝SetGrid 写的 (g·g)·0.75f，不是 Impl+0x18
// （P.tau2 字段保留但不用）。
// 每线程工作区（批、N 表、细化上下文、收集缓冲）跨帧持久：AVX 批求解器会读上一批的残留 lane 与缓冲旧内容
// （02c §2.6），所以不能每帧重建。这份状态放在 IntegratePool 里由调用方持有：一个融合会话（一个 ZGOrigFusion
// 从创建／清场到结束）对应一个池；换会话必须换新的（或 Reset）。【261201 修正】此前它藏在按「账本地址」索引的
// 进程级静态表里，新引擎落在刚销毁的旧引擎同一个地址上就捡到上一回的残留——同一进程里第 2 次运行起，个别输出
// 记录的法线／位置与第 1 次不同（真实档案前 24 帧第 5 帧起 6 条记录不同，网格 166,408 vs 166,409 顶点）。
// ----------------------------------------------------------------------------
class IntegratePool {
public:
    IntegratePool();
    ~IntegratePool();
    IntegratePool(IntegratePool&&) noexcept;
    IntegratePool& operator=(IntegratePool&&) noexcept;
    /// 回到初态（原版池对象刚建好的样子）：新会话开始时调用
    void Reset();

private:
    friend IntegrateStats IntegrateFrame(VoxelStore& store, const Obs* recs, const int32_t* counts, int threads,
                                         const int32_t* hIndex, const IntegrateParams& P, IntegratePool& pool);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

IntegrateStats IntegrateFrame(VoxelStore& store, const Obs* recs, const int32_t* counts, int threads, const int32_t* hIndex,
                               const IntegrateParams& P, IntegratePool& pool);

}  // namespace zfo
