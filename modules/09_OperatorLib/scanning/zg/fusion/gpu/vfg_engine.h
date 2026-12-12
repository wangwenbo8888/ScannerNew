#pragma once
// ============================================================================
// vfg_engine.h — 【M1 Task 11】host 编排引擎：单流 K0-K5 逐帧管线
// ============================================================================
// 角色（设计 §4.4）：ZGAPI_PointFusion::Impl 持有本引擎（engine="gpu" 时），
// InsertFrames 的门控共用段之后分派到 integrate()——门控/首帧参考/prev 账本/
// fused 计数全留 Impl（调用方零改动＋门控行为天然一致；vf_impl.cpp 数学本体
// 零改动）。
//
// 单帧管线（每阶段 host API 各自同步——见下"M1 同步策略"）：
//   pinned 暂存拷贝 → splatFrame（K0+K1，含内部 H2D）→ sortTickets（K2）
//   → medianVotes（K3a+K3b）→ applyVotes（K5）→ tableGrowIfNeeded（帧间扩容）
// 帧间 rehash：integrate 尾 host 检查 occupied（tablePollState）→
// tableGrowIfNeeded（内部 grow 日志；Phase A 裁定阈值 kGrowLoadFactor=0.5）。
//
// —— 容量策略（Task 11 Phase A 裁定，仿真证据 VfgTableSim.ProbeChainSimulation
//    ＋plan 附录 C）——
//   在线起步 4M 槽（kOnlineStartSlots）＋growBy 默认 8M 自动扩容（12M 键
//   终态 ~28M 槽）。startSlots 是 initialize 参数＝容量重配接口（收工 16M
//   场景/测试小表注入共用；设计 §4.1「容量参数可后续重配」留口）。
//
// —— 错误纪律（粘性，绝不静默回退 CPU）——
//   任一阶段失败＝引擎置粘性（healthy()=false）＋log；后续 integrate 入口
//   拒载。表/仓的原生粘错位（Table.error/TicketStore.error）保留诊断细节。
//   clearAll()＝新起始（tableClear/ticketStoreClear 复位错误——保容量）。
//
// —— M1 同步策略（正确性优先）＋优化余量清单（Task 13 合流时重审）——
//   · 每阶段隐式同步可接受：splatFrame 内部 cudaDeviceSynchronize＋
//     sortTickets/medianVotes/applyVotes 返回前同步所给流——integrate 返回
//     时全链已定，帧序由 host 调用序保证。
//   · null-stream 雷区（Task 8 登记）：splatFrame/ticketStoreCount 的阻塞
//     D2H 走 legacy NULL 流，**非阻塞流不与 NULL 流保序**——M1 每阶段同步
//     下无害；Task 13 合流单流异步链时须移除 NULL 流依赖（票数改流内快照
//     内核/事件回调，见 vfg_fuse.cu 头注）。
//   · 优化余量：①五阶段合流单流发射（当前每阶段 host 往返+同步）②pinned
//     暂存→H2D 改 cudaMemcpyAsync 入流（当前经 splatFrame 内部同步拷贝）
//     ③splatFrame 的 cudaDeviceSynchronize 收窄为 stream sync ④帧间
//     grow（compact+sort+replay，秒级）可与下一帧 K0 重叠。
// ============================================================================
#include <cstddef>
#include <cstdint>
#include <vector>

#include <cuda_runtime.h>  // cudaStream_t

#include "vf/vf_types.h"  // vfm::Options（engine 消费点在 vf_impl.cpp 缝合层）

#include "vfg_fuse.h"  // TicketStore/VoteStore/splatFrame/sortTickets/medianVotes/applyVotes
#include "vfg_mc.h"    // 【M3 Task 19】ActiveList/EdgeStore/TriStore/MeshOut（reconstruct 全链组件）
#include "vfg_table.h"  // Table/tableCreate/tableGrowIfNeeded/canonicalExport

namespace vfg {

class GpuEngine {
public:
    /// 在线起步容量（设计 §4.4：单帧增量 20-40 万键，跨帧累积到 session
    /// 规模——起步 4M＋自动扩容；容量重配走 initialize 的 startSlots 参数）
    static constexpr size_t kOnlineStartSlots = size_t(4) << 20;

    GpuEngine();
    ~GpuEngine();
    GpuEngine(const GpuEngine&) = delete;
    GpuEngine& operator=(const GpuEngine&) = delete;

    /// 建引擎：cudaStreamNonBlocking 流＋表（startSlots 槽，growBy 默认 8M）
    /// ＋票据仓＋pinned 点暂存。失败＝粘性（healthy()=false＋log，后续调用
    /// 拒载——不抛不回退）。重复调用＝销毁重建。
    bool initialize(const vfm::Options& opt,
                    size_t startSlots = kOnlineStartSlots);

    /// 参数转发（产线 SetGrid 语义：grid_size=float(g)、trunc=3.0×double(g)；
    /// M2/M3 阶段消费——integrate 的窗参数仍由调用方逐帧显式传入）
    void setGrid(double grid);

    /// 单帧积分（pts＝**传感器系**点列——K0 在设备侧做 R·p；grid_size/trunc
    /// 传产线两字段原值〔float opt.grid_size＋double impl->trunc〕——精度
    /// 口径在 vfg_fuse.h SplatParams 锁死）。outNewCells 可空＝本帧新占格数
    /// （Impl 的 frame_voxel_counts 记账）。错误＝粘性＋false。
    bool integrate(const float* pts, size_t n, const double R[9],
                   const double t[3], float grid_size, double trunc,
                   size_t* outNewCells = nullptr);

    /// 清场保容量（tableClear＋ticketStoreClear——错误复位＝新起始；流/仓
    /// 容量/表容量保留）。失败（清不干净）＝粘性＋false。
    bool clearAll();

    /// 【M2 Task 14】BlurField（B1）：六邻面 Jacobi 场模糊 rounds 轮
    /// （vf_impl.cpp BlurField 的设备镜像——ping-pong 双缓冲 grow-only，
    /// 表扩容后自动重配）。rounds<=0＝no-op。错误＝粘性＋false
    /// （不静默回退 CPU）。
    bool blurField(int rounds);

    /// 【M3 Task 19】Reconstruct 全链：mcGather→mcEmit→mcCompact→
    /// meshOutDownload。世界化在 mcCompact C3（grid＝grid_ 留档——
    /// setGrid/initialize 的 opt.grid_size float 口径，与 CPU Reconstruct
    /// 尾 ×g 同源）。输出三向量＝世界系顶点/法向/三角索引（vf_impl 缝合层
    /// 直填 im->mesh——Get 五件套读原语义）。空表＝0 三角直通 true
    /// （CPU 空 hash 行为同义）。MC 组件本方法内配给（活跃列表 cap＝
    /// occupied 上界、棱/三角仓 cap＝15×/5×活跃——vfg_mc.h 合同；grow-only
    /// 跨调用复用）＋每调用清残票（组件 Clear＝新起始）。错误＝粘性＋
    /// false（组件原生错误位保留诊断细节——不静默回退 CPU）。
    bool reconstruct(std::vector<float>& verts, std::vector<float>& normals,
                     std::vector<uint32_t>& indices);

    /// 规范序导出（Task 12 dumpFieldCanonical 的前身/测试对拍地基）：
    /// sticky 拒载；空场→0 记录 true。
    bool exportCanonical(std::vector<CanonicalRecord>& out);

    /// 引擎健康（粘性错误门）——占位接口拒绝（M2/M3 未交付）不置此位
    bool healthy() const { return err_ == 0; }

    /// D2H 刷新占用计数（诊断/对拍）
    size_t occupied() { return tablePollState(table_); }

    /// 表引用（诊断/Task 12 场导出/测试错误注入——**勿**绕过引擎直写数据）
    Table& table() { return table_; }
    cudaStream_t stream() const { return stream_; }

private:
    void destroyInternal();
    bool fail(const char* stage);

    uint32_t err_ = 0;            // 引擎粘性门（0＝健康；细节在各仓原生错误位）
    cudaStream_t stream_ = nullptr;
    Table table_{};
    TicketStore ts_{};
    VoteStore vs_{};
    float* h_pts_ = nullptr;      // pinned 点暂存（grow-only）
    size_t h_pts_cap_ = 0;        // float 计
    float* d_pp_[2] = {nullptr, nullptr};   // 【M2】Blur ping-pong（grow-only）
    size_t pp_cap_ = 0;           // float 计/每缓冲
    ActiveList al_{};   // 【M3 Task 19】MC 全链组件（reconstruct 配给——grow-only）
    EdgeStore es_{};
    TriStore tst_{};
    MeshOut mo_{};
    float grid_ = 0.0f;           // setGrid/initialize 留档（M2/M3 消费）
    double trunc_ = 0.0;
};

/// 【M1 测试钩子】最近一次 GpuEngine::initialize 的实例（经 ZGAPI 路由路径
/// 取场对拍用——生产代码勿用）。生命周期归 ZGAPI_PointFusion::Impl：实例
/// 析构时若柄指向自身则置空；重复 Initialize 以最后者为准。Task 12 场对拍
/// 工具（dumpFieldCanonical）落地后可评估退役。
GpuEngine* testingLastGpuEngine();

}  // namespace vfg
