// ============================================================================
// vfg_engine.cpp — 【M1 Task 11】host 编排引擎实现（纯 C++ TU——设备工作全
//                  经 vfg_fuse/vfg_table/vfg_sort 的 host API 委托）
// ============================================================================
// 实现要点：
//   · pinned 点暂存 grow-only（WDDM 下分页锁定分配贵——帧间复用）；拷入后
//     交 splatFrame（其内部 H2D 从 pinned 内存发起，同步语义见 vfg_fuse.cu）。
//   · 错误纪律：fail() ＝log＋引擎粘性；各仓原生粘错位（table_/ts_）保留
//     细节。绝不静默回退 CPU（M1 占位接口的拒绝语义在 vf_impl.cpp 缝合层）。
//   · ASCII 字面量纪律沿仓内 .cu 通例（本 TU 经 vfg_fuse.h 引 cuda_runtime.h
//     ——CMake 已对 zg_src 的 CXX 编译暴露 CUDA 工具头路径）。
// ============================================================================
#include "vfg_engine.h"

#include <cuda_runtime.h>

#include <cstring>

#include "common/calib_logging.h"

CALIB_DEFINE_LOG_TAG(09, VfgEngine)

namespace vfg {
namespace {

GpuEngine* g_lastEngineForTest = nullptr;   // testingLastGpuEngine 载体

bool cudaOk(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        CALIB_LOG_ERROR("{}: {}", what, cudaGetErrorString(e));
        return false;
    }
    return true;
}

/// pinned 暂存扩容（grow-only；旧区释放后新区启用——调用方保证此后才拷入）
bool ensurePinnedPts(float** buf, size_t* cap, size_t needFloats) {
    if (*cap >= needFloats) return true;
    float* nd = nullptr;
    if (!cudaOk(cudaHostAlloc(reinterpret_cast<void**>(&nd),
                              needFloats * sizeof(float), cudaHostAllocDefault),
                "pinned pts alloc")) {
        return false;
    }
    if (*buf) cudaFreeHost(*buf);   // cudaHostAlloc 配对释放（cudaFree 于 pinned 区实测 invalid-argument）
    *buf = nd;
    *cap = needFloats;
    return true;
}

}  // namespace

GpuEngine::GpuEngine() = default;

GpuEngine::~GpuEngine() {
    if (g_lastEngineForTest == this) g_lastEngineForTest = nullptr;
    destroyInternal();
}

void GpuEngine::destroyInternal() {
    // 释放路径检错（失败＝log 不抛——析构 noexcept 语境；261103 加固块纪律）。
    // ⚠ 仓内 tableDestroy/ticketStoreDestroy/voteStoreDestroy 的内部 cudaFree
    // 无检错——错误会留 per-thread last-error（Task 11 实测：pinned 区误用
    // cudaFree 的 invalid-argument 被下一引擎的 launch 检查误读）。本引擎的
    // 管线边界 drain（integrate 入口）是下游防线；本处自有释放全部检错。
    if (stream_) {
        const cudaError_t e = cudaStreamDestroy(stream_);
        if (e != cudaSuccess)
            CALIB_LOG_ERROR("GpuEngine dtor: cudaStreamDestroy failed: {}",
                            cudaGetErrorString(e));
        stream_ = nullptr;
    }
    if (h_pts_) {
        const cudaError_t e = cudaFreeHost(h_pts_);   // cudaHostAlloc 配对释放
        if (e != cudaSuccess)
            CALIB_LOG_ERROR("GpuEngine dtor: pinned free failed: {}",
                            cudaGetErrorString(e));
        h_pts_ = nullptr;
    }
    for (int i = 0; i < 2; ++i) {   // 【M2】ping-pong 释放（检错）
        if (d_pp_[i]) {
            const cudaError_t e = cudaFree(d_pp_[i]);
            if (e != cudaSuccess)
                CALIB_LOG_ERROR("GpuEngine dtor: pp[{}] free failed: {}", i,
                                cudaGetErrorString(e));
            d_pp_[i] = nullptr;
        }
    }
    pp_cap_ = 0;
    meshOutDestroy(mo_);   // 【M3 Task 19】MC 全链组件释放（内部 cudaFree 无检错——
    triStoreDestroy(tst_); //  与 ts_/table_ 同款既有约束；管线边界 drain 是下游防线）
    edgeStoreDestroy(es_);
    activeListDestroy(al_);
    voteStoreDestroy(vs_);
    ticketStoreDestroy(ts_);
    tableDestroy(table_);
    h_pts_cap_ = 0;
    grid_ = 0.0f;
    trunc_ = 0.0;
    err_ = 0;
}

bool GpuEngine::fail(const char* stage) {
    CALIB_LOG_ERROR("GpuEngine: stage '{}' failed -- sticky, refusing "
                    "subsequent frames (no CPU fallback)",
                    stage);
    err_ = 1;
    return false;
}

bool GpuEngine::initialize(const vfm::Options& opt, size_t startSlots) {
    destroyInternal();   // 重复调用＝销毁重建（ vf_impl 缝合层同语义）
    if (!cudaAvailable()) {
        CALIB_LOG_ERROR(
            "GpuEngine::initialize: CUDA device absent -- engine=gpu "
            "unavailable (sticky; no CPU fallback)");
        err_ = 1;
        return false;
    }
    if (!cudaOk(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking),
                "stream create (non-blocking)")) {
        err_ = 1;
        return false;
    }
    table_ = tableCreate(startSlots);
    if (table_.error != kErrNone) {
        CALIB_LOG_ERROR("GpuEngine::initialize: table create failed: {}",
                        errorText(table_.error));
        err_ = 1;
        return false;
    }
    if (!ticketStoreCreate(ts_, 0)) {
        CALIB_LOG_ERROR("GpuEngine::initialize: ticket store create failed: {}",
                        splatErrorText(ts_.error));
        err_ = 1;
        return false;
    }
    grid_ = opt.grid_size;
    trunc_ = 3.0 * opt.grid_size;   // 产线 Initialize 终态口径（留档）
    g_lastEngineForTest = this;
    CALIB_LOG_INFO(
        "GpuEngine init: slots={} growBy={} (grow at {} load, kMaxProbes={}) "
        "grid={} trunc={}",
        table_.capacity, table_.growBy, kGrowLoadFactor, kMaxProbes, grid_,
        trunc_);
    return true;
}

void GpuEngine::setGrid(double grid) {
    grid_ = static_cast<float>(grid);
    trunc_ = 3.0 * grid;   // 产线 SetGrid 终态口径（留档——M2/M3 消费）
}

bool GpuEngine::integrate(const float* pts, size_t n, const double R[9],
                          const double t[3], float grid_size, double trunc,
                          size_t* outNewCells) {
    if (err_) {
        CALIB_LOG_ERROR(
            "GpuEngine::integrate: sticky error -- refused (no CPU fallback)");
        return false;
    }
    if (!stream_ || !table_.keys || !ts_.d_count) return fail("engine-not-ready");
    if (n == 0) return true;   // 空帧直通（Impl 门控共用段已拦 n==0——防御）
    {   // 管线边界错误位 drain：仓内释放路径（tableDestroy 等）存在无检错
        // cudaFree——失败会留 per-thread last-error，被本管线的 launch 检查
        // 误读为自身失败（Task 11 实测：前一引擎 pinned 释放错误的跨界传播）。
        // 本管线各调用错误以返回码捕获（含全部同步点），此处 drain 只清跨界
        // 幽灵并留痕——不掩盖管线内真错（真错已置粘性位拒载）。
        const cudaError_t peek = cudaPeekAtLastError();
        if (peek != cudaSuccess)
            CALIB_LOG_WARN(
                "GpuEngine: stale CUDA error drained at pipeline boundary: "
                "{}",
                cudaGetErrorString(peek));
        cudaGetLastError();   // 排干（peek 不复位；无论有无幽灵都复位）
    }
    if (!ensurePinnedPts(&h_pts_, &h_pts_cap_, 3 * n)) {
        return fail("pinned-stage");
    }
    std::memcpy(h_pts_, pts, 3 * n * sizeof(float));

    SplatParams par;
    for (int k = 0; k < 9; ++k) par.R[k] = R[k];
    for (int k = 0; k < 3; ++k) par.t[k] = t[k];
    par.grid_size = grid_size;   // 产线 opt.grid_size float 原值
    par.trunc = trunc;           // 产线 impl->trunc double 原值

    if (!splatFrame(ts_, h_pts_, n, par, nullptr)) return fail("splatFrame");
    if (!sortTickets(ts_, stream_)) return fail("sortTickets");
    size_t nseg = 0;
    if (!medianVotes(ts_, vs_, stream_, &nseg)) return fail("medianVotes");
    const size_t before = tablePollState(table_);   // applyVotes 前占用
    if (!applyVotes(table_, ts_, vs_, nseg, stream_)) return fail("applyVotes");
    // 帧间 rehash：负载过 kGrowLoadFactor → cap += growBy（内部 grow 日志；
    // 12M 键重放是秒级事件——在线编排下日志必备，vfg_table.cu 先例）
    if (!tableGrowIfNeeded(table_)) return fail("tableGrowIfNeeded");
    if (outNewCells)
        *outNewCells =
            table_.occupied >= before ? table_.occupied - before : 0;
    return true;
}

bool GpuEngine::clearAll() {
    if (stream_ || table_.keys || ts_.d_count) {
        tableClear(table_);          // 保容量；失败＝表粘错位
        ticketStoreClear(ts_);       // 保容量保指针；失败＝仓粘错位
        if (table_.error != kErrNone || ts_.error != kSplatErrNone) {
            CALIB_LOG_ERROR(
                "GpuEngine::clearAll: clear failed (table={} ts={}) -- sticky",
                errorText(table_.error), splatErrorText(ts_.error));
            err_ = 1;
            return false;
        }
    }
    err_ = 0;   // 新起始（vf_impl ClearAll 语义；空引擎/死引擎直通）
    return true;
}

bool GpuEngine::blurField(int rounds) {
    if (err_) {
        CALIB_LOG_ERROR(
            "GpuEngine::blurField: sticky error -- refused (no CPU fallback)");
        return false;
    }
    if (!stream_ || !table_.keys) return fail("blurField: engine-not-ready");
    if (rounds <= 0) return true;   // CPU for 0 轮＝no-op
    if (pp_cap_ < table_.capacity) {
        // ping-pong 扩容（grow-only；失败清残——261103 分配纪律）
        float* a = nullptr;
        float* b = nullptr;
        const size_t bytes = table_.capacity * sizeof(float);
        if (!cudaOk(cudaMalloc(&a, bytes), "blur pp[0] alloc") ||
            !cudaOk(cudaMalloc(&b, bytes), "blur pp[1] alloc")) {
            if (a) cudaFree(a);
            if (b) cudaFree(b);
            return fail("blur-pp-alloc");
        }
        if (d_pp_[0]) cudaFree(d_pp_[0]);
        if (d_pp_[1]) cudaFree(d_pp_[1]);
        d_pp_[0] = a;
        d_pp_[1] = b;
        pp_cap_ = table_.capacity;
    }
    // 限定名调用仓内自由函数（避开同名成员解析）
    if (!(::vfg::blurField)(table_, d_pp_, rounds, stream_))
        return fail("blurField");
    return true;
}

bool GpuEngine::exportCanonical(std::vector<CanonicalRecord>& out) {
    if (err_) {
        CALIB_LOG_ERROR(
            "GpuEngine::exportCanonical: sticky error -- refused");
        return false;
    }
    if (!canonicalExport(table_, out)) {
        return fail("canonicalExport");
    }
    return true;
}

bool GpuEngine::reconstruct(std::vector<float>& verts,
                            std::vector<float>& normals,
                            std::vector<uint32_t>& indices) {
    if (err_) {
        CALIB_LOG_ERROR(
            "GpuEngine::reconstruct: sticky error -- refused (no CPU "
            "fallback)");
        return false;
    }
    if (!stream_ || !table_.keys) return fail("reconstruct: engine-not-ready");
    if (!mo_.d_error && !meshOutCreate(mo_)) return fail("meshOutCreate");
    verts.clear();
    normals.clear();
    indices.clear();
    // MC 组件新起始：清上轮残票/错误位（保容量保指针——activeListClear 等
    // 同款纪律；memset 失败＝组件粘错位 → 引擎粘性拒载）
    activeListClear(al_);
    edgeStoreClear(es_);
    triStoreClear(tst_);
    meshOutClear(mo_);
    if (al_.error || es_.error || tst_.error || mo_.error)
        return fail("mc-clear");
    // 活跃列表容量＝occupied 上界（每占用槽至多一锚——vfg_mc.h 合同；
    // grow-only 跨调用复用——pinned/pp 同款纪律；空表 cap=1 走零锚直通）
    const size_t occ = tablePollState(table_);
    if (table_.error != kErrNone) return fail("tablePollState");
    const size_t listCap = occ > 0 ? occ : 1;
    if (al_.cap < listCap) {
        activeListDestroy(al_);
        if (!activeListCreate(al_, listCap)) return fail("activeListCreate");
    }
    if (!mcGather(table_, al_, stream_)) return fail("mcGather");
    const size_t active = activeListCount(al_);
    if (active == SIZE_MAX) return fail("activeListCount");
    // 票据仓容量＝发射上界（棱 15×活跃/三角 5×活跃——vfg_mc.h 合同；空场
    // cap=1 走零票直通。显存峰值优化〔上界配给 vs 实测收紧〕登记 Task 28
    // 探针——正确性优先，容量不足＝设备哨兵硬错绝不静默截断）
    const size_t edgeCap = active > 0 ? 15 * active : 1;
    const size_t triCap = active > 0 ? 5 * active : 1;
    if (es_.cap < edgeCap) {
        edgeStoreDestroy(es_);
        if (!edgeStoreCreate(es_, edgeCap)) return fail("edgeStoreCreate");
    }
    if (tst_.cap < triCap) {
        triStoreDestroy(tst_);
        if (!triStoreCreate(tst_, triCap)) return fail("triStoreCreate");
    }
    if (!mcEmit(table_, al_, es_, tst_, stream_)) return fail("mcEmit");
    // 世界化在 C3：grid_＝setGrid/initialize 留档的 opt.grid_size float
    // 原值（与 CPU Reconstruct 尾 ×g 同源——vfg_mc.h C3 合同）
    if (!mcCompact(table_, grid_, es_, tst_, mo_, stream_))
        return fail("mcCompact");
    if (!meshOutDownload(mo_, verts, normals, indices))
        return fail("meshOutDownload");
    return true;
}

GpuEngine* testingLastGpuEngine() { return g_lastEngineForTest; }

}  // namespace vfg
