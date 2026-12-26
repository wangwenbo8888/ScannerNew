// fc_executor.cpp — 【五链 P2】五链流水线执行器实现
// 设计：五链并行流水线重构-设计方案-2026-10-21.md §二/§十 P2。头文件见 fc_executor.h。
// 2026-10-21 调优会话：①二分 1a/1b 默认开（A/B/A/B 实测 131.8-137.2 vs 单线程
// 113.5-118.7 FPS；历史 42.8 病理未复现，诱因模式已改 cv 阻塞＋lmask 多槽环）
// ②Job 池化零分配 ③配对/重排 map→定容环 ④逐帧指标 fc_metrics/fc_summary CSV。
#include "fc_executor.h"
#include "fc_line_continuity.h"
#include "cuda_census.h"
#include "jmw_logging.h"   // 261103 FC-EPAIR 探针（聚合日志）
#include "pipelines/globaloptim/zg_mesh_ply.h"   // 261212 Z4 在线 TSDF 网格写出

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>

#include <opencv2/core/cuda_stream_accessor.hpp>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <cstdlib>
#include <vector>
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <immintrin.h>   // 【JMW_PSPIN】_mm_pause 省力轮询
#endif
#endif   // _WIN32

#include "gpu_accum.h"

namespace scr {
namespace fc {

// 261207 T/V 管号诊断：当前表匹配数在 1..此值的「小匹配帧」、以及「有匹配却没出点」的帧，各做一次换表对照（仅记录）。
// 依据：管号贴错时错表通常配 0 对，偶尔配出极少量（沙盒约 30 对、真机 10~42 点）。
constexpr int kTvDiagSmallMatch = 200;

// 261207 T/V 管号诊断工作器的线程入口（声明见 fc_tv_img_worker.h）：低优先级让路算子链
// ＋线程名。SetThreadDescription 自 Win10 1607 起才有——动态取，取不到就只设优先级。
void setTvImgThreadProps() noexcept {
#ifdef _WIN32
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    using FnSetThreadDescription = HRESULT(WINAPI*)(HANDLE, PCWSTR);
    const HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
    if (k32) {
        const auto fn = reinterpret_cast<FnSetThreadDescription>(
            reinterpret_cast<void*>(GetProcAddress(k32, "SetThreadDescription")));
        if (fn) fn(GetCurrentThread(), L"fc_tvimg");
    }
#endif
}

// ============================================================================
// 【P4】绑核＋优先级（默认开；JMW_AFFINITY=0 关——A/B 复证用）
// ============================================================================
static bool fcCoreFirstLPs(std::vector<DWORD_PTR>& coreFirstLP,
                           std::vector<std::vector<DWORD_PTR>>& coreLPs) {
#ifdef _WIN32
    std::vector<SYSTEM_LOGICAL_PROCESSOR_INFORMATION> buf(64);
    DWORD cb = static_cast<DWORD>(buf.size() * sizeof(buf[0]));
    while (GetLogicalProcessorInformation(buf.data(), &cb) == FALSE) {
        if (GetLastError() != ERROR_INSUFFICIENT_BUFFER) return false;
        buf.resize(cb / sizeof(buf[0]) + 1);
        cb = static_cast<DWORD>(buf.size() * sizeof(buf[0]));
    }
    for (size_t i = 0; i < cb / sizeof(buf[0]); ++i)
        if (buf[i].Relationship == RelationProcessorCore) {
            DWORD_PTR m = buf[i].ProcessorMask;
            std::vector<DWORD_PTR> lps;
            for (DWORD_PTR x = m; x; x &= x - 1) lps.push_back(x & (~(x - 1)));
            coreLPs.push_back(lps);
            coreFirstLP.push_back(lps[0]);
        }
    return !coreFirstLP.empty();
#else
    (void)coreFirstLP; (void)coreLPs;
    return false;
#endif
}

// 【H1·优先级解耦验证臂·2026-10-24】env JMW_PRIO_DECOUPLE=1 时 marker×3/ch2
// 降 THREAD_PRIORITY_ABOVE_NORMAL（替代 HIGHEST；1a/1b 保持 HIGHEST——喂料
// 链节拍最高，生产 PCoreBroker 同哲学）。不设/非 1＝现状全 HIGHEST（零行为
// 差异）。static 一次 getenv（首次绑核线程初始化，线程安全 magic static）。
// 回退：不设 env；彻底回退＝删本函数＋fcApplyPin 内改回固定 HIGHEST。
static int fcPrioFor(const char* who) {
#ifdef _WIN32
    static const bool decouple = [] {
        const char* e = getenv("JMW_PRIO_DECOUPLE");
        return e != nullptr && e[0] == '1';
    }();
    if (decouple
        && (strcmp(who, "fc:marker") == 0 || strcmp(who, "fc:ch2") == 0))
        return THREAD_PRIORITY_ABOVE_NORMAL;
    return THREAD_PRIORITY_HIGHEST;
#else
    (void)who;
    return 0;
#endif
}

static void fcApplyPin(DWORD_PTR mask, const char* who) {
#ifdef _WIN32
    if (SetThreadAffinityMask(GetCurrentThread(), mask) == 0) {
        fprintf(stderr, "[fc:pin] %s 绑核失败: %lu\n", who, GetLastError());
        return;
    }
    const int prio = fcPrioFor(who);   // 【H1】优先级按角色＋JMW_PRIO_DECOUPLE 派生
    if (SetThreadPriority(GetCurrentThread(), prio) == 0)
        fprintf(stderr, "[fc:pin] %s 提优先级失败: %lu\n", who, GetLastError());
#else
    (void)mask; (void)who;
#endif
}

// 【语义统一·2026-10-24】JMW_AFFINITY 陷阱修复：旧语义「设任意值即关 fc 绑核」
// 与 pipe 侧「=1 才开」相反——设 =1 想开 pipe 绑核时会误关 fc 绑核（跨执行器
// A/B 脚枪）。统一为「='0' 才关」：与档案既有用法（=0 关）兼容，=1 不再误伤。
static bool fcAffinityOff() {
    const char* e = getenv("JMW_AFFINITY");
    return e != nullptr && e[0] == '0';
}

void fcPinThread(int roleIdx, const char* who) {
#ifdef _WIN32
    if (fcAffinityOff()) return;   // JMW_AFFINITY=0 显式关
    std::vector<DWORD_PTR> coreFirstLP;
    std::vector<std::vector<DWORD_PTR>> coreLPs;
    if (!fcCoreFirstLPs(coreFirstLP, coreLPs)) return;
    const size_t target = static_cast<size_t>(roleIdx) + 1;   // 跳过 0 号物理核
    if (target >= coreFirstLP.size()) {                        // 核不够→不绑（保底）
        // 【S4·显式降级告警】旧静默回退是产线静默塌方源之一
        fprintf(stderr, "[fc:pin] %s 绑核失败：roleIdx=%d 超出可用物理核数 %zu"
                        "——该线程将浮动（性能口径改变）\n",
                who, roleIdx, coreFirstLP.size());
        return;
    }
    fcApplyPin(coreFirstLP[target], who);
#else
    (void)roleIdx; (void)who;
#endif
}

void fcPinThreadLP(int coreIdx, int lpOffset, const char* who) {
#ifdef _WIN32
    if (fcAffinityOff()) return;   // JMW_AFFINITY=0 显式关（语义统一·2026-10-24）
    std::vector<DWORD_PTR> coreFirstLP;
    std::vector<std::vector<DWORD_PTR>> coreLPs;
    if (!fcCoreFirstLPs(coreFirstLP, coreLPs)) return;
    if (coreIdx < 0 || static_cast<size_t>(coreIdx) >= coreLPs.size()) {
        fprintf(stderr, "[fc:pin] %s 绑核失败：coreIdx=%d 超出物理核数 %zu——浮动\n",
                who, coreIdx, coreLPs.size());
        return;
    }
    const auto& lps = coreLPs[static_cast<size_t>(coreIdx)];
    if (lpOffset < 0 || static_cast<size_t>(lpOffset) >= lps.size()) {   // 不回退 LP0
        fprintf(stderr, "[fc:pin] %s 绑核失败：核%d 无 LP%d（SMT 不可用）——浮动\n",
                who, coreIdx, lpOffset);
        return;
    }
    fcApplyPin(lps[static_cast<size_t>(lpOffset)], who);
#else
    (void)coreIdx; (void)lpOffset; (void)who;
#endif
}

static double medianOf(std::vector<double>& v) {
    if (v.empty()) return -1.0;
    const size_t n = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + static_cast<long>(n), v.end());
    return v[n];
}

static long long steadyNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

long long FiveChainExecutor::nowNs() { return steadyNs(); }

// ============================================================================
// 【调优②】提交序计数器等待：cv 阻塞（原自旋 yield×THREAD_PRIORITY_HIGHEST
// 双线程互踢＝WDDM 乒乓病理疑点——42.8 FPS 会话实测在案，当前环境未复现但
// 诱因模式仍在；阻塞等待消除争用且省 CPU）
// ============================================================================
void FiveChainExecutor::waitCounterGe_(const std::atomic<int>& ctr, int target) {
    if (ctr.load(std::memory_order_acquire) >= target) return;
    std::unique_lock<std::mutex> lk(gateMtx_);
    gateCv_.wait(lk, [&] {
        return ctr.load(std::memory_order_acquire) >= target || stop_.load();
    });
}

void FiveChainExecutor::notifyGate_() {
    gateCv_.notify_all();
}

// ============================================================================
// Job 池（零分配）：acquire 阻塞于空闲栈＝原 live_ 在飞闸语义（池容量=在飞上限）
// ============================================================================
FcJob* FiveChainExecutor::acquireJob() {
    std::unique_lock<std::mutex> lk(jobMtx_);
    jobCv_.wait(lk, [&] {
        return !jobFree_.empty() || stop_.load();
    });
    if (jobFree_.empty()) return nullptr;   // stop 路径
    FcJob* j = jobFree_.back();
    jobFree_.pop_back();
    return j;
}

void FiveChainExecutor::releaseJob(FcJob* j) {
    j->resetForReuse();
    {
        std::lock_guard<std::mutex> lk(jobMtx_);
        jobFree_.push_back(j);
    }
    jobCv_.notify_all();
}

FiveChainExecutor::FiveChainExecutor(Harness& h, int firstIdx, int totalCycles,
                                     jmw::probe::FrameProbe* probe)
    : h_(h), firstIdx_(firstIdx), totalCycles_(totalCycles),
      maxInflight_(h.cfg_.fivechain.maxInflight > 0 ? h.cfg_.fivechain.maxInflight : 56),
      graySlots_(std::max(2, h.cfg_.fivechain.graySlots)),
      rleCap_(h.cfg_.fivechain.kRleCapOverride > 0
                  ? std::max(8, h.cfg_.fivechain.kRleCapOverride)
                  : std::max(1024, h.cfg_.fivechain.rleCap)),
      probe_(probe),
      chRead_(8), chGpu_(graySlots_), ch1ab_(4),
      chB_(std::max(2, h.cfg_.fivechain.bCap)),
      chC_(std::max(2, h.cfg_.fivechain.cCap)), chD_(std::max(2, h.cfg_.fivechain.dQueueCap)),
      chE_(std::max(2, h.cfg_.fivechain.eQueueCap)), chF_(std::max(2, h.cfg_.fivechain.fCap)),
      fedIdx_(firstIdx - graySlots_ - 1), nextFuse_(firstIdx), nextRegIdx_(firstIdx) {
    h_.fcActive_ = true;
    h_.ensureGrayLanes(graySlots_);

    // 【P3】CPU链1 ×mkLanes：idx%lanes 子队列＋邻队窃取；B＝MPSC（closeProducer）
    mkLanes_ = std::max(1, std::min(12, h.cfg_.fivechain.markerLanes));
    for (int i = 1; i < mkLanes_; ++i) chB_.addProducer();
    aQs_.resize(static_cast<size_t>(mkLanes_));
    for (auto& q : aQs_)
        q = std::make_unique<BoundedQueue>(std::max(2, h.cfg_.fivechain.rleSlots));
    h_.markerLanes_.clear();
    h_.markerLanes_.resize(static_cast<size_t>(mkLanes_));
    for (int i = 0; i < mkLanes_; ++i)
        h_.markerLanes_[static_cast<size_t>(i)] = h_.makeMarkerOps();

    // 【零分配】Job 池（容量=在飞上限——acquire 阻塞＝原 live_ 闸门语义）＋
    // 配对/重排定容环（在飞上限+8——读帧闸保证同环槽两代不同时在飞）
    jobs_.reserve(static_cast<size_t>(maxInflight_));
    for (int i = 0; i < maxInflight_; ++i)
        jobs_.emplace_back(std::make_unique<FcJob>());
    for (auto& j : jobs_) jobFree_.push_back(j.get());
    pendCap_ = maxInflight_ + 8;
    pendC_.assign(static_cast<size_t>(pendCap_), nullptr);
    pendE_.assign(static_cast<size_t>(pendCap_), nullptr);
    reorder_.assign(static_cast<size_t>(pendCap_), nullptr);

    evUpl_.resize(static_cast<size_t>(graySlots_));
    evSlot_.resize(static_cast<size_t>(graySlots_));
    for (auto& e : evUpl_) cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
    for (auto& e : evSlot_) cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
    // 【P4.5】二分交接事件＋【调优①】lmask 多槽环（默认 2 槽——放松在飞距）
    cudaEventCreateWithFlags(&evGate_, cudaEventDisableTiming);
    // 【B5】掩膜环深度对齐灰槽（同模铁律；配置 lmaskSlots 不再截 2..4——槽深
    // 语义整体交给 graySlots）。lmask 8 槽显存 48MiB（原 4 槽 24MiB，+24MiB；
    // 灰度环 48MiB 同量级已常驻）。evLmaskRing_ 创建随事件合一删除。
    lmaskSlots_ = graySlots_;
    lmaskRingL_.resize(static_cast<size_t>(lmaskSlots_));
    lmaskRingR_.resize(static_cast<size_t>(lmaskSlots_));

    // 【P4.5】RLE 环形槽（设备＋锁页；拷出计数闸门）
    rleSlots_ = std::max(2, std::min(8, h.cfg_.fivechain.rleSlots));
    // 【N-6】前置钉死 rleSlots_==graySlots_（配置钳位 [2,8] 失稳口——rs↔灰环槽
    // 配对恒定是 1a 每槽大图灰度指针可捕的前提；静默取 graySlots_）
    rleSlots_ = graySlots_;
    // 【E7】按实拷窗口：钳 [64, rleCap_]；kRleCapOverride 注入小 cap 时窗口随缩
    //（min-cap=8 → 窗口 64 仍 >cap → 每帧补拷＝欠预测天然压测臂）
    rleWin_ = std::max(64, std::min(h.cfg_.fivechain.rleWindow, rleCap_));
    // 261025 实时适配【261103 集成重放回植】：totalCycles=INT_MAX 表示无界
    // 实时会话——reserve 钳位（原版 INT_MAX 直接 reserve＝8.6GB）
    rleNAll_.reserve(static_cast<size_t>(
        std::max(1, std::min(totalCycles_, 65536))));
    dRleRingL_.resize(static_cast<size_t>(rleSlots_));
    dRleRingR_.resize(static_cast<size_t>(rleSlots_));
    // 【N-2】evRleRing_ 不再创建（并入 evGate_——h 头注释）
    for (int i = 0; i < rleSlots_; ++i) {
        dRleRingL_[static_cast<size_t>(i)].create(1, 3 * rleCap_, CV_32SC1);
        dRleRingR_[static_cast<size_t>(i)].create(1, 3 * rleCap_, CV_32SC1);
    }
    cudaMallocHost(&rleCntRing_, 2ull * static_cast<unsigned long long>(rleSlots_) * sizeof(int));
    cudaMallocHost(&rleRunsRing_, 6ull * rleSlots_
                                 * static_cast<unsigned long long>(rleCap_) * sizeof(int));
    rleCopied_.store(firstIdx - 1);   // 首轮 rleSlots_ 帧免等（"此前全已拷出"哨兵）
    // 【批C】【批H·终态默认开】RLE 槽图（构造器成员读取非 static——gtest 进程内
    // _putenv A/B 时构造器每次重读，K12；JMW_RLEGRAPH=0 显式关）；NOGRAPH 总闸优先
    rleGraphArm_ = [] {
        const char* ng = getenv("JMW_NOGRAPH");
        if (ng != nullptr && ng[0] == '1') return false;
        const char* e = getenv("JMW_RLEGRAPH");
        return !(e != nullptr && e[0] == '0');
    }();
    // 【N-6·终态默认开】1a 三合一大图（JMW_1AGRAPH=0 显式关；NOGRAPH 优先；
    // 构造器读）。ABBA IMPROVED（median +4.78——WDDM 提交 7→1/帧真实收益）
    sepBigArm_ = [] {
        const char* ng = getenv("JMW_NOGRAPH");
        if (ng != nullptr && ng[0] == '1') return false;
        const char* e = getenv("JMW_1AGRAPH");
        return !(e != nullptr && e[0] == '0');
    }();

    eCapPts_ = std::max(1024, h.cfg_.fivechain.eMaxPoints
                                  * std::max(1, std::min(100, h.cfg_.fivechain.eBlockSizePct))
                                  / 100);
    eBlocks_.resize(static_cast<size_t>(std::max(2, h.cfg_.fivechain.ePoolBlocks)));
    // 【离面鬼影修复 2026-10-30·根因②】零拷贝默认关（JMW_EZERO=1 显式开实验臂）。
    // 真因（经多轮代理审核定案，非"复写竞态"）：融合算子图重放稳态曾把建图帧
    // 的旧 E 槽指针写进参数块（laser_cloud_fuse_cuda_impl.cu :596 误传 fuseSig_）
    // ——内核每帧读旧槽，旧槽被 ch2 复写后即"帧 N 的点配帧 M 的位姿"（3-50mm
    // 整帧位移，确定性错误；跑间 53~92% 内点波动是幅度波动非发生概率）。
    // 该行已于 2026-10-30 修复（改传当帧 cur），但零拷贝仍依赖"槽生命周期推理
    // 正确"，拷贝路径（固定基指针 d_pts_＋流序 H2D）是构造性隔离更稳——
    // 依据 N-5 自旋臂同类判例（性能优化正确性存疑时默认关、env 显式开），
    // 默认维持关。代价仅 fuse 链 ~150µs/帧（wall ~2ms ≪ 帧周期 6.96ms，
    // 实测帧率零回退）。历史性能记载：零拷贝曾省 fuse mcaH2D 154→4µs（N-4）。
    // 重开前置：算子级确定性单测（GraphArm.InputRefresh 两喂不同数据）＋
    // 金样对拍。构造器成员读取非 static（K12）。
    eZero_ = [] {
        const char* e = getenv("JMW_EZERO");
        return (e != nullptr && e[0] == '1');
    }();
    eDevBlocks_.assign(eBlocks_.size(), nullptr);
    for (auto& b : eBlocks_) {
        if (eZero_) {
            cudaHostAlloc(reinterpret_cast<void**>(&b),
                          3ull * static_cast<unsigned long long>(eCapPts_) * sizeof(float),
                          cudaHostAllocMapped);
        } else {
            cudaMallocHost(&b, 3ull * static_cast<unsigned long long>(eCapPts_) * sizeof(float));
        }
    }
    if (eZero_) {
        for (size_t i = 0; i < eBlocks_.size(); ++i)
            if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&eDevBlocks_[i]),
                                         eBlocks_[i], 0) != cudaSuccess) {
                eDevBlocks_[i] = nullptr;
                eZero_ = false;   // mapped 不可用（理论不现——UVA 全支持）→整臂回退
                break;
            }
    }
    for (int i = static_cast<int>(eBlocks_.size()) - 1; i >= 0; --i) eFree_.push_back(i);
    d_pts_.create(1, eCapPts_, CV_32FC3);

    // fivechain 专属算子（参数与 harness v3/recon 同源同值——对拍前提）
    // 【V5 回迁接线 261115】JMW_LMV5 默认开（261114 用户裁定沿用），=0 显式退回
    // v4/v3（A/B 臂保留）；V5>V4>V3；缺 laser_match_scan_v5 节不启用（D8
    // fail-safe）。v5 激活时前段参数取 v5 节 v3 基＋发射 cardRes（V5 契约）
    // ——在 splitGpu_ 构造前裁定，避免二次构造/二次注表（沙盒 fc_executor 口径）。
    {
        const char* v5e = getenv("JMW_LMV5");
        lmV5_ = !(v5e != nullptr && v5e[0] == '0');
    }
    calib::LaserMatchScanParamsV5 v5p{};
    if (lmV5_) {
        nlohmann::json j5 = h_.cfg_.opParams("laser_match_scan_v5");
        if (!j5.is_object() || j5.empty()) {
            lmV5_ = false;   // D8：缺节不启用，回退 V4/V3
            fprintf(stderr, "[fc] JMW_LMV5 默认开但配置缺 laser_match_scan_v5 节"
                            "——V5 不启用（fail-safe）\n");
        } else if (j5.contains("enabled") && j5["enabled"].is_boolean() && !j5["enabled"].get<bool>()) {
            lmV5_ = false;   // 261212 配置显式关闭 V5（默认关＝保持现役 V3 零回归）
        } else {
            v5p = calib::LaserMatchScanParamsV5::fromJson(j5);
        }
    }
    // 【261115 产线参数口径】前段（发卡几何）参数恒取产线 v3 节＝新扫描仪单一
    // 真源；V5 节只携带骨架/门结构参数（跨机通用），不再内嵌 v3 基（沙盒扫参
    // 值已从 config 移除）。v5p.v3 显式对齐产线 v3 节——后段消费的
    // epipolar_row_step 等与前段同源。
    const auto v3p = calib::LaserMatchScanParamsV3::fromJson(
        h_.cfg_.opParams("laser_match_scan_v3"));
    v5p.v3 = v3p;
    splitGpu_ = std::make_unique<calib::LaserMatchScanSplitGpuV3>(v3p);
    if (lmV5_) splitGpu_->SetEmitCardRes(true);   // 【V5 契约】cardRes 必须发射
    const bool dualTvTable = (h_.tableOdd_ && h_.tableEven_
                              && h_.tableOdd_.get() != h_.tableEven_.get());
    if (dualTvTable) {
        splitGpuEven_ = std::make_unique<calib::LaserMatchScanSplitGpuV3>(v3p);
        if (lmV5_) splitGpuEven_->SetEmitCardRes(true);
    }
    splitCpu_ = std::make_unique<calib::LaserMatchScanSplitCpuV3>(v3p);
    // 261007 参数跟帧走：T/V 共用（组 0——面片逐帧交替下每帧 SetParams 会
    // 重置算子 warmup 引发崩溃）；窗 [34,86] 同盖 T 实测 61~87 与 V 39~62。
    // 【261115 产线口径】逐管覆盖对全部后段臂生效（V5/V4/V3——新机四管
    // 实测调优值；V5 前段若需独立窄窗调参，产线扫参后写入 v3 节即可）。
    for (int t = 0; t < 4; ++t) h_.v3TubeParams_[t] = v3p;
    h_.v3TubeParams_[0].cascade_spacing_px = 52.0f;   // T 左斜（组 0 与 V 共用）
    h_.v3TubeParams_[0].cascade_spacing_tol = 0.68f;
    h_.v3TubeParams_[1] = h_.v3TubeParams_[0];        // V 右斜（同组同值）
    // C(2) 单线——cascade lidDiff==1 不触发，保持基础包
    h_.v3TubeParams_[3].cascade_spacing_px = 88.0f;   // D 精细 窗[62,114]（实测 68~108）
    h_.v3TubeParams_[3].cascade_spacing_tol = 0.30f;
    h_.v3TubeParams_[3].match_threshold = 12.0f;      // 261107 表 rms 6.4 下收紧
    //    （32px 窗放重叠窗错卡存活跨线错配；12 只留准预测）
    h_.v3ParamGroup_.store(-1, std::memory_order_relaxed);
    reconP_ = calib::LaserReconstructParams::fromJson(
        h_.cfg_.opParams("laser_reconstruct"));
    // 261030 飞线门阈值（laser_reconstruct 节点 linePlaneGateMm——07 侧治理
    // 参数随算子配置下发；默认 0=关；env JMW_FC_LINEPLANE 覆盖）【261103 重放】
    {
        const auto& jn = h_.cfg_.opParams("laser_reconstruct");
        if (jn.contains("linePlaneGateMm"))
            linePlaneGateMm_ = jn.value("linePlaneGateMm", 0);
        if (jn.is_object()) {
            lineContinuityGate_ = jn.value("lineContinuityGate", false);
            lineJumpMm_ = jn.value("lineJumpMm", 3.5f);
            lineMinRunPts_ = jn.value("lineMinRunPts", 8);
            if (!(lineJumpMm_ > 0.0f && lineJumpMm_ <= 50.0f)) lineJumpMm_ = 3.5f;
            if (lineMinRunPts_ < 2) lineMinRunPts_ = 2;
            if (lineMinRunPts_ > 200) lineMinRunPts_ = 200;
        }
    }
    if (const char* e = getenv("JMW_FC_LINEPLANE")) linePlaneGateMm_ = atoi(e);
    if (lineContinuityGate_) {
        JMW_LOG_INFO("07-FiveChain",
            "[FC-LINECONT] 沿线 3D 连续性切段门已启用: jumpMm={:.1f} minRunPts={} (linePlaneGateMm={})",
            lineJumpMm_, lineMinRunPts_, linePlaneGateMm_);
    }
    reconCpu_ = std::make_unique<calib::LaserReconstructCpu>(reconP_);
    // —— 261212 自 zg_chain 沙盒移植：Z1 三维化 / Z3 质量门 / Z4 在线 TSDF 融合 ——
    {
        const auto& jTri = h_.cfg_.opParams("zg_triangulate");
        if (jTri.is_object() && jTri.value("enabled", false)) {
            if (!h_.calib_.P1.empty() && !h_.calib_.P2.empty()) {
                zgTriBase_ = zg::ZgTriangulateParams::fromJson(
                    jTri, zg::paramsFromCalib(h_.calib_.P1, h_.calib_.P2));
                zgTriOn_ = (zgTriBase_.f > 0.0 && zgTriBase_.b_mm > 0.0);
                JMW_LOG_INFO("07-FiveChain",
                    "[FC-ZG] Z1 三维化（zg_triangulate）已启用: f={:.2f} b={:.3f}mm "
                    "depth=({:.1f},{:.1f}) x=[{:.0f},{:.0f}] y=[{:.0f},{:.0f}] tempCoef={:.4f}‰",
                    zgTriBase_.f, zgTriBase_.b_mm, zgTriBase_.depth_lo, zgTriBase_.depth_hi,
                    zgTriBase_.x_lo, zgTriBase_.x_hi, zgTriBase_.y_lo, zgTriBase_.y_hi,
                    zgTriBase_.temp_coef_per_mille);
            } else {
                JMW_LOG_WARN("07-FiveChain",
                    "[FC-ZG] zg_triangulate.enabled=true 但 P1/P2 为空，回退现役 laser_reconstruct");
            }
        }
    }
    {
        const auto& jGate = h_.cfg_.opParams("zg_dispatch_gate");
        if (jGate.is_object() && jGate.value("enabled", false)) {
            zgGateOn_ = true;
            zgGateMinMarkers_ = jGate.value("minMarkers", 4);
            zgGateRmsMm_ = jGate.value("rmsGateMm", 2.0);
            zgGateRmsMult_ = jGate.value("rmsMultiplier", 2);
            JMW_LOG_INFO("07-FiveChain",
                "[FC-ZG] Z3 质量门（zg_dispatch_gate）已启用: minMarkers={} rms<={:.2f}mm (base={}×{})",
                zgGateMinMarkers_, zgGateRmsMm_ * zgGateRmsMult_, zgGateRmsMm_, zgGateRmsMult_);
        }
    }
    {
        const auto& jPf = h_.cfg_.opParams("zg_online_fusion");
        if (jPf.is_object() && jPf.value("enabled", false)) {
            vfm::Options opt;
            opt.grid_size = jPf.value("gridMm", 0.5f);
            opt.engine = jPf.value("engine", std::string("gpu"));
            opt.avg_fuse = jPf.value("avgFuse", true);
            opt.per_frame_vote = jPf.value("perFrameVote", true);
            zgOnlineExportOnStop_ = jPf.value("exportPlyOnStop", true);
            zgOnlineOutPath_ = jPf.value("outPath", std::string("artifacts/zg_online_tsdf.ply"));
            try {
                zgOnlinePf_ = std::make_unique<ZGAPI_PointFusion>();
                zgOnlinePf_->Initialize(opt);
                zgOnlineFuseOn_ = true;
                JMW_LOG_INFO("07-FiveChain",
                    "[FC-ZG] Z4 在线 TSDF 融合（zg_online_fusion）已启用: engine={} grid={}mm "
                    "avgFuse={} perFrameVote={} exportOnStop={} out={}",
                    opt.engine, opt.grid_size, opt.avg_fuse, opt.per_frame_vote,
                    zgOnlineExportOnStop_, zgOnlineOutPath_);
            } catch (const std::exception& e) {
                JMW_LOG_WARN("07-FiveChain",
                    "[FC-ZG] zg_online_fusion 初始化失败（已降级关闭）: {}", e.what());
                zgOnlinePf_.reset();
                zgOnlineFuseOn_ = false;
            }
        }
    }
    // 261031 口径统一：CMTT uR 偏置模型注册（离线拟合产物——FitUrbiasModel
    // 测试消费 checkpoint 生成 config/urbias.json；env JMW_FC_URBIAS=wx,wy,wz
    // 优先）。匹配期逐点补偿（ω 一阶旋转→v 向 CMOS 偏移→dZ），激光深度
    // 出厂即对齐标志点链（P2 原始口径）——live 云与 GBA 重放同享
    //【261103 集成重放；仅 GPU 路——CPU split 为对拍调试路径无偏置机制】
    {
        std::vector<float> ub(3, 0.0f);
        bool has = false;
        if (const char* e = std::getenv("JMW_FC_URBIAS")) {
            if (sscanf(e, "%f,%f,%f", &ub[0], &ub[1], &ub[2]) == 3) has = true;
        } else {
            std::ifstream ubf("config/urbias.json");
            if (ubf.is_open()) {
                try {
                    const auto j = nlohmann::json::parse(ubf);
                    ub = {j.at("wx").get<float>(), j.at("wy").get<float>(),
                          j.at("wz").get<float>()};
                    has = true;
                } catch (...) {}
            }
        }
        if (has) {
            splitGpu_->SetuRBiasModel(ub[0], ub[1], ub[2], 0.0f);
            if (splitGpuEven_) splitGpuEven_->SetuRBiasModel(ub[0], ub[1], ub[2], 0.0f);
            JMW_LOG_INFO("07-FiveChain",
                "[FC-URBIAS] uR 偏置模型注册: wx={:.6f} wy={:.6f} wz={:.6f}（dtx=0，GPU 路）",
                ub[0], ub[1], ub[2]);
        }
    }
    splitGpu_->Warmup(40000, 40000);   // 冷启动防护（P2 交付项）
    // 【N4·测量卫生】温表预注：双管表构造期注入，把 140MB 级上传＋流同步挪出
    // 首帧计时窗（此前落在 fc 帧 3/4 的 1b 线程——Warmup 只分配缓冲不注表；
    // 两管共表时第二次注入走 skip-fast-path 天然无害）。2026-10-23 第三轮 N4。
    // 【261120·缺温表默认 22.5℃】无表不注（SetCurrentTemperature 无表即抛）——
    // 缺表会话按名义温 22.5 继续，激光段逐帧跳过（fcV3Front 守卫）
    if (h_.tableOdd_) {
        splitGpu_->SetTempTable(h_.tableOdd_);
        splitGpu_->SetCurrentTemperature(h_.cfg_.runtime.nominalTemperature);
    }
    if (splitGpuEven_) {
        splitGpuEven_->Warmup(40000, 40000);
        splitGpuEven_->SetTempTable(h_.tableEven_);
        splitGpuEven_->SetCurrentTemperature(h_.cfg_.runtime.nominalTemperature);
        JMW_LOG_INFO("07-FiveChain",
            "[FC-V3DUAL] 双管独立显卡表槽已启用（T/V 各驻留独立 GPU 温表，切管零重传）");
    } else if (h_.tableEven_ && h_.tableEven_.get() != h_.tableOdd_.get()) {
        splitGpu_->SetTempTable(h_.tableEven_);
        splitGpu_->SetCurrentTemperature(h_.cfg_.runtime.nominalTemperature);
    }

    // 【V5 回迁接线 261115】后段 V5/V4 构造。V5 默认开（JMW_LMV5=0 显式关）；
    // V4＝显式实验臂（JMW_LMV4=1 开——对齐仓内 fullGpu_ 同款「默认关+env 实验臂」
    // 惯例；沙盒的 V4 默认开属其历史沿革，产线回退语义＝缺 V5 直落 V3 保底）。
    // V5 后段零查表（无温表/温度注入），仅 Q（深度门可选，未注入自动关）；
    // V4 后段构造期双管温表预注（双槽缓存）＋执行期按管切表（见 back-end 路由）。
    {
        const char* v4e = getenv("JMW_LMV4");
        lmV4_ = (v4e != nullptr && v4e[0] == '1');
    }
    if (lmV5_) {
        splitCpuV5_ = std::make_unique<calib::LaserMatchScanSplitCpuV5>(v5p);
        if (!h_.calib_.Q.empty())
            splitCpuV5_->SetStereoQ(h_.calib_.Q);
        // 【261115 用户要求】扫码可辨：会话级选路证据（后段=V5）
        JMW_LOG_INFO("07-FiveChain",
            "[fc] 激光匹配后段=V5 人工8步（JMW_LMV5 默认开，=0 退 v4/v3）；"
            "逐帧确认看 \"[fc:v5] cycle=...\"（首帧+每500帧）");
    } else if (lmV4_) {
        nlohmann::json j4 = h_.cfg_.opParams("laser_match_scan_v4");
        if (!j4.is_object() || j4.empty())
            j4 = h_.cfg_.opParams("laser_match_scan_v3");   // 缺节回读 v3（键为子集）
        splitCpuV4_ = std::make_unique<calib::LaserMatchScanSplitCpuV4>(
            calib::LaserMatchScanParamsV4::fromJson(j4));
        splitCpuV4_->SetTempTable(h_.tableOdd_);   // 【261120】缺表守卫同 splitGpu_
        if (h_.tableOdd_)
            splitCpuV4_->SetCurrentTemperature(h_.cfg_.runtime.nominalTemperature);
        splitCpuV4_->SetTempTable(h_.tableEven_);
        if (h_.tableEven_)
            splitCpuV4_->SetCurrentTemperature(h_.cfg_.runtime.nominalTemperature);
        if (!h_.calib_.Q.empty())
            splitCpuV4_->SetStereoQ(h_.calib_.Q);
    } else {
        // 【261115 用户要求】扫码可辨：三种后段各打一行，会话启动即知选了谁
        JMW_LOG_INFO("07-FiveChain",
            "[fc] 激光匹配后段=V3 分体（JMW_LMV5=0 或配置缺 laser_match_scan_v5 节）");
    }

    // —— 【全GPU链2】默认关（2026-10-27 对齐仓内"默认关+env实验臂"惯例；
    // FG/SP 四轮 ABAB 已证分体更优 80-85 vs 67-73）；JMW_FC_FULLGPU=1 开整体版实验臂 ——
    // 【261212】整体版臂不走后段 V5/V4、也不走 CPU 三维化（Z1 zg_triangulate）——
    // 配置显式启用了 V5 或 Z1 时强制回分体路径，否则两项新算法被环境变量静默绕过
    // （真机实证：Z1 累计 kept=0、V5 一次未跑）。
    {
        const char* fg = getenv("JMW_FC_FULLGPU");
        fullGpu_ = (fg != nullptr && fg[0] == '1');
        if (fullGpu_ && (lmV5_ || lmV4_ || zgTriOn_)) {
            JMW_LOG_WARN("07-FiveChain",
                "[fc] JMW_FC_FULLGPU=1 但已启用 V5/V4 后段或 Z1 三维化"
                "——整体版臂关闭，走分体路径（lmV5={} lmV4={} zgTri={}）",
                lmV5_ ? 1 : 0, lmV4_ ? 1 : 0, zgTriOn_ ? 1 : 0);
            fullGpu_ = false;
        }
    }
    // 261206 T/V 相位自纠偏启用条件：T/V 两表齐备且不是同一张（单表回退模式下换表无意义）
    tvRetryOn_ = h_.tableFor(0) && h_.tableFor(1) && h_.tableFor(0) != h_.tableFor(1);
    const char* tvpOff = getenv("JMW_FC_TVPHASE");          // 逃生门：=0 显式关＝旧行为
    if (tvpOff != nullptr && tvpOff[0] == '0') tvRetryOn_ = false;
    if (fullGpu_ && tvRetryOn_)
        JMW_LOG_INFO("07-FiveChain",
                     "[FC-TVPHASE] T/V 管号相位自纠偏启用（整体版臂；T/V 两表分立，"
                     "连续 3 帧「当前表 0、另一张表 >0」即翻转）");
    else if (!fullGpu_ && tvRetryOn_)
        JMW_LOG_INFO("07-FiveChain",
                     "[FC-TVPHASE] T/V 管号相位自纠偏启用（分体路径；T/V 两表分立，"
                     "正常帧零开销，匹配塌陷时探查另一张表并在 3 帧内自动翻转）");
    if (fullGpu_) {
        matchFull_ = std::make_unique<calib::LaserMatchScanCudaV3>(v3p);
        matchFull_->Warmup(40000, 40000);   // 与 splitGpu_ 同容量口径
        if (h_.tableOdd_) {
            matchFull_->SetTempTable(h_.tableOdd_);    // 【261120】缺表守卫同 splitGpu_
            matchFull_->SetCurrentTemperature(h_.cfg_.runtime.nominalTemperature);
        }
        if (dualTvTable) {
            matchFullEven_ = std::make_unique<calib::LaserMatchScanCudaV3>(v3p);
            matchFullEven_->Warmup(40000, 40000);
            matchFullEven_->SetTempTable(h_.tableEven_);
            matchFullEven_->SetCurrentTemperature(h_.cfg_.runtime.nominalTemperature);
        } else if (h_.tableEven_ && h_.tableEven_.get() != h_.tableOdd_.get()) {
            matchFull_->SetTempTable(h_.tableEven_);
            matchFull_->SetCurrentTemperature(h_.cfg_.runtime.nominalTemperature);
        }
        // 261103 集成重放：整体版同注 uR 偏置（与 splitGpu_ 同参）
        if (const char* e = std::getenv("JMW_FC_URBIAS"); e) {
            float ux = 0, uy = 0, uz = 0;
            if (sscanf(e, "%f,%f,%f", &ux, &uy, &uz) == 3) {
                matchFull_->SetuRBiasModel(ux, uy, uz, 0.0f);
                if (matchFullEven_) matchFullEven_->SetuRBiasModel(ux, uy, uz, 0.0f);
            }
        }
        reconGpu_ = std::make_unique<calib::LaserReconstructCuda>(reconP_);
        reconGpu_->Warmup(40000);
        iRingPtsL_.resize(static_cast<size_t>(iRingSlots_));
        iRingIdsL_.resize(static_cast<size_t>(iRingSlots_));
        iRingPtsR_.resize(static_cast<size_t>(iRingSlots_));
        iRingIdsR_.resize(static_cast<size_t>(iRingSlots_));
        for (int i = 0; i < iRingSlots_; ++i) {
            iRingPtsL_[static_cast<size_t>(i)].create(1, iRingCap_, CV_32FC2);
            iRingIdsL_[static_cast<size_t>(i)].create(1, iRingCap_, CV_32SC1);
            iRingPtsR_[static_cast<size_t>(i)].create(1, iRingCap_, CV_32FC2);
            iRingIdsR_[static_cast<size_t>(i)].create(1, iRingCap_, CV_32SC1);
        }
        evIRing_.resize(static_cast<size_t>(iRingSlots_));
        for (int i = 0; i < iRingSlots_; ++i)
            cudaEventCreateWithFlags(&evIRing_[static_cast<size_t>(i)],
                                     cudaEventDisableTiming);
        iRingDone_.store(firstIdx - 1);
        std::cout << "[fivechain] 链2全GPU臂开启（整体版匹配＋GPU重建＋D2H→E 块；"
                     "JMW_FC_FULLGPU=0 回退分体）"
                  << std::endl;
    }

    // 【指标】逐帧记录＋GPU busy 近似事件对（timing 环 8 深，延迟查询）
    metricsOn_ = !(getenv("JMW_FCMETRICS") != nullptr
                   && std::string(getenv("JMW_FCMETRICS")) == "0");
    busyProbe_ = (getenv("JMW_FCBUSY") != nullptr
                  && getenv("JMW_FCBUSY")[0] != '0');   // 【R3-低8】默认关；=0 显式关（全仓约定）
    if (const char* e = getenv("JMW_FCDBG")) dbgInterval_ = atoi(e);
    if (dbgInterval_ <= 0) dbgInterval_ = 0;
    // 261025 实时适配【261103 集成重放回植】：无界会话（INT_MAX 哨兵）免建
    // 逐帧记录（原版 new FcFrameRec[0x7fffffff]＝85GB+ → bad_alloc 即 261103
    // 扫描启动即停的崩点；recs_ 空时全消费点由 metricsOn_&&recs_ 守卫跳过）
    constexpr int kFcUnbounded = 0x7fffffff;
    if (totalCycles_ > 0 && totalCycles_ != kFcUnbounded)
        recs_.reset(new FcFrameRec[static_cast<size_t>(totalCycles_)]);
    if (busyProbe_) {
        evBusy1aA_.resize(static_cast<size_t>(busyRing_ + 1));   // 环容量=回看距+1（防槽自碰）
        evBusy1aB_.resize(static_cast<size_t>(busyRing_ + 1));
        evBusy1bA_.resize(static_cast<size_t>(busyRing_ + 1));
        evBusy1bB_.resize(static_cast<size_t>(busyRing_ + 1));
        for (int i = 0; i < busyRing_ + 1; ++i) {
            cudaEventCreate(&evBusy1aA_[static_cast<size_t>(i)]);
            cudaEventCreate(&evBusy1aB_[static_cast<size_t>(i)]);
            cudaEventCreate(&evBusy1bA_[static_cast<size_t>(i)]);
            cudaEventCreate(&evBusy1bB_[static_cast<size_t>(i)]);
        }
    }

    h_.fcFuseStreamPtr_ = &fS_;
    // 【B2 修复·低优先级融合流·2026-10-29】nsys 定谳：融合内核与 1b 关键路径
    // 撞车（重叠 82.3%，主撞对象＝TightenCards 77%）＝B2 拆除阻塞回读的意外
    // 节拍器所致。低优先级流让 SM 调度器只在空闲时给融合块——把意外节拍变
    // 硬件自觉，B2 的 API 收益保留。默认开；JMW_FUSELOWPRIO=0 显式关回普通流。
    // 归档：B2机理定谳-隐形节拍器-2026-10-29.md §四b。
    static const bool fuseLowPrioOn_ = [] {
        const char* e = getenv("JMW_FUSELOWPRIO");
        return !(e != nullptr && e[0] == '0');
    }();
    if (fuseLowPrioOn_) {
        int lo = 0, hi = 0;
        if (cudaDeviceGetStreamPriorityRange(&lo, &hi) == cudaSuccess && lo < hi) {
            cudaStream_t raw = nullptr;
            if (cudaStreamCreateWithPriority(&raw, cudaStreamNonBlocking, lo)
                == cudaSuccess) {
                fS_ = cv::cuda::StreamAccessor::wrapStream(raw);
                fuseLowStream_ = raw;   // wrap 不转移所有权——析构显式销毁
                std::cout << "[fivechain] 融合流低优先级已启用（priority=" << lo
                          << "）" << std::endl;
            } else {
                std::cerr << "[fivechain] 低优先级融合流创建失败——回退普通流"
                          << std::endl;
            }
        }
    }
    gateFed_.store(firstIdx - 1);    // evGate 首帧免等哨兵（槽未占用）
    lmaskFed_.store(firstIdx - 1);   // lmask 首帧免等哨兵

    thReader_ = std::thread([this] { readerLoop(); });
    thUp_ = std::thread([this] { uploadLoop(); });
    // CUDA链1：默认二分 1a/1b（2026-10-21 调优后反超单线程＋正确性 0 diffs）；
    // JMW_FCSPLIT=0 强制回退单线程（病理环境 kill-switch），=1 强制开
    {
        bool split = h.cfg_.fivechain.splitChain1;
        if (const char* e = getenv("JMW_FCSPLIT")) split = (std::string(e) != "0");
        if (split) {
            th1a_ = std::thread([this] { chain1aLoop(); });
            th1b_ = std::thread([this] { chain1bLoop(); });
            std::cout << "[fivechain] CUDA链1 二分 1a/1b（lmask " << lmaskSlots_
                      << " 槽环＋cv 等待）" << std::endl;
        } else {
            th1_ = std::thread([this] { chain1Loop(); });
        }
    }
    for (int i = 0; i < mkLanes_; ++i)
        mkThs_.emplace_back([this, i] { markerLoop(i); });
    thReg_ = std::thread([this] { regLoop(); });
    th2_ = std::thread([this] { chain2Loop(); });
    thFuse_ = std::thread([this] { fuseLoop(); });
}

bool FiveChainExecutor::captureStreamsNonBlocking() const {
    const cv::cuda::Stream* ss[] = { &upS_, &gS_, &gS2_, &cS_, &fS_ };
    const char* nm[] = { "upS_", "gS_", "gS2_", "cS_", "fS_" };
    for (int k = 0; k < 5; ++k) {
        unsigned int f = 0;
        const cudaError_t e = cudaStreamGetFlags(cv::cuda::StreamAccessor::getStream(*ss[k]), &f);
        if (getenv("JMW_FC_STREAMDBG"))
            fprintf(stderr, "[FC-STREAMDBG] %s err=%d flags=0x%x\n", nm[k], (int)e, f);
        if (e != cudaSuccess || !(f & cudaStreamNonBlocking)) return false;
    }
    return true;
}

FiveChainExecutor::~FiveChainExecutor() {
    const long long tStop0 = steadyNs();   // ns——261205 停机计时诊断
    const auto msSince = [tStop0](long long t) {
        return static_cast<double>(t - tStop0) / 1000000.0;
    };
    stopAll();
    // 261212 Z1/Z3/Z4 停机摘要＋Z4 在线 TSDF 网格落盘（仅启用时执行）
    if (zgTriOn_) {
        JMW_LOG_INFO("07-FiveChain",
            "[FC-ZG] Z1 三维化累计: kept={} depthOut={} xyOut={}",
            zgTriKept_.load(), zgTriDepthOut_.load(), zgTriXyOut_.load());
    }
    if (zgGateOn_) {
        JMW_LOG_INFO("07-FiveChain",
            "[FC-ZG] Z3 质量门累计拦截={} 帧", zgGateBlocked_.load());
    }
    if (lineContinuityGate_) {
        JMW_LOG_INFO("07-FiveChain",
            "[FC-LINECONT] 沿线 3D 连续性门累计剔除={} 点（台阶遮挡错配/反光短碎段）",
            zContPruned_.load());
    }
    if (zgOnlineFuseOn_ && zgOnlinePf_) {
        const long long nf = zgOnlineFusedFrames_.load();
        if (zgOnlineExportOnStop_ && nf > 0) {
            const int nt = zgOnlinePf_->Reconstruct(nullptr);
            const int nv = zgOnlinePf_->GetVerticesNum();
            if (nt > 0 && nv > 0 && zgOnlinePf_->GetVertexs() && zgOnlinePf_->GetTriangleIndices()) {
                const bool ok = Scanner::pipeline::writeZgMeshBinaryPly(
                    zgOnlineOutPath_, zgOnlinePf_->GetVertexs(), static_cast<size_t>(nv),
                    zgOnlinePf_->GetTriangleIndices(), static_cast<size_t>(nt), true);
                JMW_LOG_INFO("07-FiveChain",
                    "[FC-ZG] Z4 在线 TSDF 停机构网: 融合帧={} 顶点={} 三角={} 导出{}({})",
                    nf, nv, nt, ok ? "成功" : "失败", zgOnlineOutPath_);
            } else {
                JMW_LOG_INFO("07-FiveChain",
                    "[FC-ZG] Z4 在线 TSDF 停机构网: 融合帧={} 输出 0 三角", nf);
            }
        }
        zgOnlinePf_.reset();
    }
    const long long tSync0 = steadyNs();
    if (tSync0 - tStop0 > 200000000LL)
        JMW_LOG_WARN("07-FiveChain", "[FC-STOP] stopAll（关通道＋join 全线程）耗时 {:.0f} ms",
                     msSince(tSync0));
    // 【R3-F4】无条件设备同步：metricsOn_=0 时 stopAll 后仍可有在飞 D2H/H2D（RLE 环/
    // E 块），随后 cudaFreeHost 释放锁页＝UB——先收尾再释放
    cudaDeviceSynchronize();
    const long long tSync1 = steadyNs();
    if (tSync1 - tSync0 > 200000000LL)
        JMW_LOG_WARN("07-FiveChain", "[FC-STOP] cudaDeviceSynchronize 耗时 {:.0f} ms err={}",
                     static_cast<double>(tSync1 - tSync0) / 1000000.0,
                     cudaGetErrorString(cudaGetLastError()));
    if (tSync1 - tStop0 > 200000000LL)
        JMW_LOG_WARN("07-FiveChain", "[FC-STOP] 执行器析构（stopAll＋设备同步）合计 {:.0f} ms",
                     msSince(tSync1));
    if (getenv("JMW_FCDIAG")) {
        fprintf(stderr, "[fc:diag] post-stopAll err=%s\n",
                cudaGetErrorString(cudaGetLastError()));
    }
    // 指标落盘须在事件销毁前（延迟查询 busy 事件对）
    if (metricsOn_) {
        writeMetricsCsv_();
        if (getenv("JMW_FCDIAG"))
            fprintf(stderr, "[fc:diag] post-csv err=%s\n",
                    cudaGetErrorString(cudaGetLastError()));
    }
    // 指标落盘须在事件销毁前（延迟查询 busy 事件对）
    if (metricsOn_) {
        cudaDeviceSynchronize();   // abort 残留在飞 GPU 工作收尾（查询合法化）
        if (getenv("JMW_FCDIAG"))
            fprintf(stderr, "[fc:diag] post-sync err=%s\n",
                    cudaGetErrorString(cudaGetLastError()));
        writeMetricsCsv_();
        if (getenv("JMW_FCDIAG"))
            fprintf(stderr, "[fc:diag] post-csv err=%s\n",
                    cudaGetErrorString(cudaGetLastError()));
    }
    if (fuseLowStream_) {   // 【B2 修复】低优先级融合流显式销毁（wrap 不拥有）
        cudaStreamDestroy(fuseLowStream_);
        fuseLowStream_ = nullptr;
    }
    for (auto& e : evUpl_) if (e) cudaEventDestroy(e);
    for (auto& e : evSlot_) if (e) cudaEventDestroy(e);
    if (evGate_) { cudaEventDestroy(evGate_); evGate_ = nullptr; }
    // 【B5】evLmaskRing_ 已随事件合一退役（构造期不再创建）
    // 【N-2】evRleRing_ 已随事件合一退役删除（并入 evGate_）
    // 【批C】RLE 槽图销毁（devSync 之后——K4 在飞图销毁 UB 防线）
    for (auto& ge : rleGraphExec_) if (ge) { cudaGraphExecDestroy(ge); ge = nullptr; }
    for (auto& g : rleGraph_) if (g) { cudaGraphDestroy(g); g = nullptr; }
    // 【N-6】1a 三合一大图销毁（同 K4 防线）
    for (auto& ge : sepBigExec_) if (ge) { cudaGraphExecDestroy(ge); ge = nullptr; }
    for (auto& g : sepBig_) if (g) { cudaGraphDestroy(g); g = nullptr; }
    for (auto& e : evBusy1aA_) if (e) cudaEventDestroy(e);
    for (auto& e : evBusy1aB_) if (e) cudaEventDestroy(e);
    for (auto& e : evBusy1bA_) if (e) cudaEventDestroy(e);
    for (auto& e : evBusy1bB_) if (e) cudaEventDestroy(e);
    if (rleCntRing_) { cudaFreeHost(rleCntRing_); rleCntRing_ = nullptr; }
    if (warmScratchD_) { cudaFree(warmScratchD_); warmScratchD_ = nullptr; }   // 【批1·E5】
    if (rleRunsRing_) { cudaFreeHost(rleRunsRing_); rleRunsRing_ = nullptr; }
    for (auto& b : eBlocks_) if (b) cudaFreeHost(b);
    eBlocks_.clear();
    h_.fcActive_ = false;
    h_.fcFuseStreamPtr_ = nullptr;
}

// 261030 软停（信号段——不含线程 join；stopAll 复用同款信号后追 join）
// 【261103 集成重放】stopRealtime 先软停再 join——析构抽走脚下对象＝空指针
// 成员读崩（0x748）根治
void FiveChainExecutor::requestStop() {
    stop_.store(true);
    chRead_.close(); chGpu_.close(); ch1ab_.close();
    for (auto& q : aQs_) q->close();
    chB_.close(); chC_.close(); chD_.close(); chE_.close(); chF_.close();
    {
        std::lock_guard<std::mutex> lk(fedMtx_);
        fedIdx_ = totalCycles_;   // 解除上传线程 fed 等待
    }
    gateFed_.store(totalCycles_);
    lmaskFed_.store(totalCycles_);
    rleCopied_.store(totalCycles_);
    fedCv_.notify_all();
    gateCv_.notify_all();
    jobCv_.notify_all();
    eCv_.notify_all();
}

void FiveChainExecutor::stopAll() {
    stop_.store(true);
    chRead_.close(); chGpu_.close(); ch1ab_.close();
    for (auto& q : aQs_) q->close();
    chB_.close(); chC_.close(); chD_.close(); chE_.close(); chF_.close();
    {
        std::lock_guard<std::mutex> lk(fedMtx_);
        fedIdx_ = totalCycles_;   // 解除上传线程 fed 等待
    }
    gateFed_.store(totalCycles_);
    lmaskFed_.store(totalCycles_);
    rleCopied_.store(totalCycles_);
    fedCv_.notify_all();
    gateCv_.notify_all();
    jobCv_.notify_all();
    eCv_.notify_all();
    // 261205 停机计时诊断（日志件）：真机第二趟会话停止流程走不完（FC-RSTAT-FINAL/
    // Destroy 未出现）且 3.7s 后线程在 OperatorLib 读空指针崩溃；离线复现＝每轮停止
    // 固定卡 ~4s。逐线程 join 计时——>200ms 记 WARN，定位是哪根线程退不出。
    const auto joinTimed = [](const char* name, std::thread& t) {
        if (!t.joinable()) return;
        const long long t0 = steadyNs();   // ns
        t.join();
        const double ms = static_cast<double>(steadyNs() - t0) / 1000000.0;
        if (ms > 200.0)
            JMW_LOG_WARN("07-FiveChain", "[FC-STOP] join {} 耗时 {:.0f} ms（线程停机迟缓）",
                         name, ms);
    };
    joinTimed("reader", thReader_);
    joinTimed("upload", thUp_);
    joinTimed("chain1", th1_);
    joinTimed("chain1a", th1a_);
    joinTimed("chain1b", th1b_);
    for (size_t k = 0; k < mkThs_.size(); ++k) {
        char nm[16];
        std::snprintf(nm, sizeof(nm), "marker%u", static_cast<unsigned>(k));
        joinTimed(nm, mkThs_[k]);
    }
    joinTimed("reg", thReg_);
    joinTimed("chain2", th2_);
    joinTimed("fuse", thFuse_);
}

// ============================================================================
// GPU busy 近似：延迟 8 帧查询事件对 elapsed（时序事件环；查询前 cudaEventQuery
// 就绪才读，未就绪留待下帧/析构兜底）
// ============================================================================
void FiveChainExecutor::recordBusySpan_(int idx, bool oneA) {
    if (!busyProbe_ || !metricsOn_ || !recs_) return;
    const int back = idx - busyRing_;
    if (back < firstIdx_) return;
    auto& evA = oneA ? evBusy1aA_ : evBusy1bA_;
    auto& evB = oneA ? evBusy1aB_ : evBusy1bB_;
    // 环容量=busyRing_+1：回看 busyRing_ 帧必落在不同槽（防查询帧自身记录）
    const size_t s = static_cast<size_t>(back) % static_cast<size_t>(busyRing_ + 1);
    // 探测/计时产生的非致命错误码（NotReady/InvalidResourceHandle——未记录或未
    // 完成事件的合法探测结果）必须自行清账：残留会毒害后续第三方
    // cudaGetLastError() 消费者（flat ensureBuffers 实证）
    if (cudaEventQuery(evB[s]) != cudaSuccess) {
        cudaGetLastError();
        return;   // 未完成——下帧再试
    }
    float ms = 0.f;
    if (cudaEventElapsedTime(&ms, evA[s], evB[s]) == cudaSuccess)
        recs_[static_cast<size_t>(back)].v[oneA ? kFcGpu1a : kFcGpu1b]
            .store(static_cast<long long>(ms * 1000.0), std::memory_order_relaxed);   // μs
    cudaGetLastError();
}

// ============================================================================
// 读帧线程（在飞闸＝Job 池空闲；读帧失败＝全程墓碑 Job）
// ============================================================================
void FiveChainExecutor::readerLoop() {
    jmw::census::setStage("reader");
    for (int idx = firstIdx_; idx < totalCycles_; ++idx) {
        FcJob* job = acquireJob();   // 池空＝在飞满（原 slotCv_ 闸门语义）
        if (job == nullptr) break;   // stop
        const long long tRd0 = steadyNs();
        job->idx = idx;
        job->record = idx >= h_.cfg_.runtime.warmupCycles;
        const auto& cyc = h_.src_->cycles[static_cast<size_t>(idx)];
        cv::Mat gl, gr;
        std::string rerr;
        if (!h_.src_->readFrame(cyc.laserIdx, true, gl, rerr)
            || !h_.src_->readFrame(cyc.laserIdx, false, gr, rerr)) {
            job->readFail = true;
            job->err = rerr.empty() ? "读帧失败" : rerr;
            tombCount_.fetch_add(1);
        } else {
            job->prod.frameGrayL = gl;
            job->prod.frameGrayR = gr;
            // 261109 帧元数据接线（根因修复：onFrameMeta 钩子此前只赋值未调用
            // ——快照 R/P/Q/帧温/metaValid 全程未填＝重建恒走构造期名义温档的断点）：
            // 读到本帧 L/R 后即填，链线程消费
            if (h_.onFrameMeta) h_.onFrameMeta(idx, job->prod);
        }
        job->stUs[0] = (steadyNs() - tRd0) / 1000;
        chRead_.push(job);
        chCount_[0].fetch_add(1);
    }
    chRead_.close();
}

// ============================================================================
// 预上传线程（灰度环写槽 k；槽释放双保险＝fed 提交序＋evSlot 执行序）
// ============================================================================
void FiveChainExecutor::uploadLoop() {
    jmw::census::setStage("upload");
    void* v = nullptr;
    while (chRead_.pop(v)) {
        FcJob* j = static_cast<FcJob*>(v);
        const long long tUp0 = steadyNs();
        const int slot = j->idx % graySlots_;
        const auto cs = cv::cuda::StreamAccessor::getStream(upS_);
        if (j->idx >= firstIdx_ + graySlots_) {
            std::unique_lock<std::mutex> lk(fedMtx_);
            fedCv_.wait(lk, [&] {
                return stop_.load() || fedIdx_ >= j->idx - graySlots_;
            });
            if (stop_.load()) {
                chGpu_.push(j);   // 排空责任：继续下传防下游永等
                chCount_[1].fetch_add(1);
                continue;
            }
            lk.unlock();
            cudaStreamWaitEvent(cs, evSlot_[static_cast<size_t>(slot)], 0);
        }
        h_.d_grayLanesL_[static_cast<size_t>(slot)].upload(j->prod.frameGrayL, upS_);
        h_.d_grayLanesR_[static_cast<size_t>(slot)].upload(j->prod.frameGrayR, upS_);
        cudaEventRecord(evUpl_[static_cast<size_t>(slot)], cs);
        j->stUs[1] = (steadyNs() - tUp0) / 1000;
        chGpu_.push(j);
        chCount_[1].fetch_add(1);
    }
    chGpu_.close();
}

// ============================================================================
// CUDA链1 分离段（免上传版——灰度环槽已由预上传就位）
// ============================================================================
void FiveChainExecutor::fcSeparation(FcJob* j) {
    auto& p = j->prod;
    try {
        h_.timeBegin();
        const int slot = j->idx % graySlots_;
        // 261107 终版 mask 双组：D 精细帧用宽带组（thr 60 保带连续——行段质心
        // 前提），细线组走 json 基准。SetParams 直调（ca60730 可用态实证）；
        // ⚠ 扫描中切模式有瞬态竞态——操作规程：切模式先停扫
        const int sepTube = h_.src_->cycles[static_cast<size_t>(j->idx)].tubeIdx;
        const bool sepFine = (sepTube == 3);
        if (h_.frontParamGroup_.exchange(sepFine ? 2 : 0) != (sepFine ? 2 : 0)) {
            const auto& sp = sepFine ? h_.sepFine_ : h_.sepBase_;
            h_.sepLaserL_->SetParams(sp);
            h_.sepLaserR_->SetParams(sp);
        }
        cudaStreamWaitEvent(cv::cuda::StreamAccessor::getStream(gS_),
                            evUpl_[static_cast<size_t>(slot)], 0);
        p.sepL = h_.sepLaserL_->Execute(h_.d_grayLanesL_[static_cast<size_t>(slot)], gS_);
        p.sepR = h_.sepLaserR_->Execute(h_.d_grayLanesR_[static_cast<size_t>(slot)], gS_);
        h_.setStepOk(p, "mask_separation", p.sepL.success && p.sepR.success);
        h_.timeEnd("mask_separation", p, j->record, false);
        if (!h_.stepOk(p, "mask_separation")) {
            gS_.waitForCompletion();
            h_.fail("mask_separation", p, p.sepL.message + " | " + p.sepR.message);
        }
    } catch (const std::exception& e) {
        h_.fail("mask_separation", p, e.what());
    }
}

// ============================================================================
// 【261115 临时口径·同上午验证口径】激光 CMTT 选档温度固定（不跟帧温）。
// 背景：新机 CMTT 未标定，config 回退 laser_calib 内嵌表（范围 ~22.x℃），
// 真机实测帧温 35~40℃ 出范围→算子钳边界档→uR 预测偏＝误匹配散点源。
// 上午全部对拍/修复验证均在固定名义温 22.5 下完成（沙盒 harness 同口径）。
// env JMW_FC_LMTEMP：数字（默认 22.5）＝固定选档温度；"follow"＝恢复按帧温
//（新机 CMTT 表部署后切回）。
// ============================================================================
static double fcLaserTableTemp_(double frameTempC, double nominalC) {
    static const char* e = getenv("JMW_FC_LMTEMP");
    if (e != nullptr && std::strcmp(e, "follow") == 0)
        return frameTempC > 0.0 ? frameTempC : nominalC;
    static const double fixedT = (e != nullptr && e[0] != '\0') ? atof(e) : 22.5;
    return fixedT;
}

void FiveChainExecutor::fcV3Front(FcJob* j, int tubeIdx, cv::cuda::Stream& ls) {
    j->tubeIdx = tubeIdx;   // 【V5 回迁 261115】记录本帧管号（V4 回退臂后段按管切温表用）
    auto& p = j->prod;
    auto& L = h_.laserOps_;
    if (!h_.stepOk(p, "epipolar_interp_dual")) return;
    // —— 【全GPU链2】1b 侧仅做 interp→环槽 D2D 搬运：匹配/重建/D2H 全在 ch2 的
    //    cS_ 流。同流 FIFO 保证"先拷贝后覆写"（源缓冲由下帧 interp 复用）；槽
    //    闸门（iRingDone_ ≥ idx-slots）防 ch2 未消费的槽被越代覆写。
    if (fullGpu_) {
        try {
            const int nl = p.interpL.interpCount;
            const int nr = p.interpR.interpCount;
            const bool ok = nl >= 0 && nr >= 0 && nl <= iRingCap_ && nr <= iRingCap_;
            if (ok) {
                waitCounterGe_(iRingDone_, j->idx - iRingSlots_);
                const int s = j->idx % iRingSlots_;
                cudaStream_t raw = cv::cuda::StreamAccessor::getStream(ls);
                cudaMemcpyAsync(iRingPtsL_[static_cast<size_t>(s)].ptr(),
                                p.interpL.d_interpPoints->ptr(),
                                sizeof(float) * 2ull * static_cast<unsigned>(nl),
                                cudaMemcpyDeviceToDevice, raw);
                cudaMemcpyAsync(iRingIdsL_[static_cast<size_t>(s)].ptr(),
                                p.interpL.d_interp_line_ids->ptr(),
                                sizeof(int) * static_cast<unsigned>(nl),
                                cudaMemcpyDeviceToDevice, raw);
                cudaMemcpyAsync(iRingPtsR_[static_cast<size_t>(s)].ptr(),
                                p.interpR.d_interpPoints->ptr(),
                                sizeof(float) * 2ull * static_cast<unsigned>(nr),
                                cudaMemcpyDeviceToDevice, raw);
                cudaMemcpyAsync(iRingIdsR_[static_cast<size_t>(s)].ptr(),
                                p.interpR.d_interp_line_ids->ptr(),
                                sizeof(int) * static_cast<unsigned>(nr),
                                cudaMemcpyDeviceToDevice, raw);
                // 跨流先后依赖：D2D 完成事件（ch2 的 cS_ 流消费前等待——异步拷贝
                // 入队≠完成，无此事件 ch2 可能读到半写数据＝匹配数漂移）
                cudaEventRecord(evIRing_[static_cast<size_t>(s)], raw);
            }
            j->front.success = ok;
            j->front.leftCount = nl;
            j->front.rightCount = nr;
            if (!ok) {
                j->front.message = "interp 计数越界: "
                                   + std::to_string(nl) + "/" + std::to_string(nr);
                h_.fail("laser_match_scan_v3", p, "interp→环槽失败: " + j->front.message);
            }
        } catch (const std::exception& e) {
            j->front.success = false;
            j->front.message = e.what();
            h_.fail("laser_match_scan_v3", p,
                    std::string("interp→环槽异常: ") + e.what());
        }
        return;
    }
    try {
        h_.timeBegin();
        int effTube = tubeIdx;
        if (!j->v3Deferred) {
            j->tvFlipUsed = tvPhase_.flip();
            effTube = (tvRetryOn_ && (tubeIdx == 0 || tubeIdx == 1))
                          ? (tubeIdx ^ j->tvFlipUsed) : tubeIdx;
            j->tubeIdx = effTube;
        } else {
            effTube = j->tubeIdx;
        }
        auto runSplitFront = [&](int tIdx, calib::LaserMatchSplitFrontV3& outFront) {
            int sgSlot = 0;
            auto* sg = splitGpuFor_(tIdx, sgSlot);
            sg->SetTempTable(h_.tableFor(tIdx));
            const int pg = Harness::v3ParamGroupOf(tIdx);
            if (splitParamGroup_[sgSlot] != pg) {
                sg->SetParams(h_.v3ParamsFor(tIdx));   // 261007 组变才换参（按实例独立记账）
                splitParamGroup_[sgSlot] = pg;
            }
            sg->SetCurrentTemperature(
                fcLaserTableTemp_(p.temperature, h_.cfg_.runtime.nominalTemperature));
            static const bool fgArmOn_ = [] {
                const char* ng = getenv("JMW_NOGRAPH");
                if (ng != nullptr && ng[0] == '1') return false;
                const char* e = getenv("JMW_V3FRONTGRAPH");
                return !(e != nullptr && e[0] == '0');
            }();
            bool graphDone = false;
            if (fgArmOn_) {
                auto& Lg = h_.laserOps_;
                if (Lg.interpL_ && Lg.interpR_) {
                    cv::cuda::GpuMat gPtsL = Lg.interpL_->GetCapacityPointsView();
                    cv::cuda::GpuMat gIdsL = Lg.interpL_->GetCapacityIdsView();
                    cv::cuda::GpuMat gPtsR = Lg.interpR_->GetCapacityPointsView();
                    cv::cuda::GpuMat gIdsR = Lg.interpR_->GetCapacityIdsView();
                    if (!gPtsL.empty() && !gIdsL.empty() && !gPtsR.empty() && !gIdsR.empty()) {
                        sg->ExecuteFrontGraph(
                            gPtsL, gIdsL, Lg.interpL_->GetOutputCountPtr(),
                            gPtsR, gIdsR, Lg.interpR_->GetOutputCountPtr(),
                            ls, outFront);
                        if (outFront.success && outFront.leftCount == -1) {
                            sg->FinishFront(p.interpL.interpCount,
                                            p.interpR.interpCount, ls, outFront);
                            graphDone = true;
                        }
                    }
                }
            }
            if (!graphDone)
                sg->Execute(*p.interpL.d_interpPoints, *p.interpL.d_interp_line_ids,
                            *p.interpR.d_interpPoints, *p.interpR.d_interp_line_ids,
                            ls, outFront);
        };
        if (j->v3Deferred) {
            // 【前段提前提交】完成段：紧缩＋主批 D2H＋拷出（精确 N＝interp 计数；
            // 提交段已在排水前发射——Step0-6 滴流藏进排水等待）
            int sgSlot = 0;
            auto* sg = splitGpuFor_(effTube, sgSlot);
            sg->FinishFront(p.interpL.interpCount, p.interpR.interpCount,
                            ls, j->front);
        } else {
            // 【261120·缺温表默认 22.5℃】无表帧跳过激光前段（front.success 缺省
            // false→ch2 后段随门跳过）；标志点链不受影响——部署 CMTT 恢复全链
            if (!h_.tableFor(effTube)) {
                j->front.message = "激光温表缺失——本帧激光段跳过（名义温 22.5℃）";
                h_.fail("laser_match_scan_v3", p, j->front.message);
                return;
            }
            runSplitFront(effTube, j->front);
        }
        // 261212 分体路径 T/V 相位自纠偏探查：仅 ch2 报告匹配塌陷时多算一次另一张表（~1ms）
        if (tvRetryOn_ && j->front.success && (effTube == 0 || effTube == 1)
            && tvProbeReq_.load(std::memory_order_acquire)
            && p.interpL.interpCount >= 500 && p.interpR.interpCount >= 500) {
            const int altTube = effTube ^ 1;
            if (h_.tableFor(altTube)) {
                j->altFront = std::make_unique<calib::LaserMatchSplitFrontV3>();
                runSplitFront(altTube, *j->altFront);
            }
        }
        h_.setStepOk(p, "laser_match_scan_v3", j->front.success);
        h_.timeEnd("laser_match_scan_v3", p, j->record, false);
        if (!j->front.success)
            h_.fail("laser_match_scan_v3", p, "前段失败: " + j->front.message);
    } catch (const std::exception& e) {
        h_.fail("laser_match_scan_v3", p, e.what());
    }
}

// 【批1·E3】容量提交核心（相位无关）——V3DEFER（排水前）与 V3POSTDEF（排水后
// 立刻）共用：容量视图＋设备输出计数尾闸，成功置 j->v3Deferred（fcV3Front 走
// FinishFront 收尾）。失败返回 false＝调用方回退旧路径（幂等重做）。
bool FiveChainExecutor::submitV3FrontCapacity_(FcJob* j, int tubeIdx,
                                               cv::cuda::Stream& ls) {
    auto& L = h_.laserOps_;
    if (fullGpu_) return false;   // 全GPU臂：不产 front——回退路径即环槽搬运
    if (!L.interpL_ || !L.interpR_) return false;
    cv::cuda::GpuMat ptsL = L.interpL_->GetCapacityPointsView();
    cv::cuda::GpuMat idsL = L.interpL_->GetCapacityIdsView();
    cv::cuda::GpuMat ptsR = L.interpR_->GetCapacityPointsView();
    cv::cuda::GpuMat idsR = L.interpR_->GetCapacityIdsView();
    if (ptsL.empty() || ptsR.empty() || idsL.empty() || idsR.empty()) return false;
    const int flipUsed = tvPhase_.flip();
    const int effTube = (tvRetryOn_ && (tubeIdx == 0 || tubeIdx == 1))
                            ? (tubeIdx ^ flipUsed) : tubeIdx;
    if (!h_.tableFor(effTube))
        return false;   // 【261120】缺温表：回退旧路径（fcV3Front 顶部跳段）
    int sgSlot = 0;
    auto* sg = splitGpuFor_(effTube, sgSlot);
    sg->SetTempTable(h_.tableFor(effTube));
    const int pg = Harness::v3ParamGroupOf(effTube);
    if (splitParamGroup_[sgSlot] != pg) {
        sg->SetParams(h_.v3ParamsFor(effTube));   // 261007 组变才换参
        splitParamGroup_[sgSlot] = pg;
    }
    // 261109 按帧温选档（回退名义温——sim/回放帧温 0）
    // 【261115】临时固定 22.5（同上午口径）——见 fcLaserTableTemp_ 注释
    sg->SetCurrentTemperature(
        fcLaserTableTemp_(j->prod.temperature, h_.cfg_.runtime.nominalTemperature));
    sg->ExecuteDeferred(ptsL, idsL, L.interpL_->GetOutputCountPtr(),
                        ptsR, idsR, L.interpR_->GetOutputCountPtr(),
                        ls, j->front);
    if (!j->front.success) return false;   // 提交失败——回退旧路径（幂等重做）
    j->tvFlipUsed = flipUsed;
    j->tubeIdx = effTube;
    j->v3Deferred = true;
    return true;
}

// 【前段提前提交】v3 提交段（排水前）：容量视图＋设备输出计数尾闸。失败/关闭/
// legacy 臂一律返回 false——执行器走排水后整段旧路径（行为与旧版逐字一致）
bool FiveChainExecutor::submitV3FrontDeferred_(FcJob* j, int tubeIdx,
                                               cv::cuda::Stream& ls) {
    // ⚠️【2026-10-23 实测证伪·默认关】JMW_V3DEFER=1 才启用（实验臂）。两对 ABBA
    // 实测开启稳定慢 8-12 FPS（126.7/139.9 vs 139.0/148.3）：排水等待在 1b 关键
    // 路径上，把 v3 内核执行塞进排水＝串行化延迟流水线交接；而旧路径的「放行
    // 空隙」部分被并发 1a 内核吸收（§十一 的 89% 空闲≠100% 纯浪费）——H2 假设
    // 在流水线层面不成立。正确性已证（开vs关 399 帧 0 diffs）；代码保留作
    // Linux/TCC 环境（无 WDDM 放行税）复测臂。详见第三轮记录 §十二。
    static const bool on_ = [] {
        const char* e = getenv("JMW_V3DEFER");
        return e != nullptr && e[0] == '1';
    }();
    static const bool legacyArm_ = getenv("JMW_K2A_LEGACY") != nullptr
                                   || getenv("JMW_K2_LEGACY") != nullptr;
    if (!on_ || legacyArm_ || fullGpu_) return false;
    return submitV3FrontCapacity_(j, tubeIdx, ls);
}

// ============================================================================
// 【probe v2】命中帧宿主快照——产出线程 D2H 入队（快照制）
//
// v1 方案（融合线程 E 段直读 GPU 视图）被质量审查否决：
//  - 错帧：undistort/interp/steger/分离掩膜等 GPU 产物是算子持久缓冲的 ROI
//    视图，契约「帧内消费、有效期至下一次 Execute」（undistort_points_cuda_
//    impl.cu:289-292 / epipolar_interp_dual_cuda_impl.cu:1144-1146 /
//    steger_fast_impl.cu:1901-1904 / laser_markingpoint_mask_separation_cuda_
//    impl.cu:1006-1009）——maxInflight=56 下融合线程滞后，E 段读到的是后续
//    帧数据＝错误证据。
//  - 捕获窗禁令：1b 大图 Global 模式捕获窗内任何线程 cudaMalloc/
//    cudaStreamCreate 非法（harness.h 灰环预分配段自写禁令）。
// v2：产出线程在「该帧数据尚未被后续帧覆写」的时机把 D2H 入队进生产流本身
//（同流 FIFO 保证：先产→后拷→再被下一帧覆写），宿主落地由**既有**排水链条
// 覆盖，零新增同步。运行期零 CUDA 分配：只 cudaMemcpy2DAsync 到宿主
// Mat/vector（命中帧仅此一次宿主分配），无 cudaMalloc/建流/GpuMat 扩容——
// 捕获窗（ThreadLocal 大图/sep 内部 Global 图）零不安全 API。
// 【S-3】宿主缓冲必须保持 pageable——D2H pageable 同步契约是安全依据之一
//（cudaMemcpy2DAsync 对 pageable 宿主端实际同步落地，无在飞宿主写）；若未来
// 改 pinned 须改为同步拷贝或补执行错误检查。
// ============================================================================
void FiveChainExecutor::probeSnapEnsure_(FcJob* j) {
    // 非命中帧：一次 set 查找即返回（零 GPU 操作零分配；probe 关＝一次判空）。
    // 帧首调用（墓碑检查后）——sep 失败帧也要有槽：宿主段（标志点链/CCL/位姿）
    // 照旧落盘，GPU 段缺段 WARN
    if (probe_ == nullptr || j->probeSnap != nullptr) return;
    if (!probe_->hit(j->idx)) return;
    try {
        j->probeSnap = std::make_unique<jmw::probe::ProbeSnapshot>();
    } catch (const std::exception& e) {
        j->probeSnap.reset();
        JMW_LOG_WARN("07-FiveChain", "[fc:probe] idx={} 快照分配失败: {}",
                     j->idx, e.what());
    }
}

void FiveChainExecutor::probeEnqueue1a_(FcJob* j) {
    if (j->probeSnap == nullptr) return;   // 非命中帧零开销（一次判空，无集合查找）
    if (!j->sepDone) return;   // sep 失败帧：无掩膜可拷（宿主段照旧，E 段缺段 WARN）
    auto& p = j->prod;
    cudaStream_t cs = cv::cuda::StreamAccessor::getStream(gS_);
    jmw::probe::ProbeSnapshot& s = *j->probeSnap;
    auto dlMask = [&](cv::Mat& dst, const std::shared_ptr<cv::cuda::GpuMat>& m,
                      const char* what) {
        if (!m || m->empty()) return;
        dst.create(m->rows, m->cols, m->type());
        if (cudaMemcpy2DAsync(dst.ptr(), dst.step, m->ptr(), m->step,
                              m->cols * m->elemSize(), m->rows,
                              cudaMemcpyDeviceToHost, cs) != cudaSuccess) {
            cudaGetLastError();   // 清残留（recordBusySpan_ 同款——防毒害后续消费者）
            dst.release();
            JMW_LOG_WARN("07-FiveChain",
                         "[fc:probe] idx={} 快照下载 {} 失败——该段弃件（宁缺勿错）",
                         j->idx, what);
        }
    };
    // 三对掩膜：d_laserMask＝lmask 环槽视图（split 路已 D2D 入槽——本调用点
    // 在入队流序之后）；marking/binary＝sep 内部缓冲视图（下一覆写者＝本流
    // 下一帧 sep——同流 FIFO 天然防护）
    dlMask(s.laserMaskL, p.sepL.d_laserMask, "laserMaskL");
    dlMask(s.laserMaskR, p.sepR.d_laserMask, "laserMaskR");
    dlMask(s.markingMaskL, p.sepL.d_markingPointMask, "markingMaskL");
    dlMask(s.markingMaskR, p.sepR.d_markingPointMask, "markingMaskR");
    dlMask(s.binaryL, p.sepL.d_step1_binary, "binaryL");
    dlMask(s.binaryR, p.sepR.d_step1_binary, "binaryR");
}

void FiveChainExecutor::probeEnqueue1b_(FcJob* j, cv::cuda::Stream& ls) {
    if (j->probeSnap == nullptr) return;   // 非命中帧零开销（一次判空，无集合查找）
    auto& p = j->prod;
    // 流由调用点传入：必须与本帧前段提交（submitLaserFront）同流——chain1Loop
    // 回退路径（splitChain1=0 kill-switch）前段提交与排水均在 gS_（异流 D2H 与
    // 生产内核无次序保证＝错帧，且宿主落地不在排水覆盖内）；chain1bLoop 传 gS2_
    cudaStream_t cs = cv::cuda::StreamAccessor::getStream(ls);
    jmw::probe::ProbeSnapshot& s = *j->probeSnap;
    auto dlPts = [&](std::vector<cv::Point2f>& dst,
                     const std::shared_ptr<cv::cuda::GpuMat>& m, const char* what) {
        if (!m || m->empty()) return;
        dst.resize(static_cast<size_t>(m->cols));   // 容量宽下载（延迟算子精确计数
                                                    // 排水后才知）——dump 按计数截断
        if (cudaMemcpy2DAsync(dst.data(), sizeof(cv::Point2f) * m->cols, m->ptr(),
                              m->step, sizeof(cv::Point2f) * m->cols, m->rows,
                              cudaMemcpyDeviceToHost, cs) != cudaSuccess) {
            cudaGetLastError();
            dst.clear();
            JMW_LOG_WARN("07-FiveChain",
                         "[fc:probe] idx={} 快照下载 {} 失败——该段弃件（宁缺勿错）",
                         j->idx, what);
        }
    };
    // 视图＝本帧 submitLaserFront 刚填的容量壳（下一覆写者＝本流下一帧提交段
    // ——同线程同流 FIFO 天然防护）；success 守卫防「早退帧下载到上一帧残数据」
    // 【I-1】interp 不在此列：延迟臂（含默认 1B 大图臂）提交期 d_interpPoints
    // 是空壳、精确 N 视图要到排水后 finishLaserFront（FinishInterp）才建——
    // 提交相位永远拷不到（原两行 dlPts 恒空转已删），改 probeDownloadInterp_
    if (p.stegerL.success) dlPts(s.stegerL, p.stegerL.d_centerPoints, "stegerL");
    if (p.stegerR.success) dlPts(s.stegerR, p.stegerR.d_centerPoints, "stegerR");
    if (p.undistCudaL.success)
        dlPts(s.undistL, p.undistCudaL.d_rectifiedPoints, "undistL");
    if (p.undistCudaR.success)
        dlPts(s.undistR, p.undistCudaR.d_rectifiedPoints, "undistR");
}

// ============================================================================
// 【I-1】命中帧 interp 专用同步下载——finishLaserFront 之后调用（两个排水
// 路径各一处：chain1bLoop 分体臂 / chain1Loop 回退臂）。
//
// 为什么不能在提交相位（probeEnqueue1b_）下载：interp 延迟臂（含默认 1B
// 大图臂）提交期只给空壳——ExecuteDeferred/MakeBigShell 置 success=true、
// interpCount=-1、d_interpPoints 空 GpuMat（epipolar_interp_dual_cuda_impl.cu
// :812-814 / epipolar_interp_dual_cuda.cpp:150-156）；精确 N 视图要到排水后
// FinishInterp（h_.finishLaserFront 内 → finishScanResult 建 d_scan_cpts_ 的
// ROI 视图）才存在——提交相位下载恒空＝L3-interp 产物永不产出。
//
// 此处安全性：finishLaserFront 之后、本线程下一帧 submitLaserFront 之前是
// 同线程串行窗——算子持久缓冲内容必为本帧（下一覆写者＝本线程下一帧提交段，
// 无并发写者）；同步 cudaMemcpy2D（pageable 宿主缓冲＝同步契约，见 probeSnap
// v2 头注【S-3】）返回即落地。精确计数 interpCount 由 FinishInterp 填真值，
// 按精确 N 拷（容量宽下载的前提已消失）；失败 WARN＋弃段（宁缺勿错）。
// legacy 臂（kind=2）interp 视图提交期即精确——同样被本调用覆盖（视图有效期
// 至下一次 Execute，同线程窗内）。左右独立（一侧失败/缺视图不牵连另一侧）。
// ============================================================================
void FiveChainExecutor::probeDownloadInterp_(FcJob* j) {
    if (j->probeSnap == nullptr) return;   // 非命中帧零开销（一次判空）
    auto& p = j->prod;
    jmw::probe::ProbeSnapshot& s = *j->probeSnap;
    auto dlInterp = [&j](std::vector<cv::Point2f>& dst,
                         const calib::EpipolarInterpResult& r, const char* what) {
        // 视图守卫：FinishInterp 未跑（success 假）/未提交（空 ptr）/0 点帧
        //（empty 视图或 count=0）一律跳过——E 段 dump 侧按缺段 WARN
        if (!r.success || r.interpCount <= 0 || !r.d_interpPoints
            || r.d_interpPoints->empty())
            return;
        const int n = std::min(r.interpCount, r.d_interpPoints->cols);
        dst.resize(static_cast<size_t>(n));
        if (cudaMemcpy2D(dst.data(), sizeof(cv::Point2f) * n,
                         r.d_interpPoints->ptr(), r.d_interpPoints->step,
                         sizeof(cv::Point2f) * n, 1,
                         cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError();   // 清残留（防毒害后续消费者——dlMask 同款）
            dst.clear();
            JMW_LOG_WARN("07-FiveChain",
                         "[fc:probe] idx={} 快照下载 {} 失败——该段弃件（宁缺勿错）",
                         j->idx, what);
        }
    };
    dlInterp(s.interpL, p.interpL, "interpL");
    dlInterp(s.interpR, p.interpR, "interpR");
}

// ============================================================================
// CUDA链1 单线程（splitChain1=0 回退路径）：分离→RLE 环槽发射→steger→undist→
// interp→v3前段→槽释放→RLE 拷出→推 A/D
// ============================================================================
void FiveChainExecutor::chain1Loop() {
    jmw::census::setStage("ch1");
    const bool pin1a = h_.cfg_.fivechain.pinRoles.find("1a") != std::string::npos;
    if (pin1a && h_.cfg_.fivechain.priorityBoost) fcPinThread(0, "fc:1");
    void* v = nullptr;
    while (chGpu_.pop(v)) {
        FcJob* j = static_cast<FcJob*>(v);
        const long long t0 = steadyNs();
        if (j->readFail) {   // 墓碑：跳过全部 GPU 段（下游按步失败护栏短路）
            aQs_[static_cast<size_t>(j->idx % mkLanes_)]->push(j);
            chD_.push(j);
            continue;
        }
        // 【probe v2】命中判定＋快照槽分配（帧首唯一 set 查找点）
        probeSnapEnsure_(j);
        const int tubeIdx = h_.src_->cycles[static_cast<size_t>(j->idx)].tubeIdx;
        if (busyProbe_ && metricsOn_ && recs_)
            cudaEventRecord(evBusy1aA_[static_cast<size_t>(j->idx) % static_cast<size_t>(busyRing_ + 1)],
                            cv::cuda::StreamAccessor::getStream(gS_));
        fcSeparation(j);   // gS_：等 evUpl（上传执行序）→ 分离
        const bool sepOk = h_.stepOk(j->prod, "mask_separation");
        j->sepDone = sepOk;
        const bool hasMarkMask = sepOk && j->prod.sepL.d_markingPointMask
                                 && j->prod.sepR.d_markingPointMask;
        // 261103 逐帧诊断（前 5 帧）：分离产出体检——分离成败＋掩膜非空
        if (j->idx < 5) {
            JMW_LOG_WARN("07-FiveChain",
                "[fc:sepdiag] idx={} sepOk={} hasMask={} laserMask={} markMask={}",
                j->idx, (int)sepOk, (int)hasMarkMask,
                j->prod.sepL.d_laserMask ? "非空" : "空",
                j->prod.sepL.d_markingPointMask ? "非空" : "空");
        }
        const int rs = j->idx % rleSlots_;
        if (hasMarkMask) {
            // RLE 环槽发射（标记掩膜 sep 内部缓冲——同流 FIFO 防下帧覆写）
            waitCounterGe_(rleCopied_, j->idx - rleSlots_);
            gpuMaskRleBothWindowed(*j->prod.sepL.d_markingPointMask,
                                   *j->prod.sepR.d_markingPointMask,
                                   dRleRingL_[static_cast<size_t>(rs)],
                                   dRleRingR_[static_cast<size_t>(rs)], rleCap_, rleWin_,
                                   rleCntRing_ + 2 * static_cast<size_t>(rs),
                                   rleRunsRing_ + 6 * static_cast<size_t>(rleCap_) * static_cast<size_t>(rs),
                                   gS_);
            // 【probe v2】1a 段快照 D2H 入队（gS_）——紧邻 evGate_ 记录之前：
            // 早退帧兜底 cudaEventSynchronize(evGate_) 与正常帧唯一排水点双覆盖；
            // 无标记掩膜帧（理论不可达）不入队＝缺段 WARN（宁缺勿错）
            probeEnqueue1a_(j);
            // 【N-2】evRleRing_ 并入 evGate_（本臂单线程单流，与 1a/1b 线程组互斥
            // ——evGate_ 无他人记录；记录位点与旧 per-slot 事件逐字同位，消费者
            //（早退兜底/尾拷）全在本线程后序，无跨代覆写）
            cudaEventRecord(evGate_, cv::cuda::StreamAccessor::getStream(gS_));
        }
        if (busyProbe_ && metricsOn_ && recs_)
            cudaEventRecord(evBusy1aB_[static_cast<size_t>(j->idx) % static_cast<size_t>(busyRing_ + 1)],
                            cv::cuda::StreamAccessor::getStream(gS_));
        recordBusySpan_(j->idx, true);
        // ══ 【E4/E5】提交段（零宿主同步）＋槽释放＋唯一排水＋完成段 ══
        int frontKind = 0;
        if (j->sepDone)
            frontKind = h_.submitLaserFront(h_.laserOps_, j->prod, j->record,
                                            tubeIdx, j->idx % graySlots_, gS_);
        // 【前段提前提交】v3 提交段随提交相位（排水前）——容量视图＋计数尾闸
        //（判据用 interp 结果字段：延迟分支提交段不落 stepOk——那是完成段的事）
        if (frontKind == 1 && j->prod.interpL.success && j->prod.interpR.success)
            submitV3FrontDeferred_(j, tubeIdx, gS_);
        // 【probe v2】1b 段快照 D2H 入队（gS_，同流——本回退路径前段提交与排水
        // 均在 gS_，D2H 必须同流入队防错帧/逃出排水）——排水（waitForCompletion）
        // 之前入队＝宿主落地由既有排水覆盖；frontKind==0 未提交任何内核，视图
        // 是上帧残数据——跳过（宁缺勿错）
        if (frontKind != 0) probeEnqueue1b_(j, gS_);
        // 灰度环槽释放（d_gray 最后读者＝flat/steger；提交序＋执行序双保险）
        cudaEventRecord(evSlot_[static_cast<size_t>(j->idx % graySlots_)],
                        cv::cuda::StreamAccessor::getStream(gS_));
        {
            std::lock_guard<std::mutex> lk(fedMtx_);
            fedIdx_ = j->idx;
        }
        fedCv_.notify_all();

        if (frontKind != 0) {
            gS_.waitForCompletion();   // 唯一排水点（同流单线程——含 RLE D2H）
            j->prod.gpuDrained = true;
            h_.finishLaserFront(h_.laserOps_, j->prod, j->record, frontKind);
            // 【I-1】interp 快照同步下载：FinishInterp 刚建好精确 N 视图——此处
            // 到本线程下一帧提交是串行窗，算子缓冲必为本帧内容
            probeDownloadInterp_(j);
            if (h_.stepOk(j->prod, "steger_fast")
                && h_.stepOk(j->prod, "undistort_cuda")
                && h_.stepOk(j->prod, "epipolar_interp_dual"))
                fcV3Front(j, tubeIdx, gS_);
        }

        // RLE runs 拷出【E3】：正常路径 gpuDrained（flat 排水含 evGate 传递→RLE D2H
        // 必已落地）免同步；早退失败帧（flat 前返回，未排水）保留事件同步兜底
        //（【N-2】改等 evGate_——本臂 record 位点与旧 evRleRing_ 同位，语义等价）
        if (hasMarkMask) {
            if (!j->prod.gpuDrained)
                cudaEventSynchronize(evGate_);
            const int* cnt = rleCntRing_ + 2 * static_cast<size_t>(rs);
            const int* runs = rleRunsRing_
                + 6 * static_cast<size_t>(rleCap_) * static_cast<size_t>(rs);
            const int nL = cnt[0], nR = cnt[1];
            if (nL > rleCap_ || nR > rleCap_) {
                j->rleOverflow = true;   // A 墓碑（ccl 记失败、配准走 skip）
            } else {
                j->rleNL = nL;
                j->rleNR = nR;
                // 【E7】超窗罕见帧：私有流补拷 [rleWin_, n) 段（同步返回＝store 前完成）
                if (nL > rleWin_ || nR > rleWin_) {
                    ++rleTailCnt_;
                    gpuRleTailCopy(dRleRingL_[static_cast<size_t>(rs)],
                                   dRleRingR_[static_cast<size_t>(rs)],
                                   rleCap_, rleWin_, nL, nR,
                                   const_cast<int*>(runs),
                                   evGate_);
                }
                // 【E7】行程数分布统计（fc_summary 落档；供窗口调参）
                rleNSum_ += nL + nR;
                ++rleNCnt_;
                if (nL + nR > rleNMax_) rleNMax_ = nL + nR;
                rleNAll_.push_back(nL + nR);
                j->rleL.assign(runs, runs + 3 * static_cast<size_t>(nL));
                j->rleR.assign(runs + 3 * static_cast<size_t>(rleCap_),
                               runs + 3 * static_cast<size_t>(rleCap_)
                                   + 3 * static_cast<size_t>(nR));
            }
            rleCopied_.store(j->idx);
            notifyGate_();
        }
        const long long tPush0 = steadyNs();
        j->stUs[2] = (tPush0 - t0) / 1000;
        aQs_[static_cast<size_t>(j->idx % mkLanes_)]->push(j);
        chD_.push(j);
        if (metricsOn_ && recs_) {
            recs_[static_cast<size_t>(j->idx)].v[kFcWall1a]
                .store((steadyNs() - t0) / 1000, std::memory_order_relaxed);   // us
            recs_[static_cast<size_t>(j->idx)].v[kFcPush1a]
                .store((steadyNs() - tPush0) / 1000, std::memory_order_relaxed);   // us
        }
    }
    for (auto& q : aQs_) q->close();
    chD_.close();
}

// ============================================================================
// 【P4.5】CUDA链1 二分 1a（流 gS_）：分离 → 激光掩膜 D2D 入环槽 → RLE 内核发射
// → evGate_ 记录（【N-2】evRle 已并入）→ ch1ab 交接（宿主等待全部 cv 阻塞——调优②）
// ============================================================================
// ============================================================================
// 【批C·RLE 入图】槽图发射口（图/逐发统一；回退链核心）＋全毁重建
// ============================================================================
void FiveChainExecutor::rleGraphInvalidateAll_() {
    gS_.waitForCompletion();   // K4：在飞图销毁前排空
    for (size_t i = 0; i < rleGraph_.size(); ++i) {
        if (rleGraphExec_[i]) { cudaGraphExecDestroy(rleGraphExec_[i]); rleGraphExec_[i] = nullptr; }
        if (rleGraph_[i]) { cudaGraphDestroy(rleGraph_[i]); rleGraph_[i] = nullptr; }
        rleGraphSigValid_[i] = false;
    }
}

void FiveChainExecutor::fcEmitRleSlot_(FcJob* j, int rs) {
    auto& maskL = *j->prod.sepL.d_markingPointMask;
    auto& maskR = *j->prod.sepR.d_markingPointMask;
    cudaStream_t cs = cv::cuda::StreamAccessor::getStream(gS_);
    // done 标签：gateFed_ store 在 ch1ab_.push 之前（E2 happens-before——1b 的
    // waitCounterGe_ 恒即时满足的根据）
    auto done = [this, j] { gateFed_.store(j->idx); notifyGate_(); };
    // 【退守变体定案】事件留图外：图发射后按槽常规 record（与 1B/B4/sep 图同
    // 模式——K1 探针＋并发脆弱性实证见 gpu_accum.h 头注释）
    // 【N-2】evRleRing_ 退役：稳态消费者为零（正常帧 RLE 落地由 1b 排水经
    // evGate_ 传递覆盖），只记 evGate_（同位点单事件——早退兜底/尾拷改等它）
    // ⚠【N-2 红线（审查H）】gateFed_.store 必须后置于 cudaEventRecord(evGate_)——
    // 早退兜底/尾拷"等最近记录"语义的 happens-before 前提；任何把 store 挪到
    // record 之前、或给 1b 增加滞后事件消费者的重构都会静默破坏（ctest 不设防）
    auto recordEvents = [this, cs] {
        cudaEventRecord(evGate_, cs);
    };

    if (rleGraphArm_ && !rleGraphDisabled_ && ++rleGraphWarm_ >= 2) {
        RleGraphSig cur{};
        cur.mL = maskL.ptr<uint8_t>();
        cur.mR = maskR.ptr<uint8_t>();
        cur.rows = maskL.rows;
        cur.cols = maskL.cols;
        cur.stepL = static_cast<long long>(maskL.step);
        cur.stepR = static_cast<long long>(maskR.step);
        cur.cnt = rleCntRing_ + 2 * static_cast<size_t>(rs);
        cur.runs = rleRunsRing_ + 6 * static_cast<size_t>(rleCap_) * static_cast<size_t>(rs);
        cur.runBL = dRleRingL_[static_cast<size_t>(rs)].ptr<int>();
        cur.runBR = dRleRingR_[static_cast<size_t>(rs)].ptr<int>();
        // 签名失配＝全毁重建（一槽失配＝槽槽失配——mask 是两眼全局属性；
        // H 变更触发——同时防 gpu_accum 暂存 realloc 后旧图持悬垂指针）
        if (rleGraphSigValid_[static_cast<size_t>(rs)]
            && std::memcmp(&cur, &rleGraphSig_[static_cast<size_t>(rs)], sizeof(cur)) != 0)
            rleGraphInvalidateAll_();
        if (rleGraphExec_[static_cast<size_t>(rs)] && rleGraphSigValid_[static_cast<size_t>(rs)]) {
            if (cudaGraphLaunch(rleGraphExec_[static_cast<size_t>(rs)], cs) == cudaSuccess) {
                recordEvents();
                done();
                return;
            }
            // 稳态发射失败：清账＋全毁＋永久回退（罕见——诊断落 stderr）
            fprintf(stderr, "[fc:rle] steady graphLaunch fail idx=%d: %s\n",
                    j->idx, cudaGetErrorString(cudaGetLastError()));
            rleGraphInvalidateAll_();
            rleGraphDisabled_ = true;
        } else {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t ge = nullptr;
            if (gpuRleBuildSlotGraph(maskL, maskR,
                                     dRleRingL_[static_cast<size_t>(rs)],
                                     dRleRingR_[static_cast<size_t>(rs)],
                                     rleCap_, rleWin_,
                                     const_cast<int*>(cur.cnt), const_cast<int*>(cur.runs),
                                     gS_, &g, &ge)
                && cudaGraphLaunch(ge, cs) == cudaSuccess) {
                rleGraph_[static_cast<size_t>(rs)] = g;
                rleGraphExec_[static_cast<size_t>(rs)] = ge;
                rleGraphSig_[static_cast<size_t>(rs)] = cur;
                rleGraphSigValid_[static_cast<size_t>(rs)] = true;
                recordEvents();
                done();
                return;   // 捕获不执行当帧——launch 即补真跑
            }
            // 构建或首射失败：清残件（流内零残留由构建器保证）＋计数回退
            if (ge) cudaGraphExecDestroy(ge);
            if (g) cudaGraphDestroy(g);
            (void)cudaGetLastError();
            if (++rleGraphAttempts_ > 8) rleGraphDisabled_ = true;
        }
    }
    // 逐发兜底（与原 :877-884 逐字同构；evGate record 随 helper 化收拢至此——
    // 【N-2】evRleRing_ 记录已删）
    gpuMaskRleBothWindowed(*j->prod.sepL.d_markingPointMask,
                           *j->prod.sepR.d_markingPointMask,
                           dRleRingL_[static_cast<size_t>(rs)],
                           dRleRingR_[static_cast<size_t>(rs)], rleCap_, rleWin_,
                           rleCntRing_ + 2 * static_cast<size_t>(rs),
                           rleRunsRing_ + 6 * static_cast<size_t>(rleCap_) * static_cast<size_t>(rs),
                           gS_);
    cudaEventRecord(evGate_, cs);
    done();
}

void FiveChainExecutor::sepBigInvalidateAll_() {
    for (int i = 0; i < 8; ++i) {
        if (sepBigExec_[static_cast<size_t>(i)]) {
            cudaGraphExecDestroy(sepBigExec_[static_cast<size_t>(i)]);
            sepBigExec_[static_cast<size_t>(i)] = nullptr;
        }
        if (sepBig_[static_cast<size_t>(i)]) {
            cudaGraphDestroy(sepBig_[static_cast<size_t>(i)]);
            sepBig_[static_cast<size_t>(i)] = nullptr;
        }
        sepBigSigValid_[static_cast<size_t>(i)] = false;
    }
}

// ============================================================================
// 【N-6】1a 三合一大图统一口：sep L/R＋lmask D2D＋RLE per-slot 单图
// （发射体与 legacy 逐段路径同源同序——sep EmitPipelineBody=separateDev 图体/
// lmask copyTo/gpuMaskRleBothWindowed；K1 捕获窗零事件——evGate_ record 图外；
// 暖机 2 帧 legacy 摊平 sep 内部缓冲/形态学暂存后再首捕——C9 同款）
// ============================================================================
bool FiveChainExecutor::trySubmit1aBig_(FcJob* j) {
    auto& p = j->prod;
    const int slot = j->idx % graySlots_;
    const int ls = j->idx % lmaskSlots_;
    const int rs = j->idx % rleSlots_;
    cudaStream_t cs = cv::cuda::StreamAccessor::getStream(gS_);
    auto& sepL = h_.sepLaserL_;
    auto& sepR = h_.sepLaserR_;
    auto& gL = h_.d_grayLanesL_[static_cast<size_t>(slot)];
    auto& gR = h_.d_grayLanesR_[static_cast<size_t>(slot)];

    // —— waits（灰环上传执行序＋lmask 上代读者释放＋RLE 环拷出水位——与 legacy
    //    逐段路径逐字同序）——
    cudaStreamWaitEvent(cs, evUpl_[static_cast<size_t>(slot)], 0);
    waitCounterGe_(lmaskFed_, j->idx - lmaskSlots_);
    if (j->idx - lmaskSlots_ >= firstIdx_)
        cudaStreamWaitEvent(cs, evSlot_[static_cast<size_t>(ls)], 0);
    waitCounterGe_(rleCopied_, j->idx - rleSlots_);

    // —— 签名（sep epoch＋维度＋灰环/lmask/RLE 环指针族；一槽失配＝槽槽失配）——
    SepBigSig cur{};
    cur.epSepL = sepL->GetParamsEpoch();
    cur.epSepR = sepR->GetParamsEpoch();
    cur.rows = gL.rows;
    cur.cols = gL.cols;
    cur.grayL = gL.ptr();
    cur.grayR = gR.ptr();
    cur.inBufL = sepL->InputBufferPtr();
    cur.inBufR = sepR->InputBufferPtr();
    // 261220：暖机只建出 0/1 号 lmask 环槽，第 3 帧进大图路径时本槽可能尚未创建（全槽预建在
    // 下方捕获之前、晚于取签名）。空 GpuMat 的 ptr() 本就返回空指针——这里显式判空，取值与
    // Release 逐位相同（签名含空指针→该槽二轮使用时指针变化→一次全量重捕，既有行为）；
    // 仅消掉 Debug 版 OpenCV 头里 GpuMat::ptr 的 CV_DbgAssert（Debug 构建第 3 帧必崩）。
    {
        auto& mL = lmaskRingL_[static_cast<size_t>(ls)];
        auto& mR = lmaskRingR_[static_cast<size_t>(ls)];
        cur.lmaskL = mL.empty() ? nullptr : mL.ptr();
        cur.lmaskR = mR.empty() ? nullptr : mR.ptr();
    }
    cur.laserL = sepL->LaserMaskPtr();
    cur.laserR = sepR->LaserMaskPtr();
    cur.markL = sepL->MarkingMaskPtr();
    cur.markR = sepR->MarkingMaskPtr();
    cur.cnt = rleCntRing_ + 2 * static_cast<size_t>(rs);
    cur.runs = rleRunsRing_ + 6 * static_cast<size_t>(rleCap_) * static_cast<size_t>(rs);
    cur.runBL = dRleRingL_[static_cast<size_t>(rs)].ptr<int>();
    cur.runBR = dRleRingR_[static_cast<size_t>(rs)].ptr<int>();
    cur.rleCap = rleCap_;
    cur.rleWin = rleWin_;
    if (cur.rows <= 0 || cur.grayL == nullptr) return false;
    if (sepBigSigValid_[static_cast<size_t>(rs)]
        && std::memcmp(&cur, &sepBigSig_[static_cast<size_t>(rs)], sizeof(cur)) != 0)
        sepBigInvalidateAll_();

    auto recordGateAndDone = [this, cs, &j] {
        // ⚠【N-2 红线】evGate_ record 先于 gateFed_.store（1b 早退兜底/尾拷
        // 「等最近记录」happens-before 前提——与 fcEmitRleSlot_ 同构）
        cudaEventRecord(evGate_, cs);
        gateFed_.store(j->idx);
        notifyGate_();
    };
    auto fillProducts = [this, &p, &sepL, &sepR, ls]() {
        p.sepL = sepL->MakeShell();
        p.sepR = sepR->MakeShell();
        // lmask 环视图交 1b（非持有——生命周期＝环槽闸门，与 legacy 同构）
        p.sepL.d_laserMask =
            std::shared_ptr<cv::cuda::GpuMat>(&lmaskRingL_[static_cast<size_t>(ls)],
                                             [](cv::cuda::GpuMat*) {});
        p.sepR.d_laserMask =
            std::shared_ptr<cv::cuda::GpuMat>(&lmaskRingR_[static_cast<size_t>(ls)],
                                             [](cv::cuda::GpuMat*) {});
    };

    // —— 稳态：签名相符→单发 ——
    if (sepBigExec_[static_cast<size_t>(rs)] && sepBigSigValid_[static_cast<size_t>(rs)]) {
        if (cudaGraphLaunch(sepBigExec_[static_cast<size_t>(rs)], cs) == cudaSuccess) {
            fillProducts();
            // 【261103 缺件根因】sepDone 必须先置位再入队：probeEnqueue1a_ 的
            // 「!sepDone 早退」守卫（防 sep 失败帧无掩膜可拷）会把大图路径整链
            // 帧静默挡掉——此前置位在 chain1aLoop 的 bigDone 分支（返回后才执行）
            // ＝暖机后稳态帧掩膜快照全缺的真因。图发射成功即 sep 产出已提交，
            // 此处置位语义成立（调用侧 store 幂等保留）
            j->sepDone = true;
            // 【probe v2】1a 段快照 D2H 入队（gS_，图发射之后＝流序读到本帧图产物；
            // evGate_ 记录之前＝1b 排水经事件传递保证宿主落地）
            probeEnqueue1a_(j);
            recordGateAndDone();
            h_.setStepOk(p, "mask_separation", true);
            return true;
        }
        fprintf(stderr, "[fc:1abig] steady graphLaunch fail idx=%d: %s\n",
                j->idx, cudaGetErrorString(cudaGetLastError()));
        sepBigInvalidateAll_();
        sepBigDisabled_ = true;
        return false;
    }

    // —— 捕获（暖机 2 帧 legacy 由调用侧守卫；捕获前排空本流铁规）——
    // 预建全部 lmask 环槽（每槽惰性首建——未用过的槽首次 create 会落进捕获窗
    // ＝DefaultAllocator 分配非法「operation not permitted when stream is
    // capturing」；全槽同尺寸一次建齐＝纯分配零写、无数据竞态）
    {
        const auto sz = sepL->MakeShell().d_laserMask->size();
        for (auto& m : lmaskRingL_) if (m.empty()) m.create(sz, CV_8UC1);
        for (auto& m : lmaskRingR_) if (m.empty()) m.create(sz, CV_8UC1);
    }
    cudaStreamSynchronize(cs);
    cudaError_t cerr = cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal);
    bool bodyOk = (cerr == cudaSuccess);
    if (bodyOk) {
        // 【261212 P14 根修】捕获窗内 GpuMat::copyTo 等可能因他线程 CUDA 活动抛 cv::Exception；
        // 原码无 try/catch → 异常逃出 chain1aLoop 线程直接 std::terminate 崩！接住后仍走下方
        // cudaStreamEndCapture 干净退捕并回退 legacy 路径（幂等零丢帧）。
        try {
            sepL->EmitPipelineBody(gL, gS_);
            sepR->EmitPipelineBody(gR, gS_);
            auto shellL = sepL->MakeShell();
            auto shellR = sepR->MakeShell();
            lmaskRingL_[static_cast<size_t>(ls)].create(shellL.d_laserMask->size(), CV_8UC1);
            lmaskRingR_[static_cast<size_t>(ls)].create(shellR.d_laserMask->size(), CV_8UC1);
            shellL.d_laserMask->copyTo(lmaskRingL_[static_cast<size_t>(ls)], gS_);
            shellR.d_laserMask->copyTo(lmaskRingR_[static_cast<size_t>(ls)], gS_);
            gpuMaskRleBothWindowed(*shellL.d_markingPointMask, *shellR.d_markingPointMask,
                                   dRleRingL_[static_cast<size_t>(rs)],
                                   dRleRingR_[static_cast<size_t>(rs)], rleCap_, rleWin_,
                                   const_cast<int*>(cur.cnt), const_cast<int*>(cur.runs),
                                   gS_);
        } catch (const std::exception& e) {
            bodyOk = false;
            JMW_LOG_WARN("07-FiveChain",
                "[fc:1abig] 捕获窗异常（退回常规路径，不崩）: {}", e.what());
        } catch (...) {
            bodyOk = false;
            JMW_LOG_WARN("07-FiveChain",
                "[fc:1abig] 捕获窗未知异常（退回常规路径，不崩）");
        }
    }
    cudaGraph_t g = nullptr;
    const cudaError_t eerr = (cerr == cudaSuccess) ? cudaStreamEndCapture(cs, &g) : cerr;
    if (!bodyOk || eerr != cudaSuccess || !g) {
        if (g) cudaGraphDestroy(g);
        cudaGetLastError();
        if (++sepBigAttempts_ > 8) sepBigDisabled_ = true;
        return false;   // 本帧 legacy 重做（捕获不执行——幂等）
    }
    cudaGraphExec_t ge = nullptr;
    if (cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0) != cudaSuccess || !ge) {
        if (ge) cudaGraphExecDestroy(ge);
        cudaGraphDestroy(g);
        cudaGetLastError();
        if (++sepBigAttempts_ > 8) sepBigDisabled_ = true;
        return false;
    }
    // 新槽首捕：只清本槽旧件（「全毁」仅留给结构失配路径——per-slot 语义下
    // 全毁新槽＝8 槽永动重捕风暴，151 beginCap 实锤 2026-10-28）
    if (sepBigExec_[static_cast<size_t>(rs)]) {
        cudaGraphExecDestroy(sepBigExec_[static_cast<size_t>(rs)]);
        sepBigExec_[static_cast<size_t>(rs)] = nullptr;
    }
    if (sepBig_[static_cast<size_t>(rs)]) {
        cudaGraphDestroy(sepBig_[static_cast<size_t>(rs)]);
        sepBig_[static_cast<size_t>(rs)] = nullptr;
    }
    sepBig_[static_cast<size_t>(rs)] = g;
    sepBigExec_[static_cast<size_t>(rs)] = ge;
    sepBigSig_[static_cast<size_t>(rs)] = cur;
    sepBigSigValid_[static_cast<size_t>(rs)] = true;
    size_t nn = 0;
    cudaGraphGetNodes(g, nullptr, &nn);
    std::cout << "[fc:1abig] SepBigGraph captured slot=" << rs << " nodes=" << nn << std::endl;
    if (cudaGraphLaunch(ge, cs) == cudaSuccess) {
        fillProducts();
        // 【261103 缺件根因】sepDone 先置位再入队（同稳态位——防 !sepDone 早退
        // 守卫静默弃件；首捕帧即命中帧时同样缺件）
        j->sepDone = true;
        // 【probe v2】1a 段快照 D2H 入队（同稳态位——图发射后/evGate_ 记录前）
        probeEnqueue1a_(j);
        recordGateAndDone();
        h_.setStepOk(p, "mask_separation", true);
        return true;
    }
    cudaGetLastError();
    sepBigInvalidateAll_();
    sepBigDisabled_ = true;
    return false;
}

void FiveChainExecutor::chain1aLoop() {
    jmw::census::setStage("1a");
    const bool pin1a = h_.cfg_.fivechain.pinRoles.find("1a") != std::string::npos;
    if (pin1a && h_.cfg_.fivechain.priorityBoost) fcPinThread(0, "fc:1a");
    void* v = nullptr;
    while (chGpu_.pop(v)) {
        FcJob* j = static_cast<FcJob*>(v);
        const long long t0 = steadyNs();
        if (j->readFail) {   // 墓碑直通
            // 【R3-F1】墓碑帧无条件推进水位（无在飞资源——store 无害）；
            // 否则 ≥2 连续读帧失败会卡死 1a 的 lmask 等待（历史缺陷）
            lmaskFed_.store(j->idx);
            rleCopied_.store(j->idx);
            notifyGate_();
            ch1ab_.push(j);
            continue;
        }
        // 【probe v2】命中判定＋快照槽分配（帧首唯一 set 查找点）
        probeSnapEnsure_(j);
        // 【N-6】1a 三合一大图（暖机 2 帧 legacy——摊平 sep 内部缓冲/暂存后首捕）
        bool bigDone = false;
        if (sepBigArm_ && !sepBigDisabled_ && sepBigWarm_ >= 2)
            bigDone = trySubmit1aBig_(j);
        else if (sepBigArm_ && !sepBigDisabled_)
            ++sepBigWarm_;
        if (bigDone) {
            j->sepDone = true;
        } else {
        fcSeparation(j);   // gS_：等 evUpl（上传执行序）→ 分离
        const bool sepOk = h_.stepOk(j->prod, "mask_separation");
        j->sepDone = sepOk;
        if (sepOk && j->prod.sepL.d_laserMask && j->prod.sepR.d_laserMask) {
            const auto cs = cv::cuda::StreamAccessor::getStream(gS_);
            // 【调优①＋B5】lmask 环槽 D2D：本槽上一代读者＝1b(idx-S)。【B5】槽深
            // 对齐 graySlots_（%8 同模），wait 改等 evSlot_（1b 无条件记录的双消费
            // 者事件：灰槽复用＋掩膜环覆写）；lmaskFed_ 水位守护其记录已提交（防
            // wait 捕获旧记录——cv 阻塞）；首轮 S 帧（idx-S<firstIdx）未记录过＝
            // 立即返回。readFail/sep 失败帧：水位由 R3-F1 无条件推进，事件无空洞。
            const int ls = j->idx % lmaskSlots_;
            waitCounterGe_(lmaskFed_, j->idx - lmaskSlots_);
            if (j->idx - lmaskSlots_ >= firstIdx_)
                cudaStreamWaitEvent(cs, evSlot_[static_cast<size_t>(ls)], 0);
            lmaskRingL_[static_cast<size_t>(ls)].create(
                j->prod.sepL.d_laserMask->size(), CV_8UC1);
            lmaskRingR_[static_cast<size_t>(ls)].create(
                j->prod.sepR.d_laserMask->size(), CV_8UC1);
            j->prod.sepL.d_laserMask->copyTo(lmaskRingL_[static_cast<size_t>(ls)], gS_);
            j->prod.sepR.d_laserMask->copyTo(lmaskRingR_[static_cast<size_t>(ls)], gS_);
            // 非持有视图交 1b（生命周期＝环槽闸门保证：本槽复用前 1b 已放手）
            j->prod.sepL.d_laserMask =
                std::shared_ptr<cv::cuda::GpuMat>(&lmaskRingL_[static_cast<size_t>(ls)],
                                                 [](cv::cuda::GpuMat*) {});
            j->prod.sepR.d_laserMask =
                std::shared_ptr<cv::cuda::GpuMat>(&lmaskRingR_[static_cast<size_t>(ls)],
                                                 [](cv::cuda::GpuMat*) {});
            // 【probe v2】1a 段快照 D2H 入队（gS_，D2D 之后流序读到环槽本帧内容；
            // fcEmitRleSlot_ 的 evGate_ 记录之前＝1b 排水经事件传递保证宿主落地；
            // marking/binary 视图下一覆写者＝下一帧 sep——同流 FIFO 防护）
            probeEnqueue1a_(j);
            // RLE 内核发射（标记掩膜 sep 内部缓冲——同流 FIFO 防下帧覆写；
            // 目标＝本帧环形槽——1b 拷出计数闸门防越代覆写）
            // 【批C】图/逐发统一发射口：图臂含 evGate 图内 record＋gateFed_ 尾
            //（E2：store 在 ch1ab_.push 之前——happens-before 保持，busyProbe 段
            // 留在调用侧原地不参与 helper 化）
            const int rs = j->idx % rleSlots_;
            waitCounterGe_(rleCopied_, j->idx - rleSlots_);
            fcEmitRleSlot_(j, rs);
        } else if (j->sepDone || j->readFail) {
            // 【R3-F1＋红队B·E1 勘误】防御性死分支：sepDone=true 而 mask 缺席由
            // impl:1165-1166 证不可达；sepDone=false/readFail 帧 1b 不 wait
            // evGate（:921 有 j->sepDone 守卫）——RLE 跳过帧安全。水位无条件
            // 推进（gateFed_ 与原 :897 无条件 store 语义对齐）
            lmaskFed_.store(j->idx);
            rleCopied_.store(j->idx);
            gateFed_.store(j->idx);
            notifyGate_();
        }
        }   // 【N-6】legacy 逐段路径结束（bigDone 分支绕过）
        if (busyProbe_ && metricsOn_ && recs_)
            cudaEventRecord(evBusy1aB_[static_cast<size_t>(j->idx) % static_cast<size_t>(busyRing_ + 1)],
                            cv::cuda::StreamAccessor::getStream(gS_));
        recordBusySpan_(j->idx, true);
        j->stUs[2] = (steadyNs() - t0) / 1000;
        ch1ab_.push(j);
        if (metricsOn_ && recs_)
            recs_[static_cast<size_t>(j->idx)].v[kFcWall1a]
                .store((steadyNs() - t0) / 1000, std::memory_order_relaxed);   // us
    }
    ch1ab_.close();
}

void FiveChainExecutor::chain1bLoop() {
    jmw::census::setStage("1b");
    const bool pin1b = h_.cfg_.fivechain.pinRoles.find("1b") != std::string::npos;
    if (pin1b && h_.cfg_.fivechain.priorityBoost) fcPinThread(1, "fc:1b");
    cudaEvent_t ev1bGateA = nullptr, ev1bGateB = nullptr;
    cudaEventCreate(&ev1bGateA);
    cudaEventCreate(&ev1bGateB);
    void* v = nullptr;
    while (ch1ab_.pop(v)) {
        FcJob* j = static_cast<FcJob*>(v);
        const long long t0 = steadyNs();
        if (j->readFail) {   // 墓碑直通
            aQs_[static_cast<size_t>(j->idx % mkLanes_)]->push(j);
            chD_.push(j);
            continue;
        }
        const int tubeIdx = h_.src_->cycles[static_cast<size_t>(j->idx)].tubeIdx;
        bool gateTimed = false;
        if (j->sepDone) {
            // 提交序闸门（防 wait 捕获旧记录——cv 阻塞）→ 流级等 1a 的 D2D/RLE 完成
            waitCounterGe_(gateFed_, j->idx);
            cudaStream_t rawS2 = cv::cuda::StreamAccessor::getStream(gS2_);
            if (ev1bGateA) cudaEventRecord(ev1bGateA, rawS2);
            cudaStreamWaitEvent(rawS2, evGate_, 0);
            if (ev1bGateB) {
                cudaEventRecord(ev1bGateB, rawS2);
                gateTimed = true;
            }
        }
        const long long tAfterGate = steadyNs();
        j->st1bUs[0] = (tAfterGate - t0) / 1000;
        if (busyProbe_ && metricsOn_ && recs_)
            cudaEventRecord(evBusy1bA_[static_cast<size_t>(j->idx) % static_cast<size_t>(busyRing_ + 1)],
                            cv::cuda::StreamAccessor::getStream(gS2_));
        // ══ 【E4/E5】提交段（零宿主同步）：flat(延迟)→undist(容量)→interp(延迟) ══
        int frontKind = 0;
        if (j->sepDone)
            frontKind = h_.submitLaserFront(h_.laserOps_, j->prod, j->record,
                                            tubeIdx, j->idx % graySlots_, gS2_);
        // 【前段提前提交】v3 提交段随提交相位（排水前）——容量视图＋计数尾闸
        //（判据用 interp 结果字段：延迟分支提交段不落 stepOk——那是完成段的事）
        if (frontKind == 1 && j->prod.interpL.success && j->prod.interpR.success)
            submitV3FrontDeferred_(j, tubeIdx, gS2_);
        // 【probe v2】1b 段快照 D2H 入队（gS2_，同流）——入队先于下方排水（evD_/
        // waitForCompletion）＝宿主落地由既有排水覆盖；frontKind==0 未提交任何
        // 内核，prod 视图是上帧残数据——跳过（宁缺勿错）
        if (frontKind != 0) probeEnqueue1b_(j, gS2_);
        // 槽释放（无条件——含 sep 失败/未提交帧；事件语义：d_gray/lmask 最后读者=flat，
        // 未提交帧空流上事件立即触发＝正确放行）
        cudaEventRecord(evSlot_[static_cast<size_t>(j->idx % graySlots_)],
                        cv::cuda::StreamAccessor::getStream(gS2_));
        {
            std::lock_guard<std::mutex> lk(fedMtx_);
            fedIdx_ = j->idx;
        }
        fedCv_.notify_all();
        // 【B5】lmask 环槽释放已并入上方 evSlot_（:940 按 idx%8 无条件记录——掩膜
        // 环与灰槽同模同槽；该事件双消费者＝upload 灰槽复用＋1a 下一代 D2D 覆写闸）。
        // 独立 evLmaskRing_ record 已删（−1 evRecord/帧）；lmaskFed_ 水位保留
        // （1a 提交序守卫——协议解耦，只共享事件通道）。
        lmaskFed_.store(j->idx);
        notifyGate_();
        const long long tAfterSub = steadyNs();
        j->st1bUs[1] = (tAfterSub - tAfterGate) / 1000;

        // ══ 唯一排水点（本帧仅有的宿主同步之一；kind=2 legacy 已内部同步＝空转）══
        if (frontKind != 0) {
            // 【批1·E5】首任务预热实验臂（JMW_V3WARM=1，默认关）：排水前递一笔
            //    零依赖 16B 清零——递交路径预热，赌「首内核被扣 ~0.3ms」挂在
            //    递交冷启动上（若挂在阻塞同步本身则净零，ABBA 判决）
            static const bool warmOn_ = [] {
                const char* e = getenv("JMW_V3WARM");
                return e != nullptr && e[0] == '1';
            }();
            if (warmOn_) {
                if (!warmScratchD_) cudaMalloc(&warmScratchD_, 4 * sizeof(int));
                if (warmScratchD_)
                    cudaMemsetAsync(warmScratchD_, 0, 4 * sizeof(int),
                                    cv::cuda::StreamAccessor::getStream(gS2_));
            }
            // 【默认开·2026-10-29】排水等待姿势（仅本线程）：
            //   默认＝省力空转（PSPIN：PAUSE 批轮询，帧率 −1.71 噪声级中性）；
            //   JMW_PSPIN=0 显式关回纯自旋；JMW_BSONLY=1 挂起（已证伪 −16.1）。
            //   归档：1b 归因档 §三.6
            static const int drainMode_ = [] {
                const char* b = getenv("JMW_BSONLY");
                if (b != nullptr && b[0] == '1') return 1;
                const char* p = getenv("JMW_PSPIN");
                if (p != nullptr && p[0] == '0') return 0;
                return 2;
            }();
            if (drainMode_ != 0) {
                static cudaEvent_t evD_ = [] {
                    cudaEvent_t ev = nullptr;
                    cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
                    return ev;
                }();
                static cudaEvent_t evDB_ = [] {
                    cudaEvent_t ev = nullptr;
                    cudaEventCreateWithFlags(&ev, cudaEventBlockingSync);
                    return ev;
                }();
                cudaStream_t raw2_ = cv::cuda::StreamAccessor::getStream(gS2_);
                if (drainMode_ == 1) {
                    cudaEventRecord(evDB_, raw2_);
                    cudaEventSynchronize(evDB_);
                } else {
                    cudaEventRecord(evD_, raw2_);
                    for (;;) {
                        const cudaError_t q = cudaEventQuery(evD_);
                        if (q == cudaSuccess) break;
                        if (q != cudaErrorNotReady) {
                            cudaGetLastError();
                            cudaEventSynchronize(evD_);
                            break;
                        }
                        for (int i = 0; i < 96; ++i) _mm_pause();
                    }
                }
            } else {
                gS2_.waitForCompletion();
            }
            j->prod.gpuDrained = true;   // 【E3】含 evGate 传递→RLE D2H 落地
            const long long tAfterDrain = steadyNs();
            j->st1bUs[2] = (tAfterDrain - tAfterSub) / 1000;
            if (gateTimed && ev1bGateA && ev1bGateB) {
                float gwMs = -1.f;
                if (cudaEventElapsedTime(&gwMs, ev1bGateA, ev1bGateB) == cudaSuccess)
                    j->st1bUs[6] = static_cast<long long>(gwMs * 1000.0f);
            }
            // 【批1·E3】后置延迟对实验臂（JMW_V3POSTDEF=1，默认关）：排水后
            // 「立刻」递 v3 前段（容量视图）——GPU 随即开始爬放行坡；随后的
            // finishLaserFront 宿主活（~0.1-0.2ms，原为 GPU 空窗）与 RLE 拷出
            // 塞进 FinishFront 的等待窗。与已证伪 JMW_V3DEFER（排水「前」提交
            // ＝执行塞进排水窗、串行化交接）不同：本臂排水时长分毫不变，只消灭
            // 「排水后到首笔提交」的空窗。与 V3DEFER/FRONTGRAPH 互斥（先占
            // v3Deferred；legacy 臂不用）。
            static const bool postdefOn_ = [] {
                const char* e = getenv("JMW_V3POSTDEF");
                return e != nullptr && e[0] == '1';
            }();
            static const bool postdefLegacy_ = getenv("JMW_K2A_LEGACY") != nullptr
                                               || getenv("JMW_K2_LEGACY") != nullptr;
            if (postdefOn_ && !postdefLegacy_ && frontKind == 1 && !j->v3Deferred
                && j->prod.interpL.success && j->prod.interpR.success)
                submitV3FrontCapacity_(j, tubeIdx, gS2_);
            const long long tFin0 = steadyNs();
            h_.finishLaserFront(h_.laserOps_, j->prod, j->record, frontKind);
            const long long tAfterFin = steadyNs();
            j->st1bUs[3] = (tAfterFin - tFin0) / 1000;
            j->st1bUs[7] = h_.laserOps_.lastGpuExtUs_;
            j->st1bUs[8] = h_.laserOps_.lastGpuUndUs_;
            j->st1bUs[9] = h_.laserOps_.lastGpuIntUs_;
            // 【I-1】interp 快照同步下载：FinishInterp 刚建好精确 N 视图——此处
            // 到本线程下一帧提交是串行窗，算子缓冲必为本帧内容
            probeDownloadInterp_(j);
            // v3 前段（吃精确 ROI；内部自带 sync#1/#2——S4 未做之代价）
            const long long tV30 = steadyNs();
            if (h_.stepOk(j->prod, "steger_fast")
                && h_.stepOk(j->prod, "undistort_cuda")
                && h_.stepOk(j->prod, "epipolar_interp_dual"))
                fcV3Front(j, tubeIdx, gS2_);
            j->st1bUs[4] = (steadyNs() - tV30) / 1000;
        }

        if (busyProbe_ && metricsOn_ && recs_) {
            cudaEventRecord(evBusy1bB_[static_cast<size_t>(j->idx) % static_cast<size_t>(busyRing_ + 1)],
                            cv::cuda::StreamAccessor::getStream(gS2_));
            recordBusySpan_(j->idx, false);
        }

        // RLE runs 拷出【E3】：gpuDrained（排水含 evGate 传递→RLE D2H 已落地）免同步；
        // 早退失败帧（flat 前返回）保留事件同步兜底（【N-2】改等 evGate_——与旧
        // evRleRing_ 同位点记录且在同流更后，等待它⟹RLE 亦完成；触发条件不变：
        // sepDone 帧 1a 必已记 evGate_，readFail 墓碑在函数头直通不达此）
        const long long tRle0 = steadyNs();
        if (j->sepDone && j->prod.sepL.d_markingPointMask) {
            const int rs = j->idx % rleSlots_;
            if (!j->prod.gpuDrained)
                cudaEventSynchronize(evGate_);
            const int* cnt = rleCntRing_ + 2 * static_cast<size_t>(rs);
            const int* runs = rleRunsRing_
                + 6 * static_cast<size_t>(rleCap_) * static_cast<size_t>(rs);
            const int nL = cnt[0], nR = cnt[1];
            if (nL > rleCap_ || nR > rleCap_) {
                j->rleOverflow = true;   // A 墓碑（ccl 记失败、配准走 skip）
            } else {
                j->rleNL = nL;
                j->rleNR = nR;
                // 【E7】超窗罕见帧：私有流补拷 [rleWin_, n) 段（同步返回＝store 前完成）
                if (nL > rleWin_ || nR > rleWin_) {
                    ++rleTailCnt_;
                    gpuRleTailCopy(dRleRingL_[static_cast<size_t>(rs)],
                                   dRleRingR_[static_cast<size_t>(rs)],
                                   rleCap_, rleWin_, nL, nR,
                                   const_cast<int*>(runs),
                                   evGate_);
                }
                // 【E7】行程数分布统计（fc_summary 落档；供窗口调参）
                rleNSum_ += nL + nR;
                ++rleNCnt_;
                if (nL + nR > rleNMax_) rleNMax_ = nL + nR;
                rleNAll_.push_back(nL + nR);
                j->rleL.assign(runs, runs + 3 * static_cast<size_t>(nL));
                j->rleR.assign(runs + 3 * static_cast<size_t>(rleCap_),
                               runs + 3 * static_cast<size_t>(rleCap_)
                                   + 3 * static_cast<size_t>(nR));
            }
            rleCopied_.store(j->idx);
            notifyGate_();
        }
        const long long tPush0 = steadyNs();
        j->st1bUs[5] = (tPush0 - tRle0) / 1000;
        j->stUs[3] = (tPush0 - t0) / 1000;
        aQs_[static_cast<size_t>(j->idx % mkLanes_)]->push(j);
        chD_.push(j);
        if (metricsOn_ && recs_) {
            recs_[static_cast<size_t>(j->idx)].v[kFcWall1b]
                .store((steadyNs() - t0) / 1000, std::memory_order_relaxed);   // us
            recs_[static_cast<size_t>(j->idx)].v[kFcPush1a]
                .store((steadyNs() - tPush0) / 1000, std::memory_order_relaxed);   // us
        }
    }
    if (ev1bGateA) cudaEventDestroy(ev1bGateA);
    if (ev1bGateB) cudaEventDestroy(ev1bGateB);
    for (auto& q : aQs_) q->close();
    chD_.close();
}

// ============================================================================
// CPU链1（P3 ×lanes）：idx%lanes 专属子队列＋邻队窃取（偷 FIFO 首端＝最紧迫；
// 窃取改变"谁处理"不改序约束——B 乱序合法区）。CCL(RLE)→…→conic。
// ============================================================================
void FiveChainExecutor::markerLoop(int laneIdx) {
    // 【E1·修同核冲突】marker 从 roleIdx2 起（原 1+laneIdx 与 1b 的 roleIdx1 撞在
    // 同一逻辑核＝量子切片硬串行——wall1b p90 23-25ms 尖峰的主因，R2-C 定性）
    const bool pinMk = h_.cfg_.fivechain.pinRoles.find("marker") != std::string::npos;
    if (pinMk && h_.cfg_.fivechain.priorityBoost) fcPinThread(2 + laneIdx, "fc:marker");
    { char tag[16]; snprintf(tag, sizeof(tag), "mk%d", laneIdx); jmw::census::setStage(tag); }
    BoundedQueue& myQ = *aQs_[static_cast<size_t>(laneIdx)];
    auto& ops = h_.markerLanes_[static_cast<size_t>(laneIdx)];
    auto process = [&](FcJob* j) {
        const long long t0 = steadyNs();
        chCount_[2].fetch_add(1);
        laneFrames_[static_cast<size_t>(laneIdx)].fetch_add(1);
        // 【P5·S1】拖慢注入（marker lane 0；压测背压/无死锁/恢复）
        if (laneIdx == 0 && h_.cfg_.fivechain.slowChainMs > 0)
            std::this_thread::sleep_for(
                std::chrono::milliseconds(h_.cfg_.fivechain.slowChainMs));
        if (j->readFail) {
            h_.fail("ccl", j->prod, "读帧失败墓碑");
        } else if (j->rleOverflow) {
            h_.fail("ccl", j->prod, "RLE 行程溢出（nL/nR>cap）——A 墓碑");
        } else if (j->prod.sepL.d_markingPointMask) {
            h_.runMarkerChainRuns(j->prod, j->record, ops,
                                  j->rleL, j->rleNL, j->rleR, j->rleNR,
                                  j->prod.frameGrayL.cols, j->prod.frameGrayL.rows);
        }
        j->stUs[4] = (steadyNs() - t0) / 1000;
        // 【指标】B 深度＋链3 唤醒时间戳（首入空队者＝唤醒帧；B 是唯一 MPSC 通道）
        const int prev = chB_.pushRetPrevCount(j);
        if (metricsOn_ && recs_ && prev >= 0) {
            recs_[static_cast<size_t>(j->idx)].v[kFcOfoB]
                .store(prev, std::memory_order_relaxed);
            if (prev == 0) j->bPushNs = steadyNs();   // 本帧是唤醒者
        }
        if (metricsOn_ && recs_)
            recs_[static_cast<size_t>(j->idx)].v[kFcWallMk]
                .store((steadyNs() - t0) / 1000, std::memory_order_relaxed);   // us
    };
    for (;;) {
        void* v = nullptr;
        if (myQ.pop(v)) {   // 正常路径：本队弹出即处理
            process(static_cast<FcJob*>(v));
            continue;
        }
        // 本队关且空 → 先探窃取（邻队可能仍有积压）再退出
        bool stole = false;
        for (int k = 1; k < mkLanes_ && !stole; ++k) {
            BoundedQueue& nq = *aQs_[static_cast<size_t>((laneIdx + k) % mkLanes_)];
            if (nq.tryPop(v)) {
                process(static_cast<FcJob*>(v));
                stole = true;
            }
        }
        if (stole) continue;
        if (myQ.closed()) break;   // 本队关且空且无处可偷 → 退出
        // 空转等一小段再查（防错过新投喂）
        myQ.popFor(v, 1);
        if (v) process(static_cast<FcJob*>(v));
    }
    // 退出前最后扫一遍全邻队（收尾帧防漏）
    for (int k = 1; k < mkLanes_; ++k) {
        void* v = nullptr;
        BoundedQueue& nq = *aQs_[static_cast<size_t>((laneIdx + k) % mkLanes_)];
        while (nq.tryPop(v)) process(static_cast<FcJob*>(v));
    }
    chB_.closeProducer();
}

// ============================================================================
// CPU链3：急取式重排（B 弹出永不按帧序阻塞——定容环替代 map）→配准→C
// ============================================================================
void FiveChainExecutor::regLoop() {
    jmw::census::setStage("reg");
    // 【H1·reg 绑核＋优先级·2026-10-24】env JMW_FCPIN_REG=N：N=物理核号→绑该
    // 核 LP1＋THREAD_PRIORITY_HIGHEST（fcApplyPin 成对，仿 JMW_FCPIN_CH2 模式；
    // JMW_AFFINITY 设置时仍整体旁路）。不设＝现状浮动 NORMAL（默认等价现状）。
    // 回退：不设 env 即回浮动；彻底回退＝删本段。
    if (const char* e = getenv("JMW_FCPIN_REG")) {
        const int n = atoi(e);
        if (n >= 0) fcPinThreadLP(n, 1, "fc:reg");
    }
    void* v = nullptr;
    while (chB_.pop(v)) {
        FcJob* j = static_cast<FcJob*>(v);
        chCount_[3].fetch_add(1);
        // 【指标】链3 唤醒（首入空队帧的 push→pop 时延——§十二.5 P99 门）
        if (metricsOn_ && recs_ && j->bPushNs > 0)
            recs_[static_cast<size_t>(j->idx)].v[kFcRegWake]
                .store((steadyNs() - j->bPushNs) / 1000, std::memory_order_relaxed);   // us
        reorder_[static_cast<size_t>(j->idx) % static_cast<size_t>(pendCap_)] = j;
        while (true) {
            FcJob* r =
                reorder_[static_cast<size_t>(nextRegIdx_) % static_cast<size_t>(pendCap_)];
            if (r == nullptr || r->idx != nextRegIdx_) break;
            reorder_[static_cast<size_t>(nextRegIdx_) % static_cast<size_t>(pendCap_)] = nullptr;
            const long long t0 = steadyNs();
            h_.runRegistration(r->prod, r->record);
            if (r->record)
                h_.trajT_.push_back({r->prod.T[0], r->prod.T[1], r->prod.T[2]});
            ++h_.cycleCount_;
            const long long regUs = (steadyNs() - t0) / 1000;
            r->stUs[5] = regUs;
            if (metricsOn_ && recs_)
                recs_[static_cast<size_t>(r->idx)].v[kFcWallReg]
                    .store(regUs, std::memory_order_relaxed);   // us
            chC_.push(r);
            chCount_[4].fetch_add(1);
            ++nextRegIdx_;
        }
    }
    chC_.close();   // B 关且重排空（墓碑保证每帧必经 B）→ C 关
}

// ============================================================================
// CPU链2：v3 后段（CPU）→CPU 激光重建（直写 E 锁页块）→行残差 host 统计
// （【零分配】ml/mr/dRow/dDisp 线程驻留——容量跨帧复用）
// ============================================================================
void FiveChainExecutor::chain2Loop() {
    jmw::census::setStage("ch2");
    // 【E1·2026-10-23 翻转】ch2 绑核：默认核0-LP1（中断核次 LP）。旧默认核2-LP1
    // （1b 的 SMT 兄弟）所依据的「1b 等待型 ~0.5ms/帧」假设已过时——实测 1b 稳态
    // 78% CPU（WDDM 每帧 ~64 次提交的 CPU 税），ch2 与之同物理核互抢；ABBA 实测
    // 移核0 后 wallCh2 −11%、e2e −0.11ms、+2FPS（132.7→134.7，两对全一致）。
    // 逃生门【泛化·2026-10-24】：JMW_FCPIN_CH2=N 绑核N-LP1（N=0/未设＝默认核0；
    // 旧用法 =2 切核2 兼容；任意核号解锁「ch2 独占核5」等组合——核分配专题 §一·补）。
    // 连同 THREAD_PRIORITY_HIGHEST 成对（fcApplyPin 内置）。
    if (h_.cfg_.fivechain.pinRoles.find("ch2") != std::string::npos
        && h_.cfg_.fivechain.priorityBoost) {
        const int site = (getenv("JMW_FCPIN_CH2") != nullptr)
                             ? atoi(getenv("JMW_FCPIN_CH2")) : 0;
        fcPinThreadLP(site > 0 ? site : 0, 1, "fc:ch2");
    }
    // 【插桩·仅测量】JMW_FCBD=1 逐帧后段 7 段耗时串；JMW_FCDIAG 复用于 E 池等待
    // 时长（线程入口一次 getenv，默认零开销；N5：E 等待污染 wallCh2 口径在案）
    const bool fcbd = [] {
        const char* e = getenv("JMW_FCBD");
        return e != nullptr && e[0] == '1';
    }();
    const bool fcdiag = getenv("JMW_FCDIAG") != nullptr;
    // 【批0·仪表】前段计时串观测通道（JMW_V3FRT=1）：step1-5/step6/sync1/
    // dl2+sync2/copyout/total 逐帧落 stderr——copyout 段此前无任何观测口径
    static const bool frtOn_ = [] {
        const char* e = getenv("JMW_V3FRT");
        return e != nullptr && e[0] == '1';
    }();
    std::vector<int> idsScratch(static_cast<size_t>(eCapPts_));
    std::vector<double> dDisp;
    void* v = nullptr;
    while (chD_.pop(v)) {
        FcJob* j = static_cast<FcJob*>(v);
        const long long t0 = steadyNs();
        chCount_[5].fetch_add(1);
        if (fullGpu_) {
            ch2FullGpu_(j);
        } else {   // —— 分体旧路径（GPU 前段＋CPU 后段＋CPU 重建）——
        calib::LaserMatchScanCpuResultV3 cr;
        if (!j->readFail && j->front.success) {
            if (frtOn_ && !j->front.timing.empty())
                fprintf(stderr,
                        "[fc:frt] idx=%d N=%d M=%d segs=%d cards=%d %s\n",
                        j->idx, j->front.leftCount, j->front.rightCount,
                        j->front.segCount, j->front.totalCards,
                        j->front.timing.c_str());
            if (getenv("JMW_FCDIAG")) {
                fprintf(stderr,
                        "[fc:diag] idx=%d front: L=%d R=%d seg=%d cards=%d "
                        "trk=%d over=%d lstat1=%d\n",
                        j->idx, j->front.leftCount, j->front.rightCount,
                        j->front.segCount, j->front.totalCards,
                        static_cast<int>(j->front.leftTracks.size()),
                        j->front.segOverflow,
                        j->front.leftCount > 0 ? j->front.leftStatus[0] : -9);
            }
            h_.timeBegin();
            // 【V5 回迁接线 261115】JMW_LMV5 默认开 → 人工8步后段（零查表）；
            // =0 退回 v4（按管切温表）/v3。V5/V4 结果切片赋入 V3 基类
            //（下游 disp_gate/重建/统计消费面不变）。
            if (lmV5_ && splitCpuV5_) {
                cr = splitCpuV5_->Execute(j->front);
                // 【诊断 261115】JMW_FC_V5DUMP=<dir>：V5 输出按沙盒 L4-match_L.csv
                // 同格式（x,y）落盘——3% 残差定谳对拍口（首 3 帧）
                if (const char* fd5 = getenv("JMW_FC_V5DUMP")) {
                    static std::atomic<int> sV5DumpN_{0};
                    const int nd = sV5DumpN_.fetch_add(1, std::memory_order_relaxed);
                    if (nd < 3) {
                        char db[512];
                        std::snprintf(db, sizeof db, "%s/v5_L_%d.csv", fd5, nd);
                        std::ofstream of(db);
                        if (of) {
                            of << "x,y\n";
                            const cv::Point2f* pl = cr.matched_left.ptr<cv::Point2f>();
                            for (int q = 0; q < cr.matchedCount; ++q)
                                of << std::fixed << std::setprecision(6)
                                   << pl[q].x << ',' << pl[q].y << '\n';
                        }
                        std::snprintf(db, sizeof db, "%s/v5_R_%d.csv", fd5, nd);
                        std::ofstream of2(db);
                        if (of2) {
                            of2 << "x,y\n";
                            const cv::Point2f* pr = cr.matched_right.ptr<cv::Point2f>();
                            for (int q = 0; q < cr.matchedCount; ++q)
                                of2 << std::fixed << std::setprecision(6)
                                    << pr[q].x << ',' << pr[q].y << '\n';
                        }
                        // front 卡表（定谳 3% 残差：对拍沙盒侧同 dump）
                        std::snprintf(db, sizeof db, "%s/front_%d.csv", fd5, nd);
                        std::ofstream ff(db);
                        if (ff) {
                            const auto& f = j->front;
                            ff << "lid,hitRx,ridx,res\n";
                            for (int q = 0; q < f.totalCards; ++q)
                                ff << f.cardLid[q] << ',' << std::fixed
                                   << std::setprecision(6) << f.cardRx[q] << ','
                                   << f.cardRidx[q] << ','
                                   << (q < (int)f.cardRes.size() ? f.cardRes[q] : 0.f)
                                   << '\n';
                        }
                    }
                }
                // 【261115 用户要求】扫码可辨：V5 逐帧确认（首帧+每500帧；
                // cr.message 含 "| v5: ..." 段＝V5 独有指纹，V3 无此段）
                {
                    const int nLog = v5LogN_.fetch_add(1, std::memory_order_relaxed);
                    if (nLog == 0 || nLog % 500 == 0)
                        JMW_LOG_INFO("07-FiveChain", "[fc:v5] cycle={} matched={} {}",
                                     j->idx, cr.matchedCount, cr.message);
                }
                if (getenv("JMW_V5BD"))   // 【诊断】后段逐步骤耗时（只读打印）
                    fprintf(stderr, "[v5:bd] cycle=%d%s\n", j->idx,
                            splitCpuV5_->LastTimingBreakdown().c_str());
            } else if (lmV4_ && splitCpuV4_) {
                if (const auto& tbV4 = h_.tableFor(j->tubeIdx)) {   // 【261120】缺表不注
                    splitCpuV4_->SetTempTable(tbV4);
                    splitCpuV4_->SetCurrentTemperature(
                        h_.cfg_.runtime.nominalTemperature);
                }
                cr = splitCpuV4_->Execute(j->front);
            } else {
                cr = splitCpu_->Execute(j->front);
            }
            // 261212 分体路径 T/V 管号相位自纠偏：正常帧零开销；一旦匹配率塌陷（双目均 ≥500 点
            // 而匹配 <500 且 <1/6），置位 tvProbeReq_ 让 1b 顺手算另一张表的 altFront（~1ms）
            // 送来对照；连续 3 帧确认另一张表 ≥4 倍且 ≥500 点即翻转相位并拦截确认窗错表杂点。
            if (tvRetryOn_ && (j->tubeIdx == 0 || j->tubeIdx == 1)) {
                auto runBackend = [&](const calib::LaserMatchSplitFrontV3& fr, int tIdx) {
                    if (lmV5_ && splitCpuV5_) {
                        return static_cast<calib::LaserMatchScanCpuResultV3>(
                            splitCpuV5_->Execute(fr));
                    } else if (lmV4_ && splitCpuV4_) {
                        if (const auto& tbV4 = h_.tableFor(tIdx)) {
                            splitCpuV4_->SetTempTable(tbV4);
                            splitCpuV4_->SetCurrentTemperature(
                                h_.cfg_.runtime.nominalTemperature);
                        }
                        return static_cast<calib::LaserMatchScanCpuResultV3>(
                            splitCpuV4_->Execute(fr));
                    }
                    return splitCpu_->Execute(fr);
                };
                if (j->tvFlipUsed != tvPhase_.flip()) {
                    // 刚翻相前的在飞帧：若已带另一张表的 altFront 直接切用，否则为旧错相位→直接拦截不入融合
                    if (j->altFront && j->altFront->success) {
                        cr = runBackend(*j->altFront, j->tubeIdx ^ 1);
                    } else {
                        cr.matchedCount = 0;
                    }
                } else {
                    const int minIn = std::min(j->front.leftCount, j->front.rightCount);
                    const bool suspect =
                        (minIn >= 500 && cr.matchedCount < 500 && cr.matchedCount * 6 < minIn);
                    if (j->altFront && j->altFront->success) {
                        auto crAlt = runBackend(*j->altFront, j->tubeIdx ^ 1);
                        const int curM = cr.matchedCount;
                        const int altM = crAlt.matchedCount;
                        const bool flipped = tvPhase_.noteRatio(curM, altM, 500, 4);
                        if (flipped) {
                            JMW_LOG_WARN("07-FiveChain",
                                "[FC-TVPHASE] T/V 管号相位自纠偏（分体路径）：翻转（帧 {}；"
                                "当前表匹配 {}、另一张表 {}；累计翻转 {} 次）",
                                j->idx, curM, altM, tvPhase_.flips());
                            cr = std::move(crAlt);
                            tvProbeReq_.store(false, std::memory_order_release);
                        } else if (altM >= 500 && altM >= curM * 4) {
                            // 确认窗第 1/2 帧：拦截错表杂点不入融合云，保持探查直到第 3 帧翻转
                            cr.matchedCount = 0;
                            tvProbeReq_.store(true, std::memory_order_release);
                        } else {
                            // 另一张表并没有压倒性优势（非滑相）→ 立即停探查恢复零开销
                            tvProbeReq_.store(false, std::memory_order_release);
                        }
                    } else if (suspect) {
                        // 261213 匹配率塌陷首帧（疑似滑相首帧）：立刻置探查并拦截这批极少错配点不入融合
                        cr.matchedCount = 0;
                        tvProbeReq_.store(true, std::memory_order_release);
                    } else if (cr.matchedCount >= 500) {
                        tvPhase_.noteRatio(cr.matchedCount, 0, 500, 4);
                        tvProbeReq_.store(false, std::memory_order_release);
                    }
                }
            }
            j->prod.laserMatched = cr.matchedCount;   // 原值（门关闭时即最终口径）
            // 【离面鬼影修复 2026-10-30】分体后段补帧级视差一致性门（与 v3
            // 整体版 disp_gate 同源同参）：splitCpu 后段在 host 出对，直接
            // host 中位＋原地紧缩。整段错投线号的跨线错配视差系统性偏离主面
            // （实测 −145px → 重建 +120~170mm 离面鬼影片）。重建（ReconstructInto）
            // 消费紧缩后的对集。门在 timeEnd 之前＝耗时计入 laser_match_scan_v3
            // 步骤计时（与串行 harness 门同口径）。
            if (cr.success && cr.matchedCount > 8 && cr.matched_left.total() > 0) {
                static const auto v3pGate = calib::LaserMatchScanParamsV3::fromJson(
                    h_.cfg_.opParams("laser_match_scan_v3"));
                if (v3pGate.disp_gate) {
                    const int n = cr.matchedCount;
                    cv::Point2f* mlg = cr.matched_left.ptr<cv::Point2f>();
                    cv::Point2f* mrg = cr.matched_right.ptr<cv::Point2f>();
                    int* lidg = cr.matched_line_ids.ptr<int>();
                    int hist[1024] = {0};
                    for (int i = 0; i < n; ++i) {
                        const float d = mlg[i].x - mrg[i].x;
                        int b = static_cast<int>(d * 0.25f);
                        if (b < 0) b = 0;
                        if (b > 1023) b = 1023;
                        ++hist[b];
                    }
                    int acc = 0, medBin = 0;
                    for (int b = 0; b < 1024; ++b) {
                        acc += hist[b];
                        if (acc >= n / 2) { medBin = b; break; }
                    }
                    const float med = (medBin + 0.5f) * 4.0f;
                    const float tol = v3pGate.disp_gate_px;
                    int w = 0;
                    for (int i = 0; i < n; ++i) {
                        const float d = mlg[i].x - mrg[i].x;
                        if (std::fabs(d - med) > tol) continue;
                        mlg[w] = mlg[i];
                        mrg[w] = mrg[i];
                        lidg[w] = lidg[i];
                        ++w;
                    }
                    dispGateDropped_.fetch_add(n - w, std::memory_order_relaxed);
                    // 【审核⑧】丢弃占比>40% 告警：超 50% 时帧中位翻转到鬼影簇、
                    // 门会弃好保坏（实测最坏帧占比 20.5%）——留 40% 线提前示警
                    if (n - w > n * 2 / 5)
                        fprintf(stderr,
                                "[fc:dispGate] 警告 idx=%d 丢弃 %d/%d (%.0f%%) 超 40%%"
                                "——数据异常或场景多深度（应关 disp_gate）\n",
                                j->idx, n - w, n, 100.0 * (n - w) / n);
                    j->prod.laserMatched = w;   // 紧缩后口径（覆盖 Execute 原值）
                    cr.matchedCount = w;
                }
            }
            h_.setStepOk(j->prod, "laser_match_scan_v3", cr.success);
            h_.timeEnd("laser_match_scan_v3", j->prod, j->record, false);
            // 【probe v2】命中帧匹配对快照（chain2 段＝纯宿主拷贝——在线
            // prod.matchV3 从不赋值（cr 是局部量），E 段唯一来源即此处快照；
            // 视差门已就地紧缩，matchedCount＝最终口径）
            if (j->probeSnap && cr.success && cr.matchedCount > 0
                && cr.matched_left.total() > 0 && cr.matched_right.total() > 0) {
                jmw::probe::ProbeSnapshot& sPr = *j->probeSnap;
                const size_t n = static_cast<size_t>(cr.matchedCount);
                const cv::Point2f* pl = cr.matched_left.ptr<cv::Point2f>();
                const cv::Point2f* pr = cr.matched_right.ptr<cv::Point2f>();
                sPr.matchL.assign(pl, pl + n);
                sPr.matchR.assign(pr, pr + n);
                if (!cr.matched_line_ids.empty()) {
                    const int* pi = cr.matched_line_ids.ptr<int>();
                    sPr.matchLine.assign(pi, pi + n);   // 逐对线号（L/R 共用）
                }
            }
            if (fcbd)   // 【插桩】后段分段串＋front 规模逐帧分布（seg/cards）
                fprintf(stderr, "[fc:bd] idx=%d seg=%d cards=%d bd=%s\n",
                        j->idx, j->front.segCount, j->front.totalCards,
                        (lmV5_ && splitCpuV5_)
                            ? splitCpuV5_->LastTimingBreakdown().c_str()
                            : (lmV4_ && splitCpuV4_)
                                  ? splitCpuV4_->LastTimingBreakdown().c_str()
                                  : splitCpu_->LastTimingBreakdown().c_str());
            if (!cr.success)
                h_.fail("laser_match_scan_v3", j->prod, "后段失败: " + cr.message);
        } else if (!j->readFail) {
            h_.fail("laser_match_scan_v3", j->prod,
                    "前段失败墓碑: " + j->front.message);
        }
        j->prod.laserPoints3D = 0;
        if (cr.success && cr.matchedCount > 0
            && cr.matched_left.total() > 0) {
            h_.timeBegin();
            // 【刀三·免拷贝】Mat(N×1 连续)直传指针（原 430KB 中转拷贝删除——
            // ReconstructInto 本收 const Point2f*；缓冲属后段 Impl 本帧有效）
            const cv::Point2f* ml = cr.matched_left.ptr<cv::Point2f>();
            const cv::Point2f* mr = cr.matched_right.ptr<cv::Point2f>();
            const long long ewT0 = fcdiag ? steadyNs() : 0;   // 【插桩】E 池等待
            const int s = acquireEBlock();
            if (fcdiag)
                fprintf(stderr, "[fc:diag] idx=%d ewait=%.3fms slot=%d\n",
                        j->idx, static_cast<double>(steadyNs() - ewT0) / 1e6, s);
            if (s >= 0) {   // 【R3-F5】stop 路径 -1＝跳过重建与归还
                j->eSlot = s;
                if (zgTriOn_) {
                    // 261212 Z1 三维化（operators.zg_triangulate.enabled=true）：
                    // ZG 内联三角化（含基线温补＋深度/XY 带通）→ z 取反转回产线 OpenCV 相机系
                    zg::ZgTriangulateParams tp = zgTriBase_;
                    if (j->prod.metaValid && j->prod.temperature > -100.0 && j->prod.temperature < 150.0) {
                        tp.temp_c = j->prod.temperature;
                    }
                    const cv::Mat mL(1, cr.matchedCount, CV_32FC2, const_cast<cv::Point2f*>(ml));
                    const cv::Mat mR(1, cr.matchedCount, CV_32FC2, const_cast<cv::Point2f*>(mr));
                    const cv::Mat mIds = !cr.matched_line_ids.empty()
                        ? cv::Mat(1, cr.matchedCount, CV_32SC1,
                                  const_cast<int*>(cr.matched_line_ids.ptr<int>()))
                        : cv::Mat();
                    zg::ZgTriangulateStats tst;
                    const auto zpts = zg::triangulateZg(mL, mR, mIds, cr.matchedCount, tp, tst);
                    zgTriKept_.fetch_add(tst.n_kept, std::memory_order_relaxed);
                    zgTriDepthOut_.fetch_add(tst.n_depth_out, std::memory_order_relaxed);
                    zgTriXyOut_.fetch_add(tst.n_xy_out, std::memory_order_relaxed);
                    const int nOut = std::min<int>(static_cast<int>(zpts.size()), eCapPts_);
                    float* dst = eBlocks_[static_cast<size_t>(s)];
                    for (int qi = 0; qi < nOut; ++qi) {
                        dst[3 * qi + 0] = zpts[static_cast<size_t>(qi)].x;
                        dst[3 * qi + 1] = zpts[static_cast<size_t>(qi)].y;
                        dst[3 * qi + 2] = -zpts[static_cast<size_t>(qi)].z;  // ZG → OpenCV
                        idsScratch[static_cast<size_t>(qi)] =
                            static_cast<int>(zpts[static_cast<size_t>(qi)].status & 0xFFu);
                    }
                    j->eCount = nOut;
                    if (static_cast<int>(zpts.size()) > eCapPts_)
                        eTruncPts_.fetch_add(static_cast<int>(zpts.size()) - eCapPts_);
                } else {
                    j->eCount = calib::LaserReconstructCpu::ReconstructInto(
                        ml, mr,
                        cr.matched_line_ids.ptr<int>(),
                        cr.matchedCount, h_.calib_.Q,
                        reconP_.minDepth, reconP_.maxDepth,
                        eBlocks_[static_cast<size_t>(s)], idsScratch.data(), eCapPts_);
                    if (cr.matchedCount > eCapPts_)
                        eTruncPts_.fetch_add(cr.matchedCount - eCapPts_);
                }
                applyLaserQualityGates_(j, s, idsScratch.data());
                j->prod.laserPoints3D = j->eCount;
                // 【probe v2】命中帧激光 3D 快照（E 块锁页宿主直拷——门后口径；
                // 在线 prod.recon 从不赋值，E 段唯一来源即此处快照）
                if (j->probeSnap && j->eCount > 0) {
                    const float* eb = eBlocks_[static_cast<size_t>(s)];
                    jmw::probe::ProbeSnapshot& sPr = *j->probeSnap;
                    sPr.laser3d.resize(static_cast<size_t>(j->eCount));
                    for (int q = 0; q < j->eCount; ++q)
                        sPr.laser3d[static_cast<size_t>(q)] =
                            cv::Point3f(eb[3 * q], eb[3 * q + 1], eb[3 * q + 2]);
                }
            }
            h_.setStepOk(j->prod, "laser_reconstruct", true);
            h_.timeEnd("laser_reconstruct", j->prod, j->record, false);
            // 视差统计（host 直算）。【刀三·死代码】rowResidMedPx 按构造恒 0
            //（后段 gather 出右点 y＝左点 y——split_cpu 输出口径，golden 全 0 实证）
            // ——dRow 循环与中位数计算整体删除
            if (!h_.prodProfile_) {
                const size_t n = static_cast<size_t>(cr.matchedCount);
                dDisp.resize(n);
                for (size_t i = 0; i < n; ++i)
                    dDisp[i] = static_cast<double>(ml[i].x - mr[i].x);
                j->prod.rowResidMedPx = 0.0;
                j->prod.dispMedPx = medianOf(dDisp);
            }
        }
        }   // —— 分体旧路径闭合 ——
        const long long ch2Us = (steadyNs() - t0) / 1000;
        j->stUs[6] = ch2Us;
        if (metricsOn_ && recs_)
            recs_[static_cast<size_t>(j->idx)].v[kFcWallCh2]
                .store(ch2Us, std::memory_order_relaxed);   // us
        chE_.push(j);
        chCount_[6].fetch_add(1);
    }
    chE_.close();
}

// ============================================================================
// 【全GPU链2】ch2 消费体：环槽 interp → 整体版 GPU 匹配（cS_ 流）→ GPU 重建
// → D2H 直写 E 锁页块 → 视差统计（小拷贝）→ 环槽放行。
// 匹配/重建算子实例仅本线程串行使用——内部持久结果缓冲跨帧覆写天然安全。
// ============================================================================
// ============================================================================
// 261030 激光帧质量门＋飞线剪枝（两路共用）【261103 集成重放自旧产线】
// Z-IQR 门：错管型/错表匹配产生随机深度弥散帧（白板实证：幻影帧 Z-IQR~90mm
// vs 干净帧 <5mm，交替出现＝tubeOdd 单值时另一管全错）。双判据（IQR 超限且
// 均匀弥散形态）＝整帧弃（eCount 归零——不融合不缓存）。env JMW_FC_ZIQR
//（默认 60mm，0=关）。真实单视场景深离散通常 <40mm——误杀可控。
// 飞线门：真实激光线共面于被扫表面；错线匹配产出「飞线」＝整段错深度但线内
// 稠密。帧主平面（幂迭代）→逐线离面统计：离面占比>50%＝整线剔；否则剔线内
// 离面散点。E 块就地压缩。ids 空＝跳过飞线门（仅 Z 门）。
// ============================================================================
void FiveChainExecutor::applyLaserQualityGates_(FcJob* j, int slot,
                                                int* ids) {
    if (j->eCount <= 0) return;
    // —— Z-IQR 弥散门（>200 点才做统计）——
    static const int sZgate = [] {
        const char* e = getenv("JMW_FC_ZIQR");
        return e ? atoi(e) : 60;
    }();
    if (j->eCount > 200 && sZgate > 0) {
        zScratch_.resize(static_cast<size_t>(j->eCount));
        const float* eb0 = eBlocks_[static_cast<size_t>(slot)];
        for (int q = 0; q < j->eCount; ++q)
            zScratch_[static_cast<size_t>(q)] = eb0[q * 3 + 2];
        const size_t n = zScratch_.size();
        std::sort(zScratch_.begin(), zScratch_.end());
        const float p25 = zScratch_[n / 4];
        const float p75 = zScratch_[n * 3 / 4];
        const float p5 = zScratch_[n / 20];
        const float p95 = zScratch_[n * 19 / 20];
        const float iqr = p75 - p25;
        const float range = p95 - p5;
        // 双判据：IQR 超限 且 均匀弥散形态（IQR/范围≈0.5＝均匀分布；真实
        // 表面结构有尾部 → 比值低。测试数据深结构场景实测 IQR 49mm 合法
        // ——单 IQR 会误杀，联合判据放行）
        const bool uniform = range > 1.0f && iqr / range > 0.42f;
        if (iqr > static_cast<float>(sZgate) && uniform) {
            zGateDrops_.fetch_add(1, std::memory_order_relaxed);
            if (zGateDrops_.load(std::memory_order_relaxed) % 100 == 1)
                fprintf(stderr,
                        "[fc:zgate] idx=%d 弃帧（IQR=%.0fmm>%dmm "
                        "均匀度=%.2f——错管型/错表弥散帧）累计=%zu\n",
                        j->idx, iqr, sZgate, iqr / range,
                        static_cast<size_t>(zGateDrops_.load()));
            j->eCount = 0;   // 整帧弃：不融合不缓存（E 块照常归还）
            return;
        }
    }
    // —— 261213 沿单条激光线 3D 深度连续性切段门（专剔台阶遮挡错配与反光碎段，不误杀真 3D 台阶工件）——
    if (lineContinuityGate_ && ids != nullptr && j->eCount > 0) {
        const auto cr = Scanner::pipeline::fc::filterLineContinuity3D(
            eBlocks_[static_cast<size_t>(slot)], ids, j->eCount,
            lineJumpMm_, lineMinRunPts_);
        if (cr.pruned > 0) {
            zContPruned_.fetch_add(static_cast<size_t>(cr.pruned), std::memory_order_relaxed);
            j->eCount = cr.kept;
            if (j->eCount <= 0) return;
        }
    }
    // —— 帧内逐线离面剪枝（飞线门；ids 空或点数<=200＝跳过）——
    if (j->eCount <= 200 || linePlaneGateMm_ <= 0 || ids == nullptr) return;
    const int sLinePlane = linePlaneGateMm_;
    float* eb = eBlocks_[static_cast<size_t>(slot)];
    const int n = j->eCount;
    // 帧主平面（质心＋协方差幂迭代）
    double mx = 0, my = 0, mz = 0;
    for (int q = 0; q < n; ++q) {
        mx += eb[q * 3]; my += eb[q * 3 + 1]; mz += eb[q * 3 + 2];
    }
    mx /= n; my /= n; mz /= n;
    double a = 0, b = 0, d2 = 0, e2 = 0, f2 = 0, g = 0;
    for (int q = 0; q < n; ++q) {
        const double x = eb[q * 3] - mx, y = eb[q * 3 + 1] - my,
                     z = eb[q * 3 + 2] - mz;
        a += x * x; b += x * y; d2 += x * z;
        e2 += y * y; f2 += y * z; g += z * z;
    }
    double v1[3] = {1, 0.3, 0.1};
    for (int it = 0; it < 40; ++it) {
        double w[3] = {a * v1[0] + b * v1[1] + d2 * v1[2],
                       b * v1[0] + e2 * v1[1] + f2 * v1[2],
                       d2 * v1[0] + f2 * v1[1] + g * v1[2]};
        const double L = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
        if (L < 1e-12) break;
        v1[0] = w[0] / L; v1[1] = w[1] / L; v1[2] = w[2] / L;
    }
    double v2[3] = {v1[0] + 0.37, v1[1] + 0.61, v1[2] + 0.93};
    for (int it = 0; it < 40; ++it) {
        double w[3] = {a * v2[0] + b * v2[1] + d2 * v2[2],
                       b * v2[0] + e2 * v2[1] + f2 * v2[2],
                       d2 * v2[0] + f2 * v2[1] + g * v2[2]};
        const double dot = v1[0] * w[0] + v1[1] * w[1] + v1[2] * w[2];
        w[0] -= v1[0] * dot; w[1] -= v1[1] * dot;
        w[2] -= v1[2] * dot;
        const double L = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
        if (L < 1e-12) break;
        v2[0] = w[0] / L; v2[1] = w[1] / L; v2[2] = w[2] / L;
    }
    double nv[3] = {v1[1] * v2[2] - v1[2] * v2[1],
                    v1[2] * v2[0] - v1[0] * v2[2],
                    v1[0] * v2[1] - v1[1] * v2[0]};
    const double nL = std::sqrt(nv[0] * nv[0] + nv[1] * nv[1] + nv[2] * nv[2]);
    if (nL <= 1e-12) return;
    nv[0] /= nL; nv[1] /= nL; nv[2] /= nL;
    const float thr = static_cast<float>(sLinePlane);
    // 逐线统计离面占比
    std::unordered_map<int, std::pair<int, int>> lineStat;
    lineStat.reserve(256);
    for (int q = 0; q < n; ++q) {
        auto& st = lineStat[ids[q]];
        ++st.second;
        const double r = nv[0] * (eb[q * 3] - mx)
                       + nv[1] * (eb[q * 3 + 1] - my)
                       + nv[2] * (eb[q * 3 + 2] - mz);
        if (std::abs(r) > thr) ++st.first;
    }
    // 就地压缩：飞线（离面>50%）整线剔；其余线剔离面散点
    int w = 0;
    int pruned = 0;
    for (int q = 0; q < n; ++q) {
        const auto& st = lineStat[ids[q]];
        const double r = nv[0] * (eb[q * 3] - mx)
                       + nv[1] * (eb[q * 3 + 1] - my)
                       + nv[2] * (eb[q * 3 + 2] - mz);
        const bool drop = (st.first * 2 > st.second) || (std::abs(r) > thr);
        if (drop) {
            ++pruned;
            continue;
        }
        eb[w * 3] = eb[q * 3];
        eb[w * 3 + 1] = eb[q * 3 + 1];
        eb[w * 3 + 2] = eb[q * 3 + 2];
        ++w;
    }
    if (pruned > 0) {
        zLinePruned_.fetch_add(static_cast<size_t>(pruned), std::memory_order_relaxed);
        j->eCount = w;
    }
}

void FiveChainExecutor::ch2FullGpu_(FcJob* j) {
    calib::LaserMatchScanResultV3 mr;
    int tvEffUsed = -1;   // 261207 诊断：本帧匹配时实际用的管号（本帧若触发相位翻转，tubeFor 事后已是新值）
    if (!j->readFail && j->front.success) {
        const int s = j->idx % iRingSlots_;
        const int nl = j->prod.interpL.interpCount;
        const int nr = j->prod.interpR.interpCount;
        cv::cuda::GpuMat vPL(iRingPtsL_[static_cast<size_t>(s)],
                             cv::Rect(0, 0, nl, 1));
        cv::cuda::GpuMat vIL(iRingIdsL_[static_cast<size_t>(s)],
                             cv::Rect(0, 0, nl, 1));
        cv::cuda::GpuMat vPR(iRingPtsR_[static_cast<size_t>(s)],
                             cv::Rect(0, 0, nr, 1));
        cv::cuda::GpuMat vIR(iRingIdsR_[static_cast<size_t>(s)],
                             cv::Rect(0, 0, nr, 1));
        const int tubeIdx = tvPhase_.tubeFor(
            h_.src_->cycles[static_cast<size_t>(j->idx)].tubeIdx);   // 261206 相位自纠偏后的生效管号
        tvEffUsed = tubeIdx;
        // 等 1b 的 D2D 拷贝完成（跨流事件）——之后 cS_ 流才可读环槽
        cudaStreamWaitEvent(cv::cuda::StreamAccessor::getStream(cS_),
                            evIRing_[static_cast<size_t>(s)], 0);
        h_.timeBegin();
        if (h_.tableFor(tubeIdx)) {   // 【261120】缺温表：跳注入与匹配（mr 置败跳帧）
            int mfSlot = 0;
            auto* mf = matchFullFor_(tubeIdx, mfSlot);
            mf->SetTempTable(h_.tableFor(tubeIdx));
            const int pg = Harness::v3ParamGroupOf(tubeIdx);
            if (fullParamGroup_[mfSlot] != pg) {
                mf->SetParams(h_.v3ParamsFor(tubeIdx));   // 261007 组变才换参
                fullParamGroup_[mfSlot] = pg;
            }
            // 261109 按帧温选档（回退名义温——sim/回放帧温 0）
            // 【261115】临时固定 22.5（同上午口径）——见 fcLaserTableTemp_ 注释
            mf->SetCurrentTemperature(
                fcLaserTableTemp_(j->prod.temperature, h_.cfg_.runtime.nominalTemperature));
            mr = mf->Execute(vPL, vIL, vPR, vIR, cS_);
            const int curCount = mr.matchedCount;   // 261206 诊断：当前表（第一遍）的匹配数
            int othCount = -1;                      // 261206 诊断：另一张表重试的匹配数（未重试＝-1）
            // 261206 T/V 相位自纠偏（fc_tv_phase.h）：当前表匹配为 0 → 另一张表同帧重试
            //（整体版前后段同在此线程；环槽视图在本帧被 ch2 消费前有效）。两表都零＝激光
            // 不可见，无信息；「当前 0、另一张 >0」连续 3 帧即翻转相位，翻转那一帧起用
            // 另一张表的结果（未确认前的证据帧不出点——宁缺勿错）
            if (mr.matchedCount == 0 && tvRetryOn_ && (tubeIdx == 0 || tubeIdx == 1)) {
                const int alt = tubeIdx ^ 1;
                int altSlot = 0;
                auto* mfAlt = matchFullFor_(alt, altSlot);
                mfAlt->SetTempTable(h_.tableFor(alt));
                const int pgAlt = Harness::v3ParamGroupOf(alt);
                if (fullParamGroup_[altSlot] != pgAlt) {
                    mfAlt->SetParams(h_.v3ParamsFor(alt));
                    fullParamGroup_[altSlot] = pgAlt;
                }
                mfAlt->SetCurrentTemperature(
                    fcLaserTableTemp_(j->prod.temperature, h_.cfg_.runtime.nominalTemperature));
                calib::LaserMatchScanResultV3 mr2 =
                    mfAlt->Execute(vPL, vIL, vPR, vIR, cS_);
                othCount = mr2.matchedCount;
                if (tvPhase_.note(mr.matchedCount, mr2.matchedCount)) {
                    JMW_LOG_WARN("07-FiveChain",
                                 "[FC-TVPHASE] T/V 管号相位自纠偏：翻转（帧 {}；当前表匹配 {}、"
                                 "另一张表 {}；累计翻转 {} 次）",
                                 j->idx, mr.matchedCount, mr2.matchedCount, tvPhase_.flips());
                    mr = std::move(mr2);   // 结果类型不可拷贝（含 GPU 视图），同既有 `mr = Execute(...)` 走移动赋值
                }
            } else {
                tvPhase_.note(mr.matchedCount, 0);   // 有匹配＝相位对的证据（连胜清零）
            }
            // 261206 T/V 管号诊断（只记录、不改行为；JMW_FC_TVDIAG=1 开）：本帧实际用的管号 eff、
            // 当前表／另一张表的匹配数、处理后的相位 st——cur>0＝管号对；cur==0 且 oth>0＝真管号是另一根
            static const bool tvDiag = [] {
                const char* e = getenv("JMW_FC_TVDIAG");
                return e != nullptr && e[0] == '1';
            }();
            if (tvDiag)
                JMW_LOG_INFO("07-FiveChain",
                             "[T/V诊断] match idx={} raw={} eff={} cur={} oth={} st={}",
                             j->idx, h_.src_->cycles[static_cast<size_t>(j->idx)].tubeIdx, tubeIdx,
                              curCount, othCount, tvPhase_.flip());
        } else {
            tvPhase_.note(0, 0);                     // 缺表：无信息
            mr.success = false;
            mr.message = "激光温表缺失——本帧激光段跳过（名义温 22.5℃）";
        }
        j->prod.laserMatched = mr.matchedCount;
        h_.setStepOk(j->prod, "laser_match_scan_v3", mr.success);
        h_.timeEnd("laser_match_scan_v3", j->prod, j->record, false);
        if (!mr.success)
            h_.fail("laser_match_scan_v3", j->prod,
                    "整体版失败: " + mr.message);
    } else if (!j->readFail) {
        h_.fail("laser_match_scan_v3", j->prod,
                "前段失败墓碑: " + j->front.message);
    }
    // 【probe v2】命中帧匹配对快照（全GPU臂）：整体版 Execute 计数回传已内部
    // 同步——此处同步 cudaMemcpy 与本函数既有 E 块/视差 D2H 同风险面；下一
    // 覆写者＝下一帧 Execute（同线程），数据仍为本帧
    if (j->probeSnap && mr.success && mr.matchedCount > 0) {
        jmw::probe::ProbeSnapshot& sPr = *j->probeSnap;
        const size_t n = static_cast<size_t>(mr.matchedCount);
        bool dlOk = true;
        auto dlSync = [&j, &dlOk](void* dst, const void* src, size_t bytes,
                                  const char* what) {
            if (cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                cudaGetLastError();   // 清残留（防毒害后续消费者）
                dlOk = false;
                JMW_LOG_WARN("07-FiveChain",
                             "[fc:probe] idx={} 快照下载 {} 失败——该段弃件（宁缺勿错）",
                             j->idx, what);
            }
        };
        if (mr.d_matched_left && mr.d_matched_right) {
            sPr.matchL.resize(n);
            sPr.matchR.resize(n);
            dlSync(sPr.matchL.data(), mr.d_matched_left->ptr(),
                   sizeof(cv::Point2f) * n, "matchL");
            dlSync(sPr.matchR.data(), mr.d_matched_right->ptr(),
                   sizeof(cv::Point2f) * n, "matchR");
            if (dlOk && mr.d_matched_line_ids) {
                sPr.matchLine.resize(n);
                dlSync(sPr.matchLine.data(), mr.d_matched_line_ids->ptr(),
                       sizeof(int) * n, "matchLine");
            }
        }
    }
    j->prod.laserPoints3D = 0;
    if (mr.success && mr.matchedCount > 0) {
        h_.timeBegin();
        calib::LaserReconstructResult rr =
            reconGpu_->Execute(*mr.d_matched_left, *mr.d_matched_right,
                               *mr.d_matched_line_ids, h_.calib_.Q, cS_);
        h_.setStepOk(j->prod, "laser_reconstruct", rr.success);
        if (rr.success && rr.validCount > 0) {
            const int s2 = acquireEBlock();
            if (s2 >= 0) {
                j->eSlot = s2;
                const int n = std::min<int>(rr.validCount, eCapPts_);
                // 重建 Execute 内部计数回传后已同步——D2H 即刻安全；
                // E 块契约＝连续 xyz 浮点（融合只消费位置，与分体路径一致）
                cudaMemcpy(eBlocks_[static_cast<size_t>(s2)],
                           rr.d_points3d->ptr(),
                           sizeof(float) * 3ull * static_cast<unsigned>(n),
                           cudaMemcpyDeviceToHost);
                j->eCount = n;
                j->prod.laserPoints3D = n;   // 截断后实入 E 块口径（与分体一致）
                if (mr.matchedCount > eCapPts_)
                    eTruncPts_.fetch_add(mr.matchedCount - eCapPts_);
                // 飞线门 / 沿线连续性门需逐点线号（fullGpu 路线号在设备——按需 D2H）
                int* fgIds = nullptr;
                if ((j->eCount > 200 && linePlaneGateMm_ > 0) || (j->eCount > 0 && lineContinuityGate_)) {
                    zIdsScratch_.resize(static_cast<size_t>(n));
                    cudaMemcpy(zIdsScratch_.data(),
                               mr.d_matched_line_ids->ptr(),
                               sizeof(int) * static_cast<size_t>(n),
                               cudaMemcpyDeviceToHost);
                    fgIds = zIdsScratch_.data();
                }
                applyLaserQualityGates_(j, s2, fgIds);
                j->prod.laserPoints3D = j->eCount;
                // 【probe v2】命中帧激光 3D 快照（E 块已 D2H——纯宿主拷贝，门后口径）
                if (j->probeSnap && j->eCount > 0) {
                    const float* eb = eBlocks_[static_cast<size_t>(s2)];
                    jmw::probe::ProbeSnapshot& sPr = *j->probeSnap;
                    sPr.laser3d.resize(static_cast<size_t>(j->eCount));
                    for (int q = 0; q < j->eCount; ++q)
                        sPr.laser3d[static_cast<size_t>(q)] =
                            cv::Point3f(eb[3 * q], eb[3 * q + 1], eb[3 * q + 2]);
                }
            }
        } else if (!rr.success) {
            h_.fail("laser_reconstruct", j->prod,
                    "GPU 重建失败: " + rr.message);
        }
        h_.timeEnd("laser_reconstruct", j->prod, j->record, false);
        // 视差统计（host 小拷贝——口径与分体路径一致；rowResid 按构造恒 0）
        if (!h_.prodProfile_) {
            const size_t n = static_cast<size_t>(mr.matchedCount);
            hML_.resize(n);
            hMR_.resize(n);
            cudaMemcpy(hML_.data(), mr.d_matched_left->ptr(),
                       sizeof(cv::Point2f) * n, cudaMemcpyDeviceToHost);
            cudaMemcpy(hMR_.data(), mr.d_matched_right->ptr(),
                       sizeof(cv::Point2f) * n, cudaMemcpyDeviceToHost);
            hDisp_.resize(n);
            for (size_t i = 0; i < n; ++i)
                hDisp_[i] = static_cast<double>(hML_[i].x - hMR_[i].x);
            j->prod.rowResidMedPx = 0.0;
            j->prod.dispMedPx = medianOf(hDisp_);
        }
    }
    // 261207 T/V 管号诊断②（只记录、不改行为；JMW_FC_TVDIAG=1 开）：逐帧激光重建结果 rec 行
    //（匹配数、左右目提取的激光点数、三维点数、没出点的原因 why、门后点的深度分布）＋
    //「小匹配帧」的换表对照 oth2——管号贴错时错表通常配 0 对，偶尔配出极少量（真机
    // 10~42 点、沙盒约 30 对）：那正是「垂直于表面的几行噪点」。自纠偏只在当前表为 0 时
    // 才换表试，这类帧现有逻辑当成「管号对」直接用掉；此处仅诊断补一次对照。
    // ⚠ 必须放在重建与视差统计之后——匹配结果是算子内部缓冲的视图，再一次 Execute 会
    // 覆写；环槽在本函数末尾才放行，此时视图仍有效。why 由函数末尾仍在的量推出
    //（0 出点 1 读图失败 2 前段失败 3 缺温表 4 匹配算子失败 5 匹配 0 对 6 重建无产出
    // 7 质量门全拦）。
    static const bool tvDiagRec = [] {
        const char* e = getenv("JMW_FC_TVDIAG");
        return e != nullptr && e[0] == '1';
    }();
    // 诊断件不得影响产线：块内任何异常只告警一次（261208 真机回归——另一处诊断曾因异常把进程
    // 带崩）。换表对照若中途抛出，匹配器的温表停在另一张——下一帧首遍 Execute 前总会重设，无残留。
    if (tvDiagRec)
        try {
        const int rawTube = h_.src_->cycles[static_cast<size_t>(j->idx)].tubeIdx;
        // eff＝本帧匹配时实际用的管号。本帧若触发了自纠偏翻转，tubeFor 事后已是新值——
        // 那种帧本帧的点出自「另一张表」，按匹配时的管号记，真值才推得对
        const int eff = tvEffUsed;
        const bool flippedHere = eff >= 0 && tvPhase_.tubeFor(rawTube) != eff;
        const bool runnable = !j->readFail && j->front.success;
        const bool hasTable = eff >= 0 && static_cast<bool>(h_.tableFor(eff));
        const int m = j->prod.laserMatched;
        const int p = j->prod.laserPoints3D;
        // 换表对照的标量先取自本帧实际用的那次结果（oth2 的 Execute 会覆写内部状态）
        const int tl = mr.totalLeftPoints, tr = mr.totalRightPoints;
        const int seg = mr.trackTotal, dg = mr.dispGateDropped;
        int oth2 = -1;
        // 对照条件：小匹配帧，或「有匹配却没出点」的帧——错表不只会配出极少量（噪点行），
        // 也会配出大量过不了质量门的垃圾匹配（回放实证 98 帧：匹配上千、三维点 0）。
        // 不做对照就分不清「管号错」和「管号对但被门拦」，真值无从谈起。
        if (runnable && hasTable && tvRetryOn_ && !flippedHere && (eff == 0 || eff == 1)
            && m > 0 && (m <= kTvDiagSmallMatch || p <= 0)) {
            const int s = j->idx % iRingSlots_;
            const int nl = j->prod.interpL.interpCount;
            const int nr = j->prod.interpR.interpCount;
            cv::cuda::GpuMat vPL(iRingPtsL_[static_cast<size_t>(s)], cv::Rect(0, 0, nl, 1));
            cv::cuda::GpuMat vIL(iRingIdsL_[static_cast<size_t>(s)], cv::Rect(0, 0, nl, 1));
            cv::cuda::GpuMat vPR(iRingPtsR_[static_cast<size_t>(s)], cv::Rect(0, 0, nr, 1));
            cv::cuda::GpuMat vIR(iRingIdsR_[static_cast<size_t>(s)], cv::Rect(0, 0, nr, 1));
            int altSlot = 0;
            auto* mfAlt = matchFullFor_(eff ^ 1, altSlot);
            mfAlt->SetTempTable(h_.tableFor(eff ^ 1));
            mfAlt->SetCurrentTemperature(
                fcLaserTableTemp_(j->prod.temperature, h_.cfg_.runtime.nominalTemperature));
            oth2 = mfAlt->Execute(vPL, vIL, vPR, vIR, cS_).matchedCount;
        }
        int why = 0;
        if (p <= 0) {
            if (j->readFail) why = 1;
            else if (!j->front.success) why = 2;
            else if (!hasTable) why = 3;
            else if (!mr.success) why = 4;
            else if (m <= 0) why = 5;
            else if (j->eSlot < 0) why = 6;
            else why = 7;
        }
        float zMed = 0.f, zMin = 0.f, zMax = 0.f;   // E 块＝连续 xyz（门后口径）
        if (p > 0 && j->eSlot >= 0 && j->eCount > 0) {
            const float* eb = eBlocks_[static_cast<size_t>(j->eSlot)];
            tvZScratch_.clear();
            for (int q = 0; q < j->eCount; ++q) tvZScratch_.push_back(eb[3 * q + 2]);
            const size_t n = tvZScratch_.size();
            std::nth_element(tvZScratch_.begin(), tvZScratch_.begin() + static_cast<long>(n / 2),
                             tvZScratch_.end());
            zMed = tvZScratch_[n / 2];
            zMin = *std::min_element(tvZScratch_.begin(), tvZScratch_.end());
            zMax = *std::max_element(tvZScratch_.begin(), tvZScratch_.end());
        }
        JMW_LOG_INFO("07-FiveChain",
                     "[T/V诊断] rec idx={} eff={} m={} tl={} tr={} seg={} dg={} p={} why={} oth2={} "
                     "zmed={:.1f} zmin={:.1f} zmax={:.1f}",
                     j->idx, eff, m, tl, tr, seg, dg, p, why, oth2, zMed, zMin, zMax);
    } catch (const std::exception& e) {
        if (tvDiagErr_.fetch_add(1, std::memory_order_relaxed) == 0)
            JMW_LOG_WARN("07-FiveChain",
                         "[T/V诊断] 逐帧重建诊断出错，该诊断停用（仅告警一次）: {}", e.what());
    } catch (...) {
        if (tvDiagErr_.fetch_add(1, std::memory_order_relaxed) == 0)
            JMW_LOG_WARN("07-FiveChain", "[T/V诊断] 逐帧重建诊断出错，该诊断停用（仅告警一次）");
    }
    // 环槽放行（匹配已消费环槽数据——此后 1b 可覆写该槽）
    iRingDone_.store(j->idx);
    notifyGate_();
}

// ============================================================================
// CUDA链2：C∩E 按帧号到齐（定容环配对）→ hold 零上传弃 E / 成功帧上传＋融合
// → F（帧序产出）
// ============================================================================
// —— 261103 FC-EPAIR 成簇归因探针（fuseLoop 配对闸两侧到达时刻）——
static double epMsSince(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t).count();
}

void FiveChainExecutor::epairAggProbe_(std::chrono::steady_clock::time_point now) {
    if (epLastAgg_.time_since_epoch().count() == 0) { epLastAgg_ = now; return; }
    const double el = std::chrono::duration<double>(now - epLastAgg_).count();
    if (el < 5.0) return;
    const int n = static_cast<int>(std::min<uint64_t>(epLagN_, 300));
    if (n > 3) {
        int nE = 0;
        for (int i = 0; i < n; ++i) if (epLaterE_[i]) ++nE;
        double l[300];
        for (int i = 0; i < n; ++i) l[i] = epLagBuf_[i];
        std::sort(l, l + n);
        const int nr = static_cast<int>(std::min<uint64_t>(epRelN_, 300));
        double r[300];
        for (int i = 0; i < nr; ++i) r[i] = epRelBuf_[i];
        std::sort(r, r + nr);
        JMW_LOG_INFO("07-FiveChain",
            "[FC-EPAIR] {}帧: E侧后到 {}/{}（E后到＝登记路等融合路）| "
            "迟到滞后 p50={:.1f} p90={:.1f}ms | 放行间隔 p50={:.1f} p90={:.1f}ms",
            n, nE, n, l[n / 2], l[(n * 9) / 10],
            nr ? r[nr / 2] : 0.0, nr ? r[(nr * 9) / 10] : 0.0);
    }
    epLagN_ = 0;
    epRelN_ = 0;
    epLastAgg_ = now;
}

void FiveChainExecutor::fuseLoop() {
    jmw::census::setStage("fuse");
    // 261206 定位断档的恢复与补帧配置（config tracking_recovery；缺省全关＝原行为）
    recovery_ = Scanner::pipeline::fc::fcTrackingRecoveryOf(h_.cfg_.operators);
    gapBuf_.setMaxFrames(recovery_.gapFill ? recovery_.gapFillMaxFrames : 0);
    lastRegValid_ = false;
    lastRegIdx_ = -1;
    // 261103 FC-EPAIR 探针缓冲初始化（配对闸槽数）
    if (epTc_.empty()) {
        epTc_.resize(static_cast<size_t>(pendCap_));
        epTe_.resize(static_cast<size_t>(pendCap_));
        epHasC_.assign(static_cast<size_t>(pendCap_), 0);
        epHasE_.assign(static_cast<size_t>(pendCap_), 0);
    }
    // 【H1/H2·fuse 绑核＋优先级·2026-10-24】env JMW_FCPIN_FUSE=N：N=物理核号→
    // 绑该核 LP1＋THREAD_PRIORITY_HIGHEST（fcApplyPin 成对，仿 JMW_FCPIN_CH2
    // 模式；JMW_AFFINITY 设置时仍整体旁路）。针对：H1 优先级倒置（ch2(HIGHEST)
    // 阻塞等 fuse(NORMAL) 释放 E 块——吞吐被最低优先级线程兜底）＋H2 浮动落
    // 1b 兄弟核。不设＝现状浮动 NORMAL（默认等价现状）。
    // 回退：不设 env 即回浮动；彻底回退＝删本段。
    if (const char* e = getenv("JMW_FCPIN_FUSE")) {
        const int n = atoi(e);
        if (n >= 0) fcPinThreadLP(n, 1, "fc:fuse");
    }
    // 261205 稀疏融合即时落地：本帧融合入队（ExecuteDeferred 成功）时刻——超时判据。
    // 人工指令「开始帧不要等激光点数量够了再显示，后面出于效率的原因可以等」：
    // 原 P0-b 设计「下一融合帧 Finish 上一帧」下，孤立融合帧（配准断档后的单个
    // 成功帧）要等停机尾帧 Flush 才落地，主机侧融合点数一直为 0 → 显示推送全空
    //（真机 13:12/13:26 两趟「开扫只出标志点、关闭才蹦出激光点」实证）。
    // 超时窗 JMW_FC_FUSE_FLUSH_MS（缺省 100ms）：连续融合时下一帧远早于超时
    // 到达 → 仍走零阻塞滞后路径，效率不变。
    std::chrono::steady_clock::time_point fusePendingSince{};
    static const auto kFuseFlushWait = [] {
        const char* e = getenv("JMW_FC_FUSE_FLUSH_MS");
        return std::chrono::milliseconds(e ? std::max(0, atoi(e)) : 100);
    }();
    for (;;) {
        void* v = nullptr;
        // —— 261103 成簇归因 E 段配对闸探针（[FC-EPAIR]，5s 聚合）：
        //    chC_/chE_ 两通道逐帧到达时刻 → 放行时算「哪侧后到＋滞后 ms」——
        //    后到侧就是 3 帧成簇的制造者（等待＝它的迟到量）
        const auto tNow = std::chrono::steady_clock::now();
        if (chC_.tryPop(v)) {
            FcJob* jc = static_cast<FcJob*>(v);
            const size_t s2 = static_cast<size_t>(jc->idx) % static_cast<size_t>(pendCap_);
            pendC_[s2] = jc;
            epTc_[s2] = tNow; epHasC_[s2] = true;
        }
        if (chE_.tryPop(v)) {
            FcJob* je = static_cast<FcJob*>(v);
            const size_t s2 = static_cast<size_t>(je->idx) % static_cast<size_t>(pendCap_);
            pendE_[s2] = je;
            epTe_[s2] = tNow; epHasE_[s2] = true;
        }
        epairAggProbe_(tNow);
        // 【P0-b】滞后回收：上一帧起的 E 池槽，随上一帧 Finish 的流同步一并释放
        while (true) {
            const long long tp0 = steadyNs();   // 261205 停机计时诊断：单帧处理耗时
            const size_t slot = static_cast<size_t>(nextFuse_)
                % static_cast<size_t>(pendCap_);
            FcJob* j = pendC_[slot];
            FcJob* je = pendE_[slot];
            if (j == nullptr || je == nullptr || j->idx != nextFuse_
                || je->idx != nextFuse_)
                break;
            pendC_[slot] = nullptr;
            pendE_[slot] = nullptr;
            // 261211 弱地图重锚：本帧换了世界系——旧世界系的断档缓存作废（否则跟踪「恢复」
            // 时会把缓存帧按插值位姿补进新世界系），上一成功位姿锚点同弃
            if (j->prod.reanchored) {
                gapBuf_.reset();
                lastRegValid_ = false;
                reanchorFrames_.fetch_add(1, std::memory_order_relaxed);
            }
            // 261103 FC-EPAIR：本帧放行统计（两侧都有时间戳才算样本）
            if (epHasC_[slot] && epHasE_[slot]) {
                const double dC = epMsSince(epTc_[slot]);
                const double dE = epMsSince(epTe_[slot]);
                const bool eLater = dC > dE;   // C 等得久＝E 后到
                epLagBuf_[epLagN_ % 300] = eLater ? dC : dE;
                epLaterE_[epLagN_ % 300] = eLater;
                ++epLagN_;
                if (epLastRel_.time_since_epoch().count() != 0) {
                    const double gap = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - epLastRel_).count();
                    if (gap < 1000.0) epRelBuf_[epRelN_ % 300] = gap;
                    ++epRelN_;
                }
                epLastRel_ = std::chrono::steady_clock::now();
            }
            epHasC_[slot] = false;
            epHasE_[slot] = false;
            const std::string& rs = j->prod.regSource;
            // 【查BUG 2026-10-30】JMW_FC_FRAME_DUMPS=<dir>：融合前逐帧落 E 块
            // （相机系 xyz，宿主内存直写）＋R/T＋regSource（五链离面归因；默认关）。
            if (const char* fd2 = getenv("JMW_FC_FRAME_DUMPS")) {
                char dbuf[512];
                std::snprintf(dbuf, sizeof(dbuf), "%s/rt.csv", fd2);
                std::ofstream rt(dbuf, std::ios::app);
                if (rt)
                    rt << j->idx << ',' << rs << ','
                       << j->prod.R[0] << ',' << j->prod.R[1] << ','
                       << j->prod.R[2] << ',' << j->prod.R[3] << ','
                       << j->prod.R[4] << ',' << j->prod.R[5] << ','
                       << j->prod.R[6] << ',' << j->prod.R[7] << ','
                       << j->prod.R[8] << ',' << j->prod.T[0] << ','
                       << j->prod.T[1] << ',' << j->prod.T[2] << '\n';
                if (j->eCount > 0 && j->eSlot >= 0) {
                    std::snprintf(dbuf, sizeof(dbuf), "%s/f%03d.ply", fd2, j->idx);
                    std::ofstream ply(dbuf);
                    const float* eb = eBlocks_[static_cast<size_t>(j->eSlot)];
                    ply << "ply\nformat ascii 1.0\nelement vertex " << j->eCount
                        << "\nproperty float x\nproperty float y\n"
                        << "property float z\nend_header\n" << std::fixed
                        << std::setprecision(3);
                    for (int q = 0; q < j->eCount; ++q)
                        ply << eb[3 * q] << ' ' << eb[3 * q + 1] << ' '
                            << eb[3 * q + 2] << '\n';
                }
            }
            // 【probe v2】E 段钩子（快照制）：probe 开时逐帧 rt 行；命中帧消费
            // 产出线程快照落盘全套（纯宿主读写零 CUDA——GPU 视图过期问题由
            // 快照根治）；落盘后即释放快照（诊断件内存界＝命中帧快照全集峰值）
            if (probe_ != nullptr) {
                probe_->appendRt(j->idx, j->prod);
                if (j->probeSnap) {
                    probe_->maybeDump(j->idx, j->prod, *j->probeSnap);
                    j->probeSnap.reset();
                } else if (probe_->hit(j->idx)) {
                    // 【S-1】命中帧却无快照＝读帧失败墓碑帧（readFail 在
                    // probeSnapEnsure_ 之前直通，快照从未建成）——不告警则该帧
                    // cycle 目录静默缺失，用户无从对因；显式提示（hit() 已 public）
                    JMW_LOG_WARN("07-FiveChain",
                                 "[fc:probe] idx={} 命中帧无快照（读帧失败墓碑帧）"
                                 "——该帧 cycle 目录将缺失",
                                 j->idx);
                }
            }
            // —— 261206 激光重放原料＋断档补帧（config tracking_recovery；全缺省关＝原行为）——
            const float* eb = (j->eSlot >= 0 && j->eCount > 0)
                                  ? eBlocks_[static_cast<size_t>(j->eSlot)] : nullptr;
            const bool regOk = h_.cfg_.fivechain.holdSkip == 0
                               && (rs == "first" || rs == "flow" || rs == "fuse");
            if (eb != nullptr && recovery_.laserReplay) {
                // CycleProductsCompat::laserXyzHost 原设计「fuseLoop 在 E 块释放前拷出」——五链
                // 此前漏接（恒空 → 关闭会话的激光重放恒不产出）。本线程写、chF_ push 之后
                // collector 才读（通道定序，无竞争）；collector 侧 obs_.push 照旧消费
                j->prod.laserXyzHost.assign(eb, eb + 3ull * static_cast<unsigned long long>(j->eCount));
                laserCachedFrames_.fetch_add(1, std::memory_order_relaxed);
            }
            if (recovery_.gapFill) {
                const auto fid = j->prod.metaValid ? j->prod.metaFrameId
                                                   : static_cast<uint64_t>(j->idx);
                if (regOk) {
                    // 跟踪恢复：缓存里的断档帧按插值位姿补融合，然后本帧照常融合
                    if (!gapBuf_.broken() && !gapBuf_.frames().empty()) {
                        if (lastRegValid_) {
                            fillGapFrames_(j->prod, j->idx);
                        } else {
                            gapDropSegs_.fetch_add(1, std::memory_order_relaxed);   // 没有插值起点
                        }
                    }
                    gapBuf_.reset();
                    lastRegR_ = cv::Matx33d(j->prod.R);
                    lastRegT_ = cv::Vec3d(j->prod.T[0], j->prod.T[1], j->prod.T[2]);
                    lastRegIdx_ = j->idx;
                    lastRegValid_ = true;
                } else if (eb != nullptr) {
                    // 断档帧（位姿过期不融合）：有激光点就先进缓存，等跟踪恢复后补。
                    // 断档长短按距上一次配准成功的帧数判（真机实证：隔 179 帧的断档里只有 2 帧
                    // 有激光点，按缓存条数算会被当成短断档）
                    const bool wasBroken = gapBuf_.broken();
                    if (!wasBroken && !gapBuf_.add(fid, j->idx, eb, j->eCount, lastRegIdx_)) {
                        gapDropSegs_.fetch_add(1, std::memory_order_relaxed);
                        JMW_LOG_INFO("07-FiveChain",
                            "[FC-GAPFILL] 断档超过 {} 帧——本段不补（这段时间的运动未知，"
                            "插值位姿不可信）：丢弃已缓存并停止缓存，直到跟踪恢复",
                            recovery_.gapFillMaxFrames);
                    }
                }
            }
            // 【P5】holdSkip 演练：全部帧按 hold 处理（零上传弃 E 路径验证）
            bool zgGatePass = true;
            if (zgGateOn_ && (rs == "flow" || rs == "fuse")) {
                const double rmsLimit = zgGateRmsMm_ * static_cast<double>(zgGateRmsMult_);
                const bool okMatched = (j->prod.regMatched >= zgGateMinMarkers_);
                const bool okRms = (j->prod.flowRmseDiag < 0.0 || j->prod.flowRmseDiag <= rmsLimit);
                if (!okMatched || !okRms) {
                    zgGatePass = false;
                    zgGateBlocked_.fetch_add(1, std::memory_order_relaxed);
                }
            }
            const bool fused = h_.cfg_.fivechain.holdSkip == 0
                               && (rs == "first" || rs == "flow" || rs == "fuse")
                               && zgGatePass
                               && j->eCount > 0 && j->eSlot >= 0;
            if (fused) {
                const long long fzA = steadyNs();
                // 261212 实时三角面预览异步抄送（满丢不反压；未注册＝零开销）
                if (liveMeshSink_) {
                    liveMeshSink_(j->idx, eBlocks_[static_cast<size_t>(j->eSlot)],
                                  j->eCount, j->prod.R, j->prod.T);
                }
                const long long fzB = steadyNs();
                // 261212 Z4 在线 TSDF 融合旁路（operators.zg_online_fusion.enabled=true）
                if (zgOnlineFuseOn_ && zgOnlinePf_) {
                    const float* eb = eBlocks_[static_cast<size_t>(j->eSlot)];
                    const int np = j->eCount;
                    zgOnlinePtsBuf_.resize(static_cast<size_t>(np) * 3);
                    for (int qi = 0; qi < np; ++qi) {
                        zgOnlinePtsBuf_[3 * qi + 0] = eb[3 * qi + 0];
                        zgOnlinePtsBuf_[3 * qi + 1] = eb[3 * qi + 1];
                        zgOnlinePtsBuf_[3 * qi + 2] = -eb[3 * qi + 2];  // OpenCV → ZG
                    }
                    double Rz[9], tz[3];
                    zg::conjugatePoseToZg(j->prod.R, j->prod.T, Rz, tz);
                    const double pose16[16] = {
                        Rz[0], Rz[1], Rz[2], tz[0],
                        Rz[3], Rz[4], Rz[5], tz[1],
                        Rz[6], Rz[7], Rz[8], tz[2],
                        0.0,   0.0,   0.0,   1.0
                    };
                    if (zgOnlinePf_->InsertFrames(zgOnlinePtsBuf_.data(), np, pose16) > 0) {
                        zgOnlineFusedFrames_.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                const long long t0 = steadyNs();
                h_.timeBegin();
                // 【P0-b】滞后记账：先落地上一帧的 Finish（同步近似零等待——
                // 距其入队已过一整帧），再本帧 Deferred（零阻塞发射）。
                if (fusePending_) {
                    const long long tfp0 = steadyNs();   // 261205 停机计时诊断
                    auto prev = h_.voxelFuseOp_->Finish();
                    pubFzFinUs_.store((steadyNs() - tfp0) / 1000, std::memory_order_relaxed);
                    setFusePending_(false);
                    tsdfFinishIfPending_();   // 261221 数据 TSDF：同点落地（流已被上面同步）
                    if (steadyNs() - tfp0 > 200000000LL)
                        JMW_LOG_WARN("07-FiveChain",
                            "[FC-STOP] 循环内 Finish（帧 {} 的滞后读）耗时 {:.0f} ms "
                            "success={} rehash={} rehashMs={:.1f}",
                            j->idx, static_cast<double>(steadyNs() - tfp0) / 1000000.0,
                            prev.success ? 1 : 0, prev.rehashHappened ? 1 : 0,
                            prev.rehashTimeMs);
                    if (prev.success) accountFuseResult_(prev);
                    if (prev.success) h_.noteFusedFinished();   // 261205 视线法线记账（只记相机位置）
                    // Finish 已同步整条 fS_ 流 → 在飞 E 槽的 H2D 全部落定，批量回收
                    drainPendingERelease_();
                }
                const long long fzC = steadyNs();
                const int eSlot = j->eSlot;
                cv::cuda::GpuMat view;
                if (eZero_) {
                    // 【N-4·实验臂（默认关，见 :296 注释）】零拷贝：mapped 设备指
                    // 针直入 fuse（参数块 d_inputXyz 每帧现写当帧指针——:596 曾误
                    // 传建图帧旧指针＝根因②，2026-10-30 已修）；无 H2D。E 块回收
                    // 协议：Finish 同步＝内核完成后才回收（复用必经 release→
                    // acquire 环）——该协议经 2026-10-30 多轮审核确认对"当帧槽"
                    // 防护完好；零拷贝臂残余风险在"正确性依赖此推理成立"本身，
                    // 默认关即为此（拷贝路径构造性隔离）
                    view = cv::cuda::GpuMat(
                        1, j->eCount, CV_32FC3,
                        eDevBlocks_[static_cast<size_t>(eSlot)]);
                } else {
                    view = d_pts_(cv::Rect(0, 0, j->eCount, 1));
                    cudaMemcpyAsync(view.ptr(),
                                    eBlocks_[static_cast<size_t>(eSlot)],
                                    sizeof(float) * 3ull * static_cast<unsigned>(j->eCount),
                                    cudaMemcpyHostToDevice,
                                    cv::cuda::StreamAccessor::getStream(fS_));
                }
                // 【P0-b】E 块生命周期移交 pendingERelease_：下一帧 Finish() 同步
                // 整条 fS_ 流，届时本帧 H2D/内核读必然完成——零事件零额外 API 批量回收
                pendingERelease_.push_back(eSlot);
                j->eSlot = -1;   // 已移交，走通用回收路径之外
                const long long tExe0 = steadyNs();   // 261205 停机计时诊断
                auto res = h_.voxelFuseOp_->ExecuteDeferred(
                    view, cv::Matx33d(j->prod.R),
                    cv::Vec3d(j->prod.T[0], j->prod.T[1], j->prod.T[2]), fS_);
                pubFzExeUs_.store((steadyNs() - tExe0) / 1000, std::memory_order_relaxed);
                if (!res.success) {
                    fS_.waitForCompletion();   // 防御：排干后批量回收
                    drainPendingERelease_();
                    std::cout << "[fc:fuse] ExecuteDeferred 失败: " << res.message << std::endl;
                } else {
                    // 261221 二期步骤 2：数据 TSDF 同帧、同位姿、同流喂入——在首点算子的图捕获窗口之外
                    //（其 ExecuteDeferred 已返回），同一 fS_ 上排在首点核之后；view 在下一次 Finish 前有效
                    if (h_.tsdfOp_) {
                        auto rt = h_.tsdfOp_->ExecuteDeferred(view, cv::Matx33d(j->prod.R),
                                                              cv::Vec3d(j->prod.T[0], j->prod.T[1], j->prod.T[2]), fS_);
                        h_.tsdfPending_ = rt.success;
                        if (!rt.success)
                            JMW_LOG_WARN("07-FiveChain", "[FC-TSDF] 数据 TSDF ExecuteDeferred 失败: {}", rt.message);
                    }
                    setFusePending_(true);
                    fusePendingSince = std::chrono::steady_clock::now();   // 261205 超时落地计时起点
                    h_.noteFusedEnqueue(j->prod.T);   // 261205 视线法线记账（只记本帧位姿）
                }
                h_.timeEnd("accumulate_global_laser", j->prod, j->record, false);
                if (metricsOn_ && recs_)
                    recs_[static_cast<size_t>(j->idx)].v[kFcWallFuse]
                        .store((steadyNs() - t0) / 1000, std::memory_order_relaxed);   // us
                // 261212 融合段细分（仅实时无 recs_ 时累计，供 [FC-FUSE] 每 2s 汇总）
                if (!recs_) {
                    const long long fzD = steadyNs();
                    rtFzSumUs_[0] += (fzB - fzA) / 1000; rtFzMaxUs_[0] = std::max(rtFzMaxUs_[0], (fzB - fzA) / 1000); ++rtFzCnt_[0];
                    rtFzSumUs_[1] += (fzC - fzB) / 1000; rtFzMaxUs_[1] = std::max(rtFzMaxUs_[1], (fzC - fzB) / 1000); ++rtFzCnt_[1];
                    rtFzSumUs_[2] += (fzD - fzC) / 1000; rtFzMaxUs_[2] = std::max(rtFzMaxUs_[2], (fzD - fzC) / 1000); ++rtFzCnt_[2];
                }
            }
            if (j->eSlot >= 0) {
                releaseEBlock(j->eSlot);   // 未融合帧无 H2D，直接回收
                j->eSlot = -1;
            }
            const long long tPush = steadyNs();
            j->stUs[7] = (tPush - tp0) / 1000;
            chF_.push(j);
            if (steadyNs() - tp0 > 200000000LL)
                JMW_LOG_WARN("07-FiveChain",
                    "[FC-STOP] fuse 单帧处理耗时 {:.0f} ms（帧 {} fused={} 其中 chF_.push 等待 {:.0f} ms）",
                    static_cast<double>(tPush - tp0) / 1000000.0, j->idx, fused ? 1 : 0,
                    static_cast<double>(steadyNs() - tPush) / 1000000.0);
            chCount_[7].fetch_add(1);
            ++nextFuse_;
        }
        if (nextFuse_ >= totalCycles_) break;
        if (stop_.load()) {
            // 261205 停机计时诊断：退出循环时刻（对照 stop 请求时刻——差值＝线程
            // 从收到停止到退出循环的耗时）
            JMW_LOG_INFO("07-FiveChain", "[FC-STOP] fuse 线程退出循环 nextFuse_={} pending={}",
                         nextFuse_, fusePending_ ? 1 : 0);
            break;
        }
        // 未到齐：轮询等待任一通道（1ms——PairGate 简化版）
        bool got = chC_.popFor(v, 1);
        if (got) {
            FcJob* jc = static_cast<FcJob*>(v);
            pendC_[static_cast<size_t>(jc->idx) % static_cast<size_t>(pendCap_)] = jc;
        }
        got = chE_.popFor(v, 1);
        if (got) {
            FcJob* je = static_cast<FcJob*>(v);
            pendE_[static_cast<size_t>(je->idx) % static_cast<size_t>(pendCap_)] = je;
        }
        if (chC_.closed() && chE_.closed() && !got) {
            // 【261205 根因修复】正常停机先判：requestStop 关通道时本线程多半正停在
            // 上方 popFor 里，醒来直接落到这里——原码不查 stop_ 即进「协议破损」
            // 核对，其 for 扫到 totalCycles_（实时会话＝INT_MAX）：管道空时从
            // nextFuse_ 空循环到 21 亿（≈4s）才判无待处理帧＝每次停机白等 4s
            //（离线 8/8 轮复现 4.0x s）。真机第二趟会话即在此窗口内被界面停止
            // 另一线程 pipeline_.reset() 拆掉在停对象 → fuse 线程尾帧 Finish 访问
            // 已销毁融合算子（读 null+0xC）崩溃。停机不是协议破损，直接退出。
            if (stop_.load()) {
                JMW_LOG_INFO("07-FiveChain", "[FC-STOP] fuse 线程退出循环(停机) nextFuse_={}",
                             nextFuse_);
                break;
            }
            // 协议破损核对（非停机的通道关闭＝上游提前退出）：只查定容环里仍在飞
            // 的槽（下标 ≥ nextFuse_），O(pendCap_)——不再扫到 totalCycles_
            bool anyPend = false;
            for (size_t s = 0; s < pendC_.size(); ++s) {
                const FcJob* pc = pendC_[s];
                const FcJob* pe = pendE_[s];
                if ((pc != nullptr && pc->idx >= nextFuse_)
                    || (pe != nullptr && pe->idx >= nextFuse_)) {
                    anyPend = true;
                    break;
                }
            }
            if (!anyPend) {
                std::cerr << "[fc:fuse] 协议破损：通道排空而 nextFuse_=" << nextFuse_
                          << " < total=" << totalCycles_ << std::endl;
                break;
            }
        }
        // 261205 稀疏融合即时落地：融合帧入队后超时窗内没有下一融合帧跟上（配准
        // 断档/孤立成功帧）——就地 Finish 把本帧落到主机侧（同步近似零等待：内核
        // 早已完成），显示推送才看得到。记账三步与上方滞后落地分支同口径。
        if (fusePending_
            && std::chrono::steady_clock::now() - fusePendingSince >= kFuseFlushWait) {
            const long long tf0 = steadyNs();
            auto res = h_.voxelFuseOp_->Finish();
            setFusePending_(false);
            tsdfFinishIfPending_();   // 261221 数据 TSDF：同点落地
            if (steadyNs() - tf0 > 200000000LL)
                JMW_LOG_WARN("07-FiveChain",
                    "[FC-FUSEFLUSH] 超时落地 Finish 耗时 {:.0f} ms（success={} input={} voxel={} msg={}）",
                    static_cast<double>(steadyNs() - tf0) / 1000000.0,
                    res.success ? 1 : 0, res.inputCount, res.totalVoxelCount, res.message);
            if (res.success) accountFuseResult_(res);
            if (res.success) h_.noteFusedFinished();
            drainPendingERelease_();
        }
    }
    // 【P0-b·尾帧 Flush】末帧 Finish 无 N+1 帧触发——显式落地保账本闭合
    // （Σinput==ΣlaserPoints3D 等断言依赖），并强制回收全部在飞 E 槽。
    if (fusePending_) {
        const long long tf0 = steadyNs();   // 261205 停机计时诊断
        auto last = h_.voxelFuseOp_->Finish();
        setFusePending_(false);
        tsdfFinishIfPending_();   // 261221 数据 TSDF：同点落地
        const long long tfMs = (steadyNs() - tf0) / 1000000;
        if (tfMs > 200)
            JMW_LOG_WARN("07-FiveChain",
                "[FC-STOP] 尾帧 Finish 耗时 {} ms（success={} input={} voxel={} new={} "
                "rehash={} rehashMs={:.1f} opTotalMs={:.1f} msg={}",
                static_cast<long>(tfMs), last.success ? 1 : 0, last.inputCount,
                last.totalVoxelCount, last.newVoxelCount, last.rehashHappened ? 1 : 0,
                last.rehashTimeMs, last.totalTimeMs, last.message);
        if (last.success) accountFuseResult_(last);
        if (last.success) h_.noteFusedFinished();   // 261205 视线法线记账（尾帧 Flush 同口径）
    }
    drainPendingERelease_();
    chF_.close();
    // 261206 断档补帧／激光重放原料：会话合计留痕（开关全关时不出线）
    if (recovery_.gapFill || recovery_.laserReplay) {
        if (!gapBuf_.frames().empty())
            JMW_LOG_INFO("07-FiveChain",
                "[FC-GAPFILL] 停机时缓存里还有 {} 帧断档激光帧未补（没有等到跟踪恢复）",
                gapBuf_.size());
        gapBuf_.reset();
        JMW_LOG_WARN("07-FiveChain",
            "[FC-GAPFILL] 会话合计：断档补帧 {} 帧 {} 点｜断档过长放弃 {} 段｜运动门放弃 {} 段｜激光重放原料 {} 帧",
            gapFillFrames_.load(std::memory_order_relaxed), gapFillPts_.load(std::memory_order_relaxed),
            gapDropSegs_.load(std::memory_order_relaxed),
            gapDropMotionSegs_.load(std::memory_order_relaxed),
            laserCachedFrames_.load(std::memory_order_relaxed));
    }
    if (const long long nRa = reanchorFrames_.load(std::memory_order_relaxed))
        JMW_LOG_WARN("07-FiveChain",
            "[FC-REANCHOR] 融合线程会话合计：弱地图重锚 {} 次（每次丢弃旧世界系的断档缓存）", nRa);
    JMW_LOG_INFO("07-FiveChain", "[FC-STOP] fuse 线程函数返回");   // 261205 停机计时诊断
}

// ============================================================================
// 261206 断档补帧（config tracking_recovery.gapFill）——fuse 线程私有。
// 背景（21:11 真机趟）：定位断档占 58% 的时间，断档期间的激光帧因「位姿过期」整帧丢弃
//（62% 激光点），跟踪恢复后新的激光片与断前的接不上。补帧＝断档期间有激光点的帧先进
// 缓存，恢复时按「上一配准成功位姿 → 本次配准成功位姿」的插值位姿补融合；断档超过上限
// 整段放弃（运动未知）。插值假设这段时间近似匀速——短断档成立，长断档不成立。
// ============================================================================
bool FiveChainExecutor::fusePointsNow_(const float* xyz, int n, const cv::Matx33d& R,
                                       const cv::Vec3d& T) {
    if (xyz == nullptr || n <= 0) return false;
    if (fusePending_) {   // 与常规路径同口径：先落地上一在飞帧，再入队本帧（中转区 d_pts_ 复用）
        auto prev = h_.voxelFuseOp_->Finish();
        setFusePending_(false);
        tsdfFinishIfPending_();   // 261221 数据 TSDF：同点落地
        if (prev.success) accountFuseResult_(prev);
        if (prev.success) h_.noteFusedFinished();
        drainPendingERelease_();
    }
    cv::cuda::GpuMat view = d_pts_(cv::Rect(0, 0, n, 1));
    // 缓存是普通宿主内存：调用返回即已拷走（源缓冲此后可释放）；下一帧入队前必先 Finish 本帧
    if (cudaMemcpyAsync(view.ptr(), xyz, sizeof(float) * 3ull * static_cast<unsigned long long>(n),
                        cudaMemcpyHostToDevice,
                        cv::cuda::StreamAccessor::getStream(fS_)) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    auto res = h_.voxelFuseOp_->ExecuteDeferred(view, R, T, fS_);
    if (!res.success) {
        fS_.waitForCompletion();
        return false;
    }
    // 261221 二期步骤 2：补帧同样进数据 TSDF（插值位姿；与 liveMeshSink_ 抄送同口径）
    if (h_.tsdfOp_) {
        auto rt = h_.tsdfOp_->ExecuteDeferred(view, R, T, fS_);
        h_.tsdfPending_ = rt.success;
        if (!rt.success)
            JMW_LOG_WARN("07-FiveChain", "[FC-TSDF] 数据 TSDF ExecuteDeferred 失败（补帧）: {}", rt.message);
    }
    setFusePending_(true);
    h_.noteFusedEnqueue(T.val);   // 261205 视线法线记账（补帧用插值位姿的光心）
    return true;
}

void FiveChainExecutor::fillGapFrames_(CycleProducts& cur, int curIdx) {
    const auto al = gapBuf_.alphas(lastRegIdx_, curIdx);
    const auto& frames = gapBuf_.frames();
    if (al.empty() || frames.empty()) return;
    const cv::Matx33d R1(cur.R);
    const cv::Vec3d T1(cur.T[0], cur.T[1], cur.T[2]);
    // 261206 补帧运动门：补帧位姿是「上一配准成功 → 本次配准成功」的直线插值，只在两端
    // 运动不大时可信（真机趟 3：两端旋转 ≥2° 的断档孤立点 27%~55%、<2° 2.2%；平移
    // ≥30mm 58%）。超限整段不补——放进去的就是偏离工件表面的噪点（人工删掉的 17.6 万点
    // 与之同量级）。调用方随后 gapBuf_.reset()
    const auto mo = Scanner::pipeline::fc::fcGapMotionOf(lastRegR_, lastRegT_, R1, T1);
    if (!Scanner::pipeline::fc::fcGapFillMotionOk(mo, recovery_)) {
        long long pts = 0;
        for (const auto& f : frames) pts += static_cast<long long>(f.xyz.size() / 3);
        gapDropMotionSegs_.fetch_add(1, std::memory_order_relaxed);
        JMW_LOG_WARN("07-FiveChain",
            "[FC-GAPFILL] 断档放弃：两端位姿相对运动过大（旋转 {:.1f}°／平移 {:.1f}mm，"
            "上限 {:.1f}°／{:.1f}mm）——帧 {}~{} 共 {} 帧 {} 点不补（直线插值不可信）",
            mo.rotDeg, mo.transMm, recovery_.gapFillMaxRotDeg, recovery_.gapFillMaxTransMm,
            frames.front().idx, frames.back().idx, frames.size(), pts);
        return;
    }
    long long okFrames = 0, okPts = 0;
    for (size_t i = 0; i < frames.size() && i < al.size(); ++i) {
        cv::Matx33d R;
        cv::Vec3d T;
        Scanner::pipeline::fc::fcInterpPose(lastRegR_, lastRegT_, R1, T1, al[i], R, T);
        const int n = static_cast<int>(frames[i].xyz.size() / 3);
        if (!fusePointsNow_(frames[i].xyz.data(), n, R, T)) break;
        // 261212 P18：断档补帧同步抄送给实时三角面预览（补回 ~30% 遗漏帧，消除扫过缺片）
        if (liveMeshSink_ && n > 0) {
            const double R9[9] = {R(0,0), R(0,1), R(0,2),
                                  R(1,0), R(1,1), R(1,2),
                                  R(2,0), R(2,1), R(2,2)};
            const double T3[3] = {T[0], T[1], T[2]};
            liveMeshSink_(frames[i].idx, frames[i].xyz.data(), n, R9, T3);
        }
        ++okFrames;
        okPts += n;
        // 重放原料：该帧在观测累加器里改用插值位姿并计入重放（关闭会话时全局优化把它当
        // 不信任帧——位姿由前后信任帧的修正插值得到，插值初值正是这里的补帧位姿）
        if (recovery_.laserReplay) h_.noteGapFilled(frames[i].frameId, R, T);
    }
    gapFillFrames_.fetch_add(okFrames, std::memory_order_relaxed);
    gapFillPts_.fetch_add(okPts, std::memory_order_relaxed);
    JMW_LOG_WARN("07-FiveChain",
        "[FC-GAPFILL] 断档补帧：帧 {}~{} 共 {} 帧 {} 点，按上一配准成功帧 {} → 本次成功帧 {} "
        "的插值位姿补融合{}",
        frames.front().idx, frames.back().idx, okFrames, okPts, lastRegIdx_, curIdx,
        (okFrames < static_cast<long long>(frames.size())) ? "（部分帧融合入队失败，已停）" : "");
}

// ============================================================================
// 【P0-b】融合滞后记账 + E 块滞后回收
// ============================================================================
void FiveChainExecutor::accountFuseResult_(
    const calib::LaserCloudFuseCudaResult& res) {
    h_.fuseInputTotal_ += static_cast<size_t>(res.inputCount);
    ++h_.fuseFrameCount_;
    if (res.rehashHappened) {
        ++h_.fuseRehashCount_;
        std::cout << "[fc:fuse] rehash → " << res.hashCapacity
                  << " 槽 耗时 " << res.rehashTimeMs << "ms" << std::endl;
    }
    if (static_cast<double>(res.totalVoxelCount) >
        h_.cfg_.fivechain.voxelLoadFactor
            * static_cast<double>(res.hashCapacity))
        ++h_.fuseOverloadCount_;
}

// ----------------------------------------------------------------------------
// 261221 二期步骤 2：数据 TSDF 帧落地（四处首点 Finish 之后同点调用）。首点 Finish 已同步整条 fS_
//（含本算子排在首点核之后的积分核），这里只读 pinned 计数＋按需降档，不再等待。
// 降档/表满只在 Finish 内判定（融合线程私有），采集线程的提取与之经算子内互斥隔离。
// ----------------------------------------------------------------------------
void FiveChainExecutor::tsdfFinishIfPending_() {
    if (!h_.tsdfOp_ || !h_.tsdfPending_) return;
    const auto rt = h_.tsdfOp_->Finish();
    h_.tsdfPending_ = false;
    if (!rt.success) return;
    if (rt.regridHappened)
        JMW_LOG_WARN("07-FiveChain", "[FC-TSDF] 数据 TSDF 降档 → 格长 {}mm（占用 {} 槽）：扫描中点云此后按较粗格长出快照",
                     rt.voxelSizeAfter, rt.slotCountInUse);
    if (rt.tableFull) {
        if (!tsdfFullWarned_) {
            tsdfFullWarned_ = true;
            JMW_LOG_WARN("07-FiveChain", "[FC-TSDF] 数据 TSDF 表已满（格长 {}mm，占用 {} 槽）：扫描中点云停止增长；"
                                          "终版点云不受影响（收工有定档）", rt.voxelSizeAfter, rt.slotCountInUse);
        }
    } else {
        tsdfFullWarned_ = false;   // 降档/擦除后退出表满 → 再次满时再记一次
    }
}

void FiveChainExecutor::drainPendingERelease_() {
    while (!pendingERelease_.empty()) {
        releaseEBlock(pendingERelease_.front());
        pendingERelease_.pop_front();
    }
}

// ============================================================================
// E 锁页池
// ============================================================================
int FiveChainExecutor::acquireEBlock() {
    std::unique_lock<std::mutex> lk(eMtx_);
    eCv_.wait(lk, [&] { return !eFree_.empty() || stop_.load(); });
    if (eFree_.empty()) return -1;   // 【R3-F5】stop 兜底：-1＝未获取（防槽0双持有/重复归还）
    const int s = eFree_.back();
    eFree_.pop_back();
    return s;
}

void FiveChainExecutor::releaseEBlock(int s) {
    {
        std::lock_guard<std::mutex> lk(eMtx_);
        eFree_.push_back(s);
    }
    eCv_.notify_all();
}

// ============================================================================
// collect — 主线程按帧序收割（F 由 nextFuse_ 保证帧序）；收割后 Job 归还池
// ============================================================================
bool FiveChainExecutor::collect(int curIdx, CycleProducts& out, std::string& err) {
    const long long tEnter = steadyNs();
    const long long callerGapUs =
        (rtPrevCollectExitNs_ > 0) ? (tEnter - rtPrevCollectExitNs_) / 1000 : -1;
    void* v = nullptr;
    if (!chF_.pop(v)) {
        err = "fivechain: F 通道关闭且空（frame=" + std::to_string(curIdx) + "）";
        return false;
    }
    const long long tAfterPop = steadyNs();
    const long long popFUs = (tAfterPop - tEnter) / 1000;
    FcJob* j = static_cast<FcJob*>(v);
    if (j->idx != curIdx) {
        err = "fivechain: F 帧序错乱 want=" + std::to_string(curIdx)
              + " got=" + std::to_string(j->idx);
        return false;
    }
    err = j->err;
    out = std::move(j->prod);
    if (!recs_) {
        if (rtStatWinStartNs_ == 0) rtStatWinStartNs_ = tAfterPop;
        ++rtStatN_;
        for (int k = 0; k < 8; ++k) {
            const long long u = j->stUs[k];
            if (u >= 0) {
                rtStSumUs_[k] += u;
                if (u > rtStMaxUs_[k]) rtStMaxUs_[k] = u;
                ++rtStCnt_[k];
            }
        }
        for (int k = 0; k < 10; ++k) {
            const long long u = j->st1bUs[k];
            if (u >= 0) {
                rt1bSumUs_[k] += u;
                if (u > rt1bMaxUs_[k]) rt1bMaxUs_[k] = u;
                ++rt1bCnt_[k];
            }
        }
        rtStSumUs_[8] += popFUs;
        if (popFUs > rtStMaxUs_[8]) rtStMaxUs_[8] = popFUs;
        ++rtStCnt_[8];
        if (callerGapUs >= 0) {
            rtStSumUs_[9] += callerGapUs;
            if (callerGapUs > rtStMaxUs_[9]) rtStMaxUs_[9] = callerGapUs;
            ++rtStCnt_[9];
        }
        const long long elapsedNs = tAfterPop - rtStatWinStartNs_;
        if (elapsedNs >= 2000000000LL) {
            const double sec = static_cast<double>(elapsedNs) / 1e9;
            const double fps = static_cast<double>(rtStatN_) / sec;
            auto avgMs = [&](int k) -> double {
                return rtStCnt_[k] > 0
                    ? (static_cast<double>(rtStSumUs_[k]) / static_cast<double>(rtStCnt_[k])) / 1000.0
                    : -1.0;
            };
            auto maxMs = [&](int k) -> double {
                return rtStCnt_[k] > 0 ? static_cast<double>(rtStMaxUs_[k]) / 1000.0 : -1.0;
            };
            auto avg1b = [&](int k) -> double {
                return rt1bCnt_[k] > 0
                    ? (static_cast<double>(rt1bSumUs_[k]) / static_cast<double>(rt1bCnt_[k])) / 1000.0
                    : -1.0;
            };
            auto max1b = [&](int k) -> double {
                return rt1bCnt_[k] > 0 ? static_cast<double>(rt1bMaxUs_[k]) / 1000.0 : -1.0;
            };
            int aSum = 0;
            for (const auto& q : aQs_) aSum += q->size();
            JMW_LOG_INFO("07-FiveChain",
                "[FC-STAGE] {:.1f}s n={} ({:.1f}fps) avgMs[max]: "
                "rd={:.1f}[{:.0f}] upl={:.1f}[{:.0f}] 1a={:.1f}[{:.0f}] 1b={:.1f}[{:.0f}] "
                "mk={:.1f}[{:.0f}] reg={:.1f}[{:.0f}] ch2={:.1f}[{:.0f}] fuse={:.1f}[{:.0f}] "
                "| popF={:.1f}[{:.0f}] caller={:.1f}[{:.0f}] "
                "| q(rd/gpu/1ab/A/B/C/D/E/F)={}/{}/{}/{}/{}/{}/{}/{}/{} inf={}/{}",
                sec, rtStatN_, fps,
                avgMs(0), maxMs(0), avgMs(1), maxMs(1), avgMs(2), maxMs(2), avgMs(3), maxMs(3),
                avgMs(4), maxMs(4), avgMs(5), maxMs(5), avgMs(6), maxMs(6), avgMs(7), maxMs(7),
                avgMs(8), maxMs(8), avgMs(9), maxMs(9),
                chRead_.size(), chGpu_.size(), ch1ab_.size(), aSum,
                chB_.size(), chC_.size(), chD_.size(), chE_.size(), chF_.size(),
                inflightNow(), maxInflight_);
            JMW_LOG_INFO("07-FiveChain",
                "[FC-1B] cpuMs[max]: gate={:.1f}[{:.0f}] sub={:.1f}[{:.0f}] drain={:.1f}[{:.0f}] "
                "fin={:.1f}[{:.0f}] v3={:.1f}[{:.0f}] rle={:.1f}[{:.0f}] "
                "| gpuMs[max]: wait1a={:.1f}[{:.0f}] ext={:.1f}[{:.0f}] und={:.1f}[{:.0f}] int={:.1f}[{:.0f}]",
                avg1b(0), max1b(0), avg1b(1), max1b(1), avg1b(2), max1b(2),
                avg1b(3), max1b(3), avg1b(4), max1b(4), avg1b(5), max1b(5),
                avg1b(6), max1b(6), avg1b(7), max1b(7), avg1b(8), max1b(8), avg1b(9), max1b(9));
            {
                auto avgFz = [&](int k) -> double {
                    return rtFzCnt_[k] > 0
                        ? (static_cast<double>(rtFzSumUs_[k]) / static_cast<double>(rtFzCnt_[k])) / 1000.0
                        : -1.0;
                };
                auto maxFz = [&](int k) -> double {
                    return rtFzCnt_[k] > 0 ? static_cast<double>(rtFzMaxUs_[k]) / 1000.0 : -1.0;
                };
                JMW_LOG_INFO("07-FiveChain",
                    "[FC-FUSE] avgMs[max]: sinkLM={:.2f}[{:.1f}] finPrev={:.2f}[{:.1f}] "
                    "h2dExe={:.2f}[{:.1f}] n={} | last finPrev={:.2f}ms h2dExe={:.2f}ms",
                    avgFz(0), maxFz(0), avgFz(1), maxFz(1), avgFz(2), maxFz(2),
                    rtFzCnt_[0],
                    static_cast<double>(pubFzFinUs_.load(std::memory_order_relaxed)) / 1000.0,
                    static_cast<double>(pubFzExeUs_.load(std::memory_order_relaxed)) / 1000.0);
                for (int k = 0; k < 4; ++k) {
                    rtFzSumUs_[k] = 0;
                    rtFzMaxUs_[k] = 0;
                    rtFzCnt_[k] = 0;
                }
            }
            rtStatWinStartNs_ = tAfterPop;
            rtStatN_ = 0;
            for (int k = 0; k < 10; ++k) {
                rtStSumUs_[k] = 0;
                rtStMaxUs_[k] = 0;
                rtStCnt_[k] = 0;
                rt1bSumUs_[k] = 0;
                rt1bMaxUs_[k] = 0;
                rt1bCnt_[k] = 0;
            }
        }
    }
    if (metricsOn_ && recs_) {
        const long long now = steadyNs();
        recs_[static_cast<size_t>(curIdx)].v[kFcE2E]
            .store(lastCollectNs_ > 0 ? (now - lastCollectNs_) / 1000 : -1,
                   std::memory_order_relaxed);   // μs
        lastCollectNs_ = now;
        if (dbgInterval_ > 0 && (curIdx - firstIdx_) % dbgInterval_ == 0) {
            const auto& rc = recs_[static_cast<size_t>(curIdx)];
            fprintf(stderr,
                    "[fc:dbg] f=%d e2e=%lldus wall1a=%lldus wall1b=%lldus mk=%lldus "
                    "reg=%lldus ch2=%lldus fuse=%lldus wake=%lldus ofoB=%lld\n",
                    curIdx,
                    rc.v[kFcE2E].load(),
                    rc.v[kFcWall1a].load(),
                    rc.v[kFcWall1b].load(),
                    rc.v[kFcWallMk].load(),
                    rc.v[kFcWallReg].load(),
                    rc.v[kFcWallCh2].load(),
                    rc.v[kFcWallFuse].load(),
                    rc.v[kFcRegWake].load(),
                    rc.v[kFcOfoB].load());
        }
    }
    releaseJob(j);
    rtPrevCollectExitNs_ = steadyNs();
    return err.empty();
}

// ============================================================================
// 【指标】fc_metrics.csv＋fc_summary.csv 落盘（析构期——main 存活期）
// ============================================================================
void FiveChainExecutor::writeMetricsCsv_() {
    if (!recs_ || totalCycles_ <= 0 || firstIdx_ >= totalCycles_) return;
    // 兜底查询剩余 busy 事件对（析构前已 cudaDeviceSynchronize）
    for (int i = firstIdx_; i < totalCycles_; ++i) {
        if (recs_[static_cast<size_t>(i)].v[kFcGpu1a].load() < 0)
            recordBusySpan_(i + busyRing_, true);
        if (recs_[static_cast<size_t>(i)].v[kFcGpu1b].load() < 0)
            recordBusySpan_(i + busyRing_, false);
    }
    const std::string dir = h_.outDir_;

    // —— fc_metrics.csv（逐帧；μs 口径）——
    {
        FILE* f = nullptr;
        const std::string p1 = dir + "/fc_metrics.csv";
        fopen_s(&f, p1.c_str(), "w");
        if (!f) return;
        fprintf(f,
                "idx,tomb,wall1a_us,wall1b_us,wallMk_us,wallReg_us,wallCh2_us,"
                "wallFuse_us,regWake_us,e2e_us,push1a_us,gpu1a_us,gpu1b_us,ofoB\n");
        for (int i = firstIdx_; i < totalCycles_; ++i) {
            const auto& r = recs_[static_cast<size_t>(i)];
            fprintf(f, "%d,%d,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,"
                       "%lld\n",
                    i,
                    (r.v[kFcWall1a].load() < 0 && r.v[kFcWall1b].load() < 0) ? 1 : 0,
                    r.v[kFcWall1a].load(),
                    r.v[kFcWall1b].load(),
                    r.v[kFcWallMk].load(),
                    r.v[kFcWallReg].load(),
                    r.v[kFcWallCh2].load(),
                    r.v[kFcWallFuse].load(),
                    r.v[kFcRegWake].load(),
                    r.v[kFcE2E].load(),
                    r.v[kFcPush1a].load(),
                    r.v[kFcGpu1a].load(),
                    r.v[kFcGpu1b].load(),
                    r.v[kFcOfoB].load());
        }
        fclose(f);
    }

    // —— fc_summary.csv（med/P90/P99/max＋门判定＋对账）——
    auto collectMs = [&](FcRecField fld, std::vector<double>& outV) {
        outV.clear();
        for (int i = firstIdx_; i < totalCycles_; ++i) {
            const long long x = recs_[static_cast<size_t>(i)].v[fld].load();
            if (x >= 0) outV.push_back(static_cast<double>(x));
        }
    };
    auto q = [](std::vector<double>& v, double p) {
        if (v.empty()) return -1.0;
        std::sort(v.begin(), v.end());
        const size_t i = std::min(v.size() - 1,
                                  static_cast<size_t>(p * (v.size() - 1)));
        return v[i];
    };
    FILE* f = nullptr;
    const std::string p2 = dir + "/fc_summary.csv";
    fopen_s(&f, p2.c_str(), "w");
    if (!f) return;
    fprintf(f, "metric,med_us,p90_us,p99_us,max_us,gate\n");
    const struct {
        const char* name;
        FcRecField fld;
    } cols[] = {
        {"wall1a", kFcWall1a},   {"wall1b", kFcWall1b},
        {"wallMk", kFcWallMk},   {"wallReg", kFcWallReg},
        {"wallCh2", kFcWallCh2}, {"wallFuse", kFcWallFuse},
        {"regWake", kFcRegWake}, {"e2e", kFcE2E},
        {"push1a", kFcPush1a},   {"gpu1a", kFcGpu1a},
        {"gpu1b", kFcGpu1b},     {"ofoB", kFcOfoB},
    };
    std::vector<double> v;
    double regWakeP99 = -1, pushP99 = -1, e2eMed = -1;
    for (const auto& c : cols) {
        collectMs(c.fld, v);
        const double med = q(v, 0.5), p90 = q(v, 0.90), p99 = q(v, 0.99),
                     mx = v.empty() ? -1.0 : v.back();
        fprintf(f, "%s,%.1f,%.1f,%.1f,%.1f,\n", c.name, med, p90, p99, mx);
        if (c.fld == kFcRegWake) regWakeP99 = p99;
        if (c.fld == kFcPush1a) pushP99 = p99;
        if (c.fld == kFcE2E) e2eMed = med;
    }
    // 门判定（设计 §十四/§十二.5）
    fprintf(f, "gate_regWakeP99,%lld,%d\n",
            static_cast<long long>(h_.cfg_.fivechain.regWakeP99UsMax),
            regWakeP99 >= 0 && regWakeP99 <= h_.cfg_.fivechain.regWakeP99UsMax ? 1 : 0);
    fprintf(f, "gate_pushBudgetP99_us,%.0f,%d\n",
            h_.cfg_.fivechain.pushBudgetMs * 1000.0,
            pushP99 >= 0 && pushP99 <= h_.cfg_.fivechain.pushBudgetMs * 1000.0 ? 1 : 0);
    if (e2eMed > 0)
        fprintf(f, "steady_fps_median,%.1f,\n", 1.0e6 / e2eMed);
    // 对账与直方图
    for (int i = 0; i < 8; ++i)
        fprintf(f, "chCount_%d,%d,\n", i, chCount_[static_cast<size_t>(i)].load());
    fprintf(f, "tombCount,%d,\n", tombCount_.load());
    fprintf(f, "eTruncPts,%d,\n", eTruncPts_.load());
    fprintf(f, "dispGateDropped,%lld,\n", dispGateDropped_.load());   // 【观测⑦】视差门累计丢弃
    for (int i = 0; i < mkLanes_ && i < 8; ++i)
        fprintf(f, "laneFrames_%d,%d,\n", i, laneFrames_[static_cast<size_t>(i)].load());
    // 【E7】RLE 按实拷健康度（行程分布＋补拷次数；tail 应为 0）
    if (!rleNAll_.empty()) {
        std::vector<int> srt(rleNAll_);
        std::nth_element(srt.begin(), srt.begin() + static_cast<long>(srt.size() / 2), srt.end());
        fprintf(f, "rle_n_median,%d,\n", srt[srt.size() / 2]);
        fprintf(f, "rle_n_max,%d,\n", rleNMax_);
        fprintf(f, "rle_window,%d,\n", rleWin_);
        fprintf(f, "rle_tail_copies,%ld,\n", rleTailCnt_);
    }
    // GPU busy 近似口径（e2e 归一；三段和可能＞墙钟——流重叠按并集欠估、按和
    // 高估，落档为近似带；nsys 终验另档）
    double g1aMed = -1, g1bMed = -1, fuseMed = -1;
    {
        collectMs(kFcGpu1a, v); g1aMed = q(v, 0.5);
        collectMs(kFcGpu1b, v); g1bMed = q(v, 0.5);
        collectMs(kFcWallFuse, v); fuseMed = q(v, 0.5);
    }
    if (e2eMed > 0 && (g1aMed >= 0 || g1bMed >= 0))
        fprintf(f, "gpu_busy_approach_pct,%.1f,\n",
                100.0 * (std::max(0.0, g1aMed) + std::max(0.0, g1bMed)
                         + std::max(0.0, fuseMed)) / e2eMed);
    fclose(f);
    cudaGetLastError();   // 兜底查询探测残留清账（防毒害后续消费者）
    std::cout << "[fc:metrics] fc_metrics.csv＋fc_summary.csv → " << dir << std::endl;
}

} // namespace fc
} // namespace scr
