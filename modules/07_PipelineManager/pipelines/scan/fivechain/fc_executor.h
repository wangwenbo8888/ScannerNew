#pragma once
// ============================================================================
// fc_executor.h — 【五链 P2】五链流水线执行器（8 线程骨架）
// ============================================================================
// 设计：五链并行流水线重构-设计方案-2026-10-21.md §二/§十 P2＋实现规范。
// 线程（P2 最小可运行集）：
//   读帧(浮) → 预上传(浮) → CUDA链1（默认二分 1a/1b：分离→RLE ∥ flat→…→v3前段）
//     ├─ A → CPU链1×lanes(CCL→…→conic) → B → CPU链3(急取重排→配准) → C ─┐
//     └─ D → CPU链2(v3后段→CPU激光重建→E锁页块) ────────── E ─┘
//                → CUDA链2(到齐配对→hold弃/成功融合) → F → 主线程收割
// 正确性要点（设计 §六/§七）：
// - 帧号协议：一切通道元素带帧号；CPU链3 急取式重排（B 弹出永不按帧序阻塞）；
//   CUDA链2 C∩E 按帧号到齐；hold 帧零上传弃 E；每帧每通道恰一元素（读帧失败
//   ＝全程墓碑 Job 流到 F，配准走 skip 保 prevState 链不断）。
// - 背压：通道满=压生产者永不丢帧；在飞上限=maxInflight（读帧线程让路）。
// - 灰度环：槽释放双保险（fed 提交序计数器＋evSlot 执行序事件）——d_gray 的
//   读者是分离＋flat 两步（同流 FIFO＋事件跨流）。
// - Job 生命周期：【零分配池化】FcJob 池（容量=在飞上限＋环深余量）——collect
//   收割后归还，rleL/rleR 容量跨帧复用（规范 §五陷阱 2）。
// - 计时/记账复用 Harness 线程安全路径（stepRecMtx_ 护栏；worker 用 thread_local
//   基点）；步骤名与串行/pipe 完全一致（report/timing CSV 口径不变）。
// - 【指标】FcFrameRec 逐帧 POD 记录（链墙钟/唤醒/在飞/GPU busy 近似）→
//   析构落盘 fc_metrics.csv＋fc_summary.csv（JMW_FCMETRICS=0 关闭）。
#include <array>
#include <atomic>
#include <condition_variable>
#include <cuda_runtime.h>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <chrono>   // 261103 FC-EPAIR 探针

#include <opencv2/core.hpp>
#include <opencv2/core/cuda.hpp>

#include "harness.h"
#include "zg/triangulate/zg_triangulate.h"                         // 261212 Z1 ZG 三维化
#include "vf/vf_api.h"                                             // 261212 Z4 ZG 在线 TSDF 融合
// 【V5 回迁接线 261115】激光匹配后段 V4/V5（消费 v3 前段产物；JMW_LMV5 默认开，
// =0 退回 v4/v3；V5>V4>V3；缺 laser_match_scan_v5 节不启用 D8 fail-safe）
#include "scanning/laser/laser_match_scan_v4/laser_match_scan_v4.h"
#include "scanning/laser/laser_match_scan_v5/laser_match_scan_v5.h"
#include "scr_config.h"

#include "fc_probe.h"   // 【probe v2】jmw::probe::ProbeSnapshot/FrameProbe（快照制）

#include "fc_tv_phase.h"   // 261206 T/V 管号相位自纠偏（纯逻辑）
#include "laser_match_scan_v3_split.h"
#include "laser_reconstruct_cpu.h"

namespace scr {
namespace fc {

// 【P4】线程绑核＋提优先级（config fivechain.pinRoles/priorityBoost；JMW_AFFINITY=0 强制关）
// 核分配：跳过 0 号物理核（中断核），roleIdx 递增取物理核首逻辑核（pipePinThread 范式）
// 【E1】fcPinThreadLP：绑指定物理核的第 lpOffset 逻辑核（ch2 用——1b 的 SMT 兄弟核）；
// 逻辑核数不足时不绑（绝不回退 LP0——那等于与该核首线程硬串行）
// 【H1/H2·2026-10-24 核分配专题】fuse/reg 默认仍浮动（等价现状），env 旁路（默认全关）：
//   JMW_FCPIN_FUSE=N / JMW_FCPIN_REG=N：fuse/reg 绑物理核 N-LP1＋HIGHEST（仿 JMW_FCPIN_CH2）
//   JMW_PRIO_DECOUPLE=1：marker×3/ch2 降 ABOVE_NORMAL（1a/1b 保持 HIGHEST；fcPrioFor 派生）
void fcPinThread(int roleIdx, const char* who);
void fcPinThreadLP(int coreIdx, int lpOffset, const char* who);

// 通用有界阻塞通道（满=压生产者；空=消费者眠；关闭传染）
// 【零分配】定容环（构造一次分配；运行期零堆分配——替换原 deque 实现的
// 每 2 元素一块的块分配 churn，规范 §五陷阱 2）
// ============================================================================
class BoundedQueue {
public:
    explicit BoundedQueue(int cap, int producers = 1)
        : ring_(static_cast<size_t>(std::max(1, cap))), cap_(std::max(1, cap)),
          producers_(producers) {}
    void addProducer() {
        std::lock_guard<std::mutex> lk(m_);
        ++producers_;
    }

    bool push(void* v) {
        std::unique_lock<std::mutex> lk(m_);
        cvF_.wait(lk, [&] { return closed_ || count_ < cap_; });
        if (closed_) return false;
        ring_[static_cast<size_t>(head_)] = v;
        head_ = (head_ + 1) % cap_;
        ++count_;
        lk.unlock();
        cvN_.notify_all();
        return true;
    }
    bool pop(void*& out) {
        std::unique_lock<std::mutex> lk(m_);
        cvN_.wait(lk, [&] { return closed_ || count_ > 0; });
        if (count_ == 0) return false;   // closed_ && drained
        out = ring_[static_cast<size_t>(tail_)];
        tail_ = (tail_ + 1) % cap_;
        --count_;
        lk.unlock();
        cvF_.notify_all();
        return true;
    }
    /// 谓词等待＋超时（配对轮询用；超时/关闭且空返 false）
    bool popFor(void*& out, int timeoutMs) {
        std::unique_lock<std::mutex> lk(m_);
        if (!cvN_.wait_for(lk, std::chrono::milliseconds(timeoutMs),
                           [&] { return closed_ || count_ > 0; }))
            return false;
        if (count_ == 0) return false;
        out = ring_[static_cast<size_t>(tail_)];
        tail_ = (tail_ + 1) % cap_;
        --count_;
        lk.unlock();
        cvF_.notify_all();
        return true;
    }
    /// push 并返回入队前通道深度（指标：ofoB 深度＋链3 唤醒判定＝首入空队者记时戳）
    int pushRetPrevCount(void* v) {
        std::unique_lock<std::mutex> lk(m_);
        cvF_.wait(lk, [&] { return closed_ || count_ < cap_; });
        if (closed_) return -1;
        const int prev = count_;
        ring_[static_cast<size_t>(head_)] = v;
        head_ = (head_ + 1) % cap_;
        ++count_;
        lk.unlock();
        cvN_.notify_all();
        return prev;
    }
    /// 非阻塞弹（窃取/轮询）
    bool tryPop(void*& out) {
        std::lock_guard<std::mutex> lk(m_);
        if (count_ == 0) return false;
        out = ring_[static_cast<size_t>(tail_)];
        tail_ = (tail_ + 1) % cap_;
        --count_;
        cvF_.notify_all();
        return true;
    }
    int size() {
        std::lock_guard<std::mutex> lk(m_);
        return count_;
    }
    void close() {
        {
            std::lock_guard<std::mutex> lk(m_);
            closed_ = true;
        }
        cvN_.notify_all();
        cvF_.notify_all();
    }
    /// MPSC 关闭：各生产者结束各调一次；归零才真关（消费者见"关且空"退出）
    void closeProducer() {
        bool shut = false;
        {
            std::lock_guard<std::mutex> lk(m_);
            if (--producers_ <= 0) { closed_ = true; shut = true; }
        }
        if (shut) {
            cvN_.notify_all();
            cvF_.notify_all();
        }
    }
    bool closed() {
        std::lock_guard<std::mutex> lk(m_);
        return closed_;
    }

private:
    std::mutex m_;
    std::condition_variable cvN_, cvF_;
    std::vector<void*> ring_;   // 定容环（构造期分配，运行期零分配）
    int head_ = 0, tail_ = 0, count_ = 0;
    int cap_;
    int producers_ = 1;
    bool closed_ = false;
};

// ============================================================================
// FcJob — 帧上下文（【零分配池化】池取/collect 归还；rle 容量跨帧复用）
// ============================================================================
struct FcJob {
    int idx = -1;
    int tubeIdx = 0;                 // 【V5 回迁 261115】本帧激光管号（前段线程填；
                                     //  V4 回退臂后段按管切温表用；V3/V5 后段零查表不消费）
    bool record = true;
    bool readFail = false;          // 读帧失败＝全程墓碑
    bool rleOverflow = false;       // RLE 溢出＝A 墓碑（ccl 记失败、配准走 skip）
    bool sepDone = false;           // 【P4.5】1a 分离成功（1b 事件等待的先决）
    bool v3Deferred = false;        // 【前段提前提交】v3 提交段已发（fcV3Front 走 FinishFront）
    std::string err;

    CycleProducts prod;
    // A 载荷（RLE；GPU lane 同步后拷入）
    std::vector<int> rleL, rleR;
    int rleNL = 0, rleNR = 0;
    // D 载荷（v3 前段值语义产物）
    calib::LaserMatchSplitFrontV3 front;
    // 261212 分体路径 T/V 相位自纠偏探查件：仅疑似滑相时由 1b 顺手算另一张表的 front
    // （双表常驻显存，~1ms），正常帧为 nullptr 零开销；tvFlipUsed 记录 1b 计算本帧时的相位防双翻
    std::unique_ptr<calib::LaserMatchSplitFrontV3> altFront;
    int tvFlipUsed = 0;
    // E 载荷（锁页块句柄）
    int eSlot = -1;
    int eCount = 0;
    // 【指标】B 通道入队时间戳（链3 唤醒 P99 分子——生产者侧记录）
    long long bPushNs = 0;
    // 261212 实时分段耗时探针（微秒，-1=未记；各段写专属槽位零竞态；collect 每 2s 汇总打一行）
    // 0=rd 1=upl 2=1a 3=1b 4=mk 5=reg 6=ch2 7=fuse
    long long stUs[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    // 261212 1b 内部细分耗时（微秒，-1=未记）：
    // 0=gate 1=sub 2=drain 3=fin 4=v3 5=rle 6=gWait1a 7=gExt 8=gUnd 9=gInt
    long long st1bUs[10] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
    // 【probe v2】命中帧宿主快照（产出线程分线程段 D2H 填充；E 段 maybeDump
    // 消费后 reset——仅命中帧分配，56 池槽不常驻几十 MB）
    std::unique_ptr<jmw::probe::ProbeSnapshot> probeSnap;

    /// 池归还时复位（容量保留：rleL/rleR/front 内 vector 只 clear 不释放——
    /// 下帧 Execute 的 assign/resize 直接复用容量，零分配）
    void resetForReuse() {
        idx = -1;
        tubeIdx = 0;
        record = true;
        readFail = rleOverflow = sepDone = v3Deferred = false;
        err.clear();
        rleL.clear();
        rleR.clear();
        rleNL = rleNR = 0;
        front.success = false;
        front.message.clear();
        front.timing.clear();
        front.leftCount = front.rightCount = front.segCount = 0;
        front.segOverflow = front.totalCards = 0;
        front.leftPts.clear();
        front.leftTracks.clear();
        front.segmap.clear();
        front.leftStatus.clear();
        front.cardPtr.clear();
        front.cardLid.clear();
        front.cardRx.clear();
        front.cardRidx.clear();
        altFront.reset();
        tvFlipUsed = 0;
        eSlot = -1;
        eCount = 0;
        bPushNs = 0;
        for (auto& x : stUs) x = -1;
        for (auto& x : st1bUs) x = -1;
        probeSnap.reset();   // 【probe v2】快照随槽归还释放
        prod = CycleProducts{};
    }
};

// ============================================================================
// 【指标】逐帧记录（POD；多线程写不同字段——atomic 防撕裂；-1=未记录）
// 字段序＝fc_metrics.csv 列序（写侧与 CSV 侧共用 kFcRec* 枚举）
// ============================================================================
enum FcRecField {
    kFcWall1a = 0,     // 1a 帧 wall（pop→ch1ab 交接）
    kFcWall1b,         // 1b 帧 wall（pop→RLE 拷出完）
    kFcWallMk,         // 标记链处理 wall（处理该帧的 lane 记）
    kFcWallReg,        // 配准 wall
    kFcWallCh2,        // CPU链2 帧 wall
    kFcWallFuse,       // 融合段 wall（上传+Execute+同步）
    kFcRegWake,        // 链3 唤醒：B 入队→pop（μs 口径 P99 门）
    kFcE2E,            // 主线程 F 收割帧间隔
    kFcPush1a,         // 链1 生产者侧 push 合计（A＋D；P5 预算门）
    kFcGpu1a,          // gS_ 段 GPU busy（timing 事件对，近似口径）
    kFcGpu1b,          // gS2_ 段 GPU busy（近似）
    kFcOfoB,           // B 入队时通道深度（在飞观察）
    kFcCount
};
struct FcFrameRec {
    std::atomic<long long> v[kFcCount];
    FcFrameRec() {
        for (auto& x : v) x.store(-1, std::memory_order_relaxed);
    }
};

// ============================================================================
// FiveChainExecutor
// ============================================================================
class FiveChainExecutor {
public:
    /// probe：抽检落盘器（FiveChainAdapter 注入持有；nullptr=关——产出/E 段
    /// 钩子全部短路，零开销）。构造期传入——线程在构造尾启动，事后置指针有竞态
    FiveChainExecutor(Harness& h, int firstIdx, int totalCycles,
                      jmw::probe::FrameProbe* probe = nullptr);
    ~FiveChainExecutor();

    /// 【261202】诊断/回归：捕获流（upS_/gS_/gS2_/cS_/fS_）是否均为非阻塞——阻塞流被捕获期间，
    /// 其它线程的 legacy 默认流同步拷贝会触发 cudaErrorStreamCaptureImplicit(906) 作废捕获（见成员注）
    bool captureStreamsNonBlocking() const;

    /// 主线程收割第 curIdx 帧产物（F 通道按帧序产出——阻塞等待）
    bool collect(int curIdx, CycleProducts& out, std::string& err);

    // —— 对账计数（P2 验收：七通道 elem 计数 vs totalCycles）——
    // 通道序：0=读 1=上传 2=A 3=B 4=C 5=D 6=E 7=F
    int chCount(int i) const { return chCount_[static_cast<size_t>(i)].load(); }
    int tombCount() const { return tombCount_.load(); }
    int inflightNow() const {
        std::lock_guard<std::mutex> lk(jobMtx_);
        return static_cast<int>(jobs_.size()) - static_cast<int>(jobFree_.size());
    }

    // —— 生产侧治理观测口（261030/261031 系列修复，261103 集成重放）——
    // 激光质量观测（stopRealtime 下路侧日志用）
    size_t zGateDrops() const { return zGateDrops_.load(std::memory_order_relaxed); }
    size_t zLinePruned() const { return zLinePruned_.load(std::memory_order_relaxed); }
    int linePlaneGateMm() const { return linePlaneGateMm_; }
    // 261030 软停（信号段——不含线程 join；stopAll 复用同款信号后追 join）
    // 析构抽走脚下对象＝空指针成员读崩（0x748——先软停再 join 根治）
    void requestStop();

    /// 261206 融合线程是否有「已受理、Finish 未落地」的滞后融合（P0-b：下一帧或超时窗才
    /// 落地）。FiveChainAdapter::pauseRealtime 补全量推送前等它清零
    bool fusePending() const { return fusePendingPub_.load(std::memory_order_acquire); }

    /// 261206 删除定案（FiveChainAdapter::resumeRealtime 在静默态调用）：丢弃断档缓存。
    /// 暂停前若有定位断档，断档帧的激光还缓存着没补；续采后跟踪一恢复就会按插值位姿补
    /// 融合——那是定案之前的数据，会把刚从融合算子删掉的体素用旧点填上。gapBuf_／
    /// lastRegValid_ 为 fuse 线程私有：仅静默态（暂停排水后、无新帧）可动
    void dropGapBuffer() {
        gapBuf_.reset();
        lastRegValid_ = false;
    }

private:
    void readerLoop();
    void uploadLoop();
    void chain1Loop();   // CUDA链1 单线程（splitChain1=0）：分离→RLE→steger→前段→RLE 拷出
    void chain1aLoop();   // CUDA链1a（splitChain1=1）：分离→激光掩膜环槽 D2D→RLE 内核发射→evGate 交接
    void chain1bLoop();   // CUDA链1b（splitChain1=1）：flat/undist/interp/v3前段→槽释放→RLE 拷出→推 A/D
    void markerLoop(int laneIdx);   // CPU链1（×lanes，idx%lanes 分派＋窃取）
    void regLoop();        // CPU链3（急取重排）
    void chain2Loop();     // CPU链2（v3 后段＋CPU 重建；全GPU臂＝整体匹配＋GPU 重建）
    void ch2FullGpu_(FcJob* j);   // 【全GPU链2】ch2 消费体（cS_ 流：匹配→重建→D2H→E 块）
    // 261030 激光帧质量门＋飞线剪枝（Z-IQR 弥散弃帧＋逐线离面剔点）——
    // 分体/全GPU 两路共用；ids 可空（空＝仅 Z 门）【261103 集成重放件】
    void applyLaserQualityGates_(FcJob* j, int slot, int* ids);
    void fuseLoop();       // CUDA链2（到齐配对＋融合＋F 单点产出）
    // 261103 FC-EPAIR 成簇归因探针（fuseLoop 配对闸 chC_/chE_ 到达时刻——5s 聚合）
    void epairAggProbe_(std::chrono::steady_clock::time_point now);
    std::vector<std::chrono::steady_clock::time_point> epTc_, epTe_;
    std::vector<char> epHasC_, epHasE_;
    double epLagBuf_[300] = {};
    char epLaterE_[300] = {};
    uint64_t epLagN_ = 0;
    double epRelBuf_[300] = {};
    uint64_t epRelN_ = 0;
    std::chrono::steady_clock::time_point epLastRel_{}, epLastAgg_{};
    void stopAll();

    // CUDA链1 分离段（免上传版——灰度环槽已由预上传就位）
    void fcSeparation(FcJob* j);

    // 【前段提前提交】v3 提交段随 1b 提交相位（排水前）——容量视图＋设备计数
    // 尾闸；false＝未提交（执行器回退排水后整段旧路径）。env：JMW_V3DEFER=0 关
    bool submitV3FrontDeferred_(FcJob* j, int tubeIdx, cv::cuda::Stream& ls);
    // 【批1·E3】容量提交核心（相位无关）：V3DEFER＝排水前 / V3POSTDEF＝排水后
    // 立刻（消灭排水后到首笔提交的 GPU 空窗）——两臂共用同一提交体
    bool submitV3FrontCapacity_(FcJob* j, int tubeIdx, cv::cuda::Stream& ls);
    void fcV3Front(FcJob* j, int tubeIdx, cv::cuda::Stream& ls);

    int acquireEBlock();
    void releaseEBlock(int s);

    // —— Job 池（零分配）——
    FcJob* acquireJob();
    void releaseJob(FcJob* j);
    static long long nowNs();

    // —— 提交序计数器 cv 等待（调优②——见 cpp）——
    void waitCounterGe_(const std::atomic<int>& ctr, int target);
    void notifyGate_();

    // —— 【probe v2】命中帧宿主快照（产出线程 D2H 入队；见 cpp 头注）——
    // 帧首命中判定＋快照槽分配（唯一 set 查找点——sep 失败帧也要有槽落宿主段）
    void probeSnapEnsure_(FcJob* j);
    // 1a 段（gS_）：分离三对掩膜——须在 evGate_ 记录之前入队（1b 排水经
    // evGate_ 传递保证宿主落地）；非命中帧仅一次判空，零 GPU 零分配
    void probeEnqueue1a_(FcJob* j);
    // 1b 段：steger/undist 点集（容量宽）——流由调用点传入，须与本帧
    // 前段提交及排水同流（chain1Loop 回退路径=gS_，chain1bLoop=gS2_——异流 D2H
    // 与生产内核无次序保证＝可能错帧，且宿主落地逃出排水覆盖）——须在排水之前
    // 入队（既有排水点覆盖宿主落地）；非命中帧仅一次判空。interp 不在此列：
    // 延迟臂提交期 d_interpPoints 是空壳（精确 N 视图要到 FinishInterp 才建）
    //——改由 probeDownloadInterp_ 在排水后同步下载
    void probeEnqueue1b_(FcJob* j, cv::cuda::Stream& ls);
    // 【I-1】interp 专用同步下载：在两个排水路径（chain1Loop 回退 / chain1bLoop
    // 分体）的 finishLaserFront 之后调用——FinishInterp 刚建好精确 N 视图，
    // 且到本线程下一帧提交是串行窗（算子缓冲必为本帧内容）；按 interpCount
    // 精确拷 interpL/interpR 两段，失败 WARN＋弃段（宁缺勿错）
    void probeDownloadInterp_(FcJob* j);

    // —— 指标 ——
    void writeMetricsCsv_();   // 析构期落盘 fc_metrics/fc_summary

    Harness& h_;
    int firstIdx_;
    int totalCycles_;
    int maxInflight_;
    int graySlots_;
    int rleCap_;
    jmw::probe::FrameProbe* probe_ = nullptr;   // 【probe v2】抽检落盘器（null=关）

    // —— Job 池 ——
    std::vector<std::unique_ptr<FcJob>> jobs_;   // 池存储（构造期全量建）
    std::vector<FcJob*> jobFree_;                // 空闲栈
    mutable std::mutex jobMtx_;
    std::condition_variable jobCv_;

    BoundedQueue chRead_, chGpu_, chB_, chC_, chD_, chE_, chF_;
    // 【P3】A 通道＝idx%lanes 拆 SPSC 子队列（＋邻队窃取；markerLanes=1 时退化为单队列）
    std::vector<std::unique_ptr<BoundedQueue>> aQs_;
    std::vector<std::thread> mkThs_;
    int mkLanes_ = 1;
    std::array<std::atomic<int>, 8> laneFrames_{};   // per-lane 处理直方图（≤8 lane）

    std::thread thReader_, thUp_, th1_, th1a_, th1b_, thReg_, th2_, thFuse_;
    std::atomic<bool> stop_{false};

    // —— 灰度环（d_grayLanes 复用为环；双保险槽释放——P4.5 后由 1b 侧驱动）——
    // 【261202 修复】捕获流一律非阻塞（与 fS_ 同法）：OpenCV 默认构造＝阻塞流，legacy 默认流对阻塞流有
    // 隐式同步依赖——其它线程在捕获窗内发同步 cudaMemcpy/cudaMemset（legacy 流；实证：标志点 lane 的
    // CCL 下载）即触发 cudaErrorStreamCaptureImplicit(906) 作废捕获 → 本流后续 901 → OpenCV 异常 terminate
    // （回放 ~20% 间歇崩溃根因，CUPTI 追踪实锤）。非阻塞流无此隐式依赖；本目录零 legacy 流操作，无隐式屏障依赖
    cv::cuda::Stream upS_{cudaStreamNonBlocking}, gS_{cudaStreamNonBlocking}, fS_{cudaStreamNonBlocking};   // 上传流/1a 流/融合流（fS_ 构造期可能被 wrap 成非阻塞低优先级流）
    cudaStream_t fuseLowStream_ = nullptr;    // 【B2 修复】低优先级融合流原始句柄（wrap 不拥有）
    cv::cuda::Stream gS2_{cudaStreamNonBlocking};   // 【P4.5】1b 流（flat→undist→interp→前段）
    BoundedQueue ch1ab_;                      // 【P4.5】1a→1b 交接（Job*，容量 4）
    cudaEvent_t evGate_ = nullptr;            // 1a→1b：lmask D2D＋RLE 入队完成（1b 流 wait）；
                                               // 【N-2·事件合一】兼 RLE 落地事件（原 evRleRing_
                                               // 并入——1b 早退兜底/尾拷/单线程臂 record 同源）
    std::atomic<int> gateFed_{-1};            // evGate_ 提交序（防 wait 捕获旧记录）
    // 【调优①】lmask 单槽→多槽环：1a(N) 写槽 N%S，1b(N-S) 为上一代读者——放松
    // 在飞距 1→S，解耦两流紧耦合（单槽时 1a(N) D2D 须等 1b(N-1) flat 完成）
    std::vector<cv::cuda::GpuMat> lmaskRingL_, lmaskRingR_;
    // 【B5·事件合一】lmaskSlots_ = graySlots_（构造期对齐，默认 8）：环槽数与事件
    // 槽必须同模——4 槽环×%8 事件＝上代读者被跳代覆写（红队B 竞态证明）。对齐后
    // 灰槽/掩膜环同模同槽，evSlot_（1b 无条件按 idx%8 记录）升格双消费者：
    // ① upload 灰槽复用闸 ② 1a 下一代 lmask D2D 覆写闸。evLmaskRing_ 退役删除。
    int lmaskSlots_ = 2;
    std::atomic<int> lmaskFed_{-1};   // 掩膜环提交序水位（1b 侧；B5 后守护 evSlot_ 记录序）
    // 【调优②】宿主侧等待统一 cv 阻塞（原自旋 yield×THREAD_PRIORITY_HIGHEST 双线程
    // 互踢＝WDDM 乒乓病理疑点——nsys/实测在案）；三个提交序计数器共用一把锁
    mutable std::mutex gateMtx_;
    std::condition_variable gateCv_;
    // 【P4.5】RLE 环形槽（设备＋锁页成环；1b 拷出计数闸门防 1a 越代覆写）
    std::vector<cv::cuda::GpuMat> dRleRingL_, dRleRingR_;
    int* warmScratchD_ = nullptr;             // 【批1·E5】16B 预热垫（JMW_V3WARM 臂）
    int* rleCntRing_ = nullptr;               // 锁页 slots×2
    int* rleRunsRing_ = nullptr;               // 锁页 slots×6cap
                                               // 【N-2】evRleRing_ 退役删除：稳态消费者为零
                                               // （正常帧 RLE 落地由排水经 evGate_ 传递覆盖；
                                               // 兜底/尾拷改等 evGate_——同流更后记录，语义等价）
    std::atomic<int> rleCopied_{-1};           // 1b 已拷出的最大帧号（1a 入队闸门）
    int rleSlots_ = 4;
    // 【批C·RLE 入图】每槽一图（JMW_RLEGRAPH=1 实验臂，构造器成员读取非 static
    // ——gtest 进程内 _putenv A/B，K12）；捕获体＝gpuRleBuildSlotGraph 11 节点；
    // 签名失配全毁重建（一槽失配＝槽槽失配——mask 是两眼全局属性）；attempts>8
    // 永久回退；warm≥2 才首捕。rleSlots_ 钳位 [2,8] 与定容 array 对齐。
    bool rleGraphArm_ = false;
    bool rleGraphDisabled_ = false;
    int  rleGraphAttempts_ = 0;
    int  rleGraphWarm_ = 0;
    std::array<cudaGraphExec_t, 8> rleGraphExec_{};
    std::array<cudaGraph_t, 8>     rleGraph_{};
    struct RleGraphSig {                       // 72B 无 padding（红队B 附验 PASS）
        const uint8_t* mL; const uint8_t* mR;
        int rows, cols; long long stepL, stepR;
        const int *cnt, *runs, *runBL, *runBR;
    };
    std::array<RleGraphSig, 8> rleGraphSig_{};
    std::array<bool, 8> rleGraphSigValid_{};
    void fcEmitRleSlot_(FcJob* j, int rs);     // 图/逐发统一发射口（回退链核心）
    void rleGraphInvalidateAll_();             // 排空→逐槽销毁→签名清（K4）
    // 【N-6·1a 三合一大图】sep L/R＋lmask D2D＋RLE 三合一 per-slot（JMW_1AGRAPH=1
    // 实验臂默认关；NOGRAPH 总闸优先）。前置＝构造期钉死 rleSlots_==graySlots_
    //（rs↔灰环槽配对恒定→每槽图灰度指针稳定可捕）；K1 捕获窗零事件（evGate_
    // record 图外常规——RLE 退守同模式）；签名＝sep 双实例 paramsEpoch_＋维度＋
    // 灰环/lmask 环/RLE 环指针族；一槽失配＝槽槽失配（mask/灰环全局属性）
    bool sepBigArm_ = false;
    bool sepBigDisabled_ = false;
    int  sepBigWarm_ = 0;
    int  sepBigAttempts_ = 0;
    struct SepBigSig {                          // 全 POD 无 padding
        uint64_t epSepL, epSepR;
        int rows, cols;
        const void *grayL, *grayR;              // 灰环槽（rs 配对恒定）
        const void *inBufL, *inBufR;            // sep 内部入驻缓冲
        const void *lmaskL, *lmaskR;            // lmask 环槽
        const void *laserL, *laserR, *markL, *markR;   // sep 产物
        const int *cnt, *runs, *runBL, *runBR;  // RLE 环槽
        int rleCap, rleWin;
    };
    std::array<cudaGraph_t, 8>     sepBig_{};
    std::array<cudaGraphExec_t, 8> sepBigExec_{};
    std::array<SepBigSig, 8> sepBigSig_{};
    std::array<bool, 8> sepBigSigValid_{};
    void sepBigInvalidateAll_();
    /// 1a 大图统一口：waits＋签名＋稳态发射/捕获＋evGate/gateFed＋产物壳填充；
    /// false＝本帧走 legacy 逐段路径（幂等——未发射任何前序）
    bool trySubmit1aBig_(FcJob* j);
    int rleWin_ = 4096;                       // 【E7】RLE 按实拷窗口（钳 [64, rleCap_]）
    long rleNCnt_ = 0;                        // 【E7】行程数分布统计（落档 fc_summary）
    long long rleNSum_ = 0;
    int rleNMax_ = 0;
    long rleTailCnt_ = 0;                     // 超窗补拷次数（健康度应为 0）
    std::vector<int> rleNAll_;                // 每帧 nL+nR（中位数落档用）
    std::vector<cudaEvent_t> evUpl_, evSlot_; // [graySlots]
    int fedIdx_;                              // 提交序：flat/steger 已入队的最大帧号
    std::mutex fedMtx_;
    std::condition_variable fedCv_;

    // —— E 锁页池 ——
    std::vector<float*> eBlocks_;
    std::vector<float*> eDevBlocks_;           // 【N-4】mapped 设备指针（EZERO 臂）
    bool eZero_ = false;                       // 【N-4】JMW_EZERO=1 零拷贝臂（构造器读）
    int eCapPts_;
    std::mutex eMtx_;
    std::condition_variable eCv_;
    std::vector<int> eFree_;
    std::atomic<int> eTruncPts_{0};
    // 【离面鬼影修复 2026-10-30·观测⑦】五链视差门累计丢弃对数（析构期汇总打印）
    std::atomic<long long> dispGateDropped_{0};
    cv::cuda::GpuMat d_pts_;                  // 融合上传设备中转（1×eCapPts CV_32FC3）

    // —— fivechain 专属算子（温表/参数与 harness v3 同源）——
    // 261212 双管独立显卡表槽：T(odd)/V(even) 温表指针不同时为 V 管配独立实例，
    // 消除每次 T↔V 切管 55~76ms 的 280MB GPU 表重传与 frontGraph 反复失效。
    std::unique_ptr<calib::LaserMatchScanSplitGpuV3> splitGpu_;
    std::unique_ptr<calib::LaserMatchScanSplitGpuV3> splitGpuEven_;
    int splitParamGroup_[2] = {-1, -1};
    calib::LaserMatchScanSplitGpuV3* splitGpuFor_(int tubeIdx, int& slotOut) const {
        if (tubeIdx == 1 && splitGpuEven_) {
            slotOut = 1;
            return splitGpuEven_.get();
        }
        slotOut = 0;
        return splitGpu_.get();
    }
    std::unique_ptr<calib::LaserMatchScanSplitCpuV3> splitCpu_;
    // 【V5 回迁接线 261115】后段 V5>V4>V3：V5 人工8步（零查表，仅 Q 供深度门
    // 可选）默认开；V4 裁判型回退臂（按管切温表）；V3 保底。结果切片赋入
    // V3 基类——下游消费面（disp_gate/重建/统计）零改动。
    std::unique_ptr<calib::LaserMatchScanSplitCpuV4> splitCpuV4_;
    bool lmV4_ = false;
    std::unique_ptr<calib::LaserMatchScanSplitCpuV5> splitCpuV5_;
    bool lmV5_ = false;
    std::atomic<int> v5LogN_{0};        // 【261115】V5 逐帧确认日志节流（首帧+每500帧）
    calib::LaserReconstructParams reconP_;
    // 261030/261031 生产侧激光治理件（261103 集成重放）：质量门 scratch/计数
    // ＋飞线门阈值（0=关；config operators.laser_reconstruct.linePlaneGateMm
    // /env JMW_FC_LINEPLANE 覆盖）
    std::vector<float> zScratch_;             // Z 离散 scratch（质量门帧内专用）
    std::vector<int> zIdsScratch_;            // 线号 host scratch（飞线门 fullGpu 路下载）
    std::atomic<size_t> zGateDrops_{0};       // 弥散弃帧累计（观测口径）
    std::atomic<size_t> zLinePruned_{0};      // 飞线剪枝点累计（chain2 统计）
    int linePlaneGateMm_ = 0;                 // 飞线门（0=关；config/env）
    // 261213 沿单条激光线 3D 深度连续性切段门（缺省关＝零回归；config operators.laser_reconstruct.*）
    bool  lineContinuityGate_ = false;
    float lineJumpMm_ = 3.5f;
    int   lineMinRunPts_ = 8;
    std::atomic<size_t> zContPruned_{0};
    std::unique_ptr<calib::LaserReconstructCpu> reconCpu_;

    // —— 261212 自 zg_chain 沙盒移植（均默认关＝零回归，由 config/fivechain_operators.json 控）——
    // ① Z1 三维化（operators.zg_triangulate）：内联三角化＋基线温补＋深度/XY 带通
    bool zgTriOn_ = false;
    zg::ZgTriangulateParams zgTriBase_{};
    std::atomic<long long> zgTriKept_{0};
    std::atomic<long long> zgTriDepthOut_{0};
    std::atomic<long long> zgTriXyOut_{0};
    // ② Z3 质量门（operators.zg_dispatch_gate）：按 matched≥minMarkers && rms≤rmsGate*mult 过滤入融合帧
    bool zgGateOn_ = false;
    int zgGateMinMarkers_ = 4;
    double zgGateRmsMm_ = 2.0;
    int zgGateRmsMult_ = 2;
    std::atomic<long long> zgGateBlocked_{0};
    // ③ Z4 在线 TSDF 融合（operators.zg_online_fusion）：ZGAPI_PointFusion（GPU/CPU），旁路融合＋停机导出网格
    bool zgOnlineFuseOn_ = false;
    bool zgOnlineExportOnStop_ = true;
    std::string zgOnlineOutPath_ = "artifacts/zg_online_tsdf.ply";
    std::unique_ptr<ZGAPI_PointFusion> zgOnlinePf_;
    std::vector<float> zgOnlinePtsBuf_;
    std::atomic<long long> zgOnlineFusedFrames_{0};
    // ④ 实时三角面预览抄送回调（批次 4 挂接；空＝零开销；入参 OpenCV 相机系 xyz 交错浮点＋点数＋OpenCV R/T）
    using LiveMeshFrameSink = std::function<void(int frameIdx, const float* xyzCamOcv, int nPts,
                                                 const double R[9], const double T[3])>;
    LiveMeshFrameSink liveMeshSink_;
public:
    void setLiveMeshSink(LiveMeshFrameSink sink) { liveMeshSink_ = std::move(sink); }
private:

    // —— 【全GPU链2】整体版 GPU 匹配＋GPU 重建（本沙箱主实验；JMW_FC_FULLGPU=0
    //    回退分体旧路径——单 exe A/B）——
    //    架构：1b 侧 interp 结果 D2D 搬入环槽（同流 FIFO 保证先拷后覆写；槽闸门
    //    防越代覆写）→ ch2 线程在自己的 cS_ 流上跑整体匹配＋GPU 重建＋D2H 直写
    //    E 锁页块（融合只吃 xyz 浮点——与分体路径 E 块契约一致）。
    bool fullGpu_ = false;
    std::unique_ptr<calib::LaserMatchScanCudaV3> matchFull_;
    std::unique_ptr<calib::LaserMatchScanCudaV3> matchFullEven_;
    int fullParamGroup_[2] = {-1, -1};
    calib::LaserMatchScanCudaV3* matchFullFor_(int tubeIdx, int& slotOut) const {
        if (tubeIdx == 1 && matchFullEven_) {
            slotOut = 1;
            return matchFullEven_.get();
        }
        slotOut = 0;
        return matchFull_.get();
    }
    // 261206 T/V 管号相位自纠偏（fc_tv_phase.h）：08 按交付计数奇偶推管号，滑相后
    // 整体反掉→拿错温表→激光匹配为 0。整体版臂在 ch2FullGpu_ 内「当前表匹配 0→另一张表
    // 同帧重试」，连续 3 帧证据即翻转软件相位（tubeFor 对 T/V 互换）。两表齐备且不同才启用。
    // （261206 实测门槛取 3 不取 5：出点稀少的趟里错表幻影匹配会清零连胜，5 帧时端到端只找回
    // 87% 有效帧、3 帧 96%；代价是偶发误翻——380 帧里 1 次，丢 2~3 帧后自愈。）
    TvPhaseGuard tvPhase_{3};
    bool tvRetryOn_ = false;
    std::atomic<bool> tvProbeReq_{false};       // 261212 分体路径 T/V 疑似滑相探查请求（ch2 置位、1b 响应）
    std::vector<float> tvZScratch_;             // 261207 诊断 rec 行：门后点深度取中位数的暂存（匹配线程私有）
    std::atomic<uint32_t> tvDiagErr_{0};        // 261207 诊断 rec 行出错的告警次数（只告警一次）
    std::unique_ptr<calib::LaserReconstructCuda> reconGpu_;
    cv::cuda::Stream cS_{cudaStreamNonBlocking};   // ch2 全GPU臂专用流（捕获流：非阻塞，见 upS_ 注）
    std::vector<cv::cuda::GpuMat> iRingPtsL_, iRingIdsL_, iRingPtsR_, iRingIdsR_;
    std::vector<cudaEvent_t> evIRing_;       // 每槽：1b D2D 完成事件（ch2 cS_ 流等待）
    int iRingSlots_ = 16;                    // ≥ 在飞上限×2（1b 入队闸门永不实等）
    int iRingCap_ = 65536;
    std::atomic<int> iRingDone_{-1};         // ch2 已消费的最大帧号（1b 入队闸门）
    std::vector<cv::Point2f> hML_, hMR_;     // 视差统计小拷贝（线程驻留零分配）
    std::vector<double> hDisp_;

    // —— 配对（CUDA链2；界=在飞上限）——
    // 【零分配】定容环替代 std::map（容量=maxInflight+8；读帧闸保证在飞≤界）
    std::vector<FcJob*> pendC_, pendE_;
    int pendCap_;
    // —— CPU链3 急取重排（同款定容环）——
    std::vector<FcJob*> reorder_;
    int nextFuse_;
    int nextRegIdx_;                          // CPU链3 急取重排游标

    // —— 【P0-b】融合滞后读 + E 块滞后回收 ——
    bool fusePending_ = false;                // ExecuteDeferred 已受理、Finish 未落地
    // 261206 上值的原子镜像（fuse 线程写／FiveChainAdapter::pauseRealtime 读）：暂停补全量
    // 推送前须等滞后 Finish 落地（流同步＋账本），否则下载到的融合云可能缺最后一帧
    std::atomic<bool> fusePendingPub_{false};
    void setFusePending_(bool v) {
        fusePending_ = v;
        fusePendingPub_.store(v, std::memory_order_release);
    }
    std::deque<int> pendingERelease_;         // H2D 在飞待回收槽（下一帧 Finish 时批量释放）
    void drainPendingERelease_();             // 前置条件：fS_ 流已排干（Finish/wait 之后调用）
    void accountFuseResult_(const calib::LaserCloudFuseCudaResult& res);
    // 261221 二期步骤 2：数据 TSDF 帧落地——与首点 Finish 同点调用（四处 setFusePending_(false) 之后）；
    // 首点 Finish 已同步整条 fS_，这里只读计数＋按需降档，不再等待
    void tsdfFinishIfPending_();
    bool tsdfFullWarned_ = false;            // 表满 WARN 只记一次（融合线程私有；退出表满即复位）

    // —— 261206 定位断档补帧／激光重放原料（config tracking_recovery；fuse 线程私有）——
    Scanner::pipeline::fc::FcTrackingRecovery recovery_;   // fuseLoop 起线程时自 h_.cfg_.operators 读一次
    Scanner::pipeline::fc::FcGapBuffer gapBuf_{0};         // 断档期间有激光点的未融合帧（补帧原料）
    bool lastRegValid_ = false;                // 上一配准成功帧的位姿（插值起点）
    cv::Matx33d lastRegR_ = cv::Matx33d::eye();
    cv::Vec3d lastRegT_ = cv::Vec3d(0.0, 0.0, 0.0);
    int lastRegIdx_ = -1;
    std::atomic<long long> gapFillFrames_{0};  // 会话累计：已补帧数／点数／断档过长放弃的段数
    std::atomic<long long> gapFillPts_{0};
    std::atomic<long long> gapDropSegs_{0};
    std::atomic<long long> gapDropMotionSegs_{0};   // 261206 补帧运动门放弃的段数
    std::atomic<long long> laserCachedFrames_{0};   // 激光重放原料：已拷出的帧数
    std::atomic<long long> reanchorFrames_{0};      // 261211 弱地图重锚：见到重锚帧的次数（断档缓存随之作废）
    // 把一批激光点按给定位姿入队融合（补帧用；先落地上一在飞帧——与常规路径同口径）
    bool fusePointsNow_(const float* xyz, int n, const cv::Matx33d& R, const cv::Vec3d& T);
    // 断档补帧：缓存里的断档帧按「上一配准成功位姿 → 本次配准成功位姿」的插值位姿补融合
    void fillGapFrames_(CycleProducts& cur, int curIdx);

public:
    /// 261206 断档恢复会话累计（FiveChainAdapter::stopRealtime 在执行器析构前留档）
    struct RecoveryCounters {
        long long gapFillFrames = 0;      // 已补帧数
        long long gapFillPts = 0;         // 已补激光点数
        long long gapDropSegs = 0;        // 断档过长放弃的段数（＋没有插值起点的段）
        long long gapDropMotionSegs = 0;  // 261206 补帧运动门放弃的段数（两端运动过大）
        long long laserCachedFrames = 0;  // 激光重放原料：已拷出的帧数
    };
    RecoveryCounters recoveryCounters() const {
        RecoveryCounters c;
        c.gapFillFrames = gapFillFrames_.load(std::memory_order_relaxed);
        c.gapFillPts = gapFillPts_.load(std::memory_order_relaxed);
        c.gapDropSegs = gapDropSegs_.load(std::memory_order_relaxed);
        c.gapDropMotionSegs = gapDropMotionSegs_.load(std::memory_order_relaxed);
        c.laserCachedFrames = laserCachedFrames_.load(std::memory_order_relaxed);
        return c;
    }

private:

    // —— 对账计数 ——
    std::array<std::atomic<int>, 8> chCount_{};
    std::atomic<int> tombCount_{0};

    // —— 【指标】逐帧记录 ——
    std::unique_ptr<FcFrameRec[]> recs_;      // [totalCycles_]（totalCycles>0 时）
    bool metricsOn_ = true;
    bool busyProbe_ = false;                  // 【E2】GPU busy 事件对选通（JMW_FCBUSY=1 开；
                                              // 默认关——节拍线程每帧省 30-80μs 提交税）
    int dbgInterval_ = 0;                     // JMW_FCDBG 实时行（0=off）
    long long lastCollectNs_ = 0;
    // 261212 融合线程侧细分探针（fuse 线程私有；stUs[7]=fuse 之内再拆）：
    // 0=sinkLiveMesh(拷贝入队) 1=Finish(上一帧落地同步) 2=H2D+ExecuteDeferred 3=chF 推送前杂项
    long long rtFzSumUs_[4] = {};
    long long rtFzMaxUs_[4] = {};
    int rtFzCnt_[4] = {};
    // 261212 GPU 占用探针（fuse 线程的 Finish 同步等待＝上一帧融合内核＋当时 GPU 上
    // 其它工作（LiveMesh 构网/1b 提取）的排队；与 FC-1B 的 drain 互为佐证）
    std::atomic<long long> pubFzFinUs_{-1};   // 最近一次 Finish 同步耗时（μs）
    std::atomic<long long> pubFzExeUs_{-1};   // 最近一次 ExecuteDeferred 发射耗时（μs）
    // 261212 实时模式每 2s 分段耗时汇总（collect 线程私有，零堆增长——专用于定位实时吞吐瓶颈）
    long long rtStatWinStartNs_ = 0;
    long long rtPrevCollectExitNs_ = 0;
    int rtStatN_ = 0;
    long long rtStSumUs_[10] = {};            // 0..7=rd/upl/1a/1b/mk/reg/ch2/fuse 8=popF 9=callerGap
    long long rtStMaxUs_[10] = {};
    int rtStCnt_[10] = {};
    long long rt1bSumUs_[10] = {};            // 0..5=gate/sub/drain/fin/v3/rle 6..9=gWait1a/gExt/gUnd/gInt
    long long rt1bMaxUs_[10] = {};
    int rt1bCnt_[10] = {};
    // GPU busy 近似：timing 事件对（1a/1b 各 8 深度环；延迟 8 帧查询 elapsed）
    std::vector<cudaEvent_t> evBusy1aA_, evBusy1aB_, evBusy1bA_, evBusy1bB_;
    int busyRing_ = 8;
    void recordBusySpan_(int idx, bool oneA); // 查询 8 帧前事件对 elapsed → recs_
};

} // namespace fc
} // namespace scr
