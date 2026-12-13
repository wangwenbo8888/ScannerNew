#pragma once
// ============================================================================
// fc_session_resume.h — 会话内续采（纯逻辑，261206）
//
// 【为什么要】人工报「删除后续采接不上」（真机趟 4 实证）：M 停采时 07 ScanPipeline::pause()
// 即 stop()——五链无暂停态，stopRealtime 拆链、标志点地图随之销毁；M 启采时 resume() 返回
// 失败，而 app 的 M 键处理不看返回值、照记「采集重启→工作流恢复续采」——工作流停在暂停
// 态、设备在采集、帧无人消费。不是删除造成的。
//
// 【做什么】M 停采＝链保活暂停，M 启采＝原链续跑（开关 config session_resume.keepChainAlive，
// 缺省关＝原行为）。本头是其中的纯逻辑三件（编排与线程协同在 FiveChainAdapter／
// ScanPipeline）：
//   ① FcSessionResumeConfig——开关解析；
//   ② FcSessionFrameIds——观测帧号在会话内唯一：设备帧号重启采集后从头重复（真机趟 3 的
//      3283 帧只有 2383 个不重复号），按帧号查表的逻辑（断档补帧标记、全局优化按号取
//      位姿）会配错；帧号回退时把基数抬到「上一段最大帧号＋1」——没有重启的会话里帧号
//      与设备帧号逐个相同；
//   ③ FcDeletedPositions——已删位置索引：实时推送的显示侧过滤。圈选删除不改融合算子里的
//      点云，链保活后全量／增量推送会把已删点重新画出来；仓库侧另有同款过滤
//      （06 syncEditExclusions，容差由调用方给，app 传 0.5mm），本索引与之同口径。
//   ④ fcUiPushStride——全量推送的 UI 抽稀步长（261211）：按滤掉已删点之后的点数算。
// ============================================================================
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>

namespace Scanner::pipeline::fc {

// ── ① 开关 ──────────────────────────────────────────────────────────────────
struct FcSessionResumeConfig {
    /// true＝M 停采为链保活暂停、M 启采原链续跑；false（缺省）＝原行为（停采即停链）
    bool keepChainAlive = false;
};

/// 从 fivechain_operators.json 的 operators 节读 session_resume.keepChainAlive；
/// 节缺失／不是对象／键类型不对一律按缺省
inline FcSessionResumeConfig fcSessionResumeOf(const nlohmann::json& ops) {
    FcSessionResumeConfig c;
    if (ops.contains("session_resume") && ops.at("session_resume").is_object()) {
        const auto& s = ops.at("session_resume");
        if (s.contains("keepChainAlive") && s.at("keepChainAlive").is_boolean())
            c.keepChainAlive = s.at("keepChainAlive").get<bool>();
    }
    return c;
}

// ── ② 观测帧号 ──────────────────────────────────────────────────────────────
/// 设备帧号 → 会话内帧号（reader 线程单写）。不大于上一号＝采集重启：基数抬到
/// 「上一段最大帧号＋1」后续号，全程唯一且单调；没有重启的会话里与设备帧号逐个相同
struct FcSessionFrameIds {
    uint64_t of(uint64_t deviceId) {
        if (hasLast_ && deviceId <= last_) {
            base_ += last_ + 1;
            restarts_.fetch_add(1, std::memory_order_relaxed);
        }
        hasLast_ = true;
        last_ = deviceId;
        return base_ + deviceId;
    }
    uint64_t restarts() const { return restarts_.load(std::memory_order_relaxed); }

private:
    uint64_t base_ = 0;        // 当前采集段的帧号基数（reader 线程私有）
    uint64_t last_ = 0;        // 上一帧的设备帧号（reader 线程私有）
    std::atomic<uint64_t> restarts_{0};   // 检测到的采集重启次数（诊断口跨线程读）
    bool hasLast_ = false;
};

// ── ③ 已删位置索引 ──────────────────────────────────────────────────────────
/// 「激光已删位置」全集的空间索引：格哈希（格 → 格内已删位置）。查询点与任一已删位置
/// 距离 ≤ 容差即判已删。格长＝max(1mm, 2×容差)：容差不超过半格，贴格界时每轴至多再查
/// 一侧邻格。不可变——重建即整体替换（读写经宿主的互斥／原子指针交接）
class FcDeletedPositions {
public:
    static std::shared_ptr<const FcDeletedPositions> build(const std::vector<cv::Point3f>& pts,
                                                           float tolMm) {
        auto* raw = new FcDeletedPositions();
        raw->tol_ = (std::isfinite(tolMm) && tolMm > 0.0f) ? tolMm : 0.0f;
        raw->cell_ = std::max(1.0f, 2.0f * raw->tol_);
        raw->invCell_ = 1.0f / raw->cell_;
        raw->tol2_ = raw->tol_ * raw->tol_;
        if (pts.empty() || raw->tol_ <= 0.0f)
            return std::shared_ptr<const FcDeletedPositions>(raw);

        // 261213 扁平 CSR＋开放寻址两遍 O(N) 直建（替代 unordered_map<int64_t, vector>）：
        // 1500 万位置零小 vector 堆分配、内存降 10x、建表快 5x
        size_t cap = 64;
        const size_t initTarget = std::max<size_t>(64, pts.size() / 4);
        while (cap < initTarget && cap < (size_t(1) << 28)) cap <<= 1;
        raw->table_.assign(cap, BucketRef{});
        raw->mask_ = cap - 1;

        auto rehash = [&](size_t newCap) {
            std::vector<BucketRef> nt(newCap, BucketRef{});
            const size_t nm = newCap - 1;
            for (const auto& b : raw->table_) {
                if (b.key == kEmptyKey) continue;
                size_t pos = hash64(b.key) & nm;
                while (nt[pos].key != kEmptyKey) pos = (pos + 1) & nm;
                nt[pos] = b;
            }
            raw->table_.swap(nt);
            raw->mask_ = nm;
        };

        size_t uniq = 0;
        for (const auto& q : pts) {
            if (!(std::isfinite(q.x) && std::isfinite(q.y) && std::isfinite(q.z))) continue;
            ++raw->count_;
            const int64_t k = key(coord(q.x, raw->invCell_), coord(q.y, raw->invCell_),
                                  coord(q.z, raw->invCell_));
            if ((uniq + 1) * 10 > raw->table_.size() * 6) rehash(raw->table_.size() << 1);
            size_t pos = hash64(k) & raw->mask_;
            while (true) {
                BucketRef& b = raw->table_[pos];
                if (b.key == k) { ++b.count; break; }
                if (b.key == kEmptyKey) { b.key = k; b.count = 1; ++uniq; break; }
                pos = (pos + 1) & raw->mask_;
            }
        }
        if (raw->count_ == 0) {
            raw->table_.clear();
            raw->mask_ = 0;
            return std::shared_ptr<const FcDeletedPositions>(raw);
        }

        uint32_t offset = 0;
        for (auto& b : raw->table_) {
            if (b.key == kEmptyKey) continue;
            b.begin = offset;
            offset += b.count;
            b.count = 0;
        }
        raw->pts_.resize(raw->count_);
        for (const auto& q : pts) {
            if (!(std::isfinite(q.x) && std::isfinite(q.y) && std::isfinite(q.z))) continue;
            const int64_t k = key(coord(q.x, raw->invCell_), coord(q.y, raw->invCell_),
                                  coord(q.z, raw->invCell_));
            size_t pos = hash64(k) & raw->mask_;
            while (raw->table_[pos].key != k) pos = (pos + 1) & raw->mask_;
            BucketRef& b = raw->table_[pos];
            raw->pts_[b.begin + b.count++] = q;
        }
        return std::shared_ptr<const FcDeletedPositions>(raw);
    }
    bool empty() const { return count_ == 0; }
    size_t size() const { return count_; }
    float tolMm() const { return tol_; }

    /// 逐个已删位置只读回调（261211 重放预筛建位图用——索引内没有别的方式取回位置）
    template <class F>
    void forEach(F&& f) const {
        for (const auto& q : pts_) f(q);
    }

    /// 点 (x,y,z) 与任一已删位置距离 ≤ 容差 ⇒ true（索引为空恒 false）
    bool isDeleted(float x, float y, float z) const {
        if (table_.empty() || tol_ <= 0.0f) return false;
        const int64_t ix = coord(x, invCell_), iy = coord(y, invCell_), iz = coord(z, invCell_);
        const int xlo = x - static_cast<float>(ix) * cell_ < tol_ ? -1 : 0;
        const int xhi = static_cast<float>(ix + 1) * cell_ - x <= tol_ ? 1 : 0;
        const int ylo = y - static_cast<float>(iy) * cell_ < tol_ ? -1 : 0;
        const int yhi = static_cast<float>(iy + 1) * cell_ - y <= tol_ ? 1 : 0;
        const int zlo = z - static_cast<float>(iz) * cell_ < tol_ ? -1 : 0;
        const int zhi = static_cast<float>(iz + 1) * cell_ - z <= tol_ ? 1 : 0;
        for (int dx = xlo; dx <= xhi; ++dx)
            for (int dy = ylo; dy <= yhi; ++dy)
                for (int dz = zlo; dz <= zhi; ++dz) {
                    const int64_t k = key(ix + dx, iy + dy, iz + dz);
                    size_t pos = hash64(k) & mask_;
                    while (true) {
                        const BucketRef& b = table_[pos];
                        if (b.key == k) {
                            const cv::Point3f* base = pts_.data() + b.begin;
                            for (uint32_t i = 0; i < b.count; ++i) {
                                const float ddx = base[i].x - x;
                                const float ddy = base[i].y - y;
                                const float ddz = base[i].z - z;
                                if (ddx * ddx + ddy * ddy + ddz * ddz <= tol2_) return true;
                            }
                            break;
                        }
                        if (b.key == kEmptyKey) break;
                        pos = (pos + 1) & mask_;
                    }
                }
        return false;
    }

private:
    FcDeletedPositions() = default;
    static constexpr int64_t kEmptyKey = std::numeric_limits<int64_t>::min();
    struct BucketRef {
        int64_t key = kEmptyKey;
        uint32_t begin = 0;
        uint32_t count = 0;
    };
    static inline size_t hash64(int64_t kIn) noexcept {
        uint64_t k = static_cast<uint64_t>(kIn);
        k ^= k >> 33;
        k *= 0xff51afd7ed558ccdULL;
        k ^= k >> 33;
        k *= 0xc4ceb9fe1a85ec53ULL;
        k ^= k >> 33;
        return static_cast<size_t>(k);
    }
    /// 三轴各 21 位打包（格坐标 ±2²⁰≈±100 万格——毫米格下即 ±1km，扫描数据远在其内；最高位恒 0）
    static int64_t key(int64_t ix, int64_t iy, int64_t iz) noexcept {
        return (((ix + (1 << 20)) & 0x1FFFFF) << 42)
             | (((iy + (1 << 20)) & 0x1FFFFF) << 21)
             | ((iz + (1 << 20)) & 0x1FFFFF);
    }
    static int64_t coord(float v, float invCell) noexcept {
        return static_cast<int64_t>(std::floor(v * invCell));
    }
    float tol_ = 0.0f, cell_ = 1.0f, invCell_ = 1.0f, tol2_ = 0.0f;
    size_t count_ = 0;
    std::vector<BucketRef> table_;
    size_t mask_ = 0;
    std::vector<cv::Point3f> pts_;
};

// ── ④ 全量推送的 UI 抽稀步长（261211）──────────────────────────────────────
/// 步长按「滤掉已删点之后要上屏的点数」算，上限 uiMaxPts（非正＝不抽稀）。
/// 【为什么要】按滤除前的融合云总数算，会把没删的点也隔一藏一：暂停期间已删的点还在
/// 融合算子里（续采定案时才移除），总数含着它们。真机 261211 20:25 趟：融合云
/// 2,447,111 含已删 1,141,810，UI 只收到 652,570＝未删 1,305,301 的一半；关会话后
/// 重载全额，藏着的一半冒出来＝「全局优化后又有噪点」（当时看到并删掉的只是一半）
inline size_t fcUiPushStride(size_t nVisible, size_t uiMaxPts) {
    if (uiMaxPts == 0 || nVisible <= uiMaxPts) return 1;
    return (nVisible + uiMaxPts - 1) / uiMaxPts;
}

}  // namespace Scanner::pipeline::fc
