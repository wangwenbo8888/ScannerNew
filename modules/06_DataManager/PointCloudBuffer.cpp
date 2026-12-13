#include "PointCloudBuffer.h"

#include "file_io.h"

#include <algorithm>   // replacePointCloud: min
#include <cmath>      // 261205 编辑删除：std::floor（已删位置粗格）
#include <thread>     // 261213 并行筛选千万级仓库点（零额外 OpenMP 依赖）

#include "jmw_logging.h"   // 261004 排障插桩（pushSessionCloud 记数）

namespace Scanner::data {

PointCloudBuffer::PointCloudBuffer() {}

Result PointCloudBuffer::pushPointCloud(const PointCloudFrame& cloud) {
    {
        std::unique_lock lock(rwlock_);
        allPoints_.insert(allPoints_.end(),
                          cloud.points.begin(),
                          cloud.points.begin() + cloud.pointCount);
        if (!cloud.colors.empty()) {
            allColors_.insert(allColors_.end(),
                              cloud.colors.begin(),
                              cloud.colors.begin() + cloud.pointCount);
        }
    }
    version_.fetch_add(1, std::memory_order_release);
    totalPoints_.store(static_cast<int>(allPoints_.size()), std::memory_order_release);
    return Result::ok();
}

Result PointCloudBuffer::getSnapshot(uint64_t& version,
                                     std::vector<cv::Point3f>& points,
                                     std::vector<cv::Vec3b>& colors) const {
    {
        std::shared_lock lock(rwlock_);
        points = allPoints_;
        colors = allColors_;
        version = version_.load(std::memory_order_acquire);
    }
    return Result::ok();
}

Result PointCloudBuffer::replacePointCloud(const PointCloudFrame& cloud) {
    const size_t n = std::min(cloud.points.size(), static_cast<size_t>(cloud.pointCount));
    {
        std::unique_lock lock(rwlock_);
        allPoints_.assign(cloud.points.begin(), cloud.points.begin() + n);
        allColors_.clear();
        if (cloud.colors.size() >= n)
            allColors_.assign(cloud.colors.begin(), cloud.colors.begin() + n);
    }
    version_.fetch_add(1, std::memory_order_release);
    totalPoints_.store(static_cast<int>(n), std::memory_order_release);
    return Result::ok();
}

int PointCloudBuffer::getTotalPointCount() const {
    return totalPoints_.load(std::memory_order_acquire);
}

Result PointCloudBuffer::clear() {
    {
        std::unique_lock lock(rwlock_);
        allPoints_.clear();
        allColors_.clear();
        cloudBaseCount_ = 0;
        sessionNormals_.clear();   // 261121
        sessionPushedCount_ = 0;   // 261211
        sessionPushDroppedIdx_.clear();
        clearEditExcl_();          // 261205 编辑删除记忆同清
        editQuarantine_.clear();
    }
    {   // 261004 补：标志点段同清——原 clear 只清点云段，⑤重置后 markers 残留
        // （arm 时 02 续扫基准读到旧会话 3 点＝实证）
        std::unique_lock lock(markerRwlock_);
        markers_.clear();
    }
    version_.fetch_add(1, std::memory_order_release);
    markerVersion_.fetch_add(1, std::memory_order_release);
    totalPoints_.store(0, std::memory_order_release);
    return Result::ok();
}

// ============================================================================
// ICloudWarehouse —— 07 融合线程直写正式口（260919；语义见 ICloudWarehouse.h）
// ============================================================================

void PointCloudBuffer::beginCloudSession() {
    std::unique_lock lock(rwlock_);
    cloudBaseCount_ = allPoints_.size();   // 既有内容（含上一会话成果）折入基线
    sessionNormals_.clear();               // 261121 会话法线随会话重建失效
    sessionPushedCount_ = 0;               // 261211 滤点账同清
    sessionPushDroppedIdx_.clear();
    // 261205 编辑删除记忆随会话作废：被删点已在仓库里真删；新会话重扫到的区域可正常入仓
    clearEditExcl_();
    editQuarantine_.clear();
    version_.fetch_add(1, std::memory_order_release);
}

size_t PointCloudBuffer::cloudBaselineCount() const {
    std::shared_lock lock(rwlock_);
    return cloudBaseCount_;
}

void PointCloudBuffer::pushSessionCloud(const std::vector<float>& xyzInterleaved) {
    const size_t n = xyzInterleaved.size() / 3;
    JMW_LOG_INFO("06-PointCloudBuffer",
        "[仓库] pushSessionCloud: {} 点（基线 {}→合计 {}）——261004 排障插桩",
        n, cloudBaseCount_, cloudBaseCount_ + n);
    size_t dropped = 0;   // 261205 编辑删除：落在已删位置的点不再入仓
    {
        std::unique_lock lock(rwlock_);
        if (hasEditExcl_()) ensureEditExclIndex_();
        // 会话层替换（累计快照语义）：截回基线前缀再重建会话段——跨会话只增
        // 不减、会话内恒等当前融合云（导出/计数皆真）
        allPoints_.resize(cloudBaseCount_);
        allPoints_.reserve(cloudBaseCount_ + n);
        sessionPushedCount_ = n;                 // 261211 滤点账：随后的法线按同一批下标剔除
        sessionPushDroppedIdx_.clear();
        for (size_t i = 0; i < n; ++i) {
            const cv::Point3f p(xyzInterleaved[i * 3], xyzInterleaved[i * 3 + 1],
                                xyzInterleaved[i * 3 + 2]);
            if (hasEditExcl_() && isEditExcluded(p)) {
                sessionPushDroppedIdx_.push_back(static_cast<uint32_t>(i));
                ++dropped;
                continue;
            }
            allPoints_.push_back(p);
        }
        if (!allColors_.empty()) allColors_.clear();   // 会话层无色（显示侧自配色）
        sessionNormals_.clear();                        // 261121 会话点集重建→法线须重设
    }
    version_.fetch_add(1, std::memory_order_release);
    totalPoints_.store(static_cast<int>(cloudBaseCount_ + n - dropped), std::memory_order_release);
    if (dropped > 0)
        JMW_LOG_WARN("06-PointCloudBuffer",
            "[仓库] 全量推送按已删位置滤除 {} 点（融合云仍含被删点——编辑删除记忆生效）", dropped);
}

void PointCloudBuffer::setSessionCloudNormals(const std::vector<float>& nrmInterleaved) {
    {
        std::unique_lock lock(rwlock_);
        const size_t nNrm = nrmInterleaved.size() / 3;
        const size_t sessionCount = allPoints_.size() - cloudBaseCount_;
        if (!sessionPushDroppedIdx_.empty() && nNrm == sessionPushedCount_ &&
            nNrm - sessionCount == sessionPushDroppedIdx_.size()) {
            // 261211 送来的是最近一次全量推送前的那一份法线：点已按「已删位置记忆」滤过
            // （全局优化把点挪了毫米级，合法的点也会落进某个已删位置的容差内），法线按
            // 同一批下标剔除——逐点对齐
            sessionNormals_.resize(sessionCount * 3);
            size_t w = 0, di = 0;
            for (size_t i = 0; i < nNrm; ++i) {
                if (di < sessionPushDroppedIdx_.size() &&
                    sessionPushDroppedIdx_[di] == static_cast<uint32_t>(i)) {
                    ++di;
                    continue;
                }
                sessionNormals_[w] = nrmInterleaved[3 * i];
                sessionNormals_[w + 1] = nrmInterleaved[3 * i + 1];
                sessionNormals_[w + 2] = nrmInterleaved[3 * i + 2];
                w += 3;
            }
        } else {
            sessionNormals_ = nrmInterleaved;
        }
    }
    version_.fetch_add(1, std::memory_order_release);
}

bool PointCloudBuffer::snapshotSessionNormals(std::vector<float>& out) const {
    std::shared_lock lock(rwlock_);
    const size_t sessionCount = allPoints_.size() - cloudBaseCount_;
    if (cloudBaseCount_ != 0 || sessionNormals_.size() != sessionCount * 3)
        return false;   // 仅「全量即会话层且长度吻合」有效（导入口径）
    out = sessionNormals_;
    return true;
}

void PointCloudBuffer::appendSessionCloud(const std::vector<float>& xyzTailInterleaved) {
    // 261018 增量推送口：尾部追加＝pushSessionCloud(全量) 的等价账面（调用方
    // FuseConsumer 保证 tail 语义——融合云追加制、pushSessionCloud 截回基线重建
    // 会话段的两步在此合并为纯 append）；计数/version 语义与整包一致
    const size_t n = xyzTailInterleaved.size() / 3;
    if (n == 0) return;
    size_t dropped = 0;   // 261205 编辑删除：落在已删位置的点不再入仓
    {
        std::unique_lock lock(rwlock_);
        if (hasEditExcl_()) ensureEditExclIndex_();
        allPoints_.reserve(allPoints_.size() + n);
        for (size_t i = 0; i < n; ++i) {
            const cv::Point3f p(xyzTailInterleaved[i * 3], xyzTailInterleaved[i * 3 + 1],
                                xyzTailInterleaved[i * 3 + 2]);
            if (hasEditExcl_() && isEditExcluded(p)) { ++dropped; continue; }
            allPoints_.push_back(p);
        }
        sessionNormals_.clear();               // 261121 追加点无法线→旧法线错位即清
        sessionPushedCount_ = 0;               // 261121 滤点账随点集变化作废
        sessionPushDroppedIdx_.clear();
    }
    version_.fetch_add(1, std::memory_order_release);
    totalPoints_.store(static_cast<int>(allPoints_.size()), std::memory_order_release);
    JMW_LOG_INFO("06-PointCloudBuffer",
        "[仓库] appendSessionCloud: +{} 点（合计 {}）——261018 增量推送", n - dropped, allPoints_.size());
    if (dropped > 0)
        JMW_LOG_WARN("06-PointCloudBuffer",
            "[仓库] 增量推送按已删位置滤除 {} 点（融合云仍含被删点——编辑删除记忆生效）", dropped);
}

void PointCloudBuffer::setMarkers(const std::vector<MarkerRecord>& markers) {
    {
        std::unique_lock lock(markerRwlock_);
        markers_ = markers;
    }
    markerVersion_.fetch_add(1, std::memory_order_release);
}

void PointCloudBuffer::snapshotMarkers(uint64_t& version,
                                       std::vector<MarkerRecord>& out) const {
    std::shared_lock lock(markerRwlock_);
    out = markers_;
    version = markerVersion_.load(std::memory_order_acquire);
}

bool PointCloudBuffer::exportCloud(const std::string& path) {
    std::vector<cv::Point3f> points;
    {
        std::shared_lock lock(rwlock_);
        points = allPoints_;
    }
    return fileio::exportPointCloud(path, points);
}

// ============================================================================
// 261205 编辑删除落库（人工裁定：扫描中途删除操作一结束即真删——之后继续扫描或直接
// 做全局优化，导出都不得再含被删点；真删操作须记日志）
// 背景：五链实时链里激光融合云的编辑账本接口是空的（ScanPipeline::laserFuse 恒空），
// 而终版激光云（GBA 重放）恒不产出（激光缓存帧=0）——3D 视图的显示级删除（alpha=0）
// 从未变成真删，仓库会话层一直是扫描中推进去的原始融合云，导出里被删点还在。
// 口径：仓库记住「已删位置」（3D 视图撤销历史里的激光已删位置，世界系 mm），此后
// 每次全量/增量推送都自动滤掉这些位置附近的点——融合云不做物理移除也不会把被删点带回。
// ============================================================================
namespace {

inline int64_t exclKey(int32_t cx, int32_t cy, int32_t cz) noexcept {
    return (static_cast<int64_t>(cx & 0x1FFFFF) << 42)
         | (static_cast<int64_t>(cy & 0x1FFFFF) << 21)
         | static_cast<int64_t>(cz & 0x1FFFFF);
}

inline size_t exclHash64(int64_t key) noexcept {
    uint64_t k = static_cast<uint64_t>(key);
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return static_cast<size_t>(k);
}

// 261213 并行扫描：对 n>=20 万点切块交给最多 8 线程并发判定（1500 万点 ~25ms）
template <typename Fn>
void parallelForChunks(size_t n, Fn&& fn) {
    if (n == 0) return;
    const unsigned hw = std::thread::hardware_concurrency();
    const unsigned nThreads = (n >= 200000 && hw > 1) ? std::min<unsigned>(8u, hw) : 1u;
    if (nThreads == 1u) {
        fn(size_t(0), n);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve(nThreads - 1);
    const size_t chunk = (n + nThreads - 1) / nThreads;
    for (unsigned t = 1; t < nThreads; ++t) {
        const size_t beg = t * chunk;
        if (beg >= n) break;
        const size_t end = std::min(n, beg + chunk);
        workers.emplace_back([&, beg, end] { fn(beg, end); });
    }
    fn(size_t(0), std::min(n, chunk));
    for (auto& w : workers) w.join();
}

} // namespace

// 261213 模块 D＋提速版：每点仅存本格 1 份，两遍 O(N) 开放寻址计数→前缀和→直写 CSR
//（去掉原先 3.4 倍邻格展开＋单线程 O(N log N) std::sort：1500 万点建表 4.4s → <0.1s）
void PointCloudBuffer::FlatExclIndex::build(const std::vector<cv::Point3f>& positions, float tolMm) {
    clear();
    if (positions.empty()) return;
    tol = (std::isfinite(tolMm) && tolMm >= 0.0f) ? tolMm : 0.0f;
    tol2 = tol * tol;
    cell = std::max(2.0f, 2.0f * tol);
    invCell = 1.0f / cell;

    auto cellOf = [this](float v) noexcept -> int32_t {
        return static_cast<int32_t>(std::floor(v * invCell));
    };

    size_t cap = 64;
    const size_t initTarget = std::max<size_t>(64, positions.size() / 4);
    while (cap < initTarget && cap < (size_t(1) << 28)) cap <<= 1;
    table.assign(cap, ExclBucketRef{});
    mask = cap - 1;

    auto rehash = [&](size_t newCap) {
        std::vector<ExclBucketRef> nt(newCap, ExclBucketRef{});
        const size_t nm = newCap - 1;
        for (const auto& b : table) {
            if (b.key == kEmptyExclKey) continue;
            size_t pos = exclHash64(b.key) & nm;
            while (nt[pos].key != kEmptyExclKey) pos = (pos + 1) & nm;
            nt[pos] = b;
        }
        table.swap(nt);
        mask = nm;
    };

    // Pass 1：统计每个粗格的点数（典型 0.1mm 扫图 1500 万点仅 ~5~20 万个 2mm 粗格，常驻 L3）
    size_t uniq = 0;
    size_t validCount = 0;
    for (const auto& p : positions) {
        if (!(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z))) continue;
        ++validCount;
        const int64_t k = exclKey(cellOf(p.x), cellOf(p.y), cellOf(p.z));
        if ((uniq + 1) * 10 > table.size() * 6) rehash(table.size() << 1);
        size_t pos = exclHash64(k) & mask;
        while (true) {
            ExclBucketRef& b = table[pos];
            if (b.key == k) {
                ++b.count;
                break;
            }
            if (b.key == kEmptyExclKey) {
                b.key = k;
                b.count = 1;
                ++uniq;
                break;
            }
            pos = (pos + 1) & mask;
        }
    }
    if (validCount == 0) {
        clear();
        return;
    }

    // 前缀和定每桶起始偏移，并将 count 清零作 Pass 2 写游标（写完恰好复原为真实桶长）
    uint32_t offset = 0;
    for (auto& b : table) {
        if (b.key == kEmptyExclKey) continue;
        b.begin = offset;
        offset += b.count;
        b.count = 0;
    }

    // Pass 2：单遍散射写入连续点池（零排序）
    pts.resize(validCount);
    for (const auto& p : positions) {
        if (!(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z))) continue;
        const int64_t k = exclKey(cellOf(p.x), cellOf(p.y), cellOf(p.z));
        size_t pos = exclHash64(k) & mask;
        while (table[pos].key != k) pos = (pos + 1) & mask;
        ExclBucketRef& b = table[pos];
        pts[b.begin + b.count++] = p;
    }
}

bool PointCloudBuffer::FlatExclIndex::contains(const cv::Point3f& p) const noexcept {
    if (table.empty()) return false;
    const int32_t ix = static_cast<int32_t>(std::floor(p.x * invCell));
    const int32_t iy = static_cast<int32_t>(std::floor(p.y * invCell));
    const int32_t iz = static_cast<int32_t>(std::floor(p.z * invCell));
    const int xlo = (p.x - static_cast<float>(ix) * cell < tol) ? -1 : 0;
    const int xhi = (static_cast<float>(ix + 1) * cell - p.x <= tol) ? 1 : 0;
    const int ylo = (p.y - static_cast<float>(iy) * cell < tol) ? -1 : 0;
    const int yhi = (static_cast<float>(iy + 1) * cell - p.y <= tol) ? 1 : 0;
    const int zlo = (p.z - static_cast<float>(iz) * cell < tol) ? -1 : 0;
    const int zhi = (static_cast<float>(iz + 1) * cell - p.z <= tol) ? 1 : 0;
    for (int dx = xlo; dx <= xhi; ++dx) {
        for (int dy = ylo; dy <= yhi; ++dy) {
            for (int dz = zlo; dz <= zhi; ++dz) {
                const int64_t k = exclKey(ix + dx, iy + dy, iz + dz);
                size_t pos = exclHash64(k) & mask;
                while (true) {
                    const ExclBucketRef& b = table[pos];
                    if (b.key == k) {
                        const cv::Point3f* base = pts.data() + b.begin;
                        for (uint32_t i = 0; i < b.count; ++i) {
                            const float ddx = base[i].x - p.x;
                            const float ddy = base[i].y - p.y;
                            const float ddz = base[i].z - p.z;
                            if (ddx * ddx + ddy * ddy + ddz * ddz <= tol2) return true;
                        }
                        break;
                    }
                    if (b.key == kEmptyExclKey) break;
                    pos = (pos + 1) & mask;
                }
            }
        }
    }
    return false;
}

void PointCloudBuffer::ensureEditExclIndex_() {
    if (!editExclDirty_) return;
    editExclIndex_.build(editExclRawPts_, editExclTol_);
    editExclDirty_ = false;
}

void PointCloudBuffer::rebuildEditExclusion(const std::vector<cv::Point3f>& positions, float tolMm) {
    editExclRawPts_ = positions;
    editExclTol_ = (std::isfinite(tolMm) && tolMm >= 0.0f) ? tolMm : 0.0f;
    editExclDirty_ = false;
    editExclIndex_.build(positions, editExclTol_);
}

bool PointCloudBuffer::isEditExcluded(const cv::Point3f& p) const {
    return editExclIndex_.contains(p);
}

size_t PointCloudBuffer::syncEditExclusions(const std::vector<cv::Point3f>& deletedPositions, float tolMm) {
    size_t removedNow = 0, restoredNow = 0, baseRemoved = 0, totalAfter = 0;
    {
        std::unique_lock lock(rwlock_);
        rebuildEditExclusion(deletedPositions, tolMm);
        sessionPushedCount_ = 0;               // 261121 点集将被增删：滤点账作废
        sessionPushDroppedIdx_.clear();
        // ① 暂存点里已不再被删的（撤销）→ 放回会话层尾（颜色/法线有则随点还原）
        if (!editQuarantine_.empty()) {
            const size_t qn = editQuarantine_.size();
            std::vector<uint8_t> stayFlag(qn, 0);
            if (!editExclIndex_.empty()) {
                parallelForChunks(qn, [&](size_t beg, size_t end) {
                    for (size_t i = beg; i < end; ++i)
                        stayFlag[i] = editExclIndex_.contains(editQuarantine_[i].pos) ? 1 : 0;
                });
            }
            std::vector<EditQuarantine> stay;
            stay.reserve(qn);
            for (size_t i = 0; i < qn; ++i) {
                auto& q = editQuarantine_[i];
                if (stayFlag[i]) { stay.push_back(q); continue; }
                const bool colorsAligned = allColors_.size() == allPoints_.size();
                const bool normalsAligned =
                    sessionNormals_.size() == (allPoints_.size() - cloudBaseCount_) * 3;
                allPoints_.push_back(q.pos);
                if (colorsAligned) allColors_.push_back(q.color);
                if (normalsAligned)
                    sessionNormals_.insert(sessionNormals_.end(), {q.nrm[0], q.nrm[1], q.nrm[2]});
                ++restoredNow;
            }
            editQuarantine_.swap(stay);
        }
        // ② 仓库内落在已删位置容差内的点 → 移出到暂存（稳定保序：基线前缀仍连续）
        if (!editExclIndex_.empty() && !allPoints_.empty()) {
            const size_t n = allPoints_.size();
            std::vector<uint8_t> delFlag(n, 0);
            parallelForChunks(n, [&](size_t beg, size_t end) {
                for (size_t i = beg; i < end; ++i)
                    delFlag[i] = editExclIndex_.contains(allPoints_[i]) ? 1 : 0;
            });
            const bool colorsAligned = allColors_.size() == n;
            const bool normalsAligned = sessionNormals_.size() == (n - cloudBaseCount_) * 3;
            std::vector<cv::Point3f> kept;
            std::vector<cv::Vec3b> keptColors;
            std::vector<float> keptNormals;
            kept.reserve(n);
            if (colorsAligned) keptColors.reserve(n);
            if (normalsAligned) keptNormals.reserve(sessionNormals_.size());
            size_t newBase = 0;
            for (size_t i = 0; i < n; ++i) {
                const cv::Point3f& p = allPoints_[i];
                if (delFlag[i]) {
                    EditQuarantine q;
                    q.pos = p;
                    if (colorsAligned) { q.color = allColors_[i]; q.hasColor = true; }
                    if (normalsAligned && i >= cloudBaseCount_) {
                        const size_t k = (i - cloudBaseCount_) * 3;
                        q.nrm = cv::Vec3f(sessionNormals_[k], sessionNormals_[k + 1], sessionNormals_[k + 2]);
                        q.hasNrm = true;
                    }
                    editQuarantine_.push_back(q);
                    if (i < cloudBaseCount_) ++baseRemoved;
                    ++removedNow;
                    continue;
                }
                kept.push_back(p);
                if (colorsAligned) keptColors.push_back(allColors_[i]);
                if (i < cloudBaseCount_) {
                    ++newBase;
                } else if (normalsAligned) {
                    const size_t k = (i - cloudBaseCount_) * 3;
                    keptNormals.push_back(sessionNormals_[k]);
                    keptNormals.push_back(sessionNormals_[k + 1]);
                    keptNormals.push_back(sessionNormals_[k + 2]);
                }
            }
            allPoints_.swap(kept);
            if (colorsAligned) allColors_.swap(keptColors);
            if (normalsAligned) sessionNormals_.swap(keptNormals);
            cloudBaseCount_ = newBase;
        }
        totalAfter = allPoints_.size();
    }
    if (removedNow > 0 || restoredNow > 0) {
        version_.fetch_add(1, std::memory_order_release);
        totalPoints_.store(static_cast<int>(totalAfter), std::memory_order_release);
        // 261205 人工要求：真正删除点的操作要记录进 log
        JMW_LOG_WARN("06-PointCloudBuffer",
            "[仓库] 编辑删除落库: 本次真删 {} 点（基线 {}／会话层 {}）｜撤销放回 {} 点｜"
            "已删位置 {} 个｜仓库余 {} 点",
            removedNow, baseRemoved, removedNow - baseRemoved, restoredNow,
            deletedPositions.size(), totalAfter);
    }
    return removedNow;
}

size_t PointCloudBuffer::appendEditExclusions(const std::vector<cv::Point3f>& newlyDeletedPositions,
                                              float tolMm) {
    if (newlyDeletedPositions.empty()) return 0;
    const float effTol = (std::isfinite(tolMm) && tolMm >= 0.0f) ? tolMm : 0.0f;
    size_t removedNow = 0, baseRemoved = 0, totalAfter = 0, totalExcl = 0;
    {
        std::unique_lock lock(rwlock_);
        const bool tolGrew = (!editExclRawPts_.empty() && effTol > editExclTol_ + 1e-6f);
        editExclRawPts_.insert(editExclRawPts_.end(),
                               newlyDeletedPositions.begin(), newlyDeletedPositions.end());
        if (effTol > editExclTol_) editExclTol_ = effTol;
        totalExcl = editExclRawPts_.size();

        // 若容差变大则对全集建表；常态（同容差）只为本次新增批次建极小临时表，避免把历史千万位置重算一遍
        FlatExclIndex deltaIndex;
        const FlatExclIndex* activeIdx = nullptr;
        if (tolGrew) {
            editExclIndex_.build(editExclRawPts_, editExclTol_);
            editExclDirty_ = false;
            activeIdx = &editExclIndex_;
        } else {
            deltaIndex.build(newlyDeletedPositions, editExclTol_);
            editExclDirty_ = true;   // 全量索引留待 pushSessionCloud/appendSessionCloud 时再惰性重建
            activeIdx = &deltaIndex;
        }
        sessionPushedCount_ = 0;
        sessionPushDroppedIdx_.clear();

        if (!activeIdx->empty() && !allPoints_.empty()) {
            const size_t n = allPoints_.size();
            std::vector<uint8_t> delFlag(n, 0);
            parallelForChunks(n, [&](size_t beg, size_t end) {
                for (size_t i = beg; i < end; ++i)
                    delFlag[i] = activeIdx->contains(allPoints_[i]) ? 1 : 0;
            });
            const bool colorsAligned = allColors_.size() == n;
            const bool normalsAligned = sessionNormals_.size() == (n - cloudBaseCount_) * 3;
            std::vector<cv::Point3f> kept;
            std::vector<cv::Vec3b> keptColors;
            std::vector<float> keptNormals;
            kept.reserve(n);
            if (colorsAligned) keptColors.reserve(n);
            if (normalsAligned) keptNormals.reserve(sessionNormals_.size());
            size_t newBase = 0;
            for (size_t i = 0; i < n; ++i) {
                const cv::Point3f& p = allPoints_[i];
                if (delFlag[i]) {
                    EditQuarantine q;
                    q.pos = p;
                    if (colorsAligned) { q.color = allColors_[i]; q.hasColor = true; }
                    if (normalsAligned && i >= cloudBaseCount_) {
                        const size_t k = (i - cloudBaseCount_) * 3;
                        q.nrm = cv::Vec3f(sessionNormals_[k], sessionNormals_[k + 1], sessionNormals_[k + 2]);
                        q.hasNrm = true;
                    }
                    editQuarantine_.push_back(q);
                    if (i < cloudBaseCount_) ++baseRemoved;
                    ++removedNow;
                    continue;
                }
                kept.push_back(p);
                if (colorsAligned) keptColors.push_back(allColors_[i]);
                if (i < cloudBaseCount_) {
                    ++newBase;
                } else if (normalsAligned) {
                    const size_t k = (i - cloudBaseCount_) * 3;
                    keptNormals.push_back(sessionNormals_[k]);
                    keptNormals.push_back(sessionNormals_[k + 1]);
                    keptNormals.push_back(sessionNormals_[k + 2]);
                }
            }
            allPoints_.swap(kept);
            if (colorsAligned) allColors_.swap(keptColors);
            if (normalsAligned) sessionNormals_.swap(keptNormals);
            cloudBaseCount_ = newBase;
        }
        totalAfter = allPoints_.size();
    }
    if (removedNow > 0) {
        version_.fetch_add(1, std::memory_order_release);
        totalPoints_.store(static_cast<int>(totalAfter), std::memory_order_release);
        JMW_LOG_WARN("06-PointCloudBuffer",
            "[仓库] 编辑删除落库(增量): 本次真删 {} 点（基线 {}／会话层 {}）｜新增位置 {}／累计 {} 个｜仓库余 {} 点",
            removedNow, baseRemoved, removedNow - baseRemoved,
            newlyDeletedPositions.size(), totalExcl, totalAfter);
    }
    return removedNow;
}

// ============================================================================
// 261206 编辑删除定案（续采时调用）。人工报「删除了那一部分的点后，继续扫描，扫描仪
// 没动，那一部分的点扫描不出来了」：已删点此前只从视图与仓库里删，实时融合算子里体素
// 还在，重扫被当作重复点。现续采时把已删点从融合算子里真正移除——仓库这边同步忘掉
// 「已删位置」记忆与暂存点（不放回），重扫到同一位置的点才能正常入仓。
// ============================================================================
void PointCloudBuffer::commitEditExclusions() {
    std::unique_lock lock(rwlock_);
    const size_t forgotten = editQuarantine_.size();
    clearEditExcl_();
    editQuarantine_.clear();
    if (forgotten > 0)
        JMW_LOG_WARN("06-PointCloudBuffer",
            "[仓库] 编辑删除定案: 暂存点 {} 个出账（不放回）、已删位置记忆清空——此后重扫到的区域可正常入仓",
            forgotten);
}

bool PointCloudBuffer::exportMarkers(const std::string& path) {
    std::vector<MarkerRecord> markers;
    {
        std::shared_lock lock(markerRwlock_);
        markers = markers_;
    }
    std::vector<cv::Point3f> pts;
    pts.reserve(markers.size());
    for (const auto& m : markers) pts.push_back(m.pos);
    return fileio::exportMarkers(path, pts);
}

} // namespace Scanner::data
