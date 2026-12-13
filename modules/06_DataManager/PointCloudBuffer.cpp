#include "PointCloudBuffer.h"

#include "file_io.h"

#include <algorithm>   // replacePointCloud: min
#include <cmath>      // 261205 编辑删除：std::floor（已删位置粗格）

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

constexpr float kExclCell = 2.0f;   // 已删位置粗格边长 mm（≥容差 0.5mm×4）

inline int32_t exclCellOf(float v) { return static_cast<int32_t>(std::floor(v / kExclCell)); }

inline int64_t exclKey(int32_t cx, int32_t cy, int32_t cz) {
    return (static_cast<int64_t>(cx & 0x1FFFFF) << 42)
         | (static_cast<int64_t>(cy & 0x1FFFFF) << 21)
         | static_cast<int64_t>(cz & 0x1FFFFF);
}

} // namespace

// 261213 模块 D：扁平 CSR＋开放寻址编辑删除粗格索引（替代 unordered_map<i64, vector>）：
// 1500 万被删位置内存由 3.5~5.0GB 降至 ~350MB，零每桶小 vector 堆分配，查询仍为 O(1)。
static inline size_t exclHash64(int64_t key) noexcept {
    uint64_t k = static_cast<uint64_t>(key);
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return static_cast<size_t>(k);
}

void PointCloudBuffer::rebuildEditExclusion(const std::vector<cv::Point3f>& positions, float tolMm) {
    clearEditExcl_();
    editExclTol2_ = tolMm * tolMm;
    if (positions.empty()) return;

    struct KeyPt {
        int64_t key;
        cv::Point3f pt;
    };
    std::vector<KeyPt> entries;
    entries.reserve(positions.size() + positions.size() / 2);
    for (const auto& p : positions) {
        const float c[3] = {p.x, p.y, p.z};
        int32_t cell[3];
        float lo[3], hi[3];   // 到本格下界／上界的距离
        for (int a = 0; a < 3; ++a) {
            cell[a] = exclCellOf(c[a]);
            lo[a] = c[a] - static_cast<float>(cell[a]) * kExclCell;
            hi[a] = static_cast<float>(cell[a] + 1) * kExclCell - c[a];
        }
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx < 0 && lo[0] > tolMm) continue;
            if (dx > 0 && hi[0] > tolMm) continue;
            for (int dy = -1; dy <= 1; ++dy) {
                if (dy < 0 && lo[1] > tolMm) continue;
                if (dy > 0 && hi[1] > tolMm) continue;
                for (int dz = -1; dz <= 1; ++dz) {
                    if (dz < 0 && lo[2] > tolMm) continue;
                    if (dz > 0 && hi[2] > tolMm) continue;
                    entries.push_back(KeyPt{exclKey(cell[0] + dx, cell[1] + dy, cell[2] + dz), p});
                }
            }
        }
    }
    if (entries.empty()) return;

    std::sort(entries.begin(), entries.end(),
              [](const KeyPt& a, const KeyPt& b) { return a.key < b.key; });

    // 统计唯一桶数并装填连续点池
    editExclPts_.resize(entries.size());
    size_t uniqBuckets = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
        editExclPts_[i] = entries[i].pt;
        if (i == 0 || entries[i].key != entries[i - 1].key) ++uniqBuckets;
    }

    size_t cap = 64;
    while (cap * 6 < uniqBuckets * 10) cap <<= 1;  // 负载 <= 60%
    editExclTable_.assign(cap, ExclBucketRef{});
    editExclMask_ = cap - 1;

    size_t i = 0;
    while (i < entries.size()) {
        const int64_t k = entries[i].key;
        const size_t beg = i;
        while (i < entries.size() && entries[i].key == k) ++i;
        size_t pos = exclHash64(k) & editExclMask_;
        while (editExclTable_[pos].key != kEmptyExclKey) pos = (pos + 1) & editExclMask_;
        editExclTable_[pos] = ExclBucketRef{
            k, static_cast<uint32_t>(beg), static_cast<uint32_t>(i - beg)};
    }
}

bool PointCloudBuffer::isEditExcluded(const cv::Point3f& p) const {
    if (editExclTable_.empty()) return false;
    const int64_t k = exclKey(exclCellOf(p.x), exclCellOf(p.y), exclCellOf(p.z));
    size_t pos = exclHash64(k) & editExclMask_;
    while (true) {
        const ExclBucketRef& b = editExclTable_[pos];
        if (b.key == k) {
            const cv::Point3f* base = editExclPts_.data() + b.begin;
            for (uint32_t i = 0; i < b.count; ++i) {
                const float dx = base[i].x - p.x;
                const float dy = base[i].y - p.y;
                const float dz = base[i].z - p.z;
                if (dx * dx + dy * dy + dz * dz <= editExclTol2_) return true;
            }
            return false;
        }
        if (b.key == kEmptyExclKey) return false;
        pos = (pos + 1) & editExclMask_;
    }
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
            std::vector<EditQuarantine> stay;
            stay.reserve(editQuarantine_.size());
            for (auto& q : editQuarantine_) {
                if (isEditExcluded(q.pos)) { stay.push_back(q); continue; }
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
        if (hasEditExcl_()) {
            const size_t n = allPoints_.size();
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
                if (isEditExcluded(p)) {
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
                    keptNormals.insert(keptNormals.end(),
                                       {sessionNormals_[k], sessionNormals_[k + 1], sessionNormals_[k + 2]});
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
