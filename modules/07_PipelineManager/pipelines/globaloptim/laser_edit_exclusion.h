#pragma once
// ============================================================================
// laser_edit_exclusion.h — 激光删除账（已删位置＋定案时的帧序号；纯逻辑）
//
// 【形态（三期全切 261226，人工裁定）】账本只留两样东西：每次定案的「已删位置」（带容差的
// 位置索引）与「定案时的帧序号」（水位）；重放时按实时位姿与优化后位姿各判一次。
//
// 【为什么要帧序号】续采（M 启采）时把已删区域从数据 TSDF 里真正擦掉，此前的删除就此
// **定案**；关闭会话的重放把缓存的原材料点按优化后位姿重新融合一遍——只对「定案之前的帧」
// 排除这些位置附近的原料点，定案之后重扫到同一位置的点是新的，不排除。关闭会话时仍未
// 定案的删除对全部帧生效。真机（261226）位姿修正可达 9.43 mm——必须先按帧序号划界、
// 再按位置判，二者缺一不可。
//
// 【为什么要两种位姿都判】（261212）实时位姿未命中、但优化后位姿挪进已删区的原料点须拦截；
// 只按优化位姿判又会误伤实时位姿下离已删区很远的点。
//
// 【容差取到体素对角线】（修订 3）显示点按格长分布，同一格里的其余原料点离它最远可达格
// 对角线；容差盖不住就会在重放时把删掉的面重新填上（261211 的老问题，当时靠「整格排除」
// 兜住）。现在由调用方在登记时把容差取到 max(原容差, √3×格长)——见 laserEditTolMm()。
// ============================================================================
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include <opencv2/core.hpp>

#include "pipelines/scan/fivechain/fc_session_resume.h"   // fc::FcDeletedPositions（容差位置索引）

namespace Scanner::pipeline {

/// 体素格键——floor(g·invVoxel)，三轴各占 21 位。激光重放位姿一致性门（laser_pose_consistency.h）数格用
struct LaserEditExclusion {
    static uint64_t cellKey(double gx, double gy, double gz, double invVoxel) {
        const auto qx = static_cast<uint64_t>(static_cast<int64_t>(std::floor(gx * invVoxel)) & 0x1FFFFF);
        const auto qy = static_cast<uint64_t>(static_cast<int64_t>(std::floor(gy * invVoxel)) & 0x1FFFFF);
        const auto qz = static_cast<uint64_t>(static_cast<int64_t>(std::floor(gz * invVoxel)) & 0x1FFFFF);
        return (qx << 42) | (qy << 21) | qz;
    }
};

/// 登记容差（修订 3）：原容差与体素对角线的较大者。续采定案传数据 TSDF 的当前格长，
/// 关闭会话时的未定案集传重放体素；体素非正＝原容差
inline float laserEditTolMm(float baseTolMm, double voxelMm) {
    const float diag = (voxelMm > 0.0) ? static_cast<float>(std::sqrt(3.0) * voxelMm) : 0.0f;
    return std::max(baseTolMm, diag);
}

// ============================================================================
// 激光删除账预筛——粗格位图，只做否定（261211）
//
// 【为什么要】每个原料点逐组查位置索引。真机 18:41 趟数据实测（1464 万个原料点）：只查容差
// 1.9s，带预筛 1.0s。被删位置只占点云的很小一部分（同趟离线估算：2mm 粗格位图置位 1.2%，
// 未被容差排除的原料点里 96% 离任一已删位置都远）——先用位图判「离任一已删位置是否可能
// <margin」，不可能的不必查索引。
// 【口径】每个已删位置按 margin（≥各组容差的最大者）向三轴膨胀置位；容差命中在 margin 内。
// 故预筛只放行、不排除——结果与不预筛逐点相同。位图格数超上限的特大场景逐级放粗粗格，
// 仍超则不预筛。
// ============================================================================
struct LaserEditPrefilter {
    static constexpr double kMaxCells = 268435456.0;   // 32768 万格（位图 32MB）上限

    double cellMm = 2.0;
    double lo[3] = {0.0, 0.0, 0.0};      // 位图原点（世界系 mm；已删位置包围盒低侧再退一格）
    long long n[3] = {0, 0, 0};
    std::vector<uint64_t> bits;

    /// 没有位图＝不预筛
    bool empty() const { return bits.empty(); }

    /// 由全部已删位置建位图。空集／margin 非正／位图过大 → 空（不预筛）；非有限位置不入
    static LaserEditPrefilter build(const std::vector<cv::Point3f>& positions, double marginMm) {
        LaserEditPrefilter pf;
        if (!(marginMm > 0.0)) return pf;
        double lo[3] = {0.0, 0.0, 0.0}, hi[3] = {0.0, 0.0, 0.0};
        bool any = false;
        for (const auto& p : positions) {
            if (!(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z))) continue;
            const double c[3] = {p.x, p.y, p.z};
            for (int k = 0; k < 3; ++k) {
                if (!any || c[k] < lo[k]) lo[k] = c[k];
                if (!any || c[k] > hi[k]) hi[k] = c[k];
            }
            any = true;
        }
        if (!any) return pf;
        pf.cellMm = std::max(2.0, 2.0 * marginMm);     // 粗格 ≥ 2×margin：膨胀一格够用
        double cells = 0.0;
        for (;;) {
            cells = 1.0;
            for (int k = 0; k < 3; ++k) {
                pf.n[k] = static_cast<long long>(std::floor((hi[k] - lo[k]) / pf.cellMm)) + 3;
                cells *= static_cast<double>(pf.n[k]);
            }
            if (cells <= kMaxCells || pf.cellMm >= 64.0) break;
            pf.cellMm *= 2.0;
        }
        if (!(cells <= kMaxCells)) return LaserEditPrefilter{};
        for (int k = 0; k < 3; ++k) pf.lo[k] = lo[k] - pf.cellMm;
        pf.bits.assign(static_cast<size_t>(cells / 64.0) + 1, 0);
        const double inv = 1.0 / pf.cellMm;
        for (const auto& p : positions) {
            if (!(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z))) continue;
            const double c[3] = {p.x, p.y, p.z};
            long long a[3], b[3];
            for (int k = 0; k < 3; ++k) {
                a[k] = std::max(0LL, static_cast<long long>(std::floor((c[k] - marginMm - pf.lo[k]) * inv)));
                b[k] = std::min(pf.n[k] - 1,
                                static_cast<long long>(std::floor((c[k] + marginMm - pf.lo[k]) * inv)));
            }
            for (long long x = a[0]; x <= b[0]; ++x)
                for (long long y = a[1]; y <= b[1]; ++y)
                    for (long long z = a[2]; z <= b[2]; ++z) {
                        const long long idx = (x * pf.n[1] + y) * pf.n[2] + z;
                        pf.bits[static_cast<size_t>(idx >> 6)] |= 1ull << (static_cast<unsigned>(idx) & 63u);
                    }
        }
        return pf;
    }

    /// (gx,gy,gz) 是否可能离某个已删位置 <margin。没有位图＝可能；包围盒外／NaN＝不可能
    bool maybeNear(double gx, double gy, double gz) const {
        if (bits.empty()) return true;
        const double g[3] = {gx, gy, gz};
        long long idx = 0;
        for (int k = 0; k < 3; ++k) {
            const double v = (g[k] - lo[k]) / cellMm;
            if (!(v >= 0.0) || !(v < static_cast<double>(n[k]))) return false;
            idx = idx * n[k] + static_cast<long long>(v);
        }
        return ((bits[static_cast<size_t>(idx >> 6)] >> (static_cast<unsigned>(idx) & 63u)) & 1u) != 0;
    }
};

/// ============================================================================
/// 激光删除账——带「定案水位」的已删位置集（见文件头）
/// ============================================================================
struct LaserEditLedger {
    static constexpr uint64_t kAllFrames = std::numeric_limits<uint64_t>::max();

    /// 一次登记：已删位置索引（带容差；查询＝一次哈希查找，自带快速否定）＋对哪些帧生效
    struct Group {
        std::shared_ptr<const fc::FcDeletedPositions> index;
        uint64_t maxObs = kAllFrames;
    };

    std::vector<Group> groups;                           // 每次登记一组（按登记先后）
    /// 预筛（preparePrefilter 建；只加速、不改结果）。不可变，拷贝账本只增引用
    std::shared_ptr<const LaserEditPrefilter> prefilter;

    bool empty() const { return groups.empty(); }
    size_t groupCount() const { return groups.size(); }
    size_t positionCount() const {
        size_t n = 0;
        for (const auto& g : groups) n += g.index ? g.index->size() : 0;
        return n;
    }

    /// 登记一批被删显示点（livePositions＝删除时的世界位置）及其定案水位与容差
    ///（容差由调用方按 laserEditTolMm 取）。空集／容差非正 → 不登记
    void add(const std::vector<cv::Point3f>& livePositions, uint64_t maxObs, float tolMm = 0.5f) {
        if (livePositions.empty() || !(tolMm > 0.0f)) return;
        auto idx = fc::FcDeletedPositions::build(livePositions, tolMm);
        if (!idx || idx->empty()) return;
        groups.push_back(Group{std::move(idx), maxObs});
        prefilter.reset();                  // 新位置不在旧位图里：预筛作废，须重调 preparePrefilter
    }

    /// 预筛：重放逐点查表前调用一次。不调用只是慢（每个原料点逐组查表），结果不变；
    /// 之后若再 add 须重调。裕量取各组容差的最大者
    void preparePrefilter() {
        std::vector<cv::Point3f> all;
        size_t total = 0;
        for (const auto& g : groups)
            if (g.index) total += g.index->size();
        all.reserve(total);
        double margin = 0.0;
        for (const auto& g : groups) {
            if (!g.index) continue;
            margin = std::max(margin, static_cast<double>(g.index->tolMm()));
            g.index->forEach([&all](const cv::Point3f& q) { all.push_back(q); });
        }
        prefilter = std::make_shared<const LaserEditPrefilter>(
            LaserEditPrefilter::build(all, margin + 1e-3));
    }

    /// 原料点（相机系 q，按位姿 g = R·q + t 落位）在观测序号为 obsIdx 的帧里是否排除：
    /// 落在任一「水位晚于该帧」的组的已删位置容差内
    bool excluded(float qx, float qy, float qz, const double R[9], const double t[3],
                  uint64_t obsIdx) const {
        const double gx = R[0] * qx + R[1] * qy + R[2] * qz + t[0];
        const double gy = R[3] * qx + R[4] * qy + R[5] * qz + t[1];
        const double gz = R[6] * qx + R[7] * qy + R[8] * qz + t[2];
        if (prefilter && !prefilter->maybeNear(gx, gy, gz)) return false;   // 预筛：只做否定
        const float fx = static_cast<float>(gx), fy = static_cast<float>(gy),
                    fz = static_cast<float>(gz);
        for (const auto& g : groups) {
            if (obsIdx >= g.maxObs || !g.index) continue;
            if (g.index->isDeleted(fx, fy, fz)) return true;
        }
        return false;
    }

    /// 双位姿过滤（实时位姿 + 优化后位姿兜底，均受 obsIdx < maxObs 水位保护）：
    /// ① 先按实时位姿 (R_init, t_init) 排除（抗大位移修正）；② 再按优化后位姿 (R_opt, t_opt)
    /// 拦截经 GBA 微调后挪进已删区域的漏网点；定案之后的新帧两组都不命中。
    /// 保留点按原序追加到 kept，返回保留点数
    size_t filterDualPose(const std::vector<float>& xyz,
                          const double R_init[9], const double t_init[3],
                          const double R_opt[9], const double t_opt[3],
                          uint64_t obsIdx, std::vector<float>& kept) const {
        if (groups.empty()) return xyz.size() / 3;
        const size_t n = xyz.size() / 3;
        size_t keep = 0;
        for (size_t i = 0; i < n; ++i) {
            const float qx = xyz[3 * i], qy = xyz[3 * i + 1], qz = xyz[3 * i + 2];
            if (excluded(qx, qy, qz, R_init, t_init, obsIdx)) continue;
            if (excluded(qx, qy, qz, R_opt, t_opt, obsIdx)) continue;
            kept.push_back(qx);
            kept.push_back(qy);
            kept.push_back(qz);
            ++keep;
        }
        return keep;
    }
};

} // namespace Scanner::pipeline
