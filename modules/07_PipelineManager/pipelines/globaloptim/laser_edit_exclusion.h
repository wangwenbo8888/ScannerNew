#pragma once
// ============================================================================
// laser_edit_exclusion.h — 激光编辑排除（按来源帧原料点；纯逻辑，261206）
//
// 【为什么要】扫描中圈选删除的激光点在关闭会话后「又回来」：全局优化的激光重放是把
// 每帧缓存的原材料点按优化后位姿重新融合一遍，原口径只在终版云上「按位置 0.5mm 剔除」
// ——而全局优化会把点位挪毫米级（真机趟 3：原料点位移中位 3.0mm，仅 1.5% 的点 <0.5mm，
// 被删 28.5 万点只拦住 4.5 万）。
//
// 【做法】融合算子（09 laser_cloud_fuse_cuda）里每个融合点的位置＝落进该体素格的
// **第一个原料点**（「代表点」），同格其余原料点是「并入点」。被删的融合点位置因此
// 本身就是某一帧的一个原料点按实时位姿算出的世界位置；重放时对每个原料点按
// **实时位姿**（R_init/t_init——用户删除时它所在的位置）求体素格，落在被删格里的
// 原料点（代表点＋并入点）一律不参与重放。无论优化把位姿修正多少，被删体素都不会被
// 同一批原料重新填上；邻格原料不受影响（不会像「放大容差」那样误伤被删噪点旁边的
// 真实表面）。
//
// 体素量化与算子同一口径：floor(g / voxel)（世界系原点起算），三轴各 21 位打包。
// 代表点位置取自 3D 视图顶点（＝GPU 单精度融合点），本头按双精度重算同一原料点的
// 世界位置，两者在格界附近可能相差 ~1e-4mm 而落到邻格——建表时对每个被删位置取
// ±eps 八角的格一并登记（eps=1.5e-4mm；不在格界附近时八角同格，不扩大范围）。
// ============================================================================
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <limits>
#include <memory>
#include <unordered_set>
#include <vector>

#include <opencv2/core.hpp>

#include "pipelines/scan/fivechain/fc_session_resume.h"   // fc::FcDeletedPositions（容差位置索引）

namespace Scanner::pipeline {

struct LaserEditExclusion {
    double voxelSizeMm = 0.5;
    std::vector<uint64_t> cells;         // 被删体素格的格键（升序去重；查表＝二分）

    bool empty() const { return cells.empty(); }

    /// 体素格键——与 09 laser_cloud_fuse_cuda 同一量化：floor(g·invVoxel)，三轴各占 21 位
    static uint64_t cellKey(double gx, double gy, double gz, double invVoxel) {
        const auto qx = static_cast<uint64_t>(static_cast<int64_t>(std::floor(gx * invVoxel)) & 0x1FFFFF);
        const auto qy = static_cast<uint64_t>(static_cast<int64_t>(std::floor(gy * invVoxel)) & 0x1FFFFF);
        const auto qz = static_cast<uint64_t>(static_cast<int64_t>(std::floor(gz * invVoxel)) & 0x1FFFFF);
        return (qx << 42) | (qy << 21) | qz;
    }

    /// 建表：livePositions＝被删融合点的世界位置（按实时位姿融合时的位置）。空集或
    /// 体素非正 → 返回 false（不启用，原行为）
    static bool build(const std::vector<cv::Point3f>& livePositions, double voxelSizeMm,
                      LaserEditExclusion& out) {
        out.cells.clear();
        out.voxelSizeMm = voxelSizeMm;
        if (livePositions.empty() || !(voxelSizeMm > 0.0)) return false;
        const double inv = 1.0 / voxelSizeMm;
        constexpr double kEps = 1.5e-4;
        // 261211：存成升序格键数组而不是哈希集合——百万级位置时哈希集合逐个分配节点，
        // 建表比位置索引本身还慢（真机 18:41 趟 138 万位置：哈希集合 215ms、排序数组 33ms；
        // 同批位置的位置索引 150ms）；查表前有预筛（LaserEditPrefilter），走到二分的点很少
        out.cells.reserve(livePositions.size());
        for (const auto& p : livePositions) {
            if (!(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z))) continue;
            // 不在格界附近时 ±eps 八角同格——只登记一次
            const uint64_t k0 = cellKey(p.x - kEps, p.y - kEps, p.z - kEps, inv);
            const uint64_t k1 = cellKey(p.x + kEps, p.y + kEps, p.z + kEps, inv);
            if (k0 == k1) {
                out.cells.push_back(k0);
                continue;
            }
            for (int c = 0; c < 8; ++c)
                out.cells.push_back(cellKey(p.x + ((c & 1) ? kEps : -kEps),
                                            p.y + ((c & 2) ? kEps : -kEps),
                                            p.z + ((c & 4) ? kEps : -kEps), inv));
        }
        std::sort(out.cells.begin(), out.cells.end());
        out.cells.erase(std::unique(out.cells.begin(), out.cells.end()), out.cells.end());
        return true;
    }

    /// 世界位置 (gx,gy,gz) 是否落在被删格里（与融合算子同一量化）
    bool containsCell(double gx, double gy, double gz) const {
        return !cells.empty() &&
               std::binary_search(cells.begin(), cells.end(),
                                  cellKey(gx, gy, gz, 1.0 / voxelSizeMm));
    }

    /// 原料点（相机系 q，float——与重放原料同型）按实时位姿放到世界系后是否落在被删格。
    /// 位姿约定同融合算子：g = R·q + t（R 行主存）
    bool excluded(float qx, float qy, float qz, const double R[9], const double t[3]) const {
        const double gx = R[0] * qx + R[1] * qy + R[2] * qz + t[0];
        const double gy = R[3] * qx + R[4] * qy + R[5] * qz + t[1];
        const double gz = R[6] * qx + R[7] * qy + R[8] * qz + t[2];
        return containsCell(gx, gy, gz);
    }

    /// 过滤一帧原料（交错 xyz）：保留点按原序追加到 kept（不先清空），返回保留点数
    size_t filter(const std::vector<float>& xyz, const double R[9], const double t[3],
                  std::vector<float>& kept) const {
        const size_t n = xyz.size() / 3;
        size_t keep = 0;
        for (size_t i = 0; i < n; ++i) {
            if (excluded(xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2], R, t)) continue;
            kept.push_back(xyz[3 * i]);
            kept.push_back(xyz[3 * i + 1]);
            kept.push_back(xyz[3 * i + 2]);
            ++keep;
        }
        return keep;
    }
};

// ============================================================================
// 激光删除账预筛——粗格位图，只做否定（261211）
//
// 【为什么要】整格判定（见下 LaserEditLedger）给每个原料点多一次查表。真机 18:41 趟数据
// 实测（1464 万个原料点）：只查容差 1.9s，再加整格 2.6s，带预筛 1.0s。被删位置只占点云的
// 很小一部分（同趟离线估算：2mm 粗格位图置位 1.2%，未被容差排除的原料点里 96% 离任一
// 已删位置都远）——先用位图判「离任一已删位置是否可能 <margin」，不可能的两种判定都不必查。
// 【口径】每个已删位置按 margin（≥容差与体素格对角线，调用方给）向三轴膨胀置位。容差命中
// 在 margin 内；整格命中＝与已删位置同格，距离 ≤ 格对角线 ≤ margin。故预筛只放行、不排除
// ——结果与不预筛逐点相同。位图格数超上限的特大场景逐级放粗粗格，仍超则不预筛。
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
/// 激光删除账——带「定案水位」的排除集（261206）
///
/// 【为什么要】人工报「删除了那一部分的点后，继续扫描，扫描仪没动，那一部分的点扫描不
/// 出来了」。圈选删除只删了视图与仓库里的点，融合算子（显存体素哈希）里的体素还在——
/// 不动扫描仪重扫，新打的激光点全落进这些「还占着」的体素，被当作重复点，那一块就一直
/// 空着。现续采（M 启采）时把已删点从融合算子里真正移除，此前的删除就此**定案**；关闭
/// 会话的重放只对「定案之前的帧」排除这些体素格里的原料点——定案之后重扫进同一格的点
/// 是新的，不排除。关闭会话时仍未定案的删除（暂停期间删的）对全部帧生效（原口径）。
///
/// 水位＝定案时刻的观测帧数：帧的观测序号 < 水位才排除。同一位置多次定案各组独立判
///（点只要落在任一「水位晚于该帧」的组里就排除——等价于取最大水位）。判据两条，满足其一
/// 即排除：
///   ① 容差：原料点按实时位姿落位后，距任一已删位置 ≤ 容差（缺省 0.5mm，与仓库
///      syncEditExclusions、原「终版云按位置 0.5mm 剔除」同口径——被删格边界外侧容差内的
///      邻格点也算，否则删除区域边缘会留一圈毛边）；
///   ② 整格（261211）：原料点按实时位姿落位后，落在任一已删位置所在的体素格里。
/// 【为什么要 ②】显示点只是落进该格的第一个原料点（09 laser_cloud_fuse_cuda「代表点」），
/// 同格其余原料点（并入点）离它最远可达 0.87mm（0.5mm 格的对角线）——容差 0.5mm 盖不住。
/// 人工报「扫描中删了很多点，全局优化后蹦出很多噪点，都在删过的位置、不在工件上」
///（261211 18:41 趟）：离线复算终版云，圈过的格子里离显示点 >0.5mm 的并入点漏网 1.7 万个，
/// 重放时把已删的格重新填上，终版离面点里 4,729 个由此而来（扫描中已删、关会话后才出现；
/// 补上 ② 后消失，邻格与定案之后重扫的新点不受影响）。
/// ============================================================================
struct LaserEditLedger {
    static constexpr uint64_t kAllFrames = std::numeric_limits<uint64_t>::max();

    /// 一次登记：已删位置索引（容差内命中；查询＝一次哈希查找，自带快速否定）＋被删位置
    /// 所在的体素格（整格命中）＋对哪些帧生效
    struct Group {
        std::shared_ptr<const fc::FcDeletedPositions> index;
        std::shared_ptr<const LaserEditExclusion> cells;   // 261211 整格排除；不可变，拷贝账本只增引用
        uint64_t maxObs = kAllFrames;
    };

    double voxelSizeMm = 0.5;
    std::vector<Group> groups;                           // 每次登记一组（按登记先后）
    /// 261211 预筛（preparePrefilter 建；只加速、不改结果）。不可变，拷贝账本只增引用
    std::shared_ptr<const LaserEditPrefilter> prefilter;

    bool empty() const { return groups.empty(); }
    size_t groupCount() const { return groups.size(); }
    size_t positionCount() const {
        size_t n = 0;
        for (const auto& g : groups) n += g.index ? g.index->size() : 0;
        return n;
    }

    /// 登记一批被删融合点（livePositions＝按实时位姿融合时的世界位置）及其定案水位。
    /// 空集或体素非正 → 不登记
    void add(const std::vector<cv::Point3f>& livePositions, uint64_t maxObs,
             float tolMm = 0.5f) {
        // 261212 容差随体素格长自适应：0.5mm 格保持 0.5mm（零回归），1.0mm+ 粗格按 0.75×格长
        // 覆盖邻格边界毛刺，防止圈删后全局优化边缘蹦点
        const float effTol = (voxelSizeMm > 0.0)
            ? std::max(tolMm, static_cast<float>(voxelSizeMm * 0.75))
            : tolMm;
        auto idx = fc::FcDeletedPositions::build(livePositions, effTol);
        if (!idx || idx->empty() || !(voxelSizeMm > 0.0)) return;   // 空集／体素非正＝不登记
        auto cells = std::make_unique<LaserEditExclusion>();
        LaserEditExclusion::build(livePositions, voxelSizeMm, *cells);
        groups.push_back(Group{std::move(idx), std::move(cells), maxObs});
        prefilter.reset();                  // 新位置不在旧位图里：预筛作废，须重调 preparePrefilter
    }
    /// 合并另一本账（各组并入）
    void merge(const LaserEditLedger& other) {
        for (const auto& g : other.groups) groups.push_back(g);
        prefilter.reset();
    }
    /// 由一批位置建账（缺省对所有帧、容差 0.5mm）
    static LaserEditLedger fromPositions(const std::vector<cv::Point3f>& livePositions,
                                         double voxelSizeMm,
                                         uint64_t maxObs = kAllFrames, float tolMm = 0.5f) {
        LaserEditLedger l;
        l.voxelSizeMm = voxelSizeMm;
        l.add(livePositions, maxObs, tolMm);
        return l;
    }
    /// 261211 预筛：重放逐点查表前调用一次。不调用只是慢（每个原料点逐组查表），结果不变；
    /// 之后若再 add／merge 须重调。裕量取各组容差与体素格对角线的最大者
    void preparePrefilter() {
        std::vector<cv::Point3f> all;
        size_t total = 0;
        for (const auto& g : groups)
            if (g.index) total += g.index->size();
        all.reserve(total);
        double margin = voxelSizeMm > 0.0 ? voxelSizeMm * std::sqrt(3.0) : 0.0;
        for (const auto& g : groups) {
            if (!g.index) continue;
            margin = std::max(margin, static_cast<double>(g.index->tolMm()));
            g.index->forEach([&all](const cv::Point3f& q) { all.push_back(q); });
        }
        prefilter = std::make_shared<const LaserEditPrefilter>(
            LaserEditPrefilter::build(all, margin + 1e-3));
    }

    /// 原料点（相机系 q，按实时位姿 g = R·q + t 落位）在观测序号为 obsIdx 的帧里是否排除：
    /// 落在任一「水位晚于该帧」的组的已删位置容差内，或该组任一已删位置所在的体素格里
    bool excluded(float qx, float qy, float qz, const double R[9], const double t[3],
                  uint64_t obsIdx) const {
        const double gx = R[0] * qx + R[1] * qy + R[2] * qz + t[0];
        const double gy = R[3] * qx + R[4] * qy + R[5] * qz + t[1];
        const double gz = R[6] * qx + R[7] * qy + R[8] * qz + t[2];
        if (prefilter && !prefilter->maybeNear(gx, gy, gz)) return false;   // 261211 预筛：只做否定
        const float fx = static_cast<float>(gx), fy = static_cast<float>(gy),
                    fz = static_cast<float>(gz);
        for (const auto& g : groups) {
            if (obsIdx >= g.maxObs || !g.index) continue;
            if (g.index->isDeleted(fx, fy, fz)) return true;
            if (g.cells && g.cells->containsCell(gx, gy, gz)) return true;   // 261211 整格
        }
        return false;
    }
    /// 过滤一帧原料（交错 xyz；观测序号 obsIdx）：保留点按原序追加到 kept，返回保留点数
    size_t filter(const std::vector<float>& xyz, const double R[9], const double t[3],
                  uint64_t obsIdx, std::vector<float>& kept) const {
        if (groups.empty()) return xyz.size() / 3;
        const size_t n = xyz.size() / 3;
        size_t keep = 0;
        for (size_t i = 0; i < n; ++i) {
            if (excluded(xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2], R, t, obsIdx)) continue;
            kept.push_back(xyz[3 * i]);
            kept.push_back(xyz[3 * i + 1]);
            kept.push_back(xyz[3 * i + 2]);
            ++keep;
        }
        return keep;
    }

    /// 261212 双位姿过滤（实时位姿 + 优化后位姿兜底，均受 obsIdx < maxObs 水位保护）：
    /// ① 先按实时位姿 (R_init, t_init) 排除落入被删格/容差的原料点（抗大位移修正）；
    /// ② 再按优化后位姿 (R_opt, t_opt) 拦截经 GBA 微调后挪进已删区域的漏网点，
    ///    使 Z6 GPU 终局构网与仓库点云同步彻底干净，同时绝不误伤续采定案后的新帧。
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
