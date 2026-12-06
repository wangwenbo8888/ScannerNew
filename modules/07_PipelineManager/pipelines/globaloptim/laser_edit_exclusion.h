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
#include <unordered_set>
#include <vector>

#include <opencv2/core.hpp>

#include "pipelines/scan/fivechain/fc_session_resume.h"   // fc::FcDeletedPositions（容差位置索引）

namespace Scanner::pipeline {

struct LaserEditExclusion {
    double voxelSizeMm = 0.5;
    std::unordered_set<uint64_t> cells;   // 被删体素格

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
        out.cells.reserve(livePositions.size() * 2);
        for (const auto& p : livePositions) {
            for (int c = 0; c < 8; ++c)
                out.cells.insert(cellKey(p.x + ((c & 1) ? kEps : -kEps),
                                         p.y + ((c & 2) ? kEps : -kEps),
                                         p.z + ((c & 4) ? kEps : -kEps), inv));
        }
        return true;
    }

    /// 原料点（相机系 q，float——与重放原料同型）按实时位姿放到世界系后是否落在被删格。
    /// 位姿约定同融合算子：g = R·q + t（R 行主存）
    bool excluded(float qx, float qy, float qz, const double R[9], const double t[3]) const {
        const double gx = R[0] * qx + R[1] * qy + R[2] * qz + t[0];
        const double gy = R[3] * qx + R[4] * qy + R[5] * qz + t[1];
        const double gz = R[6] * qx + R[7] * qy + R[8] * qz + t[2];
        return cells.count(cellKey(gx, gy, gz, 1.0 / voxelSizeMm)) != 0;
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
///（点只要落在任一「水位晚于该帧」的组里就排除——等价于取最大水位）。判据＝原料点按
/// 实时位姿落位后，距任一已删位置 ≤ 容差（缺省 0.5mm，与仓库 syncEditExclusions、原
/// 「终版云按位置 0.5mm 剔除」同口径——被删格边界外侧容差内的邻格点也算，否则删除区域
/// 边缘会留一圈毛边）。
/// ============================================================================
struct LaserEditLedger {
    static constexpr uint64_t kAllFrames = std::numeric_limits<uint64_t>::max();

    /// 一次登记：已删位置索引（容差内命中；查询＝一次哈希查找，自带快速否定）＋对哪些帧生效
    struct Group {
        std::shared_ptr<const fc::FcDeletedPositions> index;
        uint64_t maxObs = kAllFrames;
    };

    double voxelSizeMm = 0.5;
    std::vector<Group> groups;                           // 每次登记一组（按登记先后）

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
        auto idx = fc::FcDeletedPositions::build(livePositions, tolMm);
        if (!idx || idx->empty() || !(voxelSizeMm > 0.0)) return;   // 空集／体素非正＝不登记
        groups.push_back(Group{std::move(idx), maxObs});
    }
    /// 合并另一本账（各组并入）
    void merge(const LaserEditLedger& other) {
        for (const auto& g : other.groups) groups.push_back(g);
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
    /// 原料点（相机系 q，按实时位姿 g = R·q + t 落位）在观测序号为 obsIdx 的帧里是否排除：
    /// 落在任一「水位晚于该帧」的组的已删位置容差内
    bool excluded(float qx, float qy, float qz, const double R[9], const double t[3],
                  uint64_t obsIdx) const {
        const double gx = R[0] * qx + R[1] * qy + R[2] * qz + t[0];
        const double gy = R[3] * qx + R[4] * qy + R[5] * qz + t[1];
        const double gz = R[6] * qx + R[7] * qy + R[8] * qz + t[2];
        const float fx = static_cast<float>(gx), fy = static_cast<float>(gy),
                    fz = static_cast<float>(gz);
        for (const auto& g : groups)
            if (obsIdx < g.maxObs && g.index && g.index->isDeleted(fx, fy, fz)) return true;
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
};

} // namespace Scanner::pipeline
