#pragma once
// ============================================================================
// pointcloud_final_source.h — 终版点云来源与三级回退判定（纯逻辑；261220 立，261226 三期全切修订）
// 设计：docs/plans/2026-12-26-点云融合切换TSDF-三期全切-design.md §6.2／§6.3
// ----------------------------------------------------------------------------
// 底层点云数组（入仓／scan_laser_final.ply／导出／后处理输入）的收工终版来源，三级回退（261226 三期全切）：
//   ① TsdfReplay ＝ 收工重放里数据 TSDF 重放表的零交叉表面点（与成品网格同格长）；
//   ② Z6Vertices ＝ Z6 收工构网的顶点（一期实现，留作回退）；
//   ③ None       ＝ 都不成形——02 不替换，保留仓库里的会话层快照（停采全量快照），标降级。
// 取舍原则：宁要完整的次优，不要残缺的主选（重放有一帧失败就不当终版）。
// 法线一律由框架算视线法线（computeViewNormals，见下）。
// 本头只有纯函数：不触 GPU、不读配置、不依赖 CUDA；接线在 GlobalOptimObject。
//
// 【为什么是视线法线而不是真表面法线】这份法线有两个消费方：关闭会话后的头灯着色，以及
// 后处理法线阶段给 PCA 法线定「朝外」符号（mesh_normal_est 逐点 dot(PCA, 参考) < 0 即翻）。
// 后者只需要参考方向平滑、且永远在朝外一侧。真表面法线若按网格面绕向估计，在 0.3 mm 档
// 大扫描的 Z6 网格上方向不可靠（相邻顶点 24% 相反、48% 夹角 >60°；平滑 PCA 到 3 mm 邻域
// 也不够），离线用真实 558 万点实测：绕向法线做参考 19% 的点背向相机、PCA 参考仍 8~10%，
// 视线法线 0.33%。
// ============================================================================
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace Scanner::pipeline {


/// 视线法线：每个点的法线＝指向**最近采集光心**的单位向量（3*n 交错）。
/// camCenters＝3*K 交错（重放各帧实际使用的位姿 t）。点数×光心数过大时对光心按步长抽稀
/// （上限约 2 亿次点积，确定性）——光心沿扫描轨迹密集，抽稀后最近的仍是近处光心。
/// 光心与点重合（零向量）→ 该点法线为 0；camCenters 空 → 返回空。
inline std::vector<float> computeViewNormals(const std::vector<float>& xyz,
                                             const std::vector<double>& camCenters) {
    const size_t n = xyz.size() / 3;
    const size_t k = camCenters.size() / 3;
    std::vector<float> nrm;
    if (n == 0 || k == 0) return nrm;
    nrm.assign(3 * n, 0.0f);
    constexpr double kMaxProducts = 2.0e8;
    const double products = static_cast<double>(n) * static_cast<double>(k);
    const size_t stride = products > kMaxProducts
        ? static_cast<size_t>((products + kMaxProducts - 1.0) / kMaxProducts) : 1;
    for (size_t i = 0; i < n; ++i) {
        const double px = xyz[3 * i], py = xyz[3 * i + 1], pz = xyz[3 * i + 2];
        double best = std::numeric_limits<double>::max();
        size_t bi = 0;
        for (size_t c = 0; c < k; c += stride) {
            const double dx = camCenters[3 * c] - px;
            const double dy = camCenters[3 * c + 1] - py;
            const double dz = camCenters[3 * c + 2] - pz;
            const double d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < best) { best = d2; bi = c; }
        }
        const double vx = camCenters[3 * bi] - px;
        const double vy = camCenters[3 * bi + 1] - py;
        const double vz = camCenters[3 * bi + 2] - pz;
        const double L = std::sqrt(vx * vx + vy * vy + vz * vz);
        if (L > 0.0) {
            nrm[3 * i] = static_cast<float>(vx / L);
            nrm[3 * i + 1] = static_cast<float>(vy / L);
            nrm[3 * i + 2] = static_cast<float>(vz / L);
        }
    }
    return nrm;
}


/// 终版点云来源（GlobalOptimOutput.finalCloudSource；三期全切 §6.3）
enum class FinalCloudSource : uint8_t {
    None = 0,         // 未替换：02 保留仓库里的会话层快照（停采时的全量快照），质量 Degraded
    TsdfReplay = 1,   // 收工重放里数据 TSDF 重放表的零交叉表面点（与成品网格同格长）
    Z6Vertices = 2,   // Z6 收工构网的顶点（回退第 2 级）
};

inline const char* finalCloudSourceName(FinalCloudSource s) {
    switch (s) {
        case FinalCloudSource::TsdfReplay: return "数据 TSDF 重放";
        case FinalCloudSource::Z6Vertices: return "Z6 构网顶点（回退）";
        default:                          return "未替换（保留会话层快照）";
    }
}

inline bool hasCamCenters(const std::vector<double>& camCenters) {
    return camCenters.size() >= 3 && camCenters.size() % 3 == 0;
}

/// Z6 构网是否成形：长度是 3 的倍数、顶点 ≥3、三角 ≥1、索引不越界（与一期 selectFinalCloud 同一判据）
inline bool z6MeshWellFormed(const std::vector<float>& verts, const std::vector<uint32_t>& tris) {
    const size_t nv = verts.size() / 3;
    if (verts.size() % 3 != 0 || tris.size() % 3 != 0 || nv < 3 || tris.size() / 3 < 1) return false;
    for (uint32_t i : tris)
        if (i >= nv) return false;
    return true;
}

/// 三级回退判定结果
struct FinalCloudChoice {
    FinalCloudSource source = FinalCloudSource::None;
    std::vector<float> xyz;    // 3*n；source=None 时为空
    std::vector<float> nrm;    // 3*n 视线法线，与 xyz 等长
    std::string reason;        // 回退原因（逐级以「；」追加；source=None 时非空）
};

/// 三级回退：① 数据 TSDF 重放（tsdfReplayOk＝表建成且无失败帧；点非空、长度成 3 的倍数、有采集光心）
/// → ② Z6 构网顶点（成形且有采集光心）→ ③ None（调用方保留会话层快照）。
/// 宁要完整的次优，不要残缺的主选：①有一帧失败即整体让位。
inline FinalCloudChoice chooseFinalCloud(bool tsdfReplayOk, std::vector<float> tsdfXyz,
                                         const std::vector<double>& tsdfCamCenters,
                                         const std::vector<float>& z6Verts,
                                         const std::vector<uint32_t>& z6Tris,
                                         const std::vector<double>& z6CamCenters) {
    FinalCloudChoice c;
    if (tsdfReplayOk && !tsdfXyz.empty() && tsdfXyz.size() % 3 == 0 && hasCamCenters(tsdfCamCenters)) {
        c.source = FinalCloudSource::TsdfReplay;
        c.nrm = computeViewNormals(tsdfXyz, tsdfCamCenters);
        c.xyz = std::move(tsdfXyz);
        return c;
    }
    if (!tsdfReplayOk)             c.reason = "数据 TSDF 重放表未建成或有失败帧";
    else if (tsdfXyz.empty())      c.reason = "数据 TSDF 重放无表面点";
    else if (tsdfXyz.size() % 3)   c.reason = "数据 TSDF 重放点数据不成形";
    else                           c.reason = "数据 TSDF 重放无采集光心";
    if (z6MeshWellFormed(z6Verts, z6Tris) && hasCamCenters(z6CamCenters)) {
        c.source = FinalCloudSource::Z6Vertices;
        c.xyz = z6Verts;
        c.nrm = computeViewNormals(c.xyz, z6CamCenters);
        return c;
    }
    c.reason += "；Z6 构网无产出、不成形或无采集光心";
    return c;
}


} // namespace Scanner::pipeline
