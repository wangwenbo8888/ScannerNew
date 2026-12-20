#pragma once
// ============================================================================
// pointcloud_final_source.h — 终版点云来源（纯逻辑；261220）
// 设计：docs/plans/2026-12-20-点云融合切换TSDF-design.md §5
// ----------------------------------------------------------------------------
// 底层点云数组（入仓/scan_laser_final.ply/导出/后处理输入）的收工终版来源：
//   FirstPoint＝现役首点代表重放（代码缺省＝旧配置零回归）；
//   Tsdf      ＝Z6 那次 TSDF 重放（LiveMeshGpuBuilder）的构网顶点＋视线法线
//               （指向最近采集光心的单位向量；261220 真机验证后定稿，见 §11-8）。
// 本头只有「解析／视线法线／选源」三件纯函数：不触 GPU、不读配置、不依赖 CUDA，
// 接线在 GlobalOptimObject（构网器产出→selectFinalCloud→laserXyzFinal/NrmFinal）。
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

enum class PointcloudFinalMode {
    FirstPoint = 0,   // 现役首点代表重放
    Tsdf = 1,         // TSDF 构网顶点＋视线法线（config operators.pointcloud_fusion.finalCloud="tsdf"）
};

/// 配置串→枚举（大小写不敏感："tsdf"／"firstpoint"，另收 first_point／first-point）。
/// 认不出→返回 fallback，并把原文写进 *unrecognized（非空时）供调用方告警。
inline PointcloudFinalMode parsePointcloudFinalMode(const std::string& text,
                                                    PointcloudFinalMode fallback,
                                                    std::string* unrecognized = nullptr) {
    std::string lower;
    lower.reserve(text.size());
    for (char c : text)
        lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    if (lower == "tsdf") return PointcloudFinalMode::Tsdf;
    if (lower == "firstpoint" || lower == "first_point" || lower == "first-point")
        return PointcloudFinalMode::FirstPoint;
    if (unrecognized) *unrecognized = text;
    return fallback;
}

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

/// 选源结果
struct FinalCloudPick {
    std::vector<float> xyz;    // 3*n 交错
    std::vector<float> nrm;    // 3*n 交错，与 xyz 等长（首点源＝传入法线原样，可为空）
    bool usedTsdf = false;     // true＝取自 TSDF 构网顶点
    std::string reason;        // wantTsdf 且回退时的原因（成功或未要求时为空）
};

/// 终版点云选源。
///   wantTsdf=false → 首点结果原样返回（逐位不动＝零回归）。
///   wantTsdf=true  且 tsdfVerts/tsdfTris 成形（长度是 3 的倍数、顶点 ≥3、三角 ≥1、
///                  索引不越界）且有采集光心（camCenters＝3*K，K≥1）→ xyz＝顶点、
///                  nrm＝视线法线（指向最近采集光心）；
///   否则回退首点并写 reason（调用方记 WARN）。
inline FinalCloudPick selectFinalCloud(bool wantTsdf,
                                       std::vector<float> firstXyz,
                                       std::vector<float> firstNrm,
                                       const std::vector<float>& tsdfVerts,
                                       const std::vector<uint32_t>& tsdfTris,
                                       const std::vector<double>& camCenters) {
    FinalCloudPick p;
    if (!wantTsdf) {
        p.xyz = std::move(firstXyz);
        p.nrm = std::move(firstNrm);
        return p;
    }
    const size_t nv = tsdfVerts.size() / 3;
    const size_t nt = tsdfTris.size() / 3;
    const bool hasCam = camCenters.size() >= 3 && camCenters.size() % 3 == 0;
    bool ok = tsdfVerts.size() % 3 == 0 && tsdfTris.size() % 3 == 0 && nv >= 3 && nt >= 1;
    if (ok) {
        for (uint32_t i : tsdfTris) {
            if (i >= nv) { ok = false; break; }
        }
    }
    if (!ok) {
        p.xyz = std::move(firstXyz);
        p.nrm = std::move(firstNrm);
        p.reason = "TSDF 构网无产出或不成形（顶点=" + std::to_string(nv) +
                   " 三角=" + std::to_string(nt) + "）";
        return p;
    }
    if (!hasCam) {
        p.xyz = std::move(firstXyz);
        p.nrm = std::move(firstNrm);
        p.reason = "TSDF 构网成形但无采集光心（无法确定法线朝外一侧）";
        return p;
    }
    p.xyz = tsdfVerts;
    p.nrm = computeViewNormals(p.xyz, camCenters);
    p.usedTsdf = true;
    return p;
}

} // namespace Scanner::pipeline
