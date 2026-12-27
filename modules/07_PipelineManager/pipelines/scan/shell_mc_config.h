#pragma once
// ============================================================================
// shell_mc_config.h — 收工 TSDF＋MC 的配置读取（纯逻辑；261227 融合构网退役至两条线）
// ----------------------------------------------------------------------------
// 设计：docs/plans/2026-12-27-融合构网退役至两条线-design.md §3.5
// ScanPipeline::configure 调用。只解析 nlohmann::json：不触 GPU、不读文件、不打日志。
//   · shellMcSettingsOf：读 config tsdf_shell_mc.* 与 global_optim.tsdfBandFactor；
//     缺键取缺省，越界夹到合法范围（与退役前 ScanPipeline 里的逐项读取同口径）
//   · retiredFusionKeys：报出配置里仍出现的旧节旧键（Z4 在线融合、Z6 收工重放、legacy 回退开关），
//     调用方逐个告警后被忽略——同步前的运行副本就是这种状态
// ============================================================================
#include <algorithm>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace Scanner::pipeline {

struct ShellMcSettings {
    // —— config tsdf_shell_mc ——
    bool   enabled = true;                       // 总开关（false＝收工不建表，终版走回退）
    float  truncFactor = 2.0f;
    float  lateralFactor = 1.5f;
    int    minHitFrames = 2;
    float  minWeight = 0.25f;
    double regridLoad = 0.90;                    // 收工表的降档兜底阈值（不是算子缺省 0.6，见 GlobalOptimObject::Config 注）
    float  cornerRayGateDot = -0.5f;
    std::string outPath = "artifacts/tsdf_mc_mesh.ply";
    bool   exportMesh = false;                   // 收工落盘 MC 网格（原 zg_orig_fusion.enabled）
    bool   followUiResolution = true;            // 请求格长跟随界面分辨率档（原 zg_orig_fusion.followUiResolution）
    double requestGridMm = 0.5;                  // 固定请求格长 mm（原 zg_orig_fusion.gridMm；下限 0.05）
    bool   autoFitGrid = true;                   // 收工定档（原 zg_orig_fusion.autoFitGrid）
    long long gridBudgetSlots = 45000000LL;      // 收工定档的槽数预算（原 zg_orig_fusion.gridBudgetSlots）
    int    gridMaxFactor = 8;                    // 收工定档候选格长最大倍数 1..64（原 zg_orig_fusion.gridMaxFactor）
    // —— config global_optim ——
    double bandFactor = 1.5;                     // tsdfBandFactor：带内体素数≈窄带估算×此系数（下限 1）
};

/// 配置里出现的、261227 退役的键（「节名」或「节名.键名」），供启动时逐个告警后被忽略
inline std::vector<std::string> retiredFusionKeys(const nlohmann::json* ops) {
    std::vector<std::string> out;
    if (!ops || !ops->is_object()) return out;
    if (ops->contains("zg_online_fusion")) out.push_back("zg_online_fusion");
    if (ops->contains("zg_orig_fusion")) out.push_back("zg_orig_fusion");
    const auto it = ops->find("global_optim");
    if (it != ops->end() && it->is_object() && it->contains("finalSource"))
        out.push_back("global_optim.finalSource");
    return out;
}

/// 读 tsdf_shell_mc.* 与 global_optim.tsdfBandFactor。ops 为空指针或不是对象 → 全缺省。
inline ShellMcSettings shellMcSettingsOf(const nlohmann::json* ops) {
    ShellMcSettings s;
    if (!ops || !ops->is_object()) return s;
    const auto it = ops->find("global_optim");
    if (it != ops->end() && it->is_object())
        s.bandFactor = std::max(1.0, it->value("tsdfBandFactor", 1.5));
    const auto mt = ops->find("tsdf_shell_mc");
    if (mt != ops->end() && mt->is_object()) {
        const auto& m = *mt;
        s.enabled = m.value("enabled", true);
        s.truncFactor = std::clamp(m.value("truncFactor", 2.0f), 1.01f, 4.0f);
        s.lateralFactor = std::clamp(m.value("lateralFactor", 1.5f), 0.1f, 4.0f);
        s.minHitFrames = std::clamp(m.value("minHitFrames", 2), 1, 16);
        s.minWeight = std::max(0.01f, m.value("minWeight", 0.25f));
        s.regridLoad = std::clamp(m.value("regridLoad", 0.90), 0.05, 0.95);
        s.cornerRayGateDot = std::clamp(m.value("cornerRayGateDot", -0.5f), -0.99f, 0.99f);
        s.outPath = m.value("outPath", s.outPath);
        s.exportMesh = m.value("exportMesh", false);
        s.followUiResolution = m.value("followUiResolution", true);
        s.requestGridMm = std::max(0.05, m.value("gridMm", 0.5));
        s.autoFitGrid = m.value("autoFitGrid", true);
        s.gridBudgetSlots = std::max<long long>(1LL, m.value("gridBudgetSlots", 45000000LL));
        s.gridMaxFactor = std::clamp(m.value("gridMaxFactor", 8), 1, 64);
    }
    return s;
}

} // namespace Scanner::pipeline
