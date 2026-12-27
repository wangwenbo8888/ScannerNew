// ============================================================================
// test_shell_mc_config.cpp — 收工 TSDF＋MC 配置读取（纯逻辑；261227 融合构网退役至两条线）
// 设计：docs/plans/2026-12-27-融合构网退役至两条线-design.md §3.5
// 守三件事：缺节取缺省；只剩旧键（同步前的运行副本就是这样）时全部按缺省生效、旧键被逐个报出来
// 供启动告警；新键读进来并夹到合法范围。
// ============================================================================
#include "pipelines/scan/shell_mc_config.h"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <string>
#include <vector>

using Scanner::pipeline::retiredFusionKeys;
using Scanner::pipeline::shellMcSettingsOf;

TEST(ShellMcConfig, DefaultsWhenSectionMissing) {
    const nlohmann::json ops = nlohmann::json::object();
    const auto s = shellMcSettingsOf(&ops);
    EXPECT_TRUE(s.enabled);
    EXPECT_FALSE(s.exportMesh);
    EXPECT_TRUE(s.followUiResolution);
    EXPECT_DOUBLE_EQ(s.requestGridMm, 0.5);
    EXPECT_TRUE(s.autoFitGrid);
    EXPECT_EQ(s.gridBudgetSlots, 45000000LL);
    EXPECT_EQ(s.gridMaxFactor, 8);
    EXPECT_DOUBLE_EQ(s.bandFactor, 1.5);
    EXPECT_EQ(s.outPath, "artifacts/tsdf_mc_mesh.ply");
    EXPECT_FLOAT_EQ(s.truncFactor, 2.0f);
    EXPECT_FLOAT_EQ(s.lateralFactor, 1.5f);
    EXPECT_EQ(s.minHitFrames, 2);
    EXPECT_FLOAT_EQ(s.minWeight, 0.25f);
    EXPECT_DOUBLE_EQ(s.regridLoad, 0.90);
    EXPECT_FLOAT_EQ(s.cornerRayGateDot, -0.5f);
}

// 只剩旧键的配置：全部按缺省生效，旧键被逐个报出来供告警
TEST(ShellMcConfig, OldKeysOnlyGivesDefaultsAndAreReportedRetired) {
    const nlohmann::json ops = nlohmann::json::parse(R"({
      "zg_orig_fusion": {"enabled": true, "gridMm": 0.3, "autoFitGrid": false, "gridBudgetSlots": 1000, "gridMaxFactor": 2},
      "zg_online_fusion": {"enabled": true},
      "global_optim": {"finalSource": "legacy"}
    })");
    const auto s = shellMcSettingsOf(&ops);
    EXPECT_FALSE(s.exportMesh) << "旧键不认：落盘缺省关";
    EXPECT_DOUBLE_EQ(s.requestGridMm, 0.5);
    EXPECT_TRUE(s.autoFitGrid);
    EXPECT_EQ(s.gridBudgetSlots, 45000000LL);
    EXPECT_EQ(s.gridMaxFactor, 8);
    const std::vector<std::string> retired = retiredFusionKeys(&ops);
    EXPECT_EQ(retired, (std::vector<std::string>{"zg_online_fusion", "zg_orig_fusion", "global_optim.finalSource"}));
}

TEST(ShellMcConfig, NewKeysAreReadAndClamped) {
    const nlohmann::json ops = nlohmann::json::parse(R"({
      "tsdf_shell_mc": {"enabled": false, "exportMesh": true, "followUiResolution": false, "gridMm": 0.3,
                        "autoFitGrid": false, "gridBudgetSlots": 1200, "gridMaxFactor": 99, "truncFactor": 9.0},
      "global_optim": {"tsdfBandFactor": 0.2}
    })");
    const auto s = shellMcSettingsOf(&ops);
    EXPECT_FALSE(s.enabled);
    EXPECT_TRUE(s.exportMesh);
    EXPECT_FALSE(s.followUiResolution);
    EXPECT_DOUBLE_EQ(s.requestGridMm, 0.3);
    EXPECT_FALSE(s.autoFitGrid);
    EXPECT_EQ(s.gridBudgetSlots, 1200LL);
    EXPECT_EQ(s.gridMaxFactor, 64) << "上限 64";
    EXPECT_FLOAT_EQ(s.truncFactor, 4.0f) << "上限 4";
    EXPECT_DOUBLE_EQ(s.bandFactor, 1.0) << "下限 1";
    EXPECT_TRUE(retiredFusionKeys(&ops).empty());
}

TEST(ShellMcConfig, NullOrNonObjectOpsAreSafe) {
    EXPECT_NO_THROW(shellMcSettingsOf(nullptr));
    const nlohmann::json arr = nlohmann::json::array();
    EXPECT_NO_THROW(shellMcSettingsOf(&arr));
    EXPECT_TRUE(retiredFusionKeys(nullptr).empty());
}
