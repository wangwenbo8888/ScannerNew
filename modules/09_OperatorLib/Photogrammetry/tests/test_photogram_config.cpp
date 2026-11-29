// test_photogram_config.cpp —— Task 8 配置装载门（TDD 先行）
//
// 用例矩阵：
//   1. 全字段 JSON → 逐字段装载
//   2. 文件缺失 → 全默认（认证缺省）不抛
//   3. 字段缺失 → 该字段回退默认、其余装载
//   4. 非法 JSON → 全默认不抛
//   5. 实档 config/photogrammetry.json → 认证缺省 + 标尺注册表
//      （JMW_CONFIG_SOURCE_DIR＝仓库 config/，随软件交付的权威源）
#include <gtest/gtest.h>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string>
#include "photogram_config.h"

namespace {

std::string writeTempJson(const std::string& name, const std::string& content) {
    const auto p = std::filesystem::temp_directory_path() / name;
    std::ofstream f(p, std::ios::binary);
    f << content;
    return p.string();
}

const std::string kFullJson = R"({
  "detect": {
    "barcodeType": 1,
    "minQuality": 2.5,
    "minQualityBarcode": 4.0,
    "minRadius": 3.5,
    "minRadiusBarcode": 6.0,
    "binarisationOffset": 40,
    "barcodeRingFactors": [1.1, 2.2, 3.3, 4.4],
    "barcodeOuterCheck": true,
    "barcodeDarkSegmentIsOne": true
  },
  "reconstruct": {
    "windowN": 120,
    "sigmaLadder": [0.5, 0.25],
    "rejectRounds": 5
  },
  "scaleBars": [
    { "idA": 7, "idB": 9, "distMm": 500.5 },
    { "idA": 21, "idB": 33, "distMm": 318.25 }
  ]
})";

}  // namespace

TEST(PhotogramConfig, LoadsAllFields) {
    const auto path = writeTempJson("jmw_photogram_cfg_full.json", kFullJson);
    const auto cfg = calib::loadPhotogramConfig(path);

    EXPECT_EQ(cfg.detect.barcodeType, 1);
    EXPECT_DOUBLE_EQ(cfg.detect.minQuality, 2.5);
    EXPECT_DOUBLE_EQ(cfg.detect.minQualityBarcode, 4.0);
    EXPECT_DOUBLE_EQ(cfg.detect.minRadius, 3.5);
    EXPECT_DOUBLE_EQ(cfg.detect.minRadiusBarcode, 6.0);
    EXPECT_EQ(cfg.detect.binarisationOffset, 40);
    for (int k = 0; k < 4; ++k)
        EXPECT_NEAR(cfg.detect.ringFactors[k], 1.1 * (k + 1), 1e-12) << "ringFactor[" << k << "]";
    EXPECT_TRUE(cfg.detect.outerCheck);
    EXPECT_TRUE(cfg.detect.darkSegmentIsOne);

    EXPECT_EQ(cfg.reconstruct.windowN, 120);
    ASSERT_GE((int)std::size(cfg.reconstruct.sigmaLadder), 2);
    EXPECT_DOUBLE_EQ(cfg.reconstruct.sigmaLadder[0], 0.5);
    EXPECT_DOUBLE_EQ(cfg.reconstruct.sigmaLadder[1], 0.25);
    EXPECT_EQ(cfg.reconstruct.rejectRounds, 5);

    ASSERT_EQ(cfg.scaleBars.size(), size_t{2});
    EXPECT_EQ(cfg.scaleBars[0].idA, 7);
    EXPECT_EQ(cfg.scaleBars[0].idB, 9);
    EXPECT_DOUBLE_EQ(cfg.scaleBars[0].distMm, 500.5);
    EXPECT_EQ(cfg.scaleBars[1].idA, 21);
    EXPECT_EQ(cfg.scaleBars[1].idB, 33);
    EXPECT_DOUBLE_EQ(cfg.scaleBars[1].distMm, 318.25);
}

TEST(PhotogramConfig, MissingFileFallsBackToCertifiedDefaults) {
    const auto cfg = calib::loadPhotogramConfig("Z:/不存在/jmw_photogram_missing.json");
    // 认证缺省（DetectParams/ReconstructParams 结构体默认值）
    EXPECT_EQ(cfg.detect.barcodeType, 1);
    EXPECT_DOUBLE_EQ(cfg.detect.minQuality, 1.5);
    EXPECT_DOUBLE_EQ(cfg.detect.minQualityBarcode, 3.0);
    EXPECT_DOUBLE_EQ(cfg.detect.minRadius, 2.5);
    EXPECT_DOUBLE_EQ(cfg.detect.minRadiusBarcode, 5.0);
    EXPECT_EQ(cfg.detect.binarisationOffset, 30);
    EXPECT_DOUBLE_EQ(cfg.detect.ringFactors[0], 2.7);
    EXPECT_TRUE(!cfg.detect.outerCheck && !cfg.detect.darkSegmentIsOne);
    EXPECT_EQ(cfg.reconstruct.windowN, 190);
    EXPECT_EQ(cfg.reconstruct.rejectRounds, 3);
    EXPECT_DOUBLE_EQ(cfg.reconstruct.sigmaLadder[0], 2.0);   // 认证 11 级阶梯首
    EXPECT_TRUE(cfg.scaleBars.empty()) << "缺档不得伪造标尺";
}

TEST(PhotogramConfig, MissingFieldsFallBackPerField) {
    const auto path = writeTempJson("jmw_photogram_cfg_partial.json",
                                    R"({"detect": {"minQuality": 9.5}})");
    const auto cfg = calib::loadPhotogramConfig(path);
    EXPECT_DOUBLE_EQ(cfg.detect.minQuality, 9.5);              // 在档装载
    EXPECT_EQ(cfg.detect.barcodeType, 1);                      // 缺省回退
    EXPECT_EQ(cfg.detect.binarisationOffset, 30);
    EXPECT_EQ(cfg.reconstruct.windowN, 190);                   // 整段缺省
    EXPECT_TRUE(cfg.scaleBars.empty());
}

TEST(PhotogramConfig, BadJsonFallsBackToDefaults) {
    const auto path = writeTempJson("jmw_photogram_cfg_bad.json", "{ not valid json !!! ");
    const auto cfg = calib::loadPhotogramConfig(path);
    EXPECT_EQ(cfg.detect.barcodeType, 1);
    EXPECT_EQ(cfg.reconstruct.windowN, 190);
    EXPECT_TRUE(cfg.scaleBars.empty());
}

TEST(PhotogramConfig, ProductConfigFileCarriesCertifiedValues) {
    // 实档（随软件交付）：认证检测参数 + 认证阶梯 + 双标尺注册表
    const std::string path = std::string(JMW_CONFIG_SOURCE_DIR) + "/photogrammetry.json";
    ASSERT_TRUE(std::filesystem::exists(path)) << "交付配置缺失: " << path;
    const auto cfg = calib::loadPhotogramConfig(path);

    EXPECT_EQ(cfg.detect.barcodeType, 1);
    EXPECT_DOUBLE_EQ(cfg.detect.minQuality, 1.5);
    EXPECT_DOUBLE_EQ(cfg.detect.minQualityBarcode, 3.0);
    EXPECT_DOUBLE_EQ(cfg.detect.minRadius, 2.5);
    EXPECT_DOUBLE_EQ(cfg.detect.minRadiusBarcode, 5.0);
    EXPECT_EQ(cfg.detect.binarisationOffset, 30);
    EXPECT_DOUBLE_EQ(cfg.detect.ringFactors[0], 2.7);
    EXPECT_DOUBLE_EQ(cfg.detect.ringFactors[1], 1.5);
    EXPECT_DOUBLE_EQ(cfg.detect.ringFactors[2], 0.6);
    EXPECT_DOUBLE_EQ(cfg.detect.ringFactors[3], 5.6);
    EXPECT_FALSE(cfg.detect.outerCheck);
    EXPECT_FALSE(cfg.detect.darkSegmentIsOne);

    EXPECT_EQ(cfg.reconstruct.windowN, 190);
    EXPECT_EQ(cfg.reconstruct.rejectRounds, 3);
    EXPECT_DOUBLE_EQ(cfg.reconstruct.sigmaLadder[0], 2.0);
    EXPECT_DOUBLE_EQ(cfg.reconstruct.sigmaLadder[10], 0.001);

    ASSERT_EQ(cfg.scaleBars.size(), size_t{2});
    EXPECT_EQ(cfg.scaleBars[0].idA, 139);
    EXPECT_EQ(cfg.scaleBars[0].idB, 45);
    EXPECT_DOUBLE_EQ(cfg.scaleBars[0].distMm, 318.0);
    EXPECT_EQ(cfg.scaleBars[1].idA, 175);
    EXPECT_EQ(cfg.scaleBars[1].idB, 152);
    EXPECT_DOUBLE_EQ(cfg.scaleBars[1].distMm, 265.0);
}
