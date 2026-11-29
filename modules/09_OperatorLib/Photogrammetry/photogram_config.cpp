// photogram_config.cpp —— 配置装载实现（见 photogram_config.h 头注）
#include "photogram_config.h"

#include <fstream>

#include <nlohmann/json.hpp>
#include "jmw_logging.h"

namespace calib {

namespace {

constexpr int kSigmaLadderMax = 11;   // ReconstructParams::sigmaLadder 定长

void loadDetect(const nlohmann::json& j, DetectParams& d) {
    d.barcodeType = j.value("barcodeType", d.barcodeType);
    d.minQuality = j.value("minQuality", d.minQuality);
    d.minQualityBarcode = j.value("minQualityBarcode", d.minQualityBarcode);
    d.minRadius = j.value("minRadius", d.minRadius);
    d.minRadiusBarcode = j.value("minRadiusBarcode", d.minRadiusBarcode);
    d.binarisationOffset = j.value("binarisationOffset", d.binarisationOffset);
    if (j.contains("barcodeRingFactors") && j.at("barcodeRingFactors").is_array()) {
        const auto& arr = j.at("barcodeRingFactors");
        for (size_t k = 0; k < arr.size() && k < 4; ++k)
            d.ringFactors[k] = arr[k].get<double>();
    }
    d.outerCheck = j.value("barcodeOuterCheck", d.outerCheck);
    d.darkSegmentIsOne = j.value("barcodeDarkSegmentIsOne", d.darkSegmentIsOne);
}

void loadReconstruct(const nlohmann::json& j, ReconstructParams& r) {
    r.windowN = j.value("windowN", r.windowN);
    if (j.contains("sigmaLadder") && j.at("sigmaLadder").is_array()) {
        const auto& arr = j.at("sigmaLadder");
        const size_t n = std::min(arr.size(), (size_t)kSigmaLadderMax);
        for (size_t k = 0; k < n; ++k)
            r.sigmaLadder[k] = arr[k].get<double>();
    }
    r.rejectRounds = j.value("rejectRounds", r.rejectRounds);
}

std::vector<ScaleBarCfg> loadScaleBars(const nlohmann::json& j) {
    std::vector<ScaleBarCfg> bars;
    if (!j.is_array()) return bars;
    for (const auto& b : j) {
        ScaleBarCfg bar;
        bar.idA = b.value("idA", -1);
        bar.idB = b.value("idB", -1);
        bar.distMm = b.value("distMm", 0.0);
        // 端点/距离不完整 → 丢弃该条（WARN 由调用粒度合并记录）
        if (bar.idA < 0 || bar.idB < 0 || bar.idA == bar.idB || bar.distMm <= 0.0)
            continue;
        bars.push_back(bar);
    }
    return bars;
}

}  // namespace

PhotogramConfig loadPhotogramConfig(const std::string& jsonPath) {
    PhotogramConfig cfg;   // 结构体默认＝认证缺省（回退基准）

    std::ifstream f(jsonPath);
    if (!f.good()) {
        JMW_LOG_WARN("photogram", "摄影测量配置缺失: {} → 认证默认值", jsonPath);
        return cfg;
    }
    nlohmann::json j;
    try {
        j = nlohmann::json::parse(f);
    } catch (const std::exception& e) {
        JMW_LOG_WARN("photogram", "摄影测量配置解析失败: {} ({}) → 认证默认值",
                     jsonPath, e.what());
        return cfg;
    }

    // detect 段（类型不符 → 已装载字段保留，其余默认）
    if (j.contains("detect")) {
        try {
            loadDetect(j.at("detect"), cfg.detect);
        } catch (const std::exception& e) {
            JMW_LOG_WARN("photogram", "detect 段装载失败({}) → 该段部分回退默认", e.what());
        }
    } else {
        JMW_LOG_WARN("photogram", "detect 段缺失 → 检测参数取认证默认值");
    }

    // reconstruct 段
    if (j.contains("reconstruct")) {
        try {
            loadReconstruct(j.at("reconstruct"), cfg.reconstruct);
        } catch (const std::exception& e) {
            JMW_LOG_WARN("photogram", "reconstruct 段装载失败({}) → 该段部分回退默认", e.what());
        }
    } else {
        JMW_LOG_WARN("photogram", "reconstruct 段缺失 → 重建参数取认证默认值");
    }

    // scaleBars 注册表
    if (j.contains("scaleBars")) {
        try {
            cfg.scaleBars = loadScaleBars(j.at("scaleBars"));
        } catch (const std::exception& e) {
            JMW_LOG_WARN("photogram", "scaleBars 段装载失败({}) → 标尺注册表为空", e.what());
        }
        if (cfg.scaleBars.empty())
            JMW_LOG_WARN("photogram", "标尺注册表为空——重建将以编码点网形态出结果(定尺需标尺)");
    }

    return cfg;
}

}  // namespace calib
