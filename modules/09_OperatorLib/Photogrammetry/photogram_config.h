#pragma once
// photogram_config.h —— config/photogrammetry.json 装载（Task 8，261129）
//
// 形态：自由函数 API（与 photogram_detect/reconstruct 同款——本算子族对
// 《算子规范》三元组的豁免见目录说明与交接.md 偏差登记 #2）。
// 语义：
//   - 文件缺失 / JSON 非法 → 全默认值（结构体默认＝认证缺省）不抛，WARN 记
//     10_Observability（JMW_LOG_WARN）
//   - 字段缺失 → 该字段回退默认；类型不符 → 该段已装载字段保留、其余回退
//   - scaleBars 空注册表合法（调用方决定是否放行——重建对标尺缺失另有分支）
// 消费方：07 PhotogrammetryAdapter（Task 9）；产品路径约定＝exe 工作目录
// 相对路径 "config/photogrammetry.json"（与 camera.json 同款）。
#include "photogram_detect/photogram_detect.h"
#include "photogram_reconstruct/photogram_reconstruct.h"

#include <string>
#include <vector>

#include "../photogram_types.h"

namespace calib {

/// 摄影测量产品配置（三段：检测/重建/标尺注册表）
struct PhotogramConfig {
    DetectParams detect;
    ReconstructParams reconstruct;
    std::vector<ScaleBarCfg> scaleBars;
};

/// 装载 JSON 配置（路径由调用方给定；问题回退默认值并 WARN，不抛出）
PhotogramConfig loadPhotogramConfig(const std::string& jsonPath);

}  // namespace calib
