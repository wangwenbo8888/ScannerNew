#pragma once
// photogram_detect.h —— 照片目录 → 标志点像点（检测算子公开面）
//
// 装配语义对照沙盒批处理入口（detect_photos）：逐图解码 → 椭圆+环形编码检测 →
// 编码环码查循环码表得认证 ID；未编码点 pointId=-1。
//
// 位序口径（261122 实测裁定＝msb，不反转）：
//   沙盘认证输出 _coded_v2 的 summary.json 明记 "bit_order": "msb"（计划文档
//   所写「lsb（与认证输出一致）」与认证产物事实不符——认证产物即 msb）；
//   标尺点 139/45/175/152 也只存在于 msb ID 空间（G1 逐字节门/G3 标尺门的
//   一致性都锚定认证产物）。故本算子按 msb 输出：pointId=code_id、rawCode=code
//   （与认证 CSV 的 point_id/code 列同值同空间）。
//
// 检测内核见同目录 ellipse_detector.h/.cpp（数学与沙盒逐位一致，口径见其文件头）。
#include "../photogram_types.h"
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace calib {

struct DetectParams {              // 与 config/photogrammetry.json detect 段一一对应
    int    barcodeType = 1;
    double minQuality = 1.5;
    double minQualityBarcode = 3.0;
    double minRadius = 2.5;
    double minRadiusBarcode = 5.0;
    int    binarisationOffset = 30;
    double ringFactors[4] = {2.7, 1.5, 0.6, 5.6};   // 码带/参考1/参考2/外环
    bool   outerCheck = false;
    bool   darkSegmentIsOne = false;                // 亮段=1
};

struct DetectSummary { int nImages = 0, nCoded = 0, nUncoded = 0, nOverexposed = 0; };

/// 单条检测行全字段（G1 逐字节门复算 CSV 所需：环码原值＋过曝标志，
/// 这两列不在 ImageObservation 里，经 rowsOut 透出）
struct DetectRow {
    std::string imageName;        // 照片名（不含扩展名）
    int    pointId = -1;          // 认证 ID（编码且查表有效 ≥0；否则 -1）
    int    rawCode = -1;          // 环码原值（认证输出 code 列同值；无效类可为 ≥0 而 pointId=-1）
    double u = 0.0, v = 0.0;      // 像素坐标
    double quality = 0.0;
    bool   overexposed = false;
};

/// 目录批处理进度回调（261129 Task 9）：done/total/当前文件名；
/// 返回 false → 中止批处理（抛 PhotogramCancelled，调用方按取消处置）
using DetectProgressCb = std::function<bool(int done, int total, const std::string& name)>;

/// 用户中止（区别于目录/解码错误——适配层映射为"取消"而非"失败"）
struct PhotogramCancelled : std::runtime_error {
    explicit PhotogramCancelled(const std::string& what) : std::runtime_error(what) {}
};

/// 照片目录 → 标志点像点（编码 pointId>=0 按认证 ID 空间（msb，见文件头）；
/// 未编码 pointId=-1）
/// 图像格式：png/jpg/jpeg（大小写不敏感），按文件名排序处理。
/// 解码与沙盒路径逐字节一致：8bit 灰度直通；16bit 灰度 v*255/65535 四舍五入（同款公式）。
/// 目录不存在/无图像/解码失败 → 抛 std::runtime_error（快失败，由调用方处置）。
/// rowsOut（可选）＝逐行全字段（含 rawCode/overexposed），供 G1 门复算 CSV。
/// progress（可选）＝逐图进度；回调返回 false 抛 PhotogramCancelled（部分结果不落出参）。
DetectSummary photogramDetectDirectory(const std::string& dir,
                                       const DetectParams& p,
                                       std::vector<ImageObservation>& codedOut,
                                       std::vector<ImageObservation>& uncodedOut,
                                       std::vector<DetectRow>* rowsOut = nullptr,
                                       const DetectProgressCb& progress = {});

} // namespace calib
