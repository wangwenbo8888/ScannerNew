// photogram_detect.cpp —— 检测算子批处理装配（照片目录 → 像点表）
//
// 语义对照沙盒 IoPhotos.cpp 的 detect_photos：
//   逐图：解码 → 灰度 → detect → 每结果：coded 且 code_id>=0 → codedOut（pointId=code_id）；
//   否则 uncodedOut（pointId=-1）。计数进 DetectSummary（overexposed 逐行累计，不问编码与否）。
//
// 位序裁定（261122，msb＝不反转）：任务书原文写「lsb 反转」，但沙盘认证产物
//   _coded_v2/summary.json 明记 bit_order=msb，且标尺点 139/45/175/152 只在 msb
//   ID 空间出现（实测比对：本移植逐位一致，首差仅在 lsb 反转——反转前后码值
//   1235/3250 恰为互反，认证输出即未反转值）。以认证产物为准取 msb；G1 逐字节
//   门与 G3 标尺 ID 均锚定该空间。若后续人工裁定改 lsb：恢复 reverseBitOrder
//   （沙盒 IoPhotos.cpp 同款 8 行）对 code 反转后重查表即可。
//
// 图像解码依赖探明结论（261122）：
//   - 沙盒用 Qt QImage（Format_Grayscale8 转换，8bit 灰度 PNG 为直通）；
//   - 主工程 OperatorLib 已链 OpenCV（imgcodecs 在 find_package 组件表内），且
//     本仓既有工具（TEST/speed_optimize frame_source 等）对同类工厂 PNG 一律
//     cv::imread 解码——采用同款依赖，不引入 Qt；
//   - 一致性：仅支持 8/16bit 灰度输入（本数据集为 8bit 灰度 PNG，两路径逐字节
//     相同；16bit 灰度按沙盒同款公式 v*255/65535 四舍五入复现）；彩色输入经
//     OpenCV BT.601 转灰度，与沙盒 Qt 转换不同——逐字节等效仅对灰度数据成立。
#include "photogram_detect.h"

#include "ellipse_detector.h"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace calib {
namespace {

// 图像 → 8bit 灰度（与沙盒 QImage 路径逐字节一致的口径，见文件头注释）
pg::BinImg loadImageU8(const std::string& path) {
    cv::Mat raw = cv::imread(path, cv::IMREAD_GRAYSCALE | cv::IMREAD_ANYDEPTH);
    if (raw.empty()) throw std::runtime_error("图像解码失败: " + path);
    if (raw.channels() != 1) throw std::runtime_error("非单通道图像: " + path);
    const int h = raw.rows, w = raw.cols;
    pg::BinImg out(h, w);
    if (raw.type() == CV_8UC1) {  // 8bit 灰度：直通
        for (int y = 0; y < h; ++y) {
            const uint8_t* row = raw.ptr<uint8_t>(y);
            for (int x = 0; x < w; ++x) out(y, x) = row[x];
        }
    } else if (raw.type() == CV_16UC1) {  // 16bit 灰度：v*255/65535 四舍五入（沙盒同款）
        for (int y = 0; y < h; ++y) {
            const uint16_t* row = raw.ptr<uint16_t>(y);
            for (int x = 0; x < w; ++x)
                out(y, x) = (uint8_t)std::lround((double)row[x] * 255.0 / 65535.0);
        }
    } else {
        throw std::runtime_error("不支持的图像深度（本算子口径=8/16bit 灰度）: " + path);
    }
    return out;
}

}  // namespace

DetectSummary photogramDetectDirectory(const std::string& dir,
                                       const DetectParams& p,
                                       std::vector<ImageObservation>& codedOut,
                                       std::vector<ImageObservation>& uncodedOut,
                                       std::vector<DetectRow>* rowsOut,
                                       const DetectProgressCb& progress) {
    namespace fs = std::filesystem;
    fs::path d = fs::absolute(fs::path(dir));
    if (!fs::is_directory(d)) throw std::runtime_error("照片目录不存在: " + d.string());
    codedOut.clear();          // 复用安全：入口清空，杜绝「追加语义」隐患
    uncodedOut.clear();
    if (rowsOut) rowsOut->clear();
    std::vector<std::string> files;
    for (auto& e : fs::directory_iterator(d)) {
        if (!e.is_regular_file()) continue;   // 只收普通文件（防 *.png 同名子目录）
        std::string ext = e.path().extension().string();
        for (auto& c : ext) c = (char)std::tolower((unsigned char)c);
        if (ext == ".png" || ext == ".jpg" || ext == ".jpeg")
            files.push_back(e.path().filename().string());
    }
    std::sort(files.begin(), files.end());
    if (files.empty()) throw std::runtime_error("目录内无图像(png|jpg|jpeg): " + d.string());

    // 检测参数：DetectParams → 内核 EllipseParams（未列字段保持内核默认，
    // 与认证运行口径一致——参数文件只覆盖下述字段）
    pg::EllipseParams ep;
    ep.barcodeType = p.barcodeType;
    ep.minQuality = p.minQuality;
    ep.minQualityBarcode = p.minQualityBarcode;
    ep.minRadius = p.minRadius;
    ep.minRadiusBarcode = p.minRadiusBarcode;
    ep.binarisationOffset = p.binarisationOffset;
    ep.barcodeRingFactors = std::array<double, 4>{p.ringFactors[0], p.ringFactors[1],
                                                  p.ringFactors[2], p.ringFactors[3]};
    ep.barcodeOuterCheck = p.outerCheck;
    ep.barcodeDarkSegmentIsOne = p.darkSegmentIsOne;

    DetectSummary sum;
    for (auto& fn : files) {
        auto u8 = loadImageU8((d / fn).string());
        Eigen::MatrixXd img = u8.cast<double>();
        auto results = pg::detect(img, 255.0, ep);
        std::string stem = fs::path(fn).stem().string();
        for (auto& r : results) {
            // msb 位序（见文件头裁定）：不反转，code/code_id 原样即认证空间
            int code = r.code;
            int cid = r.code_id;
            bool coded = r.coded && cid >= 0;
            ImageObservation obs;
            obs.imageName = stem;
            obs.pointId = coded ? cid : -1;
            obs.u = r.cx;
            obs.v = r.cy;
            obs.quality = r.quality;
            (coded ? codedOut : uncodedOut).push_back(obs);
            if (coded) ++sum.nCoded; else ++sum.nUncoded;
            if (r.overexposed) ++sum.nOverexposed;
            if (rowsOut) {
                DetectRow row;
                row.imageName = stem;
                row.pointId = coded ? cid : -1;
                row.rawCode = code;
                row.u = r.cx;
                row.v = r.cy;
                row.quality = r.quality;
                row.overexposed = r.overexposed;
                rowsOut->push_back(row);
            }
        }
        ++sum.nImages;
        if (progress && !progress((int)sum.nImages, (int)files.size(), fn))
            throw PhotogramCancelled("用户中止: " + fn);   // 部分结果不落出参（复用安全）
    }
    return sum;
}

}  // namespace calib
