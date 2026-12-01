#pragma once

#include <opencv2/core.hpp>
#include "common/quality_flag.h"
#include "common/json_utils.h"
#include <vector>
#include <string>
#include <memory>
#include "common/scanner_api.h"
#include "common/version.h"

namespace calib {

struct ExtrinsicCalibCpuParams {
    std::vector<std::vector<cv::Point2f>> leftPointsPerView;
    std::vector<std::vector<cv::Point2f>> rightPointsPerView;
    std::vector<cv::Point3f> objectPoints;
    // 客户端标定（261129）：逐帧物点。非空时优先于 objectPoints——各帧点数可不同，物点由
    // 调用方给出（非规则棋盘亦可：双间距/缺孔/网格外点），须与 left/rightPointsPerView 逐帧
    // 等长且各帧点数一致。Execute 入口不变（求解仍 cv::stereoCalibrate，内参固定）。
    std::vector<std::vector<cv::Point3f>> objectPointsPerView;
    cv::Size imageSize;
    int flags = 0;
    bool calibrateMono = false;
    cv::Size patternSize;
    float squareSize = 0.0f;
    double maxReprojError = 1.0;
    int minViewCount = 8;
    bool rotateRightImage180 = false;
    double maxEpipolarError = 0.05;

    nlohmann::json toJson() const;
    static ExtrinsicCalibCpuParams fromJson(const nlohmann::json& j);
    void validate() const;
};

struct ExtrinsicCalibCpuResult {
    bool success = false;
    std::string message;
    QualityFlag qualityFlag = QualityFlag::Normal;

    cv::Mat R, T, E, F;
    double stereoReprojError = 0.0;
    double epipolarErrorMean = 0.0;
    double epipolarErrorStd = 0.0;
    std::vector<double> perViewErrors;
    std::vector<double> perViewEpipolarErrors;
    cv::Mat cameraMatrixL, distCoeffsL;
    cv::Mat cameraMatrixR, distCoeffsR;

    ExtrinsicCalibCpuResult() = default;
    // move-only (spec §3.3)
    ExtrinsicCalibCpuResult(const ExtrinsicCalibCpuResult&) = delete;
    ExtrinsicCalibCpuResult& operator=(const ExtrinsicCalibCpuResult&) = delete;
    ExtrinsicCalibCpuResult(ExtrinsicCalibCpuResult&&) noexcept = default;
    ExtrinsicCalibCpuResult& operator=(ExtrinsicCalibCpuResult&&) noexcept = default;

    nlohmann::json toJson() const;
    static ExtrinsicCalibCpuResult fromJson(const nlohmann::json& j);
};

struct ExtrinsicCalibCpuMonoResult {
    bool success = false;
    std::string message;
    QualityFlag qualityFlag = QualityFlag::Normal;

    cv::Mat cameraMatrix, distCoeffs;
    std::vector<cv::Mat> rvecs, tvecs;
    double reprojError = 0.0;
    std::vector<double> perViewErrors;

    ExtrinsicCalibCpuMonoResult() = default;
    // move-only (spec §3.3)
    ExtrinsicCalibCpuMonoResult(const ExtrinsicCalibCpuMonoResult&) = delete;
    ExtrinsicCalibCpuMonoResult& operator=(const ExtrinsicCalibCpuMonoResult&) = delete;
    ExtrinsicCalibCpuMonoResult(ExtrinsicCalibCpuMonoResult&&) noexcept = default;
    ExtrinsicCalibCpuMonoResult& operator=(ExtrinsicCalibCpuMonoResult&&) noexcept = default;
};

struct ExtrinsicCalibCpuFullResult {
    bool success = false;
    std::string message;
    QualityFlag qualityFlag = QualityFlag::Normal;

    ExtrinsicCalibCpuMonoResult monoLeft;
    ExtrinsicCalibCpuMonoResult monoRight;
    ExtrinsicCalibCpuResult stereo;

    ExtrinsicCalibCpuFullResult() = default;
    // move-only (spec §3.3)
    ExtrinsicCalibCpuFullResult(const ExtrinsicCalibCpuFullResult&) = delete;
    ExtrinsicCalibCpuFullResult& operator=(const ExtrinsicCalibCpuFullResult&) = delete;
    ExtrinsicCalibCpuFullResult(ExtrinsicCalibCpuFullResult&&) noexcept = default;
    ExtrinsicCalibCpuFullResult& operator=(ExtrinsicCalibCpuFullResult&&) noexcept = default;
};

// ===== 算子规范 §4 状态模型 =====
// 状态类别: 无状态
// 说明: 一次性标定求解，结果按调用返回；SetParams 缓存观测点集/标定板参数等只读配置，无跨调用累积。
// 重置接口: N/A
// 并发策略: 每实例非线程安全（§1.4），多实例并行各自独占
// ==============================
class SCANNER_API ExtrinsicCalibCpu {
public:
    inline static const char* kLogTag = "[03-ExtrinsicCalibCpu]";

    explicit ExtrinsicCalibCpu(const ExtrinsicCalibCpuParams& params);
    ~ExtrinsicCalibCpu();

    ExtrinsicCalibCpu(const ExtrinsicCalibCpu&) = delete;
    ExtrinsicCalibCpu& operator=(const ExtrinsicCalibCpu&) = delete;

    void SetParams(const ExtrinsicCalibCpuParams& params);
    const ExtrinsicCalibCpuParams& GetParams() const;

    void Warmup() { }

    void Destroy();

    ExtrinsicCalibCpuResult Execute(
        const cv::Mat& cameraMatrixL, const cv::Mat& distCoeffsL,
        const cv::Mat& cameraMatrixR, const cv::Mat& distCoeffsR
    );

    ExtrinsicCalibCpuFullResult Execute();

    // 客户端标定接口·已知内参解逐帧位姿（261129）：K/D 原样不动（含切向畸变——calibrateCamera 的
    // FIX 标志做不到），每帧 cv::solvePnP（SQPNP 初值＋ITERATIVE 精化），逐帧/总体重投影 rms；
    // 严格帧序（任一帧无效整体失败），物点可非平面（板点修正后）。Params 须已 SetParams 合法
    //（imageSize 等；本接口不消费其点集字段）。
    ExtrinsicCalibCpuMonoResult ExecuteMono(
        const std::vector<std::vector<cv::Point2f>>& image_points,
        const std::vector<std::vector<cv::Point3f>>& object_points,
        const cv::Mat& cameraMatrix, const cv::Mat& distCoeffs);

private:
    class Impl;
    std::unique_ptr<Impl> pImpl_;
};

OperatorInfo getExtrinsicCalibCpuInfo();

} // namespace calib
