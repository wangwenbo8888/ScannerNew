// 261128 并入自沙盒 sandbox/sandbox_client_calib/src/pipeline/calib_pipeline.h（客户端标定计算链并入主仓 09：
// 算法与沙盒一致，仅 include 路径/命名空间适配。此后以主仓为准——沙盒 C++ 计算链冻结）
// calib_pipeline.h -- M6 B 段标定流水线总装（两段式：A 姿态采集→B 标定计算）
#pragma once
#include <opencv2/core.hpp>
#include <functional>
#include <string>
#include <vector>
#include "camera/camera_chain.h"
#include "laser/laser_params.h"
#include "laser/laser_temp_table.h"
#include "laser/pjc_wrapper.h"
#include "laser/laser_bridge.h"
#include "curve_map_temp_table.h"

namespace scal {

// ============ 质量门禁（N-U15 三态 + 12 项） ============
struct GateThresholds {
    double intrinsicRmsMax = 0.3;       // px（M1 预算重推后 0.1→0.3）
    double stereoReprojMax = 0.3;       // px
    double epipolarMeanMax = 0.2;       // px
    double pjcConditionMax = 1e10;
    double pjcRmsMax = 0.15;            // px
    double pjcImprovementMin = 1.0;
    int tempTableEntriesMin = 61;        // 温表档数下限：厂家现役口径 61 档（261128 改定；沙盒 101）
    // fixed checks: validRoi > 0, mapFailViews == 0, rejectedViews ≤ 30% 总视图
};

struct GateReport {
    bool ok = false;
    // 三态：Normal（全过）/ Degraded（有未过但产物齐）/ Fault（关键缺）
    enum class Overall { Normal, Degraded, Fault } overall = Overall::Fault;
    std::string summary;
    struct Item { std::string name; double value; double threshold; bool pass; };
    std::vector<Item> items;
    bool readyForScan = false;
};

GateReport evaluateGate(const struct PipelineOutput& out, const GateThresholds& th);

// ============ 序列化（N-U17 五键+meta+留存） ============
nlohmann::json serializeCalib(const struct PipelineOutput& out);
bool writeCalibArtifacts(const struct PipelineOutput& out, const std::string& dir);

// ============ 管线输出 ============
struct PipelineOutput {
    bool success = false;
    std::string message;
    CameraChainOutput camera;
    calib::laser::LaserChainResult laser;  // M6 桥接产出
    std::vector<calib::CurveMapTempTableResult> cmtt;   // 逐激光组温表（与 laser.groups 下标对齐；261128）
    GateReport gate;
    std::vector<double> perViewRms;
    int totalViews = 0;
    int usedViews = 0;
};

// ============ 管线配置 ============
struct PipelineConfig {
    CameraChainConfig cameraCfg;
    calib::laser::LaserChainConfig laserCfg;
    GateThresholds gateCfg;
    double refTemp = 22.5;   // 温表参考温：厂家现役口径（相机温表/激光温表/温表生成器三处同源）
    cv::Size imageSize{2048, 1536};
    // 261123 相机专用模式：只跑相机链，跳过激光/CMTT（激光依赖 B0 重采）
    bool cameraOnly = false;
    // A 段仿真参数
    int targetCount = 25;
    uint64_t noiseSeed = 0;
    // R6批6：CMTT 引擎——"cuda"（默认，对齐 factory 主程序 cmtt.cudaEnabled=true）
    // /"cpu"（CurveMapTempTableGenerator 回落）；cuda 构造/执行异常自动回落 CPU
    std::string cmttEngine = "cuda";
    // 261128 激光温表（CMTT）口径：厂家现役（09 cmtt_regen 产线定稿同款）——
    // 10 档 × 4℃（参考温下 2 档上 7 档）、深度窗 [200,500]mm；rowStep 随激光链
    double cmttTempStep = 4.0;
    int cmttTiersBelow = 2, cmttTiersAbove = 7;
    float cmttDepthMin = 200.0f, cmttDepthMax = 500.0f;
};

// 进度回调（阶段级：UI 进度条用；261128 并入主仓增补；空＝不上报）
using CalibProgressFn = std::function<void(const std::string& stage, double fraction,
                                           const std::string& detail)>;

// ============ B 段总装（两线程 promise 衔接，N-U19 优雅退出） ============
PipelineOutput runCalibPipeline(
    const std::vector<CameraViewData>& views,
    const std::vector<scal::StationTarget>& poseTable,
    const scal::BoardSpec& board,
    const cv::Matx33d& K0L, const cv::Mat& D0L,
    const cv::Matx33d& K0R, const cv::Mat& D0R,
    const PipelineConfig& cfg,
    const CalibProgressFn& onProgress = nullptr);

}  // namespace scal
