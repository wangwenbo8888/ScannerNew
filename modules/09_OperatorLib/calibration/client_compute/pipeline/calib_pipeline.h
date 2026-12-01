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
    // 261129 改定：条件数是参数化/几何的属性而非精度指标——厂家现役档自身 T=8.5e14、V=1.1e11，
    // 原 1e10 连完美复现厂家都过不了。放宽到 1e16 只拦真正的病态解（数值溢出/退化）。
    double pjcConditionMax = 1e16;
    // 261130 改定：0.15 → 0.30 px。finalSampsonRms 现为发射曲线（抛物线）在虚拟像面的真垂距 rms（像素）——
    // 此前取直时代上报的是归一化系数口径（V 曾报 0.0029），门禁形同虚设；改为真像素后实测正常范围
    // T 0.096 / V 0.15（右图暗、三角化噪声底）/ D 0.13 px，厂家圆锥曲线残差 ≈0.13 px。0.30 ≈ 正常上限的
    // 2 倍，只拦真异常（错绑/伪极小 >0.5）；对应右图匹配位置误差 ≈1.2 px（曲线偏 1px → uR 偏 ~4px）。
    double pjcRmsMax = 0.30;            // px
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
    // 261129 内参择优账目
    struct IntrinsicSelect {
        bool compared = false;        // B 臂成功且已比较
        bool adoptedNew = false;      // true＝采用新解内参；false＝沿用现役（或未比较）
        double rmsNewL = 0, rmsNewR = 0, rmsOldL = 0, rmsOldR = 0;   // px
        int usedNew = 0, usedOld = 0;
        std::string note;
    } intrinsicSelect;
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
    // 261129 诊断：激光链改用给定相机参数（如厂家现役 camera_calib.json），板位姿仍用本链解
    // ——把「激光模型差异」与「相机标定差异」分开：同一相机系下我方激光拟合与厂家激光档是否
    // 一致。非空 K 即启用（KL/DL/KR/DR/R/T/R1/R2/P1/P2/Q 全套须给）。
    cv::Mat xKL, xDL, xKR, xDR, xR, xT, xR1, xR2, xP1, xP2, xQ;
    // 261129 内参择优：现役内参（priorK/D 非空且 intrinsicSelect）→ 相机链跑两臂：A 全参数解（现状）；
    // B 内参固定为现役、只解位姿/外参（同一套板点修正＋离群站剔除）。在公共存活视图上比较最终内参残差：
    // 现役能拟合同样好就一律沿用现役；A 左右都 ≤ B×(1−intrinsicAdoptMargin)（明显更好）才采用 A，
    // 否则采用 B（沿用现役内参，外参/激光在其下重解）。
    bool intrinsicSelect = false;
    double intrinsicAdoptMargin = 0.25;
    cv::Mat priorKL, priorDL, priorKR, priorDR;
    // 261128 激光温表（CMTT）口径：厂家现役——10 档 × 4℃（参考温下 2 档上 7 档）；rowStep 随激光链。
    // 261129 深度窗修正 [200,500]→[100,1000]：厂家**实际部署**的 CMTT 容器头为 depth[100,1000]
    //（calib_backup_20261129_155621 三张表实测；[200,500] 只是 09 cmtt_regen 工具默认值，非产线件）。
    // 窗口过窄＝近于 200/远于 500mm 的激光点查不到表 → 无激光点。
    double cmttTempStep = 4.0;
    int cmttTiersBelow = 2, cmttTiersAbove = 7;
    float cmttDepthMin = 100.0f, cmttDepthMax = 1000.0f;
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
