// 261128 并入自沙盒 sandbox/sandbox_client_calib/src/capture/session_loader.h（客户端标定计算链并入主仓 09：
// 算法与沙盒一致，仅 include 路径/命名空间适配。此后以主仓为准——沙盒 C++ 计算链冻结）
// session_loader.h -- 真数据装载器＋计算编排（真机采集工具 B4：纯逻辑，无 Qt/设备依赖）
//
// 职责：读取 B3 CaptureSession 落盘契约（<session>/capture.json ＋ station_XX/）
//   → 校验完整性 → 构建管线输入（视图/位姿表）→ 驱动 v2.5 全流程标定（复用
//   runCalibPipeline，零算法拷贝）→ 落盘 calibration.json ＋ verify_report.json。
//
// 契约（capture_session.h §落盘契约；本头只读不写）：
//   <session>/capture.json —— manifest（板/站位表/K0/设备/模式/已采清单）
//   <session>/station_XX/
//     p0_marker_L.png p0_marker_R.png                     ← 相机链视图源（检测＋markerGray）
//     p1_T_*  p2_V_*  p3_D_*  p4_C_*  p5_E_*（T左斜/V右斜/D精细/C深孔/E中竖）
//     pose_target.json  pose_measured.json  temp.txt
//
// 管线输入映射（m67 calib_test_cache 同构——B4 任务书"零算法复制"口径）：
//   · 相机链视图：p0 标记帧 png → scal::detectDots（m67 同检测路径）→
//     CameraViewData{centersL/R, Rtarget=pose_target.R, markerGrayL/R=p0 png,
//     temperature=temp.txt}——markerGray 供 4-4b 板门控/CALIB_ANCHOR_ID（R10 接线）。
//   · 激光臂：poseTable=各站 pose_target（R/t/zMm/tilt/az）——RunLaserChainFromPoses
//     内部据此合成激光几何（truth 捷径/图像级渲染两臂同源）；p1..p5 真实激光帧
//     由装载器读入 LoadedStation::png 留档（校验在场性；图像级真帧消费属后续轮次，
//     见任务书 NOTE——R6批7 z-bias 挂账同源）。
//   · K0/D0：manifest K0（左目初始内参，采集门控同源）；右目初始=manifest K0R
//     （261122 B5 起写入；旧会话无此键→左右共用 K0——台架双目同款口径）。
//     仅供链初始化与 4-4b 板门控 per-camera K0，产物 K/D 由标定自估。
//   · 板：manifest board.json 路径在场且参数一致 → 用其完整 spec（含 bigDots 五锚
//     ——锚点编号/板门控必需）；路径失效 → manifest 内联字段（无锚，告警降级）。
//
// 错误纪律：会话不完整/损坏 → 抛 std::runtime_error（中文消息带文件名/站位）；
//   管线质量失败不抛——SessionComputeReport::out.success=false 上报。
#pragma once
#include "calibration/client/client_calib_types.h"
#include "camera/camera_chain.h"
#include "pipeline/calib_pipeline.h"

#include <nlohmann/json.hpp>

#include <array>
#include <functional>
#include <string>
#include <vector>

namespace calibcap {

// ---------------------------------------------------------------------------
// 装载结果（一站全量：12 png＋目标/实测位姿＋温度）
// ---------------------------------------------------------------------------
inline constexpr int kPhasePngCount = 12;   // 6 相位 × L/R

// 相位→文件名前缀（capture_session.cpp kPhasePrefix 同表——只读镜像）
inline constexpr const char* kPhasePrefixLoaded[6] = {
    "p0_marker", "p1_T", "p2_V", "p3_D", "p4_C", "p5_E"};

struct LoadedStation {
    int stationId = -1;
    std::string dir;                        // 站目录（绝对/会话相对）
    // pose_target.json（板→左相机期望位姿；激光臂/视图 Rtarget 源）
    cv::Matx33d Rtarget = cv::Matx33d::eye();
    cv::Vec3d tTarget{0.0, 0.0, 300.0};
    double zMm = 300.0, tiltDeg = 0.0, azimuthDeg = 0.0;
    // pose_measured.json（触发帧门控 PnP 实测——数据质量账目用）
    bool measuredOk = false, measuredInTol = false;
    cv::Matx33d Rmeasured = cv::Matx33d::eye();
    cv::Vec3d tMeasured{0.0, 0.0, 0.0};
    double dXMm = 0.0, dYMm = 0.0, dDistMm = 0.0;
    double dYawDeg = 0.0, dPitchDeg = 0.0, dRollDeg = 0.0;
    int dotsUsed = 0;
    // temp.txt（触发帧温度 ℃；缺省档 25）
    double tempC = 25.0;
    bool tempValid = false;
    // 12 png：[phase*2+0]=L、[phase*2+1]=R（CV_8UC1）
    std::array<cv::Mat, kPhasePngCount> png;
};

struct LoadedSession {
    std::string dir;                        // 会话目录
    scal::BoardSpec board;
    bool boardHasAnchors = false;           // true=board.json 装载（bigDots 在场）
    std::vector<std::string> boardNotes;    // 板装载告警（路径失效/内联无锚等）
    scal::CameraIntrinsics K0;     // manifest K0（左目初始）
    scal::CameraIntrinsics K0R;    // manifest K0R（右目初始；261122 B5——
                                            // 缺省键=左右共用旧会话口径，装载侧镜像）
    bool hasK0R = false;                    // true=manifest 带 K0R（per-camera）
    std::string mode, device, stationsKind, boardJsonPath, intrinsicsJsonPath;
    int manifestKept = 0;                   // manifest stations.kept（站位表总数账）
    std::vector<std::string> skippedNotes;  // buildStations 剔除备注（存档回读）
    cv::Size imageSize{2048, 1536};         // 首帧实测（全帧一致性已校验）
    std::vector<LoadedStation> stations;    // captured 序（采集顺序）
};

// 装载＋校验（错误抛 std::runtime_error——消息含具体文件/站位）
LoadedSession loadSession(const std::string& sessionDir);

// ---------------------------------------------------------------------------
// 管线输入构建（p0 检测 → CameraViewData；pose_target → PoseTarget）
// ---------------------------------------------------------------------------
struct SessionPipelineInput {
    std::vector<scal::CameraViewData> views;           // 进相机链视图（m67 同构）
    std::vector<scal::StationTarget> poseTable;  // 激光臂位姿表（站目标）
    std::vector<int> stationIds;                       // views[i] ↔ 站 id（对账）
    std::vector<std::string> detectionSkips;           // p0 检测失败被跳过的站（账目）
};

SessionPipelineInput buildPipelineInput(const LoadedSession& s);

// ---------------------------------------------------------------------------
// 计算编排（exe 与测试同一入口）
// ---------------------------------------------------------------------------
struct SessionComputeReport {
    bool success = false;                  // = out.success（相机链＋激光链）
    std::string message;
    std::string outJsonPath, verifyJsonPath, artifactsDir;
    int stations = 0;                      // 装载站数
    cv::Size imageSize{2048, 1536};        // 会话图像尺寸（首帧实测；厂家档 imageSize 用）
    double sessionTempMeanC = 25.0;        // 有效温度均值（verify 报告）
    SessionPipelineInput in;               // 管线输入（含检测跳过账目）
    scal::PipelineOutput out;              // 管线全量输出（相机/激光/PJC/CMTT/门禁）
};

// 装载→构建→runCalibPipeline→落盘（calibration.json＋cmtt_laser.bin＋per_view_rms.json
// ＋verify/threshold_probe.json＝writeCalibArtifacts 全套 ＋ verify_report.json）。
//   outJsonPath：calibration.json 路径（空＝<session>/calibration.json）；产物伴生
//   文件落其父目录；verify_report.json 恒落其同目录。
//   verifyJsonPath：verify 报告路径（空＝outJsonPath 同目录 verify_report.json）。
// env CALIB_BOARD_GATE / CALIB_ANCHOR_ID 由 runCalibPipeline 内部 honored（同 m67）。
//   cfgIn：显式管线配置（261128 并入主仓增补；空＝沙盒缺省＋env 开关）——产品侧不走 env
//   onProgress：阶段级进度回调（空＝不上报）
SessionComputeReport runSessionCompute(const std::string& sessionDir,
                                       const std::string& outJsonPath = "",
                                       const std::string& verifyJsonPath = "",
                                       const scal::PipelineConfig* cfgIn = nullptr,
                                       const scal::CalibProgressFn& onProgress = nullptr);

// verify 报告序列化（e-e24 门禁输出镜像＋会话账目；亦供测试直调）
nlohmann::json serializeVerifyReport(const LoadedSession& s, const SessionPipelineInput& in,
                                     const scal::PipelineOutput& out, double tempMean);

}  // namespace calibcap
