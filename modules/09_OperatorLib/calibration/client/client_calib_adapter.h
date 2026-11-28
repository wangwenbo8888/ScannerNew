// client_calib_adapter.h — 客户端标定适配器（沙盒算法 → 01/app 编排层桥接）
//
// 261123 阶段二：不动 PosturePipeline 三段 Lane 架构——提供轻量替代路径。
// CalibrationWorkflow 可选装配本适配器（代替 A 链的 PosturePipeline），
// 在客户端标定场景下使用沙盒验证过的 numberBoard + solvePnP 算法。
// 261128 同步沙盒最新版：新标准板（board_config 装载：双间距/网格外锚/缺孔）、
// PnP 平面二义性消歧、单判据容差、JSON 站位表；新增配置快照 config()——app 装配层
// 据此构造 ClientCaptureSession（门控→截获→帧组落盘的采集会话）。
//
// 设计原则：
//   - 不修改 07 任何现有文件
//   - 不依赖 SchedulerRuntime / SlotRing（简单同步调用）
//   - 兼容 PostureConfirmTable 的目标确认语义
//   - 板配置/站位表从 config/client_*.json 加载
//
// 用法（01 CalibrationWorkflow / app AppContext 装配侧）：
//   auto adapter = std::make_unique<ClientCalibAdapter>();
//   adapter->loadConfig("config/client_board.json", "file:config/client_stations.json",
//                       "config/client_intrinsics.json");
//   // 每帧：adapter->processMarkerFrame(markerL) → ClientPoseResult
//   // 目标确认：adapter->feed(result) → bool（该站确认）
#pragma once
#include <calibration/client/client_calib_types.h>
#include <calibration/client/board_numbering.h>
#include <calibration/client/station_gate.h>

#include <opencv2/core.hpp>
#include <memory>
#include <string>
#include <vector>

namespace Scanner {
namespace calibration {

// 单帧姿态结果（兼容 PostureConfirmTable 的确认语义）
struct ClientPoseResult {
    bool ok = false;                    // 本帧检测是否成功
    int stationId = -1;                 // 当前目标站 ID
    scal::GateReading reading;          // 门控读数（dist/yaw/pitch/偏差）
};

// 站位确认状态
struct ClientSessionSummary {
    int stationsConfirmed = 0;          // 已确认站数
    int totalStations = 0;              // 总站数
    std::vector<int> confirmedIds;      // 已确认站 ID 列表
    bool allDone = false;               // 全部完成
};

// 261128 装载结果快照（loadConfig 成功后有效）：app 装配层据此构造采集会话配置
struct ClientCalibConfig {
    scal::BoardSpec spec;                           // 板定义（client_board.json）
    std::vector<scal::StationTarget> stations;      // 站位表（可见性过滤后）
    std::vector<std::string> stationNotes;          // buildStations 剔除备注（存档备查）
    scal::StereoRig rig;                            // 实机内外参（client_intrinsics.json）
    scal::RectCtx rect;                             // 校正口径上下文（含安装滚转）
    cv::Size imageSize{1688, 1400};                 // 图像尺寸（站位可见性检查用）
    std::string boardJson;
    std::string intrinsicsJson;
};

class ClientCalibAdapter {
public:
    ClientCalibAdapter();
    ~ClientCalibAdapter();

    // ---- 配置装载（装配期调用一次）----
    // boardJson: 板参数（config/client_board.json；261128 起走 board_config 装载器）
    // stationsKindOrJson: 站位表（"file:config/client_stations.json" | "file" | "t25m" 内置）
    // intrinsicsJson: 实机内参（config/client_intrinsics.json：left/right/dist/Rrl/trlMm/imageW/H/mountRollDeg）
    bool loadConfig(const std::string& boardJson,
                    const std::string& stationsKindOrJson,
                    const std::string& intrinsicsJson);

    // ---- 逐帧处理（每标记帧调用）----
    // markerL: 左相机标记帧（灰度 CV_8UC1，补光无激光）
    // 返回本帧姿态结果（ok=false 表示检测失败，不推进确认）
    ClientPoseResult processMarkerFrame(const cv::Mat& markerL);

    // ---- 站位确认（feed 模式，3/5 滑窗）----
    // 返回 true 当当前站确认达标（推进到下一站）
    bool feed(const ClientPoseResult& result);

    // ---- 状态查询 ----
    int currentStationId() const;
    int totalStations() const;
    bool allStationsDone() const;
    ClientSessionSummary summary() const;

    // ---- 跳站（手动跳过当前站）----
    void skipCurrentStation();

    // ---- 获取门控读数（UI 显示用）----
    const scal::GateReading& lastReading() const { return lastReading_; }

    // ---- 获取站位目标（渲染/引导用）----
    const scal::StationTarget& stationTarget(int id) const;

    // ---- 261128 配置快照（loadConfig 后有效；app 装配层构造采集会话用）----
    const ClientCalibConfig& config() const { return cfg_; }

private:
    struct Impl;
    std::unique_ptr<Impl> pImpl_;
    scal::GateReading lastReading_;
    ClientCalibConfig cfg_;
};

}  // namespace calibration
}  // namespace Scanner
