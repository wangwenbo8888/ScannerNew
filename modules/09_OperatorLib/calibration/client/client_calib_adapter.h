// client_calib_adapter.h — 客户端标定适配器（沙盒算法 → 07/01 管线接口桥接）
//
// 261123 阶段二：不动 PosturePipeline 三段 Lane 架构——提供轻量替代路径。
// CalibrationWorkflow 可选装配本适配器（代替 A 链的 PosturePipeline），
// 在客户端标定场景下使用沙盒验证过的 numberBoard + solvePnP 算法。
//
// 设计原则：
//   - 不修改 07 任何现有文件
//   - 不依赖 SchedulerRuntime / SlotRing（简单同步调用）
//   - 兼容 PostureConfirmTable 的目标确认语义
//   - 板配置/站位表从 config/client_*.json 加载
//
// 用法（01 CalibrationWorkflow 装配侧）：
//   auto adapter = std::make_unique<ClientCalibAdapter>();
//   adapter->loadConfig("config/client_board.json", "config/client_stations.json",
//                       intrinsicsJsonPath);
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

class ClientCalibAdapter {
public:
    ClientCalibAdapter();
    ~ClientCalibAdapter();

    // ---- 配置装载（装配期调用一次）----
    // boardJson: 板参数（config/client_board.json）
    // stationsJson: 站位表（config/client_stations.json 或 "t25m" 内置）
    // intrinsicsJson: 内参（config/calibration.json 或专用文件）
    bool loadConfig(const std::string& boardJson,
                    const std::string& stationsKindOrJson,
                    const std::string& intrinsicsJson);

    // ---- 逐帧处理（每标记帧调用）----
    // markerL: 左相机标记帧（灰度 CV_8UC1，补光无激光）
    // 返回本帧姿态结果（ok=false 表示检测失败，不推进确认）
    ClientPoseResult processMarkerFrame(const cv::Mat& markerL);

    // ---- 站位确认（-feed 模式，3/5 滑窗）----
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

private:
    struct Impl;
    std::unique_ptr<Impl> pImpl_;
    scal::GateReading lastReading_;
};

}  // namespace calibration
}  // namespace Scanner
