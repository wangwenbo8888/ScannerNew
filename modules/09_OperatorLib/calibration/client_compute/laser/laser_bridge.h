// laser_bridge.h -- 激光链桥接：实机激光帧 → L0 前段分线 → 左右配对（板平面判据）→ L2 逐线重建
//                  → 跨姿态几何绑定 → L3 PJC → L4 温表（按激光组各一套）
// 261128 并入自沙盒 sandbox/sandbox_client_calib/src/laser/laser_bridge.h（客户端标定计算链并入
// 主仓 09）：合成渲染/真值捷径两臂属沙盒测试桩，不并入；并按产品结构改为【逐激光组】
// 拟合——设备运行时 T/V/D/C 四组各有一份温表（curve_map_temp_table*.bin；T/V 另有标定 JSON），
// 原实现把四组混在一起拟合一次。
// 板平面来源：相机链各存活视图的板位姿（rvecsL/tvecsL，与 usedViews 同序）——目标站位位姿
// 与实测可差 ~10mm 离面（261128 实测），不能用作 2mm 判据；无实测位姿的姿态不进激光链。
#pragma once
#include "laser/laser_chain.h"
#include "laser/laser_temp_table.h"
#include "laser/pjc_wrapper.h"
#include "camera/camera_chain.h"
#include "calibration/client/client_calib_types.h"

#include <functional>
#include <string>
#include <opencv2/core/cuda.hpp>

namespace calib {
namespace laser {

// 一个激光组（采集相位）的链路结果
struct LaserGroupResult {
    int phase = -1;                 // 采集相位：0=T（左斜）/1=V（右斜）/2=D（精细）/3=C（深孔）
    std::string name;               // "T"/"V"/"D"/"C"
    bool success = false;           // 绑定出 ≥minLinesForFit 条物理线且 PJC 成功
    std::string message;
    double epipolarRowStep = 0.0;   // 本组链路所用极线栅格行距（温表同栅格）
    cv::Matx33d virtualK = cv::Matx33d::eye();   // 虚拟相机内参＝矫正 P1 3×3

    // —— 前段账目 ——
    int posesConsumed = 0;          // 有线段进绑定的姿态数
    int posesNoPlane = 0;           // 因无实测板位姿被跳过的姿态数
    int segments = 0;               // 三角化成功（板平面滤波后）的线段数
    int pairs = 0;                  // 左右配对数
    int pairRejected = 0;           // 板平面判据拒掉的候选对
    double pairPlaneRms = 0.0;      // 已接受配对的板平面离面 RMS 均值（mm）
    int framesSkipped = 0;          // 空帧/零匹配跳过的（姿态×相位）数
    // 4-4b 板范围门控账目（gateEnabled=false=未启用）
    bool gateEnabled = false;
    int gatePoses = 0, gateRegionFail = 0, gateNoFrame = 0;
    long long gateDroppedTotal = 0, gateSeenTotal = 0;

    // —— 绑定 ——
    BindReport bind;
    std::vector<int> posesPerLine, pointsPerLine;   // 逐物理线
    std::vector<double> lineRmsMm;                   // 逐物理面残差
    // 逐物理线的各姿态点集（矫正左相机系；与 posesPerLine 同序）——离线工具导出对拍用
    std::vector<std::vector<PosePointSet>> linePoints;
    std::vector<std::vector<int>> linePoseIds;
    std::vector<int> rejectedPoses;       // 261129 离群站剔除：按 PJC 残差剔除的站号（热漂移/错段）

    // —— PJC＋外参温表 ——
    LaserPJCResult pjc;
    LaserExtrinsicTable tempTable;
};

struct LaserChainResult {
    bool success = false;           // 主组 T 成立即 true（产品主激光档）；其余组见 groups
    std::string message;
    std::vector<LaserGroupResult> groups;
    // planeMap 键保留（totalPairs 恒 0——落盘契约对齐 07 顶层键）
    struct {
        bool ok = false;
        long long totalPairs = 0;
    } planeMap;
};

// 全链（实机帧源）：views 携带各姿态 p1~p4 激光帧与 marker 帧（CameraViewData::laserGrayL/R、
// markerGrayL/R；poseId 对齐位姿表）；cameraOut 提供内外参/矫正与各存活视图板位姿。
//   boardGate=true：4-4b 板范围门控（marker 帧→makeBoardRegion，每侧独立；K0 理想像面路线）
//   K0L/K0R：阶段0 初始内参（空指针=五锚单应直投）
LaserChainResult RunLaserChainFromPoses(
    const std::vector<scal::StationTarget>& poseTable,
    const scal::CameraChainOutput& cameraOut,
    const scal::BoardSpec& board,
    const LaserChainConfig& cfg,
    const std::vector<scal::CameraViewData>* views,
    const scal::CameraIntrinsics* K0L = nullptr,
    const scal::CameraIntrinsics* K0R = nullptr,
    const std::function<void(const std::string&)>& onStage = nullptr);
// onStage（261129）：阶段文字回调（逐激光组"提取/绑定/拟合"进度；空＝不上报）——整组求解可达
// 数十秒，UI 需要可见的推进而不是停在 50%

}  // namespace laser
}  // namespace calib
