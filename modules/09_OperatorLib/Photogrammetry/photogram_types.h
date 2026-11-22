#pragma once
// photogram_types.h —— 摄影测量算子族统一数据形态
//   ImageObservation —— 单张照片的标志点像点（编码 ID + 像素坐标）
//   CameraPose       —— 重建所得相机位姿（世界→相机）
//   PhotogramPoint   —— 标志点三维坐标（mm）+ 质量分级
//   PhotogramResult  —— 重建成果（点场+位姿+精度指标）
//   ScaleBarCfg      —— 标尺注册表条目（编码 ID 对 + 已知距离 mm）
#include <cstdint>
#include <string>
#include <vector>

namespace calib {

struct ImageObservation {
    std::string imageName;        // 照片名（不含扩展名）
    int pointId = -1;             // 编码点 ID（>=0 有效；-1=未编码）
    double u = 0.0, v = 0.0;      // 原始像素坐标
    double quality = 0.0;         // 检测质量
};

struct CameraPose {
    std::string imageName;
    double R[9] = {1,0,0, 0,1,0, 0,0,1};   // 旋转矩阵（世界→相机，行主序）
    double C[3] = {0,0,0};                 // 相机中心（mm）
};

enum class PointGrade : uint8_t { A = 0, B = 1, C = 2 };

struct PhotogramPoint {
    int pointId = -1;             // 编码 ID；未编码轨迹为 -1
    double X = 0, Y = 0, Z = 0;   // mm
    PointGrade grade = PointGrade::C;
    int nViews = 0;               // 有效观测数
    double rmsPx = 0.0;           // 逐点重投影残差（px）
};

struct PhotogramResult {
    std::vector<PhotogramPoint> points;
    std::vector<CameraPose> poses;
    double rms2dPx = 0.0;                    // 有效观测 rms（px）
    double scaleBarResidual[2] = {0, 0};     // 标尺约束残差（mm）
    int nObservations = 0;
    int nRejected = 0;
    bool converged = false;
};

struct ScaleBarCfg {
    int idA = -1, idB = -1;
    double distMm = 0.0;
};

} // namespace calib
