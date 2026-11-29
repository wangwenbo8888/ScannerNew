// line_binding.h -- 激光线身份绑定（261128；几何法替代"x 序名次"绑定）
//
// 背景：实机多线管每帧多条激光线，前端 CCL 分线后只知道"这是哪条连通线段"，不知道它是
//   哪条物理激光线。旧实现按同相位内平均 x 的名次跨姿态绑定——每帧检出线数一变就错位
//   （真机实证：44 桶里只有 2 桶攒够姿态，PJC 病态）。本模块两步几何约束：
//   ① 左右配对（板平面判据）：激光线画在标定板上，板平面由标记点实测位姿给出 → 逐左点以
//      视差三角化，内点率（|离面距|<2mm）≥80% 才接受配对，内点离面 RMS 小者优先一一指派
//      （沙盒 scripts/laser_lines_extract.py pair_eval 同口径）。
//      261128 实证：仅用"视差落深度窗"的宽松判据会放过错配（T 组 27 个假平面、PJC 残差 2.5px）。
//   ② 跨姿态绑定：同一物理激光线各姿态的截线共面（都在过激光器中心的平面内）——
//      平面 RANSAC＋TLS 精修＋碎片合并（沙盒 scripts/laser_lines_bind.py 的 C++ 移植；
//      261128 真机数据实证 T 组 19 个平面、扇角间隔 1.43°/线）。规范序＝法向绕扇形
//      公共轴的方位角。参数/账目结构在 laser_params.h（BindParams/BindReport）。
#pragma once

#include "laser/laser_params.h"
#include "projector_joint_calib.h"   // calib::PosePointSet

#include <opencv2/core.hpp>

#include <cstddef>
#include <vector>

namespace calib {
namespace laser {

// 一帧一侧的一个连通线段（前端 Steger 点按 label 分组；原始畸变系像素）
struct LineSegment2D {
    std::vector<cv::Point2f> pts;
    int label = 0;
    cv::Point2f mean{0.f, 0.f};   // 点均值（原始系）
};

// 标定板平面（矫正左相机系）：n＝单位法向，p0＝板心
struct BoardPlane {
    cv::Vec3d n{0, 0, 1};
    cv::Vec3d p0{0, 0, 0};
    bool ok = false;
};

struct PairingReport {
    int segsL = 0, segsR = 0, pairs = 0;
    int candRejected = 0;            // 内点率/内点数不足被拒的候选对
    double planeRmsSum = 0.0;        // 已接受配对的板平面离面 RMS 之和（均值＝/pairs）
};

// 左右线段配对（板平面判据，一一指派）。plane 须 ok（无实测板位姿的姿态不应进本函数）。
// 返回 segsL[i] → segsR 下标（-1＝未配上）。
std::vector<int> pairSegments(const std::vector<LineSegment2D>& segsL,
                              const std::vector<LineSegment2D>& segsR,
                              const LaserStereoParams& sp,
                              const LaserChainConfig& cfg,
                              const BoardPlane& plane,
                              PairingReport* rep = nullptr);

// 3D 点板平面滤波：原地保留 |n·(X−p0)| < maxMm 的点，返回保留数（plane 无效时全保留）
size_t filterByBoardPlane(std::vector<cv::Vec3f>& pts, const BoardPlane& plane, double maxMm);

// 跨姿态的一帧线段（三角化后，矫正左相机系）
struct TaggedSegment {
    int poseId = -1;
    PosePointSet pps;
};

struct BoundLine {
    std::vector<PosePointSet> poses;   // 各姿态点集（lineIds 统一＝本线下标+1）
    cv::Vec3d normal{0, 0, 0};         // 平面法向（TLS）
    cv::Vec3d center{0, 0, 0};
    double rmsMm = 0.0;                // 全部成员点到平面距离的 RMS
    int poseCount = 0;
    int fanIndex = 0;                  // 规范序下标（绕扇形公共轴方位角升序）
    std::vector<int> segPoseIds;       // 诊断：成员线段所属姿态（与 poses 同序）
};

// 平面 RANSAC 绑定：返回按规范序排列的物理线（fanIndex＝0..n-1）。
std::vector<BoundLine> bindSegments(const std::vector<TaggedSegment>& segs,
                                    const BindParams& p, BindReport* rep = nullptr);

}  // namespace laser
}  // namespace calib
