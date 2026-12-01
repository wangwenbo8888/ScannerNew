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

#include <array>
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

// 现役激光模型（先验）：光心/虚拟像面/发射曲线均在现役矫正左相机系
struct PriorModel {
    bool ok = false;
    cv::Vec3d C{0, 0, 0};
    double f = 0.0;
    cv::Point2d pp{0.0, 0.0};
    std::vector<std::array<double, 6>> curves;   // Au²+Buv+Cv²+Du+Ev+F（像素）
    cv::Matx33d toPrior = cv::Matx33d::eye();    // 本链矫正左相机系 → 现役矫正左相机系
};

// 先验引导绑定（261129）：段按现役曲线归属成线（顺序＝现役线序）。rest 非空＝未归属段交出（两阶段，
// 见 clusterSegmentsByPrior）；空＝未归属段走平面 RANSAC 追加。
std::vector<BoundLine> bindSegmentsWithPrior(const std::vector<TaggedSegment>& segs,
                                             const BindParams& p, const PriorModel& prior,
                                             double tolPx, double ambigPx, BindReport* rep = nullptr,
                                             std::vector<TaggedSegment>* rest = nullptr);

// 两阶段②：先验里没有的线——按（最近现役曲线, 带符号 Sampson 距离）聚类：同一物理线的段距离相近
// （相邻线相距 ~31px），gapPx 内归一簇；姿态数 < minPoses 的簇作废；离最近现役曲线 < minNewDistPx
// 的段视为同线偏差较大的段（非新线）直接作废。
std::vector<BoundLine> clusterSegmentsByPrior(const std::vector<TaggedSegment>& rest,
                                              const PriorModel& prior, const BindParams& p,
                                              double gapPx, int fanIndexBase, BindReport* rep = nullptr,
                                              double minNewDistPx = 15.0);

// 虚拟像面投影框架（本链矫正左相机系；虚拟相机与矫正左相机同向 R≡I，光心 C）
struct VirtualFrame {
    cv::Vec3d C{0, 0, 0};
    double f = 0.0;
    cv::Point2d pp{0.0, 0.0};
};

// 曲率感知的两阶段②（261130）：光面是曲面——同一条线在虚拟像面的切线角随 v 变化 ~7°（T/V 实测），
// 直线先验/直线参考只能覆盖线的中段，端段成"剩余段"；按"到最近曲线的带符号距离"聚类又会把离两侧
// 邻线等距的新线劈成两半、且距离随 v 漂移 ±15px。本函数改用局部迹线：
//   ① 参考线（refLines，含各姿态 3D 点）从 frame.C 投到虚拟像面，各拟合 u=a+b·v+c·v² 迹线，有效范围＝
//      该线点的 v 范围外扩 max(50px, 10% 跨度)；
//   ② 每个剩余段：各点到各有效迹线的横向偏移 u_i−u_k(v_i) 取段内中位 h_k → 左邻 a（h>0 中最小）、右邻 b
//      （h<0 中最小）。离 a 或 b ≤ clusterNearPx → 回收进该线（同线端段）；两侧都 < clusterMinNewPx → 作废；
//      否则标签 (a, b, h_a)；
//   ③ 按 (a,b) 分组、h_a 排序、间隙 > gapPx 切簇；姿态数 ≥ minPoses 的簇成新线（fanIndex 自 fanIndexBase）；
//   ④ v 覆盖窄（< 新线 60%）的参考线若整体落在新线迹线 ≤ clusterMergePx 内 → 同一物理线，并入新线
//      （该参考线 poseCount 置 −1，调用方移除）。
// refLines 原地更新：回收段并入后重算平面统计。rep 计 newLines/unassigned。
std::vector<BoundLine> clusterSegmentsByTrace(const std::vector<TaggedSegment>& rest,
                                              std::vector<BoundLine>& refLines,
                                              const VirtualFrame& frame, const BindParams& p,
                                              double gapPx, int fanIndexBase, BindReport* rep = nullptr);

// 各段到模型曲线的 |Sampson| 中位（px；以模型光心为投影中心）——离群站诊断/剔除用
std::vector<double> segmentResiduals(const std::vector<TaggedSegment>& segs, const PriorModel& model);

// 平面 RANSAC 绑定：返回按规范序排列的物理线（fanIndex＝0..n-1）。
std::vector<BoundLine> bindSegments(const std::vector<TaggedSegment>& segs,
                                    const BindParams& p, BindReport* rep = nullptr);

}  // namespace laser
}  // namespace calib
