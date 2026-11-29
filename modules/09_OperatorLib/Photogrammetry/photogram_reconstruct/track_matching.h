#pragma once
// track_matching.h —— 未编码点轨迹构建（稠密网机制，Task 5b）
//
// 机制＝沙盒 optimize_v4/v5 认证逻辑重表达：
//   1. 单应对匹配：公共编码点拟合单应（RANSAC thr=3px；内点<6 或中位残差>2px
//      跳过该对）→ 未编码点预测位置近邻（r=max(4, 3×中位残差)）＋正反互检＋一对一
//   2. 并查集轨迹：≥3 视角；同图冲突保留先加入成员
//   3. 三角化：行 R0+x·R2 / R1−y·R2，x=(u−W2)/F（pgstudio 约定：u=W2−F·q0/q2、
//      相机沿 −Z 看——前方点 q2<0）＋重投影过滤（最坏视角剪枝×2）
//   4. 模型化指派：现模型投影→半径内一对一贪心（5px 粗→3px 精两轮）→ ≥6 视角保留
// 认证源：沙盒 optimize_v4.py{fit_homography_ransac/match_pair_h/build_tracks/
// triangulate_tracks}、optimize_v5.py{assign}——C1 已清洗，数值路径对齐。
#include <Eigen/Dense>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace calib {

// 相机几何（去畸变帧约定）
struct TrackCam {
    double W = 1688.0, H = 1400.0, F = 1836.085;
};

// 位姿（R 世界→相机行主序，C 相机中心；与重建网络一致）
struct SimplePose {
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d C = Eigen::Vector3d::Zero();
};

// 轨迹：图下标 → (u, v)（去畸变）
using TrackViews = std::map<int, std::pair<double, double>>;

/// 单应对匹配（一对影像）：
/// codedA/codedB 按 pid 对齐的公共编码点坐标（用于拟合单应）；
/// uncA/uncB 各自未编码观测。返回未编码下标对 (iA, iB)。
std::vector<std::pair<int, int>> matchPairByHomography(
    const std::vector<std::pair<double, double>>& codedA,
    const std::vector<std::pair<double, double>>& codedB,
    const std::vector<std::pair<double, double>>& uncA,
    const std::vector<std::pair<double, double>>& uncB,
    double ransacThrPx = 3.0, int ransacIters = 300,
    double skipMedResPx = 2.0, int minInliers = 6);

/// 并查集轨迹构建（跨全部影像对）。pairMatches: (imgA, iA, imgB, iB)——
/// iA/iB 为 uncodedPerImage 的数组下标；坐标在此回填。
std::vector<TrackViews> buildTracks(
    const std::vector<std::tuple<int, int, int, int>>& pairMatches,
    const std::vector<std::vector<std::pair<double, double>>>& uncodedPerImage,
    int minViews = 3);

/// 单轨迹三角化（DLT 最小二乘；前方判定 q2<0）。
std::optional<Eigen::Vector3d> triangulateTrack(
    const TrackViews& views, const std::vector<SimplePose>& poses,
    const TrackCam& cam);

/// 轨迹批量三角化（认证 v4 语义：全视角三角化、坏视角剪枝至多 2 轮、死刑仅
/// 无解/|X|>1e5/后方/≤3 视角；重投影残差 maxReprojPx 仅作剪枝引导不作死刑；
/// 输出视角封顶 12——v4 BBA 控规模）。
std::vector<std::pair<Eigen::Vector3d, TrackViews>> triangulateTracks(
    std::vector<TrackViews> tracks, const std::vector<SimplePose>& poses,
    const TrackCam& cam, double maxReprojPx = 2.0);

/// 模型化指派：modelPts 投影到各影像 → 半径内一对一贪心（距离升序）。
/// 返回 (模型点下标, 观测集)——仅保留 ≥minViews 者（v5 assign 语义：
/// 观测集全量返回，点的位置由调用方决定，不做三角化过滤）。
std::vector<std::pair<int, TrackViews>> assignModelProjections(
    const std::vector<Eigen::Vector3d>& modelPts,
    const std::vector<SimplePose>& poses,
    const std::vector<std::vector<std::pair<double, double>>>& uncodedPerImage,
    const TrackCam& cam, double radiusPx, int minViews);

// 内部工具（测试可见）：单应拟合
std::optional<Eigen::Matrix3d> fitHomography(
    const std::vector<std::pair<double, double>>& src,
    const std::vector<std::pair<double, double>>& dst);

// 投影（去畸变帧约定 u=W2−F·q0/q2, v=H2+F·q1/q2；前方 q2<0 返回 nullopt）
std::optional<std::pair<double, double>> projectPoint(
    const Eigen::Vector3d& P, const SimplePose& pose, const TrackCam& cam);

} // namespace calib
