// laser_bridge.cpp -- 激光链桥接实现（实机帧源；逐激光组）
// 261128 并入自沙盒 sandbox/sandbox_client_calib/src/laser/laser_bridge.cpp（客户端标定计算链并入
// 主仓 09）：只保留 261123 实机帧路径，并做产品化改造——
//   ① 左右配对与跨姿态绑定换成几何法（line_binding）：配对用板平面判据（实测板位姿），
//      重建点按板平面滤波；绑定用平面 RANSAC——替代原"x 序名次"绑定；
//   ② 按激光组（T/V/D/C）各自绑定、拟合、出温表——设备运行时四组各有一份温表。
#include "laser/laser_bridge.h"
#include "laser/board_gate.h"    // makeBoardRegion / applyBoardGate
#include "laser/line_binding.h"  // pairSegments / filterByBoardPlane / bindSegments

#include <opencv2/calib3d.hpp>   // cv::Rodrigues
#include <opencv2/core.hpp>

#include <algorithm>
#include <array>
#include <cstdio>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace calib {
namespace laser {

namespace {

// [laser] 诊断行（printf：离线命令行入口可见；主程序内的日志汇聚后续接 diag 钩子）
void diag(const std::string& line) { std::printf("[laser] %s\n", line.c_str()); }

constexpr int kPhaseCount = 4;                 // T/V/D/C（主仓五态灯序：相位 0 补光，1~4 激光）
constexpr const char* kPhaseName[kPhaseCount] = {"T", "V", "D", "C"};

// 前端输出按 label 分组成线段
std::vector<LineSegment2D> groupByLabel(const LaserFramePoints& fp) {
    std::map<int, std::vector<cv::Point2f>> grp;
    for (size_t i = 0; i < fp.points.size() && i < fp.labels.size(); ++i)
        grp[fp.labels[(int)i]].push_back(fp.points[i]);
    std::vector<LineSegment2D> segs;
    segs.reserve(grp.size());
    for (auto& kv : grp) {
        LineSegment2D s;
        s.label = kv.first;
        s.pts = std::move(kv.second);
        cv::Point2f mean(0.f, 0.f);
        for (const auto& q : s.pts) mean += q;
        s.mean = mean * (1.f / static_cast<float>(s.pts.size()));
        segs.push_back(std::move(s));
    }
    return segs;
}

// 实测板位姿（原始左相机系、板心原点、z 轴＝板法向）→ 矫正左相机系板平面
BoardPlane boardPlaneFromPose(const cv::Mat& rvec, const cv::Mat& tvec, const cv::Mat& R1) {
    BoardPlane pl;
    if (rvec.empty() || tvec.empty() || R1.empty()) return pl;
    cv::Mat Rb;
    cv::Rodrigues(rvec, Rb);
    const cv::Vec3d n(Rb.at<double>(0, 2), Rb.at<double>(1, 2), Rb.at<double>(2, 2));
    const cv::Vec3d p(tvec.at<double>(0), tvec.at<double>(1), tvec.at<double>(2));
    const cv::Matx33d R(R1);                   // 矫正左相机与原左相机同光心：X_rect = R1·X_left
    pl.n = R * n;
    const double nn = cv::norm(pl.n);
    if (nn < 1e-12) return pl;
    pl.n *= 1.0 / nn;
    pl.p0 = R * p;
    pl.ok = true;
    return pl;
}

// 逐相位累积
struct PhaseAcc {
    std::vector<TaggedSegment> segs;
    std::set<int> poses;
    int segments = 0, pairs = 0, skipped = 0, frames = 0, pairRejected = 0;
    double planeRmsSum = 0.0;
    int diagPoses = 0;              // 已打印逐姿态诊断的姿态数（每组前 2 个）
};

std::string ft(double v, int n) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.*f", n, v);
    return buf;
}

}  // namespace

LaserChainResult RunLaserChainFromPoses(
    const std::vector<scal::StationTarget>& poseTable,
    const scal::CameraChainOutput& cameraOut,
    const scal::BoardSpec& board,
    const LaserChainConfig& cfg,
    const std::vector<scal::CameraViewData>* views,
    const scal::CameraIntrinsics* K0L,
    const scal::CameraIntrinsics* K0R) {
    LaserChainResult result;
    result.success = false;
    if (cfg.source != LaserChainConfig::Source::Real) {
        result.message = "laser bridge: 仅支持实机帧源（LaserChainConfig::source=Real）";
        return result;
    }
    if (!views) {
        result.message = "laser bridge: real source needs views（会话未提供帧）";
        return result;
    }
    if (cameraOut.rvecsL.size() != cameraOut.usedViews.size() ||
        cameraOut.tvecsL.size() != cameraOut.usedViews.size()) {
        result.message = "laser bridge: 相机链板位姿与存活视图数不一致（rvecsL=" +
                         std::to_string(cameraOut.rvecsL.size()) + " usedViews=" +
                         std::to_string(cameraOut.usedViews.size()) + "）";
        return result;
    }

    // 构造 LaserStereoParams（从相机链输出拷贝）
    LaserStereoParams sp;
    sp.K_L = cameraOut.KL.clone(); sp.D_L = cameraOut.DL.clone();
    sp.K_R = cameraOut.KR.clone(); sp.D_R = cameraOut.DR.clone();
    sp.R = cameraOut.R.clone(); sp.T = cameraOut.T.clone();
    sp.R1 = cameraOut.R1.clone(); sp.R2 = cameraOut.R2.clone();
    sp.P1 = cameraOut.P1.clone(); sp.P2 = cameraOut.P2.clone();
    sp.Q = cameraOut.Q.clone();
    sp.imageSize = cv::Size(2048, 1536);
    for (const auto& vd : *views)                     // 实机分辨率（从首个 marker 帧取）
        if (!vd.markerGrayL.empty()) { sp.imageSize = vd.markerGrayL.size(); break; }

    // 261123 实机 L0 档（左右分离阈值，实测 station_05）：L=80（4~9 条线分离，
    // 40 连晕粘连/120+ 消失）；R=60（右机暗 ~30-50 灰阶）。线核心被回反板散射晕
    // 环绕——阈值恰切晕留核。
    LaserChainConfig cfgRealL = cfg;
    cfgRealL.maskThreshold = 80;
    LaserChainConfig cfgRealR = cfg;
    cfgRealR.maskThreshold = 60;
    LaserFrontend frontendRL(cfgRealL);   // 消费 side=0（左）
    LaserFrontend frontendRR(cfgRealR);   // 消费 side=1（右）
    LaserBackend backendR(sp, cfg);

    // —— 索引：视图按下标/姿态号；marker 帧按 poseId（与相机链检测同源同帧）——
    std::map<int, int> indexByPose;                      // poseId → views 下标（首个）
    std::map<int, std::pair<const cv::Mat*, const cv::Mat*>> markerByPose;
    for (size_t k = 0; k < views->size(); ++k) {
        const auto& vd = (*views)[k];
        indexByPose.emplace(vd.poseId, static_cast<int>(k));
        if (cfg.boardGate && vd.poseId >= 0 && !vd.markerGrayL.empty() && !vd.markerGrayR.empty())
            markerByPose.emplace(vd.poseId,
                                 std::make_pair(&vd.markerGrayL, &vd.markerGrayR));
    }

    std::array<PhaseAcc, kPhaseCount> acc;
    int gatePoses = 0, gateRegionFail = 0, gateNoFrame = 0, posesNoPlane = 0, posesSeen = 0;
    long long gateSeenTotal = 0, gateDroppedTotal = 0;

    // —— 逐姿态：实测板平面 → 逐相位提取 → 板门控 → 左右配对 → 逐线重建 → 板平面滤波 ——
    for (size_t p = 0; p < poseTable.size(); ++p) {
        const auto itI = indexByPose.find(poseTable[p].id);
        if (itI == indexByPose.end()) continue;
        const scal::CameraViewData& vd = (*views)[static_cast<size_t>(itI->second)];
        bool hasLaser = false;
        for (int ph = 0; ph < kPhaseCount; ++ph)
            if (!vd.laserGrayL[(size_t)ph].empty() && !vd.laserGrayR[(size_t)ph].empty()) {
                hasLaser = true;
                break;
            }
        if (!hasLaser) continue;
        ++posesSeen;

        // 实测板位姿：该视图在相机链存活集里的序号（rvecsL/tvecsL 与 usedViews 同序）
        int m = -1;
        for (size_t q = 0; q < cameraOut.usedViews.size(); ++q)
            if (cameraOut.usedViews[q] == itI->second) { m = static_cast<int>(q); break; }
        if (m < 0) {
            ++posesNoPlane;                          // 无实测板位姿 → 板平面判据无从谈起，跳过
            continue;
        }
        const BoardPlane plane = boardPlaneFromPose(cameraOut.rvecsL[static_cast<size_t>(m)],
                                                     cameraOut.tvecsL[static_cast<size_t>(m)], sp.R1);

        // 板门控区域（每侧独立；region 失败/缺帧＝该侧放行不裁＋计数）
        bool gateL = false, gateR = false;
        BoardRegion regL, regR;
        if (cfg.boardGate) {
            const auto it = markerByPose.find(poseTable[p].id);
            if (it == markerByPose.end()) {
                ++gateNoFrame;
            } else {
                regL = makeBoardRegion(*it->second.first, board,
                                       cfg.boardGateMarginMm, cfg.boardGateMinAreaPx, K0L);
                regR = makeBoardRegion(*it->second.second, board,
                                       cfg.boardGateMarginMm, cfg.boardGateMinAreaPx, K0R);
                gateL = regL.ok;
                gateR = regR.ok;
                gateRegionFail += (regL.ok ? 0 : 1) + (regR.ok ? 0 : 1);
                if (gateL || gateR) ++gatePoses;
            }
        }

        for (int ph = 0; ph < kPhaseCount; ++ph) {
            PhaseAcc& a = acc[(size_t)ph];
            ++a.frames;
            auto fl = frontendRL.Extract(vd.laserGrayL[(size_t)ph], 0);
            auto fr = frontendRR.Extract(vd.laserGrayR[(size_t)ph], 1);
            if (gateL) {
                gateSeenTotal += static_cast<long long>(fl.points.size());
                gateDroppedTotal += applyBoardGate(fl, regL);
            }
            if (gateR) {
                gateSeenTotal += static_cast<long long>(fr.points.size());
                gateDroppedTotal += applyBoardGate(fr, regR);
            }
            if (fl.points.size() < static_cast<size_t>(cfg.bind.minSegmentPoints) ||
                fr.points.size() < static_cast<size_t>(cfg.bind.minSegmentPoints)) {
                ++a.skipped;                       // 空帧/点太少
                continue;
            }
            const auto segsL = groupByLabel(fl);
            const auto segsR = groupByLabel(fr);
            PairingReport pr;
            const auto pair = pairSegments(segsL, segsR, sp, cfg, plane, &pr);
            a.pairs += pr.pairs;
            a.pairRejected += pr.candRejected;
            a.planeRmsSum += pr.planeRmsSum;
            int any = 0, beforeFilter = 0;
            for (size_t i = 0; i < segsL.size(); ++i) {
                if (pair[i] < 0) continue;
                auto pps = backendR.Reconstruct(segsL[i].pts, segsR[static_cast<size_t>(pair[i])].pts,
                                                0, nullptr);
                if (pps.points3d.size() < static_cast<size_t>(cfg.bind.minSegmentPoints)) continue;
                ++beforeFilter;
                // 重建点按板平面滤波（同配对门限）：三角化/匹配个别坏点在此剔除
                const size_t n0 = pps.points3d.size();
                filterByBoardPlane(pps.points3d, plane, cfg.bind.planeInlierMm);
                pps.lineIds.assign(pps.points3d.size(), 0);
                if (pps.points3d.size() < static_cast<size_t>(cfg.bind.minSegmentPoints)) continue;
                if (n0 != pps.points3d.size())
                    diag("pose" + std::to_string(poseTable[p].id) + " " + kPhaseName[ph] +
                         "：重建点 " + std::to_string(n0) + " → 板平面内 " +
                         std::to_string(pps.points3d.size()));
                a.segs.push_back(TaggedSegment{poseTable[p].id, std::move(pps)});
                ++a.segments;
                ++any;
            }
            if (a.diagPoses < 2 && (segsL.size() > 1 || segsR.size() > 1)) {
                ++a.diagPoses;
                diag("pose" + std::to_string(poseTable[p].id) + " " + kPhaseName[ph] +
                     "：L段 " + std::to_string(segsL.size()) + " R段 " + std::to_string(segsR.size()) +
                     " 配对 " + std::to_string(pr.pairs) + "（拒 " + std::to_string(pr.candRejected) +
                     "）重建 " + std::to_string(beforeFilter) + "→" + std::to_string(any));
            }
            if (any > 0) a.poses.insert(poseTable[p].id);
            else ++a.skipped;                      // 无配对或全部零匹配
        }
    }
    frontendRL.Destroy();
    frontendRR.Destroy();
    backendR.Destroy();

    // —— 逐激光组：跨姿态绑定 → PJC → 外参温表 ——
    for (int ph = 0; ph < kPhaseCount; ++ph) {
        PhaseAcc& a = acc[(size_t)ph];
        LaserGroupResult g;
        g.phase = ph;
        g.name = kPhaseName[ph];
        g.epipolarRowStep = cfg.epipolarRowStep;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) g.virtualK(r, c) = sp.P1.at<double>(r, c);
        g.posesConsumed = static_cast<int>(a.poses.size());
        g.posesNoPlane = posesNoPlane;
        g.segments = a.segments;
        g.pairs = a.pairs;
        g.pairRejected = a.pairRejected;
        g.pairPlaneRms = a.pairs > 0 ? a.planeRmsSum / a.pairs : 0.0;
        g.framesSkipped = a.skipped;
        g.gateEnabled = cfg.boardGate;
        g.gatePoses = gatePoses;
        g.gateRegionFail = gateRegionFail;
        g.gateNoFrame = gateNoFrame;
        g.gateSeenTotal = gateSeenTotal;
        g.gateDroppedTotal = gateDroppedTotal;

        auto lines = bindSegments(a.segs, cfg.bind, &g.bind);
        for (const auto& bl : lines) {
            int n = 0;
            for (const auto& ps : bl.poses) n += static_cast<int>(ps.points3d.size());
            g.posesPerLine.push_back(bl.poseCount);
            g.pointsPerLine.push_back(n);
            g.lineRmsMm.push_back(bl.rmsMm);
            g.linePoseIds.push_back(bl.segPoseIds);
        }
        diag("组 " + g.name + "：有激光姿态 " + std::to_string(posesSeen) + "（有线段 " +
             std::to_string(g.posesConsumed) + "，无板位姿跳过 " + std::to_string(posesNoPlane) +
             "） 配对 " + std::to_string(g.pairs) + "（拒 " + std::to_string(g.pairRejected) +
             "，板平面离面 RMS " + ft(g.pairPlaneRms, 3) + "mm） 线段 " + std::to_string(g.segments) +
             " → 物理线 " + std::to_string(lines.size()) + "（未归属 " +
             std::to_string(g.bind.unassigned) + " 作废 " + std::to_string(g.bind.rejected) +
             "） 扇角间隔 " + ft(g.bind.fanStepDeg, 3) + "°");

        if (static_cast<int>(lines.size()) < cfg.bind.minLinesForFit) {
            g.success = false;
            g.message = "组 " + g.name + " 物理线不足（" + std::to_string(lines.size()) + " 条，需 ≥" +
                        std::to_string(cfg.bind.minLinesForFit) + "）——线段 " +
                        std::to_string(g.segments) + " 条未能绑成足够的物理面，本组无标定产出";
            diag(g.message);
            result.groups.push_back(std::move(g));
            continue;
        }
        std::vector<std::vector<PosePointSet>> vec;
        vec.reserve(lines.size());
        for (auto& bl : lines) vec.push_back(std::move(bl.poses));
        g.pjc = RunProjectorJointCalib(vec, sp, cfg);
        g.linePoints = std::move(vec);     // 点集留存（离线导出对拍用）
        if (!g.pjc.result.success) {
            g.success = false;
            g.message = "组 " + g.name + " PJC：" + g.pjc.result.message;
            diag(g.message);
            result.groups.push_back(std::move(g));
            continue;
        }
        {
            const cv::Vec3d ptRect(g.pjc.result.projectorT[0], g.pjc.result.projectorT[1],
                                   g.pjc.result.projectorT[2]);
            g.tempTable = BuildLaserExtrinsicTempTable(ProjectorTToLeftFrame(ptRect, sp.R1),
                                                       sp, cfg.tempSpec);
        }
        g.success = true;
        g.message = "组 " + g.name + " ok：线数 " + std::to_string(g.pjc.result.lineCount) +
                    " 残差 " + ft(g.pjc.result.finalSampsonRms, 4) + "px（初 " +
                    ft(g.pjc.result.initialSampsonRms, 2) + "） 光心 (" +
                    ft(g.pjc.result.projectorT[0], 2) + "," + ft(g.pjc.result.projectorT[1], 2) + "," +
                    ft(g.pjc.result.projectorT[2], 2) + ")mm";
        diag(g.message);
        result.groups.push_back(std::move(g));
    }

    // 主组 T＝产品主激光档
    for (const auto& g : result.groups) {
        if (g.phase == 0) {
            result.success = g.success;
            result.message = g.message;
        }
    }
    return result;
}

}  // namespace laser
}  // namespace calib
