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
#include <opencv2/imgproc.hpp>    // cv::circle（圆点盘排除掩膜）

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <array>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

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

// 261129 圆点盘排除掩膜：标记相位圆心（亚像素）＋标记帧饱和圆斑半径（逐点量，大小点各自准）＋边距
cv::Mat makeDotExclusion(const cv::Mat& marker, const std::vector<cv::Point2f>& centers, int padPx) {
    cv::Mat excl;
    if (marker.empty() || marker.type() != CV_8UC1 || centers.empty()) return excl;
    excl = cv::Mat::zeros(marker.size(), CV_8U);
    const int W = 40;
    for (const auto& c : centers) {
        int cnt = 0;
        for (int y = std::max(0, cvRound(c.y) - W); y < std::min(marker.rows, cvRound(c.y) + W); ++y) {
            const uchar* row = marker.ptr<uchar>(y);
            for (int x = std::max(0, cvRound(c.x) - W); x < std::min(marker.cols, cvRound(c.x) + W); ++x) {
                const double dx = x - c.x, dy = y - c.y;
                if (dx * dx + dy * dy <= W * W && row[x] >= 200) ++cnt;
            }
        }
        const double r = std::sqrt(cnt / CV_PI) + padPx;
        cv::circle(excl, c, static_cast<int>(std::ceil(r)), cv::Scalar(255), -1);
    }
    return excl;
}

std::string ft(double v, int n) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.*f", n, v);
    return buf;
}

// 光心初值：各物理线平面都过激光器中心 → 平面最小二乘交点（Σ w·n nᵀ）C = Σ w·n (n·c)。
// 鲁棒化（261129）：绑线在临界段上可能翻（上游 GPU 浮点不确定性），少数假平面会把交点拉飞——
// 按姿态数加权＋迭代剔除离群平面（|n·(C−c)| > max(1mm, 3×中位)）。法向共轴退化时 SVD 伪逆取
// 最小范数解（公共轴线上任一点等价——激光面不变）；axis 回传公共轴方向，供沿线备选起点。
cv::Vec3d planeIntersectionInitial(const std::vector<BoundLine>& lines, cv::Vec3d* axis = nullptr) {
    const size_t n = lines.size();
    std::vector<char> keep(n, 1);
    cv::Vec3d C(0, 0, 0);
    for (int it = 0; it < 4; ++it) {
        cv::Matx33d A = cv::Matx33d::zeros();
        cv::Vec3d b(0, 0, 0);
        for (size_t k = 0; k < n; ++k) {
            if (!keep[k]) continue;
            const cv::Vec3d& v = lines[k].normal;
            const double w = static_cast<double>(std::max(1, lines[k].poseCount));
            A += cv::Matx33d(v(0) * v(0), v(0) * v(1), v(0) * v(2),
                             v(1) * v(0), v(1) * v(1), v(1) * v(2),
                             v(2) * v(0), v(2) * v(1), v(2) * v(2)) * w;
            b += (v * v.dot(lines[k].center)) * w;
        }
        bool ok = false;
        const cv::Matx33d Ai = A.inv(cv::DECOMP_SVD, &ok);
        if (!ok) break;
        C = Ai * b;
        std::vector<double> r;
        for (size_t k = 0; k < n; ++k)
            if (keep[k]) r.push_back(std::abs(lines[k].normal.dot(C - lines[k].center)));
        if (r.empty()) break;
        std::sort(r.begin(), r.end());
        const double thr = std::max(1.0, 3.0 * r[r.size() / 2]);
        for (size_t k = 0; k < n; ++k)
            if (keep[k] && std::abs(lines[k].normal.dot(C - lines[k].center)) > thr) keep[k] = 0;
    }
    if (axis) {
        // 公共轴＝Σ n nᵀ 最小特征向量
        cv::Matx33d M = cv::Matx33d::zeros();
        for (size_t k = 0; k < n; ++k) {
            if (!keep[k]) continue;
            const cv::Vec3d& v = lines[k].normal;
            M += cv::Matx33d(v(0) * v(0), v(0) * v(1), v(0) * v(2),
                             v(1) * v(0), v(1) * v(1), v(1) * v(2),
                             v(2) * v(0), v(2) * v(1), v(2) * v(2));
        }
        cv::Mat ev, evec;
        cv::eigen(cv::Mat(M), ev, evec);
        *axis = cv::Vec3d(evec.at<double>(2, 0), evec.at<double>(2, 1), evec.at<double>(2, 2));
        const double nn = cv::norm(*axis);
        if (nn > 1e-12) *axis *= 1.0 / nn;
    }
    return C;
}

}  // namespace

LaserChainResult RunLaserChainFromPoses(
    const std::vector<scal::StationTarget>& poseTable,
    const scal::CameraChainOutput& cameraOut,
    const scal::BoardSpec& board,
    const LaserChainConfig& cfg,
    const std::vector<scal::CameraViewData>* views,
    const scal::CameraIntrinsics* K0L,
    const scal::CameraIntrinsics* K0R,
    const std::function<void(const std::string&)>& onStage) {
    auto stage = [&onStage](const std::string& s) { if (onStage) onStage(s); };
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
                if (const char* feDir = std::getenv("CALIB_FE_DUMP"); feDir && *feDir) {   // 诊断：门控四边形
                    std::filesystem::create_directories(feDir);
                    std::ofstream f(std::string(feDir) + "/gate_" + std::to_string(poseTable[p].id) + ".txt");
                    for (int q = 0; q < 4; ++q) f << regL.quad[q].x << " " << regL.quad[q].y << (q == 3 ? "\n" : " ");
                    for (int q = 0; q < 4; ++q) f << regR.quad[q].x << " " << regR.quad[q].y << (q == 3 ? "\n" : " ");
                    f << "okL " << regL.ok << " okR " << regR.ok << " dotsL " << regL.dotsUsed << " dotsR " << regR.dotsUsed
                      << " " << regL.message << " | " << regR.message << "\n";
                }
            }
        }

        // 261129 圆点盘排除掩膜（标记相位圆心＋标记帧圆斑半径；每姿态一次，左右各自）
        const cv::Mat exclL = makeDotExclusion(vd.markerGrayL, vd.centersL, cfg.dotExcludePadPx);
        const cv::Mat exclR = makeDotExclusion(vd.markerGrayR, vd.centersR, cfg.dotExcludePadPx);
        for (int ph = 0; ph < kPhaseCount; ++ph) {
            PhaseAcc& a = acc[(size_t)ph];
            ++a.frames;
            auto fl = frontendRL.Extract(vd.laserGrayL[(size_t)ph], 0, exclL);
            auto fr = frontendRR.Extract(vd.laserGrayR[(size_t)ph], 1, exclR);
            // 诊断（env CALIB_FE_DUMP=<目录>）：导出前端原始出点（label,x,y；板门控/配对之前）
            if (const char* feDir = std::getenv("CALIB_FE_DUMP"); feDir && *feDir) {
                auto dump = [&](const LaserFramePoints& fp, char side) {
                    std::filesystem::create_directories(feDir);
                    std::ofstream f(std::string(feDir) + "/fe_" + std::to_string(poseTable[p].id) + "_" +
                                    kPhaseName[ph] + "_" + side + ".bin", std::ios::binary | std::ios::trunc);
                    const int32_t n = static_cast<int32_t>(fp.points.size());
                    f.write(reinterpret_cast<const char*>(&n), 4);
                    for (int32_t i = 0; i < n; ++i) {
                        const int32_t lab = fp.labels[(size_t)i];
                        const float xy[2] = {fp.points[(size_t)i].x, fp.points[(size_t)i].y};
                        f.write(reinterpret_cast<const char*>(&lab), 4);
                        f.write(reinterpret_cast<const char*>(xy), 8);
                    }
                };
                dump(fl, 'L'); dump(fr, 'R');
            }
            const size_t nFrontL = fl.points.size(), nFrontR = fr.points.size();
            size_t dropL = 0, dropR = 0;
            if (gateL) {
                gateSeenTotal += static_cast<long long>(fl.points.size());
                dropL = applyBoardGate(fl, regL);
                gateDroppedTotal += dropL;
            }
            if (gateR) {
                gateSeenTotal += static_cast<long long>(fr.points.size());
                dropR = applyBoardGate(fr, regR);
                gateDroppedTotal += dropR;
            }
            if (fl.points.size() < static_cast<size_t>(cfg.bind.minSegmentPoints) ||
                fr.points.size() < static_cast<size_t>(cfg.bind.minSegmentPoints)) {
                ++a.skipped;                       // 空帧/点太少
                continue;
            }
            const auto segsL = groupByLabel(fl);
            const auto segsR = groupByLabel(fr);
            size_t nSegL = 0, nSegR = 0;        // 满足最少点数的段
            for (const auto& s : segsL) nSegL += s.pts.size() >= static_cast<size_t>(cfg.bind.minSegmentPoints);
            for (const auto& s : segsR) nSegR += s.pts.size() >= static_cast<size_t>(cfg.bind.minSegmentPoints);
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
            // 261129 分级诊断（每姿态一行）：前端出点 → 板门控裁掉 → 分段（≥minSegmentPoints）→ 配对 → 重建
            {
                size_t keepL = 0, keepR = 0;
                for (const auto& s : segsL) keepL += s.pts.size();
                for (const auto& s : segsR) keepR += s.pts.size();
                diag("pose" + std::to_string(poseTable[p].id) + " " + kPhaseName[ph] +
                     "：前端 L" + std::to_string(nFrontL) + "/R" + std::to_string(nFrontR) +
                     " 门控裁 L" + std::to_string(dropL) + "/R" + std::to_string(dropR) +
                     " 段 L" + std::to_string(segsL.size()) + "(≥" + std::to_string(cfg.bind.minSegmentPoints) + ":" +
                     std::to_string(nSegL) + ")/R" + std::to_string(segsR.size()) + "(" + std::to_string(nSegR) + ")" +
                     " 点 " + std::to_string(keepL) + "/" + std::to_string(keepR) +
                     " 配对 " + std::to_string(pr.pairs) + "（拒 " + std::to_string(pr.candRejected) + "）重建 " +
                     std::to_string(beforeFilter) + "→" + std::to_string(any) + (gateL || gateR ? "" : " [门控区失败]"));
            }
            if (any > 0) a.poses.insert(poseTable[p].id);
            else ++a.skipped;                      // 无配对或全部零匹配
            // 诊断（env CALIB_FE_DUMP）：绑定前逐段导出（poseId, n, n×3 f32），用于评估提取口径
            if (const char* feDir = std::getenv("CALIB_FE_DUMP"); feDir && *feDir && any > 0) {
                std::filesystem::create_directories(feDir);
                std::ofstream f(std::string(feDir) + "/segs_" + kPhaseName[ph] + ".bin",
                                std::ios::binary | std::ios::app);
                for (int t = 0; t < any; ++t) {
                    const auto& s = a.segs[a.segs.size() - static_cast<size_t>(any - t)];
                    const int32_t pid = s.poseId, n = static_cast<int32_t>(s.pps.points3d.size());
                    f.write(reinterpret_cast<const char*>(&pid), 4);
                    f.write(reinterpret_cast<const char*>(&n), 4);
                    f.write(reinterpret_cast<const char*>(s.pps.points3d.data()), static_cast<std::streamsize>(12 * n));
                }
            }
        }
    }
    frontendRL.Destroy();
    frontendRR.Destroy();
    backendR.Destroy();

    // —— 逐激光组：跨姿态绑定 → PJC → 外参温表 ——
    {
        long long segsAll = 0;
        for (const auto& a : acc) segsAll += a.segments;
        stage("逐姿态提取配对完成（重建线段 " + std::to_string(segsAll) + " 条），开始逐激光组绑定与拟合");
    }
    for (int ph = 0; ph < kPhaseCount; ++ph) {
        PhaseAcc& a = acc[(size_t)ph];
        LaserGroupResult g;
        g.phase = ph;
        g.name = kPhaseName[ph];
        stage("激光组 " + g.name + "：绑定（归属现役曲线 / 聚类新线）");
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

        // 261129 先验引导绑定：现役激光档给段定线号（顺序＝现役线序）；未归属段 RANSAC
        PriorModel prior;
        std::string priorNote = "无";
        if (!cfg.priorLaserJson[ph].empty()) {
            std::ifstream pf(cfg.priorLaserJson[ph]);
            if (!pf) {
                priorNote = "缺 " + cfg.priorLaserJson[ph];
            } else {
                try {
                    nlohmann::json pj;
                    pf >> pj;
                    const auto& pjc = pj.at("pjc");
                    const auto& T = pjc.at("projectorT");
                    prior.C = cv::Vec3d(T[0].get<double>(), T[1].get<double>(), T[2].get<double>());
                    prior.f = pjc.at("f").get<double>();
                    const auto& pp = pjc.at("principalPoint");
                    prior.pp = cv::Point2d(pp[0].get<double>(), pp[1].get<double>());
                    for (const auto& c : pjc.at("emissionCurves")) {
                        std::array<double, 6> cf{};
                        const auto& v = c.at("coeffs");
                        for (int t = 0; t < 6 && t < static_cast<int>(v.size()); ++t) cf[static_cast<size_t>(t)] = v[static_cast<size_t>(t)].get<double>();
                        prior.curves.push_back(cf);
                    }
                    prior.toPrior = cfg.priorR1.empty() ? cv::Matx33d::eye()
                                                        : cv::Matx33d(cfg.priorR1) * cv::Matx33d(sp.R1).t();
                    prior.ok = !prior.curves.empty();
                    priorNote = prior.ok ? cfg.priorLaserJson[ph] + "（曲线 " + std::to_string(prior.curves.size()) + " 条）"
                                         : "曲线为空";
                } catch (const std::exception& e) {
                    priorNote = std::string("解析失败：") + e.what();
                }
            }
        }
        std::vector<TaggedSegment> rest;      // 先验里没有的线段（两阶段：先验线 PJC 后按现役曲线聚类）
        auto lines = bindSegmentsWithPrior(a.segs, cfg.bind, prior, cfg.priorTolPx, cfg.priorAmbigPx, &g.bind, &rest);
        // 先验失配保护：归属段不足一半＝设备几何相对现役档变化大（如摔碰后），先验不可用 → 退回纯 RANSAC 绑定
        if (prior.ok && !a.segs.empty() &&
            static_cast<double>(g.bind.priorAssigned) < 0.5 * static_cast<double>(a.segs.size())) {
            diag("组 " + g.name + "：先验归属仅 " + std::to_string(g.bind.priorAssigned) + "/" + std::to_string(a.segs.size()) +
                 " 段——先验失配，退回平面 RANSAC 绑定");
            rest.clear();
            prior.ok = false;
            lines = bindSegments(a.segs, cfg.bind, &g.bind);
        }
        diag("组 " + g.name + "：先验 " + priorNote + "；归属段 " + std::to_string(g.bind.priorAssigned) + "/" +
             std::to_string(a.segs.size()) + "，现役线 " + std::to_string(g.bind.priorLines) + " 条，剩余段 " +
             std::to_string(rest.size()));
        diag("组 " + g.name + "：有激光姿态 " + std::to_string(posesSeen) + "（有线段 " +
             std::to_string(g.posesConsumed) + "，无板位姿跳过 " + std::to_string(posesNoPlane) +
             "） 配对 " + std::to_string(g.pairs) + "（拒 " + std::to_string(g.pairRejected) +
             "，板平面离面 RMS " + ft(g.pairPlaneRms, 3) + "mm） 线段 " + std::to_string(g.segments) +
             " 扇角间隔 " + ft(g.bind.fanStepDeg, 3) + "°");

        // 261129 拟合稳健化——先粗后精。实测：绑线结果含少量可疑线（姿态数 4~7、平面残差 >1mm），
        // 它们随上游 GPU 浮点抖动而变，把求解器的最小点带偏（离真解 2.5mm 的起点都进不了真解盆地）；
        // 而沿扇形公共轴又是一维浅谷。故：① 只用可靠线（姿态数 ≥ pjcMinPoses、平面残差 ≤1.5mm）
        // 求光心——以鲁棒平面交点为基准沿公共轴 ±100mm 每 10mm 布起点、完整求解，残差低于算子告警线
        // 即停；② 再用全部线从该光心出发做最终拟合（曲线须覆盖全部线）。求解器本身不改（算子缺省
        // 口径）。短迭代探测不可用：初残差上百像素，25 轮远未收敛。
        calib::ProjectorJointCalibParams op;   // 算子缺省口径（R4A L3）
        op.jacThreads = 1;                     // 串行逐位一致：同输入同结果（病态方向上对求和次序敏感）
        const double good = op.anomalyRmsThreshold;     // 0.15px：算子「异常拟合」告警线
        const bool centerSnap = [] {                     // 261130 光心弱轴钉定（默认开；env CALIB_CENTER_SNAP=0 关）
            const char* e = std::getenv("CALIB_CENTER_SNAP");
            return !(e && std::string(e) == "0");
        }();
        // 261130 发射曲线＝沿 TLS 主方向的抛物线（光心取 PJC）。实测光面是曲面：单站整条线 3D 共线 rms 1.0mm
        //（平面∩平板应为直线），各线跨站 TLS 平面 rms 中心线 0.03mm、边缘线 1.6mm；左图射线与光面掠射，CMTT
        // 生成器按极线与曲线求交定深度，曲线偏 1px → 深度偏 ~4mm → uR 偏 ~4px。故：
        //   · "曲线取直"（TLS 直线，残差 T 4.0/V 3.3/D 1.4px）后温表与厂家表同 (xL,row,lid) 的 uR 差中位
        //     35px（T）/27px（V），不可用于匹配（cfg.straightenCurves 仅留作对照）；
        //   · PJC 隐式六参数圆锥曲线在观测区拟合 0.055px，但近直线短弧的二次项病态（二次项为厂家 25 倍，
        //     第二分支进入像面）→ CMTT 解错分支（261129 真机复现）；多线版算子 curveDegree=2 未实现（仅关
        //     正则、不约束 B=C=0），不可用；
        //   · 本法：每线 3D 点从 PJC 光心投到虚拟像面 → TLS 主方向 d、法向 n → 局部坐标 along/perp → 线性
        //     最小二乘 perp = a + b·along + c·along²（along 归一化保条件数）→ 展开为一般式二次曲线（判别式
        //     ≡0、顶点在数据质心、两侧臂平滑外推）。实测残差 T 0.095 / V 0.135 / D 0.130 px；抛物线残差对光心
        //     的最小点与 PJC 光心重合（偏 0.5mm → 0.15px），光心沿用 PJC 解。finalSampsonRms 改记抛物线
        //     垂距 rms（像素）——下游自先验/离群站/预期线数/温表均据此曲线。
        auto refitParabolic = [&](LaserPJCResult& r, const std::vector<std::vector<PosePointSet>>& ls) {
            if (!r.result.success) return;
            const cv::Vec3d C(r.result.projectorT[0], r.result.projectorT[1], r.result.projectorT[2]);
            const double f = pjcFocalFromP1(sp.P1);
            const cv::Point2d pp = pjcPrincipalFromP1(sp.P1);
            double s2All = 0.0;
            size_t nAll = 0;
            auto invalidate = [&](size_t k) {                           // 拟合失败：曲线置空（pointCount=0），重编号时剔除
                if (k >= r.result.emissionCurves.size()) return;
                calib::ImplicitCurve& c = r.result.emissionCurves[k];
                for (int t = 0; t < 6; ++t) c.coeffs[t] = 0.0;
                c.discriminant = 0.0;
                c.sampsonRms = 0.0;
                c.pointCount = 0;
            };
            for (size_t k = 0; k < r.result.usedLineIdx.size() && k < r.result.emissionCurves.size(); ++k) {
                const int li = r.result.usedLineIdx[k];
                if (li < 0 || li >= static_cast<int>(ls.size())) { invalidate(k); continue; }
                std::vector<cv::Point2d> uv;
                for (const auto& ps : ls[static_cast<size_t>(li)])
                    for (const auto& X : ps.points3d) {
                        const cv::Vec3d q(X(0) - C[0], X(1) - C[1], X(2) - C[2]);
                        if (std::abs(q[2]) < 1e-9) continue;
                        uv.emplace_back(f * q[0] / q[2] + pp.x, f * q[1] / q[2] + pp.y);
                    }
                if (uv.size() < 6) { invalidate(k); continue; }
                cv::Point2d m(0, 0);
                for (const auto& q : uv) m += q;
                m *= 1.0 / static_cast<double>(uv.size());
                double sxx = 0, sxy = 0, syy = 0;
                for (const auto& q : uv) {
                    const double dx = q.x - m.x, dy = q.y - m.y;
                    sxx += dx * dx;
                    sxy += dx * dy;
                    syy += dy * dy;
                }
                const double tr = sxx + syy, det = sxx * syy - sxy * sxy;
                const double lam2 = tr / 2.0 - std::sqrt(std::max(0.0, tr * tr / 4.0 - det));
                cv::Point2d n = std::abs(sxy) > 1e-12 * std::max(1.0, sxx)
                                    ? cv::Point2d(lam2 - syy, sxy)
                                    : (sxx <= syy ? cv::Point2d(0, 1) : cv::Point2d(1, 0));
                const double nl = std::sqrt(n.x * n.x + n.y * n.y);
                if (nl < 1e-12) { invalidate(k); continue; }
                n *= 1.0 / nl;
                const cv::Point2d d(-n.y, n.x);                            // 主方向（法向转 90°）
                std::vector<double> al(uv.size()), pe(uv.size());
                double aMean = 0.0;
                for (size_t i = 0; i < uv.size(); ++i) {
                    const double dx = uv[i].x - m.x, dy = uv[i].y - m.y;
                    al[i] = dx * d.x + dy * d.y;
                    pe[i] = dx * n.x + dy * n.y;
                    aMean += al[i];
                }
                aMean /= static_cast<double>(uv.size());
                double a2 = 0.0;
                for (auto& v : al) {
                    v -= aMean;
                    a2 += v * v;
                }
                const double as = std::max(std::sqrt(a2 / static_cast<double>(al.size())), 1.0);
                cv::Matx33d M = cv::Matx33d::zeros();
                cv::Vec3d rhs(0.0, 0.0, 0.0);
                for (size_t i = 0; i < uv.size(); ++i) {
                    const double t = al[i] / as;
                    const double w[3] = {1.0, t, t * t};
                    for (int r0 = 0; r0 < 3; ++r0) {
                        rhs[r0] += w[r0] * pe[i];
                        for (int c0 = 0; c0 < 3; ++c0) M(r0, c0) += w[r0] * w[c0];
                    }
                }
                const cv::Matx33d Minv = M.inv(cv::DECOMP_LU);
                if (!cv::checkRange(Minv)) { invalidate(k); continue; }
                const cv::Vec3d sol = Minv * rhs;
                double s2 = 0.0;
                for (size_t i = 0; i < uv.size(); ++i) {
                    const double t = al[i] / as;
                    const double res = pe[i] - (sol[0] + sol[1] * t + sol[2] * t * t);
                    const double fp = (sol[1] + 2.0 * sol[2] * t) / as;         // d(perp)/d(along)
                    const double dd = res / std::sqrt(1.0 + fp * fp);            // 垂距
                    s2 += dd * dd;
                }
                const double rms = std::sqrt(s2 / static_cast<double>(uv.size()));
                // 一般式（w = p − m；along = d·w =: x）：
                //   F = n·w − c0 − c1·(x − aMean) − c2·(x − aMean)²
                //     = n·w − c2·x² + (−c1 + 2c2·aMean)·x + (−c0 + c1·aMean − c2·aMean²)
                const double c2 = sol[2] / (as * as), c1 = sol[1] / as, c0 = sol[0];
                double A = -c2 * d.x * d.x, B = -2.0 * c2 * d.x * d.y, Cc = -c2 * d.y * d.y;
                const double linA = -c1 + 2.0 * c2 * aMean;
                double D = n.x + linA * d.x, E = n.y + linA * d.y;
                const double F0 = -c0 + c1 * aMean - c2 * aMean * aMean;
                // 平移到绝对坐标（wx = u − mx, wy = v − my）：
                //   u: D0 − 2A·mx − B·my；v: E0 − B·mx − 2C·my；常项: A·mx² + B·mx·my + C·my² − D0·mx − E0·my + F0
                const double mx = m.x, my = m.y;
                const double D1 = D - 2.0 * A * mx - B * my;
                const double E1 = E - B * mx - 2.0 * Cc * my;
                double Fc = A * mx * mx + B * mx * my + Cc * my * my - D * mx - E * my + F0;
                D = D1;
                E = E1;
                const double nrm = std::sqrt(A * A + B * B + Cc * Cc + D * D + E * E + Fc * Fc);
                if (nrm < 1e-12) continue;
                A /= nrm; B /= nrm; Cc /= nrm; D /= nrm; E /= nrm; Fc /= nrm;
                if (Fc > 0 || (Fc == 0 && D < 0)) { A = -A; B = -B; Cc = -Cc; D = -D; E = -E; Fc = -Fc; }   // 归一化＋符号约定（常项≤0）
                calib::ImplicitCurve& c = r.result.emissionCurves[k];
                c.coeffs[0] = A; c.coeffs[1] = B; c.coeffs[2] = Cc;
                c.coeffs[3] = D; c.coeffs[4] = E; c.coeffs[5] = Fc;
                c.discriminant = 0.0;
                c.pointCount = static_cast<int>(uv.size());
                c.sampsonRms = rms;
                s2All += s2;
                nAll += uv.size();
                if (k < r.result.perLine.size() && r.result.perLine[k].lineIdx == li) r.result.perLine[k].rms = rms;
            }
            if (nAll) r.result.finalSampsonRms = std::sqrt(s2All / static_cast<double>(nAll));
        };
        auto runPjc = [&](const std::vector<std::vector<PosePointSet>>& ls, const cv::Vec3d& s,
                          const std::string& tag) {
            LaserChainConfig cfgS = cfg;
            cfgS.initialT = s;
            auto r = RunProjectorJointCalib(ls, sp, cfgS, op);
            // 诊断导出（env CALIB_DUMP_PJC_CONIC=<jsonl 路径>）：抛物线替换前的 PJC 原始圆锥曲线
            if (const char* dumpPath = std::getenv("CALIB_DUMP_PJC_CONIC")) {
                std::ofstream f(dumpPath, std::ios::app);
                for (size_t k = 0; k < r.result.usedLineIdx.size() && k < r.result.emissionCurves.size(); ++k) {
                    const auto& c = r.result.emissionCurves[k];
                    f << "{\"group\":\"" << g.name << "\",\"tag\":\"" << tag << "\",\"lineIdx\":" << r.result.usedLineIdx[k]
                      << ",\"rms\":" << r.result.finalSampsonRms << ",\"C\":[" << r.result.projectorT[0] << ","
                      << r.result.projectorT[1] << "," << r.result.projectorT[2] << "],\"coeffs\":[";
                    for (int t = 0; t < 6; ++t) f << (t ? "," : "") << c.coeffs[t];
                    f << "],\"disc\":" << c.discriminant << ",\"n\":" << c.pointCount << "}\n";
                }
            }
            refitParabolic(r, ls);
            diag("组 " + g.name + tag + " 起点 (" + ft(s[0], 1) + "," + ft(s[1], 1) + "," + ft(s[2], 1) + ") → 残差 " +
                 ft(r.result.finalSampsonRms, 4) + " 光心 (" + ft(r.result.projectorT[0], 2) + "," +
                 ft(r.result.projectorT[1], 2) + "," + ft(r.result.projectorT[2], 2) + ")");
            if (r.result.rightTermUsed)   // 261129 F8：Phase B 前后右目行偏差＋光心位移
                diag("组 " + g.name + tag + " 右目项 ΔuR " + ft(r.result.urBiasPreRms, 3) + " → " +
                     ft(r.result.urBiasPostRms, 3) + " px，光心位移 " +
                     ft(cv::norm(r.result.projectorT - r.result.phaseAT), 2) + " mm，PhaseB " +
                     std::to_string(r.result.phaseBIters) + " 轮");
            return r;
        };
        // 先粗后精求解：extraStarts 排在最前（如先验/两阶段①光心）
        auto solvePjc = [&](const std::vector<BoundLine>& ls, const std::vector<cv::Vec3d>& extraStarts) {
            std::vector<std::vector<PosePointSet>> vec;
            vec.reserve(ls.size());
            for (const auto& bl : ls) vec.push_back(bl.poses);
            std::vector<size_t> coarseIdx;
            for (size_t k = 0; k < ls.size(); ++k)
                if (ls[k].poseCount >= cfg.pjcMinPoses && ls[k].rmsMm <= 1.5) coarseIdx.push_back(k);
            if (coarseIdx.size() < 3) {
                coarseIdx.clear();
                for (size_t k = 0; k < ls.size(); ++k) coarseIdx.push_back(k);
            }
            std::vector<std::vector<PosePointSet>> coarseSet;
            std::vector<BoundLine> coarseLines;
            for (size_t k : coarseIdx) {
                coarseSet.push_back(vec[k]);
                coarseLines.push_back(ls[k]);
            }
            cv::Vec3d axis(1, 0, 0);
            const cv::Vec3d C0 = planeIntersectionInitial(coarseLines, &axis);
            // 全范围布点（±100mm 每 10mm）：V 组（斜扇）光心沿公共轴是又长又浅的谷，范围砍到 ±30 实测
            // 漏掉真解盆地（残差 0.22 vs 0.09）；粗阶段抽稀点集也会改变起点排序（261129 实测略差），
            // 均不采用。有先验时现役光心排在 extraStarts 首位，正常会话首个起点即收敛。
            std::vector<cv::Vec3d> cands = extraStarts;
            cands.push_back(C0);
            cands.push_back(cfg.initialT);
            for (double t = 10.0; t <= 100.0; t += 10.0) {
                cands.push_back(C0 + axis * t);
                cands.push_back(C0 - axis * t);
            }
            LaserPJCResult best;
            bool have = false;
            int tried = 0;
            const double softGood = 0.25;   // 合理解（降级但可信）：前 3 个起点已得到则不再穷举
            for (const auto& s : cands) {
                auto r = runPjc(coarseSet, s, "·粗");
                ++tried;
                if (!have || (r.result.success && r.result.finalSampsonRms < best.result.finalSampsonRms)) {
                    best = std::move(r);
                    have = true;
                }
                if (best.result.success && best.result.finalSampsonRms <= good) break;
                // 261129：现役/默认起点已得合理解（如 V 组 0.22）时全范围穷举 21 个起点既慢（>2 分钟）
                // 又无益（实测无一更好）——仅当 best 仍差于 softGood 才继续全搜
                if (tried >= 3 && best.result.success && best.result.finalSampsonRms <= softGood) {
                    diag("组 " + g.name + "：粗阶段 " + std::to_string(tried) + " 个起点后已得合理解 " +
                         ft(best.result.finalSampsonRms, 4) + "，跳过穷举");
                    break;
                }
            }
            if (coarseIdx.size() != ls.size() && best.result.success) {
                // ② 精阶段：全部线从粗光心出发（曲线须覆盖全部线）；粗解足够好而精解明显变差＝被可疑线拉偏，
                //    仍取精解（缺线的曲线无法供扫描链使用，由门禁按残差判降级）
                auto fine = runPjc(vec, best.result.projectorT, "·精");
                if (fine.result.success) best = std::move(fine);
            }
            return best;
        };
        // 261129 两阶段：先验线 PJC 得光心 → 剩余段按现役曲线聚类成新线 → 全体 PJC（从①光心起步）
        // 现役光心 → 本链矫正左相机系（X_现役 = toPrior·X_本链 ⇒ X_本链 = toPriorᵀ·X_现役）：
        // 有先验时作为各次求解的首选起点（设备相对现役只有 ~1 mrad 量级变化）
        const cv::Vec3d priorC = prior.ok ? cv::Vec3d(prior.toPrior.t() * prior.C) : cv::Vec3d(0, 0, 0);
        std::vector<cv::Vec3d> starts = prior.ok ? std::vector<cv::Vec3d>{priorC} : std::vector<cv::Vec3d>{};
        // 261130 两阶段②改迹线聚类（曲率感知，见 clusterSegmentsByTrace）：直线先验只能覆盖各线中段，端段成剩余段；
        // 按最近曲线带符号距离聚类会把离两侧邻线等距的新线劈开、且距离随 v 漂移 ±15px——实测 T 组原 8 号线
        //（厂家丢弃的原编号）只剩底部 7 段 987 点（邻线 ~1 万点），其直线斜 2.5°、与邻线在像面内交叉，根因即此
        //（上一轮输出的直线先验只认底部段 → 自我锁死）。
        auto traceCluster = [&](std::vector<TaggedSegment>& restSegs, std::vector<BoundLine>& ls,
                                const cv::Vec3d& Cc, BindReport& rep) {
            const VirtualFrame fr{Cc, pjcFocalFromP1(sp.P1), pjcPrincipalFromP1(sp.P1)};
            const int beforeR = rep.traceRecycled, beforeD = rep.traceDissolved, beforeU = rep.unassigned;
            const size_t restN = restSegs.size();
            auto extra = clusterSegmentsByTrace(restSegs, ls, fr, cfg.bind, cfg.bind.clusterGapPx,
                                                static_cast<int>(ls.size()), &rep);
            ls.erase(std::remove_if(ls.begin(), ls.end(), [](const BoundLine& b) { return b.poseCount < 0; }), ls.end());
            diag("组 " + g.name + "：迹线聚类：剩余段 " + std::to_string(restN) + "，回收 " +
                 std::to_string(rep.traceRecycled - beforeR) + " 段进已有线（同线端段），解散/并入参考线 " +
                 std::to_string(rep.traceDissolved - beforeD) + " 条，新线 " + std::to_string(extra.size()) +
                 " 条，作废 " + std::to_string(rep.unassigned - beforeU) + " 段 → 线 " +
                 std::to_string(ls.size() + extra.size()) + " 条");
            return extra;
        };
        if (!rest.empty() && static_cast<int>(lines.size()) >= cfg.bind.minLinesForFit && prior.ok) {
            auto pre = solvePjc(lines, {priorC});
            if (pre.result.success) {
                auto extra = traceCluster(rest, lines, cv::Vec3d(pre.result.projectorT[0], pre.result.projectorT[1],
                                                                pre.result.projectorT[2]), g.bind);
                lines.insert(lines.end(), std::make_move_iterator(extra.begin()), std::make_move_iterator(extra.end()));
                starts.emplace_back(pre.result.projectorT[0], pre.result.projectorT[1], pre.result.projectorT[2]);
                diag("组 " + g.name + "：两阶段① 先验线 PJC 残差 " + ft(pre.result.finalSampsonRms, 4) +
                     " → 光心 (" + ft(pre.result.projectorT[0], 2) + "," + ft(pre.result.projectorT[1], 2) + "," +
                     ft(pre.result.projectorT[2], 2) + ")");
            }
        }
        g.bind.lines = static_cast<int>(lines.size());
        for (const auto& bl : lines) {
            int n = 0;
            for (const auto& ps : bl.poses) n += static_cast<int>(ps.points3d.size());
            g.posesPerLine.push_back(bl.poseCount);
            g.pointsPerLine.push_back(n);
            g.lineRmsMm.push_back(bl.rmsMm);
            g.linePoseIds.push_back(bl.segPoseIds);
        }
        // 261130 单线模式（C 深孔管＝1 根线）：一个平面定不了光心，PJC 判失败 → 该组无温表，扫描只能用
        // 旧相机参数下的旧表。但生成温表并不需要真实光心：条目＝左相机射线∩激光平面，与光心在平面上
        // 取在哪无关（光心只影响生成时的数值覆盖）。故：该线 3D 点 TLS 拟合平面 → 光心取"参考点在该
        // 平面上的投影"（参考＝相邻 D 管光心；无则 initialT）→ 发射曲线＝平面∩虚拟像面（直线）→
        // 后续取直/温表/CMTT 照常。JSON 里的 projectorT 须注明为"平面上代表点"而非实测光心。
        auto singleLinePjc = [&](const BoundLine& bl, const cv::Vec3d& ref) {
            LaserPJCResult r;
            std::vector<cv::Vec3d> P;
            for (const auto& ps : bl.poses)
                for (const auto& X : ps.points3d) P.emplace_back(X(0), X(1), X(2));
            if (P.size() < 200 || bl.poseCount < 3) {
                r.result.success = false;
                r.result.message = "单线点数/姿态不足（" + std::to_string(P.size()) + " 点/" +
                                   std::to_string(bl.poseCount) + " 姿态，需 ≥200 点 ≥3 姿态）";
                return r;
            }
            cv::Vec3d c(0, 0, 0);
            for (const auto& p : P) c += p;
            c *= 1.0 / static_cast<double>(P.size());
            cv::Matx33d M = cv::Matx33d::zeros();
            for (const auto& p : P) {
                const cv::Vec3d d = p - c;
                M += cv::Matx33d(d[0] * d[0], d[0] * d[1], d[0] * d[2],
                                 d[1] * d[0], d[1] * d[1], d[1] * d[2],
                                 d[2] * d[0], d[2] * d[1], d[2] * d[2]);
            }
            cv::Vec3d ev;
            cv::Matx33d evec;
            cv::eigen(cv::Mat(M), ev, evec);
            cv::Vec3d n(evec(2, 0), evec(2, 1), evec(2, 2));
            if (n[2] < 0) n = -n;                                    // 法向朝相机
            double s2 = 0;
            std::vector<double> off;
            for (const auto& p : P) { const double v = n.dot(p - c); s2 += v * v; off.push_back(std::abs(v)); }
            const double planeRms = std::sqrt(s2 / static_cast<double>(P.size()));
            if (planeRms > 1.0) {
                r.result.success = false;
                r.result.message = "单线平面残差过大（" + ft(planeRms, 3) + " mm > 1.0）——线不成面";
                return r;
            }
            std::sort(off.begin(), off.end());
            // 光心＝参考点在平面上的投影
            const cv::Vec3d C = ref - n * n.dot(ref - c);
            // 曲线＝平面 ∩ 虚拟像面：n·(u−cx, v−cy, f) = 0（虚拟相机与矫正左相机同向、R≡I）
            const double f = pjcFocalFromP1(sp.P1);
            const cv::Point2d pp = pjcPrincipalFromP1(sp.P1);
            // 261130 修正：单线模式绕过 PJC 包装层，diag（fx/fy/主点/基线/各向异性）须在此填——否则 JSON 的
            // pjc.f=0、principalPoint=(0,0)（温表用 virtualK 不受影响，但先验加载读 pjc.f → C 先验永远 0 匹配）
            r.diag.fx = pjcFocalFromP1(sp.P1, &r.diag.fy);
            r.diag.principal = pp;
            r.diag.baselineMm = baselineMmFromP(sp.P1, sp.P2);
            r.diag.anisotropyRatio = std::abs(r.diag.fx - r.diag.fy) / std::abs(r.diag.fx);
            r.diag.anisotropyWarning = r.diag.anisotropyRatio >= 5e-4;
            double D = n[0], E = n[1], F0 = -(n[0] * pp.x + n[1] * pp.y + n[2] * f);
            const double nrm = std::sqrt(D * D + E * E + F0 * F0);
            D /= nrm; E /= nrm; F0 /= nrm;
            if (F0 > 0 || (F0 == 0 && D < 0)) { D = -D; E = -E; F0 = -F0; }   // 归一化＋符号约定（常项≤0）
            double s2p = 0;
            std::vector<double> px;
            for (const auto& p : P) {
                const cv::Vec3d rr = p - C;
                if (std::abs(rr[2]) < 1e-9) continue;
                const double u = f * rr[0] / rr[2] + pp.x, v = f * rr[1] / rr[2] + pp.y;
                const double dv = D * u + E * v + F0;                     // (D,E) 单位 → 即点到直线距离
                s2p += dv * dv; px.push_back(std::abs(dv));
            }
            // 残差统计＋结果装配：曲线＝该平面∩虚拟像面的直线（A=B=C=0，归一化常项≤0），Sampson rms＝点到直线
            // 垂距 rms（(D,E) 已单位化）；usedLineIdx={0}、lineCount=1 与单线输入对应；逐线诊断只填一条
            const double rms = std::sqrt(s2p / static_cast<double>(P.size()));
            std::sort(px.begin(), px.end());
            const double p95 = px.empty() ? rms : px[static_cast<size_t>(px.size() * 95 / 100)];
            calib::ImplicitCurve cv_;
            cv_.coeffs[0] = 0; cv_.coeffs[1] = 0; cv_.coeffs[2] = 0;
            cv_.coeffs[3] = D; cv_.coeffs[4] = E; cv_.coeffs[5] = F0;
            cv_.discriminant = 0;
            cv_.pointCount = static_cast<int>(P.size());
            cv_.sampsonRms = rms;
            r.result.success = true;
            r.result.qualityFlag = calib::QualityFlag::Normal;
            r.result.projectorT = C;
            r.result.emissionCurves.assign(1, cv_);
            r.result.usedLineIdx.assign(1, 0);
            r.result.initialSampsonRms = rms;
            r.result.finalSampsonRms = rms;
            r.result.improvementRatio = 1.0;
            r.result.lineCount = 1;
            r.result.poseCount = bl.poseCount;
            r.result.totalPointCount = static_cast<int>(P.size());
            calib::MultiLineResult::LineDiag ld;
            ld.lineIdx = 0; ld.rms = rms; ld.p95 = p95;
            ld.outlierRatio = 0.0; ld.pointCount = static_cast<int>(P.size()); ld.meanPoseWeight = 1.0;
            r.result.perLine.assign(1, ld);
            r.result.message = "单线模式：TLS 平面 rms " + ft(planeRms, 3) + " mm（" + std::to_string(P.size()) +
                               " 点/" + std::to_string(bl.poseCount) + " 姿态），projectorT＝平面上代表点（参考 D 管光心的投影，非实测光心）";
            return r;
        };
        LaserPJCResult best;
        if (lines.size() == 1) {
            cv::Vec3d ref = cfg.initialT;
            for (const auto& pg : result.groups)
                if (pg.name == "D" && pg.pjc.result.success) ref = pg.pjc.result.projectorT;
            stage("激光组 " + g.name + "：单线模式（TLS 平面＋平面上取光心）");
            best = singleLinePjc(lines[0], ref);
            if (!best.result.success) {
                g.success = false;
                g.message = "组 " + g.name + " " + best.result.message;
                diag(g.message);
                result.groups.push_back(std::move(g));
                continue;
            }
            diag("组 " + g.name + "：" + best.result.message + "；光心代表点 (" + ft(best.result.projectorT[0], 2) +
                 "," + ft(best.result.projectorT[1], 2) + "," + ft(best.result.projectorT[2], 2) + ")，Sampson " +
                 ft(best.result.finalSampsonRms, 4) + " px");
        } else {
        if (static_cast<int>(lines.size()) < cfg.bind.minLinesForFit) {
            g.success = false;
            g.message = "组 " + g.name + " 物理线不足（" + std::to_string(lines.size()) + " 条，需 ≥" +
                        std::to_string(cfg.bind.minLinesForFit) + "）——线段 " +
                        std::to_string(g.segments) + " 条未能绑成足够的物理面，本组无标定产出";
            diag(g.message);
            result.groups.push_back(std::move(g));
            continue;
        }
        stage("激光组 " + g.name + "：" + std::to_string(lines.size()) + " 条线，联合拟合（光心＋发射曲线）");
        best = solvePjc(lines, starts);
        }
        // 当前解 → 自先验模型（光心＋各线拟合曲线；未入解的线＝远离像面的哑曲线）
        auto selfModel = [&](const LaserPJCResult& r) {
            PriorModel self;
            self.ok = true;
            self.C = cv::Vec3d(r.result.projectorT[0], r.result.projectorT[1], r.result.projectorT[2]);
            self.f = pjcFocalFromP1(sp.P1);
            self.pp = pjcPrincipalFromP1(sp.P1);
            self.curves.assign(lines.size(), std::array<double, 6>{0, 0, 0, 0, 0, 1e6});
            for (size_t k = 0; k < r.result.usedLineIdx.size() && k < r.result.emissionCurves.size(); ++k) {
                const int li = r.result.usedLineIdx[k];
                if (li < 0 || li >= static_cast<int>(lines.size())) continue;
                auto& cf = self.curves[static_cast<size_t>(li)];
                for (int t = 0; t < 6; ++t) cf[static_cast<size_t>(t)] = r.result.emissionCurves[k].coeffs[t];
            }
            return self;
        };
        // 261129 自先验精化：以当前解的曲线为参照重新归属全部段（纠正首解里的错归属/假线），再解；取残差更小者。
        // 对无现役档的组（D/C）尤其重要；有先验的组通常为空操作。最多 2 轮。
        for (int pass = 0; pass < 2 && best.result.success && best.result.lineCount >= 2; ++pass) {
            PriorModel self = selfModel(best);
            BindReport rep2;
            std::vector<TaggedSegment> rest2;
            auto lines2 = bindSegmentsWithPrior(a.segs, cfg.bind, self, cfg.priorTolPx, cfg.priorAmbigPx, &rep2, &rest2);
            if (!rest2.empty()) {
                auto extra = traceCluster(rest2, lines2, self.C, rep2);
                lines2.insert(lines2.end(), std::make_move_iterator(extra.begin()), std::make_move_iterator(extra.end()));
            }
            if (static_cast<int>(lines2.size()) < cfg.bind.minLinesForFit) break;   // 线太少（全是哑线）不重解
            // 重解并以残差裁决：须成功且残差比原解低 ≥3% 才采用（防重归属把线集改坏）；否则保留原解并停止
            auto best2 = solvePjc(lines2, {self.C});
            const bool better = best2.result.success &&
                                best2.result.finalSampsonRms < best.result.finalSampsonRms * 0.97;   // 须改善 ≥3%
            diag("组 " + g.name + "：自先验精化 第 " + std::to_string(pass + 1) + " 轮：归属 " +
                 std::to_string(rep2.priorAssigned) + "/" + std::to_string(a.segs.size()) + " 段 → 线 " +
                 std::to_string(lines2.size()) + " 条，残差 " + ft(best2.result.finalSampsonRms, 4) + "（原 " +
                 ft(best.result.finalSampsonRms, 4) + "）" + (better ? " 采用" : " 保留原解"));
            if (!better) break;
            // 采用：线集/解/绑定账目整体替换，逐线统计按新线集重建（下同）
            lines = std::move(lines2);
            best = std::move(best2);
            g.bind.priorAssigned = rep2.priorAssigned;
            g.bind.priorLines = rep2.priorLines;
            g.bind.newLines = rep2.newLines;
            g.bind.unassigned = rep2.unassigned;
            // 逐线统计（姿态数/点数/平面 rms/各段姿态号）与线集同序重建
            g.posesPerLine.clear(); g.pointsPerLine.clear(); g.lineRmsMm.clear(); g.linePoseIds.clear();
            for (const auto& bl : lines) {
                int n = 0;
                for (const auto& ps : bl.poses) n += static_cast<int>(ps.points3d.size());
                g.posesPerLine.push_back(bl.poseCount);
                g.pointsPerLine.push_back(n);
                g.lineRmsMm.push_back(bl.rmsMm);
                g.linePoseIds.push_back(bl.segPoseIds);
            }
            g.bind.lines = static_cast<int>(lines.size());
        }
        // 261129 离群站剔除：按站统计残差（各段到本线拟合曲线的 |Sampson| 中位 → 站内取中位），明显偏离的站
        // 从全部线剔除后重解（最多 2 轮，须残差改善）。实测采集期间激光热漂移会让后期站的残差翻几倍
        // （0.05 → 0.25 px），拖高整组残差；被剔站记入 rejectedPoses 供弹窗/报告提示。
        for (int round = 0; round < 2 && best.result.success && best.result.lineCount >= 2; ++round) {
            const PriorModel self = selfModel(best);
            const auto res = segmentResiduals(a.segs, self);
            std::map<int, std::vector<double>> byPose;
            std::vector<double> all;
            for (size_t i = 0; i < a.segs.size(); ++i) {
                if (res[i] > 1e299) continue;
                if (std::find(g.rejectedPoses.begin(), g.rejectedPoses.end(), a.segs[i].poseId) != g.rejectedPoses.end())
                    continue;                       // 已剔的站不再参与后续轮次
                byPose[a.segs[i].poseId].push_back(res[i]);
                all.push_back(res[i]);
            }
            if (all.empty() || byPose.size() < 6) break;   // 剩余站太少不再剔
            auto medianOf = [](std::vector<double> v) {
                std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2), v.end());
                return v[v.size() / 2];
            };
            const double medAll = medianOf(all);
            const double thr = std::max(cfg.bind.rejectPoseFactor * medAll, cfg.bind.rejectPoseFloorPx);
            std::vector<int> bad;
            std::string detail;
            for (const auto& kv : byPose) {
                const double m = medianOf(kv.second);
                if (m > thr) {
                    bad.push_back(kv.first);
                    detail += " 站" + std::to_string(kv.first) + "(" + ft(m, 3) + "px)";
                }
            }
            if (bad.empty()) break;
            for (auto& bl : lines) {
                std::vector<PosePointSet> keepP;
                std::vector<int> keepId;
                std::set<int> ps;
                for (size_t k = 0; k < bl.poses.size(); ++k) {
                    if (std::find(bad.begin(), bad.end(), bl.segPoseIds[k]) != bad.end()) continue;
                    ps.insert(bl.segPoseIds[k]);
                    keepP.push_back(std::move(bl.poses[k]));
                    keepId.push_back(bl.segPoseIds[k]);
                }
                bl.poses = std::move(keepP);
                bl.segPoseIds = std::move(keepId);
                bl.poseCount = static_cast<int>(ps.size());
            }
            auto best2 = solvePjc(lines, {self.C});
            const bool better = best2.result.success && best2.result.finalSampsonRms < best.result.finalSampsonRms;
            diag("组 " + g.name + "：离群站剔除 第 " + std::to_string(round + 1) + " 轮：全体中位 " + ft(medAll, 3) +
                 " 阈 " + ft(thr, 3) + " → 剔" + detail + "；残差 " + ft(best2.result.finalSampsonRms, 4) +
                 "（原 " + ft(best.result.finalSampsonRms, 4) + "）" + (better ? " 采用" : " 保留原解"));
            if (!better) break;
            best = std::move(best2);
            g.rejectedPoses.insert(g.rejectedPoses.end(), bad.begin(), bad.end());
            g.posesPerLine.clear(); g.pointsPerLine.clear(); g.lineRmsMm.clear(); g.linePoseIds.clear();
            for (const auto& bl : lines) {
                int n = 0;
                for (const auto& ps2 : bl.poses) n += static_cast<int>(ps2.points3d.size());
                g.posesPerLine.push_back(bl.poseCount);
                g.pointsPerLine.push_back(n);
                g.lineRmsMm.push_back(bl.rmsMm);
                g.linePoseIds.push_back(bl.segPoseIds);
            }
        }
        // 261129 预期线数约束（cfg.expectedLines，D=7）：无先验走 RANSAC 的组会混入杂线——实测 D 组 12 线：
        // 7 强线（4.5k~10k 点）、同线被切成两段（相距 0.7px）、离强线 ~7px 的弱杂线（点数仅强线 8%）、
        // 最左一对倾斜杂线。处理：以当前解光心把各线点投到虚拟像面做 TLS 直线；按点数降序，离更强线
        //（距离中位 ≤ lineMergeTolPx）者并入，否则自成一线；保留最强 N 条，其余线离保留线 ≤ 阈才并入、
        // 否则丢弃（杂线不并入以免带偏）。有改动才重解（须成功）。
        {
            const auto itExp = cfg.expectedLines.find(g.name);
            const int want = itExp == cfg.expectedLines.end() ? 0 : itExp->second;
            if (want > 0 && best.result.success && static_cast<int>(lines.size()) > want) {
                const cv::Vec3d C(best.result.projectorT[0], best.result.projectorT[1], best.result.projectorT[2]);
                const double f = pjcFocalFromP1(sp.P1);
                const cv::Point2d pp = pjcPrincipalFromP1(sp.P1);
                const auto proj = [&](double x, double y, double z, cv::Point2d& uv) {
                    const cv::Vec3d r = cv::Vec3d(x, y, z) - C;
                    if (std::abs(r[2]) < 1e-9) return false;
                    uv = cv::Point2d(f * r[0] / r[2] + pp.x, f * r[1] / r[2] + pp.y);
                    return true;
                };
                struct LineImg { size_t n = 0; cv::Point2d c, nrm; bool ok = false; };
                std::vector<LineImg> img(lines.size());
                for (size_t k = 0; k < lines.size(); ++k) {
                    std::vector<cv::Point2d> uv;
                    for (const auto& ps : lines[k].poses)
                        for (const auto& X : ps.points3d) { cv::Point2d p; if (proj(X(0), X(1), X(2), p)) uv.push_back(p); }
                    img[k].n = uv.size();
                    if (uv.size() < 6) continue;
                    cv::Point2d mean(0, 0);
                    for (const auto& p : uv) mean += p;
                    mean *= 1.0 / static_cast<double>(uv.size());
                    double sxx = 0, sxy = 0, syy = 0;
                    for (const auto& p : uv) {
                        const double dx = p.x - mean.x, dy = p.y - mean.y;
                        sxx += dx * dx; sxy += dx * dy; syy += dy * dy;
                    }
                    const double tr = sxx + syy, det = sxx * syy - sxy * sxy;
                    const double lam2 = tr / 2.0 - std::sqrt(std::max(0.0, tr * tr / 4.0 - det));
                    cv::Point2d n = std::abs(sxy) > 1e-12 * std::max(1.0, sxx)
                                       ? cv::Point2d(lam2 - syy, sxy)
                                       : (sxx <= syy ? cv::Point2d(0, 1) : cv::Point2d(1, 0));
                    const double nl = std::sqrt(n.x * n.x + n.y * n.y);
                    if (nl < 1e-12) continue;
                    img[k].c = mean;
                    img[k].nrm = n * (1.0 / nl);
                    img[k].ok = true;
                }
                // 线 j 的点到线 i 直线距离的中位（px）
                const auto medDist = [&](int j, int i) {
                    std::vector<double> d;
                    for (const auto& ps : lines[j].poses)
                        for (const auto& X : ps.points3d) {
                            cv::Point2d p;
                            if (!proj(X(0), X(1), X(2), p)) continue;
                            d.push_back(std::abs(img[i].nrm.x * (p.x - img[i].c.x) + img[i].nrm.y * (p.y - img[i].c.y)));
                        }
                    if (d.empty()) return 1e300;
                    std::nth_element(d.begin(), d.begin() + static_cast<std::ptrdiff_t>(d.size() / 2), d.end());
                    return d[d.size() / 2];
                };
                // 261130 质量门：平面残差离群的光面（rmsMm > max(1.5, 2×中位)）先剔除——RANSAC 随 GPU 浮点抖动
                // 偶发混入的假线点数可能多于真线（实测 D：9 线中假线平面 rms 3.1mm、点数多，真第 7 线被按
                // 强度丢掉）。剔后不足 N 条则不剔。
                std::vector<char> bad(lines.size(), 0);
                int badDropped = 0;
                {
                    std::vector<double> rr;
                    for (const auto& bl : lines)
                        if (bl.rmsMm > 0) rr.push_back(bl.rmsMm);
                    if (!rr.empty()) {
                        std::nth_element(rr.begin(), rr.begin() + static_cast<std::ptrdiff_t>(rr.size() / 2), rr.end());
                        const double thr = std::max(1.5, 2.0 * rr[rr.size() / 2]);
                        for (size_t k = 0; k < lines.size(); ++k)
                            if (lines[k].rmsMm > thr) { bad[k] = 1; ++badDropped; }
                        if (static_cast<int>(lines.size()) - badDropped < want) {
                            std::fill(bad.begin(), bad.end(), 0);
                            badDropped = 0;
                        }
                    }
                }
                std::vector<int> order;
                for (size_t k = 0; k < lines.size(); ++k)
                    if (!bad[k]) order.push_back(static_cast<int>(k));
                std::sort(order.begin(), order.end(), [&](int a, int b) { return img[a].n > img[b].n; });
                std::vector<int> standalone;                       // 自成一线（按点数降序）
                for (int k : order) {
                    int hit = -1;
                    double bd = 1e300;
                    for (int t : standalone) {
                        const double d = medDist(k, t);
                        if (d < bd) { bd = d; hit = t; }
                    }
                    if (!(hit >= 0 && bd <= cfg.lineMergeTolPx)) standalone.push_back(k);
                }
                std::vector<int> keep(standalone.begin(),
                                      standalone.begin() + static_cast<std::ptrdiff_t>(
                                          std::min<size_t>(standalone.size(), static_cast<size_t>(want))));
                std::vector<int> target(lines.size(), -1);          // -1＝丢；≥0＝并入 keep 中的线下标
                std::vector<bool> isKeep(lines.size(), false);
                for (int k : keep) { target[k] = k; isKeep[k] = true; }
                int dropped = 0;
                std::string detail;
                for (int k : order) {
                    if (isKeep[k]) continue;
                    int hit = -1;
                    double bd = 1e300;
                    for (int t : keep) {
                        const double d = medDist(k, t);
                        if (d < bd) { bd = d; hit = t; }
                    }
                    if (hit >= 0 && bd <= cfg.lineMergeTolPx) {
                        target[k] = hit;
                        detail += " 并#" + std::to_string(k + 1) + "→#" + std::to_string(hit + 1);
                    } else {
                        ++dropped;
                        detail += " 丢#" + std::to_string(k + 1) + "(" + std::to_string(img[k].n) + "pt)";
                    }
                }
                std::vector<BoundLine> out;
                for (int k : keep) {
                    BoundLine bl = std::move(lines[k]);
                    for (size_t j = 0; j < lines.size(); ++j) {
                        if (target[j] != k) continue;
                        for (auto& ps : lines[j].poses) bl.poses.push_back(std::move(ps));
                        bl.segPoseIds.insert(bl.segPoseIds.end(), lines[j].segPoseIds.begin(), lines[j].segPoseIds.end());
                    }
                    // 合并后重算平面（法向/中心/rmsMm：solvePjc 粗阶段与初值用到）＋姿态数
                    cv::Vec3d mean(0, 0, 0);
                    size_t n = 0;
                    for (const auto& ps : bl.poses)
                        for (const auto& X : ps.points3d) { mean += cv::Vec3d(X(0), X(1), X(2)); ++n; }
                    if (n >= 3) {
                        mean *= 1.0 / static_cast<double>(n);
                        cv::Matx33d M = cv::Matx33d::zeros();
                        for (const auto& ps : bl.poses)
                            for (const auto& X : ps.points3d) {
                                const cv::Vec3d d = cv::Vec3d(X(0), X(1), X(2)) - mean;
                                M += cv::Matx33d(d[0] * d[0], d[0] * d[1], d[0] * d[2],
                                                 d[1] * d[0], d[1] * d[1], d[1] * d[2],
                                                 d[2] * d[0], d[2] * d[1], d[2] * d[2]);
                            }
                        cv::Vec3d ev;
                        cv::Matx33d evec;
                        cv::eigen(cv::Mat(M), ev, evec);
                        bl.normal = cv::Vec3d(evec(2, 0), evec(2, 1), evec(2, 2));
                        bl.center = mean;
                        double s2 = 0;
                        for (const auto& ps : bl.poses)
                            for (const auto& X : ps.points3d)
                                s2 += std::pow(bl.normal.dot(cv::Vec3d(X(0), X(1), X(2)) - mean), 2);
                        bl.rmsMm = std::sqrt(s2 / static_cast<double>(n));
                    }
                    std::set<int> ps;
                    for (int id : bl.segPoseIds) ps.insert(id);
                    bl.poseCount = static_cast<int>(ps.size());
                    out.push_back(std::move(bl));
                }
                // 重解：从原光心对全部保留线跑一次精解（同 solvePjc 精阶段路径）。不走 solvePjc 的粗阶段/
                // 多起点——D 这类近平行线组的光心估计在粗阶段子集上很脆弱（实测从原光心出发发散到 46px，
                // 最终选到 1.0px 的错误极小）。解须成功且残差 ≤ max(原残差×1.5, 0.3px)，否则保留原解。
                std::vector<std::vector<PosePointSet>> vecOut;
                vecOut.reserve(out.size());
                for (const auto& bl : out) vecOut.push_back(bl.poses);
                auto best2 = runPjc(vecOut, C, "·预期线数");
                const double rmsOld = best.result.finalSampsonRms;
                const bool ok2 = best2.result.success && best2.result.lineCount == static_cast<int>(out.size()) &&
                                 best2.result.finalSampsonRms <= std::max(rmsOld * 1.5, 0.3);
                const double shiftMm = cv::norm(best2.result.projectorT - C);
                const bool adopt = ok2 && shiftMm < 3.0;           // 光心只在浅谷内微调才算可信
                if (adopt) best = std::move(best2);
                // 不采用时保留原光心（被丢的是 ~2% 权重的弱线，对光心影响可忽略），线集仍换成约束后的：
                // 保留线的直线在取直时各自重拟合（曲线数组按线集重建）。预期线数是硬约束，不因 LM 在
                // 近平行线组上脆弱（公共轴一维浅谷）而放弃。
                lines = std::move(out);
                g.posesPerLine.clear(); g.pointsPerLine.clear(); g.lineRmsMm.clear(); g.linePoseIds.clear();
                for (const auto& bl : lines) {
                    int np = 0;
                    for (const auto& ps2 : bl.poses) np += static_cast<int>(ps2.points3d.size());
                    g.posesPerLine.push_back(bl.poseCount);
                    g.pointsPerLine.push_back(np);
                    g.lineRmsMm.push_back(bl.rmsMm);
                    g.linePoseIds.push_back(bl.segPoseIds);
                }
                g.bind.lines = static_cast<int>(lines.size());
                diag("组 " + g.name + "：预期线数 " + std::to_string(want) + "：丢 " + std::to_string(dropped + badDropped) +
                     " 条（含质量门 " + std::to_string(badDropped) + "）" + detail + "；线 " + std::to_string(lines.size()) + " 条" +
                     (adopt ? "，重解采用，残差 " + ft(best.result.finalSampsonRms, 4)
                            : "，重解不可信（残差 " + ft(best2.result.finalSampsonRms, 4) + "，光心位移 " +
                                  ft(shiftMm, 2) + "mm），保留原光心、仅去杂线") +
                     "（原 " + ft(rmsOld, 4) + "）");
            }
        }
        // 261130 曲线↔线集对齐：预期线数约束未采用重解时 best 仍是旧线集的解（usedLineIdx 指旧线下标），而
        // lines 已是新线集——旧流程靠取直按 vec 重建曲线兜底，取直关闭后须在此显式对齐：以当前光心为当前
        // 线集重建抛物线曲线（usedLineIdx＝恒等），保证 emissionCurves[k] ↔ 线 k ↔ lid k+1。
        if (best.result.success && !lines.empty()) {
            std::vector<std::vector<PosePointSet>> cur;
            cur.reserve(lines.size());
            for (const auto& bl : lines) cur.push_back(bl.poses);
            // 261130 光心弱轴钉定：光心沿扇形公共轴是拟合残差的一维浅谷（V 实测 z 偏 ±2mm 残差 0.151→0.16），PJC
            // 每次落在谷内不同点（_c1 (30.03,−5.79,6.58) vs _p4 (28.57,−4.36,6.86)；D 的 y 在 4~55mm 间随机），
            // 光面是曲面，从不同光心拟出的锥面在观测区外形状不同 → 温表随之变（D 实测 y/z 漂移 → 同键 uR 差
            // p95 35px；T/V 弱轴影响小（p95 2~3px）但 JSON 光心不可复现）。弱轴方向本数据不可观测，设备相对
            // 先验只会有小变化 → 以先验光心（无先验用 cfg.initialT）为起点做局部精化（强方向仍由数据定，弱方向
            // 留在参考处），残差不高于 PJC 解的 105% 才采用（设备几何相对先验有变则不采用）。
            if (centerSnap && lines.size() >= 2) {           // 单线组的光心是平面上代表点（任意点表相同），不钉
                const cv::Vec3d solved = best.result.projectorT;
                const cv::Vec3d ref = prior.ok ? priorC : cfg.initialT;
                auto rmsAt = [&](const cv::Vec3d& c) {                // 光心 c 下当前线集的抛物线全体残差
                    LaserPJCResult t;
                    t.result.success = true;
                    t.result.projectorT = c;
                    t.result.usedLineIdx.resize(cur.size());
                    t.result.emissionCurves.assign(cur.size(), calib::ImplicitCurve{});
                    for (size_t k = 0; k < cur.size(); ++k) t.result.usedLineIdx[k] = static_cast<int>(k);
                    refitParabolic(t, cur);
                    return t.result.finalSampsonRms;
                };
                const double rSolved = rmsAt(solved);
                cv::Vec3d c = ref;
                double rc = rmsAt(c);
                for (double step = 0.5; step >= 0.02; step *= 0.5) {   // 局部精化：强方向由数据定，弱方向留在先验处
                    bool improved = true;
                    while (improved) {
                        improved = false;
                        for (int ax = 0; ax < 3; ++ax)
                            for (int sg = -1; sg <= 1; sg += 2) {
                                cv::Vec3d t = c;
                                t[ax] += sg * step;
                                const double rt = rmsAt(t);
                                if (rt < rc - 1e-7) { c = t; rc = rt; improved = true; }
                            }
                    }
                }
                if (rc <= rSolved * 1.05 + 0.005) {
                    best.result.projectorT = c;                        // 曲线由下方重建
                    diag("组 " + g.name + "：光心钉定到参考谷底 " + ft(c[0], 2) + "," + ft(c[1], 2) + "," + ft(c[2], 2) +
                         "（起点 " + (prior.ok ? "先验" : "initialT") + " " + ft(ref[0], 1) + "," + ft(ref[1], 1) + "," +
                         ft(ref[2], 1) + "；PJC 解 " + ft(solved[0], 2) + "," + ft(solved[1], 2) + "," + ft(solved[2], 2) +
                         "，位移 " + ft(cv::norm(c - solved), 2) + "mm；残差 " + ft(rc, 4) + " vs " + ft(rSolved, 4) + "）");
                } else {
                    diag("组 " + g.name + "：光心钉定不采用（参考谷底残差 " + ft(rc, 4) + " > PJC 解 " + ft(rSolved, 4) +
                         "×1.05——设备几何相对先验有变）");
                }
            }
            best.result.usedLineIdx.resize(lines.size());
            best.result.emissionCurves.assign(lines.size(), calib::ImplicitCurve{});
            for (size_t k = 0; k < lines.size(); ++k) best.result.usedLineIdx[k] = static_cast<int>(k);
            best.result.perLine.clear();
            const double rmsBefore = best.result.finalSampsonRms;
            refitParabolic(best, cur);
            best.result.lineCount = static_cast<int>(lines.size());
            if (std::abs(rmsBefore - best.result.finalSampsonRms) > 1e-6)
                diag("组 " + g.name + "：按最终线集重建曲线 " + std::to_string(lines.size()) + " 条，残差 " +
                     ft(best.result.finalSampsonRms, 4) + "（原 " + ft(rmsBefore, 4) + "）");
        }
        // 261130 空间重编号：线号须"同行内随 x 单调"——扫描链 P5 位置定序重选依赖该不变量（输方偏右 →
        // contested+1，偏左 → contested−1；P5 conflict 亦 rightSeg←lid+1）。有先验的组线序继承先验文件，而
        // 先验文件可能不是空间序（厂家 T 仅留 19 条并重编，丢掉的原 8/9/10/17/18/25 作为新线追加在 20~25，
        // 空间上插在 7/8、13/14 之间）；RANSAC 组（D）按点数降序。统一按几何重排：取各光面 TLS 平面与
        // "左图中心行（y=0）、深度 z0" 的交点 x（＝扫描链口径的直接实现；T/V 近平行线与虚拟像面横截序
        // 一致，实测 V 恒等），升序即线号升序（#1 最左/最外侧，与厂家 T/V 编号约定一致）。不用虚拟像面
        // 横截线：D 组光面在虚拟像面汇聚于光心像素，扇心处各线截距差为噪声级（261130 实测两轮编号不一致）。
        // 只置换线集、逐线统计与曲线数组，不改任何解（光心/曲线与线序无关）。无曲线/无平面的线剔除，
        // 保证 emissionCurves[k] ↔ 线 k ↔ lid k+1。
        if (best.result.success && lines.size() >= 2) {
            const double z0 = 300.0;                                   // mm，工作段中段
            // 旧线号 → 曲线下标；无有效曲线的线不进输出
            std::vector<int> oldToCurve(lines.size(), -1);
            for (size_t k = 0; k < best.result.usedLineIdx.size() && k < best.result.emissionCurves.size(); ++k) {
                const int li = best.result.usedLineIdx[k];
                if (li >= 0 && li < static_cast<int>(oldToCurve.size()) &&
                    best.result.emissionCurves[k].pointCount > 0)
                    oldToCurve[static_cast<size_t>(li)] = static_cast<int>(k);
            }
            std::vector<std::pair<double, int>> keyed;                // (x@中心行/z0, 旧线号)
            for (size_t k = 0; k < lines.size(); ++k) {
                const BoundLine& bl = lines[k];
                if (oldToCurve[k] < 0) continue;
                const cv::Vec3d& n = bl.normal;
                if (std::abs(n[0]) < 1e-9) continue;                  // 平面无效或与中心行平行
                // n·(X − c) = 0，X = (x, 0, z0)
                const double x = bl.center[0] + (n[1] * bl.center[1] - n[2] * (z0 - bl.center[2])) / n[0];
                if (!std::isfinite(x)) continue;
                keyed.emplace_back(x, static_cast<int>(k));
            }
            if (keyed.size() >= 2) {
                std::stable_sort(keyed.begin(), keyed.end());              // 按 x 升序（同 x 保持原序）
                std::vector<int> order;
                for (const auto& kv : keyed) order.push_back(kv.second);    // order[j]＝新线 j 的旧线号
                // 恒等判定：线数未减、顺序未变、usedLineIdx 也是恒等 → 什么都不动
                bool identity = order.size() == lines.size() && best.result.usedLineIdx.size() == order.size();
                for (size_t k = 0; identity && k < order.size(); ++k)
                    identity = order[k] == static_cast<int>(k) && best.result.usedLineIdx[k] == static_cast<int>(k);
                if (!identity) {
                    // 按新序重排：线集、逐线统计、曲线（usedLineIdx 置恒等）；逐线诊断按旧线号跟随、lineIdx 改新号
                    std::vector<BoundLine> nl2;
                    std::vector<int> posesPerLine, pointsPerLine;
                    std::vector<double> lineRmsMm;
                    std::vector<std::vector<int>> linePoseIds;
                    std::vector<calib::ImplicitCurve> curves;
                    std::vector<int> usedIdx;
                    nl2.reserve(order.size());
                    for (size_t j = 0; j < order.size(); ++j) {
                        const size_t k = static_cast<size_t>(order[j]);
                        nl2.push_back(std::move(lines[k]));
                        posesPerLine.push_back(k < g.posesPerLine.size() ? g.posesPerLine[k] : 0);
                        pointsPerLine.push_back(k < g.pointsPerLine.size() ? g.pointsPerLine[k] : 0);
                        lineRmsMm.push_back(k < g.lineRmsMm.size() ? g.lineRmsMm[k] : 0.0);
                        linePoseIds.push_back(k < g.linePoseIds.size() ? g.linePoseIds[k] : std::vector<int>{});
                        curves.push_back(best.result.emissionCurves[static_cast<size_t>(oldToCurve[k])]);
                        usedIdx.push_back(static_cast<int>(j));
                    }
                    std::vector<calib::MultiLineResult::LineDiag> perLine;
                    for (size_t j = 0; j < order.size(); ++j) {
                        const size_t k = static_cast<size_t>(order[j]);
                        if (k < best.result.perLine.size() && best.result.perLine[k].lineIdx == static_cast<int>(k)) {
                            auto ld = best.result.perLine[k];
                            ld.lineIdx = static_cast<int>(j);
                            perLine.push_back(ld);
                        }
                    }
                    const size_t before = lines.size();
                    lines = std::move(nl2);
                    g.posesPerLine = std::move(posesPerLine);
                    g.pointsPerLine = std::move(pointsPerLine);
                    g.lineRmsMm = std::move(lineRmsMm);
                    g.linePoseIds = std::move(linePoseIds);
                    best.result.emissionCurves = std::move(curves);
                    best.result.usedLineIdx = std::move(usedIdx);
                    best.result.perLine = std::move(perLine);
                    best.result.lineCount = static_cast<int>(lines.size());
                    std::string map;
                    for (size_t j = 0; j < order.size(); ++j)
                        map += " " + std::to_string(j + 1) + "←" + std::to_string(order[j] + 1) + "(" + ft(keyed[j].first, 1) + ")";
                    diag("组 " + g.name + "：空间重编号（左图中心行 z=" + ft(z0, 0) + "mm 处 x 升序，#1 最外侧；括号＝x mm）：" + map +
                         (lines.size() < before ? "；无曲线/平面剔除 " + std::to_string(before - lines.size()) + " 条" : ""));
                } else {
                    diag("组 " + g.name + "：空间序已满足（恒等），不重编号");
                }
            }
        }
        std::vector<std::vector<PosePointSet>> vec;
        vec.reserve(lines.size());
        for (auto& bl : lines) vec.push_back(std::move(bl.poses));
        g.pjc = std::move(best);
        // 261129 曲线取直（按线集重建曲线数组）：PJC 的隐式六参数曲线在远离观测区处被二次项主导（实测
        // T 组二次项为厂家的 25 倍、判别式离退化 300 倍），CMTT 生成器在像面边缘解错分支 → 温表条目
        // 不共面（逐线平面 rms 36~65mm，厂家 ≤1.6mm）→ 扫描链匹配到错点 → 深度弥散被飞线门全部剪掉
        //（真机 16:00 复现）。激光面是过光心的平面：每条线的曲线改为"该线 3D 点从光心投影到像面的
        // TLS 直线"（A=B=C=0），严格共面、无分支歧义。
        // 曲线数组按线集 vec 重建（曲线 k ↔ 线 k，lineId=k+1），不再按 PJC 的 usedLineIdx 索引——预期
        // 线数约束/离群站剔除后线集会变，旧法会错位。点数 <6 无法定直线的线不进输出。
        // ⚠ 261129 修正：首版判 !g.linePoints.empty() 恒假（点集此时还在本地 vec，g.linePoints 已被
        //   move 走尚未回填）致整块被跳过——"取直后仍不共面"的旧结论系在未取直的表上得出。
        // ⚠ 261130：光面实测为曲面（见 refitParabolic），取直后温表 uR 与厂家差中位 35px——默认关闭
        //   （cfg.straightenCurves），曲线用 refitParabolic 的抛物线；此处仅留作对照。
        if (cfg.straightenCurves && g.pjc.result.success && !vec.empty()) {
            const cv::Vec3d C(g.pjc.result.projectorT[0], g.pjc.result.projectorT[1], g.pjc.result.projectorT[2]);
            const double f = pjcFocalFromP1(sp.P1);
            const cv::Point2d pp = pjcPrincipalFromP1(sp.P1);
            const double rmsConic = g.pjc.result.finalSampsonRms;
            std::vector<calib::ImplicitCurve> curves;
            std::vector<std::vector<PosePointSet>> kept;
            double s2All = 0.0;
            size_t nAll = 0;
            int nFail = 0;
            for (size_t k = 0; k < vec.size(); ++k) {
                std::vector<cv::Point2d> uv;
                for (const auto& ps : vec[k])
                    for (const auto& X : ps.points3d) {
                        const cv::Vec3d r = cv::Vec3d(X(0), X(1), X(2)) - C;
                        if (std::abs(r[2]) < 1e-9) continue;
                        uv.emplace_back(f * r[0] / r[2] + pp.x, f * r[1] / r[2] + pp.y);
                    }
                if (uv.size() < 6) { ++nFail; continue; }
                cv::Point2d mean(0, 0);
                for (const auto& p : uv) mean += p;
                mean *= 1.0 / static_cast<double>(uv.size());
                double sxx = 0, sxy = 0, syy = 0;
                for (const auto& p : uv) {
                    const double dx = p.x - mean.x, dy = p.y - mean.y;
                    sxx += dx * dx; sxy += dx * dy; syy += dy * dy;
                }
                // 法向＝协方差最小特征向量（2×2 对称）
                const double tr = sxx + syy, det = sxx * syy - sxy * sxy;
                const double lam2 = tr / 2.0 - std::sqrt(std::max(0.0, tr * tr / 4.0 - det));
                cv::Point2d n = std::abs(sxy) > 1e-12 * std::max(1.0, sxx) ? cv::Point2d(lam2 - syy, sxy)
                                                                             : (sxx <= syy ? cv::Point2d(0, 1) : cv::Point2d(1, 0));
                const double nl = std::sqrt(n.x * n.x + n.y * n.y);
                if (nl < 1e-12) { ++nFail; continue; }
                n *= 1.0 / nl;
                double D = n.x, E = n.y, F0 = -(n.x * mean.x + n.y * mean.y);
                const double nrm = std::sqrt(D * D + E * E + F0 * F0);
                D /= nrm; E /= nrm; F0 /= nrm;
                if (F0 > 0 || (F0 == 0 && D < 0)) { D = -D; E = -E; F0 = -F0; }   // 归一化＋符号约定（常项≤0）
                calib::ImplicitCurve c;
                c.coeffs[0] = 0; c.coeffs[1] = 0; c.coeffs[2] = 0;
                c.coeffs[3] = D; c.coeffs[4] = E; c.coeffs[5] = F0;
                c.discriminant = 0;
                c.pointCount = static_cast<int>(uv.size());
                double s2 = 0;
                for (const auto& p : uv) { const double d = D * p.x + E * p.y + F0; s2 += d * d; }
                c.sampsonRms = std::sqrt(s2 / static_cast<double>(uv.size()));
                s2All += s2;
                nAll += uv.size();
                curves.push_back(c);
                kept.push_back(std::move(vec[k]));
            }
            if (!curves.empty()) {
                if (nFail) diag("组 " + g.name + "：曲线取直：点数不足无法定直线的线 " + std::to_string(nFail) + " 条被剔除");
                vec = std::move(kept);
                g.pjc.result.emissionCurves = std::move(curves);
                g.pjc.result.usedLineIdx.clear();
                for (size_t k = 0; k < vec.size(); ++k) g.pjc.result.usedLineIdx.push_back(static_cast<int>(k));
                g.pjc.result.lineCount = static_cast<int>(vec.size());
                g.pjc.result.finalSampsonRms = std::sqrt(s2All / static_cast<double>(nAll));
                g.pointsPerLine.clear();
                for (const auto& c : g.pjc.result.emissionCurves) g.pointsPerLine.push_back(c.pointCount);
                g.bind.lines = static_cast<int>(vec.size());
                diag("组 " + g.name + "：曲线取直（过光心平面）：Sampson " + ft(g.pjc.result.finalSampsonRms, 4) +
                     " px（圆锥曲线解 " + ft(rmsConic, 4) + "），线 " + std::to_string(vec.size()) + " 条");
            }
        }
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
            // 261129 修正坐标系口径：激光外参温度表（v2l）按算子库约定存【矫正左系】光心——
            // TempParamInterpolator 把 v2l.T 直取为 virtualT（与 P1/P2 的 f/主点/基线同系），黄金测试与
            // 07 旧链 LaserChain 也都是 pjc.projectorT 直灌，厂家文件首档 T≈projectorT 可证。
            // 此前误用 ProjectorTToLeftFrame 转到原始左系 → CMTT 生成器光心偏 ~4.7mm → 各线表
            // 相对 PJC 直线系统偏移 0.07~1.5px（探针 Sampson 中位；修正后应≈厂家 0.13px）。
            g.tempTable = BuildLaserExtrinsicTempTable(ptRect,
                                                       sp, cfg.tempSpec);
        }
        g.success = true;
        g.message = "组 " + g.name + " ok：线数 " + std::to_string(g.pjc.result.lineCount) +
                    " 残差 " + ft(g.pjc.result.finalSampsonRms, 4) + "px（初 " +
                    ft(g.pjc.result.initialSampsonRms, 2) + "） 光心 (" +
                    ft(g.pjc.result.projectorT[0], 2) + "," + ft(g.pjc.result.projectorT[1], 2) + "," +
                    ft(g.pjc.result.projectorT[2], 2) + ")mm" +
                    (g.pjc.result.rightTermUsed
                         ? " 右目项 ΔuR " + ft(g.pjc.result.urBiasPreRms, 3) + "→" +
                               ft(g.pjc.result.urBiasPostRms, 3) + "px"
                         : std::string(" 右目项 关"));
        diag(g.message);
        stage(g.message);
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
