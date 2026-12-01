// 261128 并入自沙盒 sandbox/sandbox_client_calib/src/camera/camera_chain.cpp（客户端标定计算链并入主仓 09：
// 算法与沙盒一致，仅 include 路径/命名空间适配。此后以主仓为准——沙盒 C++ 计算链冻结）
// camera_chain.cpp
#include "camera_chain.h"

#include <algorithm>
#include <cmath>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>  // 诊断探针（threshold/CCL）
#include "eccentric.h"
#include "calibration/client/board_numbering.h"  // 261121 Task B：numberBoard（锚点 ID 源）
// R6批4：相机三件接线（factory 主程序在用算子；useFactoryKernels=false 回退裸调）
#include "extrinsic_calib_cpu.h"
#include "intrinsic_calib_cpu.h"
#include "stereo_rectify_cpu.h"

namespace scal {
namespace {

// 直通回退的 blob 质心 → 同帧算子链圆心吸附（261129）：每个质心取容差内最近的算子链圆心，
// 一对一（按距离升序认领）；吸不到的保留原质心。算子链圆心来自 session_loader::detectDots。
std::vector<cv::Point2f> snapToDetected(const std::vector<cv::Point2f>& centers,
                                        const std::vector<cv::Point2f>& detected,
                                        double tolPx) {
    std::vector<cv::Point2f> out = centers;
    if (detected.empty() || tolPx <= 0.0) return out;
    struct Cand {
        double d;
        int c, k;
    };
    std::vector<Cand> cands;
    for (size_t i = 0; i < centers.size(); ++i)
        for (size_t k = 0; k < detected.size(); ++k) {
            const double d = cv::norm(centers[i] - detected[k]);
            if (d <= tolPx) cands.push_back({d, static_cast<int>(i), static_cast<int>(k)});
        }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.d < b.d; });
    std::vector<char> usedC(centers.size(), 0), usedD(detected.size(), 0);
    for (const auto& c : cands) {
        if (usedC[static_cast<size_t>(c.c)] || usedD[static_cast<size_t>(c.k)]) continue;
        usedC[static_cast<size_t>(c.c)] = usedD[static_cast<size_t>(c.k)] = 1;
        out[static_cast<size_t>(c.c)] = detected[static_cast<size_t>(c.k)];
    }
    return out;
}

// ---------------------------------------------------------------------------
// 261129 板点修正辅助
// ---------------------------------------------------------------------------
// 逐帧重投影均方根（px）：按算子解出的内参与位姿重投影（不改算子——算子的 per_view_errors 是
// 平均距离口径，这里要均方根以对齐离线分析验证过的剔除阈值）
std::vector<double> perViewRms(const std::vector<std::vector<cv::Point3f>>& obj,
                               const std::vector<std::vector<cv::Point2f>>& img,
                               const cv::Mat& K, const cv::Mat& D,
                               const std::vector<cv::Mat>& rvecs, const std::vector<cv::Mat>& tvecs) {
    std::vector<double> out(obj.size(), 0.0);
    for (size_t i = 0; i < obj.size(); ++i) {
        if (obj[i].empty()) continue;
        std::vector<cv::Point2f> prj;
        cv::projectPoints(obj[i], rvecs[i], tvecs[i], K, D, prj);
        double s2 = 0.0;
        for (size_t k = 0; k < prj.size(); ++k) {
            const double dx = prj[k].x - img[i][k].x, dy = prj[k].y - img[i][k].y;
            s2 += dx * dx + dy * dy;
        }
        out[i] = std::sqrt(s2 / static_cast<double>(prj.size()));
    }
    return out;
}

// 一个视图的板点法方程累加。线性化：观测射线与名义板面 z=0 的交点 X，当前物点 Pc 自身视线的
// 交点 Xp，残差 res = X.xy − Xp.xy ≈ sc·(dδxy − dδz·w)，w＝入射方向的板面切向分量、sc＝视线参数。
// 逐点解析写出 AᵀA / Aᵀres（A = sc·[[1,0,−wx],[0,1,−wy]]）。
void accumulateBoardEq(const std::vector<cv::Point2f>& img, const cv::Mat& K, const cv::Mat& D,
                       const cv::Mat& rvec, const cv::Mat& tvec,
                       const std::vector<cv::Point3f>& pts, const std::vector<int>& slots,
                       std::vector<cv::Matx33d>& ATA, std::vector<cv::Vec3d>& ATb,
                       std::vector<int>& obs) {
    if (img.empty() || img.size() != pts.size()) return;
    std::vector<cv::Point2f> und;
    cv::undistortPoints(img, und, K, D);                 // 归一化坐标（相机系射线 (x,y,1)）
    cv::Mat Rm;
    cv::Rodrigues(rvec, Rm);
    cv::Mat Rmt = Rm.t();                               // MatExpr → Mat（Matx 构造不吃表达式）
    cv::Matx33d Rt(Rmt);                                // 相机系→板系
    const cv::Vec3d t(tvec.at<double>(0), tvec.at<double>(1), tvec.at<double>(2));
    const cv::Vec3d O = -(Rt * t);                       // 光心（板系）
    for (size_t k = 0; k < und.size(); ++k) {
        const cv::Vec3d d = Rt * cv::Vec3d(und[k].x, und[k].y, 1.0);
        if (std::abs(d[2]) < 1e-9) continue;
        const cv::Vec3d X = O + d * (-O[2] / d[2]);      // 观测射线 ∩ z=0
        const cv::Point3f& P = pts[k];
        const double den = static_cast<double>(P.z) - O[2];
        if (std::abs(den) < 1e-9) continue;
        const double sc = -O[2] / den;
        const cv::Vec3d Xp = O + (cv::Vec3d(P.x, P.y, P.z) - O) * sc;   // 当前物点的表观位置
        const double resx = X[0] - Xp[0], resy = X[1] - Xp[1];
        const double wx = (static_cast<double>(P.x) - O[0]) / den;
        const double wy = (static_cast<double>(P.y) - O[1]) / den;
        const int b = slots[k];
        if (b < 0 || b >= static_cast<int>(ATA.size())) continue;
        const double s2 = sc * sc;
        ATA[static_cast<size_t>(b)] += cv::Matx33d(
            s2, 0.0, -s2 * wx,
            0.0, s2, -s2 * wy,
            -s2 * wx, -s2 * wy, s2 * (wx * wx + wy * wy));
        ATb[static_cast<size_t>(b)] += cv::Vec3d(sc * resx, sc * resy, -sc * (wx * resx + wy * resy));
        ++obs[static_cast<size_t>(b)];
    }
}

// 相似变换规范（Umeyama）：修正后的已观测点云整体去平移/旋转/尺度，使其相对名义板只剩非相似形变
// ——焦距保持「相对名义板距」的定义（尺度与焦距简并，不规范会漂）。未观测槽位不动。
void similarityGauge(const std::vector<cv::Point3f>& nominal, std::vector<cv::Vec3d>& delta,
                     const std::vector<int>& obs) {
    std::vector<size_t> idx;
    for (size_t b = 0; b < nominal.size(); ++b)
        if (obs[b] > 0) idx.push_back(b);
    if (idx.size() < 4) return;
    cv::Point3d mp(0, 0, 0), mn(0, 0, 0);
    for (size_t b : idx) {
        mp += cv::Point3d(nominal[b].x + delta[b][0], nominal[b].y + delta[b][1],
                          nominal[b].z + delta[b][2]);
        mn += cv::Point3d(nominal[b].x, nominal[b].y, nominal[b].z);
    }
    mp *= 1.0 / static_cast<double>(idx.size());
    mn *= 1.0 / static_cast<double>(idx.size());
    cv::Matx33d H = cv::Matx33d::zeros();                // Σ q nᵀ（q＝修正后去均值，n＝名义去均值）
    double sq = 0.0;
    for (size_t b : idx) {
        const cv::Vec3d q(nominal[b].x + delta[b][0] - mp.x, nominal[b].y + delta[b][1] - mp.y,
                          nominal[b].z + delta[b][2] - mp.z);
        const cv::Vec3d n(nominal[b].x - mn.x, nominal[b].y - mn.y, nominal[b].z - mn.z);
        H += cv::Matx33d(q[0] * n[0], q[0] * n[1], q[0] * n[2],
                         q[1] * n[0], q[1] * n[1], q[1] * n[2],
                         q[2] * n[0], q[2] * n[1], q[2] * n[2]);
        sq += q.dot(q);
    }
    cv::Mat S, U, Vt;
    cv::SVDecomp(cv::Mat(H), S, U, Vt);                  // H = U·diag(S)·Vt
    double sVal = 0.0;
    for (int i = 0; i < 3; ++i) sVal += S.at<double>(i);
    cv::Matx33d Um(U), Vtm(Vt);
    const double detSign = cv::determinant(cv::Mat(Um * Vtm)) < 0.0 ? -1.0 : 1.0;
    // 列向量口径：p' = s·R·q + n̄，R = Vtᵀ·diag(1,1,d)·Uᵀ（Umeyama）
    cv::Matx33d Dm = cv::Matx33d::eye();
    Dm(2, 2) = detSign;
    const cv::Matx33d R = Vtm.t() * Dm * Um.t();
    const double s = sq > 1e-12 ? sVal / sq : 1.0;
    for (size_t b : idx) {
        const cv::Vec3d q(nominal[b].x + delta[b][0] - mp.x, nominal[b].y + delta[b][1] - mp.y,
                          nominal[b].z + delta[b][2] - mp.z);
        const cv::Vec3d p = (R * q) * s + cv::Vec3d(mn.x, mn.y, mn.z);
        delta[b] = cv::Vec3d(p[0] - nominal[b].x, p[1] - nominal[b].y, p[2] - nominal[b].z);
    }
}

// —— 单目内参：双路由 ——
// useFactory=true（缺省；产品口径）：09 算子 IntrinsicCalibCPU 的【客户端标定接口】（261129）
// ——逐帧二维圆心＋已知三维点（各帧点数可不同；物点由本链给出，原样进出：tvecs 与输入帧同序、
// 同物点坐标系，不做原点换算）。算子内求解＝cv::calibrateCamera（use_calibrateCameraRO=false，
// 对齐原 calibrateCamera 行为；calib_flags 缺省 0）＋逐帧重投影误差。
// useFactory=false：裸调 cv::calibrateCamera（沙盒对照臂；同一算法，仅初值/终止条件写法不同）。
// 261121~261128 曾因"算子只收规则棋盘"而走裸调（新标准板双间距/缺孔/网格外锚喂不进）——
// 客户端标定接口落地后回到算子。
// 261129 内参择优·固定内参臂：内参原样取 fixK/fixD（含切向畸变），只解逐帧位姿（算子 ExecuteMono：
// SQPNP 初值＋ITERATIVE 精化），返回总体重投影均方根（与全参数解同口径）
double poseFixedMono(const std::vector<std::vector<cv::Point3f>>& obj,
                      const std::vector<std::vector<cv::Point2f>>& img,
                      const cv::Size& size, const cv::Mat& fixK, const cv::Mat& fixD,
                      cv::Mat& K, cv::Mat& D, std::vector<cv::Mat>& rvecs, std::vector<cv::Mat>& tvecs) {
    calib::ExtrinsicCalibCpuParams ep;      // 本接口只消费 imageSize；点集字段按契约填齐（validate 要求）
    ep.imageSize = size;
    ep.leftPointsPerView = img;
    ep.rightPointsPerView = img;
    ep.objectPointsPerView = obj;
    ep.minViewCount = 3;
    calib::ExtrinsicCalibCpu op(ep);
    auto r = op.ExecuteMono(img, obj, fixK, fixD);
    if (!r.success) throw std::runtime_error("ExtrinsicCalibCpu::ExecuteMono: " + r.message);
    if (r.rvecs.size() != img.size())
        throw std::runtime_error("ExtrinsicCalibCpu::ExecuteMono: rvecs " + std::to_string(r.rvecs.size()) +
                                 " != input " + std::to_string(img.size()));
    K = fixK.clone();
    D = fixD.clone();
    rvecs = r.rvecs;
    tvecs = r.tvecs;
    return r.reprojError;
}

double calibMono(const std::vector<std::vector<cv::Point3f>>& obj,
                 const std::vector<std::vector<cv::Point2f>>& img,
                 const cv::Size& size, cv::Mat& K, cv::Mat& D,
                 std::vector<cv::Mat>& rvecs, std::vector<cv::Mat>& tvecs,
                 const scal::BoardSpec& board, bool useFactory,
                 const cv::Mat* fixK = nullptr, const cv::Mat* fixD = nullptr) {
    (void)board;
    if (fixK && fixD && !fixK->empty())
        return poseFixedMono(obj, img, size, *fixK, *fixD, K, D, rvecs, tvecs);
    if (!useFactory) {
        K = cv::Mat::eye(3, 3, CV_64F);
        K.at<double>(0, 0) = 1600; K.at<double>(1, 1) = 1600;
        D = cv::Mat::zeros(5, 1, CV_64F);
        rvecs.clear(); tvecs.clear();
        return cv::calibrateCamera(obj, img, size, K, D, rvecs, tvecs,
                                   0, cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 100, 1e-12));
    }
    calib::IntrinsicCalibParams p;
    p.image_width = size.width;
    p.image_height = size.height;
    p.use_calibrateCameraRO = false;   // 物点固定为已知板坐标（261129 实验：RO 联合优化物点残差不变 0.432/0.394，板点位非残差来源）
    p.temperature_coeff = 0.0;         // 物点热膨胀由链内口径统一，勿再膨胀
    p.plate_temp = 20.0;
    calib::IntrinsicCalibCPU op(p);
    calib::MonocularCalibResult r;
    // 261129 物点非平面（板点修正后带离面分量）时 OpenCV 要求内参初值：带初值的重载，初值取
    // 调用方传入的当前 K/D（上一轮解；首次调用时物点必为名义平面点，走无初值接口）
    bool planar = true;
    for (const auto& v : obj) {
        for (const auto& q : v)
            if (std::abs(q.z) > 1e-6f) { planar = false; break; }
        if (!planar) break;
    }
    const bool ok = planar ? op.Execute(img, obj, r)
                           : (!K.empty() && op.Execute(img, obj, K, D, r));
    if (!ok || !r.success)
        throw std::runtime_error("IntrinsicCalibCPU: " + (r.message.empty() && !planar && K.empty()
                                                      ? std::string("non-planar object points need an initial camera matrix")
                                                      : r.message));
    // 客户端接口严格帧序（任一帧无效即整体失败）——rvecs/tvecs 与 img 同序
    if (r.rvecs.size() != img.size())
        throw std::runtime_error("IntrinsicCalibCPU: rvecs " + std::to_string(r.rvecs.size()) +
                                 " != input " + std::to_string(img.size()));
    K = r.camera_matrix.clone();
    D = r.dist_coeffs.clone();
    rvecs = r.rvecs;
    tvecs = r.tvecs;
    return r.rms_error;
}

}  // namespace

CameraChainOutput runCameraChain(const std::vector<CameraViewData>& views,
                                 const scal::BoardSpec& board,
                                 const cv::Matx33d& K0L, const cv::Mat& D0L,
                                 const cv::Matx33d& K0R, const cv::Mat& D0R,
                                 const CameraChainConfig& cfg) {
    CameraChainOutput out;
    if (views.size() < (size_t)cfg.minViews) { out.message = "views < minViews"; return out; }

    // —— B0/B1 映射 + L/R 指派一致性 ——
    std::vector<int> viewIdx;
    std::vector<std::vector<int>> slotAll;       // 每视图各点的板槽位（与 rawL/rawR 同序；
                                                  // 板点修正按槽位累加，物点由槽位查当前坐标）
    std::vector<std::vector<cv::Point2f>> rawL, rawR;
    // 261122 直通中心覆盖表（锚点直通回退时＝blob 质心；空＝用原精确中心）
    std::vector<std::vector<cv::Point2f>> ctrOverrideL(views.size()), ctrOverrideR(views.size());
    // 261128 物点模板改「格位索引」口径：cols×rows 满格（缺孔占位——永不被
    // boardIdx 命中）＋网格外锚追加为虚拟格位 [cols*rows, +nOff)。原 allDots()
    // 压缩序（跳缺孔）与 boardIdx 格位序在缺孔板上错位＋越界（老板无缺孔未暴露）
    std::vector<cv::Point3f> objTpl;
    objTpl.reserve((size_t)board.cols * board.rows + board.bigDotMm.size());
    for (int rr = 0; rr < board.rows; ++rr)
        for (int cc = 0; cc < board.cols; ++cc) {
            const auto p = board.dotAt(cc, rr);
            objTpl.emplace_back((float)p.x, (float)p.y, 0.f);
        }
    for (const auto& a : board.bigDotMm)
        objTpl.emplace_back((float)a.x, (float)a.y, 0.f);
    double anchorDistSum = 0.0;
    long long anchorDistN = 0;
    for (size_t v = 0; v < views.size(); ++v) {
        auto& vd = views[v];
        GridMapResult mL, mR;
        bool anchorPath = cfg.anchorIdEnabled;
        if (anchorPath) {
            if (vd.markerGrayL.empty() || vd.markerGrayR.empty()) {
                // 开关开但调用方未供标记点帧——按旧路径回退并计数（防御；e2e 台架不触）
                ++out.anchorIdFallbackViews;
                anchorPath = false;
            } else {
                auto nrL = numberBoard(vd.markerGrayL, board);
                auto nrR = numberBoard(vd.markerGrayR, board);
                if (!nrL.success || !nrR.success) {
                    // 失败策略（Task B 定案）：拒绝该视图＋计数，不回退 mapDotsToBoard
                    ++out.anchorIdRejectViews;
                    ++out.mapFailViews;
                    out.anchorRejectNotes.push_back("站#" + std::to_string(vd.poseId) +
                        " numberBoard L:" + (nrL.success ? "ok" : nrL.message) +
                        " R:" + (nrR.success ? "ok" : nrR.message));
                    continue;
                }
                double dL = 0.0, dR = 0.0;
                mL = mapDotsToBoardByAnchor(vd.centersL, nrL, board,
                                            cfg.anchorMatchTolPx, &dL);
                mR = mapDotsToBoardByAnchor(vd.centersR, nrR, board,
                                            cfg.anchorMatchTolPx, &dR);
                // 261122 直通回退：交叉匹配失败（实机帧工厂椭圆链退化——25/98）时
                // 改用 numberBoard 编号＋blob 质心直通（可用优先）
                // 261129：标定用圆心＝算子库标记点链的原生输出（session_loader::detectDots：
                // MaskExtract→CCL→ImageSplit→ZernikeEdge→ImageMerge→EllipseFit，即 vd.centersL/R）。
                // 原 261123 refineDotCenters（自研局部 Otsu＋轮廓＋cv::fitEllipse，为 blob 质心补的
                // 轻量替代）会在算子链圆心上再拟合一遍——删除；直通回退的 blob 质心改为向同帧
                // 算子链圆心吸附（最近且一对一），吸不到的保留质心。
                std::vector<cv::Point2f> ctrL, ctrR;   // 非空＝直通回退生效
                if (!mL.success) {
                    mL = mapDotsToBoardByNumbering(nrL, board);
                    if (mL.success) {
                        for (const auto& nd : nrL.dots) ctrL.push_back(nd.center);
                        ++out.anchorDirectViews;
                    }
                }
                if (!mR.success) {
                    mR = mapDotsToBoardByNumbering(nrR, board);
                    if (mR.success) {
                        for (const auto& nd : nrR.dots) ctrR.push_back(nd.center);
                        ++out.anchorDirectViews;
                    }
                }
                if (!mL.success || !mR.success) {
                    ++out.anchorIdRejectViews;
                    ++out.mapFailViews;
                    out.anchorRejectNotes.push_back("站#" + std::to_string(vd.poseId) +
                        " map L:" + mL.message + " R:" + mR.message);
                    continue;
                }
                {   // 吸附容差＝预计圆点半径的一半（spec.dotRadiusMm × K0 焦距 / 400mm；相邻圆点间距 ≥ 150px）
                    const double fxL = K0L(0, 0) > 100 ? K0L(0, 0) : 1836.0;
                    const double fxR = K0R(0, 0) > 100 ? K0R(0, 0) : 1836.0;
                    if (!ctrL.empty() && ctrL.size() == mL.boardIdx.size())
                        ctrOverrideL[v] = snapToDetected(ctrL, vd.centersL, 0.5 * board.dotRadiusMm * fxL / 400.0);
                    if (!ctrR.empty() && ctrR.size() == mR.boardIdx.size())
                        ctrOverrideR[v] = snapToDetected(ctrR, vd.centersR, 0.5 * board.dotRadiusMm * fxR / 400.0);
                }
                ++out.anchorIdViews;
                anchorDistSum += dL + dR;
                anchorDistN += 2;
            }
        }
        if (!anchorPath) {
            mL = mapDotsToBoard(vd.centersL, board, K0L, D0L, &vd.Rtarget, cfg.sessionConvention, cfg.forceRotId, cfg.rotOffsetDeg);
            mR = mapDotsToBoard(vd.centersR, board, K0R, D0R, &vd.Rtarget, cfg.sessionConvention, cfg.forceRotId, cfg.rotOffsetDeg);
            if (!mL.success || !mR.success) { ++out.mapFailViews; continue; }
        }
        // R6批4：factory #1 逐视图点数==全板 88 断言前置（算子 filterValidFrames
        // 契约：非全网格视图整帧剔除——剔除则 rvecs 序错位，这里先行拒绝保序）
        // 261122 部分网格：minDotsPerView>0 时按 L/R 共同编号交集逐视图进链
        // （立体契约：同一组物点；单侧独有点弃用——对 solvePnP/stereo 均合法）。
        // 261128 缺省全板契约＝实际点数（格位点＋网格外锚）——objTpl 含缺孔占位
        // 不能直接当契约（新板 45 槽 vs 42 实点）。
        const size_t realDots = (size_t)(board.pointCount() + (int)board.bigDotMm.size());
        const size_t needDots =
            cfg.minDotsPerView > 0 ? (size_t)cfg.minDotsPerView : realDots;
        if (mL.boardIdx.size() < needDots || mR.boardIdx.size() < needDots) {
            ++out.mapFailViews;
            out.anchorRejectNotes.push_back("站#" + std::to_string(vd.poseId) +
                " 点数不足 L=" + std::to_string(mL.boardIdx.size()) +
                " R=" + std::to_string(mR.boardIdx.size()) +
                " (need=" + std::to_string(needDots) + ")");
            continue;
        }
        // L/R 一致性：锚点路径编号即身份（rotId 恒 0、无二义）；旧路径 Rtarget
        // 在位时各自身份即正确（变体标签可因晶格横置不同）；仅 ambiguous 时才要求同标签
        if ((mL.ambiguous || mR.ambiguous) && mL.rotId != mR.rotId) { ++out.rotMismatchViews; continue; }
        std::vector<int> posL(objTpl.size(), -1), posR(objTpl.size(), -1);
        // 261128 越界防御：boardIdx<0 或超界（非法编号）跳过——原直写
        // posL[(size_t)-1] 即堆损坏崩溃（0xC0000374 实证）
        for (size_t k = 0; k < mL.boardIdx.size(); ++k)
            if (mL.boardIdx[k] >= 0 && mL.boardIdx[k] < (int)posL.size())
                posL[(size_t)mL.boardIdx[k]] = (int)k;
        for (size_t k = 0; k < mR.boardIdx.size(); ++k)
            if (mR.boardIdx[k] >= 0 && mR.boardIdx[k] < (int)posR.size())
                posR[(size_t)mR.boardIdx[k]] = (int)k;
        const auto& effL = ctrOverrideL[v].empty() ? vd.centersL : ctrOverrideL[v];
        const auto& effR = ctrOverrideR[v].empty() ? vd.centersR : ctrOverrideR[v];
        std::vector<int> slotV;
        std::vector<cv::Point2f> iL, iR;
        for (size_t b = 0; b < objTpl.size(); ++b)
            if (posL[b] >= 0 && posR[b] >= 0) {
                slotV.push_back((int)b);
                iL.push_back(effL[(size_t)posL[b]]);
                iR.push_back(effR[(size_t)posR[b]]);
            }
        if (slotV.size() < needDots) {
            ++out.mapFailViews;
            out.anchorRejectNotes.push_back("站#" + std::to_string(vd.poseId) +
                " L/R 共同点交集不足 " + std::to_string(slotV.size()) +
                " (need=" + std::to_string(needDots) + ")");
            continue;
        }   // 交集不足
        viewIdx.push_back((int)v);
        slotAll.push_back(slotV);
        rawL.push_back(iL);
        rawR.push_back(iR);
    }
    if (anchorDistN > 0) out.anchorIdMatchPx = anchorDistSum / (double)anchorDistN;
    if ((int)viewIdx.size() < cfg.minViews) {
        out.message = "mapped views " + std::to_string(viewIdx.size()) + " < minViews";
        return out;
    }

    // —— 偏心迭代 + 逐姿态剔除（剔除后集合同步重算，F-RISK-4）——
    std::vector<int> alive;
    for (size_t i = 0; i < viewIdx.size(); ++i) alive.push_back((int)i);

    auto gather = [&](const std::vector<std::vector<cv::Point2f>>& src,
                      std::vector<std::vector<cv::Point2f>>& dst) {
        dst.clear();
        for (int i : alive) dst.push_back(src[i]);
    };
    std::vector<cv::Point3f> objCur = objTpl;       // 当前物点（板点修正后更新；初值＝名义）
    std::vector<std::vector<cv::Point3f>> oA;
    auto gatherObj = [&]() {
        oA.clear();
        for (int i : alive) {
            std::vector<cv::Point3f> v;
            v.reserve(slotAll[static_cast<size_t>(i)].size());
            for (int b : slotAll[static_cast<size_t>(i)]) v.push_back(objCur[static_cast<size_t>(b)]);
            oA.push_back(std::move(v));
        }
    };

    std::vector<std::vector<cv::Point2f>> baseL, baseR, useL, useR;
    for (int round = 0; round <= cfg.maxRejectRounds; ++round) {
        gatherObj();
        gather(rawL, baseL);
        gather(rawR, baseR);
        useL = baseL; useR = baseR;
        double prevFxL = 1e18, prevFxR = 1e18;
        bool converged = false;
        int it = 0;
        for (it = 1; it <= cfg.maxEccIter; ++it) {
            out.rmsL = calibMono(oA, useL, cfg.imageSize, out.KL, out.DL, out.rvecsL, out.tvecsL, board, cfg.useFactoryKernels,
                        cfg.fixIntrinsics ? &cfg.fixKL : nullptr, cfg.fixIntrinsics ? &cfg.fixDL : nullptr);
            out.rmsR = calibMono(oA, useR, cfg.imageSize, out.KR, out.DR, out.rvecsR, out.tvecsR, board, cfg.useFactoryKernels,
                        cfg.fixIntrinsics ? &cfg.fixKR : nullptr, cfg.fixIntrinsics ? &cfg.fixDR : nullptr);
            double fxL = out.KL.at<double>(0, 0), fxR = out.KR.at<double>(0, 0);
            if (it > 1 && std::abs(fxL - prevFxL) < cfg.convergeFxPx &&
                std::abs(fxR - prevFxR) < cfg.convergeFxPx) { converged = true; break; }
            prevFxL = fxL; prevFxR = fxR;
            if (!cfg.eccentricCompensation) break;
            useL = eccentricCorrectedCenters(baseL, oA, board.dotRadiusMm, out.rvecsL, out.tvecsL, out.KL, out.DL);
            useR = eccentricCorrectedCenters(baseR, oA, board.dotRadiusMm, out.rvecsR, out.tvecsR, out.KR, out.DR);
        }
        out.eccIters = std::max(0, it - 1);  // 补偿轮数口径（H-C19 ⑤ ≤2）
        out.eccFallback = cfg.eccentricCompensation && !converged;
        if (out.eccFallback) {  // 回退 A 路线：原始未补偿点重标（success 语义，仅标记）
            useL = baseL; useR = baseR;
            out.rmsL = calibMono(oA, useL, cfg.imageSize, out.KL, out.DL, out.rvecsL, out.tvecsL, board, cfg.useFactoryKernels,
                        cfg.fixIntrinsics ? &cfg.fixKL : nullptr, cfg.fixIntrinsics ? &cfg.fixDL : nullptr);
            out.rmsR = calibMono(oA, useR, cfg.imageSize, out.KR, out.DR, out.rvecsR, out.tvecsR, board, cfg.useFactoryKernels,
                        cfg.fixIntrinsics ? &cfg.fixKR : nullptr, cfg.fixIntrinsics ? &cfg.fixDR : nullptr);
        }
        // 逐姿态剔除判据：立体重投影一致性（单目自洽会吸收均匀偏置；L→R 交叉验证暴露单侧坏视图）
        // 261129：立体标定走 09 外参算子（与终算同一求解；逐帧物点）；裸调臂仅对照用。
        // ——R6批4 池原则适用于产物内核，评分器直连 per-view 残差不换算子。
        cv::Mat Rs, Ts;
        bool scored = false;
        if (cfg.useFactoryKernels) {
            try {
                calib::ExtrinsicCalibCpuParams ep;
                ep.leftPointsPerView = baseL;
                ep.rightPointsPerView = baseR;
                ep.objectPointsPerView = oA;
                ep.imageSize = cfg.imageSize;
                ep.minViewCount = std::min(8, std::max(3, static_cast<int>(oA.size())));
                calib::ExtrinsicCalibCpu op(ep);
                auto er = op.Execute(out.KL, out.DL, out.KR, out.DR);
                if (er.success) { Rs = er.R; Ts = er.T; scored = true; }
            } catch (const std::exception&) {
                scored = false;            // 评分失败＝本轮不剔除（保当前集合）
            }
        } else {
            cv::Mat KLc2 = out.KL.clone(), DLc2 = out.DL.clone(), KRc2 = out.KR.clone(), DRc2 = out.DR.clone();
            cv::Mat Esb, Fsb;
            cv::stereoCalibrate(oA, baseL, baseR, KLc2, DLc2, KRc2, DRc2, cfg.imageSize, Rs, Ts, Esb, Fsb,
                                cv::CALIB_FIX_INTRINSIC | cv::CALIB_ZERO_DISPARITY,
                                cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 100, 1e-10));
            scored = true;
        }
        std::vector<double> vr(alive.size(), 0.0);
        if (scored) {
            cv::Mat Rl(3, 3, CV_64F);
            const cv::Mat Z3 = cv::Mat::zeros(3, 1, CV_64F);
            for (size_t k = 0; k < alive.size(); ++k) {
                cv::Rodrigues(out.rvecsL[k], Rl);
                std::vector<cv::Point3f> xr;
                xr.reserve(oA[k].size());
                for (auto& o : oA[k]) {
                    double lx = Rl.at<double>(0, 0) * o.x + Rl.at<double>(0, 1) * o.y + Rl.at<double>(0, 2) * o.z + out.tvecsL[k].at<double>(0);
                    double ly = Rl.at<double>(1, 0) * o.x + Rl.at<double>(1, 1) * o.y + Rl.at<double>(1, 2) * o.z + out.tvecsL[k].at<double>(1);
                    double lz = Rl.at<double>(2, 0) * o.x + Rl.at<double>(2, 1) * o.y + Rl.at<double>(2, 2) * o.z + out.tvecsL[k].at<double>(2);
                    xr.emplace_back(
                        (float)(Rs.at<double>(0, 0) * lx + Rs.at<double>(0, 1) * ly + Rs.at<double>(0, 2) * lz + Ts.at<double>(0)),
                        (float)(Rs.at<double>(1, 0) * lx + Rs.at<double>(1, 1) * ly + Rs.at<double>(1, 2) * lz + Ts.at<double>(1)),
                        (float)(Rs.at<double>(2, 0) * lx + Rs.at<double>(2, 1) * ly + Rs.at<double>(2, 2) * lz + Ts.at<double>(2)));
                }
                std::vector<cv::Point2f> prjR;
                cv::projectPoints(xr, Z3, Z3, out.KR, out.DR, prjR);
                double s = 0; int n = 0;
                for (size_t t = 0; t < prjR.size(); ++t) {
                    double dx = prjR[t].x - baseR[k][t].x, dy = prjR[t].y - baseR[k][t].y;
                    s += dx * dx + dy * dy; ++n;
                }
                vr[k] = std::sqrt(s / std::max(1, n));
            }
        }
        std::vector<double> sorted = vr;
        std::sort(sorted.begin(), sorted.end());
        double med = sorted[sorted.size() / 2];
        double thr = std::max(cfg.rejectFactor * med, cfg.rejectFloorPx);
        std::vector<int> next;
        for (size_t k = 0; k < alive.size(); ++k)
            if (vr[k] <= thr) next.push_back(alive[k]);
        if ((int)next.size() == (int)alive.size() || (int)next.size() < cfg.minViews) {
            out.viewRms = vr;
            break;  // 无剔除 或 剔除后低于下限（保当前集合）
        }
        out.rejectedViews.clear();
        for (int i : alive) {
            bool keep = false;
            for (int j : next) if (j == i) { keep = true; break; }
            if (!keep) out.rejectedViews.push_back(viewIdx[i]);
        }
        alive = next;
        out.viewRms.clear();
    }
    // —— 261129 板点修正＋离群站剔除（cfg.boardRefine）——
    // 实测标定板圆点实际位置与 CAD 名义坐标差 ~0.08mm，是内参残差 10 倍于厂家的主因（见
    // CameraChainConfig::boardRefine 注）。标定始终由 09 算子完成；这里每轮按算子解出的内参与
    // 位姿，对逐圆点三维偏移解一个线性最小二乘（accumulateBoardEq），再做相似变换规范。
    // 修正后按逐帧重投影均方根剔除离群站（L/R 取大者 > max(2.5×中位, 0.25px)），剔除后重修。
    out.rmsBeforeRefine = 0.5 * (out.rmsL + out.rmsR);
    out.intrinsicsFixed = cfg.fixIntrinsics;
    if (cfg.boardRefine) {
        const size_t nSlots = objTpl.size();
        std::vector<cv::Vec3d> delta(nSlots, cv::Vec3d(0, 0, 0));
        std::vector<int> obs(nSlots, 0);
        // 本轮标定（算子）。withEcc=false：原始圆心（修正迭代用，偏心补偿量 ~0.04px 不影响板点求解）；
        // withEcc=true：偏心补偿点（最终口径，与外参/矫正所用点一致）。返回逐帧均方根。
        auto calibrateAlive = [&](bool withEcc, std::vector<double>& rmsVL, std::vector<double>& rmsVR) {
            gatherObj();
            gather(rawL, baseL);
            gather(rawR, baseR);
            useL = baseL; useR = baseR;
            out.rmsL = calibMono(oA, useL, cfg.imageSize, out.KL, out.DL, out.rvecsL, out.tvecsL, board, cfg.useFactoryKernels,
                                cfg.fixIntrinsics ? &cfg.fixKL : nullptr, cfg.fixIntrinsics ? &cfg.fixDL : nullptr);
            out.rmsR = calibMono(oA, useR, cfg.imageSize, out.KR, out.DR, out.rvecsR, out.tvecsR, board, cfg.useFactoryKernels,
                                cfg.fixIntrinsics ? &cfg.fixKR : nullptr, cfg.fixIntrinsics ? &cfg.fixDR : nullptr);
            if (withEcc && cfg.eccentricCompensation && !out.eccFallback) {
                useL = eccentricCorrectedCenters(baseL, oA, board.dotRadiusMm, out.rvecsL, out.tvecsL, out.KL, out.DL);
                useR = eccentricCorrectedCenters(baseR, oA, board.dotRadiusMm, out.rvecsR, out.tvecsR, out.KR, out.DR);
                out.rmsL = calibMono(oA, useL, cfg.imageSize, out.KL, out.DL, out.rvecsL, out.tvecsL, board, cfg.useFactoryKernels,
                                    cfg.fixIntrinsics ? &cfg.fixKL : nullptr, cfg.fixIntrinsics ? &cfg.fixDL : nullptr);
                out.rmsR = calibMono(oA, useR, cfg.imageSize, out.KR, out.DR, out.rvecsR, out.tvecsR, board, cfg.useFactoryKernels,
                                    cfg.fixIntrinsics ? &cfg.fixKR : nullptr, cfg.fixIntrinsics ? &cfg.fixDR : nullptr);
            }
            rmsVL = perViewRms(oA, useL, out.KL, out.DL, out.rvecsL, out.tvecsL);
            rmsVR = perViewRms(oA, useR, out.KR, out.DR, out.rvecsR, out.tvecsR);
        };
        for (int round = 0; round <= cfg.boardRefineRejectRounds; ++round) {
            const int iters = (round == 0) ? std::max(1, cfg.boardRefineIters) : 2;   // 剔除后重修 2 轮
            for (int it = 0; it < iters; ++it) {
                std::vector<double> dummyL, dummyR;
                calibrateAlive(false, dummyL, dummyR);
                std::vector<cv::Matx33d> ATA(nSlots, cv::Matx33d::zeros());
                std::vector<cv::Vec3d> ATb(nSlots, cv::Vec3d(0, 0, 0));
                std::vector<int> obsIt(nSlots, 0);
                for (size_t k = 0; k < alive.size(); ++k) {
                    const std::vector<int>& sl = slotAll[static_cast<size_t>(alive[k])];
                    accumulateBoardEq(baseL[k], out.KL, out.DL, out.rvecsL[k], out.tvecsL[k], oA[k], sl, ATA, ATb, obsIt);
                    accumulateBoardEq(baseR[k], out.KR, out.DR, out.rvecsR[k], out.tvecsR[k], oA[k], sl, ATA, ATb, obsIt);
                }
                for (size_t b = 0; b < nSlots; ++b) {
                    if (obsIt[b] < 6) continue;        // 观测太少的槽位不修
                    // dδ = (AᵀA)⁻¹ Aᵀres：3×3 对称，SVD 伪逆（退化方向取最小范数）
                    cv::Matx33d Ainv = ATA[b].inv(cv::DECOMP_SVD);
                    delta[b] += Ainv * ATb[b];
                    obs[b] = obsIt[b];
                }
                similarityGauge(objTpl, delta, obs);
                for (size_t b = 0; b < nSlots; ++b)
                    objCur[b] = objTpl[b] + cv::Point3f(static_cast<float>(delta[b][0]),
                                                         static_cast<float>(delta[b][1]),
                                                         static_cast<float>(delta[b][2]));
                ++out.boardRefineItersDone;
            }
            // 逐帧残差剔除（左右取大者）
            std::vector<double> rmsVL, rmsVR;
            calibrateAlive(false, rmsVL, rmsVR);
            if (round == 0) out.rmsAfterRefine = 0.5 * (out.rmsL + out.rmsR);
            std::vector<double> score(alive.size());
            for (size_t k = 0; k < alive.size(); ++k) score[k] = std::max(rmsVL[k], rmsVR[k]);
            std::vector<double> sorted = score;
            std::sort(sorted.begin(), sorted.end());
            const double thr = std::max(cfg.rejectFactorMono * sorted[sorted.size() / 2], cfg.rejectFloorMonoPx);
            std::vector<int> next;
            for (size_t k = 0; k < alive.size(); ++k)
                if (score[k] <= thr) next.push_back(alive[k]);
            if (static_cast<int>(next.size()) == static_cast<int>(alive.size()) ||
                static_cast<int>(next.size()) < cfg.minViews) {
                break;                                  // 无剔除 或 剔除后低于下限（保当前集合）
            }
            for (size_t k = 0; k < alive.size(); ++k)
                if (score[k] > thr) out.rejectedByMono.push_back(viewIdx[static_cast<size_t>(alive[k])]);
            alive = next;
        }
        // 最终口径：偏心补偿点上再标定（out.rmsL/R＝进外参/矫正的内参；逐帧 rms 留存）
        calibrateAlive(true, out.viewRmsL, out.viewRmsR);
        out.boardRefined = true;
        out.boardNominal = objTpl;
        out.boardDelta = delta;
        out.boardObsCount = obs;
        {
            std::vector<double> m;
            for (size_t b = 0; b < nSlots; ++b)
                if (obs[b] > 0) m.push_back(std::hypot(delta[b][0], delta[b][1]));
            std::sort(m.begin(), m.end());
            out.boardDeltaMedianMm = m.empty() ? 0.0 : m[m.size() / 2];
        }
        for (int v : out.rejectedByMono) out.rejectedViews.push_back(v);
    }
    for (int i : alive) out.usedViews.push_back(viewIdx[i]);

    // —— 外参（固定内参；标定用点=补偿后）——
    gatherObj();
    gather(rawL, baseL);
    gather(rawR, baseR);
    useL = baseL; useR = baseR;
    if (cfg.eccentricCompensation && !out.eccFallback) {
        useL = eccentricCorrectedCenters(baseL, oA, board.dotRadiusMm, out.rvecsL, out.tvecsL, out.KL, out.DL);
        useR = eccentricCorrectedCenters(baseR, oA, board.dotRadiusMm, out.rvecsR, out.tvecsR, out.KR, out.DR);
    }
    if (cfg.keepDiagnostics) {   // 离线残差分析：存活视图进标定的全部匹配点
        out.diagObj = oA;
        out.diagRawL = baseL; out.diagRawR = baseR;
        out.diagUseL = useL; out.diagUseR = useR;
    }
    cv::Mat E, F;
    if (cfg.useFactoryKernels) {
        // —— R6批4：factory #2 ExtrinsicCalibCpu（camera_calib.exe 在用）——
        // 261129 改走客户端标定（Params.objectPointsPerView：逐帧物点，各帧点数可不同）。
        // flags 行为差登记：算子硬编码 CALIB_FIX_INTRINSIC|CALIB_USE_LU＋
        // TC(100,1e-6)，无 CALIB_ZERO_DISPARITY（Ty 可非零）、params.flags 该
        // 路径不生效——厂池口径优先；Ty 超阈时门禁会亮再议。
        calib::ExtrinsicCalibCpuParams ep;
        ep.leftPointsPerView = useL;
        ep.rightPointsPerView = useR;
        ep.objectPointsPerView = oA;
        ep.imageSize = cfg.imageSize;
        ep.minViewCount = std::min(8, std::max(3, static_cast<int>(oA.size())));
        calib::ExtrinsicCalibCpu op(ep);
        auto er = op.Execute(out.KL, out.DL, out.KR, out.DR);
        if (!er.success) throw std::runtime_error("ExtrinsicCalibCpu: " + er.message);
        out.R = er.R.clone();
        out.T = er.T.clone();
        out.rmsStereo = er.stereoReprojError;
    } else {
        cv::Mat KLc = out.KL.clone(), DLc = out.DL.clone(), KRc = out.KR.clone(), DRc = out.DR.clone();
        int stflags = cv::CALIB_FIX_INTRINSIC | cv::CALIB_ZERO_DISPARITY;
        out.rmsStereo = cv::stereoCalibrate(oA, useL, useR, KLc, DLc, KRc, DRc, cfg.imageSize,
                                            out.R, out.T, E, F, stflags,
                                            cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 200, 1e-12));
    }

    // —— 立体矫正（R6批4：factory #3 StereoRectifyCpu；flags=1024 显式——
    //    算子 validate 只认 0/CALIB_ZERO_DISPARITY，默认 1 被拒）——
    if (cfg.useFactoryKernels) {
        calib::StereoRectifyCpuParams sp;
        sp.cameraMatrixL = out.KL; sp.distCoeffsL = out.DL;
        sp.cameraMatrixR = out.KR; sp.distCoeffsR = out.DR;
        sp.imageSize = cfg.imageSize;
        sp.R = out.R; sp.T = out.T;
        sp.alpha = cfg.rectAlpha;   // 261128：厂家口径 α=1（见 CameraChainConfig::rectAlpha）
        sp.flags = cv::CALIB_ZERO_DISPARITY;
        calib::StereoRectifyCpu op(sp);
        auto sr = op.Execute();
        if (!sr.success) throw std::runtime_error("StereoRectifyCpu: " + sr.message);
        out.R1 = sr.R1.clone(); out.R2 = sr.R2.clone();
        out.P1 = sr.P1.clone(); out.P2 = sr.P2.clone();
        out.Q = sr.Q.clone();
        out.roiL = sr.validRoiLeft; out.roiR = sr.validRoiRight;
    } else {
        cv::stereoRectify(out.KL, out.DL, out.KR, out.DR, cfg.imageSize, out.R, out.T,
                          out.R1, out.R2, out.P1, out.P2, out.Q, cv::CALIB_ZERO_DISPARITY,
                          cfg.rectAlpha, cv::Size(0, 0), &out.roiL, &out.roiR);
    }

    // —— 极线误差（矫正系 y 差）——
    cv::Matx33d R1m(out.R1), R2m(out.R2);
    cv::Matx34d P1m(out.P1), P2m(out.P2);
    double sum = 0; int cnt = 0; out.epipolarMax = 0;
    for (size_t v = 0; v < oA.size(); ++v) {
        std::vector<cv::Point2f> unL, unR;
        cv::undistortPoints(useL[v], unL, out.KL, out.DL);
        cv::undistortPoints(useR[v], unR, out.KR, out.DR);
        for (size_t t = 0; t < unL.size(); ++t) {
            cv::Vec4d a(unL[t].x, unL[t].y, 1.0, 1.0), b(unR[t].x, unR[t].y, 1.0, 1.0);
            cv::Vec4d ra = cv::Vec4d(R1m(0, 0) * a[0] + R1m(0, 1) * a[1] + R1m(0, 2) * a[2],
                                     R1m(1, 0) * a[0] + R1m(1, 1) * a[1] + R1m(1, 2) * a[2],
                                     R1m(2, 0) * a[0] + R1m(2, 1) * a[1] + R1m(2, 2) * a[2], 1.0);
            cv::Vec4d rb = cv::Vec4d(R2m(0, 0) * b[0] + R2m(0, 1) * b[1] + R2m(0, 2) * b[2],
                                     R2m(1, 0) * b[0] + R2m(1, 1) * b[1] + R2m(1, 2) * b[2],
                                     R2m(2, 0) * b[0] + R2m(2, 1) * b[1] + R2m(2, 2) * b[2], 1.0);
            double wl = P1m(2, 0) * ra[0] + P1m(2, 1) * ra[1] + P1m(2, 2) * ra[2] + P1m(2, 3) * ra[3];
            double wr = P2m(2, 0) * rb[0] + P2m(2, 1) * rb[1] + P2m(2, 2) * rb[2] + P2m(2, 3) * rb[3];
            double yl = (P1m(1, 0) * ra[0] + P1m(1, 1) * ra[1] + P1m(1, 2) * ra[2] + P1m(1, 3) * ra[3]) / wl;
            double yr = (P2m(1, 0) * rb[0] + P2m(1, 1) * rb[1] + P2m(1, 2) * rb[2] + P2m(1, 3) * rb[3]) / wr;
            double e = std::abs(yl - yr);
            sum += e; ++cnt;
            out.epipolarMax = std::max(out.epipolarMax, e);
        }
    }
    out.epipolarMean = cnt ? sum / cnt : 0;

    // —— 温度表 ×4（内参左右各一＋外参＋矫正；网格＝cfg 温表口径，厂家现役 61 档）——
    calib::CameraIntrinsics ci;
    ci.fx = out.KL.at<double>(0, 0); ci.fy = out.KL.at<double>(1, 1);
    ci.cx = out.KL.at<double>(0, 2); ci.cy = out.KL.at<double>(1, 2);
    ci.referenceTemp = cfg.refTemp;
    calib::IntrinsicCompensateCPUParams ip;
    ip.tempStep = cfg.tempStep;
    ip.tempRangeMin = -cfg.tempHalfRange;   // 相对偏移（算子语义：tMin = refTemp + min）
    ip.tempRangeMax = cfg.tempHalfRange;
    calib::IntrinsicCompensateCPU icOp(ip);
    out.tempIntrinsic = icOp.Execute(ci);
    if (!out.tempIntrinsic.success) { out.message = "5-1 fail"; return out; }
    {   // 右相机内参温表（厂家档 intrinsicTempTableR——261128 并入增补）
        calib::CameraIntrinsics ciR;
        ciR.fx = out.KR.at<double>(0, 0); ciR.fy = out.KR.at<double>(1, 1);
        ciR.cx = out.KR.at<double>(0, 2); ciR.cy = out.KR.at<double>(1, 2);
        ciR.referenceTemp = cfg.refTemp;
        calib::IntrinsicCompensateCPU icOpR(ip);
        out.tempIntrinsicR = icOpR.Execute(ciR);
        if (!out.tempIntrinsicR.success) { out.message = "5-1 fail (R)"; return out; }
    }

    calib::CameraExtrinsics ce;
    for (int i = 0; i < 9; ++i) ce.R[i] = out.R.at<double>(i / 3, i % 3);
    for (int i = 0; i < 3; ++i) ce.T[i] = out.T.at<double>(i);
    ce.referenceTemp = cfg.refTemp;
    calib::ExtrinsicCompensateCPUParams xp;
    xp.tempStep = cfg.tempStep;
    xp.tempRangeMin = ip.tempRangeMin;
    xp.tempRangeMax = ip.tempRangeMax;
    calib::ExtrinsicCompensateCPU ecOp(xp);
    out.tempExtrinsic = ecOp.Execute(ce);
    if (!out.tempExtrinsic.success) { out.message = "5-2 fail"; return out; }

    calib::StereoRectifyTempTableParams tp;
    tp.cameraMatrixL = out.KL; tp.distCoeffsL = out.DL;
    tp.cameraMatrixR = out.KR; tp.distCoeffsR = out.DR;
    tp.imageSize = cfg.imageSize;
    tp.R = out.R; tp.T = out.T;
    tp.referenceTemp = cfg.refTemp;   // 261128：与内参/外参温表同参考温——漏传致温表生成器拒绝
    //（"reference temp mismatch (rectify 25C, laser 22.5C)"）
    tp.tempStep = cfg.tempStep;
    tp.tempRangeMin = ip.tempRangeMin;
    tp.tempRangeMax = ip.tempRangeMax;
    tp.flags = cv::CALIB_ZERO_DISPARITY;
    tp.alpha = cfg.rectAlpha;   // 与主矫正同口径（厂家 α=1）——261128：沙盒未设致温表矫正
    // 档有效区域与主矫正不一致（温表生成 invalid roi 的根因之一）
    calib::StereoRectifyTempTableCpu ttOp(tp);
    out.tempRectify = ttOp.Execute();
    if (!out.tempRectify.success) { out.message = "3-5 fail"; return out; }

    out.success = true;
    out.message = "camera chain ok";
    return out;
}

}  // namespace scal
