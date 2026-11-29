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
#include "dot_detector.h"     // 261123 refineDotCenters（亚像素细化）
// R6批4：相机三件接线（factory 主程序在用算子；useFactoryKernels=false 回退裸调）
#include "extrinsic_calib_cpu.h"
#include "intrinsic_calib_cpu.h"
#include "stereo_rectify_cpu.h"

namespace scal {
namespace {

// —— R6批4 单目内参双路由 ——
// 默认 factory #1 IntrinsicCalibCPU（camera_calib.exe 在用）。物点坐标系适配：
// 算子内部物点为角点原点 (j·s, i·s)（行主序，序与 BoardSpec::allDots 对齐），
// 沙盒链内物点/真值为板中心原点——tvecs 输出统一换算 t' = t + R·t0
// （t0=((cols-1)/2·s, (rows-1)/2·s, 0)，K/D/rvecs 与物点平移无关零换算）。
// 参数口径：use_calibrateCameraRO=false（对齐原 calibrateCamera 行为）、
// temperature_coeff=0（物点热膨胀由链内口径统一，勿再膨胀）。
double calibMono(const std::vector<std::vector<cv::Point3f>>& obj,
                 const std::vector<std::vector<cv::Point2f>>& img,
                 const cv::Size& size, cv::Mat& K, cv::Mat& D,
                 std::vector<cv::Mat>& rvecs, std::vector<cv::Mat>& tvecs,
                 const scal::BoardSpec& board, bool useFactory) {
    if (!useFactory) {
        K = cv::Mat::eye(3, 3, CV_64F);
        K.at<double>(0, 0) = 1600; K.at<double>(1, 1) = 1600;
        D = cv::Mat::zeros(5, 1, CV_64F);
        rvecs.clear(); tvecs.clear();
        return cv::calibrateCamera(obj, img, size, K, D, rvecs, tvecs,
                                   0, cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 100, 1e-12));
    }
    calib::IntrinsicCalibParams p;
    p.chessboard_width = board.cols;
    p.chessboard_height = board.rows;
    p.square_size_mm = board.pitchMm;
    p.image_width = size.width;
    p.image_height = size.height;
    p.use_calibrateCameraRO = false;
    p.temperature_coeff = 0.0;
    p.plate_temp = 20.0;
    calib::IntrinsicCalibCPU op(p);
    calib::MonocularCalibResult r;
    if (!op.Execute(img, r) || !r.success)
        throw std::runtime_error("IntrinsicCalibCPU: " + r.message);
    // 算子内部 filterValidFrames 若剔除视图（点数≠totalCorners/NaN）则 rvecs 序
    // 与输入视图错位——B1 已保证全 88 点视图，此处断言防口径漂移
    if ((int)r.rvecs.size() != (int)img.size())
        throw std::runtime_error("IntrinsicCalibCPU: valid frames " +
                                 std::to_string(r.rvecs.size()) + " != input " +
                                 std::to_string(img.size()));
    K = r.camera_matrix.clone();
    D = r.dist_coeffs.clone();
    rvecs = r.rvecs;
    tvecs = r.tvecs;
    const double tx0 = (board.cols - 1) * 0.5 * board.pitchMm;
    const double ty0 = (board.rows - 1) * 0.5 * board.pitchMm;
    for (size_t k = 0; k < tvecs.size(); ++k) {
        cv::Mat Rm;
        cv::Rodrigues(rvecs[k], Rm);
        tvecs[k] = tvecs[k].clone() +
                   Rm * (cv::Mat_<double>(3, 1) << tx0, ty0, 0.0);
    }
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
    std::vector<std::vector<cv::Point3f>> objAll;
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
                // 改用 numberBoard 编号＋blob 质心直通（精度降为 ~0.2-0.5px，可用优先）
                std::vector<cv::Point2f> ctrL = vd.centersL, ctrR = vd.centersR;
                if (!mL.success) {
                    mL = mapDotsToBoardByNumbering(nrL, board);
                    if (mL.success) {
                        ctrL.clear();
                        for (const auto& nd : nrL.dots) ctrL.push_back(nd.center);
                        ++out.anchorDirectViews;
                    }
                }
                if (!mR.success) {
                    mR = mapDotsToBoardByNumbering(nrR, board);
                    if (mR.success) {
                        ctrR.clear();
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
                if (!ctrL.empty() && ctrL.size() == mL.boardIdx.size())
                    ctrOverrideL[v] = ctrL;   // 直通中心（blob 质心）——后续环节消费
                if (!ctrR.empty() && ctrR.size() == mR.boardIdx.size())
                    ctrOverrideR[v] = ctrR;

                // 261123 亚像素细化：blob 质心（~0.3-0.5px）→ 局部 Otsu＋轮廓＋椭圆
                // 拟合（~0.1px）。用 numberBoard 标记帧＋估算半径对两侧各自细化。
                {
                    // 半径估算：spec.dotRadiusMm × fx / distMm（取 K0 焦距＋站距离）
                    const double fxL = K0L(0, 0) > 100 ? K0L(0, 0) : 1836.0;
                    const double fxR = K0R(0, 0) > 100 ? K0R(0, 0) : 1836.0;
                    const double dist = 400.0;   // 缺省（够准——半径 ±20% 不影响 ROI）
                    const double rL = board.dotRadiusMm * fxL / dist;
                    const double rR = board.dotRadiusMm * fxR / dist;
                    if (!vd.markerGrayL.empty())
                        ctrOverrideL[v] = scal::refineDotCenters(
                            vd.markerGrayL, ctrOverrideL[v].empty() ? vd.centersL : ctrOverrideL[v], rL);
                    if (!vd.markerGrayR.empty())
                        ctrOverrideR[v] = scal::refineDotCenters(
                            vd.markerGrayR, ctrOverrideR[v].empty() ? vd.centersR : ctrOverrideR[v], rR);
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
        std::vector<cv::Point3f> objV;
        std::vector<cv::Point2f> iL, iR;
        for (size_t b = 0; b < objTpl.size(); ++b)
            if (posL[b] >= 0 && posR[b] >= 0) {
                objV.push_back(objTpl[b]);
                iL.push_back(effL[(size_t)posL[b]]);
                iR.push_back(effR[(size_t)posR[b]]);
            }
        if (objV.size() < needDots) {
            ++out.mapFailViews;
            out.anchorRejectNotes.push_back("站#" + std::to_string(vd.poseId) +
                " L/R 共同点交集不足 " + std::to_string(objV.size()) +
                " (need=" + std::to_string(needDots) + ")");
            continue;
        }   // 交集不足
        viewIdx.push_back((int)v);
        objAll.push_back(objV);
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
    std::vector<std::vector<cv::Point3f>> oA;
    auto gatherObj = [&]() {
        oA.clear();
        for (int i : alive) oA.push_back(objAll[i]);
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
            out.rmsL = calibMono(oA, useL, cfg.imageSize, out.KL, out.DL, out.rvecsL, out.tvecsL, board, cfg.useFactoryKernels);
            out.rmsR = calibMono(oA, useR, cfg.imageSize, out.KR, out.DR, out.rvecsR, out.tvecsR, board, cfg.useFactoryKernels);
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
            out.rmsL = calibMono(oA, useL, cfg.imageSize, out.KL, out.DL, out.rvecsL, out.tvecsL, board, cfg.useFactoryKernels);
            out.rmsR = calibMono(oA, useR, cfg.imageSize, out.KR, out.DR, out.rvecsR, out.tvecsR, board, cfg.useFactoryKernels);
        }
        // 逐姿态剔除判据：立体重投影一致性（单目自洽会吸收均匀偏置；L→R 交叉验证暴露单侧坏视图）
        // 注：此评分路径为沙盒自研判据（非产物路径），保留裸调 cv::stereoCalibrate
        // ——R6批4 池原则适用于产物内核，评分器直连 per-view 残差不换算子。
        cv::Mat Esb, Fsb, KLc2 = out.KL.clone(), DLc2 = out.DL.clone(), KRc2 = out.KR.clone(), DRc2 = out.DR.clone();
        cv::Mat Rs, Ts;
        cv::stereoCalibrate(oA, baseL, baseR, KLc2, DLc2, KRc2, DRc2, cfg.imageSize, Rs, Ts, Esb, Fsb,
                            cv::CALIB_FIX_INTRINSIC | cv::CALIB_ZERO_DISPARITY,
                            cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 100, 1e-10));
        std::vector<double> vr(alive.size(), 0.0);
        {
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
    cv::Mat E, F;
    if (cfg.useFactoryKernels) {
        // —— R6批4：factory #2 ExtrinsicCalibCpu（camera_calib.exe 在用）——
        // flags 行为差登记：算子硬编码 CALIB_FIX_INTRINSIC|CALIB_USE_LU＋
        // TC(100,1e-6)，无 CALIB_ZERO_DISPARITY（Ty 可非零）、params.flags 该
        // 路径不生效——厂池口径优先；Ty 超阈时 m67 门禁会亮再议。
        calib::ExtrinsicCalibCpuParams ep;
        ep.leftPointsPerView = useL;
        ep.rightPointsPerView = useR;
        ep.objectPoints = oA.front();
        ep.imageSize = cfg.imageSize;
        ep.patternSize = cv::Size(board.cols, board.rows);
        ep.squareSize = (float)board.pitchMm;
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
