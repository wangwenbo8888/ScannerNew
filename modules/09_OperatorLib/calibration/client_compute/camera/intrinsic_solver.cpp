// 261128 并入自沙盒 sandbox/sandbox_client_calib/src/camera/intrinsic_solver.cpp（客户端标定计算链并入主仓 09：
// 算法与沙盒一致，仅 include 路径/命名空间适配。此后以主仓为准——沙盒 C++ 计算链冻结）
// =============================================================================
// intrinsic_solver.cpp -- B2 实现（包裹 F#1 intrinsic_calib 拷贝算子）
// =============================================================================
#include "intrinsic_solver.h"

#include "intrinsic_calib_cpu.h"

#include <opencv2/calib3d.hpp>

#include <algorithm>
#include <cmath>
#include <numeric>

namespace calib {
namespace camera {

namespace {

IntrinsicCalibParams makeOpParams(const BoardDef& b, const SolverParams& p) {
    IntrinsicCalibParams op;
    op.chessboard_width = b.cols;      // cols（行主序 x 方向）
    op.chessboard_height = b.rows;     // rows
    op.square_size_mm = b.spacingMm;
    op.image_width = p.imageSize.width;
    op.image_height = p.imageSize.height;
    op.use_calibrateCameraRO = false;  // A-04：恒 false（params.useRO 仅记录）
    op.calib_flags = p.calibFlags;
    op.temperature_coeff = 0.0;        // S-2：膨胀显式关
    op.plate_temp = 20.0;
    op.reproj_error_threshold = 0.012;
    return op;
}

// 单次 calibrateCamera（可选初值注入：CALIB_USE_INTRINSIC_GUESS）
bool calibrateOnce(const BoardDef& board, const SolverParams& p,
                   const std::vector<std::vector<cv::Point2f>>& views,
                   const std::vector<int>& viewIds, cv::Mat& K, cv::Mat& D,
                   std::vector<cv::Mat>& rvecs, std::vector<cv::Mat>& tvecs,
                   double& rms, std::vector<double>& perView) {
    std::vector<std::vector<cv::Point2f>> sel;
    sel.reserve(viewIds.size());
    for (int id : viewIds) sel.push_back(views[static_cast<size_t>(id)]);
    IntrinsicCalibParams op = makeOpParams(board, p);
    if (p.haveInitialGuess) {
        op.calib_flags |= cv::CALIB_USE_INTRINSIC_GUESS;
        // 初值经 op 传入（构造带初值的临时 K/D 由算子接口限制，改为直接调用
        // cv::calibrateCamera 同参路径，保持与算子参数完全一致）
        cv::Mat Km(3, 3, CV_64F);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) Km.at<double>(i, j) = p.initialK(i, j);
        cv::Mat Dm = cv::Mat::zeros(1, 5, CV_64F);
        for (size_t i = 0; i < p.initialD.size() && i < 5; ++i)
            Dm.at<double>(static_cast<int>(i)) = p.initialD[i];
        std::vector<std::vector<cv::Point3f>> obj(sel.size(), board.boardPoints3D());
        rms = cv::calibrateCamera(obj, sel, cv::Size(op.image_width, op.image_height), Km, Dm,
                                  rvecs, tvecs, op.calib_flags);
        K = Km.clone();
        D = Dm.clone();
    } else {
        IntrinsicCalibCPU run(op);
        MonocularCalibResult r;
        if (!run.Execute(sel, r) || !r.success) return false;
        K = r.camera_matrix.clone();
        D = r.dist_coeffs.clone();
        rvecs = std::move(r.rvecs);
        tvecs = std::move(r.tvecs);
        rms = r.rms_error;
    }
    // per-view 残差（mean 距离口径，与算子 computePerViewErrors 同式）
    perView.clear();
    perView.reserve(sel.size());
    for (size_t i = 0; i < sel.size(); ++i) {
        std::vector<cv::Point2f> proj;
        cv::projectPoints(board.boardPoints3D(), rvecs[i], tvecs[i], K, D, proj);
        double e = 0;
        for (size_t j = 0; j < sel[i].size(); ++j) {
            double dx = sel[i][j].x - proj[j].x, dy = sel[i][j].y - proj[j].y;
            e += std::sqrt(dx * dx + dy * dy);
        }
        perView.push_back(e / static_cast<double>(sel[i].size()));
    }
    return true;
}

double medianOf(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

cv::Matx33d matToMatx(const cv::Mat& m) {
    cv::Matx33d o;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) o(i, j) = m.at<double>(i, j);
    return o;
}

std::vector<double> matToVec(const cv::Mat& m) {
    std::vector<double> v;
    v.reserve(m.total());
    for (int i = 0; i < m.rows; ++i)
        for (int j = 0; j < m.cols; ++j) v.push_back(m.at<double>(i, j));
    return v;
}

}  // namespace

IntrinsicSolver::IntrinsicSolver(BoardDef board, SolverParams p)
    : board_(std::move(board)), p_(std::move(p)) {
    board_.validate();
}

SolverResult IntrinsicSolver::solve(const std::vector<std::vector<cv::Point2f>>& views) {
    SolverResult res;
    const int n = static_cast<int>(views.size());
    if (n < p_.minViews) {
        res.message = "views < minViews";
        return res;
    }
    std::vector<int> alive(n);
    std::iota(alive.begin(), alive.end(), 0);

    cv::Mat K, D;
    std::vector<cv::Mat> rvecs, tvecs;
    std::vector<double> perView;
    // ---- B2a：原始系椭圆中心 → calibrateCamera ------------------------------
    if (!calibrateOnce(board_, p_, views, alive, K, D, rvecs, tvecs, res.rms, perView)) {
        res.message = "B2a calibrateCamera failed";
        return res;
    }
    res.diag.fxPerRound.push_back(K.at<double>(0, 0));
    // 原始观测只读：每轮补偿一律从 raw 重算（防累次叠加过校正——
    // δ 每轮以当前 K/D/位姿 施加于 raw，收敛即稳定）

    // 观测的工作副本（补偿后更新）
    std::vector<std::vector<cv::Point2f>> work = views;
    // 剔除一轮：残差>max(3×中位,0.5px) 剔最差 ≤maxRejectPerRound 个；
    // 剔除后 <minViews 即停（§4.1）。alive/rvecs/tvecs/perView 同步维护（F-RISK-4）。
    auto rejectWorst = [&]() -> int {
        if (!p_.perViewRejectEnabled) return 0;
        double med = medianOf(perView);
        double thr = std::max(p_.rejectMedianFactor * med, p_.rejectFloorPx);
        std::vector<std::pair<double, size_t>> over;  // (residual, alive 下标)
        for (size_t i = 0; i < perView.size(); ++i)
            if (perView[i] > thr) over.emplace_back(perView[i], i);
        if (over.empty()) return 0;
        std::sort(over.begin(), over.end(),
                  [](auto& a, auto& b) { return a.first > b.first; });
        std::vector<size_t> drop;  // alive 下标（升序删除）
        int cut = 0;
        for (auto& [e, pos] : over) {
            if (cut >= p_.maxRejectPerRound) break;
            if (static_cast<int>(alive.size()) - cut <= p_.minViews) break;
            drop.push_back(pos);
            res.diag.rejectedViews.push_back(alive[pos]);
            ++cut;
        }
        if (drop.empty()) return 0;
        std::sort(drop.begin(), drop.end(), std::greater<>());
        for (size_t q : drop) {
            alive.erase(alive.begin() + static_cast<long>(q));
            rvecs.erase(rvecs.begin() + static_cast<long>(q));
            tvecs.erase(tvecs.begin() + static_cast<long>(q));
            perView.erase(perView.begin() + static_cast<long>(q));
        }
        return cut;
    };

    // ---- B2b：偏心补偿迭代（≤maxEccRounds 轮） ------------------------------
    for (int round = 1; round <= p_.maxEccRounds && p_.eccentricityEnabled; ++round) {
        if (static_cast<int>(alive.size()) < p_.minViews) break;
        // 补偿输入：当前 K/D + 存活视图位姿（F-RISK-4：剔除同步）
        std::vector<EccViewObs> evs;
        evs.reserve(alive.size());
        for (size_t i = 0; i < alive.size(); ++i) {
            EccViewObs e;
            cv::Mat rv = rvecs[i].reshape(1, 3);
            cv::Mat tv = tvecs[i].reshape(1, 3);
            e.rvec = cv::Vec3d(rv.at<double>(0), rv.at<double>(1), rv.at<double>(2));
            e.tvec = cv::Vec3d(tv.at<double>(0), tv.at<double>(1), tv.at<double>(2));
            e.observed = views[static_cast<size_t>(alive[i])];  // raw（只读）
            evs.push_back(std::move(e));
        }
        EccResult ecc = compensateEccentricity(matToMatx(K), matToVec(D), board_, evs);
        if (!ecc.success) {
            res.message = "eccentricity compensate failed";
            return res;
        }
        // 工作副本=raw−δ（每轮重建；被剔视图不同步进入）
        if (work.size() != views.size()) work = views;
        for (size_t i = 0; i < alive.size(); ++i)
            work[static_cast<size_t>(alive[i])] = ecc.corrected[i];
        res.diag.lastEccStats = ecc.stats;
        res.diag.viewsCompensated = alive;
        res.diag.eccRounds = round;

        double fxPrev = K.at<double>(0, 0), cxPrev = K.at<double>(0, 2),
               cyPrev = K.at<double>(1, 2);
        if (!calibrateOnce(board_, p_, work, alive, K, D, rvecs, tvecs, res.rms, perView)) {
            res.message = "B2b calibrateCamera failed";
            return res;
        }
        double dfx = std::abs(K.at<double>(0, 0) - fxPrev);
        double dc = std::abs(K.at<double>(0, 2) - cxPrev) + std::abs(K.at<double>(1, 2) - cyPrev);
        res.diag.fxPerRound.push_back(K.at<double>(0, 0));
        res.diag.deltaFxPerRound.push_back(dfx);
        res.diag.deltaCPerRound.push_back(dc);
        // B2d：剔除重入（嵌每轮；剔除后同步剔除位姿——上面 rvecs/tvecs 与 alive 同步维护）
        int cut = rejectWorst();
        if (cut > 0) {
            ++res.diag.rejectRounds;
            if (!calibrateOnce(board_, p_, work, alive, K, D, rvecs, tvecs, res.rms, perView)) {
                res.message = "post-reject calibrateCamera failed";
                return res;
            }
        }
        if (dfx < p_.convergeFxPx && dc < p_.convergeFxPx) {
            res.diag.converged = true;
            break;
        }
    }
    // ---- 末轮剔除扫描（补偿停止后再收敛剔除集；有界） ------------------------
    for (int sweep = 0; sweep < 8; ++sweep) {
        if (!p_.perViewRejectEnabled) break;
        double med = medianOf(perView);
        double thr = std::max(p_.rejectMedianFactor * med, p_.rejectFloorPx);
        bool any = false;
        for (double e : perView)
            if (e > thr) any = true;
        if (!any) break;
        int cut = rejectWorst();
        if (cut == 0) break;
        ++res.diag.rejectRounds;
        if (!calibrateOnce(board_, p_, work, alive, K, D, rvecs, tvecs, res.rms, perView)) {
            res.message = "sweep calibrateCamera failed";
            return res;
        }
        if (static_cast<int>(alive.size()) <= p_.minViews) break;
    }
    if (static_cast<int>(alive.size()) < p_.minViews) {
        res.message = "alive views < minViews after rejection";
        return res;
    }
    // ---- 产出 ----------------------------------------------------------------
    res.success = true;
    res.K = K.clone();
    res.D = D.clone();
    res.rvecs = rvecs;
    res.tvecs = tvecs;
    res.viewIds = alive;
    res.perViewErrors = perView;
    if (!res.diag.converged && p_.eccentricityEnabled)
        res.qualityFlag = 1;  // Degraded（不收敛→停上轮）
    if (res.diag.lastEccStats.p95Px > 0.5) res.qualityFlag = std::max(res.qualityFlag, 2);
    if (!res.diag.rejectedViews.empty()) res.message = "rejected views: " + std::to_string(res.diag.rejectedViews.size());
    return res;
}

}  // namespace camera
}  // namespace calib
