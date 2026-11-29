// 261128 并入自沙盒 sandbox/sandbox_client_calib/src/camera/dot_grid_mapper.cpp（客户端标定计算链并入主仓 09：
// 算法与沙盒一致，仅 include 路径/命名空间适配。此后以主仓为准——沙盒 C++ 计算链冻结）
// =============================================================================
// dot_grid_mapper.cpp -- B1 实现（R4A §3.2 六步算法）
//
//   1 格基估计（近邻向量角度直方图聚主方向对；pitch=间距中位数，容差 5%）
//   2 行列指派（质心原点格基坐标系最近格点，容差 0.3×pitch；缺失格=空洞）
//   3 候选枚举（k∈{0..3} 整格 90° 旋转；cols≠rows 时维度过滤 90°/270°）
//   4 roll 主判据（候选 solvePnP → score=angle(R_k,R_target)，margin≥30°）
//   5 planeRMS 降级为 L/R 一致性辅助（planeRmsLr，链层调用）
//   6 会话约定锁定 g₀（不一致→g₀ 强制重排＋Warning；失败→剔除）
// =============================================================================
#include "dot_grid_mapper.h"

#include <opencv2/calib3d.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <set>

namespace calib {
namespace camera {

const char* gridRejectReasonName(GridRejectReason r) {
    switch (r) {
        case GridRejectReason::None: return "none";
        case GridRejectReason::TooFewPoints: return "too-few-points";
        case GridRejectReason::PitchMismatch: return "pitch-mismatch";
        case GridRejectReason::OffGrid: return "off-grid";
        case GridRejectReason::DuplicateCell: return "duplicate-cell";
        case GridRejectReason::Ambiguous: return "ambiguous";
        case GridRejectReason::AllDimFiltered: return "all-dim-filtered";
        case GridRejectReason::Incomplete: return "incomplete";
        case GridRejectReason::LowFill: return "low-fill";
        case GridRejectReason::TargetInconsistent: return "target-inconsistent";
    }
    return "?";
}

namespace {

// 平面 PnP 候选姿态（IPPE 双解＋ITERATIVE 解，去重）——平面目标二义性
// （twofold ambiguity）两解重投影均优，roll 打分必须双解都计入取 min。
std::vector<cv::Matx33d> pnpPoseCandidates(const std::vector<cv::Point3f>& obj,
                                           const std::vector<cv::Point2f>& img,
                                           const cv::Matx33d& K, const std::vector<double>& D) {
    std::vector<cv::Matx33d> out;
    cv::Mat Km(K);
    cv::Mat Dm = cv::Mat::zeros(1, 5, CV_64F);
    if (!D.empty()) {
        Dm = cv::Mat(1, static_cast<int>(D.size()), CV_64F);
        for (size_t i = 0; i < D.size(); ++i) Dm.at<double>(static_cast<int>(i)) = D[i];
    }
    // 归一化去畸变（IPPE 不含畸变；归一化系 K=I）
    std::vector<cv::Point2f> und;
    cv::undistortPoints(img, und, Km, Dm);
    cv::Mat I = cv::Mat::eye(3, 3, CV_64F);
    bool added = false;
    {
        std::vector<cv::Mat> rv, tv;
        std::vector<double> repErr;
        try {
            cv::solvePnPGeneric(obj, und, I, cv::noArray(), rv, tv, false, cv::SOLVEPNP_IPPE,
                                cv::noArray(), cv::noArray(), repErr);
            // 平面二义性：只保留与主解重投影误差同量级的次解（真二义）；
            // 误差显著更大的次解（镜像板/陈旧目标匹配洞）不得参与打分——
            // 否则方阵板的镜像指派可借次解冒充目标一致（N-U10b⑤ 场景）。
            double eMin = 1e300;
            for (double e : repErr) eMin = std::min(eMin, e);
            for (size_t s = 0; s < rv.size(); ++s) {
                double e = s < repErr.size() ? repErr[s] : eMin;
                if (e > 4.0 * eMin + 1e-9) continue;
                cv::Mat Rm;
                cv::Rodrigues(rv[s], Rm);
                cv::Matx33d Rx;
                for (int i = 0; i < 3; ++i)
                    for (int j = 0; j < 3; ++j) Rx(i, j) = Rm.at<double>(i, j);
                out.push_back(Rx);
                added = true;
            }
        } catch (const cv::Exception&) {
        }
    }
    // ITERATIVE（含畸变全模型）补充（与 IPPE 解重复时由打分 min 自然吸收）
    {
        cv::Mat rvec, tvec;
        try {
            if (cv::solvePnP(obj, img, Km, Dm, rvec, tvec)) {
                std::vector<cv::Point2f> proj;
                cv::projectPoints(obj, rvec, tvec, Km, Dm, proj);
                double e = 0;
                for (size_t i = 0; i < img.size(); ++i) {
                    double dx = img[i].x - proj[i].x, dy = img[i].y - proj[i].y;
                    e = std::max(e, std::sqrt(dx * dx + dy * dy));
                }
                if (e < 5.0) {
                    cv::Mat Rm;
                    cv::Rodrigues(rvec, Rm);
                    cv::Matx33d Rx;
                    for (int i = 0; i < 3; ++i)
                        for (int j = 0; j < 3; ++j) Rx(i, j) = Rm.at<double>(i, j);
                    out.push_back(Rx);
                    added = true;
                }
            }
        } catch (const cv::Exception&) {
        }
    }
    if (!added) {
        // 最后回退：IPPE 单位系直接（已无畸变）
        std::vector<cv::Point2f> imgU;
        for (auto& u : und)
            imgU.emplace_back(static_cast<float>(u.x), static_cast<float>(u.y));
        try {
            cv::Mat rvec, tvec;
            if (cv::solvePnP(obj, imgU, I, cv::noArray(), rvec, tvec, false, cv::SOLVEPNP_IPPE)) {
                cv::Mat Rm;
                cv::Rodrigues(rvec, Rm);
                cv::Matx33d Rx;
                for (int i = 0; i < 3; ++i)
                    for (int j = 0; j < 3; ++j) Rx(i, j) = Rm.at<double>(i, j);
                out.push_back(Rx);
            }
        } catch (const cv::Exception&) {
        }
    }
    return out;
}

struct LatticeFit {
    bool ok = false;
    std::string reason;
    double theta1 = 0.0;        // 主方向角（弧度）
    double pitchEst = 0.0;      // 近邻间距中位（诊断口径）
    bool jFlipped = false;      // 手性统一时翻转了 j（v 轴等效取反）
    cv::Point2d origin;         // 质心
    cv::Point2d phase{0, 0};    // 格相位（质心相对最近格点的恒定偏移）
    cv::Point2d u, v;           // 单位格基（v≈u 旋转 +90°）
    std::vector<cv::Point2i> cells;
    std::vector<cv::Point2d> frac;   // H⁻¹ 空间连续格坐标（诊断）
    double maxResid = 0.0;           // pitch 单位（H 空间）
};

// 格基估计＋单应精化指派：
//   ①近邻向量角度直方图聚主方向对（θ₁，θ₂≈θ₁+90°）＋间距中位（诊断）；
//   ②仿射粗指派（质心原点，容差 0.25 pitch）——只取中心低畸变区；
//   ③粗对应→cv::findHomography（格坐标→像素；平面网格透视=精确单应）；
//   ④全点在 H⁻¹ 空间重指派（残差 0.3 pitch；均匀格假设在 H 空间严格成立）。
LatticeFit fitLattice(const std::vector<cv::Point2d>& pts, double assignTol) {
    LatticeFit f;
    const size_t n = pts.size();
    std::vector<cv::Point2d> dirs;
    dirs.reserve(n * 6);
    std::vector<double> allLen;
    allLen.reserve(n * 6);
    for (size_t i = 0; i < n; ++i) {
        std::vector<std::pair<double, size_t>> nn;
        nn.reserve(n);
        for (size_t j = 0; j < n; ++j) {
            if (i == j) continue;
            double dx = pts[j].x - pts[i].x, dy = pts[j].y - pts[i].y;
            nn.emplace_back(dx * dx + dy * dy, j);
        }
        std::sort(nn.begin(), nn.end());
        for (int k = 0; k < 6 && k < static_cast<int>(nn.size()); ++k) {
            cv::Point2d d(pts[nn[k].second].x - pts[i].x, pts[nn[k].second].y - pts[i].y);
            if (d.x == 0 && d.y == 0) {  // 复制点（同坐标两点）
                f.reason = "duplicate";
                return f;
            }
            dirs.push_back(d);
            allLen.push_back(std::hypot(d.x, d.y));
        }
    }
    // 长度过滤：只留基本格步向量做角度直方图（对角向量 1.41× 更长——透视使
    // 轴向峰跨 bin 展开时，集中的对角峰会冒充主方向；按 Q1 长度截断排除）
    std::sort(allLen.begin(), allLen.end());
    const double q1 = allLen[allLen.size() / 4];
    std::vector<cv::Point2d> axisDirs;
    axisDirs.reserve(dirs.size());
    for (auto& d : dirs)
        if (std::hypot(d.x, d.y) <= 1.25 * q1) axisDirs.push_back(d);
    // ---- 角度直方图（[0,π) 720 bin） ----------------------------------------
    constexpr int NB = 720;
    std::vector<double> hist(NB, 0.0);
    for (auto& d : axisDirs) {
        double a = std::atan2(d.y, d.x);
        if (a < 0) a += CV_PI;
        if (a >= CV_PI) a -= CV_PI;
        int b = static_cast<int>(a / CV_PI * NB);
        b = std::max(0, std::min(NB - 1, b));
        hist[b] += 1.0;
    }
    int best = 0;
    double bestV = -1;
    for (int b = 0; b < NB; ++b) {
        double v = hist[b] + 0.5 * (hist[(b + NB - 1) % NB] + hist[(b + 1) % NB]);
        if (v > bestV) {
            bestV = v;
            best = b;
        }
    }
    const double th1 = (best + 0.5) / NB * CV_PI;
    double th2 = th1 + CV_PI * 0.5;
    {
        double target = th1 + CV_PI * 0.5;
        if (target >= CV_PI) target -= CV_PI;
        int b0 = static_cast<int>(target / CV_PI * NB);
        int bPeak1 = best;  // 主峰 bin（避开其峰肩；不得排除正交点本身——
        // 方阵/低倾角时两轴恰 ~90°，真次峰就在正交处）
        double bv = -1;
        int bb = b0;
        for (int off = -50; off <= 50; ++off) {
            int b = (b0 + off + NB) % NB;
            int dPeak1 = std::min(std::abs(b - bPeak1), NB - std::abs(b - bPeak1));
            if (dPeak1 < 12) continue;  // 主峰 ±3° 肩部
            if (hist[b] > bv) {
                bv = hist[b];
                bb = b;
            }
        }
        if (bv > 0) th2 = (bb + 0.5) / NB * CV_PI;
    }
    // ---- 间距中位（主/次方向锥内近邻长度） -----------------------------------
    auto medianLen = [&](double refTh) {
        std::vector<double> L;
        for (auto& d : dirs) {
            double a = std::atan2(d.y, d.x);
            if (a < 0) a += CV_PI;
            if (a >= CV_PI) a -= CV_PI;
            double dd = std::abs(a - refTh);
            dd = std::min(dd, CV_PI - dd);
            if (dd < 12.0 * CV_PI / 180.0) L.push_back(std::hypot(d.x, d.y));
        }
        if (L.empty()) return 0.0;
        std::sort(L.begin(), L.end());
        return L[L.size() / 2];  // 中位（透视下分布近似对称）
    };
    double p1 = medianLen(th1), p2 = medianLen(th2);
    if (p1 <= 0 || p2 <= 0) {
        f.reason = "no-basis";
        return f;
    }
    f.pitchEst = 0.5 * (p1 + p2);
    f.theta1 = th1;
    f.u = cv::Point2d(std::cos(th1), std::sin(th1));
    f.v = cv::Point2d(std::cos(th2), std::sin(th2));
    cv::Point2d o(0, 0);
    for (auto& p : pts) o += p;
    o *= 1.0 / static_cast<double>(n);
    f.origin = o;
    // ---- 行列指派：近邻传播（局部步距＝该点近邻在各格向锥内的中位长度，
    //      透视/畸变任意变化下每步只匹配最近邻——比全局均匀格稳健） ----------
    const int K = 8;
    std::vector<std::vector<size_t>> nn(n);
    for (size_t i = 0; i < n; ++i) {
        std::vector<std::pair<double, size_t>> all;
        all.reserve(n);
        for (size_t j = 0; j < n; ++j) {
            if (i == j) continue;
            double dx = pts[j].x - pts[i].x, dy = pts[j].y - pts[i].y;
            all.emplace_back(dx * dx + dy * dy, j);
        }
        std::sort(all.begin(), all.end());
        for (int k = 0; k < K && k < static_cast<int>(all.size()); ++k)
            nn[i].push_back(all[static_cast<size_t>(k)].second);
    }
    auto localPitch = [&](size_t i, cv::Point2d dir) {
        cv::Point2d dn = dir / std::max(1e-12, std::hypot(dir.x, dir.y));
        std::vector<double> L;
        for (size_t j : nn[i]) {
            cv::Point2d d = pts[j] - pts[i];
            double len = std::hypot(d.x, d.y);
            if (len < 1e-9) continue;
            if (std::abs(d.dot(dn)) / len > 0.85) L.push_back(len);  // ±32° 锥
        }
        double t = f.pitchEst;
        if (!L.empty()) {
            // 取锥内最小长度＝基本格步（中位会被跨洞 2×pitch / 远侧 kNN 污染），
            // 并夹到 [0.65,1.35]×全局中位：跨洞向量（2·pitch）不得作为单步
            t = *std::min_element(L.begin(), L.end());
        }
        return std::min(1.35 * f.pitchEst, std::max(0.65 * f.pitchEst, t));
    };
    const cv::Point2i UNSET(INT_MIN, INT_MIN);
    std::vector<cv::Point2i> cell(n, UNSET);
    std::vector<size_t> frontier;
    {
        size_t seed = 0;
        double bd = 1e300;
        for (size_t i = 0; i < n; ++i) {
            double d = cv::norm(pts[i] - o);
            if (d < bd) {
                bd = d;
                seed = i;
            }
        }
        cell[seed] = cv::Point2i(0, 0);
        frontier.push_back(seed);
    }
    size_t head = 0;
    int assignedCount = 1;
    const double MATCH_TOL = 0.35;
    while (head < frontier.size()) {
        size_t i = frontier[head++];
        struct DirSpec {
            int di, dj;
            cv::Point2d dir;
        };
        const DirSpec dirsArr[4] = {{1, 0, f.u}, {-1, 0, f.u * -1.0}, {0, 1, f.v}, {0, -1, f.v * -1.0}};
        for (auto& ds : dirsArr) {
            cv::Point2i target = cell[i] + cv::Point2i(ds.di, ds.dj);
            double t = localPitch(i, ds.dir);
            cv::Point2d expected = pts[i] + ds.dir * t;
            int best = -1;
            double bd = MATCH_TOL * t;
            for (size_t j = 0; j < n; ++j) {
                if (!(cell[j] == UNSET)) continue;  // 只匹配未指派点
                double d = cv::norm(pts[j] - expected);
                if (d < bd) {
                    bd = d;
                    best = static_cast<int>(j);
                }
            }
            if (best >= 0) {
                cell[static_cast<size_t>(best)] = target;
                frontier.push_back(static_cast<size_t>(best));
                ++assignedCount;
            }
        }
    }    if (assignedCount < static_cast<int>(n)) {
        // 残留未指派：若与已指派点同坐标 → 复制点；否则离格/滑移/多余点
        for (size_t j = 0; j < n; ++j) {
            if (cell[j] == UNSET) {
                for (size_t i = 0; i < n; ++i) {
                    if (cell[i] == UNSET) continue;
                    if (pts[j] == pts[i]) {
                        f.reason = "duplicate";
                        return f;
                    }
                }
            }
        }
        f.reason = "off-grid(" + std::to_string(assignedCount) + "/" + std::to_string(n) + ")";
        f.cells = cell;
        return f;
    }
    // ---- 手性统一：格步向量 (û,v̂) 的 2D 叉积须与板投影轴同号 -----------------
    // 板面朝相机（倾角 <90°，R(2,2)>0）⇒ cross(x̂_img, ŷ_img)>0。估计格基的
    // (u,v) 方向逐姿态任取（θ mod π）→ 传播格可能呈镜像指派（dihedral 8 元
    // 素中 4 个反射不可由候选枚举表达）——经验叉积为负则翻转 j 归一为纯旋转。
    {
        std::map<std::pair<int, int>, size_t> cellToIdx;
        for (size_t i = 0; i < n; ++i) cellToIdx[{cell[i].x, cell[i].y}] = i;
        cv::Point2d us(0, 0), vs(0, 0);
        int nu = 0, nv = 0;
        for (auto& kv : cellToIdx) {
            auto it = cellToIdx.find({kv.first.first + 1, kv.first.second});
            if (it != cellToIdx.end()) {
                us += pts[it->second] - pts[kv.second];
                ++nu;
            }
            it = cellToIdx.find({kv.first.first, kv.first.second + 1});
            if (it != cellToIdx.end()) {
                vs += pts[it->second] - pts[kv.second];
                ++nv;
            }
        }
        if (nu > 0 && nv > 0) {
            us *= 1.0 / nu;
            vs *= 1.0 / nv;
            if (us.x * vs.y - us.y * vs.x < 0) {
                for (auto& c : cell) c.y = -c.y;
                f.jFlipped = true;
            }
        }
    }
    // ---- 单应校验/精化（格坐标→像素；全体对应 RANSAC；H 空间残差复核） ------
    {
        std::vector<cv::Point2f> objR, imgR;
        objR.reserve(n);
        imgR.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            objR.emplace_back(static_cast<float>(cell[i].x), static_cast<float>(cell[i].y));
            imgR.emplace_back(static_cast<float>(pts[i].x), static_cast<float>(pts[i].y));
        }
        cv::Mat H = cv::findHomography(objR, imgR, cv::RANSAC, 0.5);
        if (!H.empty()) {
            cv::Mat Hi = H.inv();
            auto applyH = [&](const cv::Mat& M, cv::Point2d p) {
                double w = M.at<double>(2, 0) * p.x + M.at<double>(2, 1) * p.y + M.at<double>(2, 2);
                return cv::Point2d((M.at<double>(0, 0) * p.x + M.at<double>(0, 1) * p.y +
                                    M.at<double>(0, 2)) / w,
                                   (M.at<double>(1, 0) * p.x + M.at<double>(1, 1) * p.y +
                                    M.at<double>(1, 2)) / w);
            };
            std::map<std::pair<int, int>, int> cellCount;
            f.cells.assign(n, cv::Point2i(0, 0));
            f.frac.assign(n, cv::Point2d(0, 0));
            int assigned = 0;
            for (size_t i = 0; i < n; ++i) {
                cv::Point2d q = applyH(Hi, pts[i]);
                cv::Point2i c(static_cast<int>(std::lround(q.x)), static_cast<int>(std::lround(q.y)));
                double resid = std::hypot(q.x - c.x, q.y - c.y);
                f.frac[i] = q;
                if (resid <= assignTol) {
                    f.cells[i] = c;
                    f.maxResid = std::max(f.maxResid, resid);
                    ++cellCount[{c.x, c.y}];
                    ++assigned;
                } else {
                    f.cells[i] = UNSET;
                }
            }
            if (assigned < static_cast<int>(n)) {
                f.reason = "off-grid";
                return f;
            }
            for (auto& kv : cellCount)
                if (kv.second > 1) {
                    f.reason = "duplicate";
                    return f;
                }
            f.ok = true;
            return f;
        }
    }
    // 回退：传播格直接采用（单应不可得；含重复检查）
    {
        std::map<std::pair<int, int>, int> cellCount;
        f.cells = cell;
        for (size_t i = 0; i < n; ++i) ++cellCount[{cell[i].x, cell[i].y}];
        for (auto& kv : cellCount)
            if (kv.second > 1) {
                f.reason = "duplicate";
                return f;
            }
        f.ok = true;
        return f;
    }
}

}  // namespace

DotGridMapper::DotGridMapper(BoardDef board, Params p) : board_(std::move(board)), p_(p) {
    board_.validate();
}
std::vector<cv::Matx33d> DotGridMapper::debugPnpPoseCandidates(const std::vector<cv::Point3f>& obj,
                                                               const std::vector<cv::Point2f>& img,
                                                               const cv::Matx33d& K,
                                                               const std::vector<double>& D) {
    return pnpPoseCandidates(obj, img, K, D);
}


GridMapResult DotGridMapper::map(const std::vector<cv::Point2d>& centers,
                                 const cv::Matx33d& K, const std::vector<double>& D,
                                 const std::vector<TargetPose>& targets, int targetHit) {
    GridMapResult res;
    res.scores.assign(4, std::nan(""));
    if (static_cast<int>(centers.size()) < 12) {
        res.reason = GridRejectReason::TooFewPoints;
        res.message = "centers < 12";
        return res;
    }
    // ---- 步骤 1/2：格基估计＋行列指派 ----------------------------------------
    LatticeFit lf = fitLattice(centers, p_.assignTolPitch);
    if (!lf.ok) {
        res.reason = (lf.reason == "duplicate") ? GridRejectReason::DuplicateCell
                                                : GridRejectReason::OffGrid;
        res.message = lf.reason;
        res.assignResidMaxPitch = lf.maxResid;
        return res;
    }
    res.assignResidMaxPitch = lf.maxResid;
    res.pitchEstMm = lf.pitchEst;  // 像素口径（诊断；尺度门在 PnP 后按 fx·s/tz 校验）
    // ---- 步骤 3：候选枚举（整格 90° 旋转；维度过滤） -------------------------
    // occupied lattice cells → 旋转 k 后平移至 (0,0) 原点 → board (col,row)
    int i0 = INT_MAX, i1 = INT_MIN, j0 = INT_MAX, j1 = INT_MIN;
    for (auto& c : lf.cells) {
        i0 = std::min(i0, c.x); i1 = std::max(i1, c.x);
        j0 = std::min(j0, c.y); j1 = std::max(j1, c.y);
    }
    const int A = i1 - i0 + 1, B = j1 - j0 + 1;  // 格基两维点数
    res.message += " lattice=" + std::to_string(A) + "x" + std::to_string(B) +
                   " pitch=" + std::to_string(lf.pitchEst);
    struct Cand {
        int k;
        bool dimOk;
        std::vector<int> boardIdx;  // 每个观测点的板行主序索引（-1=越界，不该发生）
    };
    std::vector<Cand> cands;
    for (int k = 0; k < 4; ++k) {
        // 旋转 k：格基坐标 (i,j) → 旋转后 (i',j')；k=1,3 交换维度
        int W, H;
        bool dimOk;
        if (k % 2 == 0) {
            dimOk = (A == board_.cols && B == board_.rows);
            W = A; H = B;
        } else {
            dimOk = (A == board_.rows && B == board_.cols);
            W = B; H = A;
        }
        Cand c;
        c.k = k;
        c.dimOk = dimOk;
        c.boardIdx.reserve(centers.size());
        for (auto& cc : lf.cells) {
            int i = cc.x - i0, j = cc.y - j0;  // 归一化 [0,A)×[0,B)
            int ip, jp;
            switch (k) {
                case 0: ip = i;          jp = j;          break;
                case 1: ip = j;          jp = (A - 1 - i); break;  // 旋转 90°：维度 (B,A)
                case 2: ip = (A - 1 - i); jp = (B - 1 - j); break;
                default: ip = (B - 1 - j); jp = i;          break;  // 旋转 270°
            }
            (void)W; (void)H;
            if (!dimOk || ip < 0 || ip >= board_.cols || jp < 0 || jp >= board_.rows) {
                c.boardIdx.push_back(-1);
            } else {
                c.boardIdx.push_back(jp * board_.cols + ip);  // 行主序
            }
        }
        cands.push_back(std::move(c));
    }
    // ---- 步骤 4：roll 主判据（IPPE 双解 PnP → score=angle(R_k,R_target)） -----
    // 消歧依据检查（N-U10b⑥：目标表未注入→显式「消歧依据不足」，禁静默几何猜）
    if (targets.empty() && targetHit < 0) {
        res.reason = GridRejectReason::Ambiguous;
        res.message = "no disambiguation basis: targets empty and no hit";
        return res;
    }
    const auto objAll = board_.boardPoints3D();
    auto scoreCand = [&](Cand& c, int& nDetected) -> double {
        std::vector<cv::Point3f> obj;
        std::vector<cv::Point2f> img;
        obj.reserve(centers.size());
        img.reserve(centers.size());
        nDetected = 0;
        for (size_t i = 0; i < centers.size(); ++i) {
            int bi = c.boardIdx[i];
            if (bi < 0) continue;
            obj.push_back(objAll[bi]);
            img.emplace_back(static_cast<float>(centers[i].x), static_cast<float>(centers[i].y));
            ++nDetected;
        }
        if (nDetected < 8) return -1.0;
        auto poses = pnpPoseCandidates(obj, img, K, D);
        if (poses.empty()) return -1.0;
        // R_target：命中目标（或全表 min）；平面二义性双解取 min score
        auto angleTo = [&](const TargetPose& tp, const cv::Matx33d& Rk) {
            cv::Matx33d Rt(tp(0, 0), tp(0, 1), tp(0, 2), tp(1, 0), tp(1, 1), tp(1, 2),
                           tp(2, 0), tp(2, 1), tp(2, 2));
            return rotationAngleDeg(Rt, Rk);
        };
        double best = 1e300;
        if (targetHit >= 0 && targetHit < static_cast<int>(targets.size())) {
            for (auto& Rk : poses)
                best = std::min(best, angleTo(targets[static_cast<size_t>(targetHit)], Rk));
        } else {
            for (auto& tp : targets)
                for (auto& Rk : poses) best = std::min(best, angleTo(tp, Rk));
        }
        return best;
    };
    int bestK = -1;
    double bestScore = 1e300, secondScore = 1e300;
    int nDet = 0;
    double fillDen = static_cast<double>(board_.pointCount());
    for (auto& c : cands) {
        if (!c.dimOk) continue;  // 维度过滤（N-U10④断言 scores[k]==NaN）
        int nd = 0;
        double s = scoreCand(c, nd);
        res.scores[static_cast<size_t>(c.k)] = s;
        if (s < 0) continue;
        if (s < bestScore) {
            secondScore = bestScore;
            bestScore = s;
            bestK = c.k;
            nDet = nd;
        } else if (s < secondScore) {
            secondScore = s;
        }
    }
    if (bestK < 0) {
        res.reason = GridRejectReason::AllDimFiltered;
        res.message = "no dimension-valid candidate";
        return res;
    }
    // ---- 尺度门（观测跨度隐含期望 pitch；透视/倾斜容忍带 [0.5,1.2]） ---------
    {
        double xmin = 1e300, xmax = -1e300, ymin = 1e300, ymax = -1e300;
        for (auto& p : centers) {
            xmin = std::min(xmin, p.x);
            xmax = std::max(xmax, p.x);
            ymin = std::min(ymin, p.y);
            ymax = std::max(ymax, p.y);
        }
        double ex = (xmax - xmin) / std::max(1, board_.cols - 1);
        double ey = (ymax - ymin) / std::max(1, board_.rows - 1);
        double expected = 0.5 * (ex + ey);
        double ratio = lf.pitchEst / expected;
        // 倾斜前缩 cos50°≈0.64＋透视近远侧 ±20% → 宽容带 [0.45,1.45]；
        // 本门只捕粗尺度错档（≥2× 尺度不符），精确口径入诊断
        if (expected > 1e-6 && (ratio < 0.45 || ratio > 1.45)) {
            res.reason = GridRejectReason::PitchMismatch;
            res.message = "pitchRatio=" + std::to_string(ratio) + " out of [0.5,1.2]";
            return res;
        }
    }
    // ---- 目标规范系 rotId（labeling-free δ 语义） -----------------------------
    // 格基 (u,v) 轴标逐姿态任取（θ mod π）——以「目标板轴的像面方向」规范系：
    // k_canon=对齐目标 x̂ 的格旋转；rotId=(bestK−k_canon) mod 4 = 指派相对目标
    // 的旋转偏移（0=与目标一致；≠0=δ 漂移）。输出有序点集仍用 bestK 实际映射。
    int kCanon = 0;
    {
        const TargetPose* tp = nullptr;
        if (targetHit >= 0 && targetHit < static_cast<int>(targets.size()))
            tp = &targets[static_cast<size_t>(targetHit)];
        if (tp) {
            auto projAxis = [&](int axis) {
                cv::Point2d d(tp->operator()(0, axis), tp->operator()(1, axis));
                double nn = std::hypot(d.x, d.y);
                return nn > 1e-12 ? d / nn : cv::Point2d(1, 0);
            };
            cv::Point2d xt = projAxis(0);
            cv::Point2d u = lf.u, v = lf.v;
            // 手性统一后的格轴（fitLattice 内翻转体现在 lf.v？——翻转作用于
            // cells 的 j，等价于 v 取反）
            cv::Point2d uu = lf.u, vv = lf.v * (lf.jFlipped ? -1.0 : 1.0);
            (void)u; (void)v;
            cv::Point2d firstAxis[4] = {uu, vv, uu * -1.0, vv * -1.0};
            double bestDot = -2;
            for (int k = 0; k < 4; ++k) {
                double d = firstAxis[k].dot(xt);
                if (d > bestDot) {
                    bestDot = d;
                    kCanon = k;
                }
            }
        }
    }
    res.rotId = (bestK - kCanon + 4) % 4;
    res.scoreDeg = bestScore;
    res.marginDeg = (secondScore < 1e299) ? secondScore - bestScore : 360.0;
    res.fillRatio = nDet / fillDen;
    // ---- 目标一致性门＋margin 并列判据 ----------------------------------------
    // 主判据=score 对目标收敛：<5° 定胜（错误指派偶然命中 <5° 概率可忽略，
    // 且平面二义性次解污染 margin——次优 score 可含真解的 flip 变体）；
    // 5°~45° 须 margin≥30°；>45° 显式拒绝（陈旧目标/装反板/δ 漂移）。
    if (bestScore > 45.0) {
        res.reason = GridRejectReason::TargetInconsistent;
        res.message += "; best score " + std::to_string(bestScore) +
                       " deg vs target (stale target / flipped board / convention drift)";
        return res;
    }
    if (bestScore >= 5.0 && res.marginDeg < p_.marginDeg) {
        res.reason = GridRejectReason::Ambiguous;
        res.message += "; margin < " + std::to_string(p_.marginDeg) + " deg";
        return res;
    }
    if (convention_ < 0) convention_ = res.rotId;  // g₀（δ 约定，期望恒 0）
    res.conventionChecked = (res.rotId == convention_);
    // ---- 输出：行主序有序点集＋检出掩码（用 bestK 实际映射；rotId 为 δ 语义） --
    res.detected.assign(board_.pointCount(), 0);
    res.ordered.assign(board_.pointCount(),
                       cv::Point2f(std::numeric_limits<float>::quiet_NaN(),
                                   std::numeric_limits<float>::quiet_NaN()));
    const auto& chosen = cands[static_cast<size_t>(bestK)];
    for (size_t i = 0; i < centers.size(); ++i) {
        int bi = chosen.boardIdx[i];
        if (bi < 0) continue;
        res.ordered[bi] = cv::Point2f(static_cast<float>(centers[i].x),
                                      static_cast<float>(centers[i].y));
        res.detected[bi] = 1;
    }
    int total = 0;
    for (auto d : res.detected) total += d;
    res.fillRatio = total / fillDen;
    // ---- 完整性/低检出处理 ---------------------------------------------------
    if (res.fillRatio < p_.fillRatioMin) {
        res.reason = GridRejectReason::LowFill;
        res.message = "fillRatio < 0.90";
        return res;
    }
    if (res.fillRatio < 1.0) {
        // 空洞化：映射成功但不进 B2（显式拒绝，原因码 incomplete）
        res.reason = GridRejectReason::Incomplete;
        res.message = "holes mapped (fillRatio<1.0), not eligible for B2";
        return res;
    }
    res.ok = true;
    return res;
}

double DotGridMapper::planeRmsLr(const std::vector<cv::Point2f>& orderedL,
                                 const std::vector<cv::Point2f>& orderedR,
                                 const cv::Matx34d& P1, const cv::Matx34d& P2) {
    // 三角化（CV_64F 齐次）→ 最小二乘平面 → RMS 距离
    cv::Mat PL(3, 4, CV_64F), PR(3, 4, CV_64F);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 4; ++j) {
            PL.at<double>(i, j) = P1(i, j);
            PR.at<double>(i, j) = P2(i, j);
        }
    std::vector<cv::Point3d> X;
    X.reserve(orderedL.size());
    for (size_t i = 0; i < orderedL.size(); ++i) {
        if (std::isnan(orderedL[i].x) || std::isnan(orderedR[i].x)) continue;
        cv::Mat A(4, 4, CV_64F);
        for (int r = 0; r < 4; ++r) {
            A.at<double>(0, r) = orderedL[i].y * PL.at<double>(2, r) - PL.at<double>(1, r);
            A.at<double>(1, r) = PL.at<double>(0, r) - orderedL[i].x * PL.at<double>(2, r);
            A.at<double>(2, r) = orderedR[i].y * PR.at<double>(2, r) - PR.at<double>(1, r);
            A.at<double>(3, r) = PR.at<double>(0, r) - orderedR[i].x * PR.at<double>(2, r);
        }
        for (int r = 0; r < 4; ++r) {
            A.at<double>(0, 3) = orderedL[i].y * PL.at<double>(2, 3) - PL.at<double>(1, 3);
            A.at<double>(1, 3) = PL.at<double>(0, 3) - orderedL[i].x * PL.at<double>(2, 3);
            A.at<double>(2, 3) = orderedR[i].y * PR.at<double>(2, 3) - PR.at<double>(1, 3);
            A.at<double>(3, 3) = PR.at<double>(0, 3) - orderedR[i].x * PR.at<double>(2, 3);
        }
        cv::Mat x4;
        cv::SVD::solveZ(A, x4);
        double w = x4.at<double>(3);
        if (std::abs(w) < 1e-12) continue;
        X.emplace_back(x4.at<double>(0) / w, x4.at<double>(1) / w, x4.at<double>(2) / w);
    }
    if (X.size() < 6) return -1.0;
    cv::Point3d c(0, 0, 0);
    for (auto& p : X) c += p;
    c *= 1.0 / X.size();
    cv::Matx33d S(0, 0, 0, 0, 0, 0, 0, 0, 0);
    for (auto& p : X) {
        cv::Point3d d = p - c;
        S(0, 0) += d.x * d.x; S(0, 1) += d.x * d.y; S(0, 2) += d.x * d.z;
        S(1, 0) += d.x * d.y; S(1, 1) += d.y * d.y; S(1, 2) += d.y * d.z;
        S(2, 0) += d.x * d.z; S(2, 1) += d.y * d.z; S(2, 2) += d.z * d.z;
    }
    cv::Mat eval, evec;
    cv::eigen(S, eval, evec);
    cv::Vec3d n(evec.at<double>(2, 0), evec.at<double>(2, 1), evec.at<double>(2, 2));
    double rms = 0;
    for (auto& p : X) {
        cv::Point3d d = p - c;
        double dist = std::abs(d.x * n(0) + d.y * n(1) + d.z * n(2));
        rms += dist * dist;
    }
    return std::sqrt(rms / X.size());
}

}  // namespace camera
}  // namespace calib
