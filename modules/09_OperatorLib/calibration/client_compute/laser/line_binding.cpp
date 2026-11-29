// line_binding.cpp -- 激光线身份绑定实现（261128；设计见 line_binding.h）
//   ① 左右配对＝板平面判据（沙盒 laser_lines_extract.py pair_eval 的 C++ 移植）
//   ② 平面 RANSAC 绑定＝沙盒 laser_lines_bind.py 的 C++ 移植（判据同值）
#include "laser/line_binding.h"

#include <opencv2/calib3d.hpp>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <set>

namespace calib {
namespace laser {

namespace {

// ---------------------------------------------------------------------------
// ① 左右配对（板平面判据）
// ---------------------------------------------------------------------------
struct RowPoints {
    std::vector<int> rows;      // 行号升序（row = round(v / rowStep)）
    std::vector<float> u, v;    // 矫正系坐标
    double meanU = 0.0;
};

// 原始畸变系点 → 矫正系（P 原样：P2(0,3) 含基线平移，视差 d = uL − uR ≥ 0）→ 行栅格
RowPoints toRows(const LineSegment2D& s, const cv::Mat& K, const cv::Mat& D,
                 const cv::Mat& R, const cv::Mat& P, double rowStep) {
    RowPoints rp;
    if (s.pts.size() < 2) return rp;
    if (!D.empty() && D.total() < 4) return rp;   // undistortPoints 需 4/5/8/12/14 系数
    std::vector<cv::Point2f> und;
    cv::undistortPoints(s.pts, und, K, D, R, P);
    struct RV {
        int row;
        float u, v;
    };
    std::vector<RV> tmp;
    tmp.reserve(und.size());
    double sum = 0.0;
    for (const auto& q : und) {
        tmp.push_back(RV{static_cast<int>(std::llround(q.y / rowStep)), q.x, q.y});
        sum += q.x;
    }
    std::sort(tmp.begin(), tmp.end(), [](const RV& a, const RV& b) {
        return a.row != b.row ? a.row < b.row : a.u < b.u;
    });
    rp.rows.reserve(tmp.size());
    rp.u.reserve(tmp.size());
    rp.v.reserve(tmp.size());
    for (const auto& t : tmp) {
        rp.rows.push_back(t.row);
        rp.u.push_back(t.u);
        rp.v.push_back(t.v);
    }
    rp.meanU = und.empty() ? 0.0 : sum / static_cast<double>(und.size());
    return rp;
}

struct RectGeom {
    double fx = 1, fy = 1, cx = 0, cy = 0, fxB = 1;   // fxB = fx·基线（视差×深度＝常数）
};

// 矫正左相机系三角化：Z = fx·B / d
inline cv::Vec3d triangulateRect(double u, double v, double d, const RectGeom& g) {
    const double Z = g.fxB / d;
    return cv::Vec3d((u - g.cx) / g.fx * Z, (v - g.cy) / g.fy * Z, Z);
}

struct PairCand {
    double rms;              // 内点到板平面离面距离 RMS（升序优先）
    int inliers, tested, i, j;
};

// 一对候选的板平面检验：逐左点，右线段同行（±rowTol）内取"视差落窗且离板平面最近"的点
bool evalPair(const RowPoints& L, const RowPoints& R, const RectGeom& g, const BoardPlane& plane,
              const BindParams& p, float dMin, float dMax, PairCand& out) {
    int tested = 0, inl = 0;
    double s2 = 0.0;
    size_t j0 = 0;
    for (size_t i = 0; i < L.rows.size(); ++i) {
        const int r = L.rows[i];
        while (j0 < R.rows.size() && R.rows[j0] < r - p.pairRowTol) ++j0;
        double bestE = 1e300;
        bool any = false;
        for (size_t j = j0; j < R.rows.size() && R.rows[j] <= r + p.pairRowTol; ++j) {
            const float d = L.u[i] - R.u[j];
            if (d < dMin || d > dMax) continue;
            any = true;
            const cv::Vec3d X = triangulateRect(L.u[i], L.v[i], d, g);
            const cv::Vec3d dv(X(0) - plane.p0(0), X(1) - plane.p0(1), X(2) - plane.p0(2));
            bestE = std::min(bestE, std::abs(dv.dot(plane.n)));
        }
        if (!any) continue;
        ++tested;
        if (bestE < p.planeInlierMm) {
            ++inl;
            s2 += bestE * bestE;
        }
    }
    out.tested = tested;
    out.inliers = inl;
    out.rms = inl > 0 ? std::sqrt(s2 / inl) : 1e300;
    return inl >= p.pairMinInliers &&
           static_cast<double>(inl) >= p.pairMinInlierRatio * static_cast<double>(tested);
}

// ---------------------------------------------------------------------------
// ② 平面 RANSAC 绑定
// ---------------------------------------------------------------------------
struct Arc {
    int seg = -1;
    int pose = -1;
    std::vector<cv::Point3d> s;    // K 个重采样点（线段中段等距）
    cv::Point3d c{0, 0, 0};        // 质心
    cv::Point3d u{0, 0, 1};        // 主方向（PCA 最大特征向量）
};

// 对称 3×3 的特征分解：evals 降序、evecs 行＝特征向量
void eigen3(const cv::Matx33d& sym, cv::Vec3d& evals, cv::Matx33d& evecs) {
    cv::Mat ev, evec;
    cv::eigen(cv::Mat(sym), ev, evec);
    for (int i = 0; i < 3; ++i) {
        evals(i) = ev.at<double>(i);
        for (int j = 0; j < 3; ++j) evecs(i, j) = evec.at<double>(i, j);
    }
}

// TLS 平面：法向＝协方差最小特征向量，c＝质心
bool tlsPlane(const std::vector<cv::Point3d>& q, cv::Vec3d& n, cv::Vec3d& c) {
    if (q.size() < 6) return false;
    cv::Point3d mean(0, 0, 0);
    for (const auto& p : q) mean += p;
    mean *= 1.0 / static_cast<double>(q.size());
    cv::Matx33d C = cv::Matx33d::zeros();
    for (const auto& p : q) {
        const cv::Point3d d = p - mean;
        C += cv::Matx33d(d.x * d.x, d.x * d.y, d.x * d.z,
                         d.x * d.y, d.y * d.y, d.y * d.z,
                         d.x * d.z, d.y * d.z, d.z * d.z);
    }
    cv::Vec3d evals;
    cv::Matx33d evecs;
    eigen3(C, evals, evecs);
    n = cv::Vec3d(evecs(2, 0), evecs(2, 1), evecs(2, 2));
    c = cv::Vec3d(mean.x, mean.y, mean.z);
    return true;
}

bool buildArc(const TaggedSegment& t, const BindParams& p, Arc& a) {
    const auto& P = t.pps.points3d;
    const int n = static_cast<int>(P.size());
    if (n < p.minSegmentPoints) return false;
    // 沿线序：矫正左相机系 Y 随图像行单调——按 Y 排序即沿线（每行每线一点）
    std::vector<int> idx(static_cast<size_t>(n));
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int x, int y) {
        if (P[static_cast<size_t>(x)](1) != P[static_cast<size_t>(y)](1))
            return P[static_cast<size_t>(x)](1) < P[static_cast<size_t>(y)](1);
        return P[static_cast<size_t>(x)](0) < P[static_cast<size_t>(y)](0);
    });
    // 中段（1−midFraction)/2 两侧裁掉：T/V 为大半径圆弧，中段矢高可忽略
    const int cut = static_cast<int>(n * (1.0 - p.midFraction) * 0.5);
    std::vector<cv::Point3d> mid;
    mid.reserve(static_cast<size_t>(n - 2 * cut));
    for (int k = cut; k < n - cut; ++k) {
        const auto& v = P[static_cast<size_t>(idx[static_cast<size_t>(k)])];
        mid.emplace_back(v(0), v(1), v(2));
    }
    const int m = static_cast<int>(mid.size());
    if (m < 6) return false;
    const int K = std::max(6, p.sampleCount);
    a.s.assign(static_cast<size_t>(K), cv::Point3d(0, 0, 0));
    for (int k = 0; k < K; ++k) {
        const double t = static_cast<double>(k) * (m - 1) / (K - 1);
        const int i0 = static_cast<int>(t);
        const int i1 = std::min(i0 + 1, m - 1);
        const double f = t - i0;
        a.s[static_cast<size_t>(k)] = mid[static_cast<size_t>(i0)] * (1.0 - f) +
                                      mid[static_cast<size_t>(i1)] * f;
    }
    cv::Point3d c(0, 0, 0);
    for (const auto& q : a.s) c += q;
    c *= 1.0 / K;
    cv::Matx33d C = cv::Matx33d::zeros();
    for (const auto& q : a.s) {
        const cv::Point3d d = q - c;
        C += cv::Matx33d(d.x * d.x, d.x * d.y, d.x * d.z,
                         d.x * d.y, d.y * d.y, d.y * d.z,
                         d.x * d.z, d.y * d.z, d.z * d.z);
    }
    cv::Vec3d evals;
    cv::Matx33d evecs;
    eigen3(C, evals, evecs);
    a.c = c;
    a.u = cv::Point3d(evecs(0, 0), evecs(0, 1), evecs(0, 2));
    a.seg = -1;
    a.pose = t.poseId;
    return true;
}

struct Plane {
    cv::Vec3d n{0, 0, 0};
    cv::Vec3d c{0, 0, 0};
    std::vector<int> idx;      // 成员弧下标（arcs 下标）
};

}  // namespace

// ============================================================================
// ① 左右线段配对（板平面判据）
// ============================================================================
std::vector<int> pairSegments(const std::vector<LineSegment2D>& segsL,
                              const std::vector<LineSegment2D>& segsR,
                              const LaserStereoParams& sp,
                              const LaserChainConfig& cfg,
                              const BoardPlane& plane,
                              PairingReport* rep) {
    std::vector<int> pair(segsL.size(), -1);
    PairingReport dummy;
    PairingReport& r = rep ? *rep : dummy;
    r = PairingReport{};
    r.segsL = static_cast<int>(segsL.size());
    r.segsR = static_cast<int>(segsR.size());
    if (!plane.ok || segsL.empty() || segsR.empty()) return pair;

    const double rowStep = std::max(0.25, static_cast<double>(cfg.epipolarRowStep));
    RectGeom g;
    g.fx = sp.P1.at<double>(0, 0);
    g.fy = sp.P1.at<double>(1, 1);
    g.cx = sp.P1.at<double>(0, 2);
    g.cy = sp.P1.at<double>(1, 2);
    g.fxB = g.fx * baselineMmFromP(sp.P1, sp.P2);   // 视差×深度＝常数
    const float dMin = 20.0f;                                             // 视差下限（防近零视差误配）
    const float dMax = static_cast<float>(g.fxB / std::max(50.0, cfg.bind.pairMinDepthMm));

    std::vector<RowPoints> rl(segsL.size()), rr(segsR.size());
    for (size_t i = 0; i < segsL.size(); ++i)
        rl[i] = toRows(segsL[i], sp.K_L, sp.D_L, sp.R1, sp.P1, rowStep);
    for (size_t j = 0; j < segsR.size(); ++j)
        rr[j] = toRows(segsR[j], sp.K_R, sp.D_R, sp.R2, sp.P2, rowStep);

    std::vector<PairCand> cands;
    for (size_t i = 0; i < segsL.size(); ++i) {
        if (rl[i].rows.empty()) continue;
        for (size_t j = 0; j < segsR.size(); ++j) {
            if (rr[j].rows.empty()) continue;
            PairCand c{0, 0, 0, static_cast<int>(i), static_cast<int>(j)};
            if (evalPair(rl[i], rr[j], g, plane, cfg.bind, dMin, dMax, c)) cands.push_back(c);
            else if (c.tested > 0) ++r.candRejected;
        }
    }
    // 离面 RMS 小者优先；并列取内点多者。冲突一一指派（左/右各至多一次）
    std::sort(cands.begin(), cands.end(), [](const PairCand& a, const PairCand& b) {
        if (a.rms != b.rms) return a.rms < b.rms;
        return a.inliers > b.inliers;
    });
    std::vector<char> usedL(segsL.size(), 0), usedR(segsR.size(), 0);
    for (const auto& c : cands) {
        if (usedL[static_cast<size_t>(c.i)] || usedR[static_cast<size_t>(c.j)]) continue;
        usedL[static_cast<size_t>(c.i)] = usedR[static_cast<size_t>(c.j)] = 1;
        pair[static_cast<size_t>(c.i)] = c.j;
        ++r.pairs;
        r.planeRmsSum += c.rms;
    }
    return pair;
}

// ============================================================================
// 3D 点板平面滤波
// ============================================================================
size_t filterByBoardPlane(std::vector<cv::Vec3f>& pts, const BoardPlane& plane, double maxMm) {
    if (!plane.ok || pts.empty()) return pts.size();
    size_t w = 0;
    for (size_t k = 0; k < pts.size(); ++k) {
        const cv::Vec3d d(pts[k](0) - plane.p0(0), pts[k](1) - plane.p0(1), pts[k](2) - plane.p0(2));
        if (std::abs(d.dot(plane.n)) < maxMm) pts[w++] = pts[k];
    }
    pts.resize(w);
    return w;
}

// ============================================================================
// ② 平面 RANSAC 绑定
// ============================================================================
std::vector<BoundLine> bindSegments(const std::vector<TaggedSegment>& segs,
                                    const BindParams& p, BindReport* rep) {
    BindReport dummy;
    BindReport& r = rep ? *rep : dummy;
    r = BindReport{};

    // 弧段构建
    std::vector<Arc> arcs;
    std::vector<int> arcSeg;     // arcs[k] ↔ segs 下标
    for (size_t k = 0; k < segs.size(); ++k) {
        Arc a;
        if (!buildArc(segs[k], p, a)) continue;
        arcs.push_back(std::move(a));
        arcSeg.push_back(static_cast<int>(k));
    }
    r.segmentsIn = static_cast<int>(arcs.size());
    if (arcs.empty()) return {};

    // 平面假设下的内点判定（对 rem 中各弧）
    auto inliers = [&](const cv::Vec3d& n, const cv::Vec3d& c0,
                       const std::vector<int>& rem, std::vector<char>& inl) {
        inl.assign(rem.size(), 0);
        for (size_t k = 0; k < rem.size(); ++k) {
            const Arc& a = arcs[static_cast<size_t>(rem[k])];
            double s2 = 0.0, mx = 0.0;
            for (const auto& q : a.s) {
                const cv::Vec3d d(q.x - c0(0), q.y - c0(1), q.z - c0(2));
                const double e = std::abs(d.dot(n));
                s2 += e * e;
                mx = std::max(mx, e);
            }
            const double rms = std::sqrt(s2 / a.s.size());
            if (rms < p.inlierRmsMm && mx < p.inlierMaxMm) inl[k] = 1;
        }
    };
    auto poseCount = [&](const std::vector<int>& rem, const std::vector<char>& inl) {
        std::set<int> ps;
        for (size_t k = 0; k < rem.size(); ++k)
            if (inl[k]) ps.insert(arcs[static_cast<size_t>(rem[k])].pose);
        return static_cast<int>(ps.size());
    };
    auto memberSamples = [&](const std::vector<int>& rem, const std::vector<char>& inl) {
        std::vector<cv::Point3d> q;
        for (size_t k = 0; k < rem.size(); ++k)
            if (inl[k]) q.insert(q.end(), arcs[static_cast<size_t>(rem[k])].s.begin(),
                                 arcs[static_cast<size_t>(rem[k])].s.end());
        return q;
    };

    std::mt19937_64 rng(p.seed);
    std::vector<int> rem(arcs.size());
    std::iota(rem.begin(), rem.end(), 0);
    std::vector<Plane> planes;
    const int iters = std::max(200, p.ransacIters);
    while (static_cast<int>(rem.size()) >= p.minPoses) {
        int bestPoses = 0;
        cv::Vec3d bestN(0, 0, 0), bestC(0, 0, 0);
        std::vector<char> bestInl;
        std::vector<char> inl;
        for (int it = 0; it < iters; ++it) {
            const int ia = rem[rng() % rem.size()];
            int ib = rem[rng() % rem.size()];
            if (arcs[static_cast<size_t>(ia)].pose == arcs[static_cast<size_t>(ib)].pose) continue;
            const Arc& A = arcs[static_cast<size_t>(ia)];
            const Arc& B = arcs[static_cast<size_t>(ib)];
            cv::Vec3d n = cv::Vec3d(A.u.x, A.u.y, A.u.z).cross(cv::Vec3d(B.u.x, B.u.y, B.u.z));
            if (cv::norm(n) < 1e-3)
                n = cv::Vec3d(A.u.x, A.u.y, A.u.z).cross(
                    cv::Vec3d(B.c.x - A.c.x, B.c.y - A.c.y, B.c.z - A.c.z));
            const double nn = cv::norm(n);
            if (nn < 1e-9) continue;
            n *= 1.0 / nn;
            const cv::Vec3d c0(A.c.x, A.c.y, A.c.z);
            inliers(n, c0, rem, inl);
            const int np = poseCount(rem, inl);
            if (np > bestPoses) {
                bestPoses = np;
                bestN = n;
                bestC = c0;
                bestInl = inl;
            }
        }
        if (bestPoses < p.minPoses) break;
        // TLS 精修 ×3
        cv::Vec3d n = bestN, c0 = bestC;
        inl = bestInl;
        for (int t = 0; t < 3; ++t) {
            const auto q = memberSamples(rem, inl);
            if (q.size() < 6) break;
            tlsPlane(q, n, c0);
            inliers(n, c0, rem, inl);
        }
        if (poseCount(rem, inl) < p.minPoses) {
            // 精修后退化（如板平面）→ 这批弧作废出列（沙盒原型同口径）
            std::vector<int> keep;
            for (size_t k = 0; k < rem.size(); ++k) {
                if (inl[k]) ++r.rejected;
                else keep.push_back(rem[k]);
            }
            rem.swap(keep);
            continue;
        }
        Plane pl;
        pl.n = n;
        pl.c = c0;
        std::vector<int> keep;
        for (size_t k = 0; k < rem.size(); ++k) {
            if (inl[k]) pl.idx.push_back(rem[k]);
            else keep.push_back(rem[k]);
        }
        planes.push_back(std::move(pl));
        rem.swap(keep);
    }
    r.unassigned = static_cast<int>(rem.size());

    // 碎片合并：法向夹角 < mergeAngleDeg 且平面间距 < mergeGapMm → 并后 TLS 重拟合
    bool merged = true;
    while (merged && planes.size() > 1) {
        merged = false;
        for (size_t i = 0; i < planes.size() && !merged; ++i) {
            for (size_t j = i + 1; j < planes.size(); ++j) {
                const double dot = std::clamp(std::abs(planes[i].n.dot(planes[j].n)), 0.0, 1.0);
                const double ang = std::acos(dot) * 180.0 / CV_PI;
                const cv::Vec3d dc = planes[j].c - planes[i].c;
                const double gap = std::abs(dc.dot(planes[i].n));
                if (ang < p.mergeAngleDeg && gap < p.mergeGapMm) {
                    std::vector<cv::Point3d> q;
                    for (int k : planes[i].idx) q.insert(q.end(), arcs[static_cast<size_t>(k)].s.begin(), arcs[static_cast<size_t>(k)].s.end());
                    for (int k : planes[j].idx) q.insert(q.end(), arcs[static_cast<size_t>(k)].s.begin(), arcs[static_cast<size_t>(k)].s.end());
                    if (tlsPlane(q, planes[i].n, planes[i].c)) {
                        planes[i].idx.insert(planes[i].idx.end(), planes[j].idx.begin(), planes[j].idx.end());
                        planes.erase(planes.begin() + static_cast<std::ptrdiff_t>(j));
                        merged = true;
                        break;
                    }
                }
            }
        }
    }

    // 规范序：公共轴 a＝Σ n nᵀ 最小特征向量；法向绕 a 的方位角升序
    std::vector<double> ang(planes.size(), 0.0);
    if (!planes.empty()) {
        cv::Vec3d nbar(0, 0, 0);
        for (auto& pl : planes) nbar += pl.n;
        cv::Matx33d M = cv::Matx33d::zeros();
        for (auto& pl : planes) {
            if (pl.n.dot(nbar) < 0) pl.n *= -1.0;
            const cv::Vec3d& v = pl.n;
            M += cv::Matx33d(v(0) * v(0), v(0) * v(1), v(0) * v(2),
                             v(0) * v(1), v(1) * v(1), v(1) * v(2),
                             v(0) * v(2), v(1) * v(2), v(2) * v(2));
        }
        cv::Vec3d evals;
        cv::Matx33d evecs;
        eigen3(M, evals, evecs);
        const cv::Vec3d a(evecs(2, 0), evecs(2, 1), evecs(2, 2));
        const cv::Vec3d e1(evecs(1, 0), evecs(1, 1), evecs(1, 2));
        const cv::Vec3d e2 = a.cross(e1);
        for (size_t k = 0; k < planes.size(); ++k)
            ang[k] = std::atan2(planes[k].n.dot(e2), planes[k].n.dot(e1)) * 180.0 / CV_PI;
    }
    std::vector<int> order(planes.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(),
              [&](int x, int y) { return ang[static_cast<size_t>(x)] < ang[static_cast<size_t>(y)]; });

    // 组装物理线
    std::vector<BoundLine> out;
    out.reserve(planes.size());
    for (size_t k = 0; k < order.size(); ++k) {
        const Plane& pl = planes[static_cast<size_t>(order[k])];
        BoundLine bl;
        double s2 = 0.0;
        size_t npts = 0;
        std::set<int> ps;
        for (int ai : pl.idx) {
            const auto& t = segs[static_cast<size_t>(arcSeg[static_cast<size_t>(ai)])];
            PosePointSet pps = t.pps;    // 拷贝点集
            pps.lineIds.assign(pps.points3d.size(), static_cast<int>(k) + 1);
            for (const auto& q : pps.points3d) {
                const cv::Vec3d d(q(0) - pl.c(0), q(1) - pl.c(1), q(2) - pl.c(2));
                const double e = d.dot(pl.n);
                s2 += e * e;
            }
            npts += pps.points3d.size();
            ps.insert(t.poseId);
            bl.segPoseIds.push_back(t.poseId);
            bl.poses.push_back(std::move(pps));
        }
        bl.normal = pl.n;
        bl.center = pl.c;
        bl.rmsMm = npts ? std::sqrt(s2 / static_cast<double>(npts)) : 0.0;
        bl.poseCount = static_cast<int>(ps.size());
        bl.fanIndex = static_cast<int>(k);
        out.push_back(std::move(bl));
    }
    r.lines = static_cast<int>(out.size());

    // 格点间距：可靠线（姿态数 ≥ reliablePoses）≥4 时取相邻方位角差的中位数
    {
        std::vector<double> angs;
        for (size_t k = 0; k < order.size(); ++k)
            if (out[k].poseCount >= p.reliablePoses) angs.push_back(ang[static_cast<size_t>(order[k])]);
        std::sort(angs.begin(), angs.end());
        std::vector<double> dd;
        for (size_t k = 1; k < angs.size(); ++k) {
            const double d = angs[k] - angs[k - 1];
            if (d > 0.8) dd.push_back(d);
        }
        if (angs.size() >= 4 && !dd.empty())
            r.fanStepDeg = dd[dd.size() / 2];
    }
    return out;
}

}  // namespace laser
}  // namespace calib
