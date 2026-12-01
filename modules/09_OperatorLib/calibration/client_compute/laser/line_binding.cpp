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
#include <array>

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

// ============================================================================
// 先验引导绑定（261129）
// ============================================================================
namespace {

double priorSampson(const std::array<double, 6>& c, double u, double v) {
    const double F = c[0] * u * u + c[1] * u * v + c[2] * v * v + c[3] * u + c[4] * v + c[5];
    const double gx = 2 * c[0] * u + c[1] * v + c[3], gy = c[1] * u + 2 * c[2] * v + c[4];
    return F / std::max(std::hypot(gx, gy), 1e-12);
}

// 段到各现役曲线的带符号 Sampson 距离中位（段内隔点采样；以现役光心为投影中心）
void priorDistances(const std::vector<cv::Vec3f>& P, const PriorModel& prior, std::vector<double>& med) {
    med.assign(prior.curves.size(), 1e300);
    std::vector<double> d;
    for (size_t k = 0; k < prior.curves.size(); ++k) {
        d.clear();
        d.reserve(P.size() / 2 + 1);
        for (size_t q = 0; q < P.size(); q += 2) {
            const cv::Vec3d x = prior.toPrior *
                (cv::Vec3d(P[q](0), P[q](1), P[q](2)) - prior.C);
            if (x(2) <= 1e-6) continue;
            const double u = prior.f * x(0) / x(2) + prior.pp.x;
            const double v = prior.f * x(1) / x(2) + prior.pp.y;
            d.push_back(priorSampson(prior.curves[k], u, v));
        }
        if (d.empty()) continue;
        std::nth_element(d.begin(), d.begin() + static_cast<std::ptrdiff_t>(d.size() / 2), d.end());
        med[k] = d[d.size() / 2];
    }
}

// 成员段 → 物理线（TLS 平面；lineIds 统一＝lineId）
BoundLine assembleLine(const std::vector<TaggedSegment>& segs, const std::vector<size_t>& idx,
                       int lineId, int fanIndex) {
    BoundLine bl;
    std::set<int> ps;
    std::vector<cv::Point3d> q;
    for (size_t i : idx) {
        PosePointSet pps = segs[i].pps;
        pps.lineIds.assign(pps.points3d.size(), lineId);
        for (size_t t = 0; t < pps.points3d.size(); t += 3)
            q.emplace_back(pps.points3d[t](0), pps.points3d[t](1), pps.points3d[t](2));
        ps.insert(segs[i].poseId);
        bl.segPoseIds.push_back(segs[i].poseId);
        bl.poses.push_back(std::move(pps));
    }
    cv::Vec3d n, c;
    if (tlsPlane(q, n, c)) {
        double s2 = 0.0;
        for (const auto& v : q) {
            const cv::Vec3d dd(v.x - c(0), v.y - c(1), v.z - c(2));
            s2 += dd.dot(n) * dd.dot(n);
        }
        bl.normal = n;
        bl.center = c;
        bl.rmsMm = std::sqrt(s2 / static_cast<double>(q.size()));
    }
    bl.poseCount = static_cast<int>(ps.size());
    bl.fanIndex = fanIndex;
    return bl;
}

}  // namespace

std::vector<BoundLine> bindSegmentsWithPrior(const std::vector<TaggedSegment>& segs,
                                             const BindParams& p, const PriorModel& prior,
                                             double tolPx, double ambigPx, BindReport* rep,
                                             std::vector<TaggedSegment>* rest) {
    BindReport dummy;
    BindReport& r = rep ? *rep : dummy;
    if (!prior.ok || prior.curves.empty()) return bindSegments(segs, p, rep);
    r = BindReport{};
    r.segmentsIn = static_cast<int>(segs.size());
    // ① 逐段归属：段内各点到各现役曲线的带符号 Sampson 中位 → 最近/次近
    std::vector<std::vector<size_t>> members(prior.curves.size());
    std::vector<TaggedSegment> unassigned;
    std::vector<double> med;
    for (size_t i = 0; i < segs.size(); ++i) {
        const auto& P = segs[i].pps.points3d;
        if (P.size() < 6) { unassigned.push_back(segs[i]); continue; }
        priorDistances(P, prior, med);
        size_t k1 = 0;
        for (size_t k = 1; k < med.size(); ++k)
            if (std::abs(med[k]) < std::abs(med[k1])) k1 = k;
        double m2 = 1e300;
        for (size_t k = 0; k < med.size(); ++k)
            if (k != k1) m2 = std::min(m2, std::abs(med[k]));
        if (std::abs(med[k1]) <= tolPx && m2 - std::abs(med[k1]) >= ambigPx) {
            members[k1].push_back(i);
            ++r.priorAssigned;
        } else {
            unassigned.push_back(segs[i]);
        }
    }
    // ② 现役线成线（顺序＝现役线序；姿态数不足者也成线——身份已知，由下游按姿态数筛选）
    std::vector<BoundLine> out;
    for (size_t k = 0; k < prior.curves.size(); ++k) {
        if (members[k].empty()) continue;
        out.push_back(assembleLine(segs, members[k], static_cast<int>(k) + 1, static_cast<int>(out.size())));
        ++r.priorLines;
    }
    if (rest) {
        // ③a 两阶段：剩余段交调用方（先验线 PJC 得光心后按现役曲线聚类，见 clusterSegmentsByPrior）
        rest->swap(unassigned);
        r.newLines = 0;
        r.unassigned = 0;                 // 作废数由 clusterSegmentsByPrior 累加
        r.lines = static_cast<int>(out.size());
        return out;
    }
    // ③b 一次性：剩余段走平面 RANSAC
    BindReport rr;
    auto extra = bindSegments(unassigned, p, &rr);
    for (auto& e : extra) {
        e.fanIndex = static_cast<int>(out.size());
        out.push_back(std::move(e));
    }
    r.newLines = static_cast<int>(extra.size());
    r.unassigned = rr.unassigned;
    r.rejected = rr.rejected;
    r.fanStepDeg = rr.fanStepDeg;
    r.lines = static_cast<int>(out.size());
    return out;
}

// 各段到模型曲线的 |Sampson| 中位（px；段内隔点采样，以模型光心为投影中心）——离群站诊断用
std::vector<double> segmentResiduals(const std::vector<TaggedSegment>& segs, const PriorModel& model) {
    std::vector<double> out(segs.size(), 1e300);
    std::vector<double> med;
    for (size_t i = 0; i < segs.size(); ++i) {
        const auto& P = segs[i].pps.points3d;
        if (P.size() < 6) continue;
        priorDistances(P, model, med);
        size_t k1 = 0;
        for (size_t k = 1; k < med.size(); ++k)
            if (std::abs(med[k]) < std::abs(med[k1])) k1 = k;
        out[i] = std::abs(med[k1]);
    }
    return out;
}

std::vector<BoundLine> clusterSegmentsByPrior(const std::vector<TaggedSegment>& rest,
                                              const PriorModel& prior, const BindParams& p,
                                              double gapPx, int fanIndexBase, BindReport* rep,
                                              double minNewDistPx) {
    BindReport dummy;
    BindReport& r = rep ? *rep : dummy;
    struct Item {
        int k;
        double d;
        size_t idx;
    };
    std::vector<Item> items;
    std::vector<double> med;
    int nearDropped = 0;
    for (size_t i = 0; i < rest.size(); ++i) {
        const auto& P = rest[i].pps.points3d;
        if (P.size() < 6) continue;
        priorDistances(P, prior, med);
        size_t k1 = 0;
        for (size_t k = 1; k < med.size(); ++k)
            if (std::abs(med[k]) < std::abs(med[k1])) k1 = k;
        // 离最近现役曲线不足 minNewDistPx 的段＝同线偏差较大的段（非新线），不参与聚类
        if (std::abs(med[k1]) < minNewDistPx) { ++nearDropped; continue; }
        items.push_back(Item{static_cast<int>(k1), med[k1], i});
    }
    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
        return a.k != b.k ? a.k < b.k : a.d < b.d;
    });
    std::vector<BoundLine> out;
    std::vector<size_t> cur;
    int curK = -1000;
    double curD = 0.0;
    int dropped = 0;
    auto flush = [&]() {
        if (cur.empty()) return;
        std::set<int> ps;
        for (size_t i : cur) ps.insert(rest[i].poseId);
        if (static_cast<int>(ps.size()) >= p.minPoses) {
            const int fi = fanIndexBase + static_cast<int>(out.size());
            out.push_back(assembleLine(rest, cur, fi + 1, fi));
            ++r.newLines;
        } else {
            dropped += static_cast<int>(cur.size());
        }
        cur.clear();
    };
    for (const auto& it : items) {
        if (it.k != curK || std::abs(it.d - curD) > gapPx) {
            flush();
            curK = it.k;
        }
        curD = it.d;
        cur.push_back(it.idx);
    }
    flush();
    r.unassigned += dropped + nearDropped;
    return out;
}

// ============================================================================
// 曲率感知的两阶段②：迹线聚类（261130；说明见 line_binding.h）
// ============================================================================
namespace {

// 迹线：u = a + b·t + c·t²，t = (v − v0)/vs（归一化 v）；[vLo, vHi] 为有效范围（点范围外扩）
struct Trace {
    bool ok = false;
    double v0 = 0.0, vs = 1.0;
    double a = 0.0, b = 0.0, c = 0.0;
    double vRawLo = 0.0, vRawHi = 0.0;   // 点的原始 v 范围
    double vLo = 0.0, vHi = 0.0;         // 有效范围
    double u(double v) const {
        const double t = (v - v0) / vs;
        return a + b * t + c * t * t;
    }
};

bool projectVirtual(const std::vector<cv::Vec3f>& P, const VirtualFrame& fr, std::vector<cv::Point2d>& uv) {
    uv.clear();
    uv.reserve(P.size());
    for (const auto& X : P) {
        const double rz = static_cast<double>(X(2)) - fr.C[2];
        if (std::abs(rz) < 1e-9) return false;
        uv.emplace_back(fr.f * (static_cast<double>(X(0)) - fr.C[0]) / rz + fr.pp.x,
                        fr.f * (static_cast<double>(X(1)) - fr.C[1]) / rz + fr.pp.y);
    }
    return !uv.empty();
}

// 迹线拟合：u = poly2(v)（3×3 正规方程，v 归一化保条件数）；点数 ≥ 30 且 v 跨度 ≥ 50px 才可信
Trace fitTrace(const std::vector<cv::Point2d>& uv) {
    Trace t;
    if (uv.size() < 30) return t;
    double vmin = 1e300, vmax = -1e300, vmean = 0.0;
    for (const auto& q : uv) {
        vmin = std::min(vmin, q.y);
        vmax = std::max(vmax, q.y);
        vmean += q.y;
    }
    vmean /= static_cast<double>(uv.size());
    if (vmax - vmin < 50.0) return t;
    double s2 = 0.0;
    for (const auto& q : uv) s2 += (q.y - vmean) * (q.y - vmean);
    const double vs = std::max(std::sqrt(s2 / static_cast<double>(uv.size())), 1.0);
    cv::Matx33d M = cv::Matx33d::zeros();
    cv::Vec3d rhs(0.0, 0.0, 0.0);
    for (const auto& q : uv) {
        const double x = (q.y - vmean) / vs;
        const double w[3] = {1.0, x, x * x};
        for (int i = 0; i < 3; ++i) {
            rhs[i] += w[i] * q.x;
            for (int j = 0; j < 3; ++j) M(i, j) += w[i] * w[j];
        }
    }
    const cv::Matx33d Minv = M.inv(cv::DECOMP_LU);
    if (!cv::checkRange(Minv)) return t;
    const cv::Vec3d sol = Minv * rhs;
    t.v0 = vmean;
    t.vs = vs;
    t.a = sol[0];
    t.b = sol[1];
    t.c = sol[2];
    t.vRawLo = vmin;
    t.vRawHi = vmax;
    const double margin = std::max(50.0, 0.1 * (vmax - vmin));
    t.vLo = vmin - margin;
    t.vHi = vmax + margin;
    t.ok = true;
    return t;
}

// 由 poses 重算平面统计（normal/center/rmsMm/poseCount）——与 assembleLine 同口径
void recomputeLineStats(BoundLine& bl) {
    cv::Vec3d mean(0, 0, 0);
    size_t n = 0;
    for (const auto& ps : bl.poses)
        for (const auto& X : ps.points3d) {
            mean += cv::Vec3d(X(0), X(1), X(2));
            ++n;
        }
    std::set<int> ps;
    for (int id : bl.segPoseIds) ps.insert(id);
    bl.poseCount = static_cast<int>(ps.size());
    if (n < 3) {
        bl.center = n ? mean * (1.0 / static_cast<double>(n)) : cv::Vec3d(0, 0, 0);
        bl.normal = cv::Vec3d(0, 0, 0);
        bl.rmsMm = 0.0;
        return;
    }
    mean *= 1.0 / static_cast<double>(n);
    cv::Matx33d M = cv::Matx33d::zeros();
    for (const auto& p : bl.poses)
        for (const auto& X : p.points3d) {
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
    double s2 = 0.0;
    for (const auto& p : bl.poses)
        for (const auto& X : p.points3d) {
            const double d = bl.normal.dot(cv::Vec3d(X(0), X(1), X(2)) - mean);
            s2 += d * d;
        }
    bl.rmsMm = std::sqrt(s2 / static_cast<double>(n));
}

double medianOf(std::vector<double>& v) {
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2), v.end());
    return v[v.size() / 2];
}

}  // namespace

std::vector<BoundLine> clusterSegmentsByTrace(const std::vector<TaggedSegment>& rest,
                                              std::vector<BoundLine>& refLines,
                                              const VirtualFrame& frame, const BindParams& p,
                                              double gapPx, int fanIndexBase, BindReport* rep) {
    BindReport dummy;
    BindReport& r = rep ? *rep : dummy;
    const size_t K = refLines.size();
    // ① 参考线迹线
    std::vector<Trace> tr(K);
    std::vector<std::vector<cv::Point2d>> refUv(K);
    std::vector<cv::Vec3f> buf;
    std::vector<cv::Point2d> uv;
    for (size_t k = 0; k < K; ++k) {
        buf.clear();
        for (const auto& ps : refLines[k].poses)
            buf.insert(buf.end(), ps.points3d.begin(), ps.points3d.end());
        if (projectVirtual(buf, frame, refUv[k])) tr[k] = fitTrace(refUv[k]);
    }
    // ①b 可疑线：v 覆盖 < 两侧空间邻线覆盖并集的一半（内线本应与邻线同覆盖；窄覆盖＝先验只认了该线的
    //     一部分段，其迹线只在那一段可信，若参与包围会把同一新线的段按"在其左/右"劈开）→ 解散进聚类池
    std::vector<char> suspect(K, 0);
    for (size_t k = 0; k < K; ++k) {
        if (!tr[k].ok) continue;
        // 在本线 v 范围中点处，按迹线横向位置找左邻/右邻（du<0＝j 在 k 左侧）
        const double vc = 0.5 * (tr[k].vRawLo + tr[k].vRawHi);
        int left = -1, right = -1;
        double dl = 1e300, dr = 1e300;
        for (size_t j = 0; j < K; ++j) {
            if (j == k || !tr[j].ok || refLines[j].poseCount < 0) continue;
            if (vc < tr[j].vLo || vc > tr[j].vHi) continue;
            const double du = tr[j].u(vc) - tr[k].u(vc);
            if (du < 0 && -du < dl) { dl = -du; left = static_cast<int>(j); }
            if (du > 0 && du < dr) { dr = du; right = static_cast<int>(j); }
        }
        if (left < 0 && right < 0) continue;
        // 邻线覆盖并集 [uLo,uHi]（此处变量名为 v 范围）与本线覆盖宽度比较
        double uLo = 1e300, uHi = -1e300;
        if (left >= 0) { uLo = std::min(uLo, tr[static_cast<size_t>(left)].vRawLo); uHi = std::max(uHi, tr[static_cast<size_t>(left)].vRawHi); }
        if (right >= 0) { uLo = std::min(uLo, tr[static_cast<size_t>(right)].vRawLo); uHi = std::max(uHi, tr[static_cast<size_t>(right)].vRawHi); }
        const double wk = tr[k].vRawHi - tr[k].vRawLo, wu = uHi - uLo;
        if (wu > 0 && wk < 0.5 * wu) suspect[k] = 1;
    }
    // 聚类池 ＝ 剩余段 ∪ 可疑线的段（可疑线的点集整体搬进池，原线置 poseCount=-1 由调用方移除）
    std::vector<TaggedSegment> pool(rest);
    std::vector<int> poolLine;                                  // pool[i] 来自哪条参考线（−1＝rest）
    poolLine.assign(rest.size(), -1);
    int dissolved = 0;
    for (size_t k = 0; k < K; ++k) {
        if (!suspect[k]) continue;
        for (size_t q = 0; q < refLines[k].poses.size(); ++q) {
            TaggedSegment t;
            t.poseId = refLines[k].segPoseIds[q];
            t.pps = std::move(refLines[k].poses[q]);
            pool.push_back(std::move(t));
            poolLine.push_back(static_cast<int>(k));
        }
        refLines[k].poses.clear();
        refLines[k].segPoseIds.clear();
        refLines[k].poseCount = -1;
        ++dissolved;
    }
    // ② 标注：每个池内段到各有效迹线的横向偏移中位 h_k → 左邻 a（h>0 最小）/右邻 b（h<0 最小）→
    //    回收 / 作废 / 候选新线（标签 (a,b,h_a)）
    struct Item {               // 候选新线段：以参考线 a 为基准的带符号横向偏移 h；b＝另一侧邻线（单侧时 -1）
        int a = -1, b = -1;
        double h = 0.0;
        size_t idx = 0;
    };
    std::vector<Item> items;
    std::vector<std::vector<size_t>> add(K);        // 回收到各参考线的池内段下标
    std::vector<double> d;
    std::vector<double> h(K);
    std::vector<char> valid(K);
    int dropped = 0;
    for (size_t i = 0; i < pool.size(); ++i) {
        const auto& P = pool[i].pps.points3d;
        if (P.size() < 6 || !projectVirtual(P, frame, uv)) {
            ++dropped;
            continue;
        }
        std::fill(valid.begin(), valid.end(), 0);
        // 到各参考线迹线的横向偏移（各点在自己所在行取迹线位置），取段内中位
        for (size_t k = 0; k < K; ++k) {
            if (!tr[k].ok || refLines[k].poseCount < 0) continue;
            d.clear();
            for (const auto& q : uv) {
                if (q.y < tr[k].vLo || q.y > tr[k].vHi) continue;
                d.push_back(q.x - tr[k].u(q.y));
            }
            if (d.size() * 5 < uv.size() * 3) continue;         // ≥60% 的点在该迹线有效范围内
            h[k] = medianOf(d);
            valid[k] = 1;
        }
        int a = -1, b = -1;
        double ha = 1e300, hb = 1e300;                          // ha＝最小正偏移（左邻）；hb＝最小负偏移的绝对值（右邻）
        for (size_t k = 0; k < K; ++k) {
            if (!valid[k]) continue;
            if (h[k] > 0 && h[k] < ha) { ha = h[k]; a = static_cast<int>(k); }
            if (h[k] < 0 && -h[k] < hb) { hb = -h[k]; b = static_cast<int>(k); }
        }
        if (a < 0 && b < 0) { ++dropped; continue; }            // 不在任何迹线有效范围内（扇形外）
        if (a >= 0 && ha <= p.clusterNearPx) { add[static_cast<size_t>(a)].push_back(i); continue; }   // 同线端段→回收
        if (b >= 0 && hb <= p.clusterNearPx) { add[static_cast<size_t>(b)].push_back(i); continue; }
        const bool nearA = a >= 0 && ha < p.clusterMinNewPx, nearB = b >= 0 && hb < p.clusterMinNewPx;
        if ((a >= 0 && b >= 0 && nearA && nearB) || (a >= 0 && b < 0 && nearA) || (b >= 0 && a < 0 && nearB)) {
            ++dropped;                                          // 同线偏差段（非新线）
            continue;
        }
        Item it;
        it.idx = i;
        if (a >= 0) { it.a = a; it.h = ha; } else { it.a = b; it.h = -hb; }   // 单侧：以该线为基准，h 带符号
        it.b = (a >= 0 && b >= 0) ? b : -1;
        items.push_back(it);
    }
    // ③ 回收（同线端段）：并入参考线的点集/姿态表，并重算平面统计
    int recycled = 0;
    for (size_t k = 0; k < K; ++k) {
        if (add[k].empty()) continue;
        for (size_t i : add[k]) {
            PosePointSet pps = pool[i].pps;
            pps.lineIds.assign(pps.points3d.size(), static_cast<int>(k) + 1);   // lineIds＝本线下标+1（绑定层约定）
            refLines[k].poses.push_back(std::move(pps));
            refLines[k].segPoseIds.push_back(pool[i].poseId);
            ++recycled;
        }
        recomputeLineStats(refLines[k]);
    }
    // ④ 聚类：按 (a, b) 分组，组内按 h 排序、相邻 h 间隙 > gapPx 切簇；簇的姿态数 ≥ minPoses 才成新线
    std::sort(items.begin(), items.end(), [](const Item& x, const Item& y) {
        if (x.a != y.a) return x.a < y.a;
        if (x.b != y.b) return x.b < y.b;
        return x.h < y.h;
    });
    std::vector<BoundLine> out;
    std::vector<size_t> cur;
    int curA = -1000, curB = -1000;
    double curH = 0.0;
    int clusterDropped = 0;
    auto flush = [&]() {                    // 当前簇收口：够姿态数 → 成线（fanIndex 自 fanIndexBase 递增）
        if (cur.empty()) return;
        std::set<int> ps;
        for (size_t i : cur) ps.insert(pool[i].poseId);
        if (static_cast<int>(ps.size()) >= p.minPoses) {
            const int fi = fanIndexBase + static_cast<int>(out.size());
            out.push_back(assembleLine(pool, cur, fi + 1, fi));
        } else {
            clusterDropped += static_cast<int>(cur.size());
        }
        cur.clear();
    };
    for (const auto& it : items) {
        if (it.a != curA || it.b != curB || std::abs(it.h - curH) > gapPx) {   // 换组或出现间隙
            flush();
            curA = it.a;
            curB = it.b;
        }
        curH = it.h;
        cur.push_back(it.idx);
    }
    flush();
    // ⑤ 安全网：v 覆盖窄（< 新线 60%）且整体落在新线迹线 ≤ clusterMergePx 内的参考线 → 同一物理线，并入
    //   （①b 的可疑判据漏网时的兜底：对每条新线拟合迹线，找覆盖窄且点离它 ≤ clusterMergePx 的参考线）
    int merged = 0;
    for (auto& nl : out) {
        buf.clear();
        for (const auto& ps : nl.poses) buf.insert(buf.end(), ps.points3d.begin(), ps.points3d.end());
        if (!projectVirtual(buf, frame, uv)) continue;
        const Trace tn = fitTrace(uv);                          // 新线迹线
        if (!tn.ok) continue;
        int bestK = -1;
        double bestOff = 1e300;
        for (size_t k = 0; k < K; ++k) {
            if (!tr[k].ok || refLines[k].poseCount < 0) continue;
            if (tr[k].vHi - tr[k].vLo >= 0.6 * (tn.vHi - tn.vLo)) continue;     // 只看覆盖明显窄的参考线
            if (tr[k].vLo < tn.vLo || tr[k].vHi > tn.vHi) continue;      // 参考线范围须被新线覆盖（内插）
            d.clear();
            for (const auto& q : refUv[k]) {
                if (q.y < tn.vLo || q.y > tn.vHi) continue;
                d.push_back(std::abs(q.x - tn.u(q.y)));
            }
            if (d.size() < 10) continue;
            const double off = medianOf(d);
            if (off < bestOff) { bestOff = off; bestK = static_cast<int>(k); }
        }
        if (bestK >= 0 && bestOff <= p.clusterMergePx) {
            BoundLine& rl = refLines[static_cast<size_t>(bestK)];       // 参考线的点集并入新线，原线置 poseCount=-1
            nl.poses.insert(nl.poses.end(), std::make_move_iterator(rl.poses.begin()),
                            std::make_move_iterator(rl.poses.end()));
            nl.segPoseIds.insert(nl.segPoseIds.end(), rl.segPoseIds.begin(), rl.segPoseIds.end());
            rl.poses.clear();
            rl.segPoseIds.clear();
            rl.poseCount = -1;
            ++merged;
            recomputeLineStats(nl);
        }
    }
    for (auto& nl : out) {                                           // 新线内 lineIds 统一（并入的段带旧线号）
        const int lid = nl.fanIndex + 1;
        for (auto& ps : nl.poses) ps.lineIds.assign(ps.points3d.size(), lid);
    }
    r.newLines += static_cast<int>(out.size());
    r.unassigned += dropped + clusterDropped;
    r.priorAssigned += recycled;
    r.traceRecycled += recycled;
    r.traceDissolved += dissolved + merged;
    return out;
}

}  // namespace laser
}  // namespace calib
