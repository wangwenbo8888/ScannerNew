#include "Orientation.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <numeric>

#include "Num.h"
#include "Rng.h"

namespace pg {
namespace {
constexpr double kPi = 3.14159265358979323846;

Eigen::MatrixXd unitRows(const Eigen::MatrixXd& X, std::vector<char>& ok) {
    ok.assign(X.rows(), 0);
    Eigen::MatrixXd U = Eigen::MatrixXd::Zero(X.rows(), 3);
    for (int i = 0; i < X.rows(); ++i) {
        double n = X.row(i).norm();
        if (n > EPS_GATE) {
            U.row(i) = X.row(i) / n;
            ok[i] = 1;
        }
    }
    return U;
}

// 半角增量乘法
Eigen::Vector4d quatStep(const Eigen::Vector4d& q, const Eigen::Vector3d& delta3,
                         const std::string& mode) {
    if (mode == "left")
        return quatMul(Eigen::Vector4d(delta3[0] / 2.0, delta3[1] / 2.0, delta3[2] / 2.0, 1.0), q);
    if (mode == "right")
        return quatMul(q, Eigen::Vector4d(delta3[0] / 2.0, delta3[1] / 2.0, delta3[2] / 2.0, 1.0));
    if (mode == "right_neg")
        return quatMul(q, Eigen::Vector4d(-delta3[0] / 2.0, -delta3[1] / 2.0, -delta3[2] / 2.0, 1.0));
    throw std::invalid_argument("unknown quat update mode: " + mode);
}

// 四元数单位化守卫：非有限/零范数 → nullopt
std::optional<Eigen::Vector4d> quatUnitGuard(const Eigen::Vector4d& q) {
    if (!q.allFinite()) return std::nullopt;
    double nn = q.norm();
    if (nn <= EPS_GATE) return std::nullopt;
    return q / nn;
}

const Eigen::Matrix3d& FMirror() {
    static const Eigen::Matrix3d F = (Eigen::Matrix3d() << 1, 0, 0, 0, -1, 0, 0, 0, -1).finished();
    return F;
}
const Eigen::Matrix3d& GxMirror() {
    static const Eigen::Matrix3d G = (Eigen::Matrix3d() << -1, 0, 0, 0, 1, 0, 0, 0, -1).finished();
    return G;
}
std::vector<std::pair<Eigen::Matrix3d, Eigen::Matrix3d>> dualCandidates(const Eigen::Matrix3d& T1,
                                                                        const Eigen::Matrix3d& T2) {
    return {{FMirror() * T1, T2},
            {T1, FMirror() * T2},
            {GxMirror() * T1, GxMirror() * T2},
            {FMirror() * GxMirror() * T1, GxMirror() * T2},
            {GxMirror() * T1, FMirror() * GxMirror() * T2}};
}

bool tSettled(const Eigen::Vector3d& t, const std::optional<Eigen::Vector3d>& t_prev) {
    if (!t_prev) return false;
    for (int i = 0; i < 3; ++i)
        if (std::abs(t[i] - (*t_prev)[i]) > std::max(std::abs(t[i]) * 1e-12, 1e-50)) return false;
    return true;
}

// 后方交会组合最终解（步 4–7）
struct ComposeResult {
    bool ok = false;
    std::string reason;
    Eigen::Matrix3d R_c = Eigen::Matrix3d::Identity();
    Eigen::Vector3d X0 = Eigen::Vector3d::Zero();
    double mad_lambda = 0.0, lambda_bar = 0.0, scale = 0.0;
    Eigen::VectorXd lam, mu;
    std::vector<char> usable;
    Eigen::MatrixXd M;
    std::vector<int> behind;
    Eigen::Matrix3d T_A = Eigen::Matrix3d::Identity(), T_B = Eigen::Matrix3d::Identity();
};
ComposeResult composeResectionSolution(const Eigen::Matrix3d& T_A, const Eigen::Matrix3d& T_B,
                                       const Eigen::MatrixXd& rays_unit, const Eigen::MatrixXd& rays_raw,
                                       const Eigen::MatrixXd& Pp, const Eigen::Vector3d& X0_guess,
                                       const Eigen::MatrixXd& P_orig) {
    ComposeResult out;
    out.T_A = T_A;
    out.T_B = T_B;
    Eigen::Matrix3d R_c = T_A.transpose() * T_B;
    // 逐点 λ 分母门 |((a×b)×a)_x| < 1e-9 → 整体失败
    {
        Eigen::MatrixXd a_raw = (T_A * rays_raw.transpose()).transpose();
        Eigen::MatrixXd b_raw = (T_B * Pp.transpose()).transpose();
        for (int i = 0; i < a_raw.rows(); ++i) {
            Eigen::Vector3d av = a_raw.row(i).transpose();
            Eigen::Vector3d bv = b_raw.row(i).transpose();
            Eigen::Vector3d axb = av.cross(bv);
            double den_x = axb[1] * a_raw(i, 2) - axb[2] * a_raw(i, 1);
            if (std::abs(den_x) < DEPTH_DENOM_GATE) {
                out.reason = "lambda_denom";
                return out;
            }
        }
    }
    std::vector<char> ok_dir;
    Eigen::MatrixXd Pp_u = unitRows(Pp, ok_dir);
    auto tri = triangulateModelPoints(T_A, T_B, rays_unit, Pp_u);
    for (size_t i = 0; i < tri.usable.size(); ++i) tri.usable[i] = (tri.usable[i] && ok_dir[i]) ? 1 : 0;
    int n_usable = std::accumulate(tri.usable.begin(), tri.usable.end(), 0);
    if (n_usable < 3) {
        out.reason = "depth_denom";
        return out;
    }
    Eigen::VectorXd lam_u(n_usable);
    {
        int k = 0;
        for (int i = 0; i < (int)tri.usable.size(); ++i)
            if (tri.usable[i]) lam_u[k++] = tri.lam[i];
    }
    double lam_bar = truncatedMean(lam_u);
    double mad = 0.0;
    {
        double m0 = lam_u.mean();
        double acc = 0.0;
        for (int i = 0; i < lam_u.size(); ++i) acc += std::abs(lam_u[i] - m0);
        mad = acc / lam_u.size();
    }
    // 尺度 = B 侧一致估计
    double scale = 0.0;
    {
        std::vector<double> ratios;
        for (int i = 0; i < (int)tri.usable.size(); ++i)
            if (tri.usable[i] && std::abs(tri.mu[i]) > 1e-12)
                ratios.push_back(Pp.row(i).norm() / tri.mu[i]);
        if ((int)ratios.size() < 3) {
            out.reason = "scale";
            return out;
        }
        Eigen::VectorXd rv = Eigen::Map<Eigen::VectorXd>(ratios.data(), ratios.size());
        scale = truncatedMean(rv);
    }
    // X'_cam = −α·T_Bᵀ·(30,0,0)；X0_out = X'_cam − X0_guess
    Eigen::Vector3d OB(BASELINE_MODEL, 0.0, 0.0);
    Eigen::Vector3d Xc_shift = -scale * (T_B.transpose() * OB);  // 符号 = 默认取负
    Eigen::Vector3d X0_out = Xc_shift - X0_guess;
    // 可见性检查
    Eigen::Vector3d view = -(R_c.transpose() * Eigen::Vector3d::UnitZ());
    std::vector<int> behind;
    for (int i = 0; i < P_orig.rows(); ++i)
        if (angleBetween(view, P_orig.row(i).transpose() - X0_out) > BEHIND_GATE) behind.push_back(i);
    out.ok = true;
    out.R_c = R_c;
    out.X0 = X0_out;
    out.mad_lambda = mad;
    out.lambda_bar = lam_bar;
    out.scale = scale;
    out.lam = tri.lam;
    out.mu = tri.mu;
    out.usable = tri.usable;
    out.M = tri.M;
    out.behind = behind;
    return out;
}

ComposeResult findAlternateCameraPosition(const Eigen::MatrixXd& rays, const Eigen::MatrixXd& Pp,
                                          const Eigen::MatrixXd& P_orig,
                                          const Eigen::Vector3d& X0_guess,
                                          const Eigen::Matrix3d& T_A, const Eigen::Matrix3d& T_B,
                                          const Eigen::MatrixXd& rays_unit, double gate) {
    for (auto& [TA2, TB2] : dualCandidates(T_A, T_B)) {
        auto [ok_rank, ang] = checkHinsken(rays, Pp, TA2, TB2, gate);
        (void)ang;
        if (!ok_rank) continue;
        auto sol = composeResectionSolution(TA2, TB2, rays_unit, rays, Pp, X0_guess, P_orig);
        if (sol.ok && sol.behind.empty()) return sol;
    }
    ComposeResult fail;
    return fail;
}

SingleOrientationResult composeToSingle(const ComposeResult& sol) {
    SingleOrientationResult r;
    r.ok = sol.ok;
    r.reason = sol.reason;
    r.R_c = sol.R_c;
    r.X0 = sol.X0;
    r.mad_lambda = sol.mad_lambda;
    r.lambda_bar = sol.lambda_bar;
    r.scale = sol.scale;
    r.lam = sol.lam;
    r.mu = sol.mu;
    r.usable = sol.usable;
    r.M = sol.M;
    r.behind = sol.behind;
    r.T_A = sol.T_A;
    r.T_B = sol.T_B;
    return r;
}

std::vector<std::tuple<int, double, double>> undistortedCenteredObservations(
    const OriCamera& cam, const std::vector<std::tuple<int, double, double>>& pts2d) {
    std::vector<std::tuple<int, double, double>> out;
    for (auto& [pid, ur, vr] : pts2d) {
        auto [ur2, vr2] = uncorrectedPixelND(cam, ur, vr);
        auto [u, v] = cam.ct.reducedToFull(ur2, vr2);
        out.emplace_back(pid, u - cam.W / 2.0, cam.H / 2.0 - v);
    }
    return out;
}

int groupCounter = 0;  // _group_counter

void combinations(int n, int k, std::vector<std::vector<int>>& out) {
    std::vector<int> c(k);
    for (int i = 0; i < k; ++i) c[i] = i;
    while (true) {
        out.push_back(c);
        int i = k - 1;
        while (i >= 0 && c[i] == n - k + i) --i;
        if (i < 0) break;
        c[i]++;
        for (int j = i + 1; j < k; ++j) c[j] = c[j - 1] + 1;
    }
}

std::set<int> livePointIds(const OriImage& img) {
    std::set<int> out;
    for (auto& p : img.points)
        if (!p.flag_deleted && p.err_count == 0 && p.point_id >= 0) out.insert(p.point_id);
    return out;
}
std::set<int> groupPointIds(const Group& g) {
    std::set<int> out;
    for (auto& [pid, _] : g.object_points) out.insert(pid);
    return out;
}
}  // namespace

// ===========================================================================
// 基础数学
// ===========================================================================

Eigen::Matrix3d skew(const Eigen::Vector3d& w) {
    Eigen::Matrix3d K;
    K << 0.0, -w[2], w[1], w[2], 0.0, -w[0], -w[1], w[0], 0.0;
    return K;
}

Eigen::Matrix3d rodrigues(const Eigen::Vector3d& w) {
    double th = w.norm();
    if (th <= EPS_GATE) return Eigen::Matrix3d::Identity();
    Eigen::Matrix3d K = skew(w / th);
    return Eigen::Matrix3d::Identity() + std::sin(th) * K + (1.0 - std::cos(th)) * (K * K);
}

Eigen::Vector3d rotvecFromMatrix(const Eigen::Matrix3d& R) {
    double tr = R.trace();
    double c = std::min(1.0, std::max(-1.0, (tr - 1.0) / 2.0));
    double th = std::acos(c);
    Eigen::Vector3d lin(R(2, 1) - R(1, 2), R(0, 2) - R(2, 0), R(1, 0) - R(0, 1));
    if (th <= EPS_GATE) return 0.5 * lin;
    if (std::abs(kPi - th) > 1e-7) return lin / (2.0 * std::sin(th)) * th;
    Eigen::Matrix3d A = (R + Eigen::Matrix3d::Identity()) / 2.0;
    int i = 0;
    if (A(1, 1) > A(0, 0)) i = 1;
    if (A(2, 2) > A(i, i)) i = 2;
    Eigen::Vector3d k = A.col(i) / A.col(i).norm();
    double sgn = 1.0;
    if ((rodrigues(k * th) - R).norm() > (rodrigues(-k * th) - R).norm()) sgn = -1.0;
    return k * th * sgn;
}

Eigen::Vector4d quatMul(const Eigen::Vector4d& p, const Eigen::Vector4d& q) {
    double px = p[0], py = p[1], pz = p[2], pw = p[3];
    double qx = q[0], qy = q[1], qz = q[2], qw = q[3];
    return Eigen::Vector4d(pw * qx + qw * px + (py * qz - pz * qy),
                           pw * qy + qw * py + (pz * qx - px * qz),
                           pw * qz + qw * pz + (px * qy - py * qx),
                           pw * qw - (px * qx + py * qy + pz * qz));
}

Eigen::Vector4d quatConj(const Eigen::Vector4d& q) {
    return Eigen::Vector4d(-q[0], -q[1], -q[2], q[3]);
}

Eigen::Vector3d normalizeVec(const Eigen::Vector3d& v) {
    double n = v.norm();
    if (n <= EPS_GATE) return Eigen::Vector3d::Zero();
    return v / n;
}

double angleBetween(const Eigen::Vector3d& u, const Eigen::Vector3d& v) {
    double nu = u.norm(), nv = v.norm();
    if (nu <= EPS_GATE || nv <= EPS_GATE) return 0.0;
    Eigen::Vector3d un = u / nu, vn = v / nv;
    double cr = un.cross(vn).norm();
    double dt = un.dot(vn);
    return std::atan2(std::min(1.0, cr), std::max(-1.0, dt));
}

CoordinateTransformation::CoordinateTransformation(double W_, double H_, double binx_, double biny_,
                                                   double offx_, double offy_)
    : W(W_), H(H_), binx(binx_), biny(biny_), offx(offx_), offy(offy_) {
    rw = W / binx;
    rh = H / biny;
}

std::pair<double, double> CoordinateTransformation::fullToReduced(double u, double v) const {
    return {(u - offx) / binx, (v - offy) / biny};
}

std::pair<double, double> CoordinateTransformation::reducedToFull(double ur, double vr) const {
    return {ur * binx + offx, vr * biny + offy};
}

OriCamera::OriCamera(int W_, int H_, std::shared_ptr<DistortionIO> io_, double c,
                     CoordinateTransformation ct_)
    : W(W_), H(H_), io(std::move(io_)),
      ct(ct_.W > 0 ? ct_ : CoordinateTransformation(W_, H_)) {
    io->C[CUR] = c;
}

UmeyamaResult umeyama(const Eigen::MatrixXd& P_src, const Eigen::MatrixXd& P_dst,
                      bool allow_reflection) {
    UmeyamaResult out;
    int n = (int)P_src.rows();
    Eigen::RowVector3d cs = P_src.colwise().mean();
    Eigen::RowVector3d cd = P_dst.colwise().mean();
    Eigen::MatrixXd A = P_src.rowwise() - cs;
    Eigen::MatrixXd B = P_dst.rowwise() - cd;
    Eigen::Matrix3d H = A.transpose() * B / n;
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(H, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d U = svd.matrixU();
    Eigen::Matrix3d Vt = svd.matrixV().transpose();
    double detVU = (Vt.transpose() * U.transpose()).determinant();
    Eigen::Matrix3d D = Eigen::Matrix3d::Identity();
    if (!allow_reflection) D(2, 2) = detVU > 0 ? 1.0 : -1.0;
    out.R = Vt.transpose() * D * U.transpose();
    double var = A.cwiseAbs2().sum() / n;
    if (var <= EPS_GATE) {
        out.s = 1.0;
    } else {
        out.s = svd.singularValues().dot(D.diagonal()) / var;
    }
    out.t = cd.transpose() - out.s * (out.R * cs.transpose());
    return out;
}

// ===========================================================================
// 投影族
// ===========================================================================

std::pair<double, double> undistort(const DistortionIO& io, double x, double y,
                                    std::optional<double> dist) {
    double d = dist ? *dist : io.dmin;
    double xi = x, yi = y;
    for (int i = 0; i < 20; ++i) {
        auto [cx, cy] = io.corrected_pixel(xi, yi, d);
        double dx = cx - xi, dy = cy - yi;
        double xn = x - dx, yn = y - dy;
        if ((xn - xi) * (xn - xi) + (yn - yi) * (yn - yi) <= 1e-20) break;
        xi = xn;
        yi = yn;
    }
    return {xi, yi};
}

std::pair<double, double> uncorrectedPixelND(const OriCamera& cam, double ur, double vr) {
    auto [u, v] = cam.ct.reducedToFull(ur, vr);
    double x = u - cam.W / 2.0;
    double y = cam.H / 2.0 - v;
    auto [xi, yi] = undistort(*cam.io, x, y);
    return cam.ct.fullToReduced(cam.W / 2.0 + xi, cam.H / 2.0 - yi);
}

Line3d computePixelRayND(const OriCamera& cam, const Eigen::Vector3d& X0, const Eigen::Matrix3d& R_c,
                         double ur, double vr) {
    auto [ur2, vr2] = uncorrectedPixelND(cam, ur, vr);
    auto [u, v] = cam.ct.reducedToFull(ur2, vr2);
    double c = cam.io->C[CUR];
    Line3d l;
    l.origin = X0;
    l.direction = R_c.transpose() *
                  normalizeVec(Eigen::Vector3d(u - cam.W / 2.0, cam.H / 2.0 - v, -c));
    return l;
}

namespace {
std::optional<std::pair<double, double>> projectCentered(const OriCamera& cam,
                                                         const Eigen::Matrix3d& R_c,
                                                         const Eigen::Vector3d& d, bool linear) {
    double den = R_c.row(2).dot(d);
    if (std::abs(den) <= EPS_GATE) return std::nullopt;
    double c = cam.io->C[CUR];
    double xn = -c * (R_c.row(0).dot(d)) / den;
    double yn = -c * (R_c.row(1).dot(d)) / den;
    if (linear) return std::make_pair(xn, yn);
    return cam.io->corrected_pixel(xn, yn, d.norm());
}
}  // namespace

std::pair<std::pair<double, double>, bool> computeImagePoint(const OriCamera& cam,
                                                             const Eigen::Vector3d& X0,
                                                             const Eigen::Matrix3d& R_c,
                                                             const Eigen::Vector3d& P, int variant) {
    Eigen::Vector3d d = P - X0;
    auto ctr = projectCentered(cam, R_c, d, variant == 2);
    if (!ctr) {
        if (variant == 1)
            return {{-std::numeric_limits<double>::max(), -std::numeric_limits<double>::max()},
                    false};
        return {{0.0, 0.0}, false};
    }
    auto [pxh, pyh] = *ctr;
    auto [ur, vr] = cam.ct.fullToReduced(cam.W / 2.0 + pxh, cam.H / 2.0 - pyh);
    if (variant == 1) return {{ur, vr}, true};
    bool ok = (0.0 <= ur && ur < cam.ct.rw) && (0.0 <= vr && vr < cam.ct.rh);
    return {{ur, vr}, ok};
}

// ===========================================================================
// Hinsken
// ===========================================================================

Eigen::Matrix3d createRotationMatrix(const Eigen::Vector4d& q) {
    double nn = q.norm();
    if (nn <= EPS_GATE) return Eigen::Matrix3d::Identity();
    double a = q[0] / nn, b = q[1] / nn, c = q[2] / nn, d = q[3] / nn;
    double a2 = a * a, b2 = b * b, c2 = c * c, d2 = d * d;
    double n = (a2 + d2 - b2 - c2) * (a2 + d2 - b2 - c2) + 4.0 * (a * b + c * d) * (a * b + c * d) +
               4.0 * (a * c - b * d) * (a * c - b * d);
    if (n <= EPS_GATE) return Eigen::Matrix3d::Identity();
    Eigen::Matrix3d M;
    M << a2 + d2 - b2 - c2, 2.0 * (a * b + c * d), 2.0 * (a * c - b * d), 2.0 * (a * b - c * d),
        d2 - a2 + b2 - c2, 2.0 * (a * d + b * c), 2.0 * (a * c + b * d), 2.0 * (b * c - a * d),
        d2 - a2 - b2 + c2;
    return M / n;
}

HinskenResult adjustmentHinsken(const Eigen::MatrixXd& raysA, const Eigen::MatrixXd& raysB,
                                std::optional<std::pair<Eigen::Vector4d, Eigen::Vector4d>> init,
                                const std::string& update) {
    std::string mode = update.empty() ? std::string("right_neg") : update;
    HinskenResult out;
    int n = (int)raysA.rows();
    if (n == 0 || raysB.rows() != n) return out;
    for (int i = 0; i < n; ++i) {
        if (raysA.row(i).norm() <= EPS_GATE || raysB.row(i).norm() <= EPS_GATE) return out;
    }
    Eigen::MatrixXd An(3, n), Bn(3, n);
    for (int i = 0; i < n; ++i) {
        An.col(i) = raysA.row(i).transpose().normalized();
        Bn.col(i) = raysB.row(i).transpose().normalized();
    }
    Eigen::Vector4d qA(0, 0, 0, 1), qB(0, 0, 0, 1);  // 双单位元
    if (init) {
        qA = init->first;
        qB = init->second;
    }
    double delta2 = std::numeric_limits<double>::infinity();
    int iters = 0;
    for (int it = 1; it <= HINSKEN_MAX_ITER; ++it) {
        iters = it;
        Eigen::Matrix3d RA = createRotationMatrix(qA);
        Eigen::Matrix3d RB = createRotationMatrix(qB);
        Eigen::MatrixXd a = RA * An;
        Eigen::MatrixXd b = RB * Bn;
        Eigen::VectorXd l(n);
        Eigen::Matrix<double, 5, Eigen::Dynamic> J(5, n);
        for (int i = 0; i < n; ++i) {
            double ax = a(0, i), ay = a(1, i), az = a(2, i);
            double bx = b(0, i), by = b(1, i), bz = b(2, i);
            l[i] = by * az - bz * ay;
            J(0, i) = ay * by + az * bz;
            J(1, i) = -ax * by;
            J(2, i) = -ax * bz;
            J(3, i) = ay * bx;
            J(4, i) = az * bx;
        }
        Eigen::Matrix<double, 5, 5> N = J * J.transpose();
        Eigen::Matrix<double, 5, 1> rhs = J * l;
        auto x = denseCholeskySolve(N, -rhs);
        if (!x) {
            out.iters = iters;
            out.delta2 = delta2;
            out.qA = qA;
            out.qB = qB;
            return out;
        }
        qA = quatStep(qA, x->head<3>(), mode);
        qB = quatStep(qB, Eigen::Vector3d(0.0, (*x)[3], (*x)[4]), mode);
        auto gA = quatUnitGuard(qA);
        auto gB = quatUnitGuard(qB);
        if (!gA || !gB) {
            out.iters = iters;
            out.delta2 = delta2;
            out.qA = qA;
            out.qB = qB;
            return out;
        }
        qA = *gA;
        qB = *gB;
        delta2 = x->squaredNorm();
        if (delta2 <= HINSKEN_CONVERGE) {
            out.ok = true;
            out.T_A = createRotationMatrix(qA);
            out.T_B = createRotationMatrix(qB);
            out.iters = iters;
            out.delta2 = delta2;
            out.qA = qA;
            out.qB = qB;
            return out;
        }
    }
    out.iters = iters;
    out.delta2 = delta2;
    out.qA = qA;
    out.qB = qB;
    return out;
}

std::pair<bool, double> checkHinsken(const Eigen::MatrixXd& raysA, const Eigen::MatrixXd& raysB,
                                     const Eigen::Matrix3d& T_A, const Eigen::Matrix3d& T_B,
                                     double threshold_rad) {
    std::vector<Eigen::Vector3d> normals;
    int n = std::min((int)raysA.rows(), (int)raysB.rows());
    for (int i = 0; i < n; ++i) {
        double na = raysA.row(i).norm(), nb = raysB.row(i).norm();
        if (na <= EPS_GATE || nb <= EPS_GATE) continue;
        Eigen::Vector3d e = (T_A * (raysA.row(i).transpose() / na))
                                .cross(T_B * (raysB.row(i).transpose() / nb));
        double en = e.norm();
        if (en <= EPS_GATE) continue;
        normals.push_back(e / en);
    }
    int m = (int)normals.size();
    if (m == 0) return {false, 0.0};
    std::vector<std::vector<double>> ang(m, std::vector<double>(m, 0.0));
    for (int i = 0; i < m; ++i)
        for (int j = i + 1; j < m; ++j) {
            double dt = std::min(1.0, std::max(-1.0, normals[i].dot(normals[j])));
            double cr = std::sqrt(std::max(0.0, 1.0 - dt * dt));
            double a = std::atan2(cr, dt);
            ang[i][j] = ang[j][i] = a;
        }
    double max_rej = 0.0;
    std::vector<int> sel;
    std::function<bool(int, int)> dfs = [&](int depth, int start) -> bool {
        if (depth == 5) return true;
        for (int cand = start; cand < m; ++cand) {
            bool ok = true;
            for (int s_idx : sel) {
                double a = ang[cand][s_idx];
                if (a < threshold_rad) {
                    if (a > max_rej) max_rej = a;
                    ok = false;
                    break;
                }
            }
            if (ok) {
                sel.push_back(cand);
                if (dfs(depth + 1, cand + 1)) return true;
                sel.pop_back();
            }
        }
        return false;
    };
    bool found = dfs(0, 0);
    return {found, max_rej};
}

// ===========================================================================
// 后方交会族
// ===========================================================================

double truncatedMean(const Eigen::Ref<const Eigen::VectorXd>& v) {
    if (v.size() == 0) return std::numeric_limits<double>::quiet_NaN();
    double m0 = v.mean();
    double mad = (v.array() - m0).abs().mean();
    double acc = 0.0;
    int cnt = 0;
    for (int i = 0; i < v.size(); ++i)
        if (std::abs(v[i] - m0) < mad) {  // 严格不等
            acc += v[i];
            cnt++;
        }
    if (cnt == 0) return m0;
    return acc / cnt;
}

TriangulateResult triangulateModelPoints(const Eigen::Matrix3d& T_A, const Eigen::Matrix3d& T_B,
                                         const Eigen::MatrixXd& raysA_unit,
                                         const Eigen::MatrixXd& raysB_unit) {
    TriangulateResult out;
    int n = (int)raysA_unit.rows();
    Eigen::MatrixXd u = (T_A * raysA_unit.transpose()).transpose();
    Eigen::MatrixXd v = (T_B * raysB_unit.transpose()).transpose();
    Eigen::Vector3d OB(BASELINE_MODEL, 0.0, 0.0);
    Eigen::Vector3d q = -OB;
    out.lam = Eigen::VectorXd::Zero(n);
    out.mu = Eigen::VectorXd::Zero(n);
    out.usable.assign(n, 0);
    out.M = Eigen::MatrixXd::Zero(n, 3);
    for (int i = 0; i < n; ++i) {
        double udv = u.row(i).dot(v.row(i));
        double D = 1.0 - udv * udv;
        double lam = 0.0;
        if (D > DEPTH_DENOM_GATE) {
            lam = (udv * (v.row(i).dot(q.transpose())) - u.row(i).dot(q.transpose())) / D;
            out.usable[i] = 1;
        }
        out.lam[i] = lam;
        out.M.row(i) = u.row(i) * lam;
        out.mu[i] = (out.M.row(i) - OB.transpose()).dot(v.row(i));
    }
    return out;
}

SingleOrientationResult singleOrientation(const OriCamera& cam, const Eigen::MatrixXd& rays,
                                          const Eigen::MatrixXd& P, const Eigen::Vector3d& X0_guess,
                                          double gate) {
    SingleOrientationResult out;
    if (rays.rows() != P.rows() || rays.rows() == 0) {
        out.reason = "input";
        return out;
    }
    std::vector<char> okr;
    Eigen::MatrixXd rays_u = unitRows(rays, okr);
    for (char c : okr)
        if (!c) {
            out.reason = "ray_norm";
            return out;
        }
    Eigen::MatrixXd Pp = P.rowwise() + X0_guess.transpose();
    auto res = adjustmentHinsken(rays, Pp);
    if (!res.ok) {
        out.reason = "hinsken";
        return out;
    }
    auto [ok_rank, max_ang] = checkHinsken(rays, Pp, res.T_A, res.T_B, gate);
    if (!ok_rank) {
        out.reason = "rank";
        out.max_ang = max_ang;
        return out;
    }
    auto sol = composeResectionSolution(res.T_A, res.T_B, rays_u, rays, Pp, X0_guess, P);
    if (!sol.ok) return composeToSingle(sol);
    out = composeToSingle(sol);
    out.mad_metric = sol.mad_lambda;
    int n_tot = (int)P.rows();
    int n_behind = (int)sol.behind.size();
    if (0 < n_behind && n_behind < n_tot) {
        SingleOrientationResult fail;
        fail.ok = false;
        fail.reason = "behind_partial";
        fail.behind = sol.behind;
        return fail;
    }
    if (n_behind == n_tot) {
        auto alt = findAlternateCameraPosition(rays, Pp, P, X0_guess, res.T_A, res.T_B, rays_u,
                                               gate);
        if (!alt.ok) {
            SingleOrientationResult fail;
            fail.ok = false;
            fail.reason = "behind_unresolved";
            return fail;
        }
        SingleOrientationResult r2 = composeToSingle(alt);
        r2.mad_metric = sol.mad_lambda;  // 对偶支度量仍取主支 MAD
        r2.used_dual = true;
        return r2;
    }
    out.used_dual = false;
    return out;
}

double collinearityRms(const Eigen::Matrix3d& R_c, const Eigen::Vector3d& X0,
                       const Eigen::MatrixXd& rays, const Eigen::MatrixXd& P) {
    double c = rays.rows() ? -rays(0, 2) : 1.0;
    if (c == 0) c = 1.0;
    double total = 0.0;
    for (int i = 0; i < P.rows(); ++i) {
        Eigen::Vector3d d = P.row(i).transpose() - X0;
        double den = R_c.row(2).dot(d);
        if (std::abs(den) <= EPS_GATE) {
            total += 1e100;
            continue;
        }
        double ex = -c * (R_c.row(0).dot(d)) / den - rays(i, 0);
        double ey = -c * (R_c.row(1).dot(d)) / den - rays(i, 1);
        total += std::hypot(ex, ey);
    }
    return total / P.rows();
}

std::vector<Eigen::Vector3d> fanCandidates(const Eigen::Vector3d& v, const Eigen::Vector3d& half) {
    double L = v.norm();
    Eigen::Vector3d vv = v;
    if (L <= EPS_GATE) {
        vv = Eigen::Vector3d::UnitZ();
        L = half.norm();
        if (L <= EPS_GATE) L = 1.0;
    }
    Eigen::Vector3d uv = vv / vv.norm();
    Eigen::Vector3d a =
        std::abs(uv[0]) < 1e-9 ? Eigen::Vector3d::UnitX() : Eigen::Vector3d::UnitZ();
    Eigen::Vector3d u1 = normalizeVec(vv.cross(a));
    if (u1.norm() <= EPS_GATE) {
        a = Eigen::Vector3d::UnitY();
        u1 = normalizeVec(vv.cross(a));
    }
    Eigen::Vector3d u2 = normalizeVec(vv.cross(u1));
    auto L_of = [&](const Eigen::Vector3d& x) { return L * x.normalized(); };
    return {L_of(u1), L_of(u2), L_of(u1 + u2), L_of(vv + u1)};
}

CameraOrientationResult cameraOrientation(
    const OriCamera& cam,
    const std::vector<std::pair<Eigen::Vector2d, Eigen::Vector3d>>& pairs) {
    CameraOrientationResult out;
    double c = cam.io->C[CUR];
    if (pairs.empty()) return out;
    int N = (int)pairs.size();
    Eigen::MatrixXd rays(N, 3), P(N, 3);
    for (int i = 0; i < N; ++i) {
        rays(i, 0) = pairs[i].first[0];
        rays(i, 1) = pairs[i].first[1];
        rays(i, 2) = -c;
        P.row(i) = pairs[i].second.transpose();
    }
    Eigen::RowVector3d C = (P.colwise().maxCoeff() + P.colwise().minCoeff()) / 2.0;
    Eigen::RowVector3d h = (P.colwise().maxCoeff() - P.colwise().minCoeff()) / 2.0;
    Eigen::MatrixXd Pc = P.rowwise() - C;
    std::optional<CameraOrientationResult> best;
    int iter_count = 0;
    int no_improve_rounds = 0;
    for (int round = 0; round < 20; ++round) {  // 外环 ≤ 20 轮
        std::optional<Eigen::Vector3d> t_at_round_start;
        if (best) t_at_round_start = best->pos;
        std::vector<Eigen::Vector3d> X0_list;
        if (round == 0) {
            X0_list = {Eigen::Vector3d::Zero(), -h.transpose()};  // ① 中心 ② min 角
        } else {
            Eigen::Vector3d anchor =
                best ? best->pos_c : (Eigen::Vector3d::Ones() - C.transpose());
            auto fan = fanCandidates(anchor, h.transpose());
            X0_list = {fan[0], fan[1], anchor, fan[2], fan[3]};
        }
        std::optional<CameraOrientationResult> round_best;
        for (auto& X0g : X0_list) {
            iter_count++;
            auto r = singleOrientation(cam, rays, Pc, X0g);
            if (!r.ok) continue;
            double mad = r.mad_metric;
            if (!round_best || (mad <= round_best->mad && round_best->mad != mad)) {
                CameraOrientationResult cand;
                cand.mad = mad;
                cand.pos = r.X0 + C.transpose();
                cand.pos_c = r.X0;
                cand.R_c = r.R_c;
                round_best = cand;
            }
        }
        if (!round_best) return out;  // 轮内全败 → 整体失败
        if (!best || (round_best->mad <= best->mad && best->mad != round_best->mad)) {
            best = round_best;
            no_improve_rounds = 0;
        } else {
            no_improve_rounds += 1;
        }
        if (tSettled(best->pos, t_at_round_start)) break;
        if (no_improve_rounds >= 5) break;  // 连续 5 轮无改善
    }
    if (!best) return out;
    out = *best;
    out.ok = true;
    out.rms = collinearityRms(best->R_c, best->pos, rays, P);
    out.iter_count = iter_count;
    return out;
}

std::vector<std::vector<int>> enumerateSubsets(int n) {
    if (n < 7) return {};
    if (n < 10) {
        std::vector<std::vector<int>> out;
        combinations(n, RANSAC_SUBSET_SIZE, out);
        return out;
    }
    std::vector<std::vector<int>> subs;
    for (int i = 0; i < n; ++i) {
        std::vector<int> s;
        for (int j = 0; j < n; ++j)
            if (j != i) s.push_back(j);
        subs.push_back(std::move(s));
    }
    Rng rng(0);
    std::set<std::vector<int>> seen;
    for (int d = 0; d < RANSAC_RANDOM_DRAWS; ++d) {
        auto idx = rng.choice(static_cast<size_t>(n), RANSAC_SUBSET_SIZE);
        std::vector<int> iv(idx.begin(), idx.end());
        if (seen.count(iv)) continue;
        seen.insert(iv);
        subs.push_back(iv);
    }
    return subs;
}

bool checkDistances(const OriCamera& cam, const std::vector<std::pair<double, double>>& pixels) {
    int n = (int)pixels.size();
    if (n == 0) return false;
    double diag = std::hypot((double)cam.W, (double)cam.H);
    double dmin = MIN_PIXEL_DIST_FRAC * diag;
    double maxd = -1.0;
    int i_max = -1, j_max = -1;
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            double d = std::hypot(pixels[i].first - pixels[j].first,
                                  pixels[i].second - pixels[j].second);
            if (d < dmin) return false;
            if (d >= maxd) {  // 并列取最后一对
                maxd = d;
                i_max = i;
                j_max = j;
            }
        }
    }
    if (maxd < MAX_PIXEL_DIST_FRAC * diag) return false;
    for (int k = 0; k < n; ++k) {
        if (k == i_max || k == j_max) continue;
        double dik = std::hypot(pixels[k].first - pixels[i_max].first,
                                pixels[k].second - pixels[i_max].second);
        double djk = std::hypot(pixels[k].first - pixels[j_max].first,
                                pixels[k].second - pixels[j_max].second);
        if (maxd * TRIANGLE_EXTEND_FRAC < dik + djk) return true;
    }
    return false;
}

std::vector<std::vector<int>> resectionSubsets(int n) {
    std::vector<std::vector<int>> subs;
    if (n < 9) {
        combinations(n, 5, subs);
        return subs;
    }
    for (int i = 0; i < n; ++i) {
        std::vector<int> s;
        for (int j = 0; j < n; ++j)
            if (j != i) s.push_back(j);
        subs.push_back(std::move(s));
    }
    Rng rng(0);
    for (int d = 0; d < 1001; ++d) {  // 1001 次固定种子随机 5 子集（不去重）
        auto idx = rng.choice(static_cast<size_t>(n), 5);
        subs.emplace_back(idx.begin(), idx.end());
    }
    return subs;
}

ResectionRobustResult resectionRobust(
    const OriCamera& cam, const std::vector<std::tuple<int, double, double>>& pts2D,
    const std::vector<std::pair<int, Eigen::Vector3d>>& pts3D, double max_rms,
    const std::function<void(const std::vector<int>&)>& on_subset) {
    ResectionRobustResult out;
    std::map<int, Eigen::Vector3d> by_id;
    for (auto& [pid, P] : pts3D) by_id[pid] = P;
    // 求解口径（去畸变居中）与分区口径（原始 reduced）分行对齐
    std::vector<std::tuple<int, double, double>> obs;
    std::vector<std::pair<double, double>> pix_raw;
    for (auto& [pid, x, y] : pts2D) {
        if (!by_id.count(pid)) continue;
        auto [ur2, vr2] = uncorrectedPixelND(cam, x, y);
        auto [u, v] = cam.ct.reducedToFull(ur2, vr2);
        obs.emplace_back(pid, u - cam.W / 2.0, cam.H / 2.0 - v);
        pix_raw.emplace_back(x, y);
    }
    int n = (int)obs.size();
    if (n < RESECTION_MIN_POINTS) return out;
    std::vector<int> ids;
    for (auto& [pid, x, y] : obs) ids.push_back(pid);

    auto solve = [&](const std::vector<int>& idx) -> CameraOrientationResult {
        std::vector<std::pair<Eigen::Vector2d, Eigen::Vector3d>> pairs;
        for (int i : idx)
            pairs.emplace_back(Eigen::Vector2d(std::get<1>(obs[i]), std::get<2>(obs[i])),
                               by_id[std::get<0>(obs[i])]);
        return cameraOrientation(cam, pairs);
    };

    std::vector<std::vector<int>> attempts;
    attempts.emplace_back();
    for (int i = 0; i < n; ++i) attempts.back().push_back(i);
    for (auto& s : resectionSubsets(n)) attempts.push_back(std::move(s));
    int iter_total = 0;
    for (size_t ai = 0; ai < attempts.size(); ++ai) {
        const auto& S = attempts[ai];
        if (ai > 0) {
            if (on_subset) on_subset(S);
            std::vector<std::pair<double, double>> pixs;
            for (int i : S) pixs.push_back(pix_raw[i]);
            if (!checkDistances(cam, pixs)) continue;
        }
        auto r = solve(S);
        iter_total += r.iter_count + 1;
        if (!(r.ok && 0.0 <= r.rms && r.rms < max_rms)) continue;
        std::vector<int> erroneous;
        std::vector<int> keep;
        for (int i = 0; i < n; ++i) {
            auto [proj, okp] = computeImagePointChecked(cam, r.pos, r.R_c, by_id[ids[i]]);
            if (okp) {
                double ex = proj.first - pix_raw[i].first;
                double ey = proj.second - pix_raw[i].second;
                if (std::hypot(ex, ey) < 2.0 * max_rms) {
                    keep.push_back(i);
                    continue;
                }
            }
            erroneous.push_back(ids[i]);
        }
        if ((int)keep.size() >= 5 && (int)keep.size() >= (n >> 1)) {
            if (erroneous.empty()) {
                out.ok = true;
                out.rms = r.rms;
                out.pos = r.pos;
                out.R_c = r.R_c;
                out.iter_count = iter_total;
                return out;
            }
            auto r2 = solve(keep);  // 幸存者重定向
            iter_total += r2.iter_count + 1;
            out.ok = r2.ok;
            out.rms = r2.ok ? r2.rms : -1.0;
            out.pos = r2.ok ? r2.pos : r.pos;
            out.R_c = r2.ok ? r2.R_c : r.R_c;
            out.erroneous_ids = erroneous;
            out.iter_count = iter_total;
            return out;
        }
        out.ok = true;
        out.rms = r.rms;
        out.pos = r.pos;
        out.R_c = r.R_c;
        out.erroneous_ids = erroneous;
        out.iter_count = iter_total;
        return out;
    }
    out.iter_count = iter_total;
    return out;
}

// ===========================================================================
// 相对定向族
// ===========================================================================

RelOriCoreResult relativeOrientationPointsCore(
    const OriCamera& cam1, const OriCamera& cam2,
    const std::vector<std::pair<Eigen::Vector2d, Eigen::Vector2d>>& pairs, double gate) {
    RelOriCoreResult out;
    double c1 = cam1.io->C[CUR], c2 = cam2.io->C[CUR];
    int n = (int)pairs.size();
    if (n < RELO_MIN_COMMON) {
        out.ret = -1.0;
        return out;
    }
    Eigen::MatrixXd r1(n, 3), r2(n, 3);
    for (int i = 0; i < n; ++i) {
        r1.row(i) = Eigen::Vector3d(pairs[i].first[0], pairs[i].first[1], -c1);
        r2.row(i) = Eigen::Vector3d(pairs[i].second[0], pairs[i].second[1], -c2);
    }
    auto res = adjustmentHinsken(r1, r2);
    if (!res.ok) {
        out.ret = -1.0;
        return out;
    }
    auto [ok_rank, max_ang] = checkHinsken(r1, r2, res.T_A, res.T_B, gate);
    if (!ok_rank) {
        out.ret = -3.0 - max_ang;
        out.max_ang = max_ang;
        return out;
    }
    auto axis_gate_ok = [](const Eigen::Matrix3d& T1_, const Eigen::Matrix3d& T2_) {
        Eigen::Vector3d axis1 = T1_ * Eigen::Vector3d::UnitZ();
        Eigen::Vector3d axis2 = T2_ * Eigen::Vector3d::UnitZ();
        double ang = angleBetween(axis1, axis2);
        return std::make_pair(30.0 * kPi / 180.0 <= ang && ang <= 150.0 * kPi / 180.0, ang);
    };
    Eigen::Matrix3d T1 = res.T_A, T2 = res.T_B;
    std::vector<char> ok1, ok2;
    Eigen::MatrixXd u1 = unitRows(r1, ok1);
    Eigen::MatrixXd u2 = unitRows(r2, ok2);
    for (char c : ok1)
        if (!c) {
            out.ret = -1.0;
            return out;
        }
    for (char c : ok2)
        if (!c) {
            out.ret = -1.0;
            return out;
        }

    struct BuildResult {
        bool valid = false;
        Eigen::Vector3d pos1 = Eigen::Vector3d::Zero(), pos2 = Eigen::Vector3d::Zero();
        Eigen::Matrix3d Rc1 = Eigen::Matrix3d::Identity(), Rc2 = Eigen::Matrix3d::Identity();
        Eigen::VectorXd lam, mu;
        Eigen::MatrixXd M;
        std::vector<char> usable;
        int cntA = 0, cntB = 0;
        double rms = 0.0;
    };
    auto linear_pair_rms = [&](const Eigen::Vector3d& pos1, const Eigen::Matrix3d& Rc1,
                               const Eigen::Vector3d& pos2, const Eigen::Matrix3d& Rc2,
                               const Eigen::MatrixXd& M) {
        double total = 0.0;
        int cnt = 0;
        for (int i = 0; i < M.rows(); ++i) {
            for (int side = 0; side < 2; ++side) {
                const Eigen::Vector3d& pos = side == 0 ? pos1 : pos2;
                const Eigen::Matrix3d& Rc = side == 0 ? Rc1 : Rc2;
                double c = side == 0 ? c1 : c2;
                const Eigen::Vector2d& obs = side == 0 ? pairs[i].first : pairs[i].second;
                Eigen::Vector3d d = M.row(i).transpose() - pos;
                double den = Rc.row(2).dot(d);
                if (std::abs(den) <= EPS_GATE) {
                    total += 1e100;
                } else {
                    double ex = -c * (Rc.row(0).dot(d)) / den - obs[0];
                    double ey = -c * (Rc.row(1).dot(d)) / den - obs[1];
                    total += std::hypot(ex, ey);
                }
                cnt++;
            }
        }
        return cnt ? total / cnt : std::numeric_limits<double>::infinity();
    };
    auto build = [&](const Eigen::Matrix3d& T1_, const Eigen::Matrix3d& T2_) -> BuildResult {
        BuildResult b;
        b.pos1 = Eigen::Vector3d::Zero();
        b.pos2 = Eigen::Vector3d(BASELINE_MODEL, 0.0, 0.0);
        b.Rc1 = T1_.transpose();
        b.Rc2 = T2_.transpose();
        auto tri = triangulateModelPoints(T1_, T2_, u1, u2);
        int usable_cnt = std::accumulate(tri.usable.begin(), tri.usable.end(), 0);
        if (usable_cnt < 3) return b;
        for (int i = 0; i < (int)tri.usable.size(); ++i)
            if (tri.usable[i]) {
                if (tri.lam[i] < 0.0) b.cntA++;
                if (tri.mu[i] < 0.0) b.cntB++;
            }
        b.lam = tri.lam;
        b.mu = tri.mu;
        b.M = tri.M;
        b.usable = tri.usable;
        b.rms = linear_pair_rms(b.pos1, b.Rc1, b.pos2, b.Rc2, tri.M);
        b.valid = true;
        return b;
    };

    auto sol = build(T1, T2);
    auto [primary_axis_ok, primary_ang] = axis_gate_ok(T1, T2);
    bool have_primary_rms = sol.valid;
    double primary_rms = sol.valid ? sol.rms : 0.0;
    std::optional<BuildResult> accepted;
    if (sol.valid && primary_axis_ok && sol.cntA == sol.cntB && sol.cntA == 0) accepted = sol;
    if (!accepted) {
        for (auto& [T1c, T2c] : dualCandidates(T1, T2)) {
            auto [ax_ok, ang] = axis_gate_ok(T1c, T2c);
            (void)ang;
            if (!ax_ok) continue;
            auto cand = build(T1c, T2c);
            if (!cand.valid) continue;
            if (cand.cntA == 0 && cand.cntB == 0) {
                if (have_primary_rms &&
                    std::abs(cand.rms - primary_rms) > std::max(1e-9, 0.5 * primary_rms))
                    continue;
                accepted = cand;
                break;
            }
        }
    }
    if (!accepted) {
        if (!sol.valid) {
            out.ret = -1.0;
            return out;
        }
        if (!primary_axis_ok) {
            out.ret = -2.0;
            out.axis_angle = primary_ang;
            return out;
        }
        out.ret = -1.0;
        return out;
    }
    Eigen::RowVector3d center =
        (accepted->M.colwise().maxCoeff() + accepted->M.colwise().minCoeff()) / 2.0;
    out.ret = accepted->rms;
    out.has_pose = true;
    out.pos1 = accepted->pos1 - center.transpose();
    out.pos2 = accepted->pos2 - center.transpose();
    out.Rc1 = accepted->Rc1;
    out.Rc2 = accepted->Rc2;
    out.M = accepted->M.rowwise() - center;
    out.lam = accepted->lam;
    out.mu = accepted->mu;
    out.max_ang = max_ang;
    out.axis_angle = primary_ang;
    out.T1 = accepted->Rc1.transpose();
    out.T2 = accepted->Rc2.transpose();
    return out;
}

std::pair<double, std::vector<int>> orientOtherPoints(
    const OriCamera& cam1, const OriCamera& cam2, const PoseRT& pose1, const PoseRT& pose2,
    const std::vector<std::tuple<int, Eigen::Vector2d, Eigen::Vector2d>>& other_pairs,
    double max_rms) {
    double c1 = cam1.io->C[CUR], c2 = cam2.io->C[CUR];
    double total = 0.0;
    std::vector<int> erroneous;
    int k = 0;
    for (auto& [pid, obs1, obs2] : other_pairs) {
        Eigen::Vector3d d1 = pose1.R.transpose() * normalizeVec(Eigen::Vector3d(obs1[0], obs1[1], -c1));
        Eigen::Vector3d d2 = pose2.R.transpose() * normalizeVec(Eigen::Vector3d(obs2[0], obs2[1], -c2));
        Eigen::Vector3d q = pose1.X0 - pose2.X0;
        double udv = d1.dot(d2);
        double D = 1.0 - udv * udv;
        if (D <= DEPTH_DENOM_GATE) {
            erroneous.push_back(pid);
            continue;
        }
        double s = ((udv * q.dot(d2)) - q.dot(d1)) / D;
        Eigen::Vector3d M = pose1.X0 + s * d1;
        double res = 0.0;
        for (int side = 0; side < 2; ++side) {
            const Eigen::Vector3d& X0 = side == 0 ? pose1.X0 : pose2.X0;
            const Eigen::Matrix3d& R = side == 0 ? pose1.R : pose2.R;
            double c = side == 0 ? c1 : c2;
            const Eigen::Vector2d& obs = side == 0 ? obs1 : obs2;
            Eigen::Vector3d d = M - X0;
            double den = R.row(2).dot(d);
            if (std::abs(den) <= EPS_GATE) {
                res += 1e100;
                continue;
            }
            double ex = -c * (R.row(0).dot(d)) / den - obs[0];
            double ey = -c * (R.row(1).dot(d)) / den - obs[1];
            res += std::hypot(ex, ey);
        }
        double per = res / 2.0;
        total += per;
        k++;
        if (per > max_rms) erroneous.push_back(pid);
    }
    return {k ? total / k : std::numeric_limits<double>::infinity(), erroneous};
}

RelOriRobustResult relativeOrientationRobust(
    const OriCamera& cam1, const OriCamera& cam2,
    const std::vector<std::tuple<int, double, double>>& pts1,
    const std::vector<std::tuple<int, double, double>>& pts2, double max_rms,
    const std::function<void(const std::vector<int>&)>& on_subset,
    const std::function<void(const RelOriCoreResult&)>& on_core_ret) {
    RelOriRobustResult out;
    std::map<int, const std::tuple<int, double, double>*> m2;
    for (auto& p : pts2) m2[std::get<0>(p)] = &p;
    std::vector<std::tuple<int, double, double>> L1, L2;
    for (auto& p : pts1) {
        auto it = m2.find(std::get<0>(p));
        if (it != m2.end()) {
            L1.push_back(p);
            L2.push_back(*it->second);
        }
    }
    int n = (int)L1.size();
    if (n < RELO_MIN_COMMON) {
        out.ret = -1.0;
        return out;
    }
    std::vector<std::array<Eigen::Vector2d, 4>> obsC;  // {x̃1,ỹ1 | x̃2,ỹ2 | ur1,vr1 | ur2,vr2}
    std::vector<int> pids;
    for (int i = 0; i < n; ++i) {
        auto [u1, v1] = uncorrectedPixelND(cam1, std::get<1>(L1[i]), std::get<2>(L1[i]));
        auto [uf1, vf1] = cam1.ct.reducedToFull(u1, v1);
        auto [u2, v2] = uncorrectedPixelND(cam2, std::get<1>(L2[i]), std::get<2>(L2[i]));
        auto [uf2, vf2] = cam2.ct.reducedToFull(u2, v2);
        obsC.push_back({Eigen::Vector2d(uf1 - cam1.W / 2.0, cam1.H / 2.0 - vf1),
                        Eigen::Vector2d(uf2 - cam2.W / 2.0, cam2.H / 2.0 - vf2),
                        Eigen::Vector2d(std::get<1>(L1[i]), std::get<2>(L1[i])),
                        Eigen::Vector2d(std::get<1>(L2[i]), std::get<2>(L2[i]))});
        pids.push_back(std::get<0>(L1[i]));
    }
    auto core_for = [&](const std::vector<int>& idx) -> RelOriCoreResult {
        std::vector<std::pair<Eigen::Vector2d, Eigen::Vector2d>> pairs;
        for (int i : idx) pairs.emplace_back(obsC[i][0], obsC[i][1]);
        return relativeOrientationPointsCore(cam1, cam2, pairs);
    };
    std::vector<int> all(n);
    std::iota(all.begin(), all.end(), 0);
    auto ret = core_for(all);
    if (on_core_ret) on_core_ret(ret);
    auto finish_robust = [&](const RelOriCoreResult& core, const std::vector<int>& idx) {
        RelOriRobustResult r;
        r.ret = core.ret;
        r.core = core;
        r.has_pose = true;
        r.pose1 = PoseRT{core.pos1, core.Rc1};
        r.pose2 = PoseRT{core.pos2, core.Rc2};
        r.solved_ids = std::set<int>(idx.begin(), idx.end());
        std::vector<std::tuple<int, Eigen::Vector2d, Eigen::Vector2d>> other_pairs;
        for (int i = 0; i < n; ++i)
            if (!r.solved_ids.count(i)) other_pairs.emplace_back(pids[i], obsC[i][0], obsC[i][1]);
        auto [rms, erroneous] = orientOtherPoints(cam1, cam2, r.pose1, r.pose2, other_pairs, max_rms);
        (void)rms;
        r.erroneous_ids = erroneous;
        for (int k_i = 0; k_i < (int)idx.size(); ++k_i)
            r.model_points[pids[idx[k_i]]] = core.M.row(k_i).transpose();
        return r;
    };
    if (0.0 <= ret.ret && ret.ret < max_rms) return finish_robust(ret, all);
    std::optional<double> best_ang;
    std::vector<std::pair<double, double>> pix1, pix2;
    for (auto& o : obsC) {
        pix1.emplace_back(o[2][0], o[2][1]);
        pix2.emplace_back(o[3][0], o[3][1]);
    }
    for (auto& S : enumerateSubsets(n)) {
        if (on_subset) on_subset(S);
        std::vector<std::pair<double, double>> p1, p2;
        for (int i : S) {
            p1.push_back(pix1[i]);
            p2.push_back(pix2[i]);
        }
        if (!(checkDistances(cam1, p1) && checkDistances(cam2, p2))) continue;
        auto r = core_for(S);
        if (on_core_ret) on_core_ret(r);
        if (0.0 <= r.ret && r.ret < max_rms) return finish_robust(r, S);
        if (r.ret <= -3.0) {
            double ang = decodeMaxAng(r.ret);
            best_ang = best_ang ? std::max(*best_ang, ang) : ang;
        }
    }
    if (best_ang) {
        out.ret = -3.0 - *best_ang;
        return out;
    }
    if (n < 7) {
        out.ret = ret.ret <= -3.0 ? ret.ret : -1.0;
        return out;
    }
    out.ret = -1.0;
    return out;
}

std::tuple<bool, std::shared_ptr<Group>, RelOriRobustResult> relativeOrientationImages(
    const std::shared_ptr<OriImage>& img1, const std::shared_ptr<OriImage>& img2, double max_rms,
    const std::function<double(Group&, int)>& bba,
    const std::function<void(const std::string&)>& log) {
    auto do_log = [&](const std::string& m) {
        if (log) log(m);
    };
    std::map<int, const OriImagePoint*> pts1, pts2;
    for (auto& p : img1->points)
        if (!p.flag_deleted && p.err_count == 0 && p.point_id >= 0) pts1[p.point_id] = &p;
    for (auto& p : img2->points)
        if (!p.flag_deleted && p.err_count == 0 && p.point_id >= 0) pts2[p.point_id] = &p;
    std::vector<int> common_ids;
    for (auto& [pid, _] : pts1)
        if (pts2.count(pid)) common_ids.push_back(pid);
    std::sort(common_ids.begin(), common_ids.end());
    do_log("Relative orientation image 0 (0) and image 0 (0) (" +
           std::to_string(common_ids.size()) + " common points)");
    std::vector<std::tuple<int, double, double>> L1, L2;
    for (int pid : common_ids) {
        L1.emplace_back(pid, pts1[pid]->ur, pts1[pid]->vr);
        L2.emplace_back(pid, pts2[pid]->ur, pts2[pid]->vr);
    }
    auto rr = relativeOrientationRobust(*img1->camera, *img2->camera, L1, L2, max_rms);
    if (-3.0 < rr.ret && rr.ret < 0.0) {
        do_log("The orientation is not possible.");
        return {false, nullptr, rr};
    }
    if (rr.ret <= -3.0) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.6f", decodeMaxAng(rr.ret));
        do_log(std::string("Orientation not possible. (Max. observation plane angle: ") + buf + ")");
        return {false, nullptr, rr};
    }
    groupCounter += 1;
    auto group = std::make_shared<Group>();
    group->name = "Group " + std::to_string(groupCounter);
    img1->pose = PoseRT{rr.pose1.X0, rr.pose1.R};
    img2->pose = PoseRT{rr.pose2.X0, rr.pose2.R};
    group->images = {img1, img2};
    for (auto& [pid, M] : rr.model_points) group->object_points[pid] = OriObjectPoint{pid, M};
    std::set<int> err_set(rr.erroneous_ids.begin(), rr.erroneous_ids.end());
    for (OriImage* img : {img1.get(), img2.get()})
        for (auto& p : img->points)
            if (err_set.count(p.point_id)) p.flag_deleted = true;
    if (bba) {
        try {
            bba(*group, 0);
            bba(*group, 1);
        } catch (const std::exception& exc) {
            img1->pose.reset();
            img2->pose.reset();
            do_log(std::string("bba failed: ") + exc.what());
            return {false, nullptr, rr};
        }
    }
    return {true, group, rr};
}

bool checkThirdCamera(const Group& group, const Eigen::Vector3d& pos_new) {
    if (group.images.size() != 2) return true;
    Eigen::Vector3d C1 = group.images[0]->pose->X0;
    Eigen::Vector3d C2 = group.images[1]->pose->X0;
    Eigen::Vector3d nvec = (C1 - pos_new).cross(C2 - pos_new);
    if (nvec.norm() < 1e-9) return false;
    int n_pos = 0, n_neg = 0;
    for (auto& [pid, op] : group.object_points) {
        (void)pid;
        double s = nvec.dot(op.P - pos_new);
        if (std::abs(s) < 1e-9) return false;
        if (s >= 0.0)
            n_pos++;
        else
            n_neg++;
    }
    return !(n_pos != 0 && n_neg != 0);
}

bool joinGroups(Group& g1, Group& g2, const std::function<double(Group&, int)>& bba) {
    std::vector<int> common;
    for (auto& [pid, _] : g1.object_points)
        if (g2.object_points.count(pid)) common.push_back(pid);
    std::sort(common.begin(), common.end());
    if ((int)common.size() < 3) return false;
    Eigen::MatrixXd P1(common.size(), 3), P2(common.size(), 3);
    for (size_t i = 0; i < common.size(); ++i) {
        P1.row(i) = g1.object_points[common[i]].P.transpose();
        P2.row(i) = g2.object_points[common[i]].P.transpose();
    }
    auto um = umeyama(P2, P1, false);
    for (auto& [pid, op] : g2.object_points) op.P = um.s * (um.R * op.P) + um.t;
    for (auto& img : g2.images) {
        PoseRT p = *img->pose;
        img->pose = PoseRT{um.s * (um.R * p.X0) + um.t, p.R * um.R.transpose()};
    }
    for (auto& img : g2.images) g1.images.push_back(img);
    for (auto& [pid, op] : g2.object_points) g1.object_points.emplace(pid, op);
    g2.images.clear();
    g2.object_points.clear();
    if (bba) bba(g1, 1);
    return true;
}

std::pair<bool, ResectionRobustResult> cameraOrientationGroup(
    Calibration& calib, const std::shared_ptr<OriImage>& img, Group& group, double max_residual,
    const std::function<double(Group&, int)>& bba,
    const std::function<void(const std::string&)>& log) {
    auto do_log = [&](const std::string& m) {
        if (log) log(m);
    };
    std::vector<std::tuple<int, double, double>> pts2D;
    for (auto& p : img->points) {
        if (p.flag_deleted || p.err_count != 0) continue;
        if (group.object_points.count(p.point_id)) pts2D.emplace_back(p.point_id, p.ur, p.vr);
    }
    std::vector<std::pair<int, Eigen::Vector3d>> pts3D;
    for (auto& [pid, op] : group.object_points) pts3D.emplace_back(pid, op.P);
    auto rr = resectionRobust(*img->camera, pts2D, pts3D, max_residual);
    if (!rr.ok || rr.rms >= max_residual) {
        do_log("The orientation deviation is too high.");
        calib.consecutive_failures += 1;
        return {false, rr};
    }
    if (!checkThirdCamera(group, rr.pos)) {
        do_log("Image on a plane with object points.");
        calib.consecutive_failures += 1;
        return {false, rr};
    }
    calib.consecutive_failures = 0;
    img->pose = PoseRT{rr.pos, rr.R_c};
    group.images.push_back(img);  // 插入组
    if (bba) {
        try {
            bba(group, 1);
            bba(group, 2);
        } catch (const std::exception& exc) {
            for (size_t i = 0; i < group.images.size(); ++i)
                if (group.images[i] == img) {
                    group.images.erase(group.images.begin() + i);
                    break;
                }
            img->pose.reset();
            do_log(std::string("bba failed: ") + exc.what());
            return {false, rr};
        }
    }
    std::set<int> err_set(rr.erroneous_ids.begin(), rr.erroneous_ids.end());
    for (auto& p : img->points)
        if (err_set.count(p.point_id)) p.flag_deleted = true;
    return {true, rr};
}

// ===========================================================================
// Calibration 链结策略循环
// ===========================================================================

int Calibration::imageIndex(const OriImage* im) const {
    for (size_t i = 0; i < images.size(); ++i)
        if (images[i].get() == im) return (int)i;
    return -1;
}

Calibration::StrategyResult Calibration::getStrategy(
    const std::set<std::tuple<std::string, int, int>>& exclude) {
    StrategyResult out;
    out.kind = 0;
    std::vector<std::shared_ptr<OriImage>> unoriented;
    for (auto& im : images)
        if (!im->oriented()) unoriented.push_back(im);
    {  // Strategy 2：单像进组
        struct Cand {
            int cnt = 0;
            std::tuple<std::string, int, int> key{"", 0, 0};
            std::shared_ptr<Group> g;
            std::shared_ptr<OriImage> im;
        };
        std::optional<Cand> best2;
        for (size_t gi = 0; gi < groups.size(); ++gi) {
            auto ids_g = groupPointIds(*groups[gi]);
            for (auto& im : unoriented) {
                std::tuple<std::string, int, int> key("s2", (int)gi, imageIndex(im.get()));
                if (exclude.count(key)) continue;
                auto ids_im = livePointIds(*im);
                int cnt = 0;
                for (int x : ids_im)
                    if (ids_g.count(x)) cnt++;
                if (cnt > 2 && (!best2 || cnt > best2->cnt)) best2 = Cand{cnt, key, groups[gi], im};
            }
        }
        if (best2) {
            out.kind = 2;
            out.ga = best2->g;
            out.ib = best2->im;
            out.key = best2->key;
            return out;
        }
    }
    {  // Strategy 3：组间合并
        struct Cand {
            int cnt = 0;
            std::tuple<std::string, int, int> key{"", 0, 0};
            std::shared_ptr<Group> g1, g2;
        };
        std::optional<Cand> best3;
        for (size_t i = 0; i < groups.size(); ++i) {
            for (size_t j = 0; j < groups.size(); ++j) {
                if (i == j) continue;
                std::tuple<std::string, int, int> key("s3", (int)i, (int)j);
                if (exclude.count(key) || merged_pairs.count(key)) continue;
                int cnt = 0;
                for (auto& [pid, _] : groups[i]->object_points)
                    if (groups[j]->object_points.count(pid)) cnt++;
                if (cnt > 2 && (!best3 || cnt > best3->cnt))
                    best3 = Cand{cnt, key, groups[i], groups[j]};
            }
        }
        if (best3) {
            out.kind = 3;
            out.ga = best3->g1;
            out.gb = best3->g2;
            out.key = best3->key;
            return out;
        }
    }
    {  // Strategy 1：新像对
        struct Cand {
            int cnt = 0;
            std::tuple<std::string, int, int> key{"", 0, 0};
            std::shared_ptr<OriImage> im1, im2;
        };
        std::optional<Cand> best1;
        for (size_t i1 = 0; i1 < unoriented.size(); ++i1) {
            auto ids1 = livePointIds(*unoriented[i1]);
            for (size_t i2 = 0; i2 < unoriented.size(); ++i2) {
                if (unoriented[i2] == unoriented[i1]) continue;
                int a = imageIndex(unoriented[i1].get()), b = imageIndex(unoriented[i2].get());
                std::tuple<std::string, int, int> key =
                    a < b ? std::make_tuple("s1", a, b) : std::make_tuple("s1", b, a);
                if (exclude.count(key)) continue;
                auto ids2 = livePointIds(*unoriented[i2]);
                int cnt = 0;
                for (int x : ids1)
                    if (ids2.count(x)) cnt++;
                if (cnt > 4 &&
                    (!best1 || cnt > best1->cnt || (cnt == best1->cnt && key < best1->key)))
                    best1 = Cand{cnt, key, unoriented[i1], unoriented[i2]};
            }
        }
        if (best1) {
            out.kind = 1;
            out.ia = best1->im1;
            out.ib = best1->im2;
            out.key = best1->key;
            return out;
        }
    }
    return out;
}

bool Calibration::orientation(double max_residual, std::optional<double> max_rel_rms) {
    double mrr = max_rel_rms ? *max_rel_rms : max_residual;
    std::set<std::tuple<std::string, int, int>> exclude;
    while (true) {
        auto strat = getStrategy(exclude);
        if (strat.kind == 0) break;
        strategy_trace.push_back(strat.kind);
        bool ok = false;
        if (strat.kind == 1) {
            auto [ok1, group, info] =
                relativeOrientationImages(strat.ia, strat.ib, mrr, bba, log_fn);
            (void)info;
            ok = ok1;
            if (ok) groups.push_back(group);
        } else if (strat.kind == 2) {
            auto [ok2, rr] =
                cameraOrientationGroup(*this, strat.ib, *strat.ga, max_residual, bba, log_fn);
            (void)rr;
            ok = ok2;
            if (ok) absorbImagePoints(*strat.ib, *strat.ga);
        } else if (strat.kind == 3) {
            ok = joinGroups(*strat.ga, *strat.gb, bba);
            if (ok) {
                merged_pairs.insert(strat.key);
                for (size_t i = 0; i < groups.size(); ++i)
                    if (groups[i] == strat.gb) {
                        groups.erase(groups.begin() + i);
                        break;
                    }
            }
        }
        if (!ok) exclude.insert(strat.key);
    }
    for (auto& im : images)
        if (!im->oriented()) sparse_image_flags.insert(imageIndex(im.get()));
    bool any_unoriented = false;
    for (auto& im : images)
        if (!im->oriented()) any_unoriented = true;
    if (!images.empty() && any_unoriented) {
        for (size_t gi = 0; gi < groups.size(); ++gi) blocked_group_flags.insert((int)gi);
    }
    for (auto& im : images)
        if (!im->oriented()) return false;
    return true;
}

void Calibration::absorbImagePoints(OriImage& img, Group& group) {
    (void)img;
    std::map<int, std::vector<std::pair<OriImage*, const OriImagePoint*>>> by_pid;
    for (auto& gimg : group.images) {
        if (!gimg->oriented()) continue;
        for (auto& p : gimg->points) {
            if (p.flag_deleted || p.err_count != 0 || p.point_id < 0) continue;
            by_pid[p.point_id].emplace_back(gimg.get(), &p);
        }
    }
    for (auto& [pid, obs_list] : by_pid) {
        if (group.object_points.count(pid) || obs_list.size() < 2) continue;
        auto [imgA, pA] = obs_list[0];
        auto [imgB, pB] = obs_list[1];
        PoseRT XA = *imgA->pose;
        PoseRT XB = *imgB->pose;
        double cA = imgA->camera->io->C[CUR], cB = imgB->camera->io->C[CUR];
        auto [uA_, vA_] = uncorrectedPixelND(*imgA->camera, pA->ur, pA->vr);
        auto [ufA, vfA] = imgA->camera->ct.reducedToFull(uA_, vA_);
        auto [uB_, vB_] = uncorrectedPixelND(*imgB->camera, pB->ur, pB->vr);
        auto [ufB, vfB] = imgB->camera->ct.reducedToFull(uB_, vB_);
        Eigen::Vector3d d1 = XA.R.transpose() *
                             normalizeVec(Eigen::Vector3d(ufA - imgA->camera->W / 2.0,
                                                          imgA->camera->H / 2.0 - vfA, -cA));
        Eigen::Vector3d d2 = XB.R.transpose() *
                             normalizeVec(Eigen::Vector3d(ufB - imgB->camera->W / 2.0,
                                                          imgB->camera->H / 2.0 - vfB, -cB));
        Eigen::Vector3d q = XA.X0 - XB.X0;
        double udv = d1.dot(d2);
        double D = 1.0 - udv * udv;
        if (D <= DEPTH_DENOM_GATE) continue;
        double s = ((udv * q.dot(d2)) - q.dot(d1)) / D;
        group.object_points[pid] = OriObjectPoint{pid, XA.X0 + s * d1};
    }
}

// ===========================================================================
// 核线折线
// ===========================================================================

namespace {
std::vector<std::pair<double, double>> lineBorderIntersections(std::pair<double, double> q1,
                                                               std::pair<double, double> q2,
                                                               double W, double H) {
    auto [x1, y1] = q1;
    auto [x2, y2] = q2;
    double dx = x2 - x1, dy = y2 - y1;
    std::vector<std::pair<double, double>> pts;
    if (std::abs(dx) > EPS_GATE)
        for (double bx : {0.0, W}) pts.emplace_back(bx, y1 + dy * (bx - x1) / dx);
    if (std::abs(dy) > EPS_GATE)
        for (double by : {0.0, H}) pts.emplace_back(x1 + dx * (by - y1) / dy, by);
    std::vector<std::pair<double, double>> uniq;
    for (auto& p : pts) {
        bool dup = false;
        for (auto& u : uniq)
            if (std::abs(p.first - u.first) <= 1e-6 && std::abs(p.second - u.second) <= 1e-6)
                dup = true;
        if (!dup) uniq.push_back(p);
    }
    return uniq;
}
}  // namespace

std::vector<std::pair<double, double>> computeEpipolarLinePoints(
    const OriCamera& cam1, const Eigen::Vector3d& X01, const Eigen::Matrix3d& R1,
    const OriCamera& cam2, const Eigen::Vector3d& X02, const Eigen::Matrix3d& R2,
    std::pair<double, double> pixel1, double search_dist, double max_diff) {
    if (max_diff < 0.1) throw ProgError("The max_diff_pixel is too small");
    auto [ur1, vr1] = pixel1;
    auto [ur1b, vr1b] = uncorrectedPixelND(cam1, ur1, vr1);
    auto [u1, v1] = cam1.ct.reducedToFull(ur1b, vr1b);
    double c1 = cam1.io->C[CUR];
    Eigen::Vector3d n =
        R1.transpose() * normalizeVec(Eigen::Vector3d(u1 - cam1.W / 2.0, cam1.H / 2.0 - v1, -c1));
    Eigen::Vector3d d2 = R2.transpose() * Eigen::Vector3d::UnitZ();  // 背离物方
    double c2 = cam2.io->C[CUR];
    double theta_max = std::atan(std::hypot(cam2.W / 2.0, cam2.H / 2.0) / c2) + EPIPOLAR_MARGIN;
    auto b_of = [&](const Eigen::Vector3d& X) { return X02 - X; };
    std::vector<std::pair<double, double>> out;
    std::optional<std::pair<double, double>> last;
    bool in_gap = false;
    if (angleBetween(n, b_of(X01)) < theta_max) {
        auto [p, ok] = computeImagePointChecked(cam2, X02, R2, X01);
        if (ok) out.push_back(p);
    }
    double h = search_dist / 500.0;
    double t = 0.0;
    std::optional<double> t_last;
    bool last_ok = false;
    long long it_guard = 0;
    int bad_jump = 0;
    bool force_accept = false;
    while (t <= 20.0 * search_dist) {
        it_guard++;
        if (it_guard > 2000000) break;
        Eigen::Vector3d X = X01 + t * n;
        bool ok = false;
        std::pair<double, double> p{0.0, 0.0};
        if (angleBetween(d2, b_of(X)) < theta_max) {
            auto r = computeImagePointChecked(cam2, X02, R2, X);
            p = r.first;
            ok = r.second;
        }
        if (ok) {
            if (!last || force_accept) {
                if (in_gap) {
                    out.emplace_back(-1.0, -1.0);
                    in_gap = false;
                }
                out.push_back(p);
                last = p;
                t_last = t;
                bad_jump = 0;
                force_accept = false;
            } else {
                double d = std::hypot(p.first - last->first, p.second - last->second);
                if (d <= max_diff) {
                    if (d > 0.0) {
                        if (in_gap) {
                            out.emplace_back(-1.0, -1.0);
                            in_gap = false;
                        }
                        out.push_back(p);
                        last = p;
                        t_last = t;
                        bad_jump = 0;
                    }
                    if (d < max_diff / 2.0) h *= 1.5;
                    t += h;
                } else {
                    in_gap = true;
                    bad_jump += 1;
                    if (bad_jump > 8) {  // 断档收口
                        h = search_dist / 500.0;
                        force_accept = true;
                        t += h;
                    } else {
                        h *= max_diff / (0.1 * max_diff + d);
                        t = *t_last + h;
                    }
                }
            }
        } else {
            if (!in_gap && last) {
                out.emplace_back(-1.0, -1.0);
                in_gap = true;
            }
            h *= last_ok ? 0.5 : 1.5;
            bad_jump = 0;
            t += h;
        }
        last_ok = ok;
        h = std::max(h, search_dist * 1e-9);
        h = std::min(h, search_dist);
    }
    std::vector<std::pair<double, double>> real;
    for (auto& p : out)
        if (!(p.first == -1.0 && p.second == -1.0)) real.push_back(p);
    if (real.size() >= 2) {
        auto p1 = real[real.size() - 2];
        auto p2 = real[real.size() - 1];
        auto q1 = cam2.ct.reducedToFull(p1.first, p1.second);
        auto q2 = cam2.ct.reducedToFull(p2.first, p2.second);
        for (auto& [bx, by] : lineBorderIntersections(q1, q2, cam2.W, cam2.H))
            if (-1.0 <= bx && bx <= cam2.W + 1.0 && -1.0 <= by && by <= cam2.H + 1.0)
                out.push_back(cam2.ct.fullToReduced(bx, by));
    }
    return out;
}

// ===========================================================================
// 未编码点匹配
// ===========================================================================

std::optional<std::pair<std::map<int, int>, double>> subset(
    const Eigen::MatrixXd& A, const Eigen::MatrixXd& B, int min_count, double th,
    SubsetChecker* checker, const std::function<bool()>& abort) {
    int nA = (int)A.rows(), nB = (int)B.rows();
    if (nA < 2 || nB < 2) return std::nullopt;
    Eigen::MatrixXd DA(nA, nA), DB(nB, nB);
    for (int i = 0; i < nA; ++i)
        for (int j = 0; j < nA; ++j) DA(i, j) = (A.row(i) - A.row(j)).norm();
    for (int i = 0; i < nB; ++i)
        for (int j = 0; j < nB; ++j) DB(i, j) = (B.row(i) - B.row(j)).norm();
    std::optional<std::pair<std::map<int, int>, double>> best;
    for (int i1 = 0; i1 < nA; ++i1) {
        for (int j1 = 0; j1 < nB; ++j1) {
            if (abort && abort()) throw Interrupted();
            for (int i2 = 0; i2 < nA; ++i2) {
                if (i2 == i1) continue;
                for (int j2 = 0; j2 < nB; ++j2) {
                    if (j2 == j1) continue;
                    if (std::abs(DA(i1, i2) - DB(j1, j2)) > th) continue;
                    std::map<int, int> corr{{i1, j1}, {i2, j2}};
                    // 种子 S = np.ix_ 2×2 子阵 |·| 求和 = 2×种子对差（对角 0；逐位复刻）
                    double S = 2.0 * std::abs(DA(i1, i2) - DB(j1, j2));
                    while (true) {  // 贪心扩展（增量评分）
                        if (abort && abort()) throw Interrupted();
                        int m = (int)corr.size();
                        std::vector<int> ks, js;
                        for (auto& [k, v] : corr) {
                            ks.push_back(k);
                            js.push_back(v);
                        }
                        std::set<int> used_j(js.begin(), js.end());
                        int bi = -1, bj = -1;
                        double badd = 0.0;
                        bool have = false;
                        for (int i3 = 0; i3 < nA; ++i3) {
                            if (corr.count(i3)) continue;
                            for (int j3 = 0; j3 < nB; ++j3) {
                                if (used_j.count(j3)) continue;
                                double add = 0.0;
                                for (int q = 0; q < m; ++q)
                                    add += std::abs(DA(i3, ks[q]) - DB(j3, js[q]));
                                if (!have || add < badd) {
                                    badd = add;
                                    bi = i3;
                                    bj = j3;
                                    have = true;
                                }
                            }
                        }
                        if (bi < 0) break;
                        int m2 = m + 1;
                        double res_new = (S + badd) / (m2 * (m2 - 1) / 2.0);
                        if (res_new > th) break;
                        std::map<int, int> new_corr = corr;
                        new_corr[bi] = bj;
                        if (checker && !checker->accept(A, B, new_corr)) break;
                        corr = new_corr;
                        S += badd;
                    }
                    if ((int)corr.size() >= min_count) {
                        double res = S / ((double)corr.size() * ((double)corr.size() - 1) / 2.0);
                        if (!best || res < best->second) best = {corr, res};
                    }
                }
            }
        }
    }
    return best;
}

std::optional<SubsetMatchResult> subsetMatch(std::vector<MatchPointLike>& ptsA,
                                             std::vector<MatchPointLike>& ptsB, int min_count,
                                             double th, SubsetChecker* checker,
                                             const std::function<bool()>& abort,
                                             ObjectIdAllocator* allocator) {
    ObjectIdAllocator local_alloc;
    ObjectIdAllocator& alloc = allocator ? *allocator : local_alloc;
    Eigen::MatrixXd A(ptsA.size(), 3), B(ptsB.size(), 3);
    for (size_t i = 0; i < ptsA.size(); ++i) A.row(i) = ptsA[i].P.transpose();
    for (size_t i = 0; i < ptsB.size(); ++i) B.row(i) = ptsB[i].P.transpose();
    auto best = subset(A, B, min_count, th, checker, abort);
    if (!best) return std::nullopt;
    SubsetMatchResult out;
    out.residual = best->second;
    for (auto& [ia, ib] : best->first) {
        auto& pa = ptsA[ia];
        auto& pb = ptsB[ib];
        if (pa.point_id == -1 && pb.point_id == -1) {
            int nw = alloc.newId();
            pa.point_id = nw;
            pb.point_id = nw;
        } else if (pa.point_id == -1) {
            pa.point_id = pb.point_id;
        } else if (pb.point_id == -1) {
            pb.point_id = pa.point_id;
        }
        out.pairs.emplace_back(ia, ib, pa.point_id);
    }
    return out;
}

bool checkPointGeometry(const Eigen::Vector3d& P, const std::vector<Line3d>& lines, double th) {
    int nl = std::min((int)lines.size(), 3);
    for (int i = 0; i < nl; ++i) {
        const auto& ln = lines[i];
        double L2 = ln.direction.dot(ln.direction);
        if (L2 <= EPS_GATE) return false;
        double lam = (P - ln.origin).dot(ln.direction) / L2;
        lam = std::min(1.0, std::max(0.0, lam));
        Eigen::Vector3d Q = ln.origin + lam * ln.direction;
        if ((P - Q).norm() / std::sqrt(L2) > th) return false;
    }
    return true;
}

// ===========================================================================
// 六步状态机
// ===========================================================================

TritopComputation::TritopComputation(std::vector<std::shared_ptr<OriImage>> images_,
                                     std::shared_ptr<Calibration> calibration_,
                                     int mode_robogrammetry_, Hooks overrides)
    : images(std::move(images_)), calibration(std::move(calibration_)),
      mode_robogrammetry(mode_robogrammetry_) {
    hooks = std::move(overrides);  // 覆盖件整体接管（默认件与 Python 桩一致）
}

void TritopComputation::increaseStep() {
    if (step == 0) {
        step = 1;
    } else if (step == 1) {
        step = 2;
        reidentify_flag = false;
    } else if (step == 2) {
        step = 3;
    } else if (step == 3) {
        if (loop_flag > 2) {
            step = 4;
        } else {
            step = 2;
            loop_flag += 1;
        }
    } else if (step == 4) {
        step = 5;
    } else {
        throw ProgError("Es gibt keinen Schritt nach last BBA");
    }
}

void TritopComputation::initActualStep(int state) {
    if (state == 0) {
        step = 0;
    } else if (state == 1) {
        step = 1;
    } else if (state == 2) {
        step = 2;
        n_coded_ref = hooks.get_number_of_coded_points(*this);
    } else if (state == 3) {
        step = 4;
    } else if (state == 4) {
        step = 5;
    } else {
        throw ProgError("Es soll nichts berechnet werden? (initActualStep: state " +
                        std::to_string(state) + ")");
    }
}

double TritopComputation::getProgressForActualStep() const {
    int w = PROGRESS_STEPS[step];
    if ((step == 2 || step == 3) && executed_once_.count(step)) return 0;
    return (double)w;
}

int TritopComputation::computeAll() {
    if (images.size() < 2)
        throw ComputationException(
            "There are not enough measurements available for computation.", 0);
    bool first = true;
    err = 0;
    while (err == 0 && !aborted) {
        if (!first && step < 5) increaseStep();
        first = false;
        double w = getProgressForActualStep();
        err = computeActualStep(w);
        if (step == 5 && err == 0) break;
    }
    hooks.reset_spline_orientations(*this);
    return err;
}

int TritopComputation::computeActualStep(double w) {
    progress_acc += w;
    executed_steps.push_back(step);
    executed_once_.insert(step);
    switch (step) {
        case 0: return step0();
        case 1: return step1();
        case 2: return step2();
        case 3: return step3();
        case 4: return step4();
        case 5: return step5();
        default: throw ProgError("unknown step");
    }
}

double TritopComputation::bbaStep(int s) {
    call_trace.emplace_back("bba", s);
    return hooks.bba(*this, s);
}

int TritopComputation::step0() {
    call_trace.emplace_back("step0", 0);
    hooks.prepare_pre_orientation(*this);
    hooks.block_duplicate_coded_points_from_vmr(*this);
    if (!preOrientation(true)) throw ProgError("Cannot compute the pre-orientation.");
    if (aborted) return 1;
    bbaStep(0);
    if (!hooks.transform_by_points(*this, false)) hooks.transform_next_to_cad(*this);
    hooks.compute_normals(*this);
    return 0;
}

bool TritopComputation::preOrientation(bool two_tier) {
    double gate = 0.5;
    std::vector<double> attempts{gate};
    if (two_tier) attempts.push_back(gate * 2.0);
    for (double g : attempts) {
        max_rel_rms_gate_seen.push_back(g);
        bool ok;
        if (hooks.pre_orientation)
            ok = hooks.pre_orientation(*this, g);
        else if (calibration)
            ok = calibration->orientation(g, g);
        else
            ok = true;
        if (ok) return true;
        for (auto& im : images)
            if (im->oriented()) return true;
    }
    return false;
}

int TritopComputation::step1() {
    call_trace.emplace_back("step1", 0);
    if (hooks.post_orientation(*this)) hooks.compute_normals(*this);
    hooks.join_points(*this);
    bbaStep(1);
    n_coded_ref = hooks.get_number_of_coded_points(*this);
    if (!hooks.transform_by_points(*this, false)) hooks.transform_next_to_cad(*this);
    return 0;
}

int TritopComputation::step2() {
    call_trace.emplace_back("step2", 0);
    n_object_ref = hooks.get_number_of_object_points(*this);
    int n_new = hooks.point_identification(*this);
    hooks.feature_point_identification(*this);
    hooks.remove_points_on_barcode(*this, false);
    bool changed = hooks.join_points(*this) || (n_new > 0);
    if (changed) {
        reidentify_flag = true;
        bbaStep(2);
        hooks.join_points(*this);
        if (!hooks.transform_by_points(*this, false)) hooks.transform_next_to_cad(*this);
        hooks.reset_spline_orientations(*this);
        bbaStep(2);
    }
    return 0;
}

int TritopComputation::step3() {
    call_trace.emplace_back("step3", 0);
    if (aborted) return 1;
    hooks.resect_points(*this);
    hooks.join_points(*this);
    bbaStep(3);
    if (!hooks.transform_by_points(*this, false)) hooks.transform_next_to_cad(*this);
    int n_obj = hooks.get_number_of_object_points(*this);
    if (n_coded_ref > 21 || n_obj <= n_object_ref) loop_flag = 3;
    return 0;
}

int TritopComputation::step4() {
    call_trace.emplace_back("step4", 0);
    hooks.scale_bar_identification(*this);
    unblocked_scalebars = hooks.count_unblocked_scalebars(*this);
    if (unblocked_scalebars != 0) {
        hooks.remove_points_on_barcode(*this, true);
        bbaStep(3);
    }
    auto sizes = hooks.identify_adapter_points(*this);
    bool removed = hooks.remove_points_by_size(*this, sizes);
    if (removed) bbaStep(3);
    if (!hooks.transform_by_points(*this, false)) hooks.transform_next_to_cad(*this);
    return 0;
}

int TritopComputation::step5() {
    call_trace.emplace_back("step5", 0);
    hooks.remove_image_observations(*this);
    hooks.join_points(*this);
    bbaStep(3);
    bool removed = hooks.remove_points_by_distance(*this);
    removed = hooks.remove_by_observation_angle(*this) || removed;
    if (removed) bbaStep(3);
    hooks.mark_outlier(*this);
    bbaStep(4);
    hooks.calc_scale_bar_discrepancies(*this);
    if (!hooks.transform_by_points(*this, true)) {
        if (!hooks.transform_by_cross(*this)) hooks.transform_next_to_cad(*this);
    }
    unblocked_scalebars = hooks.count_unblocked_scalebars(*this);
    if (unblocked_scalebars == 0)
        throw ComputationException(
            "No scale bars were identified. The computation is invalid.", 1);
    return 0;
}

}  // namespace pg
