#include "IntersectionScale.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace pg {
namespace {
constexpr double kPi = 3.14159265358979323846;

bool freeContains(const std::vector<int>& v, int x) {
    return std::find(v.begin(), v.end(), x) != v.end();
}

// 定权
std::pair<double, double> weightOf(const IsCamera& cam, const IntersectionObservation& obs) {
    auto [sx, sy] = cam.getStdAccuracy();
    if (!(obs.sigma_obs_x > 0.0) || !(obs.sigma_obs_y > 0.0))
        throw ProgErrorIS("sigma_obs 必须为正(§1.7 定权分母)");
    return {sx / obs.sigma_obs_x, sy / obs.sigma_obs_y};
}

// N += w²·JᵀJ；c += w²·r·J
void addObservation(Eigen::MatrixXd& N, Eigen::VectorXd& c, const std::vector<double>& J,
                    double r, double w) {
    double w2 = w * w;
    int k = (int)J.size();
    for (int p = 0; p < k; ++p) {
        double wpJ = w2 * J[p];
        c[p] += wpJ * r;
        for (int q = 0; q < k; ++q) N(p, q) += wpJ * J[q];
    }
}

// 居中全幅残差对（r = 观测 − 预测；含畸变 + 物距）
std::optional<std::vector<std::pair<double, double>>> residualsAt(
    const std::vector<IntersectionObservation>& inter, const Eigen::Vector3d& P) {
    std::vector<std::pair<double, double>> out;
    for (auto& obs : inter) {
        const IsCamera& cam = *obs.camera;
        double f = cam.getF();
        Eigen::Matrix3d R = obs.rot3;
        Eigen::Vector3d dx = P - obs.O;
        double z_c = R.row(2).dot(dx);
        if (std::abs(z_c) <= EPS_NORM) return std::nullopt;
        auto ideal = std::make_pair(-f * R.row(0).dot(dx) / z_c, -f * R.row(1).dot(dx) / z_c);
        auto proj = cam.distort(ideal.first, ideal.second, dx.norm());
        auto [uFF, vFF] = cam.rf2ff(obs.u, obs.v);
        out.emplace_back(uFF - cam.W / 2.0 - proj.first, cam.H / 2.0 - vFF - proj.second);
    }
    return out;
}

// 扩张环单元格（半径 1..RING_MAX）
std::vector<std::pair<int, int>> ringCells() {
    std::vector<std::pair<int, int>> cells;
    for (int r = 1; r <= RING_MAX; ++r) {
        for (int dx = -r; dx <= r; ++dx) {
            cells.emplace_back(dx, r);
            cells.emplace_back(dx, -r);
        }
        for (int dy = -r + 1; dy < r; ++dy) {
            cells.emplace_back(r, dy);
            cells.emplace_back(-r, dy);
        }
    }
    return cells;
}

// TLS 拟合输入 (P1, P2, 名义值, i, j)
struct MeasureInputs {
    Eigen::Vector3d P1, P2;
    double val = 0.0;
    int i = -1, j = -1;
    bool has_points = false;
};
MeasureInputs scaleBarMeasureInputs(const ScaleBar& b) {
    MeasureInputs out;
    if (!b.slot_points.empty()) {
        auto ij = b.getOutermostValidPoints();
        if (ij && ij->second < (int)b.slot_points.size() && b.slot_points[ij->first] &&
            b.slot_points[ij->second]) {
            auto [i, j] = *ij;
            if (b.pair_value)
                out.val = b.pair_value->getError(i, j);
            else {
                auto poss = scaleBarSlotPositions(b);
                out.val = std::abs(poss[j] - poss[i]);
            }
            out.P1 = *b.slot_points[i];
            out.P2 = *b.slot_points[j];
            out.i = i;
            out.j = j;
            out.has_points = true;
            return out;
        }
    }
    if (b.p1 && b.p2) {
        out.P1 = *b.p1;
        out.P2 = *b.p2;
        out.val = b.nominalLength();
        out.has_points = true;
    } else {
        out.val = b.nominalLength();
    }
    return out;
}

}  // namespace

// ---------------------------------------------------------------------------
// 位姿
// ---------------------------------------------------------------------------

Eigen::Matrix3d rotvecToMatrix(const Eigen::Vector3d& w) {
    double th = w.norm();
    Eigen::Matrix3d I = Eigen::Matrix3d::Identity();
    if (th <= 1e-12) {
        if (th == 0.0) return I;
        Eigen::Vector3d k = w / th;
        Eigen::Matrix3d K;
        K << 0.0, -k[2], k[1], k[2], 0.0, -k[0], -k[1], k[0], 0.0;
        return I + th * K;  // 小角度一阶展开
    }
    Eigen::Vector3d k = w / th;
    Eigen::Matrix3d K;
    K << 0.0, -k[2], k[1], k[2], 0.0, -k[0], -k[1], k[0], 0.0;
    double s = std::sin(th), c = 1.0 - std::cos(th);
    return I + s * K + c * (K * K);
}

Eigen::Vector3d matrixToRotvec(const Eigen::Matrix3d& R) {
    double tr = R(0, 0) + R(1, 1) + R(2, 2);
    double c = clampD((tr - 1.0) / 2.0, -1.0, 1.0);
    double th = std::acos(c);
    if (th < 1e-8)
        return Eigen::Vector3d(0.5 * (R(2, 1) - R(1, 2)), 0.5 * (R(0, 2) - R(2, 0)),
                               0.5 * (R(1, 0) - R(0, 1)));
    if (kPi - th < 1e-6) {
        Eigen::Matrix3d A = R;
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es((A + A.transpose()) / 2.0);
        Eigen::Vector3d vals = es.eigenvalues();
        int imax = 0;
        for (int i = 1; i < 3; ++i)
            if (vals[i] > vals[imax]) imax = i;
        Eigen::Vector3d axis = es.eigenvectors().col(imax);
        Eigen::Vector3d w = axis * th;
        Eigen::Matrix3d chk = rotvecToMatrix(w);
        if ((chk - A).cwiseAbs().maxCoeff() <= 1e-6) return w;
        return axis * th;
    }
    Eigen::Vector3d k((R(2, 1) - R(1, 2)) / (2.0 * std::sin(th)),
                      (R(0, 2) - R(2, 0)) / (2.0 * std::sin(th)),
                      (R(1, 0) - R(0, 1)) / (2.0 * std::sin(th)));
    return k * th;
}

Eigen::Matrix3d poseColsMatrix(const Eigen::Matrix3d& rot3) { return rot3; }
Rot3 rot3FromVec(const Eigen::Vector3d& w) { return rotvecToMatrix(w); }

Mat4 mat4Identity() { return Mat4::Identity(); }
Mat4 mat4Mul(const Mat4& A, const Mat4& B) { return A * B; }
Eigen::Vector3d mat4Apply(const Mat4& M, const Eigen::Vector3d& p) {
    Eigen::Vector4d h(p[0], p[1], p[2], 1.0);
    Eigen::Vector4d r = M * h;
    return r.head<3>();
}
Mat4 mat4FromRt(const Eigen::Matrix3d& R, const Eigen::Vector3d& t, double s) {
    Mat4 M = Mat4::Identity();
    M.topLeftCorner<3, 3>() = s * R;
    M.topRightCorner<3, 1>() = t;
    return M;
}

double vecAngle(const Eigen::Vector3d& u, const Eigen::Vector3d& v) {
    double nu = u.norm(), nv = v.norm();
    if (nu <= EPS_NORM || nv <= EPS_NORM) return 0.0;
    double c = clampD(u.dot(v) / (nu * nv), -1.0, 1.0);
    if (c > SQRT2_2 || c < -SQRT2_2) {
        double a = std::asin(std::min(u.cross(v).norm() / (nu * nv), 1.0));
        return c < 0 ? kPi - a : a;
    }
    return std::acos(c);
}

// ---------------------------------------------------------------------------
// Camera
// ---------------------------------------------------------------------------

IsCamera::IsCamera(int W_, int H_, double f_, int W_r_, int H_r_, double u0_, double v0_,
                   std::function<std::pair<double, double>(double, double, double)> distort_fn_,
                   std::pair<double, double> std_accuracy_)
    : W(W_), H(H_), W_r(W_r_ ? W_r_ : W_), H_r(H_r_ ? H_r_ : H_), u0(u0_), v0(v0_), f(f_),
      distort_fn(std::move(distort_fn_)), std_accuracy(std_accuracy_) {}

std::pair<double, double> IsCamera::distort(double x, double y, double dist) const {
    if (!distort_fn) return {x, y};
    return distort_fn(x, y, dist);
}

std::pair<double, double> IsCamera::rf2ff(double u, double v) const {
    return {u * (W / (double)W_r) + u0, v * (H / (double)H_r) + v0};
}
std::pair<double, double> IsCamera::ff2rf(double u, double v) const {
    return {(u - u0) * (W_r / (double)W), (v - v0) * (H_r / (double)H)};
}

std::shared_ptr<IsCamera> IsCamera::bind(const Eigen::Vector3d& O,
                                         const Eigen::Matrix3d& r3) const {
    auto c = std::make_shared<IsCamera>(*this);
    c->pose = std::make_pair(O, r3);
    return c;
}

const std::pair<Eigen::Vector3d, Eigen::Matrix3d>& IsCamera::requirePose() const {
    if (!pose) throw ProgErrorIS("camera 未绑定站点位姿(需 bind(O, rot3))");
    return *pose;
}

std::optional<std::pair<double, double>> IsCamera::computeImagePoint(
    const Eigen::Vector3d& P) const {
    auto& [O, r3] = requirePose();
    Eigen::Vector3d dx = P - O;
    double z_c = r3.row(2).dot(dx);
    if (std::abs(z_c) <= EPS_NORM) return std::nullopt;
    double ideal_x = -f * r3.row(0).dot(dx) / z_c;
    double ideal_y = -f * r3.row(1).dot(dx) / z_c;
    auto [px, py] = distort(ideal_x, ideal_y, dx.norm());
    auto [u_r, v_r] = ff2rf(W / 2.0 + px, H / 2.0 - py);
    if (!(0.0 <= u_r && u_r < W_r && 0.0 <= v_r && v_r < H_r)) return std::nullopt;
    return std::make_pair(u_r, v_r);
}

std::pair<double, double> IsCamera::undistort(double x, double y, double dist, int max_iter,
                                              double tol) const {
    double xc = x, yc = y;
    for (int i = 0; i < max_iter; ++i) {
        auto [px, py] = distort(xc, yc, dist);
        double xn = x - (px - xc);
        double yn = y - (py - yc);
        if (std::abs(xn - xc) + std::abs(yn - yc) < tol) {
            xc = xn;
            yc = yn;
            break;
        }
        xc = xn;
        yc = yn;
    }
    return {xc, yc};
}

std::pair<Eigen::Vector3d, Eigen::Vector3d> IsCamera::computePixelRayND(
    std::pair<double, double> pixel, std::optional<double> dist) const {
    auto& [O, r3] = requirePose();
    auto [uFF, vFF] = rf2ff(pixel.first, pixel.second);
    double ut = uFF - W / 2.0;
    double vt = H / 2.0 - vFF;
    double d = dist ? *dist : (distort_fn ? 0.0 : 0.0);  // 无法判定 dmin → 0
    auto [ix, iy] = undistort(ut, vt, d);
    Eigen::Vector3d dcam = normalize3(Eigen::Vector3d(ix, iy, -f));
    return {O, r3.transpose() * dcam};
}

// ---------------------------------------------------------------------------
// computeLinear
// ---------------------------------------------------------------------------

std::optional<Eigen::Vector3d> computeLinear(const std::vector<IntersectionObservation>& inter) {
    Eigen::Matrix3d N = Eigen::Matrix3d::Zero();
    Eigen::Vector3d c = Eigen::Vector3d::Zero();
    for (auto& obs : inter) {
        const IsCamera& cam = *obs.camera;
        double f = cam.getF();
        Eigen::Matrix3d R = obs.rot3;  // pose_cols → 存储行（row0/row1/row2）
        const Eigen::Vector3d& O = obs.O;
        auto [uFF, vFF] = cam.rf2ff(obs.u, obs.v);
        double ut = uFF - cam.W / 2.0;
        double vt = cam.H / 2.0 - vFF;
        Eigen::Vector3d ax = f * R.row(0).transpose() + ut * R.row(2).transpose();
        Eigen::Vector3d ay = f * R.row(1).transpose() + vt * R.row(2).transpose();
        double bx = f * R.row(0).dot(O) + ut * R.row(2).dot(O);
        double by = f * R.row(1).dot(O) + vt * R.row(2).dot(O);
        auto [wx, wy] = weightOf(cam, obs);
        for (const auto& [A, b, w] : {std::make_tuple(ax, bx, wx), std::make_tuple(ay, by, wy)}) {
            double w2 = w * w;
            for (int p = 0; p < 3; ++p) {
                c[p] += w2 * A[p] * b;
                for (int q = 0; q < 3; ++q) N(p, q) += w2 * A[p] * A[q];
            }
        }
    }
    auto x = choleskySolve(N, c);
    if (!x) return std::nullopt;
    return Eigen::Vector3d((*x)[0], (*x)[1], (*x)[2]);
}

std::optional<std::pair<Eigen::Vector3d, double>> computeLinearMeanResidual(
    const std::vector<IntersectionObservation>& inter) {
    auto P0 = computeLinear(inter);
    if (!P0) return std::nullopt;
    double s_abs = 0.0;
    for (auto& obs : inter) {
        const IsCamera& cam = *obs.camera;
        double f = cam.getF();
        Eigen::Matrix3d R = obs.rot3;
        Eigen::Vector3d dx = *P0 - obs.O;
        double z_c = R.row(2).dot(dx);
        if (std::abs(z_c) <= EPS_NORM) return std::make_pair(*P0, std::numeric_limits<double>::infinity());
        auto [uFF, vFF] = cam.rf2ff(obs.u, obs.v);
        double ut = uFF - cam.W / 2.0;
        double vt = cam.H / 2.0 - vFF;
        s_abs += std::hypot(ut - (-f * R.row(0).dot(dx) / z_c), vt - (-f * R.row(1).dot(dx) / z_c));
    }
    return std::make_pair(*P0, s_abs / inter.size());
}

// ---------------------------------------------------------------------------
// compute（GN + 五门）
// ---------------------------------------------------------------------------

ComputeResult isCompute(const std::vector<IntersectionObservation>& inter,
                        const Eigen::Vector3d& P_in, int fixed_flags,
                        std::map<int, std::pair<double, double>>* residual_out,
                        const std::vector<int>* residual_keys, std::optional<int> max_iter,
                        const NullGapGrid* gapgrid, ComputeStats* stats_out) {
    ComputeResult out;
    auto fail = [&](const std::string& gate, const Eigen::Vector3d& P) {
        if (stats_out) {
            stats_out->fail_gate = gate;
            stats_out->result = RESULT_FAIL;
        }
        out.result = RESULT_FAIL;
        out.P = P;
        return out;
    };
    int n = (int)inter.size();
    if (n < IS_MIN_OBS) return fail("pre_n", P_in);
    std::vector<int> freeI;
    for (int i = 0; i < 3; ++i)
        if (!((fixed_flags >> i) & 1)) freeI.push_back(i);
    int k = (int)freeI.size();
    int max_it = max_iter ? *max_iter : IS_MAX_ITER;
    std::vector<double> means;
    int it = 0;
    Eigen::Vector3d P;
    if (k == 0) {
        P = P_in;  // 评估模式直落
    } else {
        auto P0 = computeLinear(inter);
        if (!P0) return fail("linear", P_in);
        for (int i = 0; i < 3; ++i) P[i] = freeContains(freeI, i) ? (*P0)[i] : P_in[i];
        double mean_prev = 0.0;  // 源初值 0
        bool converged = false;
        while (true) {
            it++;
            Eigen::MatrixXd N = Eigen::MatrixXd::Zero(k, k);
            Eigen::VectorXd c = Eigen::VectorXd::Zero(k);
            double s_abs = 0.0;
            for (auto& obs : inter) {
                const IsCamera& cam = *obs.camera;
                double f = cam.getF();
                Eigen::Matrix3d R = obs.rot3;  // 存储行口径
                Eigen::Vector3d dx = P - obs.O;
                double x_c = R.row(0).dot(dx);
                double y_c = R.row(1).dot(dx);
                double z_c = R.row(2).dot(dx);
                if (std::abs(z_c) <= EPS_NORM) return fail("G1", P);  // 视线平行像面
                double ixl = -f * x_c / z_c, iyl = -f * y_c / z_c;
                auto proj = cam.distort(ixl, iyl, dx.norm());
                auto [uFF, vFF] = cam.rf2ff(obs.u, obs.v);
                double ut = uFF - cam.W / 2.0;
                double vt = cam.H / 2.0 - vFF;
                double r_x = ut - proj.first;
                double r_y = vt - proj.second;
                s_abs += std::abs(r_x) + std::abs(r_y);
                double fz = f / (z_c * z_c);
                std::vector<double> Jx(k), Jy(k);
                for (int j = 0; j < k; ++j) {
                    int i = freeI[j];
                    Jx[j] = -fz * (R(0, i) * z_c - R(2, i) * x_c);
                    Jy[j] = -fz * (R(1, i) * z_c - R(2, i) * y_c);
                }
                auto [wx, wy] = weightOf(cam, obs);
                addObservation(N, c, Jx, r_x, wx);
                addObservation(N, c, Jy, r_y, wy);
            }
            double mean = s_abs / (2.0 * n);  // L1
            means.push_back(mean);
            auto delta = choleskySolve(N, c);
            if (!delta) return fail("cholesky", P);
            for (int j = 0; j < k; ++j) P[freeI[j]] += (*delta)[j];
            if (std::abs(mean - mean_prev) < GN_CONV) {
                converged = true;
                break;
            }
            if (!(mean < GN_DIV)) return fail("G2", P);
            if (it >= max_it) return fail("G3", P);
            mean_prev = mean;
        }
        (void)converged;
        double mean = means.back();  // 循环退出后按 G2→G3 复查（源门序）
        if (!(mean < GN_DIV)) return fail("G2", P);
        if (it >= max_it) return fail("G3", P);
    }
    // 残差向量输出在最终 P 上
    auto resv = residualsAt(inter, P);
    if (resv && residual_out) {
        for (size_t i = 0; i < resv->size(); ++i) {
            int key = residual_keys ? (*residual_keys)[i] : (int)i;
            (*residual_out)[key] = (*resv)[i];
        }
    }
    // G4：终残差（正投影全链；reduced 帧）
    double rms = 0.0;
    for (auto& obs : inter) {
        auto pr = obs.camera->computeImagePoint(P);
        if (!pr) return fail("G4", P);
        rms += std::hypot(pr->first - obs.u, pr->second - obs.v);
    }
    rms /= n;
    int result = RESULT_OK;
    // GapGrid 桩
    if (gapgrid && gapgrid->available() && !inter.empty() && inter[0].gap_grid_flag) {
        auto P2 = gapgrid->correctPoint(P);
        if (!P2)
            result = RESULT_DEGRADED;
        else
            P = *P2;
    }
    // G5：交会角（全部摄站对）
    std::vector<Eigen::Vector3d> d;
    for (auto& obs : inter) d.push_back(P - obs.O);
    double theta_max = 0.0;
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j) theta_max = std::max(theta_max, vecAngle(d[i], d[j]));
    if (theta_max < ANGLE_GATE) return fail("G5", P);
    if (stats_out) {
        stats_out->iterations = it;
        stats_out->mean_history = means;
        stats_out->fail_gate.clear();
        stats_out->result = result;
        stats_out->rms = rms;
        stats_out->theta_max = theta_max;
    }
    out.result = result;
    out.rms = rms;
    out.P = P;
    return out;
}

ComputeResult computeForDic(const std::vector<IntersectionObservation>& inter, int fixed_flags,
                            const NullGapGrid* gapgrid, std::optional<int> max_iter) {
    int n = (int)inter.size();
    if (n != 1 && n != 2)
        throw ProgErrorIS("computeForDIC: This methods supports one or two cameras only.");
    if (n == 1) {
        auto& obs = inter[0];
        auto [origin, direction] = obs.camera->computePixelRayND({obs.u, obs.v});
        if (std::abs(direction[2]) <= EPS_NORM) {
            ComputeResult r;
            r.result = RESULT_FAIL;
            return r;
        }
        double t = -origin[2] / direction[2];
        ComputeResult r;
        r.result = RESULT_OK;
        r.rms = 0.0;
        r.P = origin + t * direction;
        return r;
    }
    auto r = isCompute(inter, Eigen::Vector3d::Zero(), fixed_flags, nullptr, nullptr, max_iter,
                       gapgrid);
    if (r.result != RESULT_OK) {
        r.result = RESULT_FAIL;
        r.rms = 0.0;
    }
    return r;
}

// ---------------------------------------------------------------------------
// 几何检验
// ---------------------------------------------------------------------------

Eigen::Vector3d rayDirObs(const IntersectionObservation& obs) {
    const IsCamera& cam = *obs.camera;
    double f = cam.getF();
    Eigen::Matrix3d R = obs.rot3;  // 存储行口径
    auto [uFF, vFF] = cam.rf2ff(obs.u, obs.v);
    double ut = uFF - cam.W / 2.0;
    double vt = cam.H / 2.0 - vFF;
    return ut * R.row(0).transpose() + vt * R.row(1).transpose() - f * R.row(2).transpose();
}

bool checkAngles(const std::vector<IntersectionObservation>& inter, double th_min) {
    std::vector<Eigen::Vector3d> d;
    for (auto& o : inter) d.push_back(rayDirObs(o));
    int n = (int)d.size();
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
            if (vecAngle(d[i], d[j]) > th_min) return true;
    return false;
}

bool checkAnglesPlane(const std::vector<IntersectionObservation>& inter, double th_min) {
    std::vector<Eigen::Vector3d> d;
    for (auto& o : inter) d.push_back(rayDirObs(o));
    int n = (int)d.size();
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
            if (vecAngle(d[i], d[j]) >= th_min) {
                Eigen::Vector3d nv = normalize3(d[i].cross(d[j]));
                for (int k = j + 1; k < n; ++k)
                    if (std::abs(vecAngle(d[k], nv) - PI_2) > th_min) return true;
            }
    return false;
}

// ---------------------------------------------------------------------------
// 批剔除
// ---------------------------------------------------------------------------

std::map<int, double> computeWithOutlierRemoval(
    const std::vector<std::vector<std::pair<ResidualId, IntersectionObservation>>>& points,
    const std::map<int, std::pair<int, int>>& panel_xy, std::set<const ResidualId*>& out_removed,
    const NullGapGrid* gapgrid, std::optional<int> max_iter, double scale_floor) {
    std::map<int, double> rms_out;
    std::map<const ResidualId*, std::pair<double, double>> resid;
    std::map<int, bool> ok;
    std::map<int, const std::vector<std::pair<ResidualId, IntersectionObservation>>*> pt_of;
    for (const auto& pt : points) {
        int pid = pt[0].first.point_id;
        pt_of[pid] = &pt;
        std::vector<IntersectionObservation> obs_list;
        std::vector<int> keys;
        for (auto& [rid, o] : pt) {
            obs_list.push_back(o);
            keys.push_back((int)keys.size());
        }
        std::map<int, std::pair<double, double>> rdict;
        auto r = isCompute(obs_list, Eigen::Vector3d::Zero(), 0, &rdict, &keys, max_iter, gapgrid);
        ok[pid] = (r.result == RESULT_OK);
        if (ok[pid]) {
            for (size_t i = 0; i < pt.size(); ++i) resid[&pt[i].first] = rdict[(int)i];
            rms_out[pid] = r.rms;
        } else {
            rms_out[pid] = -1.0;
        }
    }
    // 池分组索引（键 = (摄站,相机) + 点号；身份键复用原 rid 对象）
    std::map<std::pair<std::pair<int, int>, int>, const ResidualId*> grp_of;
    for (const auto& pt : points)
        for (const auto& [rid, _] : pt) {
            (void)_;
            if (resid.count(&rid))
                grp_of[{{rid.station_pos, rid.camera_id}, rid.point_id}] = &rid;
        }
    std::map<std::pair<int, int>, int> id_at;
    for (auto& [pid, cell] : panel_xy) id_at[cell] = pid;
    auto neighbor_rid = [&](const ResidualId* base, int qpid) -> const ResidualId* {
        auto it = grp_of.find({{base->station_pos, base->camera_id}, qpid});
        return it == grp_of.end() ? nullptr : it->second;
    };
    // 阶段②：3×3 网格邻域均值（含自身，同组）
    std::map<const ResidualId*, std::pair<double, double>> mean_map;
    for (auto& [key, rid] : grp_of) {
        (void)key;
        int pid = rid->point_id;
        auto it = panel_xy.find(pid);
        if (it == panel_xy.end()) {
            mean_map[rid] = resid[rid];  // 无网格坐标 → 退化 = 自身
            continue;
        }
        auto [gx, gy] = it->second;
        std::vector<std::pair<double, double>> vals;
        for (int dy = -NEIGH_RADIUS; dy <= NEIGH_RADIUS; ++dy)
            for (int dx = -NEIGH_RADIUS; dx <= NEIGH_RADIUS; ++dx) {
                auto q = id_at.find({gx + dx, gy + dy});
                if (q == id_at.end()) continue;
                const ResidualId* nrid = neighbor_rid(rid, q->second);
                if (nrid) vals.push_back(resid[nrid]);
            }
        double sx = 0.0, sy = 0.0;
        for (auto& v : vals) {
            sx += v.first;
            sy += v.second;
        }
        mean_map[rid] = {sx / vals.size(), sy / vals.size()};
    }
    // 阶段③：扩张环 σ（样本 std n−1；池 >49 止）
    std::map<const ResidualId*, std::pair<double, double>> sigma_map;
    {
        auto cells = ringCells();
        for (auto& [key, rid] : grp_of) {
            (void)key;
            int pid = rid->point_id;
            auto it = panel_xy.find(pid);
            if (it == panel_xy.end()) continue;
            auto [gx, gy] = it->second;
            int cnt = 0;
            double sxx = 0.0, syy = 0.0;
            for (auto& [dx, dy] : cells) {
                if (cnt > SIGMA_POOL_MIN - 1) break;
                auto q = id_at.find({gx + dx, gy + dy});
                if (q == id_at.end()) continue;
                const ResidualId* nrid = neighbor_rid(rid, q->second);
                if (!nrid) continue;
                auto rj = resid[nrid];
                auto mj = mean_map[nrid];
                sxx += (rj.first - mj.first) * (rj.first - mj.first);
                syy += (rj.second - mj.second) * (rj.second - mj.second);
                cnt++;
            }
            if (cnt > SIGMA_POOL_MIN - 1)
                sigma_map[rid] = {std::max(std::sqrt(sxx / (cnt - 1)), scale_floor),
                                  std::max(std::sqrt(syy / (cnt - 1)), scale_floor)};
        }
    }
    // 阶段④：门控剔除 + 重组重算
    std::set<const ResidualId*> removed;
    for (auto& [pid, ptp] : pt_of) {
        if (rms_out[pid] == -1.0) continue;
        const auto& pt = *ptp;
        std::vector<std::pair<ResidualId, IntersectionObservation>> keep;
        for (auto& [rid, o] : pt) {
            auto ri = resid.find(&rid);
            auto mi = mean_map.find(&rid);
            auto si = sigma_map.find(&rid);
            if (ri == resid.end() || mi == mean_map.end() || si == sigma_map.end() ||
                si->second.first * IS_OUTLIER_FACTOR <
                    std::abs(ri->second.first - mi->second.first) ||
                si->second.second * IS_OUTLIER_FACTOR <
                    std::abs(ri->second.second - mi->second.second)) {
                removed.insert(&rid);
            } else {
                keep.emplace_back(rid, o);
            }
        }
        std::vector<IntersectionObservation> obs_list;
        for (auto& [rid, o] : keep) {
            (void)rid;
            obs_list.push_back(o);
        }
        auto r = isCompute(obs_list, Eigen::Vector3d::Zero(), 0, nullptr, nullptr, max_iter, gapgrid);
        rms_out[pid] = (r.result == RESULT_OK) ? r.rms : -1.0;
    }
    for (auto* r : removed) out_removed.insert(r);
    return rms_out;
}

Cone observationCone(const Eigen::Vector3d& P, const std::vector<Eigen::Vector3d>& stations) {
    std::vector<Eigen::Vector3d> ds;
    for (auto& S : stations) {
        Eigen::Vector3d v = S - P;
        double nn = v.norm();
        if (nn < EPS_NORM) continue;
        ds.push_back(v / nn);
    }
    if (ds.empty()) return Cone{};
    Eigen::Vector3d s = Eigen::Vector3d::Zero();
    for (auto& d : ds) s += d;
    double ns = s.norm();
    if (ns <= 0.0) return Cone{};
    Eigen::Vector3d axis = s / ns;
    double half = 0.0;
    for (auto& d : ds) half = std::max(half, vecAngle(axis, d));
    return Cone{axis, half};
}

// ---------------------------------------------------------------------------
// 尺度条
// ---------------------------------------------------------------------------

void UpperTri::setDiscrepanciesFromDeviations() { d_ = e_; }

double ScaleBar::measuredLength() const {
    if (p1 && p2) return (*p1 - *p2).norm();
    return L_meas;
}

std::optional<std::pair<int, int>> ScaleBar::getOutermostValidPoints() const {
    std::vector<int> idx;
    for (int i = 0; i < (int)slot_ids.size(); ++i)
        if (slot_ids[i] >= 0) idx.push_back(i);
    if (idx.empty() || idx.back() <= idx.front()) return std::nullopt;
    return std::make_pair(idx.front(), idx.back());
}

void ScaleBar::setDiscrepanciesFromDeviations() {
    if (pair_error) {
        if (!pair_discrepancy || pair_discrepancy->n() != pair_error->n())
            pair_discrepancy = std::make_shared<UpperTri>(pair_error->n());
        *pair_discrepancy = UpperTri(pair_error->n());
        for (int i = 0; i < pair_error->n(); ++i)
            for (int j = i; j < pair_error->n(); ++j)
                pair_discrepancy->setDiscrepancy(i, j, pair_error->getError(i, j));
    }
}

double correctTemperature(double L, double t_ref, double T, double alpha) {
    return L * (1.0 + alpha * (T - t_ref) / TEMP_DENOM);
}

std::vector<double> scaleBarSlotPositions(const ScaleBar& bar) {
    std::vector<double> pos;
    if (bar.nominal_spacing <= 0.0) return pos;
    int k = 0;
    while (true) {
        double p = bar.l_inner + k * bar.nominal_spacing;
        if (p > bar.l_outer + 1e-9) break;
        pos.push_back(p);
        k++;
        if (k > 100000) break;
    }
    return pos;
}

std::tuple<bool, std::string, std::vector<int>> identifyScaleBar(
    ScaleBar& bar,
    const std::map<int, std::pair<Eigen::Vector3d, Eigen::Vector3d>>& coded_points,
    const std::vector<std::tuple<int, Eigen::Vector3d, Eigen::Vector3d>>& uncoded_points,
    std::optional<double> max_sigma) {
    if (bar.coded1 == 0) return {true, "", std::vector<int>{}};
    if (!coded_points.count(bar.coded1))
        return {false, "Cannot find the coded point " + std::to_string(bar.coded1) + ".", {}};
    if (!coded_points.count(bar.coded2))
        return {false, "Cannot find the coded point " + std::to_string(bar.coded2) + ".", {}};
    auto [P1, s1] = coded_points.at(bar.coded1);
    auto [P2, s2] = coded_points.at(bar.coded2);
    double L = (P1 - P2).norm();
    if (L <= EPS_NORM) return {false, "Cannot find the coded point %1", {}};
    double theta = vecAngle(s1, s2);  // 不确定锥角
    double d = bar.nominal_spacing;
    double dL = std::abs(bar.l_outer - bar.l_inner);
    if (dL < END_DIST_MIN)
        return {false,
                "Invalid scale bar definition: There is no distance defined between the coded "
                "points.",
                {}};
    double rho = std::sqrt(2.0 * (1.0 - std::cos(theta)) * d * d + dL * dL);
    Eigen::Vector3d dirv = normalize3(P2 - P1);
    auto slots = scaleBarSlotPositions(bar);
    bar.slot_ids.assign(slots.size(), -1);
    std::set<int> used;
    for (size_t k = 0; k < slots.size(); ++k) {
        Eigen::Vector3d Q = P1 + dirv * slots[k];
        int best = -1;
        double bestd = 0.0;
        bool have = false;
        for (size_t ci = 0; ci < uncoded_points.size(); ++ci) {
            if (used.count((int)ci)) continue;
            auto& [pid, Pc, sig] = uncoded_points[ci];
            if (max_sigma && sig.norm() > *max_sigma) continue;
            double dist = (Pc - Q).norm();
            double ax = (Pc - P1).dot(dirv);
            if (dist <= rho && (bar.l_inner - rho) <= ax && ax <= (bar.l_outer + rho)) {
                if (!have || dist < bestd) {
                    best = (int)ci;
                    bestd = dist;
                    have = true;
                }
            }
        }
        if (best >= 0) {
            used.insert(best);
            bar.slot_ids[k] = std::get<0>(uncoded_points[best]);
        }
    }
    int nvalid = 0;
    for (int s : bar.slot_ids)
        if (s >= 0) nvalid++;
    if (nvalid < 2) {
        if (bar.slot_ids.size() == 2)
            return {false, "There was no uncoded point found near the coded point %1.", {}};
        return {false, "No uncoded point was found for scale bar point %1.", {}};
    }
    std::vector<int> locked;
    for (int s : bar.slot_ids)
        if (s >= 0) locked.push_back(s);
    return {true, "", locked};
}

std::optional<double> calcScaleBarDiscrepancies(std::vector<ScaleBar>& bars, double T_meas) {
    std::vector<ScaleBar*> unblocked;
    for (auto& b : bars)
        if (!b.blocked) unblocked.push_back(&b);
    if (unblocked.empty()) return std::nullopt;
    double num = 0.0, den = 0.0;
    for (auto* b : unblocked) {
        auto mi = scaleBarMeasureInputs(*b);
        b->L_nom_T = correctTemperature(mi.val, b->t_ref, T_meas, b->alpha);
        if (mi.has_points)
            b->L_meas = (mi.P1 - mi.P2).norm();
        else
            b->L_meas = b->measuredLength();
        num += b->L_meas * b->L_nom_T;
        den += b->L_meas * b->L_meas;
    }
    double s_hat = num / den;
    for (auto* b : unblocked) {
        b->error = s_hat * b->L_meas - b->L_nom_T;  // setError
        auto mi = scaleBarMeasureInputs(*b);
        if (mi.i >= 0) {  // 多点尺：外测对入配对矩阵
            int nslot = (int)b->slot_ids.size();
            if (!b->pair_error || b->pair_error->n() != nslot)
                b->pair_error = std::make_shared<UpperTri>(nslot);
            b->pair_error->setError(mi.i, mi.j, b->error);
        }
        b->setDiscrepanciesFromDeviations();
    }
    return s_hat;
}

int blockInvalidScaleBars(std::vector<ScaleBar>& bars, double threshold) {
    int newly = 0;
    for (auto& b : bars) {
        if (b.blocked) continue;
        double gate = b.discrepancy ? std::abs(b.error / b.discrepancy) : std::abs(b.error);
        if (gate > threshold) {
            b.blocked = true;
            newly++;
        }
    }
    return newly;
}

double runScaleBarGating(std::vector<ScaleBar>& bars, double T_meas, double threshold,
                         int max_rounds) {
    for (int r = 0; r < max_rounds; ++r) {
        auto s_hat = calcScaleBarDiscrepancies(bars, T_meas);
        if (!s_hat)
            throw ScaleBarComputationError(
                "No scale bars were identified. The computation is invalid.", 1);
        if (blockInvalidScaleBars(bars, threshold) == 0) return *s_hat;
    }
    throw ScaleBarComputationError("gating 未收敛(轮数上限)", 1);
}

// ---------------------------------------------------------------------------
// 整机参考点
// ---------------------------------------------------------------------------

int defaultMinPoints(int n) { return n < 7 ? n - 1 : n - 2; }

std::pair<double, std::optional<Mat4>> computeTransformationNoId(
    const std::vector<Eigen::Vector3d>& xs, const std::vector<Eigen::Vector3d>& ys,
    const std::vector<double>* ws, bool rigid) {
    int n = (int)xs.size();
    if (n < 3) return {-1.0, std::nullopt};
    if ((int)ys.size() != n) throw ProgErrorIS("Ungleiche Punktemengen(math_trans_points.cpp:0x91)");
    Eigen::VectorXd w = Eigen::VectorXd::Ones(n);
    if (ws) {
        w = Eigen::Map<const Eigen::VectorXd>(ws->data(), ws->size());
    }
    Eigen::MatrixXd X(n, 3), Y(n, 3);
    for (int i = 0; i < n; ++i) {
        X.row(i) = xs[i].transpose();
        Y.row(i) = ys[i].transpose();
    }
    double W = w.sum();
    Eigen::RowVector3d xbar = (w.asDiagonal() * X).colwise().sum() / W;
    Eigen::RowVector3d ybar = (w.asDiagonal() * Y).colwise().sum() / W;
    Eigen::MatrixXd Xc = X.rowwise() - xbar;
    Eigen::MatrixXd Yc = Y.rowwise() - ybar;
    double den = (w.asDiagonal() * Xc.cwiseAbs2()).sum();
    double num = (w.asDiagonal() * Yc.cwiseAbs2()).sum();
    double s = rigid ? 1.0 : (den > EPS_NORM ? std::sqrt(num / den) : 1.0);
    Eigen::Matrix3d H = (w.asDiagonal() * Xc).transpose() * Yc;
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(H, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d U = svd.matrixU();
    Eigen::Matrix3d Vt = svd.matrixV().transpose();
    Eigen::Matrix3d D = Eigen::Matrix3d::Identity();
    D(2, 2) = (Vt.transpose() * U.transpose()).determinant();
    Eigen::Matrix3d R = Vt.transpose() * D * U.transpose();
    Eigen::Vector3d t = ybar.transpose() - s * (R * xbar.transpose());
    Mat4 T = mat4FromRt(R, t, s);
    Eigen::MatrixXd resid = Y - ((s * (R * X.transpose())).transpose().rowwise() + t.transpose());
    double rms = std::sqrt((w.array() * resid.cwiseAbs2().rowwise().sum().array()).sum() / W);
    return {rms, T};
}

std::vector<std::pair<int, int>> nnMatch(const std::vector<Eigen::Vector3d>& xs,
                                         const std::vector<Eigen::Vector3d>& ys, const Mat4& T,
                                         double radius) {
    std::vector<Eigen::Vector3d> pred;
    for (auto& p : xs) pred.push_back(mat4Apply(T, p));
    int n = (int)ys.size();
    std::vector<char> used(n, 0), pred_used(pred.size(), 0);
    std::vector<std::pair<int, int>> pairs;
    for (int i = 0; i < (int)pred.size(); ++i) {
        int bj = -1;
        double bd = radius;
        for (int j = 0; j < n; ++j) {
            if (used[j]) continue;
            double dd = (pred[i] - ys[j]).norm();
            if (dd < bd) {
                bj = j;
                bd = dd;
            }
        }
        if (bj < 0) continue;
        int ri = -1;
        double rd = radius;
        for (int ii = 0; ii < (int)pred.size(); ++ii) {
            if (pred_used[ii]) continue;
            double dd = (pred[ii] - ys[bj]).norm();
            if (dd < rd) {
                ri = ii;
                rd = dd;
            }
        }
        if (ri == i) {  // 互近邻
            used[bj] = 1;
            pred_used[i] = 1;
            pairs.emplace_back(i, bj);
        }
    }
    return pairs;
}

std::optional<std::vector<std::pair<int, int>>> subsetNoId(const std::vector<Eigen::Vector3d>& A,
                                                           const std::vector<Eigen::Vector3d>& B,
                                                           int k, double tol, int max_candidates) {
    int nA = (int)A.size(), nB = (int)B.size();
    if (k < 3 || nA < k || nB < k) return std::nullopt;
    std::vector<std::vector<double>> dA(nA, std::vector<double>(nA)),
        dB(nB, std::vector<double>(nB));
    for (int i = 0; i < nA; ++i)
        for (int j = 0; j < nA; ++j) dA[i][j] = (A[i] - A[j]).norm();
    for (int i = 0; i < nB; ++i)
        for (int j = 0; j < nB; ++j) dB[i][j] = (B[i] - B[j]).norm();
    std::vector<std::tuple<double, int, int, int, int>> seeds;
    for (int i = 0; i < nA; ++i)
        for (int j = i + 1; j < nA; ++j) {
            double dij = dA[i][j];
            for (int p = 0; p < nB; ++p)
                for (int q = p + 1; q < nB; ++q) {
                    double r = std::abs(dij - dB[p][q]);
                    if (r <= tol) seeds.emplace_back(r, i, j, p, q);
                }
        }
    std::sort(seeds.begin(), seeds.end());
    auto cand_residual = [&](int a, int b, const std::map<int, int>& mapping) {
        std::vector<double> vals;
        for (auto& [m, mb] : mapping) vals.push_back(std::abs(dA[a][m] - dB[b][mb]));
        double s = 0.0;
        for (double v : vals) s += v;
        return s / vals.size();
    };
    std::optional<std::vector<std::pair<int, int>>> best;
    std::pair<double, double> best_key{1e300, 1e300};
    int n_completed = 0;
    for (auto& [r0, i0, j0, p0, q0] : seeds) {
        (void)r0;
        std::map<int, int> mapping{{i0, p0}, {j0, q0}};
        while ((int)mapping.size() < k) {  // 最优优先生长
            int ba = -1, bb = -1;
            double br = 1e300;
            bool have = false;
            std::set<int> used_b;
            for (auto& [m, mb] : mapping) used_b.insert(mb);
            for (int a = 0; a < nA; ++a) {
                if (mapping.count(a)) continue;
                for (int b = 0; b < nB; ++b) {
                    if (used_b.count(b)) continue;
                    double rr = cand_residual(a, b, mapping);
                    if (rr <= tol && (!have || rr < br)) {
                        ba = a;
                        bb = b;
                        br = rr;
                        have = true;
                    }
                }
            }
            if (!have) break;
            mapping[ba] = bb;
        }
        if ((int)mapping.size() < k) continue;
        std::vector<std::pair<int, int>> items(mapping.begin(), mapping.end());
        std::vector<double> vals;
        for (size_t a = 0; a < items.size(); ++a)
            for (size_t b = a + 1; b < items.size(); ++b)
                vals.push_back(std::abs(dA[items[a].first][items[b].first] -
                                        dB[items[a].second][items[b].second]));
        double vmax = *std::max_element(vals.begin(), vals.end());
        double vsum = 0.0;
        for (double v : vals) vsum += v;
        std::pair<double, double> key{vmax, vsum / vals.size()};
        if (key < best_key) {
            best_key = key;
            best = items;
        }
        n_completed++;
        if (n_completed >= max_candidates) break;
    }
    return best;
}

std::vector<Eigen::Vector3d> extractReferencePointsFromGroups(
    const std::vector<std::vector<Eigen::Vector3d>>& group_point_lists, double join_threshold) {
    std::vector<Eigen::Vector3d> out;
    for (auto& pts : group_point_lists)
        for (auto& p0 : pts) {
            bool near = false;
            for (auto& q : out)
                if ((p0 - q).norm() < join_threshold) {
                    near = true;
                    break;
                }
            if (!near) out.push_back(p0);
        }
    return out;
}

namespace {
std::vector<Eigen::Vector3d> thinNominalStep(const std::vector<Eigen::Vector3d>& A,
                                             int limit = RANSAC_THIN) {
    std::vector<Eigen::Vector3d> out = A;
    if ((int)out.size() > limit) {
        size_t idx = 3;
        while ((int)out.size() > limit) {
            out.erase(out.begin() + idx);
            idx = (idx + 7) % out.size();
        }
    }
    return out;
}
}  // namespace

std::pair<bool, IdentifyInfo> identifyAndTransform(
    RefPointIdentificationPoints& rp, int stage,
    const std::function<std::optional<Eigen::Vector3d>(int ref, int stage)>& get_trait,
    const std::function<std::pair<std::vector<Eigen::Vector3d>, std::vector<int>>(int stage)>&
        measured_provider,
    const std::function<std::optional<std::vector<std::pair<int, int>>>(
        const std::vector<Eigen::Vector3d>&, const std::vector<Eigen::Vector3d>&, int, double)>&
        subset_fn) {
    IdentifyInfo info;
    double th = rp.threshold;
    // A. 免识别
    if (!rp.need_identification) {
        if (!rp.transformed) {
            rp.transform = mat4Identity();
            rp.residual = 0.0;
        }
        rp.transformed = true;
        info.path = "identity";
        return {true, info};
    }
    int n = (int)rp.nominal.size();
    if (n < 3) {
        rp.transform = mat4Identity();
        rp.transformed = false;
        rp.residual = 0.0;
        return {false, info};
    }
    int min_pts = rp.min_points ? rp.min_points : defaultMinPoints(n);
    info.min_points = min_pts;
    // B. 快路径
    std::vector<std::pair<Eigen::Vector3d, Eigen::Vector3d>> fast_pairs;
    if (rp.transformed && rp.transform && get_trait) {
        bool all_paired = true;
        for (int i = 0; i < n; ++i) {
            int ref = rp.result_refs.empty() ? i
                                             : (rp.result_refs[i] ? *rp.result_refs[i] : i);
            auto m = get_trait(ref, stage);
            if (!m) {
                all_paired = false;
                continue;
            }
            if ((mat4Apply(*rp.transform, rp.nominal[i]) - *m).norm() < COARSE_GATE * th)
                fast_pairs.emplace_back(rp.nominal[i], *m);
            else
                all_paired = false;
        }
        if (all_paired && (int)fast_pairs.size() == n) {
            std::vector<Eigen::Vector3d> xs, ys;
            for (auto& [a, b] : fast_pairs) {
                xs.push_back(a);
                ys.push_back(b);
            }
            auto [rms, T2] = computeTransformationNoId(xs, ys);
            if (T2 && 0.0 <= rms && rms < th && (int)fast_pairs.size() >= min_pts) {
                rp.transform = T2;
                rp.residual = rms;
                info.path = "fast";
                info.n_pairs = (int)fast_pairs.size();
                return {true, info};
            }
        }
    }
    // C. 慢路径
    rp.transform = mat4Identity();
    rp.transformed = false;
    rp.residual = 0.0;
    if (!measured_provider) return {false, info};
    auto [pts, refs] = measured_provider(stage);
    if ((int)pts.size() < 3) return {false, info};
    // C1. 初配准（快路径遗留配对）
    if ((int)fast_pairs.size() > 2) {
        std::vector<Eigen::Vector3d> xs, ys;
        for (auto& [a, b] : fast_pairs) {
            xs.push_back(a);
            ys.push_back(b);
        }
        auto [rms0, T0] = computeTransformationNoId(xs, ys);
        if (T0 && 0.0 <= rms0 && rms0 < COARSE_GATE * th) {
            auto pairs = nnMatch(rp.nominal, pts, *T0, COARSE_GATE * th);
            if ((int)pairs.size() >= 3 && (int)pairs.size() >= min_pts) {
                std::vector<Eigen::Vector3d> xs2, ys2;
                for (auto& [i, j] : pairs) {
                    xs2.push_back(rp.nominal[i]);
                    ys2.push_back(pts[j]);
                }
                auto [rms1, T1] = computeTransformationNoId(xs2, ys2);
                if (T1 && 0.0 <= rms1 && rms1 < th) {
                    rp.transform = T1;
                    rp.residual = rms1;
                    rp.result_refs.assign(n, std::nullopt);
                    for (auto& [i, j] : pairs) rp.result_refs[i] = refs[j];
                    rp.transformed = true;
                    info.path = "slow";
                    info.n_pairs = (int)pairs.size();
                    return {true, info};
                }
            }
        }
    }
    // C2. RANSAC 兜底
    std::vector<Eigen::Vector3d> A = (int)pts.size() > RANSAC_THIN ? thinNominalStep(rp.nominal)
                                                                   : rp.nominal;
    int k0 = std::min((int)A.size() - 1, RANSAC_K_MAX);
    std::vector<std::tuple<int, double, double>> attempts;
    attempts.emplace_back(k0, RANSAC_TOL_FACTOR * th, std::numeric_limits<double>::quiet_NaN());
    for (double f : {0.75, 0.5, 0.25, 1.25, 1.5, 2.0, 3.0, 4.0})
        attempts.emplace_back(3, 2.0 * f * th, f);
    for (auto& [kk, tol, factor] : attempts) {
        auto sfn = subset_fn ? subset_fn
                             : [](const std::vector<Eigen::Vector3d>& a,
                                  const std::vector<Eigen::Vector3d>& b, int k2, double t2) {
                                   return subsetNoId(a, b, k2, t2);
                               };
        auto sub_pairs = sfn(A, pts, kk, tol);
        {
            Json j = Json::object();
            j["k"] = kk;
            j["tol"] = tol;
            j["factor"] = factor;
            j["found"] = sub_pairs.has_value();
            info.attempts.push_back(j);
        }
        if (!sub_pairs) continue;
        std::vector<Eigen::Vector3d> xs, ys;
        for (auto& [i, j] : *sub_pairs) {
            xs.push_back(A[i]);
            ys.push_back(pts[j]);
        }
        auto [rms_s, Ts] = computeTransformationNoId(xs, ys);
        if (!Ts || rms_s >= COARSE_GATE * th) return {false, info};
        auto pairs = nnMatch(rp.nominal, pts, *Ts, COARSE_GATE * th);
        if ((int)pairs.size() < min_pts) return {false, info};
        std::vector<Eigen::Vector3d> xs2, ys2;
        for (auto& [i, j] : pairs) {
            xs2.push_back(rp.nominal[i]);
            ys2.push_back(pts[j]);
        }
        auto [rms_f, Tf] = computeTransformationNoId(xs2, ys2);
        if (Tf && 0.0 <= rms_f && rms_f < th) {
            rp.transform = Tf;
            rp.residual = rms_f;
            rp.result_refs.assign(n, std::nullopt);
            for (auto& [i, j] : pairs) rp.result_refs[i] = refs[j];
            rp.transformed = true;
            info.path = "ransac";
            info.n_pairs = (int)pairs.size();
            info.k_used = kk;
            info.factor = factor;
            return {true, info};
        }
        return {false, info};
    }
    return {false, info};
}

void transformIdentPoints(RefPointIdentificationPoints& rp, const Mat4& T) {
    for (auto& p : rp.nominal) p = mat4Apply(T, p);
    if (rp.transformed && rp.transform)
        rp.transform = mat4Mul(T, *rp.transform);  // 先旧后新
    else
        rp.transform = T;
    rp.transformed = true;
}

}  // namespace pg
