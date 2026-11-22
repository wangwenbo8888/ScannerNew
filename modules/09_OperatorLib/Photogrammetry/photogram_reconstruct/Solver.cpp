#include "Solver.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <set>

namespace pg {
namespace {

void normalizeCols(const std::vector<int>& cols, const std::vector<double>& vals, int n,
                   std::vector<int>& out_cols, std::vector<double>& out_vals) {
    out_cols = cols;
    out_vals = vals;
    if (out_cols.empty()) throw std::invalid_argument("set_row: 整行均为 NO_ENTRY(空行)");
    if (out_cols.size() != out_vals.size())
        throw std::invalid_argument("set_row: (cols, vals) 长度不一致");
    for (size_t a = 0; a + 1 < out_cols.size(); ++a)
        if (out_cols[a] >= out_cols[a + 1])
            throw std::invalid_argument("set_row: cols 必须严格升序且不重复");
    for (int c : out_cols)
        if (!(0 <= c && c < n)) throw std::invalid_argument("set_row: 列号越界");
}

}  // namespace

void PhotogramSolver::setRow(const std::vector<int>& cols, const std::vector<double>& vals,
                                double rhs, double w) {
    if (state_ != SOLV_ASSEMBLING) throw std::runtime_error("set_row 仅允许 ASSEMBLING 态");
    if (w < 0.0) throw std::invalid_argument("行权 w < 0");
    if (rhs == NO_ENTRY)
        throw std::invalid_argument("set_row: rhs == NO_ENTRY(Impossible value for elem)");
    std::vector<int> oc;
    std::vector<double> ov;
    normalizeCols(cols, vals, n_, oc, ov);
    rows_cols_.push_back(std::move(oc));
    rows_vals_.push_back(std::move(ov));
    l_.push_back(rhs);
    w_.push_back(w);
    m_ += 1;
}

void PhotogramSolver::setObservation(const std::vector<int>& cols,
                                        const std::vector<double>& vals, double l, double w) {
    if (state_ != SOLV_ASSEMBLING) throw std::runtime_error("set_observation 仅允许 ASSEMBLING 态");
    ObsAdd o{cols, vals, l, w};
    obs_.push_back(std::move(o));
}

void PhotogramSolver::setRowErrors(const std::vector<int>& cols,
                                      const std::vector<double>& vals, double obs) {
    if (state_ != SOLV_SOLVED) throw std::runtime_error("set_row_errors 须 SOLVED 态");
    if ((int)v_.size() >= m_) throw std::runtime_error("残差行数超过 m");
    std::vector<int> oc;
    std::vector<double> ov;
    normalizeCols(cols, vals, n_, oc, ov);
    double s = 0.0;
    for (size_t i = 0; i < oc.size(); ++i) s += ov[i] * x_[oc[i]];
    v_.push_back(s - obs);
}

void PhotogramSolver::reset() {
    m_ = 0;
    rows_cols_.clear();
    rows_vals_.clear();
    l_.clear();
    w_.clear();
    obs_.clear();
    v_.clear();
    N_.clear();
    nvals_.clear();
    ncol_pat_.clear();
    c_.clear();
    diag_undamped_.clear();
    lcol_js_.clear();
    lcol_vals_.clear();
    lrow_js_.clear();
    lrow_vals_.clear();
    ldiag_.clear();
    x_.clear();
    sigma0_sq_ = 0.0;
    sigma_i_sq_.clear();
    q_diag_.clear();
    state_ = SOLV_ASSEMBLING;
    structure_ready_ = false;
    fingerprint_ = {-1, -1};
}

void PhotogramSolver::symbolicFactor() {
    int n = n_;
    std::vector<std::set<int>> Ncol_sets(n);
    for (const auto& cols : rows_cols_) {
        int ka = (int)cols.size();
        for (int a = 0; a < ka; ++a) {
            auto& setj = Ncol_sets[cols[a]];
            for (int b = a; b < ka; ++b) setj.insert(cols[b]);
        }
    }
    for (const auto& o : obs_) {
        int ka = (int)o.cols.size();
        for (int a = 0; a < ka; ++a) {
            auto& setj = Ncol_sets[o.cols[a]];
            for (int b = a; b < ka; ++b) setj.insert(o.cols[b]);
        }
    }
    for (int j = 0; j < n; ++j) {
        if (Ncol_sets[j].empty()) throw EmptyColumnError(j);
    }
    // L 列模式（列合并，按 L 行模式 rowpat 归并）
    std::vector<std::vector<int>> Lrow_tmp(n);
    std::vector<std::set<int>> Lcol_lists(n);
    for (int k = 0; k < n; ++k) {
        std::set<int> s(Ncol_sets[k]);
        for (int j : Lrow_tmp[k])
            for (int i : Lcol_lists[j])
                if (i > k) s.insert(i);
        Lcol_lists[k] = std::move(s);
        for (int i : Lcol_lists[k])
            if (i > k) Lrow_tmp[i].push_back(k);  // k 升序 ⇒ 列表升序
    }
    ncol_pat_.clear();
    lcol_js_.clear();
    for (int j = 0; j < n; ++j) {
        ncol_pat_.emplace_back(Ncol_sets[j].begin(), Ncol_sets[j].end());
        lcol_js_.emplace_back(Lcol_lists[j].begin(), Lcol_lists[j].end());
    }
    lrow_js_ = std::move(Lrow_tmp);
    structure_ready_ = true;
    fingerprint_ = {m_, (int)obs_.size()};
}

void PhotogramSolver::computeNAndC() {
    if (!structure_ready_) {
        symbolicFactor();
    } else if (fingerprint_ != std::make_pair(m_, (int)obs_.size())) {
        throw std::runtime_error("NO_ENTRY falsch?");
    }
    int n = n_;
    N_.assign(n, {});
    c_.assign(n, 0.0);
    auto accumulate = [&](const std::vector<int>& cols, const std::vector<double>& vals, double wr,
                          double wlr) {
        int ka = (int)cols.size();
        for (int a = 0; a < ka; ++a) {
            int j = cols[a];
            double aj = vals[a];
            auto& colj = N_[j];
            for (int b = a; b < ka; ++b) {
                int i = cols[b];
                colj[i] += wr * vals[b] * aj;  // (w·a_ri)·a_rj 左结合
            }
            c_[j] += wlr * aj;
        }
    };
    for (int r = 0; r < m_; ++r) {
        double wlr = w_[r] * l_[r];
        accumulate(rows_cols_[r], rows_vals_[r], w_[r], wlr);
    }
    for (const auto& o : obs_) {  // 直加（行后）
        double wlr = o.w * o.l;
        accumulate(o.cols, o.vals, o.w, wlr);
    }
    nvals_.clear();
    nvals_.resize(n);
    for (int j = 0; j < n; ++j) {
        const auto& colj = N_[j];
        // keys 升序（map 有序）
        size_t idx = 0;
        for (const auto& [i, v] : colj) {
            (void)v;
            if (idx >= ncol_pat_[j].size() || i != ncol_pat_[j][idx])
                throw std::runtime_error("NO_ENTRY falsch?");
            ++idx;
        }
        if (idx != ncol_pat_[j].size()) throw std::runtime_error("NO_ENTRY falsch?");
        nvals_[j].reserve(colj.size());
        for (const auto& [i, v] : colj) nvals_[j].push_back(v);
    }
    diag_undamped_.resize(n);
    for (int j = 0; j < n; ++j) diag_undamped_[j] = nvals_[j][0];  // 位置 0 = 对角
}

bool PhotogramSolver::computeCholesky() {
    int n = n_;
    const auto& Nvals = nvals_;
    const auto& Ndict = N_;
    const auto& Lcol_js = lcol_js_;
    const auto& Lrow_js = lrow_js_;
    std::vector<std::vector<double>> Lcol_vals(n);
    std::vector<std::vector<double>> Lrow_vals(n);
    std::vector<double> Ldiag(n, 0.0);
    for (int k = 0; k < n; ++k) {
        const auto& rk = Lrow_js[k];
        const auto& vk = Lrow_vals[k];  // 上一轮散射（k 行在列 < k 时填充）
        double s = Nvals[k][0];
        for (size_t idx = 0; idx < rk.size(); ++idx) {
            double t = vk[idx];
            s -= t * t;
        }
        if (s <= 0.0) return false;  // 非正定 → LM 增 λ 信号
        double Lkk = std::sqrt(s);
        Ldiag[k] = Lkk;
        const auto& cjk = Lcol_js[k];
        int ncol = (int)cjk.size();
        std::vector<double> cv(ncol, 0.0);
        cv[0] = Lkk;
        const auto& Nk = Ndict[k];
        for (int pos = 1; pos < ncol; ++pos) {
            int i = cjk[pos];
            auto it = Nk.find(i);
            double s2 = it != Nk.end() ? it->second : 0.0;
            const auto& ri = Lrow_js[i];
            const auto& vi = Lrow_vals[i];
            size_t p = 0, q = 0;
            size_t ni = ri.size(), nk = rk.size();
            while (p < ni && q < nk) {  // 双指针归并（升序 j；j<k）
                int ji = ri[p];
                if (ji >= k) break;
                int jk = rk[q];
                if (ji < jk) {
                    p++;
                } else if (ji > jk) {
                    q++;
                } else {
                    s2 -= vi[p] * vk[q];
                    p++;
                    q++;
                }
            }
            cv[pos] = s2 / Lkk;
        }
        Lcol_vals[k] = std::move(cv);
        for (int pos = 1; pos < ncol; ++pos) Lrow_vals[cjk[pos]].push_back(Lcol_vals[k][pos]);
    }
    lcol_vals_ = std::move(Lcol_vals);
    lrow_vals_ = std::move(Lrow_vals);
    ldiag_ = std::move(Ldiag);
    return true;
}

std::vector<double> PhotogramSolver::solveVector(const std::vector<double>& b, int kmin) const {
    int n = n_;
    std::vector<double> y(n, 0.0), x(n, 0.0);
    for (int i = kmin; i < n; ++i) {  // 前代（i 升序）
        double s = b[i];
        const auto& ri = lrow_js_[i];
        const auto& vi = lrow_vals_[i];
        for (size_t idx = 0; idx < ri.size(); ++idx) s -= vi[idx] * y[ri[idx]];
        y[i] = s / ldiag_[i];
    }
    for (int i = n - 1; i >= 0; --i) {  // 回代（i 降序）
        double s = y[i];
        const auto& ci = lcol_js_[i];
        const auto& cvi = lcol_vals_[i];
        for (size_t pos = 1; pos < ci.size(); ++pos) s -= cvi[pos] * x[ci[pos]];
        x[i] = s / ldiag_[i];
    }
    return x;
}

bool PhotogramSolver::solveLevenbergMarquardt(double lam) {
    if (lam < 0.0) throw std::invalid_argument("λ >= 0");
    if (state_ != SOLV_ASSEMBLING) return false;  // 已解拒绝
    computeNAndC();
    double lam1 = 1.0 + lam;
    for (int j = 0; j < n_; ++j) {  // multDiagonal(1+λ)
        double dj = diag_undamped_[j] * lam1;
        nvals_[j][0] = dj;
        N_[j][j] = dj;
    }
    if (!computeCholesky()) {
        for (int j = 0; j < n_; ++j) {  // 恢复原始对角
            nvals_[j][0] = diag_undamped_[j];
            N_[j][j] = diag_undamped_[j];
        }
        return false;
    }
    x_ = solveVector(c_);
    state_ = SOLV_SOLVED;
    return true;
}

std::vector<double> PhotogramSolver::computeResiduals() {
    if (state_ == SOLV_ASSEMBLING) throw NotSolvedError();
    std::vector<double> v;
    v.reserve(m_);
    for (int r = 0; r < m_; ++r) {
        const auto& cols = rows_cols_[r];
        const auto& vals = rows_vals_[r];
        double s = 0.0;
        for (size_t i = 0; i < cols.size(); ++i) s += vals[i] * x_[cols[i]];
        v.push_back(s - l_[r]);
    }
    v_ = std::move(v);
    return v_;
}

bool PhotogramSolver::solveErrors() {
    if (state_ == SOLV_ASSEMBLING) throw NotSolvedError();
    if ((int)v_.size() != m_)
        throw std::invalid_argument("残差数 != m：先 compute_residuals() 或逐行收满");
    int redundancy = m_ - n_;
    if (redundancy == 0) {
        sigma0_sq_ = 0.0;
    } else if (redundancy < 0) {
        throw std::logic_error("m < n: 欠定系统");
    } else {
        double s = 0.0;
        for (int r = 0; r < m_; ++r) s += w_[r] * v_[r] * v_[r];
        sigma0_sq_ = s / redundancy;
    }
    std::vector<double> e(n_, 0.0);
    q_diag_.assign(n_, 0.0);
    for (int k = 0; k < n_; ++k) {  // n 次稀疏回代取 N⁻¹ 对角
        e[k] = 1.0;
        auto z = solveVector(e, k);  // 前代自 k 行起算
        q_diag_[k] = z[k];
        e[k] = 0.0;
    }
    sigma_i_sq_.resize(n_);
    for (int i = 0; i < n_; ++i) sigma_i_sq_[i] = q_diag_[i] * sigma0_sq_;
    state_ = SOLV_ERRORS_DONE;
    return true;
}

std::vector<double> PhotogramSolver::getX() const {
    if (state_ == SOLV_ASSEMBLING) throw NotSolvedError();
    return x_;
}

double PhotogramSolver::getXError(int i) const {
    if (state_ == SOLV_ASSEMBLING) throw NotSolvedError();
    if (sigma_i_sq_.empty()) throw std::runtime_error("errors not computed yet (call solve_errors)");
    return std::sqrt(sigma_i_sq_[i]);
}

double PhotogramSolver::getStdDeviation() const {
    if (state_ == SOLV_ASSEMBLING) throw NotSolvedError();
    if (sigma_i_sq_.empty()) throw std::runtime_error("errors not computed yet (call solve_errors)");
    return std::sqrt(sigma0_sq_);
}

Eigen::MatrixXd PhotogramSolver::getNormalMatrixDense() const {
    Eigen::MatrixXd mat = Eigen::MatrixXd::Zero(n_, n_);
    for (int j = 0; j < n_; ++j) {
        mat(j, j) = diag_undamped_[j];
        for (const auto& [i, val] : N_[j])
            if (i != j) mat(i, j) = val;
    }
    return mat;
}

LmResult lmDriver(LmProblem& problem, const std::vector<double>& x0) {
    LmResult out;
    int n = problem.n;
    std::vector<double> x = x0;
    double lam = LAM0;
    double Phi = problem.phi(x);
    bool converged = false;
    int it = 0;
    std::vector<double> delta;
    for (it = 1; it <= LM_MAX_ITER; ++it) {
        PhotogramSolver s(n);
        for (const auto& [cols, vals, rhs, w] : problem.rowsAt(x)) s.setRow(cols, vals, rhs, w);
        while (true) {
            if (s.solveLevenbergMarquardt(lam)) break;
            lam *= LAM_UP;
            if (lam > LAM_MAX) {
                out.fail_reason = "non-PD even at LAM_MAX";
                return out;
            }
        }
        delta = s.getX();
        std::vector<double> x_try = x;
        for (int i = 0; i < n; ++i) x_try[i] += delta[i];
        double Phi_try = problem.phi(x_try);
        if (Phi_try <= Phi) {
            x = x_try;
            Phi = Phi_try;
            lam = std::max(lam * LAM_DOWN, LAM_MIN);
            double dmax = 0.0, xmax = 0.0;
            for (double d : delta) dmax = std::max(dmax, std::abs(d));
            for (double xi : x) xmax = std::max(xmax, std::abs(xi));
            if (dmax <= TOL_DELTA * std::max(1.0, xmax)) {
                converged = true;
                break;
            }
        } else {
            lam = std::min(lam * LAM_UP, LAM_MAX);
        }
    }
    if (!converged) {
        out.fail_reason = "MAX_ITER (" + std::to_string(LM_MAX_ITER) + ") reached without convergence";
        return out;
    }
    // 终解 + 精度：无阻尼重解
    PhotogramSolver s_final(n);
    for (const auto& [cols, vals, rhs, w] : problem.rowsAt(x)) s_final.setRow(cols, vals, rhs, w);
    if (!s_final.solve()) {
        out.ok = true;
        out.x = x;
        out.iterations = it;
        out.lam_final = lam;
        out.Phi = Phi;
        out.warning = "converged but final undamped solve failed";
        return out;
    }
    s_final.computeResiduals();
    s_final.solveErrors();
    out.ok = true;
    out.x = x;
    out.sigma0 = s_final.getStdDeviation();
    out.sigma.resize(n);
    for (int i = 0; i < n; ++i) out.sigma[i] = s_final.getXError(i);
    out.iterations = it;
    out.lam_final = lam;
    out.Phi = Phi;
    bool all_pos = true;
    for (double g : out.sigma)
        if (!(g > 0.0)) all_pos = false;
    if (all_pos) {
        double q = 0.0;
        for (int i = 0; i < n; ++i) q += std::abs(delta[i]) / out.sigma[i];
        out.sum_abs_delta_over_sigma = q;
    }
    return out;
}

}  // namespace pg
