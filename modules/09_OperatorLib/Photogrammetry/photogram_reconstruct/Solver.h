// Solver.h —— 平差求解内核（内部验证复算产物重表达）：行式加权法方程稀疏直接求解。
//
// 装配 set_row → N=AᵀWA / c=AᵀWl（自然列序稀疏；行式累加）→ 单步 LM 阻尼
// (N+λ·diagN)x=c → 自然序 up-looking 稀疏 Cholesky（列合并填充预测）→ 前代/
// 回代 → 残差 → σ̂₀² 与 Q 对角（n 次稀疏回代）。
// 数学路径与沙盒逐位一致，等效性由 G3/G4 精度门保证（设计文档 §二）。
// 移植口径（261122 沙盒→主仓）：类名 SparseAdjustSolver 按计划改名 PhotogramSolver，
// 其余符号/常量原样；include 适配 pg/Num.h → 本目录 Num.h；注释按 C1 清洗，
// 不触碰任何数值与控制流。
#pragma once
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "Num.h"

namespace pg {

// NO_ENTRY = DBL_MAX
constexpr double NO_ENTRY = 1.7976931348623157e+308;
constexpr const char* EMPTY_COLUMN_MSG =
    "Sorry! Your equation-system is wrong! There is at least one column filled with "
    "ADJ::NO_ENTRY!";
constexpr const char* NOT_SOLVED_MSG = "Equation is not solved!";
constexpr int SOLV_ASSEMBLING = 0, SOLV_SOLVED = 1, SOLV_ERRORS_DONE = 2;

// LM 驱动参数（默认值，非实测调优）
constexpr double LAM0 = 1e-3;
constexpr double LAM_UP = 10.0;
constexpr double LAM_DOWN = 0.1;
constexpr double LAM_MIN = 1e-12;
constexpr double LAM_MAX = 1e12;
constexpr int LM_MAX_ITER = 50;
constexpr double TOL_DELTA = 1e-10;

class NotSolvedError : public std::runtime_error {
public:
    NotSolvedError() : std::runtime_error(NOT_SOLVED_MSG) {}
};
class EmptyColumnError : public std::runtime_error {
public:
    explicit EmptyColumnError(int column)
        : std::runtime_error(EMPTY_COLUMN_MSG), column(column) {}
    int column;
};

class PhotogramSolver {
public:
    explicit PhotogramSolver(int n) : n_(n) {
        if (n < 1) throw std::invalid_argument("PhotogramSolver: n>=1");
    }

    // ---- 装配 ----
    // coeffs = (cols 严格升序, vals)；rhs 哨兵门（== NO_ENTRY → 抛）
    void setRow(const std::vector<int>& cols, const std::vector<double>& vals, double rhs,
                double w);
    // setObservation：直接累加 N/c（不产生观测行；w<0 允许）
    void setObservation(const std::vector<int>& cols, const std::vector<double>& vals, double l,
                        double w);
    void setRowErrors(const std::vector<int>& cols, const std::vector<double>& vals, double obs);
    void reset();

    // ---- 符号阶段 ----
    void symbolicFactor();
    // ---- 数值阶段 ----
    void computeNAndC();
    // ---- Cholesky：非正定 → false（无容差）----
    bool computeCholesky();
    // ---- 回代 ----
    std::vector<double> solveVector(const std::vector<double>& b, int kmin = 0) const;
    // ---- 求解入口 ----
    bool solveLevenbergMarquardt(double lam);
    bool solve() { return solveLevenbergMarquardt(0.0); }

    // ---- 残差与协方差 ----
    std::vector<double> computeResiduals();
    bool solveErrors();

    // ---- 访问器 ----
    std::vector<double> getX() const;
    double getXError(int i) const;
    double getStdDeviation() const;
    int n() const { return n_; }
    int m() const { return m_; }
    int state() const { return state_; }
    // 未阻尼 N 对角（须先 computeNAndC/solve）
    std::vector<double> getNormalDiag() const {
        std::vector<double> out(n_);
        for (int j = 0; j < n_; ++j) out[j] = nvals_[j][0];
        return out;
    }
    Eigen::MatrixXd getNormalMatrixDense() const;

private:
    int n_ = 0;
    int m_ = 0;
    std::vector<std::vector<int>> rows_cols_;
    std::vector<std::vector<double>> rows_vals_;
    std::vector<double> l_, w_;
    struct ObsAdd {
        std::vector<int> cols;
        std::vector<double> vals;
        double l, w;
    };
    std::vector<ObsAdd> obs_;
    std::vector<std::map<int, double>> N_;
    std::vector<std::vector<double>> nvals_;
    std::vector<std::vector<int>> ncol_pat_;
    std::vector<double> c_;
    std::vector<double> diag_undamped_;
    std::vector<std::vector<int>> lcol_js_, lrow_js_;
    std::vector<std::vector<double>> lcol_vals_, lrow_vals_;
    std::vector<double> ldiag_, x_, v_;
    double sigma0_sq_ = 0.0;
    std::vector<double> sigma_i_sq_;
    std::vector<double> q_diag_;
    int state_ = SOLV_ASSEMBLING;
    bool structure_ready_ = false;
    std::pair<int, int> fingerprint_ = {-1, -1};
};

// ---- LM 驱动器模板（默认参数，非实测调优）----
struct LmProblem {
    int n = 0;
    // 在 x 处线性化的行流：返回 (cols, vals, rhs, w) 列表
    virtual std::vector<std::tuple<std::vector<int>, std::vector<double>, double, double>>
    rowsAt(const std::vector<double>& x) = 0;
    virtual double phi(const std::vector<double>& x) = 0;
    virtual ~LmProblem() = default;
};
// 成功 → {ok=true, x, sigma0, sigma, iterations, lam_final, Phi, sum_abs_delta_over_sigma}
struct LmResult {
    bool ok = false;
    std::vector<double> x;
    double sigma0 = 0.0;
    std::vector<double> sigma;
    int iterations = 0;
    double lam_final = 0.0;
    double Phi = 0.0;
    std::optional<double> sum_abs_delta_over_sigma;
    std::string warning;  // 终解失败等（带警告的成功）
    std::string fail_reason;
};
LmResult lmDriver(LmProblem& problem, const std::vector<double>& x0);

}  // namespace pg
