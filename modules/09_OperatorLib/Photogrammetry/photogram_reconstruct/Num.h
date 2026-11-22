// Num.h —— 数值共用内核（内部验证复算产物重表达）：median / lstsq / cholesky 等
// numpy 数值操作的 C++ 等价面；本目录 Orientation/Solver/IntersectionScale 共用。
//
// 数学路径与沙盒逐位一致，等效性由 G3/G4 精度门保证（设计文档 §二）；
// 注释按 C1 清洗，不触碰任何数值与控制流。
#pragma once
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <vector>

namespace pg {

// numpy.median：偶数个取中间两均值（线性插值）
inline double median(std::vector<double> v) {
    if (v.empty()) return std::numeric_limits<double>::quiet_NaN();
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    if (n % 2 == 1) return v[n / 2];
    return 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// numpy.linalg.lstsq(A, b, rcond=None) 等价：thin SVD + 截止
//   cutoff = max(M,N)·eps·s_max（numpy rcond=None 语义）；秩 = s > cutoff。
//   返回最小范数解；可选输出秩 / 条件数（s0/s_min，s_min≤0 → inf）。
struct LstsqInfo {
    int rank = 0;
    double cond = std::numeric_limits<double>::infinity();
};
Eigen::VectorXd lstsq(const Eigen::MatrixXd& A, const Eigen::VectorXd& b, LstsqInfo* info = nullptr);

// 多右端 lstsq（set_from_old 的 B(n,2)）：逐列复用同一分解
std::vector<Eigen::VectorXd> lstsqMulti(const Eigen::MatrixXd& A, const Eigen::MatrixXd& B,
                                        LstsqInfo* info = nullptr);

// 稠密 LLᵀ Cholesky（iscale.cholesky_solve / solver.dense_cholesky_solve /
// orientation.dense_cholesky_solve 的合体；失败判据取最严：s<=0 或非有限 → 失败；
// 解含非有限分量 → 失败）。b 为空 → 只分解（x = nullopt）。
std::optional<Eigen::VectorXd> denseCholeskySolve(const Eigen::MatrixXd& A,
                                                  const Eigen::VectorXd& b,
                                                  bool b_none = false);

// 方阵 N 的最小范数解（增广 inner 基准用）：优先 Cholesky，失败退 SVD 伪逆
//   —— np.linalg.lstsq(N, c, rcond=None) 的对称阵快路径
Eigen::VectorXd symmetricLstsq(const Eigen::MatrixXd& N, const Eigen::VectorXd& c);

inline bool isfinite(double x) { return std::isfinite(x); }

}  // namespace pg
