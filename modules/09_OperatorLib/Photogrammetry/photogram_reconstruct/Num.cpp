#include "Num.h"

namespace pg {

Eigen::VectorXd lstsq(const Eigen::MatrixXd& A, const Eigen::VectorXd& b, LstsqInfo* info) {
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(A, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const Eigen::VectorXd& s = svd.singularValues();
    if (info) {
        info->rank = 0;
        if (s.size() > 0 && s[0] > 0.0) {
            double cut = std::max(A.rows(), A.cols()) * std::numeric_limits<double>::epsilon() * s[0];
            for (int i = 0; i < s.size(); ++i)
                if (s[i] > cut) info->rank++;
            info->cond = (s[s.size() - 1] > 0.0) ? s[0] / s[s.size() - 1]
                                                 : std::numeric_limits<double>::infinity();
        } else {
            info->cond = std::numeric_limits<double>::infinity();
        }
    }
    // x = V · S⁺ · Uᵀb
    Eigen::VectorXd y = svd.matrixU().transpose() * b;
    for (int i = 0; i < s.size(); ++i) {
        double cut = std::max(A.rows(), A.cols()) * std::numeric_limits<double>::epsilon() *
                     (s.size() > 0 ? s[0] : 0.0);
        y[i] = (s[i] > cut && s[i] > 0.0) ? y[i] / s[i] : 0.0;
    }
    return svd.matrixV() * y;
}

std::vector<Eigen::VectorXd> lstsqMulti(const Eigen::MatrixXd& A, const Eigen::MatrixXd& B,
                                        LstsqInfo* info) {
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(A, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const Eigen::VectorXd& s = svd.singularValues();
    double cut = 0.0;
    if (s.size() > 0 && s[0] > 0.0)
        cut = std::max(A.rows(), A.cols()) * std::numeric_limits<double>::epsilon() * s[0];
    if (info) {
        info->rank = 0;
        for (int i = 0; i < s.size(); ++i)
            if (s[i] > cut) info->rank++;
        info->cond = (s.size() > 0 && s[s.size() - 1] > 0.0)
                         ? s[0] / s[s.size() - 1]
                         : std::numeric_limits<double>::infinity();
    }
    std::vector<Eigen::VectorXd> out;
    out.reserve(B.cols());
    for (int col = 0; col < B.cols(); ++col) {
        Eigen::VectorXd y = svd.matrixU().transpose() * B.col(col);
        for (int i = 0; i < s.size(); ++i)
            y[i] = (s[i] > cut) ? y[i] / s[i] : 0.0;
        out.push_back(svd.matrixV() * y);
    }
    return out;
}

std::optional<Eigen::VectorXd> denseCholeskySolve(const Eigen::MatrixXd& A,
                                                  const Eigen::VectorXd& b, bool b_none) {
    const int n = static_cast<int>(A.rows());
    Eigen::MatrixXd L = Eigen::MatrixXd::Zero(n, n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A(i, j);
            for (int t = 0; t < j; ++t) s -= L(i, t) * L(j, t);
            if (i == j) {
                if (!(s > 0.0) || !std::isfinite(s)) return std::nullopt;
                L(i, i) = std::sqrt(s);
            } else {
                L(i, j) = s / L(j, j);
            }
        }
    }
    if (b_none || b.size() == 0) {
        Eigen::VectorXd empty;
        return empty;  // 仅分解成功标记（x 为空向量）
    }
    Eigen::VectorXd y = Eigen::VectorXd::Zero(n), x = Eigen::VectorXd::Zero(n);
    for (int i = 0; i < n; ++i) {
        double s = b[i];
        for (int j = 0; j < i; ++j) s -= L(i, j) * y[j];
        y[i] = s / L(i, i);
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = y[i];
        for (int j = i + 1; j < n; ++j) s -= L(j, i) * x[j];
        x[i] = s / L(i, i);
    }
    for (int i = 0; i < n; ++i)
        if (!std::isfinite(x[i])) return std::nullopt;
    return x;
}

Eigen::VectorXd symmetricLstsq(const Eigen::MatrixXd& N, const Eigen::VectorXd& c) {
    // 对称半正定阵的最小范数解：LLT 快路径失败（秩亏）→ 特征分解伪逆
    Eigen::LLT<Eigen::MatrixXd> llt(N);
    if (llt.info() == Eigen::Success) {
        bool pos = true;
        for (int i = 0; i < N.rows(); ++i)
            if (!(llt.matrixL()(i, i) > 0.0)) { pos = false; break; }
        if (pos) return llt.solve(c);
    }
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(N);
    if (es.info() != Eigen::Success) throw std::runtime_error("symmetricLstsq: eigen 失败");
    Eigen::VectorXd vals = es.eigenvalues();
    double cut = N.rows() * std::numeric_limits<double>::epsilon() *
                 (vals.size() ? std::max(std::abs(vals[vals.size() - 1]), 0.0) : 0.0);
    if (cut <= 0.0) cut = 1e-300;
    Eigen::VectorXd y = es.eigenvectors().transpose() * c;
    for (int i = 0; i < y.size(); ++i)
        y[i] = (std::abs(vals[i]) > cut) ? y[i] / vals[i] : 0.0;
    return es.eigenvectors() * y;
}

}  // namespace pg
