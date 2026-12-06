// test_ba_schur.cpp —— 光束法平差线性求解（法方程分块＋消去物点，ba_schur.h）单测
//
// 参照解：测试内独立构造的稠密法方程（同权重下限、同冻结口径、同 LM 阻尼）经稠密 Cholesky
// 求解；被测解与参照解之差须在舍入量级（相对 |dx| 最大分量 < 1e-9）。
// 行数据＝真实形态的雅可比行：相机环绕目标、朝向目标的针孔投影，对未知量做数值微分；
// 相机 0 固定（其行只有物点列），其余相机每台占一个 6 宽块。标尺约束物点并入稠密块
//（各占一个 6 宽块的前 3 列），约束行只触及稠密块。
#include <gtest/gtest.h>

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "../photogram_reconstruct/ba_schur.h"

namespace {

constexpr double kF = 1800.0, kCx = 844.0, kCy = 700.0;

Eigen::Matrix3d rodrigues(const Eigen::Vector3d& w) {
    const double th = w.norm();
    Eigen::Matrix3d K;
    K << 0.0, -w[2], w[1], w[2], 0.0, -w[0], -w[1], w[0], 0.0;
    if (th < 1e-12) return Eigen::Matrix3d::Identity() + K;
    return Eigen::Matrix3d::Identity() + (std::sin(th) / th) * K +
           ((1.0 - std::cos(th)) / (th * th)) * (K * K);
}

// 投影：q = R·(X − C)，u = cx − f·q0/q2，v = cy + f·q1/q2
Eigen::Vector2d project(const Eigen::Vector3d& w, const Eigen::Vector3d& C,
                        const Eigen::Vector3d& X) {
    const Eigen::Vector3d q = rodrigues(w) * (X - C);
    return {kCx - kF * q[0] / q[2], kCy + kF * q[1] / q[2]};
}

// 测试问题。布局与 ba_schur.h 一致：相机 1..nCams−1 各占一个 6 宽块；前 densePts 个物点并入
// 稠密块（标尺约束物点），其余 nPoints 个物点是独立的 3×3 块。
struct Problem {
    int nCams = 0, densePts = 0, nPoints = 0;
    std::vector<Eigen::Vector3d> wc, Xc, pts;   // 真值
    std::vector<std::vector<int>> cols;
    std::vector<std::vector<double>> vals;
    std::vector<double> rhs, w;
    int nBlocks6() const { return (nCams - 1) + densePts; }
    int nDense() const { return 6 * nBlocks6(); }
    int nunk() const { return nDense() + 3 * nPoints; }
    int ptCol(int j, int k) const {
        return j < densePts ? 6 * (nCams - 1 + j) + k : nDense() + 3 * (j - densePts) + k;
    }
    std::vector<pg::BaLinearRow> rows() const {
        std::vector<pg::BaLinearRow> r;
        for (size_t i = 0; i < cols.size(); ++i)
            r.push_back({cols[i].data(), vals[i].data(), (int)cols[i].size(), rhs[i], w[i]});
        return r;
    }
};

struct GenOpts {
    double rejectFrac = 0.0;   // 随机降权到 1e-10 的观测比例
    int deadPoint = -1;        // 该点各观测行系数置零（|X| 爆炸后 J≈0）
    int orphanPoint = -1;      // 该点不给任何观测
    int orphanCam = -1;        // 该相机不给任何观测
    bool constraint = false;   // 给前两个稠密块物点加一行标尺约束
};

Problem makeProblem(int nCams, int densePts, int nPoints, unsigned seed, const GenOpts& o = {}) {
    Problem p;
    p.nCams = nCams;
    p.densePts = densePts;
    p.nPoints = nPoints;
    std::mt19937 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::uniform_real_distribution<double> ud(0.0, 1.0);
    const auto rv = [&]() {
        return Eigen::Vector3d(nd(rng), nd(rng), nd(rng));
    };
    const int nAll = densePts + nPoints;
    const Eigen::Vector3d target(0.0, 0.0, 150.0), up(0.0, 0.0, 1.0);
    p.Xc.resize(nCams);
    p.wc.resize(nCams);
    for (int ci = 0; ci < nCams; ++ci) {
        const double ang = 6.283185307179586 * ci / nCams;
        p.Xc[ci] = Eigen::Vector3d(900.0 * std::cos(ang), 900.0 * std::sin(ang),
                                   350.0 + 60.0 * std::sin(3.0 * ang));
        const Eigen::Vector3d zc = (p.Xc[ci] - target).normalized();
        const Eigen::Vector3d xc = up.cross(zc).normalized();
        const Eigen::Vector3d yc = zc.cross(xc);
        Eigen::Matrix3d R;
        R.row(0) = xc.transpose();
        R.row(1) = yc.transpose();
        R.row(2) = zc.transpose();
        const Eigen::AngleAxisd aa(R);
        p.wc[ci] = aa.axis() * aa.angle();
    }
    p.pts.resize(nAll);
    for (int j = 0; j < nAll; ++j) p.pts[j] = target + Eigen::Vector3d(80.0, 80.0, 50.0).cwiseProduct(rv());

    // 当前状态＝真值加小扰动（残差非零）；雅可比在当前状态处数值微分
    std::vector<Eigen::Vector3d> sw = p.wc, sc = p.Xc, sp = p.pts;
    for (int ci = 1; ci < nCams; ++ci) {
        sw[ci] += 0.002 * rv();
        sc[ci] += 0.5 * rv();
    }
    for (int j = 0; j < nAll; ++j) sp[j] += 0.3 * rv();

    for (int ci = 0; ci < nCams; ++ci) {
        if (ci == o.orphanCam) continue;
        for (int j = 0; j < nAll; ++j) {
            if (j == o.orphanPoint) continue;
            if (ud(rng) < 0.35) continue;                    // 每点约 65% 的相机看到
            const Eigen::Vector2d uvObs =
                project(p.wc[ci], p.Xc[ci], p.pts[j]) + Eigen::Vector2d(0.4 * nd(rng), 0.4 * nd(rng));
            const Eigen::Vector2d uvCur = project(sw[ci], sc[ci], sp[j]);
            std::vector<int> c;
            if (ci > 0)
                for (int k = 0; k < 6; ++k) c.push_back(6 * (ci - 1) + k);
            for (int k = 0; k < 3; ++k) c.push_back(p.ptCol(j, k));
            const int n = (int)c.size();
            std::vector<double> du(n), dv(n);
            const double eps = 1e-6;
            for (int k = 0; k < n; ++k) {
                Eigen::Vector3d dw = Eigen::Vector3d::Zero(), dC = Eigen::Vector3d::Zero(),
                                dP = Eigen::Vector3d::Zero();
                if (k < n - 3) {
                    if (k < 3) dw[k] = eps;
                    else dC[k - 3] = eps;
                } else {
                    dP[k - (n - 3)] = eps;
                }
                const Eigen::Vector2d uvP = project(sw[ci] + dw, sc[ci] + dC, sp[j] + dP);
                const Eigen::Vector2d uvM = project(sw[ci] - dw, sc[ci] - dC, sp[j] - dP);
                du[k] = (uvP[0] - uvM[0]) / (2.0 * eps);
                dv[k] = (uvP[1] - uvM[1]) / (2.0 * eps);
            }
            if (j == o.deadPoint) {                         // 死点：整行雅可比≈0
                std::fill(du.begin(), du.end(), 0.0);
                std::fill(dv.begin(), dv.end(), 0.0);
            }
            const double wt = (ud(rng) < o.rejectFrac) ? 1e-10 : 1.0;
            p.cols.push_back(c);
            p.vals.push_back(du);
            p.rhs.push_back(uvObs[0] - uvCur[0]);
            p.w.push_back(wt);
            p.cols.push_back(c);
            p.vals.push_back(dv);
            p.rhs.push_back(uvObs[1] - uvCur[1]);
            p.w.push_back(wt);
        }
    }
    if (o.constraint && densePts >= 2) {
        const Eigen::Vector3d diff = sp[0] - sp[1];
        const double d = diff.norm();
        const Eigen::Vector3d jac = diff / d;
        const double dTrue = (p.pts[0] - p.pts[1]).norm();
        std::vector<int> c;
        std::vector<double> v;
        for (int k = 0; k < 3; ++k) { c.push_back(p.ptCol(0, k)); v.push_back(jac[k]); }
        for (int k = 0; k < 3; ++k) { c.push_back(p.ptCol(1, k)); v.push_back(-jac[k]); }
        p.cols.push_back(c);
        p.vals.push_back(v);
        p.rhs.push_back(dTrue - d);
        p.w.push_back(1.0 / (0.05 * 0.05));                 // σ=0.05mm
    }
    return p;
}

// 参照：稠密法方程（不含冻结与阻尼）
void buildNormal(const Problem& pr, double wFloor, Eigen::MatrixXd& N, Eigen::VectorXd& c) {
    const int n = pr.nunk();
    N = Eigen::MatrixXd::Zero(n, n);
    c = Eigen::VectorXd::Zero(n);
    for (size_t i = 0; i < pr.cols.size(); ++i) {
        const double w = std::max(pr.w[i], wFloor);
        const int m = (int)pr.cols[i].size();
        for (int k = 0; k < m; ++k) {
            c(pr.cols[i][k]) += w * pr.vals[i][k] * pr.rhs[i];
            for (int l = 0; l < m; ++l)
                N(pr.cols[i][k], pr.cols[i][l]) += w * pr.vals[i][k] * pr.vals[i][l];
        }
    }
}

// 参照方程组：同口径冻结（对角近零 → 行列清零、单位刚度、梯度清零）＋ LM 阻尼（对角 ×(1+λ)）
void refSystem(const Problem& pr, double wFloor, double lam, Eigen::MatrixXd& N,
               Eigen::VectorXd& c) {
    buildNormal(pr, wFloor, N, c);
    double diagMax = 0.0;
    for (int i = 0; i < N.rows(); ++i) diagMax = std::max(diagMax, N(i, i));
    const double floor0 = std::max(diagMax * 1e-12, 1e-12);
    for (int i = 0; i < N.rows(); ++i)
        if (N(i, i) < floor0) {
            N.row(i).setZero();
            N.col(i).setZero();
            N(i, i) = 1.0;
            c(i) = 0.0;
        }
    N.diagonal() *= (1.0 + lam);
}

// 参照解：参照方程组经稠密 Cholesky 求解
Eigen::VectorXd refSolve(const Problem& pr, double wFloor, double lam) {
    Eigen::MatrixXd N;
    Eigen::VectorXd c;
    refSystem(pr, wFloor, lam, N, c);
    return N.llt().solve(c);
}

void expectMatchesRef(const Problem& pr, double wFloor, double lam) {
    const Eigen::VectorXd ref = refSolve(pr, wFloor, lam);
    std::vector<double> delta;
    pg::BaSchurStats st;
    ASSERT_TRUE(pg::solveBaSchur(pr.nBlocks6(), pr.nPoints, pr.rows(), wFloor, lam, delta, &st));
    ASSERT_EQ(delta.size(), (size_t)pr.nunk());
    double mx = 0.0, md = 0.0;
    for (int i = 0; i < pr.nunk(); ++i) {
        mx = std::max(mx, std::fabs(ref[i]));
        md = std::max(md, std::fabs(ref[i] - delta[i]));
    }
    EXPECT_LT(md, 1e-9 * std::max(mx, 1e-12)) << "λ=" << lam << "：与稠密参照解的最大差 " << md;
    // 被测解在参照方程组（冻结＋阻尼后）上的残差须在舍入量级
    Eigen::MatrixXd N;
    Eigen::VectorXd c;
    refSystem(pr, wFloor, lam, N, c);
    const double res = (N * Eigen::Map<Eigen::VectorXd>(delta.data(), pr.nunk()) - c).norm();
    EXPECT_LT(res, 1e-10 * std::max(c.norm(), mx * N.diagonal().cwiseAbs().maxCoeff()))
        << "λ=" << lam << "：参照方程组上的残差 " << res;
}

}  // namespace

// 普通：12 台相机、50 个独立物点——与稠密参照解一致
TEST(BaSchur, MatchesDenseReferencePlain) {
    const Problem pr = makeProblem(12, 0, 50, 20261206u);
    expectMatchesRef(pr, 1e-8, 1e-3);
}

// 阻尼从弱到极强——都一致
TEST(BaSchur, MatchesDenseReferenceAcrossDamping) {
    const Problem pr = makeProblem(14, 0, 40, 7u);
    for (double lam : {1e-3, 1.0, 1e4}) expectMatchesRef(pr, 1e-8, lam);
}

// 含降权观测（1e-10，低于行权下限 1e-8）与死点（整行雅可比为 0）
TEST(BaSchur, MatchesDenseReferenceWithRejectedAndDead) {
    GenOpts o;
    o.rejectFrac = 0.12;
    o.deadPoint = 3;
    const Problem pr = makeProblem(12, 0, 40, 11u, o);
    expectMatchesRef(pr, 1e-8, 1e-3);
    expectMatchesRef(pr, 1e-8, 1e2);
}

// 行权下限由调用方给定：下限 1e-12 时 1e-10 的降权观测照常参与（与参照一致）
TEST(BaSchur, HonorsWeightFloor) {
    GenOpts o;
    o.rejectFrac = 0.2;
    const Problem pr = makeProblem(10, 0, 30, 13u, o);
    expectMatchesRef(pr, 1e-12, 1e-3);
    expectMatchesRef(pr, 1e-4, 1e-3);
}

// 孤儿未知量（无观测的物点、无观测的相机）与死点：增量恰为 0，并计入冻结数
TEST(BaSchur, OrphansAndDeadPointsGetZeroIncrement) {
    GenOpts o;
    o.deadPoint = 2;
    o.orphanPoint = 5;
    o.orphanCam = 4;
    const Problem pr = makeProblem(12, 0, 40, 17u, o);
    std::vector<double> delta;
    pg::BaSchurStats st;
    ASSERT_TRUE(pg::solveBaSchur(pr.nBlocks6(), pr.nPoints, pr.rows(), 1e-8, 1e-3, delta, &st));
    ASSERT_EQ(delta.size(), (size_t)pr.nunk());
    for (int k = 0; k < 3; ++k) {
        EXPECT_DOUBLE_EQ(delta[pr.ptCol(2, k)], 0.0) << "死点坐标 " << k;
        EXPECT_DOUBLE_EQ(delta[pr.ptCol(5, k)], 0.0) << "孤儿点坐标 " << k;
    }
    for (int k = 0; k < 6; ++k) EXPECT_DOUBLE_EQ(delta[6 * 3 + k], 0.0) << "孤儿相机未知量 " << k;
    EXPECT_EQ(st.nFrozen, 3 + 3 + 6);
    expectMatchesRef(pr, 1e-8, 1e-3);
}

// 标尺约束物点并入稠密块＋一行约束（只触及稠密块）
TEST(BaSchur, ConstrainedPointsLiveInDenseBlock) {
    GenOpts o;
    o.constraint = true;
    const Problem pr = makeProblem(12, 2, 40, 19u, o);
    for (double lam : {1e-6, 1e-3, 1e2}) expectMatchesRef(pr, 1e-12, lam);
}

// 极强阻尼下增量≈梯度/(λ·对角)——确认阻尼与梯度的口径
TEST(BaSchur, StrongDampingFollowsGradientOverDampedDiagonal) {
    const Problem pr = makeProblem(12, 0, 40, 23u);
    Eigen::MatrixXd N;
    Eigen::VectorXd c;
    buildNormal(pr, 1e-8, N, c);
    const double lam = 1e9;
    std::vector<double> delta;
    ASSERT_TRUE(pg::solveBaSchur(pr.nBlocks6(), pr.nPoints, pr.rows(), 1e-8, lam, delta, nullptr));
    int checked = 0;
    for (int i = 0; i < pr.nunk(); ++i) {
        const double approx = c(i) / (lam * N(i, i));
        if (std::fabs(approx) < 1e-12) continue;
        EXPECT_NEAR(delta[i] / approx, 1.0, 1e-6) << "未知量 " << i;
        ++checked;
    }
    EXPECT_GT(checked, 100);
}

// 只有一台相机（无稠密块）：只有物点未知量
TEST(BaSchur, SingleCameraHasNoDenseBlock) {
    const Problem pr = makeProblem(1, 0, 30, 29u);
    expectMatchesRef(pr, 1e-8, 1e-3);
}

// 没有任何行：全部未知量冻结，增量为 0
TEST(BaSchur, NoRowsGivesAllZero) {
    Problem pr;
    pr.nCams = 4;
    pr.nPoints = 5;
    std::vector<double> delta;
    pg::BaSchurStats st;
    ASSERT_TRUE(pg::solveBaSchur(pr.nBlocks6(), pr.nPoints, {}, 1e-8, 1e-3, delta, &st));
    ASSERT_EQ(delta.size(), (size_t)pr.nunk());
    for (double d : delta) EXPECT_DOUBLE_EQ(d, 0.0);
    EXPECT_EQ(st.nFrozen, pr.nunk());
}

// 违反布局约定的行：同一行同时出现两个独立物点 → 拒绝
TEST(BaSchur, RejectsRowCouplingTwoIndependentPoints) {
    Problem pr;
    pr.nCams = 3;
    pr.nPoints = 4;
    pr.nDense();   // = 12
    const std::vector<int> c = {12, 13, 14, 15, 16, 17};    // 物点 0 与物点 1
    const std::vector<double> v = {1, 1, 1, -1, -1, -1};
    pr.cols.push_back(c);
    pr.vals.push_back(v);
    pr.rhs.push_back(0.0);
    pr.w.push_back(1.0);
    std::vector<double> delta;
    EXPECT_FALSE(pg::solveBaSchur(pr.nBlocks6(), pr.nPoints, pr.rows(), 1e-8, 1e-3, delta, nullptr));
    // 列号越界 → 拒绝
    Problem pr2;
    pr2.nCams = 3;
    pr2.nPoints = 4;
    const std::vector<int> c2 = {0, 24};
    const std::vector<double> v2 = {1, 1};
    pr2.cols.push_back(c2);
    pr2.vals.push_back(v2);
    pr2.rhs.push_back(0.0);
    pr2.w.push_back(1.0);
    EXPECT_FALSE(pg::solveBaSchur(pr2.nBlocks6(), pr2.nPoints, pr2.rows(), 1e-8, 1e-3, delta, nullptr));
}
