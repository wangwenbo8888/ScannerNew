// ba_schur.cpp —— 法方程分块＋消去物点（Schur 补）求解实现（接口与口径见 ba_schur.h）
#include "ba_schur.h"

#include <algorithm>
#include <cmath>

#include <Eigen/Dense>

namespace pg {
namespace {

constexpr int kBW = 6;              // 稠密块宽度（相机 6 个未知量）
constexpr int kMaxBlkPerRow = 8;    // 一行至多触及的稠密块数（影像行 1 块、标尺约束行 2 块）

struct PtBlk {
    std::vector<int> blk;                           // 与该物点耦合的稠密块序（升序去重）
    std::vector<Eigen::Matrix<double, kBW, 3>> B;  // 对应的 N_cp 子块（6×3）
    Eigen::Matrix3d D = Eigen::Matrix3d::Zero();   // N_pp（3×3）
    Eigen::Vector3d g = Eigen::Vector3d::Zero();   // c_p
};

}  // namespace

bool solveBaSchur(int nBlocks6, int nPoints, const std::vector<BaLinearRow>& rows,
                  double wFloor, double lam, std::vector<double>& delta, BaSchurStats* stats) {
    delta.clear();
    if (stats) {
        stats->nFrozen = 0;
        stats->normDx = 0.0;
    }
    if (nBlocks6 < 0 || nPoints < 0) return false;
    const int nDense = kBW * nBlocks6;
    const int nunk = nDense + 3 * nPoints;

    // ① 行校验：指针／列号／权重合法；同一行至多一个物点；一行至多 kMaxBlkPerRow 个稠密块
    for (const BaLinearRow& r : rows) {
        if (r.n < 0 || (r.n > 0 && (!r.cols || !r.vals))) return false;
        if (!std::isfinite(r.rhs) || !std::isfinite(r.w)) return false;
        int pt = -1, nb = 0, seen[kMaxBlkPerRow];
        for (int k = 0; k < r.n; ++k) {
            const int c = r.cols[k];
            if (c < 0 || c >= nunk || !std::isfinite(r.vals[k])) return false;
            if (c >= nDense) {
                const int pj = (c - nDense) / 3;
                if (pt >= 0 && pj != pt) return false;
                pt = pj;
            } else {
                const int b = c / kBW;
                bool found = false;
                for (int t = 0; t < nb; ++t) found = found || (seen[t] == b);
                if (!found) {
                    if (nb >= kMaxBlkPerRow) return false;
                    seen[nb++] = b;
                }
            }
        }
    }

    // ② 分块累加（朴素双重循环）：相机块 Ncc、相机梯度 gc、各物点的 D／g／B
    Eigen::MatrixXd Ncc = Eigen::MatrixXd::Zero(nDense, nDense);
    Eigen::VectorXd gc = Eigen::VectorXd::Zero(nDense);
    std::vector<PtBlk> pb(nPoints);
    for (const BaLinearRow& r : rows) {
        const double w = std::max(r.w, wFloor);
        int nb = 0, bid[kMaxBlkPerRow], ptIdx = -1;
        double a[kMaxBlkPerRow][kBW] = {};
        double ap[3] = {0.0, 0.0, 0.0};
        for (int k = 0; k < r.n; ++k) {
            const int c = r.cols[k];
            if (c >= nDense) {
                ap[(c - nDense) % 3] += r.vals[k];
                ptIdx = (c - nDense) / 3;
            } else {
                const int b = c / kBW, i = c % kBW;
                int slot = -1;
                for (int t = 0; t < nb; ++t)
                    if (bid[t] == b) { slot = t; break; }
                if (slot < 0) {
                    slot = nb++;
                    bid[slot] = b;
                }
                a[slot][i] += r.vals[k];
            }
        }
        // 块按序号升序（首现次序不保证有序）→ 下面的块对累加落在下三角
        for (int s = 1; s < nb; ++s) {
            int t = s;
            while (t > 0 && bid[t - 1] > bid[t]) {
                std::swap(bid[t - 1], bid[t]);
                for (int i = 0; i < kBW; ++i) std::swap(a[t - 1][i], a[t][i]);
                --t;
            }
        }
        PtBlk* p = (ptIdx >= 0) ? &pb[ptIdx] : nullptr;
        if (p) {
            for (int i = 0; i < 3; ++i) {
                p->g(i) += w * ap[i] * r.rhs;
                for (int k = 0; k < 3; ++k) p->D(k, i) += w * ap[k] * ap[i];
            }
        }
        for (int s = 0; s < nb; ++s) {
            const int b0 = kBW * bid[s];
            for (int i = 0; i < kBW; ++i) {
                gc(b0 + i) += w * a[s][i] * r.rhs;
                for (int t = 0; t <= s; ++t) {
                    const int b1 = kBW * bid[t];
                    for (int k = 0; k < kBW; ++k) Ncc(b0 + k, b1 + i) += w * a[s][k] * a[t][i];
                }
            }
        }
        if (p) {
            for (int s = 0; s < nb; ++s) {
                int slot = -1;
                for (size_t t = 0; t < p->blk.size(); ++t)
                    if (p->blk[t] == bid[s]) { slot = (int)t; break; }
                if (slot < 0) {
                    slot = (int)p->blk.size();
                    p->blk.push_back(bid[s]);
                    p->B.push_back(Eigen::Matrix<double, kBW, 3>::Zero());
                }
                Eigen::Matrix<double, kBW, 3>& Bm = p->B[slot];
                for (int i = 0; i < kBW; ++i)
                    for (int k = 0; k < 3; ++k) Bm(i, k) += w * a[s][i] * ap[k];
            }
        }
    }
    {   // 相机块对称化：下三角已满，补上三角（对角块本就满）
        for (int i = 0; i < nDense; ++i)
            for (int j = i + 1; j < nDense; ++j) Ncc(i, j) = Ncc(j, i);
    }
    // 各物点的耦合块按块序升序（Schur 补的块对累加落在下三角）
    for (PtBlk& p : pb) {
        const int m = (int)p.blk.size();
        for (int s = 1; s < m; ++s) {
            int t = s;
            while (t > 0 && p.blk[t - 1] > p.blk[t]) {
                std::swap(p.blk[t - 1], p.blk[t]);
                std::swap(p.B[t - 1], p.B[t]);
                --t;
            }
        }
    }

    // ③ 孤儿变量冻结（同既有口径）：对角 < max(diagMax×1e-12, 1e-12) → 行列清零、单位刚度、
    //    梯度清零 → 增量为 0。死点（|X| 爆炸后 J≈0）与无观测未知量都落在这里
    double diagMax = 0.0;
    for (int i = 0; i < nDense; ++i) diagMax = std::max(diagMax, Ncc(i, i));
    for (const PtBlk& p : pb)
        for (int k = 0; k < 3; ++k) diagMax = std::max(diagMax, p.D(k, k));
    const double singFloor = std::max(diagMax * 1e-12, 1e-12);
    int nFrozen = 0;
    std::vector<char> frozenD(nDense, 0);
    for (int i = 0; i < nDense; ++i)
        if (Ncc(i, i) < singFloor) {
            frozenD[i] = 1;
            ++nFrozen;
            Ncc.row(i).setZero();
            Ncc.col(i).setZero();
            Ncc(i, i) = 1.0;
            gc(i) = 0.0;
        }
    for (PtBlk& p : pb)
        for (int k = 0; k < 3; ++k)
            if (p.D(k, k) < singFloor) {
                ++nFrozen;
                p.D.row(k).setZero();
                p.D.col(k).setZero();
                p.D(k, k) = 1.0;
                p.g(k) = 0.0;
                for (auto& b : p.B) b.row(k).setZero();
            }
    for (PtBlk& p : pb)                                     // 冻结的稠密列：清掉与各物点的耦合
        for (size_t s = 0; s < p.blk.size(); ++s)
            for (int i = 0; i < kBW; ++i)
                if (frozenD[kBW * p.blk[s] + i]) p.B[s].row(i).setZero();

    // ④ LM 阻尼：对角 ×(1+λ)
    Ncc.diagonal() *= (1.0 + lam);
    for (PtBlk& p : pb) p.D.diagonal() *= (1.0 + lam);

    // ⑤ 消去物点：S = Ncc − Σ_j Σ_ab B_a D_j⁻¹ B_bᵀ，rhs = gc − Σ_j Σ_a B_a D_j⁻¹ g_j
    std::vector<Eigen::Matrix3d> Dinv(nPoints);
    for (int j = 0; j < nPoints; ++j) Dinv[j] = pb[j].D.inverse();
    Eigen::MatrixXd S = Ncc;
    Eigen::VectorXd rhs = gc;
    std::vector<Eigen::Matrix<double, 3, kBW>> M;
    for (int j = 0; j < nPoints; ++j) {
        const PtBlk& p = pb[j];
        const int m = (int)p.blk.size();
        if (m == 0) continue;
        const Eigen::Vector3d y = Dinv[j] * p.g;
        M.assign(m, Eigen::Matrix<double, 3, kBW>::Zero());
        for (int b = 0; b < m; ++b) M[b].noalias() = Dinv[j] * p.B[b].transpose();   // D⁻¹ B_bᵀ
        for (int a = 0; a < m; ++a) {
            const int ba = kBW * p.blk[a];
            rhs.segment<kBW>(ba).noalias() -= p.B[a] * y;                            // B_a D⁻¹ g
            for (int b = 0; b <= a; ++b)                                             // 下三角
                S.block<kBW, kBW>(ba, kBW * p.blk[b]).noalias() -= p.B[a] * M[b];    // B_a D⁻¹ B_bᵀ
        }
    }
    for (int i = 0; i < nDense; ++i)                                                  // 对称化
        for (int j = i + 1; j < nDense; ++j) S(i, j) = S(j, i);

    // ⑥ 稠密块求解：Cholesky；不正定则退回部分主元 LU
    Eigen::VectorXd dxc(nDense);
    bool ok = true;
    if (nDense > 0) {
        ok = false;
        Eigen::LLT<Eigen::MatrixXd> llt(S);
        if (llt.info() == Eigen::Success) {
            dxc = llt.solve(rhs);
            ok = dxc.allFinite();
        }
        if (!ok) {
            Eigen::PartialPivLU<Eigen::MatrixXd> lu2(S);
            dxc = lu2.solve(rhs);
            ok = dxc.allFinite();
        }
        if (!ok) return false;
    }

    // ⑦ 回代：dx_p(j) = D_j⁻¹ (g_j − Σ_a B_aᵀ dx_c(a))
    delta.assign(nunk, 0.0);
    for (int i = 0; i < nDense; ++i) delta[i] = dxc(i);
    double ndx = 0.0;
    for (int i = 0; i < nDense; ++i) ndx += dxc(i) * dxc(i);
    for (int j = 0; j < nPoints; ++j) {
        const PtBlk& p = pb[j];
        Eigen::Vector3d t = p.g;
        for (size_t a = 0; a < p.blk.size(); ++a) {
            const int ba = kBW * p.blk[a];
            const Eigen::Matrix<double, kBW, 3>& Bm = p.B[a];
            for (int k = 0; k < 3; ++k) {
                double s = 0.0;
                for (int i = 0; i < kBW; ++i) s += Bm(i, k) * dxc(ba + i);
                t(k) -= s;
            }
        }
        const Eigen::Vector3d dxp = Dinv[j] * t;
        for (int k = 0; k < 3; ++k) {
            if (!std::isfinite(dxp(k))) return false;
            delta[nDense + 3 * j + k] = dxp(k);
            ndx += dxp(k) * dxp(k);
        }
    }
    if (stats) {
        stats->nFrozen = nFrozen;
        stats->normDx = std::sqrt(ndx);
    }
    return true;
}

}  // namespace pg
