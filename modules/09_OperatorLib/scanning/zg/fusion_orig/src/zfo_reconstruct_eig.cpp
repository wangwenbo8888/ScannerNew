// zfo_reconstruct_eig.cpp — 【261130 原版复刻引擎 ZFO】三个 Jacobi 特征分解与三分排序（原版 1.6.0 的逐句照抄）
// 依据：反汇编 zfo_impl\reconstruct\eig_c60_dis.txt（0x180799C60）、eig_4f0_dis.txt（0x1807994F0）、sort_dis.txt（0x180798CF0）；
//       0x180798E70 的循环与 4F0 相同（反汇编 0x180798E70～0x1807994E5）。伪码：zfo_re\04\pseudo_extra2\。
// 三个函数共用同一个「最大非对角元主元」的 Jacobi 循环，差别只在收尾：
//   4F0：按对角线三个值选最大/最小下标，输出两者的特征向量，val＝(最大, 中间, 最小)；迭代上限取参数
//   8E70：只输出最大特征值的特征向量，val[0] 被改写成最大值；迭代上限固定 100
//   9C60：对角线抄到 diagTmp 后升序快排，V 的列按升序重排、逐列定号；迭代上限固定 10
#include <cmath>

#include "zfo/zfo_reconstruct_detail.h"

namespace zfo {
namespace recon {

namespace {

/// 一轮旋转（三个函数完全相同）。A 行主序满矩阵，V 的列＝特征向量。
void Rotate(double* A, double* V, int p, int q) {
    const double app = A[p * 4];
    const double apq = A[p * 3 + q];
    const double aqq = A[q * 4];
    const double theta = std::atan2(apq * -2.0, aqq - app) * 0.5;
    const double s = std::sin(theta);
    const double c = std::cos(theta);
    const double twoCs = (apq + apq) * c;           // 2·apq·c
    A[p * 4] = (s * aqq) * s + (c * app) * c + twoCs * s;
    A[q * 4] = (c * aqq) * c + (s * app) * s - twoCs * s;
    {
        const double th2 = theta + theta;
        const double apq2 = std::sin(th2) * ((aqq - app) * 0.5) + std::cos(th2) * apq;
        A[p * 3 + q] = apq2;
        A[q * 3 + p] = apq2;
    }
    for (int k = 0; k < 3; ++k) {
        if (k == p || k == q) continue;
        {   // 行 k：A[k][p]、A[k][q]
            const double akp = A[k * 3 + p];
            const double akq = A[k * 3 + q];
            A[k * 3 + p] = c * akp + s * akq;
            A[k * 3 + q] = c * akq - s * akp;
        }
        {   // 列 k：A[p][k]、A[q][k]
            const double apk = A[p * 3 + k];
            const double aqk = A[q * 3 + k];
            A[p * 3 + k] = c * apk + s * aqk;
            A[q * 3 + k] = c * aqk - s * apk;
        }
    }
    for (int k = 0; k < 3; ++k) {
        const double vkp = V[k * 3 + p];
        const double vkq = V[k * 3 + q];
        V[k * 3 + p] = c * vkp + s * vkq;
        V[k * 3 + q] = c * vkq - s * vkp;
    }
}

/// 找最大非对角元，4F0（EigMaxMidMin）／8E70（EigMaxVector）的序列（0x1807995E0～968D；8E70 0x180798F60～9009 同序）：
/// A[1]→(0,1)、A[2]→(0,2)、A[3]→(1,0)、A[5]→(1,2)、A[6]→(2,0)、A[7]→(2,1)，严格大于才换（并列取先者；NaN 永不胜出）
double FindPivot(const double* A, int* p, int* q) {
    double m = std::fabs(A[1]);
    *p = 0; *q = 1;
    if (m < std::fabs(A[2])) { m = std::fabs(A[2]); *q = 2; }
    if (m < std::fabs(A[3])) { m = std::fabs(A[3]); *p = 1; *q = 0; }
    if (m < std::fabs(A[5])) { m = std::fabs(A[5]); *p = 1; *q = 2; }
    if (m < std::fabs(A[6])) { m = std::fabs(A[6]); *p = 2; *q = 0; }
    if (m < std::fabs(A[7])) { m = std::fabs(A[7]); *p = 2; *q = 1; }
    return m;
}

/// 9C60（EigSortedAscending）的序列（0x180799D50～9DFE）：少了 A[2] 那次检查——第二次查的是 yx（与 xy 同值，
/// 永不胜出），xz 耦合只在第四次以 (p,q)＝(2,0) 参与竞争。三个函数里只有 9C60 如此，复刻件此前对三者用了同一序列
double FindPivot9C60(const double* A, int* p, int* q) {
    double m = std::fabs(A[1]);
    *p = 0; *q = 1;
    if (m < std::fabs(A[3])) { m = std::fabs(A[3]); *p = 1; *q = 0; }
    if (m < std::fabs(A[5])) { m = std::fabs(A[5]); *p = 1; *q = 2; }
    if (m < std::fabs(A[6])) { m = std::fabs(A[6]); *p = 2; *q = 0; }
    if (m < std::fabs(A[7])) { m = std::fabs(A[7]); *p = 2; *q = 1; }
    return m;
}

/// 主循环：V＝I 起，到 eps > 最大非对角元 或 iter > maxIter 为止（最多 maxIter+1 次旋转）。
/// pivot9C60＝true 用 9C60 的枢轴序列（EigSortedAscending），否则用 4F0/8E70 的
void JacobiLoop(double* A, double* V, double eps, int maxIter, bool pivot9C60) {
    for (int i = 0; i < 9; ++i) V[i] = 0.0;
    V[0] = V[4] = V[8] = 1.0;
    int iter = 0;
    for (;;) {
        int p, q;
        const double m = pivot9C60 ? FindPivot9C60(A, &p, &q) : FindPivot(A, &p, &q);
        if (eps > m) break;
        if (iter > maxIter) break;
        ++iter;
        Rotate(A, V, p, q);
    }
}

/// 列 iMax 的三个分量和 < 0 时整体变号
void FixSign(const double* V, int col, double* ev) {
    for (int k = 0; k < 3; ++k) ev[k] = V[k * 3 + col];
    if (0.0 + ev[0] + ev[1] + ev[2] < 0.0) { ev[0] = -ev[0]; ev[1] = -ev[1]; ev[2] = -ev[2]; }
}

}  // namespace

void EigMaxMidMin(const double* A, double* V, double* val, double eps, int maxIter, double* evMax, double* evMin) {
    double B[9];
    std::memcpy(B, A, sizeof(B));
    JacobiLoop(B, V, eps, maxIter, false);   // 4F0：含 A[2] 检查的枢轴序列
    // 0x180799A12 起的收尾
    const double d0 = B[0], d1 = B[4], d2 = B[8];
    val[0] = d0;
    double mx = (d0 > -99999999.0) ? d0 : -99999999.0;
    double mn = (d0 < 99999999.0) ? d0 : 99999999.0;
    val[1] = d1;
    int iMax = 0, iMin = 0;
    if (mx < d1) iMax = 1;
    if (mx < d1) mx = d1;
    if (d1 < mn) iMin = 1;
    if (d1 < mn) mn = d1;
    val[2] = d2;
    if (mx < d2) { iMax = 2; mx = d2; }
    if (d2 < mn) { iMin = 2; mn = d2; }
    double midv = mx;
    if (iMax != 0 && iMin != 0) midv = d0;
    if (iMax != 1 && iMin != 1) midv = d1;
    if (iMax != 2 && iMin != 2) midv = d2;
    val[0] = mx;
    val[2] = mn;
    val[1] = midv;
    FixSign(V, iMax, evMax);
    FixSign(V, iMin, evMin);
}

void EigMaxVector(const double* A, double* V, double* val, double eps, double* ev) {
    double B[9];
    std::memcpy(B, A, sizeof(B));
    JacobiLoop(B, V, eps, 100, false);   // 0x180798E70：cmp eax, 64h; jg → 上限 100 写死；枢轴序列同 4F0
    const double d0 = B[0], d1 = B[4], d2 = B[8];
    val[0] = d0;
    double mx = (d0 > -99999999.0) ? d0 : -99999999.0;
    val[1] = d1;
    int iMax = 0;
    if (mx < d1) { iMax = 1; mx = d1; }
    val[2] = d2;
    if (mx < d2) { iMax = 2; mx = d2; }
    val[0] = mx;
    FixSign(V, iMax, ev);
}

void Sort3Ascending(double* keys, int* idx, int lo, int hi) {
    for (;;) {
        if (lo >= hi) return;
        int i = lo, j = hi;
        const double pivot = keys[lo];
        const int idxLo = idx[lo];
        for (;;) {
            // 从右向左：keys[j] >= pivot 则 j−−
            if (keys[j] >= pivot) {
                --j;
                if (i < j) continue;
                break;
            }
            idx[i] = idx[j]; keys[i] = keys[j]; ++i;
            if (i >= j) break;
            // 从左向右：pivot > keys[i] 则 i++
            while (i < j && pivot > keys[i]) ++i;
            if (i >= j) break;
            idx[j] = idx[i]; keys[j] = keys[i]; --j;
            if (i < j) continue;
            break;
        }
        if (keys[i] != pivot) idx[i] = idxLo;
        keys[i] = pivot;
        Sort3Ascending(keys, idx, lo, i - 1);
        lo = i + 1;
    }
}

void EigSortedAscending(double* A, double* V, double* diagTmp, double eps) {
    JacobiLoop(A, V, eps, 10, true);   // 0x180799C60：cmp eax, 0Ah; jg → 上限 10 写死；枢轴序列无 A[2] 检查（0x180799D50）
    diagTmp[0] = A[0]; diagTmp[1] = A[4]; diagTmp[2] = A[8];
    int order[3] = {0, 1, 2};
    Sort3Ascending(diagTmp, order, 0, 2);
    double out[9];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) out[3 * j + i] = V[3 * j + order[i]];   // 列 i ＝ V 的列 order[i]
    for (int c = 0; c < 3; ++c) {
        const double s = 0.0 + out[c] + out[3 + c] + out[6 + c];
        if (0.0 > s) { out[c] = -out[c]; out[3 + c] = -out[3 + c]; out[6 + c] = -out[6 + c]; }
    }
    std::memcpy(V, out, sizeof(out));
}

}  // namespace recon
}  // namespace zfo
