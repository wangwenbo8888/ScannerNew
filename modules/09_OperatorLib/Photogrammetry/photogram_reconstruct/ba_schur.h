// ba_schur.h —— 光束法平差的线性求解：法方程分块＋消去物点（Schur 补）
//
// 背景（261206，人工批准「换」）：runBba／constrainedBba 原走「稀疏 AᵀA＋Eigen SparseLU」，
// 约 4200 个未知量的稠密大网每次 LM 迭代约 2.2s，其中 93.6% 是稀疏 LU 的数值分解——
// 占稠密重建总耗时的 91%。光束法平差的未知量分两类：相机（每台 6 个，彼此耦合）与物点
//（每点 3 个；物点之间只经由相机耦合，法方程里是互不相干的 3×3 小块）。先把物点消去，
// 只对相机块做稠密求解：
//     [Ncc Ncp] [dx_c]   [gc]            S  = Ncc − Σ_j B_j D_j⁻¹ B_jᵀ      （只含相机块）
//     [Npc Npp] [dx_p] = [gp]            S·dx_c = gc − Σ_j B_j D_j⁻¹ g_j
//                                      dx_p(j) = D_j⁻¹ (g_j − B_jᵀ dx_c)
// 与整体 LU 是同一个线性方程组的解。标尺约束行会把两个物点耦合起来——这类物点由调用方
// 并入稠密块（各占一个 6 宽块的前 3 列）后再进来。
//
// 口径与被替换的实现逐项对应：行权下限、孤儿冻结、LM 阻尼（对角 ×(1+λ)）均相同；
// 解在舍入误差内与 LU 解一致（合成问题约 1e-13，见 tests/test_ba_schur.cpp）。
// 注意：两条数值路径的末位舍入不同，迭代轨迹（粗差剔除集合等离散判断）可能不同；
// 精度由 G2/G3/G4 数字门裁决（同目录既有口径，见说明与交接.md「稠密重建耗时剖析」）。
#pragma once
#include <vector>

namespace pg {

/// 一个标量方程行：Σ_k vals[k]·x[cols[k]] ≈ rhs，权重 w（法方程里乘 w）
struct BaLinearRow {
    const int* cols;
    const double* vals;
    int n;
    double rhs;
    double w;
};

struct BaSchurStats {
    int nFrozen = 0;       // 冻结的未知量个数（对角近零：单位刚度、梯度清零 → 增量为 0）
    double normDx = 0.0;   // |dx|
};

/// 未知量布局：稠密部分＝nBlocks6 个 6 宽的块，第 b 块占列 [6b, 6b+6)；
/// 物点 j 的第 k 个坐标＝列 6·nBlocks6 + 3·j + k（j ∈ [0, nPoints)）。
/// 约束：同一行不得同时出现两个不同物点的列（需要耦合的物点请并入稠密块）。
/// 求解 (N + λ·diag N)·dx = c，其中 N = Σ w·a·aᵀ，c = Σ w·a·rhs，w = max(row.w, wFloor)。
/// 孤儿冻结口径同既有实现：对角 < max(diagMax×1e-12, 1e-12) 的未知量视为冻结。
/// 返回 false：行违反布局约定，或稠密块求解失败／解非有限。
bool solveBaSchur(int nBlocks6, int nPoints, const std::vector<BaLinearRow>& rows,
                  double wFloor, double lam, std::vector<double>& delta,
                  BaSchurStats* stats = nullptr);

}  // namespace pg
