#pragma once
// ============================================================================
// zfo_reconstruct.h — 【261129 原版复刻引擎 ZFO】构网：原版 Reconstruct 的 26 步
// ----------------------------------------------------------------------------
// 依据：docs/plans/orig-port/04-reconstruct.md（26 步摘要表、阶段 0～15 的算法、MC 表登记与汇总、MC），
// 03-hash-and-density.md §3（显卡密度筛选的 5 个内核——复刻显卡路径，不走处理器回退）。
// 输入：体素条目存储（条目＋输出记录）。输出：网格（顶点、法线、三角形）。
// 对账口径（设计 §5.1 类别 C）：原版网格顶点编号顺序取决于遍历顺序，不比编号；用同一次运行
// 的条目快照喂复刻件，比较顶点/三角形数与最近邻偏差，落在原版自身的多遍波动范围内。
// ============================================================================
#include <cstdint>
#include <string>
#include <vector>

#include "zfo/zfo_store.h"

namespace zfo {

/// 【261201 R2 只增】构网可调常数（R1-B §3.1、R2_spec §1）。默认值＝原版写死的常数 → **全默认时结果与改动前逐位相同**
/// （现有对账与回归测试照旧）。调参时只重跑构网（Reconstruct，约 28 s），不重跑重放。
struct ReconstructTuning {
    // 既有常数（默认＝现在写死的值）
    double s2Gauss = 69059.234847754051;   // 阶段 2 法线重估的高斯宽度（stages.cpp kGauss，0x40F0DC33C1EFB7F3）
    int    s10RadiusCells = 1;             // 阶段 10 邻域半径（格）；g≥0.39 时原版取 1（g<0.39 的分档保持原版）
    float  s10ScoreOwn = 0.8f;             // 阶段 10：自身法线与邻域法线点积 ≥ 此值用自身法线
    float  pca0PlanarMid = 1.0f;           // 阶段 0 planar 判据（stages.cpp:265；迹恒 1 → 1.0 时恒假）
    // 【新增】阶段 16：位置邻域平均（0＝关）
    int    avgRadiusCells = 0;             // 1＝3×3×3，2＝5×5×5
    int    avgMinNeighbors = 6;            // 邻居不足则保留原值（保形）
    float  avgNormalGate = 0.966f;         // n_i·n_j > 门（cos15°）
    float  avgMaxDeltaMm = 0.2f;           // 台阶门：|d_j − d_i| < 此值才参与
    float  avgKernelSigmaMm = 0.0f;        // 0＝均匀权重；否则 w_j＝exp(−(|p_j−p_i|/σ)²)
    // 【新增】MC 之后、法线之前：顶点保形平滑（0＝关）
    int    smoothIters = 0;
    float  smoothLambda = 0.5f;
    float  smoothMu = -0.53f;
    bool   smoothAlongNormal = true;       // 位移只沿顶点法线
};

struct ReconstructParams {
    float grid = 0.5f;         // Impl+0x00
    float r2 = 0.1875f;        // Impl+0x1C＝0.75·g²
    uint8_t opt2 = 0;          // Options[2]：非零才跑「过滤」步（EXE 收工路径可 0 可 2）
    float filterStrength = 100.0f;    // Options+0xD0（SetFramesFilterStrength）
    float filterProportion = 100.0f;  // Options+0xD4
    float filterRms = 0.005f;         // Options+0xD8
    int threads = 12;          // 调度线程数（阶段作业分片；逐点结果与分片无关）
    float optCC = 0.5f;        // Options+0xCC（SaveVoxelData 头里的那个；用途见 04 号笔记）
    bool regularize = true;    // Reconstruct 第 3 参 flag：真时做梯度投影（EXE 收工路径传 true）
    ReconstructTuning tuning;  // 【261201 R2 只增】可调常数（默认＝原版）
};

struct MeshOut {
    std::vector<float> v;      // 3·nv
    std::vector<float> nrm;    // 3·nv
    std::vector<uint32_t> tri; // 3·nt
};

/// 诊断统计（对账工具用；产线不读）
struct ReconstructStats {
    int nEntries = 0, nRec = 0;
    int validAfterStage0 = 0;      // 预处理 a 之后有效记录数
    int validAfterPre = 0;         // 步 1～6 之后
    int nPoints = 0;               // 密度筛选点表大小
    int validAfterStage9 = 0, validAfterStage10 = 0, validAfterStage11 = 0, validAfterStage15 = 0;
    int mcKeys = 0, mcMembers = 0; // MC 表键数、登记数
    int cubes = 0, cubesSingle = 0, cubesOneGroup = 0, cubesTwoGroupsSimple = 0, cubesTwoGroups = 0, cubesMulti = 0, cubesTwoSurf = 0, cubesAlt = 0;
    int cubesFlagSet = 0;          // 主记录 flag≠0 的立方数（步 22 只处理这些）
    int mcPassCubes = 0, trisRaw = 0;
    int thrBins = 0, thrSegs = 0;
    float thrC = 0.0f;
    int regAttempts = 0, regLookupFail = 0, regValProdFail = 0, regMoved = 0, regBrP = 0, regBrPn = 0, regBrInterp = 0;
    int badLinks = 0;               // 输入里越界的第二层链接数（已在副本里置 −1）
};

/// 原版 Reconstruct 的主流程【译：0x1808262D0】：预处理 a/b →（过滤）→ 阶段 0～15 各步 → 点表与密度筛选 →
/// MC 表登记 → 取立方 → 生成网格 → 重排 → 法线 → 导出。store 是构网前的条目存储（最后一帧灌入之后的状态）。
/// 成功返回 true；out 为原样坐标（不镜像 z）。
bool Reconstruct(const VoxelStore& store, const ReconstructParams& P, MeshOut& out, std::string* err = nullptr);
/// 同上，另输出诊断统计
bool ReconstructEx(const VoxelStore& store, const ReconstructParams& P, MeshOut& out, std::string* err, ReconstructStats* stats);

}  // namespace zfo
