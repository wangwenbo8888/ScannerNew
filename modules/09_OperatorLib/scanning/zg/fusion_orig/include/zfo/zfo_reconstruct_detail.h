#pragma once
// ============================================================================
// zfo_reconstruct_detail.h — 【261130 原版复刻引擎 ZFO】构网内部接口（只在 zfo_reconstruct*.cpp 之间使用）
// ----------------------------------------------------------------------------
// 把原版 Reconstruct（0x1808262D0）的各步拆成几个翻译单元：
//   zfo_reconstruct_eig.cpp      三个 Jacobi 特征分解（0x1807994F0 / 0x180798E70 / 0x180799C60）＋三分排序（0x180798CF0）
//   zfo_reconstruct_stages.cpp   阶段 0～15 的工作函数、邻域 gather、显卡密度筛选的处理器版
//   zfo_reconstruct_cubes.cpp    MC 表登记（0x1807F9B40/0x1807A2240）、每键汇总（0x180840B10 一族）、阈值表（0x18079BC50 一族）
//   zfo_reconstruct_mesh.cpp     MC（0x1807E3670/0x1807E4020/0x1807A2D00/0x18079E720）、梯度投影（0x18083B570/0x1807E4B50）、
//                                重排、法线、导出
//   zfo_reconstruct.cpp          主流程（26 步）
// 约定：浮点严格按原版的精度（float/double）与运算次序；注释里标原版地址。
// ============================================================================
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "zfo/zfo_reconstruct.h"
#include "zfo/zfo_store.h"

namespace zfo {
namespace recon {

struct F3 {
    float v[3] = {0.0f, 0.0f, 0.0f};
    float& operator[](int i) { return v[i]; }
    const float& operator[](int i) const { return v[i]; }
};

/// 原版点积次序：(a.y·b.y + a.x·b.x) + a.z·b.z
inline float Dot(const float* a, const float* b) { return (a[1] * b[1] + a[0] * b[0]) + a[2] * b[2]; }

/// 远离零取整：原版 (int)(sign(x)·0.5 + x)，sign(x)＝(0<x)−(x<0)
inline int RoundHalfAway(float x) { return static_cast<int>(static_cast<float>((x > 0.0f) - (x < 0.0f)) * 0.5f + x); }

/// 阶段 10 收尾（0x1807A1F98）：新旧法线点积超过 0.99999 且条目数超过 `[0x180A0DF90]`（文件镜像值 20）时置 0x40 位；
/// 两个比较都是严格大于（04 笔记写 count>15 是错的）
inline bool StableNormalBit(float dotNewOld, int cnt) { return 0.99999f < dotNewOld && 20 < cnt; }

// ---------------------------------------------------------------------------------------------
// 键编码（04 §5.1）：每轴 20 位符号-幅值，key = enc(kx)<<40 | enc(ky)<<20 | enc(kz)
// ---------------------------------------------------------------------------------------------
uint64_t MakeKey(int kx, int ky, int kz);
/// 0x18079E370 / 0x1807A2D00 的解码：先取 int64 绝对值，再逐轴解码（f ≤ 0x80000 → f，否则 −(f & 0x7FFFF)）
void DecodeKeyAbs(int64_t key, int out[3]);
/// fmix64（显卡密度筛选的键哈希；k＝0 → 0）
uint64_t Fmix64(uint64_t k);
/// 显卡密度筛选的点表键（每轴 20 位符号-幅值，x<<40 | y<<20 | z）
uint64_t DensityKey(int x, int y, int z);

// ---------------------------------------------------------------------------------------------
// Jacobi 特征分解（zfo_reconstruct_eig.cpp）。A＝9 个 double 的行主序满矩阵（对称），V＝9 个 double，列＝特征向量
// ---------------------------------------------------------------------------------------------
/// 0x1807994F0：val＝(最大, 中间, 最小)；evMax/evMin＝最大/最小特征值的特征向量；分量和 < 0 时整体变号
void EigMaxMidMin(const double* A, double* V, double* val, double eps, int maxIter, double* evMax, double* evMin);
/// 0x180798E70：val[0] 被改写为最大特征值；ev＝最大特征值的特征向量（符号规则同上）；迭代上限固定 100
void EigMaxVector(const double* A, double* V, double* val, double eps, double* ev);
/// 0x180799C60：A 被旋转破坏；V 的列按特征值升序重排并逐列定号；diagTmp 先写对角线再被就地升序排序
void EigSortedAscending(double* A, double* V, double* diagTmp, double eps);
/// 0x180798CF0：就地升序快排（keys 与 idx 同步）
void Sort3Ascending(double* keys, int* idx, int lo, int hi);

// ---------------------------------------------------------------------------------------------
// 构网工作区：条目/记录的副本、数组 1～6、体素索引
// ---------------------------------------------------------------------------------------------
struct Work {
    std::vector<Entry> ent;             // 一级条目（副本，构网各阶段就地修改）
    std::vector<Entry> l2;              // 第二层条目（副本）；Entry.next 是 l2_ 下标
    std::vector<Rec> rec;               // 输出记录（副本）
    float g = 0.5f;                     // Impl+0x00
    float tau2 = 0.1875f;               // params[0].hi＝0.75·g²（阶段 10 改写成 R、阶段 11 改写成 1）
    float optCC = 0.5f;                 // Options+0xCC
    float opt030 = -100.0f, opt034 = -734.0f;   // Options+0x30/+0x34（密度筛选不依赖；留作记录）
    // 数组 1～6（按记录下标）
    std::vector<float> a1, a2, a3, a4, a5;
    std::vector<F3> a6;
    // 体素索引：每条目 3 个 int32 坐标
    std::vector<int32_t> keyOf;
    std::vector<uint64_t> hk;           // 开放寻址：打包坐标（最高位＝占用）
    std::vector<int32_t> hv;            // → 条目下标
    uint64_t hmask = 0;
    int32_t exclEntry = -1;             // A 区间不含「最后一个有效体素」——这里取本存储里线性号最大的条目
    std::vector<int64_t> voxLin;        // 条目 → 本存储的线性号（块坐标字典序编号×512＋块内）
    ReconstructTuning T;                // 【261201 R2 只增】可调常数（ReconstructUpToMcTable 里 w.T = P.tuning；默认＝原版常数）
    ReconstructStats* stats = nullptr;  // 诊断统计（可空）
    /// 诊断钩子：RunStages 每个阶段之后调用（可空）；tag 为阶段名
    void (*onStage)(const Work&, const char*) = nullptr;

    int nRec() const { return static_cast<int>(rec.size()); }
    int nEnt() const { return static_cast<int>(ent.size()); }
    int nL2() const { return static_cast<int>(l2.size()); }
    void BuildIndex(const VoxelStore& store);
    /// 查体素条目（精确坐标）
    int32_t FindVoxel(int x, int y, int z) const;
    /// gather（0x1807A0870）里邻居坐标的算法：上下文拿到的是中心在块内的局部坐标 l＝c & 7，邻居 v＝l＋d，
    /// 再按 floor(v/8) 算块偏移。v＜0 且 v≡0 (mod 8) 时块偏移多减 1（原版的偏差），只可能在 R＝8（g＜0.049）时触发
    static int NbCoord(int c, int d) {
        const int v = (c & 7) + d;
        return (v < 0 && (v & 7) == 0) ? c + d - 8 : c + d;
    }
};

/// 阶段 10 的邻域半径（格）。【261201 R2】g≥0.39 取 w.T.s10RadiusCells（原版 1；至少 1）；g<0.39 的原版分档保持。
/// Stage10Entry 与 RunStages（params[0].hi 的改写）共用，保证同源
inline int Stage10Radius(const Work& w) {
    return (w.g < 0.39f) ? ((w.g < 0.19f) ? ((w.g < 0.09f) ? ((w.g < 0.049f) ? 8 : 5) : 3) : 2) : (w.T.s10RadiusCells < 1 ? 1 : w.T.s10RadiusCells);
}

// ---------------------------------------------------------------------------------------------
// 小函数（zfo_reconstruct_stages.cpp）
// ---------------------------------------------------------------------------------------------
/// 0x18079DA20：d＝n·m（n 按 m 定向），out＝round((pos − d·n)/scale)·scale；返回 d
float Snap(const Rec& r, const Entry& e, float scale, float* out);
/// 0x1807E020：pos＝in＋(n·m)·n；flags.bit0＝(n·u ≥ 0)，否则 n 取反
void Project(Rec& r, Entry& e, const float* in);
/// 0x18079E1A0：unit(V2/w)，除法与归一化在 double 里做
void UnitMeanNormal(const float* V2, float w, float* out);
/// 0x18079E2B0：|(b − a)·n|（float 点积，负则把 n 反向后再取）
double DistAlong(const float* a, const float* b, const float* n);

/// 预处理 a/b ＋ 阶段 0～15（不含过滤）：对应原版步 1～18
void RunStages(Work& w);
/// 【261201 R2 新增】阶段 16：位置邻域平均（RunStages 的阶段 15 之后、RegisterMcTable 之前；R2_spec §3、R1-B §2(i)）。
/// 对每个 cnt>1 ∧ valid 的记录（主条目与第二层各一次）：半径 T.avgRadiusCells 格的立方窗里 gather 邻居（门同阶段 2：cnt>1 ∧ valid，
/// 含自己与同体素的另一层），按 (dx,dy,dz) 固定次序；法线门 Dot(n_i,n_j) > avgNormalGate、台阶门 |d_j − d_i| < avgMaxDeltaMm
/// （d＝m·n，基点＝pos − d·n）；权重均匀或 exp(−(|p_j−p_i|/σ)²)；邻居数（含自己）≥ avgMinNeighbors 才改写
/// d̄＝Σw_j d_j / Σw_j（double），pos_i ← 基点_i ＋ d̄·n_i。两遍 Jacobi（先算全部 d̄ 再统一写回）→ 与线程数无关、逐位可复现。
/// T.avgRadiusCells ≤ 0 → 整步跳过（默认，逐位不变）
void Stage16AverageOffset(Work& w, const ReconstructTuning& T);
/// 显卡密度筛选（03 §3.2 五个内核的处理器版）：点表键＝floor(p·rcp(g))、fmix64、线性探查、最大下标胜出、27 邻域。
/// 写回数组 1（按记录下标）；ptsIdx/ptsPos/nid 为 0x1808262D0 组装的点表
void GpuDensityFilter(float g, const std::vector<int32_t>& ptsIdx, const std::vector<F3>& ptsPos, const std::vector<uint8_t>& nid,
                      std::vector<float>& arr1);

// ---------------------------------------------------------------------------------------------
// MC 表与取立方（zfo_reconstruct_cubes.cpp）
// ---------------------------------------------------------------------------------------------
struct CornerRec {
    uint8_t flag = 0;      // 1 ⇔ (V1/w)·unit(V2/w) ≥ 0
    float w = 0.0f;        // Σ权重
    F3 V1{{0, 0, 0}};      // Σ权重·d·n
    F3 V2{{0, 0, 0}};      // Σ权重·n
};
struct CubeRec {
    CornerRec main;
    bool hasAlt = false;   // 第二表面（0x180840B10 的 puStack_10 / 0x28 字节 CornerRec）
    CornerRec alt;
};
/// MC 表的值：条目引用（ent＝一级条目下标；l2 ≥ 0 表示第二层条目，此时 ent 是它所属体素的一级条目）
struct Mem {
    int32_t ent;
    int32_t l2;
};
using McTable = std::unordered_map<uint64_t, std::vector<Mem>>;
/// 0x1807F4720：d＝n·m（不翻转 n），out＝round((pos − d·n)·inv)·scale；返回 d
float SnapFoot(const Rec& r, const Entry& e, float scale, float inv, float* out);
/// 0x1807A2240：登记到 P ± (h,h,h) 的 8 个键（h＝g/2；第一个键的取整用 float 算，其余七个用 double 算，原版如此）
void Register8(float g, const float* P, Mem mem, McTable& mc);
/// 单条目／单组的简单权重（04 §5.2 式(5)）：wgt＝exp(−(d0/g)²c)·(1−(|P−snapped|/h)²)²，累加 V1＝Σwgt·d·n、V2＝Σwgt·n
void SimpleAccum(const Work& w, const std::vector<Mem>& members, const F3& P, float h, float invG, float c, CornerRec& out);
/// 简单路径的取值（0x180840B10 行 734～740）：nhat＝unit(V2/w)，1/w 的除法在 double 里做，flag＝(V1/w)·nhat ≥ 0
void SimpleFinalize(CornerRec& out);
/// 0x1807F9B40 → 0x1807F4720 → 0x1807A2240：A 区间每个有效条目（含第二层）登记到 P ± (h,h,h) 的 8 个键
void RegisterMcTable(const Work& w, McTable& mc);
/// 0x1807FD4E0 → 0x180840B10：每键汇总 → 结果表 Q（原版的「面朝外」修正会翻转记录法线，所以 Work 非常量）
void ExtractCubes(Work& w, const McTable& mc, std::unordered_map<uint64_t, CubeRec>& Q);
/// 步 22～25（zfo_reconstruct_mesh.cpp）：生成网格（flag＝真时梯度投影）→ 重排 → 【R2：smoothIters>0 时顶点保形平滑】→ 法线。
/// T＝可调常数（【261201 R2 只增】默认参数兼容旧调用；只用 T.smooth*）
void BuildMesh(const std::unordered_map<uint64_t, CubeRec>& Q, float g, bool regularize, MeshOut& out, ReconstructStats* stats,
               const ReconstructTuning& T = ReconstructTuning());
/// 【261201 R2 新增】顶点保形平滑（Taubin；R2_spec §4、R1-B §2(ii)）：邻接由三角形表建 CSR（邻居按顶点号升序、去重）；
/// 每轮两步 κ＝λ、μ：p ← p ＋ κ·(mean_q − p)；smoothAlongNormal 时位移只沿顶点法线（面积加权面法向累加，先算一次、迭代中不更新）。
/// Jacobi 双缓冲、double 累加 → 逐位可复现。就地改 v；T.smoothIters ≤ 0 → 不动（逐位不变）。tri 的下标必须落在顶点范围内
void TaubinSmoothMesh(const ReconstructTuning& T, std::vector<float>& v, const std::vector<uint32_t>& tri);
/// 0x1807A2D00：按键查角记录。门 n̄·n̄0 > −0.5；有第二表面且 (dot<dot' ∧ dot<0) ∨ dist'<dist 时取 alt，顶点键取 −key。
/// 返回 false＝键不存在或门不过
bool LookupCorner(int kx, int ky, int kz, float h, const float* n0, const float* S0, const std::unordered_map<uint64_t, CubeRec>& Q,
                  CornerRec& out, int64_t& outKey);
/// 0x18079E370：棱插值。t＝fA/(fA−fB)，f＝(V1/w)·unit(V2/w)；锚点键＝|V1/w| 小的一端（并列取 B）
void EdgeVertex(int64_t keyA, int64_t keyB, const CornerRec& A, const CornerRec& B, float h, float* pos, int64_t& outKey);
/// 梯度投影（0x1807E3670 内）每个顶点落点的四分支，按反汇编次序：|val|<1e-5 → P；否则 |valn|<1e-5 → Pn；
/// 否则 |val−valn|<1e-5 → P；否则沿主轴插值 t＝(0−val)/(valn−val)，out＝(Pn−P)·t＋P。br＝命中的分支号 0/1/2/3
void RegularizeBranch(const float P[3], const float Pn[3], float val, float valn, float out[3], int* br);
/// 顶点槽的混合：未写（三个分量都是 10000001）→ 直接写；否则 pos←(pos＋新)·0.5
void BlendVertex(float* pos, const float* p);
/// 三角形的退化过滤：三个顶点键两两不同，且三对顶点的 L1 距离都 ≥ 1e-6
bool TriangleNonDegenerate(const int64_t* vk, const float (*p)[3]);
/// 0x1807E31D0 的累加部分（【261201 R2】从步 24 抽出）：面法向 n＝e2×e1（float）按三角形序累加到顶点（面积加权）；N←nv×3 的 0 再累加
void AccumulateFaceNormals(const std::vector<float>& v, const std::vector<uint32_t>& tri, std::vector<float>& N);

// ---------------------------------------------------------------------------------------------
// 【261201 只增】对账用入口（04b §3 的 I1/A1 单元测试）：把 Reconstruct 拆到步 20，让测试能检查数组 1～6 与阈值表
// ----------------------------------------------------------------------------------------------
/// 步 0～20：按 ReconstructEx 的口径填好 Work（链接修正、BuildIndex、阶段 0～15 已跑）并登记 MC 表。
/// 返回 false 的条件与 Reconstruct 相同（g 非正）；空条目→true 且 w 保持空
bool ReconstructUpToMcTable(const VoxelStore& store, const ReconstructParams& P, Work& w, McTable& mc, std::string* err, ReconstructStats* stats = nullptr);
/// 阈值表（0x18079BC50/0x18079B030）每箱 {T, σ}（+0xA0）。04b I1：R2 帧 11 的 bins[141].first ≈ 0.1106（分段均值除以 1/cnt，不乘 c）
std::vector<std::pair<float, float>> ThrTableBins(const Work& w, const McTable& mc);

}  // namespace recon
}  // namespace zfo
