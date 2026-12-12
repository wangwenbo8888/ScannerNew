// zfo_reconstruct.cpp — 【261130 原版复刻引擎 ZFO】构网：原版 Reconstruct（PointFusion_vc140u.dll 1.6.0，0x1808262D0，10996 字节）的 26 步
// ----------------------------------------------------------------------------
// 依据：docs/plans/orig-port/04-reconstruct.md（§1.3 26 步摘要、§4 各步、§5 MC）、03-hash-and-density.md §3、
//       01-entry-store.md ②-16/②-17；1.6.0 反汇编与伪码（pf_audit\pseudo_all、zfo_re\04\pseudo_extra*）。与笔记不一致处以反汇编为准。
//
// 实现流程（原版步号 → 本实现；文件：stages＝zfo_reconstruct_stages.cpp，eig＝zfo_reconstruct_eig.cpp，
//           cubes＝zfo_reconstruct_cubes.cpp，mesh＝zfo_reconstruct_mesh.cpp）：
//   预处理 a   阶段 0（0x1807ECD50→0x1807EC7B0）     stages::RunStages 第 1 遍 runStage0 / PcaNormal
//   预处理 b   阶段 1（0x1807F0720→0x1807F00E0）     空：反汇编显示它只处理表 C 对偶条目（f8 ≥ 0），参考数据 f8 恒 −1
//   过滤       0x1807F8FB0（标记点帧配准）             不复刻：无标记点数据时原版立即返回（04 §4.0）；opt2 保留在参数里
//   步 1～6    阶段 0、(1)、2、3、(4 空)、5            RunStages：阶段 0 幂等再跑；阶段 2＝Snap→ReestimateNormal→Project；
//                                                    阶段 3＝Snap→MergeTwoLayer→Project；阶段 5＝Snap→Project（含第二层）
//   中间       数组 1～6、点表、显卡密度筛选（0x180835D50/0x180835950/0x1808356D0）
//              复刻显卡路径（03 §3.2 五个内核的处理器版，GpuDensityFilter），不走阶段 7/8 的处理器回退
//   步 9       阶段 9（0x1807EDDF0）                   RunStages::stage9
//   步 10      阶段 10（0x1807EE050）                  Stage10Entry：按 g 分档的邻域 PCA＋自身法线，分数→数组 5
//   步 11      阶段 11（0x1807EEB20→0x18079EDC0）      Stage11Entry：3×3×3 邻域法线协方差 PCA，数组 6/2/4
//   步 12、14  空步＋收敛检查                          不复刻（空步对数据无影响；最多多跑一次空步）
//   步 15、16  阶段 15 ×2（0x1807EC570）               RunStages::stage15 两遍
//   步 17、18  空步                                    不复刻
//   步 19      合并各线程映射（死代码）                 不复刻
//   步 20      MC 表登记（0x1807F9B40→0x1807A2240）    RegisterMcTable：P±(h,h,h) 的 8 个键
//   步 21      取立方（0x1807FD4E0→0x180840B10）       ExtractCubes：阈值表（0x18079BC50/0x18079B030）、单条目式(5)、
//            多条目 0x1807FAFB0/0x1807FC160/0x1807F9DD0、分组 0x1807F49E0、修正 0x1807F4D10、重分组 0x1807F5420
//   步 22      生成网格（0x1807E2C60→0x18083B420→0x1807E3670/0x1807E4020）BuildMesh/McPass/Lookup/EdgeVertex；flag＝真时梯度投影 0x1807E4A30→0x18083B570
//   步 23      重排（0x1807E2EB0）                     BuildMesh：顶点编号＝首次出现顺序（原版是哈希桶顺序，几何相同）
//   步 24      法线（0x1807E31D0）                     BuildMesh：e2×e1 面法向累加归一化
//   步 25      导出（0x1807E3520）                     MeshOut（v/nrm/tri；status 恒 1，调用方按 tagPointNormal3f 组装）
//   步 26      后台清理（0x1808242E0）                 不复刻（析构）
// 已知与原版不同（都不改变规则本身）：
//   · 「最后一个有效体素」（A 区间 [0, lastIdx) 不含它）取决于原版块号分配顺序（显卡哈希），这里取本存储里线性号最大的条目；
//   · 阶段 22 的顶点混合 pos←(pos+新)·0.5 在原版里依赖 OpenMP 调度顺序，这里按 MC 表遍历顺序；梯度投影覆盖后差异消失；
//   · 密度筛选的 rcp.approx/div.approx 用精确的 1/g、除法代替（g 为 2 的幂时 rcp 精确）。
#include <cmath>
#include <cstring>

#include "zfo/zfo_reconstruct_detail.h"

namespace zfo {

bool Reconstruct(const VoxelStore& store, const ReconstructParams& P, MeshOut& out, std::string* err) {
    return ReconstructEx(store, P, out, err, nullptr);
}

namespace recon {

// 步 0～20（【261201 只增】对账用入口；ReconstructEx 也走这里）
bool ReconstructUpToMcTable(const VoxelStore& store, const ReconstructParams& P, Work& w, McTable& mc, std::string* err, ReconstructStats* stats) {
    void (*hook)(const Work&, const char*) = w.onStage;   // 【261201 R2】保留调用方的诊断钩子（测试用它抓阶段 2 之后的记录）
    w = Work();
    w.onStage = hook;
    mc.clear();
    w.g = P.grid;
    w.tau2 = P.r2;
    w.optCC = P.optCC;
    w.T = P.tuning;                                      // 【261201 R2】可调常数（默认＝原版常数 → 逐位不变）
    w.stats = stats;
    if (stats) *stats = ReconstructStats();
    w.ent = store.entries();
    // VoxelStore 只提供非常量的 layer2() 访问器（它不修改存储；这里只为取副本）
    w.l2 = const_cast<VoxelStore&>(store).layer2();
    w.rec = store.recs();
    // 第二层链接必须落在 [−1, nL2)：越界的在副本里置 −1（坏快照不让构网越界），并计数
    for (Entry& e : w.ent) {
        if (e.next < -1 || e.next >= w.nL2()) {
            if (stats) ++stats->badLinks;
            e.next = -1;
        }
    }
    for (Entry& e : w.l2) {
        if (e.next < -1 || e.next >= w.nL2()) e.next = -1;
    }
    if (w.ent.empty()) return true;
    if (!std::isfinite(w.g) || w.g <= 0.0f) {
        if (err) *err = "Reconstruct: grid size must be positive";
        return false;
    }
    if (stats) { stats->nEntries = w.nEnt(); stats->nRec = w.nRec(); }
    w.BuildIndex(store);
    // 预处理 a/b ＋ 步 1～18（过滤不复刻）
    RunStages(w);
    // 步 20：MC 表登记（A 区间）
    RegisterMcTable(w, mc);
    return true;
}

}  // namespace recon

bool ReconstructEx(const VoxelStore& store, const ReconstructParams& P, MeshOut& out, std::string* err, ReconstructStats* stats) {
    recon::Work w;
    recon::McTable mc;
    if (!recon::ReconstructUpToMcTable(store, P, w, mc, err, stats)) return false;
    if (w.ent.empty()) {
        out = MeshOut();
        return true;
    }
    // 步 21：取立方
    std::unordered_map<uint64_t, recon::CubeRec> Q;
    recon::ExtractCubes(w, mc, Q);
    // 步 22～24（【261201 R2】把可调常数传给 BuildMesh：smoothIters>0 时在法线之前做顶点保形平滑）
    out = MeshOut();
    recon::BuildMesh(Q, w.g, P.regularize, out, stats, P.tuning);
    return true;
}

}  // namespace zfo
