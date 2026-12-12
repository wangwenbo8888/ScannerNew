#pragma once
// ============================================================================
// zfo_stages.h — 【261129 原版复刻引擎 ZFO】每帧灌入的处理器阶段：前处理、关键帧门、阶段 1～3
// ----------------------------------------------------------------------------
// 对应原版 1.6.0 的函数（证据：docs/plans/orig-port/05-stages-and-weights.md，反编译伪码＋
// 反汇编；对账：tests/test_zfo_parity.cpp 用原版库的参考转储逐位比较）：
//   前处理   0x1807AE250      wparam
//   关键帧门 0x1807F6D63..    位移²/转角门
//   阶段 1   0x18079BEE0      点和法线就地变换到世界系；写 bufZ、bufR2
//   阶段 2   0x18079D020 ＋ 0x18079C800   邻居、切向、分值、标量（按线程分片，见下）
//   阶段 3   0x18079D600      切向三点平滑后写回
// 线程分片（原版 CreateContext 的线程数 n）：per = N / n；线程 t 处理 [t·per, t·per + chunk)，
// chunk = per（t < n−1）或 per + N % n（t = n−1）。阶段 1/2/3 的逐点结果与分片无关，只有
// 阶段 2 的归约（每线程 partial 和，再按线程号顺序 float 相加）依赖分片——这里用同样的
// 分片算出每线程的 partial，再按序归约，保证与原版逐位相同。
// 全部函数按原版的单精度运算次序书写（对账口径 A：逐位相同）。
// ============================================================================
#include <cstdint>
#include <vector>

#include "zfo/zfo_types.h"

namespace zfo {

/// 线程分片：返回每个线程的 {begin, chunk}（共 threads 个）。
struct Range {
    int begin = 0;
    int chunk = 0;
};
std::vector<Range> Partition(int n, int threads);

/// 前处理【译：0x1807AE250】。对 k∈[0,n−1)：两点 status 第 0 字节都非零且 sqrtf(|p[k+1]−p[k]|²) < 10 的
/// 距离求和 sum（float，按 k 递增）。sum > 0 时
/// w = max(0.2f, min(1.0f, wIn / max(0.6666667f, min(2.5f, sum·0.0015f − 3.5f))))，否则保持 wPrev。
/// 点列是变换前（传感器系）的。
float PreprocessWparam(const Pnf* pts, int n, float wIn, float wPrev);

/// 关键帧门【译：0x1807F6D63–0x1807F6E14】。d² = ((t2−t2')² + (t6−t6')²) + (t10−t10')²（double，平移列）
/// 转 float 后 > grid / (float)divisor；或 (float)(acos((m1·m1' + m0·m0') + m2·m2')·180/π) > angleDeg。
/// 两项都不满足 → 本帧不跑四阶段（返回 false）。
bool KeyframeGate(const Pose& cur, const Pose& prev, float grid, int divisor, float angleDeg);

/// 阶段 1【译：0x18079BEE0，配准标志＝0 的路径】。就地：p = R·p + t，n = R·n（double 乘加后转 float）。
/// bufZ[i]＝变换前的 p.z；bufR2[i]＝((f·x/z)²+(f·y/z)²)·4/(w²+h²)（double 算，转 float）。
void Stage1Transform(Pnf* pts, int n, const Pose& pose, float f, float camW, float camH, float* bufZ, float* bufR2);

/// 阶段 2 一个分片【译：0x18079D020 ＋ 0x18079C800，有标志版 O[5]＝1】。输入已是世界系点。
///   chunk ≤ 2：不写任何输出，partial 为 0/0。
///   首点：st[0]、st[1] 且 |p1−p0|² < thr2 → 有效，score＝−10000·d²，切向 unit(p1−p0)
///   末点：st[N−1]、st[N−2] 且 |p[N−2]−p[N−1]|² < thr2 → 有效，score＝−10000·d²，切向 unit(p末−p前)
///         （原版多线程时此点走内部点分支并越界读 pts[N]，转储实测结果与末点分支相同）
///   内部：st[i]＝0 → 无效；st[i−1]＝0 → 看 st[i+1]（有效且 dNext² < thr2 → 只有后邻）；
///         两侧有效：dPrev² < thr2 且 dNext² < thr2 → 内部点（score 0，dist＝dNext²）；
///                   只有前邻 / 只有后邻 → 线端点（score＝−10000·近侧距离²，远侧用点自身顶替）；
///                   两侧都 ≥ thr2 → 无效
///   无效：切向 (−∞,0,0)，score −10000
/// tangent / score 是本分片的输出（长度 3·chunk / chunk）；返回本分片的 partial {Σdist, 有效点数}。
struct Stage2Result {
    float sumDsq = 0.0f;
    int valid = 0;
};
Stage2Result Stage2Neighbours(const Pnf* pts /*分片起点*/, int begin, int chunk, int n /*总点数*/, float thr2,
                              float* tangent /*3·chunk*/, float* score /*chunk*/);

/// 阶段 2 归约【译：0x1807F2AD0 ＋ 0x1807F6120】：mean＝按线程号顺序累加 partial 后 ÷ 总有效点数；
/// 返回自适应半径²＝(O[0x1C]·mean)·O[0x1C]。outMean 可为空。
float Stage2Reduce(const std::vector<Stage2Result>& partials, float o1c, float* outMean);

/// 阶段 3 一个分片【译：0x18079D600，有标志版】。T 是整帧的阶段 2 切向（12 字节/点）、S 是整帧分值。
/// 默认原样拷出；idx∈[1,N−2] 且三点切向 x 都 ≠ −∞ 且 S[idx] > −1e−9f 时
/// out = unit((T[k]+T[k−1])+T[k+1])（分量求和次序按原版）。
void Stage3Smooth(const float* T, const float* S, int begin, int chunk, int n, float* out /*3·chunk*/);

}  // namespace zfo
