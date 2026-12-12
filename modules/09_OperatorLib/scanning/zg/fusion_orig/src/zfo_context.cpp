// zfo_context.cpp — 【261129 原版复刻引擎 ZFO】阶段 4 上下文：角点 → A→B→C→D 四级 → 40 字节观测记录。
// ----------------------------------------------------------------------------
// 依据：docs/plans/orig-port/02a-integration-dataflow.md §1.2/§2.7/§3/§4（四级公式、U3/U5/U7）、
//       05-stages-and-weights.md §2.8（流水与各道门）、本机原版反编译/反汇编（模式 2，AVX 8 路）。
// 对账：Temp\opencode\pf_audit\zfo_check_ctx\zfo_check.bat context（逐位）；单元测试 tests/test_zfo_context.cpp。
//
// ──────────────────────────────────────────────────────────────────────────────
// 一、流水的搬运语义（本任务实测更正「原版的批/队列只是搬运」这一前提）
// ──────────────────────────────────────────────────────────────────────────────
// 铺开主循环 0x1807CDF10（S05-20～28）维护两样东西：点记录槽 ctx+0x20+k·0x40（8 个，64 字节）与角点缓冲
// ctx+0x230+k·0x18（8 个，24 字节），角点 k 与点槽 k 配对：
//   · 每段线段开始：c＝ctx[0x2F4]（待冲刷角点数）；ctx[0x224]＝c；点槽 c..7 ← 本段记录；c＝0 时 ctx[0x224]＝8；
//     然后 vt[3]（0x1807CB3F0：把 8 个点槽转置成 SoA 工作区 ctx+0x1A60..）。
//   · 每个角点：若角点数 ≥ 8（即上一轮冲刷后有 8 个被推迟的角点）→ 先冲刷，**该角点不写入即丢弃**（0x1807CE592）；
//     否则写入角点缓冲；写满 8 个 → vt[4] 冲刷；冲刷后若 ctx[0x224]＜8 → 点槽 0..c224−1 回填本段记录，ctx[0x224]＝8，vt[3]。
//   · 全部线段处理完：只要四个计数（角点/A→B/B→C/C→D）有非零就调 vt[5]「全部冲刷」（0x1807CD4E0）。
// 冲刷 0x1807CC8A0：每级「输入队列条数 ≥ 容量 8」才处理一批，各级的队列、溢出队列容量都是 8（构造 0x1807CB230）：
//   A 级：角点缓冲 8 条 × 点槽 8 条 → 门 A；后置 0x1807C37B0：过门者入 A→B 队列（ctx+0x300+n·0x5C，92 字节：
//        c、p0、p1、dir、v1、v2、w、ix、iy、iz、pen）；**队列满则角点进角点溢出队列（ctx+0xDF0）**；末尾把溢出角点
//        搬回角点缓冲区首、ctx[0x2F4]＝溢出数——于是这些角点在下一次冲刷时用**当时**的点槽重新配对（若此时已是
//        下一段的记录，就与错误的线段配对：R2/S6 参考里「多一条/少一条/权重串段」全出自这里）。
//   B 级：A→B 队列前 8 条（前置 0x1807C1E00 转置）→ n1/n2/dist、门 B；后置 0x1807C45E0：过门者入 B→C 队列
//        （ctx+0x5F0+n·0x78，120 字节＝A→B 记录＋n1、n2、dist），满则进 B 溢出队列（ctx+0xEC0），末尾搬回 A→B 队首；
//        处理过的 8 条出队（ctx[0x5E4]＝溢出数）。
//   C 级：B→C 队列前 8 条（前置 0x1807C2470）→ o1/o2/o3、门 C；后置 0x1807C57A0：过门者入 C→D 队列
//        （ctx+0x9C0+n·0x84，132 字节＝B→C 记录＋o1、o2、o3），溢出同理（ctx+0x11B0），搬回 B→C 队首。
//   D 级：C→D 队列 8 条（前置 0x1807C2D60）→ 直接写 8 条输出记录，ctx[0xDE4]＝0。
// 全部冲刷 0x1807CD4E0 与之同构但条件改为「0＜count」，每级处理前 min(count,8) 条（门屏蔽其余道），D 级只写 count 条。
// ContextPipeline 按上述语义逐步复刻（逐位对账必须用它）；ContextCorner 是一对的四级直算。
//
// ──────────────────────────────────────────────────────────────────────────────
// 二、四级的精确算式（逐条照抄模式 2 的向量代码；各道互不影响）
// ──────────────────────────────────────────────────────────────────────────────
// ── A 级【前置 0x1807CB810＋0x1807CB940；v1/v2 在冲刷 0x1807CC8A0 内联；门 0x1807CBA90；后置 0x1807C37B0】
//   a = p0 − c；b = c − p1
//   d = ( b_y·a_z − a_y·b_z ,  a_x·b_z − b_x·a_z ,  b_x·a_y − a_x·b_y )
//   len2 = d_y² + d_x² + d_z²；y = VRSQRTPS(len2)；h = y·0.5；y′ = (h + y) − (((h·y)·y)·len2)；dir = d·y′
//   dot1 = (t0.x·dir.x + dir.y·t0.y) + dir.z·t0.z；v1 = t0 − dot1·dir
//   dot2 = (dir.y·t1.y + t1.x·dir.x) + dir.z·t1.z；v2 = t1 − dot2·dir
//   门 A：((p0−c)·v1)·((p1−c)·v2) ≤ 0 才通过（两个点积都是 (x + y) + z 次序；NaN → 不通过）
// ── B 级【n1/n2 各一次 0x1807CBBC0；dist 0x1807CBD50；门在冲刷内】
//   n1：用 (p0, c, dir, v1)；n2：用 (p1, c, dir, v2)——两次调用的末三个向量分别是 ctx+0x1D80/1DA0/1DC0（v1）
//       与 ctx+0x1DE0/1E00/1E20（v2）（反汇编 0x1807CC8A0 调用处；02a 写成「同一向量 dir×v1」是伪码误读）
//   w(v, dir) = ( v.y·dir.z − v.z·dir.y ,  v.z·dir.x − v.x·dir.z ,  dir.y·v.x − v.y·dir.x )
//   s_i = ((c.x−p_i.x)·w.x + (c.y−p_i.y)·w.y) + (c.z−p_i.z)·w.z；sgn_i = s_i < 0 ? −1 : +1；u_i = sgn_i·w
//   len2 = u_i.y² + u_i.x² + u_i.z²；n_i = (y′·u_i.x, y′·u_i.y, y′·u_i.z)，y′ 同 A 级
//   e1 = p0 − c；e2 = p1 − c
//   cv = e1 × e2 = ( e1.y·e2.z − e1.z·e2.y ,  e1.z·e2.x − e1.x·e2.z ,  e1.x·e2.y − e1.y·e2.x )
//       （代码写法：e2.z·e1.y − e1.z·e2.y ， e1.z·e2.x − e2.z·e1.x ， e2.y·e1.x − e1.y·e2.x）
//   wv = (n1 × e2) + (e1 × n2)
//       （代码写法：e2.z·n1.y − e2.y·n1.z ， e2.x·n1.z − e2.z·n1.x ， e2.y·n1.x − e2.x·n1.y ；再加
//                 e1.y·n2.z − e1.z·n2.y ， e1.z·n2.x − e1.x·n2.z ， e1.x·n2.y − e1.y·n2.x；逐分量浮点加）
//   mv = n1 × n2 = ( n1.y·n2.z − n1.z·n2.y ,  n1.z·n2.x − n1.x·n2.z ,  n1.x·n2.y − n1.y·n2.x )
//   即解 (e1 + t·n1) × (e2 + t·n2) = mv·t² + wv·t + cv = 0（n1、n2 都指向 c）。对 k ∈ {x, y, z}（big = 1e8；eps 恒 0）：
//     condA = |mv_k| ≤ 0；condB = |wv_k| > 0；cond = !condA ∧ condB
//     lin  = condA ∧ condB ? (−1·cv_k) / wv_k : big
//     disc = wv_k·wv_k − (4·mv_k)·cv_k；disc′ = disc ≥ 0 ? disc : big；sq = √disc′；inv = 1 / mv_k
//     r1 = ((sq − wv_k)·0.5)·inv；r2 = ((−1·wv_k − sq)·0.5)·inv；r1′ = cond ? r1 : big；r2′ 同
//     running：x 分量直接取 lin；y、z 分量 running = |running| < |lin| ? running : lin；
//              每个分量再比两次：running = |running| < |r1′| ? running : r1′，然后同 r2′（严格小于，平手取后者）
//   dist = running；门 B：|dist| < R 才通过（R＝上下文半径，见三）
// ── C 级【前置 0x1807C2470；计算 0x1807CC3C0；门在冲刷内；后置 0x1807C57A0】
//   P1 = dist·n1 + p0；P2 = dist·n2 + p1；dd = c − P1；D = P2 − P1
//   o_k′ = dd_k / D_k；|dd|² = dd.y² + dd.x² + dd.z²；|D|² = D.y² + D.x² + D.z²
//   o_k = (|D|² ≥ |dd|²) ? ((|D_k| > 0) ? o_k′ : 0) : big
//   门 C：|o_x| ≤ 1 ∧ |o_y| ≤ 1 ∧ |o_z| ≤ 1
// ── D 级【前置 0x1807C2D60；计算 0x1807CC5F0】（C→D 记录：+0x60 dist、+0x64 o1、+0x68 o2、+0x6C o3、+0x70 w）
//   w′ = VectorExp((dist·dist·(−2)) / (R·R)) · w                       ← dist 只进权重（02a U7）
//   P  = ( (p1.x−p0.x)·o1 + p0.x ,  (p1.y−p0.y)·o2 + p0.y ,  (p1.z−p0.z)·o3 + p0.z )
//   A  = P − c                                                           → 记录 +0x00
//   Bv = ( (v2.x−v1.x)·o1 + v1.x ,  (v2.y−v1.y)·o2 + v1.y ,  (v2.z−v1.z)·o3 + v1.z )
//   len2 = Bv.y² + Bv.x² + Bv.z²；B = (y′·Bv.x, y′·Bv.y, y′·Bv.z)，y′ 同 A 级   → 记录 +0x0C
//   记录：{ A(12), B(12), key = enc(ix)<<40 | enc(iy)<<20 | enc(iz)（0x180798C80，enc(v) = v<0 ? |v| | 0x80000 : v）,
//           w′（+0x20）, flag（+0x24，取 C→D +0x80 = pen 的低字节；EXE 路径 pen 恒 0 → 0） }
//
// ──────────────────────────────────────────────────────────────────────────────
// 三、本任务补齐/更正的要点（02a §4 的 U3/U5/U7 ＋ 对 05 号笔记的三处更正）
// ──────────────────────────────────────────────────────────────────────────────
//   U3：D 级 B 向量（以及插值点 P）三分量的插值参数＝C 级的 o1/o2/o3（按轴），不是 dist；dist 只用于权重。
//       证据：0x1807C2D60 把 C→D 的 +0x60/+0x64/+0x68/+0x6C 转置到 ctx+0x24A0/24C0/24E0/2500，0x1807CC5F0 用
//       0x24A0 算权重、0x24C0/24E0/2500 分别乘 x/y/z；C→D 记录布局见 0x1807C57A0（o1,o2,o3 在 +0x64..+0x6C）。
//   U5：模式 2 与模式 0 的差别只在三处归一化（VRSQRTPS＋一次修正，替代 0x5F3759DF＋牛顿＋修正）与权重的 exp
//       （向量查表 exp 0x1807E8840 替代 expf）；其余 vsqrtps/vdivps/vcmpps 都是 IEEE 精确或布尔，与标量同。
//       两处归一化后处理同构：h = y·0.5；y′ = (h + y) − (((h·y)·y)·len2)。
//   U7：w′ = w·VectorExp(−2·dist²/R²)：dist 是 B 级逐分量求根、按绝对值取最小得到的连续量；
//       w′ 的离散档来自 dist 在格点几何下的取值。
//   更正① 上下文半径 R：setParam（模式 2 为 0x1807C1DC0，模式 0 为 0x1807BEB60）的浮点参数按 MSVC x64 约定走
//       xmm1（第 2 个参数的位置），而 0x1807EA930 调用前 xmm1 = 格子·系数（参数对象 +0x04）、xmm0 = 窗口半径 =
//       格子·系数·wparam（+0x08）。所以上下文里的 R = 格子·系数（S4：0.75），门 B 与权重都用它；角点窗口
//       （0x1807CDF10 读 +0x08）才用 wparam 缩放。05 §1.6/§2.6 的「vt[2](xmm0 = P[0x08])」是误读。
//       S4 第 1 帧实测：dist = 0.5 的角点权重因子 = exp(−2·0.25/0.75²) = 0.411112，dist = √0.5 的角点 =
//       exp(−2·0.5/0.75²) = 0.169013，与参考逐位吻合。
//   更正② n2 用 v2（见 B 级）。
//   更正③（属 zfo_splat，此处只记录）：铺开权重的下限是 max(**1e−6**, expf(…))——0x1807CE2B2 处
//       `vmovss xmm1,[0x1809C5950]`(=0x358637BD=1e−6f) `vmaxss xmm0,xmm1,xmm0`；05 §2.7 写成 1e−12 是错的。
//       线端点线段（m=−625）的 w 因此是 1e−6，其记录 w′＝1e−6·VectorExp(…)（参考 S4：1.69e−7 / 4.11e−7）。
//   模式 2 的 exp 对象（ctx+0x2D00）按 CRT 特性位选实现：AVX2 机走 0x1807E89E0→0x1807E8840（8 路一次算完）；
//   无 AVX2 的 AVX 机走 0x1807E8A30（两次 4 路，且把前 4 道的结果复制到后 4 道——原版自身的瑕疵）。
//   参考机（i7-9850H）leaf7.ebx = 0x029C67AF（AVX2 置位）→ 前者，本文件按前者复刻。
// ============================================================================
#include "zfo/zfo_context.h"

#include <cmath>
#include <cstring>

#include "zfo/zfo_context_simd.h"

namespace zfo {
namespace ctx_detail {

namespace {
inline uint32_t Bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
inline float FromBits(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
}  // namespace

float RsqrtApprox(float x) {
    const uint32_t b = Bits(x);
    const uint32_t e = (b >> 23) & 0xFFu;
    const uint32_t m = b & 0x7FFFFFu;
    if (e == 0xFFu && m != 0u) return FromBits(b | 0x00400000u);    // NaN → 安静 NaN（符号、载荷保留；实测 7F800001→7FC00001）
    if (e == 0u) return FromBits(0x7F800000u | (b & 0x80000000u));  // ±0、非规格化（当作 0）→ ±∞，符号同输入（实测 80000000→FF800000）
    if (b & 0x80000000u) return FromBits(0xFFC00000u);              // 负有限数、−∞ → 实数不定值 NaN（流水里不会出现：len2 ≥ 0）
    if (e == 0xFFu) return FromBits(0x00000000u);                   // +∞ → +0
    const uint32_t t = kRsqrtT[e & 1u][m >> 13];
    const uint32_t base = (e & 1u) ? 0x3F000000u : 0x3F800000u;   // 偶指数表的结果在 [1,2)，奇指数表在 [0.5,1)
    const int32_t shift = -((int32_t)e - 127) >> 1;           // 算术右移：向下取整
    return FromBits((base | (t << 11)) + (uint32_t(shift) << 23));
}

float RsqrtRefined(float len2) {
    const float y = RsqrtApprox(len2);
    const float h = y * 0.5f;
    const float corr = ((h * y) * y) * len2;
    return (h + y) - corr;
}

float VectorExp(float x) {
    // vpcmpgtd：按位模式做有符号整数比较，|x| > 88 才夹；vminps/vmaxps 任一为 NaN 取第二操作数 → NaN 变成 88
    if ((Bits(x) & 0x7FFFFFFFu) > Bits(88.0f)) {
        x = (x < 88.0f) ? x : 88.0f;      // min(x, 88)
        x = (x > -88.0f) ? x : -88.0f;    // max(·, −88)
    }
    const float fx = x * FromBits(0x44B8AA3Bu);              // C1 = 1024·log2(e)
    const float magic = fx + 12582912.0f;                      // 1.5·2^23：加法舍入＝就近取偶 ＝ vcvtps2dq
    const int32_t n = static_cast<int32_t>(magic - 12582912.0f);
    const uint32_t un = static_cast<uint32_t>(n);
    const uint32_t two = ((un + 0x1FC00u) >> 10) << 23;        // 2^(n>>10)，偏置 127·1024
    const float r = x - static_cast<float>(n) * FromBits(0x3A317218u);   // C2 = ln2/1024
    return (r + 1.0f) * FromBits(kExpT[un & 0x3FFu] | two);
}

}  // namespace ctx_detail

namespace {

/// 按绝对值取小：|cur| < |cand| 保留 cur，否则取 cand（vcmpps LT_OS＋vblendvps；平手、NaN 取 cand）
inline float MinAbs(float cur, float cand) { return (std::fabs(cur) < std::fabs(cand)) ? cur : cand; }

/// 0x180798C80：每轴 20 位，负数＝幅值 | 0x80000；x 高、y 中、z 低
inline uint64_t EncodeAxis(int32_t v) {
    const uint32_t mag = (v < 0) ? (static_cast<uint32_t>(-static_cast<int64_t>(v)) | 0x80000u) : static_cast<uint32_t>(v);
    return static_cast<uint64_t>(mag & 0xFFFFFu);
}

/// 归一化：len2 → y′（VRSQRTPS＋修正，0x1807CB940 / 0x1807CBBC0 / 0x1807CC5F0 三处同构）
inline float NormalizeInv(float len2) { return ctx_detail::RsqrtRefined(len2); }

// ---------------------------------------------------------------------------------------------
// 四级，每级一个函数（流水线与逐对直算共用同一套表达式）
// ---------------------------------------------------------------------------------------------

/// A 级输出＝A→B 队列记录里有用的部分（dir、v1、v2；c、p0、p1、t0、t1、w 由线段/角点记录自带）
struct AOut {
    float dir[3];
    float v1[3];
    float v2[3];
    float gateA;     // ((p0−c)·v1)·((p1−c)·v2)
};

/// B 级输出＝B→C 队列记录新增的部分
struct BOut {
    float n1[3];
    float n2[3];
    float dist;
};

/// C 级输出＝C→D 队列记录新增的部分
struct COut {
    float o[3];
};

/// A 级：0x1807CB940（dir）＋0x1807CC8A0 内联（v1/v2）＋门 0x1807CBA90。返回门 A 是否通过。
bool LevelA(const SegmentRecord& s, const CornerRecord& c, AOut& a) {
    const float a0 = s.p0[0] - c.xyz[0], a1 = s.p0[1] - c.xyz[1], a2 = s.p0[2] - c.xyz[2];   // a = p0 − c（＝e1）
    const float b0 = c.xyz[0] - s.p1[0], b1 = c.xyz[1] - s.p1[1], b2 = c.xyz[2] - s.p1[2];   // b = c − p1
    const float d0 = b1 * a2 - a1 * b2;
    const float d1 = a0 * b2 - b0 * a2;
    const float d2 = b0 * a1 - a0 * b1;
    const float invDir = NormalizeInv(d1 * d1 + d0 * d0 + d2 * d2);
    const float dir[3] = {d0 * invDir, d1 * invDir, d2 * invDir};
    const float dot1 = (s.t0[0] * dir[0] + dir[1] * s.t0[1]) + dir[2] * s.t0[2];
    const float v1[3] = {s.t0[0] - dot1 * dir[0], s.t0[1] - dir[1] * dot1, s.t0[2] - dir[2] * dot1};
    const float dot2 = (dir[1] * s.t1[1] + s.t1[0] * dir[0]) + dir[2] * s.t1[2];
    const float v2[3] = {s.t1[0] - dot2 * dir[0], s.t1[1] - dir[1] * dot2, s.t1[2] - dir[2] * dot2};
    const float e0 = s.p1[0] - c.xyz[0], e1 = s.p1[1] - c.xyz[1], e2 = s.p1[2] - c.xyz[2];   // e2 = p1 − c
    const float gateA = ((a0 * v1[0] + a1 * v1[1]) + a2 * v1[2]) * ((e0 * v2[0] + e1 * v2[1]) + e2 * v2[2]);
    for (int k = 0; k < 3; ++k) { a.dir[k] = dir[k]; a.v1[k] = v1[k]; a.v2[k] = v2[k]; }
    a.gateA = gateA;
    return gateA <= 0.0f;                                   // vcmpps LE_OS：NaN 不通过
}

/// 0x1807CBBC0：w = (v×dir 的变体)，按 (c−p) 所在侧定向后归一化（n1 传 v1，n2 传 v2）
void OrientedNormal(const float v[3], const float dir[3], const float p[3], const float c[3], float n[3]) {
    const float wx = v[1] * dir[2] - v[2] * dir[1];
    const float wy = v[2] * dir[0] - v[0] * dir[2];
    const float wz = dir[1] * v[0] - v[1] * dir[0];
    const float s = ((c[0] - p[0]) * wx + (c[1] - p[1]) * wy) + (c[2] - p[2]) * wz;
    const float sgn = (s < 0.0f) ? -1.0f : 1.0f;     // vcmpps LT_OS：s < 0（NaN → +1）
    const float ux = sgn * wx, uy = sgn * wy, uz = sgn * wz;
    const float y = NormalizeInv(uy * uy + ux * ux + uz * uz);
    n[0] = y * ux;
    n[1] = y * uy;
    n[2] = y * uz;
}

/// B 级：两次 0x1807CBBC0 ＋ 0x1807CBD50（dist）＋ 门 |dist| < R。返回门 B 是否通过。
bool LevelB(const SegmentRecord& s, const CornerRecord& c, const AOut& a, const SplatParams& P, BOut& b) {
    constexpr float kBig = 1e8f;     // ctx+0x2CA0（构造 0x1807CB230 写 0x4CBEBC20）
    OrientedNormal(a.v1, a.dir, s.p0, c.xyz, b.n1);
    OrientedNormal(a.v2, a.dir, s.p1, c.xyz, b.n2);         // n2 用 v2
    const float e1[3] = {s.p0[0] - c.xyz[0], s.p0[1] - c.xyz[1], s.p0[2] - c.xyz[2]};   // e1 = p0 − c
    const float e2[3] = {s.p1[0] - c.xyz[0], s.p1[1] - c.xyz[1], s.p1[2] - c.xyz[2]};   // e2 = p1 − c
    const float cv[3] = {e2[2] * e1[1] - e1[2] * e2[1],  e1[2] * e2[0] - e2[2] * e1[0],  e2[1] * e1[0] - e1[1] * e2[0]};
    const float wv[3] = {(e2[2] * b.n1[1] - e2[1] * b.n1[2]) + (e1[1] * b.n2[2] - e1[2] * b.n2[1]),
                         (e2[0] * b.n1[2] - e2[2] * b.n1[0]) + (e1[2] * b.n2[0] - e1[0] * b.n2[2]),
                         (e2[1] * b.n1[0] - e2[0] * b.n1[1]) + (e1[0] * b.n2[1] - e1[1] * b.n2[0])};
    const float mv[3] = {b.n2[2] * b.n1[1] - b.n2[1] * b.n1[2],  b.n1[2] * b.n2[0] - b.n2[2] * b.n1[0],
                         b.n2[1] * b.n1[0] - b.n1[1] * b.n2[0]};                          // n1 × n2
    float dist = 0.0f;
    for (int k = 0; k < 3; ++k) {
        const bool condA = !(std::fabs(mv[k]) > 0.0f);       // vcmpps LE_OS 对 0：|mv| ≤ 0（NaN → 假）
        const bool condB = std::fabs(wv[k]) > 0.0f;          // vcmpps GT_OS 对 0：|wv| > 0（NaN → 假）
        const bool cond = !condA && condB;
        const float lin = (condA && condB) ? (-1.0f * cv[k]) / wv[k] : kBig;
        const float disc = wv[k] * wv[k] - (4.0f * mv[k]) * cv[k];
        const float disc2 = (disc >= 0.0f) ? disc : kBig;    // vcmpps GE_OS（NaN → big）
        const float sq = std::sqrt(disc2);
        const float invm = 1.0f / mv[k];
        const float r1 = (sq - wv[k]) * 0.5f * invm;
        const float r2 = ((-1.0f * wv[k]) - sq) * 0.5f * invm;
        const float r1s = cond ? r1 : kBig;
        const float r2s = cond ? r2 : kBig;
        dist = (k == 0) ? lin : MinAbs(dist, lin);
        dist = MinAbs(dist, r1s);
        dist = MinAbs(dist, r2s);
    }
    b.dist = dist;
    return std::fabs(dist) < P.gridCoef;                     // 门 B：vcmpps LT_OS（NaN → 不通过）；R＝格子·系数
}

/// C 级：0x1807CC3C0 ＋ 门 |o_k| ≤ 1。返回门 C 是否通过。
bool LevelC(const SegmentRecord& s, const CornerRecord& c, const BOut& b, COut& o) {
    constexpr float kBig = 1e8f;
    float P1[3], P2[3], dd[3], D[3];
    for (int k = 0; k < 3; ++k) {
        P1[k] = b.dist * b.n1[k] + s.p0[k];
        P2[k] = b.dist * b.n2[k] + s.p1[k];
        dd[k] = c.xyz[k] - P1[k];
        D[k] = P2[k] - P1[k];
    }
    const float dd2 = dd[1] * dd[1] + dd[0] * dd[0] + dd[2] * dd[2];
    const float D2 = D[1] * D[1] + D[0] * D[0] + D[2] * D[2];
    const bool inner = D2 >= dd2;                            // vcmpps GE_OS（NaN → big）
    for (int k = 0; k < 3; ++k) {
        const float ratio = dd[k] / D[k];
        o.o[k] = inner ? ((std::fabs(D[k]) > 0.0f) ? ratio : 0.0f) : kBig;
    }
    for (int k = 0; k < 3; ++k)
        if (!(std::fabs(o.o[k]) <= 1.0f)) return false;      // 门 C：vcmpps LE_OS 对 1
    return true;
}

/// D 级：0x1807CC5F0 → 一条 40 字节记录
void LevelD(const SegmentRecord& s, const CornerRecord& c, const AOut& a, const BOut& b, const COut& o, const SplatParams& P, Obs& out,
            float* expFactor) {
    const float R = P.gridCoef;                              // 上下文半径 R：setParam 的实参＝格子·系数（见文件头）
    const float rr = R * R;                                  // ctx+0x19E0 的平方（0x1807CC5F0 开头）
    const float dsq = b.dist * b.dist;
    const float expF = ctx_detail::VectorExp((dsq * -2.0f) / rr);
    const float w = expF * s.w;
    const float Pp[3] = {(s.p1[0] - s.p0[0]) * o.o[0] + s.p0[0], (s.p1[1] - s.p0[1]) * o.o[1] + s.p0[1],
                         (s.p1[2] - s.p0[2]) * o.o[2] + s.p0[2]};
    const float Bv[3] = {(a.v2[0] - a.v1[0]) * o.o[0] + a.v1[0], (a.v2[1] - a.v1[1]) * o.o[1] + a.v1[1],
                         (a.v2[2] - a.v1[2]) * o.o[2] + a.v1[2]};
    const float invB = NormalizeInv(Bv[1] * Bv[1] + Bv[0] * Bv[0] + Bv[2] * Bv[2]);
    for (int k = 0; k < 3; ++k) {
        out.a[k] = Pp[k] - c.xyz[k];
        out.b[k] = invB * Bv[k];
    }
    out.voxel = (EncodeAxis(c.ix) << 40) | (EncodeAxis(c.iy) << 20) | EncodeAxis(c.iz);
    out.w = w;
    out.flag = 0;                                             // 模式 2：C→D +0x80（pen 的低字节），恒 0
    out.pad[0] = out.pad[1] = out.pad[2] = 0;
    if (expFactor) *expFactor = expF;
}

}  // namespace

bool ContextCornerTraced(const SegmentRecord& s, const CornerRecord& c, const SplatParams& P, Obs& out, ContextTrace* tr) {
    ContextTrace dummy;
    ContextTrace& t = tr ? *tr : dummy;
    t.stage = ContextTrace::kDroppedAtA;
    AOut a;
    const bool passA = LevelA(s, c, a);
    for (int k = 0; k < 3; ++k) { t.dir[k] = a.dir[k]; t.v1[k] = a.v1[k]; t.v2[k] = a.v2[k]; }
    t.gateA = a.gateA;
    if (!passA) return false;

    BOut b;
    const bool passB = LevelB(s, c, a, P, b);
    for (int k = 0; k < 3; ++k) { t.n1[k] = b.n1[k]; t.n2[k] = b.n2[k]; }
    t.dist = b.dist;
    if (!passB) { t.stage = ContextTrace::kDroppedAtB; return false; }

    COut o;
    const bool passC = LevelC(s, c, b, o);
    for (int k = 0; k < 3; ++k) t.o[k] = o.o[k];
    if (!passC) { t.stage = ContextTrace::kDroppedAtC; return false; }

    float expF = 0.0f;
    LevelD(s, c, a, b, o, P, out, &expF);
    t.expFactor = expF;
    t.stage = ContextTrace::kPassedAll;
    return true;
}

bool ContextCorner(const SegmentRecord& s, const CornerRecord& c, const SplatParams& P, Obs& out) {
    return ContextCornerTraced(s, c, P, out, nullptr);
}

// ---------------------------------------------------------------------------------------------
// ContextPipeline：原版每线程的四级流水（见文件头「一」）
// ---------------------------------------------------------------------------------------------

/// A→B 队列记录（原版 92 字节里有用的部分）
struct ContextPipeline::Impl {
    SplatParams P;
    struct AB { SegmentRecord s; CornerRecord c; AOut a; };
    struct BC { SegmentRecord s; CornerRecord c; AOut a; BOut b; };
    struct CD { SegmentRecord s; CornerRecord c; AOut a; BOut b; COut o; };
    SegmentRecord slot[8];                 // 点记录槽 ctx+0x20+k·0x40（vt[3] 转置成 SoA 只是布局，不改值）
    CornerRecord cb[8];                    // 角点缓冲 ctx+0x230+k·0x18
    int ncb = 0;                           // ctx[0x2F4]
    int c224 = 8;                          // ctx[0x224]
    std::vector<AB> ab;                    // A→B 队列 ctx+0x300（≤ 8 条）
    std::vector<BC> bc;                    // B→C 队列 ctx+0x5F0（≤ 8 条）
    std::vector<CD> cd;                    // C→D 队列 ctx+0x9C0（≤ 8 条）
    std::vector<CornerRecord> cornerOvf;   // 角点溢出队列 ctx+0xDF0（一次冲刷最多 8 条）
    std::vector<AB> bOvf;                  // B 溢出队列 ctx+0xEC0（A→B 记录）
    std::vector<BC> cOvf;                  // C 溢出队列 ctx+0x11B0（B→C 记录）
    std::vector<Obs> out;
    size_t deferred = 0;                  // 诊断：进过角点溢出队列的角点次数

    explicit Impl(const SplatParams& params) : P(params) {}

    /// 一次冲刷：all＝false 为 vt[4]（每级 ≥ 8 条才处理一批 8 条）；all＝true 为 vt[5]（每级处理前 min(count,8) 条）
    void Flush(bool all) {
        constexpr int kCap = 8;
        // ---- A 级 ----
        const int na = all ? (ncb < kCap ? ncb : kCap) : (ncb >= kCap ? kCap : 0);
        if (na > 0) {
            cornerOvf.clear();                               // ctx[0xEB4] = 0
            for (int k = 0; k < na; ++k) {
                AB rec;
                rec.s = slot[k];
                rec.c = cb[k];
                if (!LevelA(slot[k], cb[k], rec.a)) continue;
                if (static_cast<int>(ab.size()) < kCap) ab.push_back(rec);
                else { cornerOvf.push_back(cb[k]); ++deferred; }   // 队列满 → 角点进溢出队列（容量 8，一次最多 8 条，不会丢）
            }
            if (cornerOvf.empty()) ncb = 0;
            else { for (size_t i = 0; i < cornerOvf.size(); ++i) cb[i] = cornerOvf[i]; ncb = static_cast<int>(cornerOvf.size()); }
        }
        // ---- B 级 ----
        const int nb = all ? (static_cast<int>(ab.size()) < kCap ? static_cast<int>(ab.size()) : kCap)
                           : (static_cast<int>(ab.size()) >= kCap ? kCap : 0);
        if (nb > 0) {
            bOvf.clear();                                    // ctx[0x11A4] = 0
            for (int k = 0; k < nb; ++k) {
                BC rec;
                rec.s = ab[size_t(k)].s; rec.c = ab[size_t(k)].c; rec.a = ab[size_t(k)].a;
                if (!LevelB(rec.s, rec.c, rec.a, P, rec.b)) continue;
                if (static_cast<int>(bc.size()) < kCap) bc.push_back(rec);
                else bOvf.push_back(ab[size_t(k)]);
            }
            ab.erase(ab.begin(), ab.begin() + nb);           // 处理过的出队（ctx[0x5E4] = 0）
            ab.insert(ab.begin(), bOvf.begin(), bOvf.end()); // 溢出记录搬回队首（ctx[0x5E4] = 溢出数）
        }
        // ---- C 级 ----
        const int nc = all ? (static_cast<int>(bc.size()) < kCap ? static_cast<int>(bc.size()) : kCap)
                           : (static_cast<int>(bc.size()) >= kCap ? kCap : 0);
        if (nc > 0) {
            cOvf.clear();                                    // ctx[0x1574] = 0
            for (int k = 0; k < nc; ++k) {
                CD rec;
                rec.s = bc[size_t(k)].s; rec.c = bc[size_t(k)].c; rec.a = bc[size_t(k)].a; rec.b = bc[size_t(k)].b;
                if (!LevelC(rec.s, rec.c, rec.b, rec.o)) continue;
                if (static_cast<int>(cd.size()) < kCap) cd.push_back(rec);
                else cOvf.push_back(bc[size_t(k)]);
            }
            bc.erase(bc.begin(), bc.begin() + nc);
            bc.insert(bc.begin(), cOvf.begin(), cOvf.end());
        }
        // ---- D 级 ----
        const int nd = all ? (static_cast<int>(cd.size()) < kCap ? static_cast<int>(cd.size()) : kCap)
                           : (static_cast<int>(cd.size()) >= kCap ? kCap : 0);
        for (int k = 0; k < nd; ++k) {
            Obs ob;
            std::memset(&ob, 0, sizeof ob);
            LevelD(cd[size_t(k)].s, cd[size_t(k)].c, cd[size_t(k)].a, cd[size_t(k)].b, cd[size_t(k)].o, P, ob, nullptr);
            out.push_back(ob);
        }
        cd.erase(cd.begin(), cd.begin() + nd);               // ctx[0xDE4] = 0
    }
};

ContextPipeline::ContextPipeline(const SplatParams& P) : impl_(new Impl(P)) {}
ContextPipeline::~ContextPipeline() = default;

void ContextPipeline::AddSegment(const SegmentRecord& s, const std::vector<CornerRecord>& corners) {
    Impl& p = *impl_;
    const int c = p.ncb;
    p.c224 = c;
    for (int k = c; k < 8; ++k) p.slot[k] = s;              // 点槽 c..7 ← 本段记录
    if (c == 0) p.c224 = 8;                                   // （vt[3] 只是转置，不改值）
    const auto backfill = [&p, &s]() {
        if (p.c224 >= 8) return;
        for (int k = 0; k < p.c224; ++k) p.slot[k] = s;
        p.c224 = 8;
    };
    for (const CornerRecord& cr : corners) {
        if (p.ncb >= 8) {                                     // 0x1807CE592：count ≥ cap → 先冲刷，该角点不写入即丢弃
            p.Flush(false);
            backfill();
            continue;
        }
        p.cb[p.ncb++] = cr;
        if (p.ncb < 8) continue;
        p.Flush(false);
        backfill();
    }
}

void ContextPipeline::Finish() {
    Impl& p = *impl_;
    while (p.ncb || !p.ab.empty() || !p.bc.empty() || !p.cd.empty()) p.Flush(true);
}

const std::vector<Obs>& ContextPipeline::records() const { return impl_->out; }

size_t ContextPipeline::deferredCorners() const { return impl_->deferred; }

}  // namespace zfo
