// zfo_integrate_solver.cpp — 【261129 原版复刻引擎 ZFO】3×3 对称矩阵特征分解（标量版 0x1807AAA10）。
// ----------------------------------------------------------------------------
// 逐条依据反汇编（运算次序、单精度、分支无关的掩码选择都照机器码）：
//   · 旋转子函数 0x1807AA580（13 参：S, ap, bp, dp, cp, ep, fp, p, q, r, A11, A12, A13）
//       theta = 0.5·*bp;  diff = *ap − *cp
//       cond  = (theta² >= eps[0x1E3CE508])            （cmovae：NaN → 假）
//       theta = cond ? theta : 0;  diff = cond ? diff : 1
//       s = diff² + theta²;  r0 = Q_rsqrt(s);  r = (1.5 − ((s·0.5)·r0)·r0)·r0      （只做一步牛顿）
//       st = r·theta;  cond2 = (big·theta² >= diff²);  ct = r·diff;  cond2 → st=sin(π/8), ct=cos(π/8)
//       D = ct²−st²;  T = ct·st+ct·st;  N = ct²+st²
//       *fp = N·*fp; *dp = N·*dp; *ep = N·*ep; *fp = N·*fp      ← *fp 乘了两次 N
//       (*dp,*ep) ← (D·*dp + T·*ep, D·*ep − T·*dp)
//       (*ap,*cp) ← (D²·*ap + T²·*cp, T²·*ap + D²·*cp)
//       k = D²−T²;  b2 = *bp+*bp;  *bp = *bp·k;  dt = D·T
//       *ap += dt·b2;  *bp −= dt·diff;  *cp −= dt·b2
//       T0 = x·st; T1 = y·st; T2 = z·st; tw = w·st;  (w,x,y,z) ← (w,x,y,z)·ct
//       *r += tw;  w −= *A13;  *p += *A12;  *q −= *A11
//   · 主函数：4 轮 × { (a,b,d,c,e,f | x,y,z | T0,T1,T2), (c,e,b,f,d,a | y,z,x | T1,T2,T0),
//                        (f,d,e,a,b,c | z,x,y | T2,T0,T1) }
//       归一化：s = ((x²+w²)+y²)+z²;  r = Q_rsqrt(s);  r = (1.5−(s·0.5)·r·r)·r;  k = r·0.5;
//               r = (k+r) − ((k·r)·r)·s;  (w,x,y,z) *= r
//       旋转矩阵 9 个元素、按 |a|,|c|,|f| 升序排三列（三次条件交换）、每列 (z+x)+y < 0 则取反。
// 浮点：全部单精度，禁止编译器重排/合并（MSVC 默认 /fp:precise；文件头加 pragma 保险）。
// ============================================================================
#if defined(_MSC_VER)
#pragma float_control(precise, on, push)
#pragma fp_contract(off)
#endif
#include "zfo/zfo_integrate_solver.h"

#include <cstring>
#include <limits>

#include "zfo/zfo_integrate_rsqrt_table.h"

namespace zfo {

namespace {

constexpr uint32_t kBitsBig = 0x40BA827Au;    // +0x260：(float)(√8 + 3) ＝ 3+2√2
constexpr uint32_t kBitsSin8 = 0x3EC3EF15u;   // +0x264：(float)(√(2−√2)·0.5) ＝ sin(π/8)
constexpr uint32_t kBitsCos8 = 0x3F6C835Eu;   // +0x268：(float)(√(√2+2)·0.5) ＝ cos(π/8)
constexpr uint32_t kBitsEps = 0x1E3CE508u;    // +0x274：θ² 的下限（≈3.2e−21）

inline float FromBits(uint32_t b) {
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

/// Quake 平方根倒数首猜【sar ecx,1; sub eax,ecx】：(float)(0x5F3759DF − (bits(s) >> 1))，算术右移
inline float QRsqrt(float s) {
    uint32_t bits;
    std::memcpy(&bits, &s, 4);
    const uint32_t half = (bits >> 1) | (bits & 0x80000000u);   // 算术右移：符号位复制
    return FromBits(0x5F3759DFu - half);
}

/// VRSQRTPS 的软件复刻（本机硬件表，见 zfo_integrate_rsqrt_table.h）
inline float HwRsqrt(float x) {
    uint32_t b;
    std::memcpy(&b, &x, 4);
    const uint32_t e = b >> 23;
    if (e == 255u) {
        if (b & 0x7FFFFFu) return FromBits(0x7FC00000u);             // NaN → NaN
        if (b & 0x80000000u) return FromBits(0xFFC00000u);            // −inf → NaN
        return 0.0f;                                                  // +inf → 0
    }
    if (b & 0x80000000u) return FromBits(0xFFC00000u);                // 负数 → NaN
    if (e == 0u) return std::numeric_limits<float>::infinity();      // 非规格数 → +inf（本机实测）
    const uint32_t m = (b >> 13) & 0x3FFu;
    const uint32_t ex = 127u + 63u - ((e + 1u) >> 1);
    return FromBits((ex << 23) | (e & 1u ? zfo_rsqrt::kRsqrtMant1[m] : zfo_rsqrt::kRsqrtMant0[m]));
}

/// 求解器对象的工作副本（偏移对应原版对象：a..f 在 +0x2B0..，四元数 +0x2A0..，临时 T0..T2 在 +0x28C..）
struct JacobiState {
    float w, x, y, z;   // +0x2A0 w, +0x2A4 x, +0x2A8 y, +0x2AC z
    float T0, T1, T2;   // +0x28C, +0x290, +0x294
    float a, b, c, d, e, f;   // +0x2B0 a=xx, +0x2B4 b=xy, +0x2B8 c=yy, +0x2BC d=xz, +0x2C0 e=yz, +0x2C4 f=zz
};

/// 一次旋转【0x1807AA580（标量）／0x1807ACDD0～（AVX，逐 lane 同构）】。2×2 块 [[ap,bp],[bp,cp]]；
/// dp、ep、fp＝块外元素 arp、arq、arr；(p,q,r)＝旋转轴对应的四元数分量；(A11,A12,A13)＝T0/T1/T2 的某种排列。
/// newton：标量版对 r 做一步牛顿；AVX 版直接用 vrsqrtps 的结果。
void Rotate(JacobiState& S, float* ap, float* bp, float* dp, float* cp, float* ep, float* fp, float* p, float* q, float* r,
            float* A11, float* A12, float* A13, bool newton) {
    const float kHalf = 0.5f;
    const float kBig = FromBits(kBitsBig);
    const float kSin8 = FromBits(kBitsSin8);
    const float kCos8 = FromBits(kBitsCos8);
    const float kEps = FromBits(kBitsEps);

    float theta = kHalf * *bp;
    float diff = *ap - *cp;
    const float theta2Raw = theta * theta;
    const bool cond = theta2Raw >= kEps;            // cmovae / vcmpgeps
    theta = cond ? theta : 0.0f;
    diff = cond ? diff : 1.0f;
    const float diff2 = diff * diff;
    const float theta2 = theta * theta;
    const float s = diff2 + theta2;
    float rr;
    if (newton) {
        rr = QRsqrt(s);
        rr = (1.5f - (s * kHalf) * rr * rr) * rr;      // 标量版：一步牛顿
    } else {
        rr = HwRsqrt(s);                               // AVX 版：vrsqrtps 直接用（0x1807ACDFB）
    }
    float st = rr * theta;
    const bool cond2 = kBig * theta2 >= diff2;      // cmovae
    float ct = rr * diff;
    st = cond2 ? kSin8 : st;
    ct = cond2 ? kCos8 : ct;
    const float ct2 = ct * ct;
    const float cts = ct * st;
    const float st2 = st * st;
    const float D = ct2 - st2;
    const float T = cts + cts;
    const float N = ct2 + st2;
    *fp = N * *fp;
    *dp = N * *dp;
    *ep = N * *ep;
    *fp = N * *fp;
    const float tD = T * *dp;
    const float tE = T * *ep;
    *dp = D * *dp;
    *ep = D * *ep;
    *dp = *dp + tE;
    *ep = *ep - tD;
    const float T2 = T * T;
    const float tC = T2 * *cp;
    const float tA = T2 * *ap;
    const float D2 = D * D;
    *ap = D2 * *ap;
    *cp = D2 * *cp;
    *ap = *ap + tC;
    *cp = tA + *cp;
    const float k = D2 - T2;
    const float b2 = *bp + *bp;
    *bp = *bp * k;
    const float dt = D * T;
    const float tB = dt * b2;
    const float tDiff = dt * diff;
    *ap = *ap + tB;
    *bp = *bp - tDiff;
    *cp = *cp - tB;
    // 四元数 q ← q ⊗ (ct, st·axis)
    S.T0 = S.x * st;
    S.T1 = S.y * st;
    S.T2 = S.z * st;
    const float tw = S.w * st;
    S.w = S.w * ct;
    S.x = S.x * ct;
    S.y = S.y * ct;
    S.z = S.z * ct;
    *r = *r + tw;
    S.w = S.w - *A13;
    *p = *p + *A12;
    *q = *q - *A11;
}

inline uint32_t BitsOf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

void SolveImpl(const float in6[6], Eigen3& out, bool newton) {
    JacobiState S;
    S.w = 1.0f;
    S.x = S.y = S.z = 0.0f;
    S.T0 = S.T1 = S.T2 = 0.0f;
    S.a = in6[0];
    S.b = in6[1];
    S.c = in6[3];
    S.d = in6[2];
    S.e = in6[4];
    S.f = in6[5];
    for (int sweep = 0; sweep < 4; ++sweep) {
        Rotate(S, &S.a, &S.b, &S.d, &S.c, &S.e, &S.f, &S.x, &S.y, &S.z, &S.T0, &S.T1, &S.T2, newton);
        Rotate(S, &S.c, &S.e, &S.b, &S.f, &S.d, &S.a, &S.y, &S.z, &S.x, &S.T1, &S.T2, &S.T0, newton);
        Rotate(S, &S.f, &S.d, &S.e, &S.a, &S.b, &S.c, &S.z, &S.x, &S.y, &S.T2, &S.T0, &S.T1, newton);
    }
    // 四元数归一化：s＝((x²+w²)+y²)+z²；标量版 r0＝Quake＋一步牛顿，AVX 版 r0＝vrsqrtps；
    // 两版都再做 r＝(k+r)−((k·r)·r)·s（k＝r·0.5）【0x1807AAC9E～0x1807AACED / 0x1807AD385～0x1807AD3A9】
    const float kHalf = 0.5f;
    const float s = ((S.x * S.x + S.w * S.w) + S.y * S.y) + S.z * S.z;
    float rr = newton ? QRsqrt(s) : HwRsqrt(s);
    if (newton) rr = (1.5f - (s * kHalf) * rr * rr) * rr;
    const float k = rr * kHalf;
    rr = (k + rr) - ((k * rr) * rr) * s;
    const float w = S.w * rr, x = S.x * rr, y = S.y * rr, z = S.z * rr;
    // 旋转矩阵
    const float R00 = ((x * x + w * w) - y * y) - z * z;
    const float R11 = ((w * w - x * x) + y * y) - z * z;
    const float R22 = ((w * w - x * x) - y * y) + z * z;
    const float R01 = (x + x) * y - (z + z) * w;
    const float R02 = (z + z) * x + (y + y) * w;
    const float R10 = (x + x) * y + (z + z) * w;
    const float R12 = (y + y) * z - (x + x) * w;
    const float R20 = (z + z) * x - (y + y) * w;
    const float R21 = (y + y) * z + (x + x) * w;
    // 三列 col0=(R00,R10,R20) col1=(R01,R11,R21) col2=(R02,R12,R22)，配 λ＝(|a|,|c|,|f|)
    float col[3][3] = {{R00, R10, R20}, {R01, R11, R21}, {R02, R12, R22}};
    float lam[3] = {FromBits(BitsOf(S.a) & 0x7FFFFFFFu), FromBits(BitsOf(S.c) & 0x7FFFFFFFu),
                    FromBits(BitsOf(S.f) & 0x7FFFFFFFu)};
    if (lam[1] < lam[0]) {
        for (int i = 0; i < 3; ++i) { const float t = col[0][i]; col[0][i] = col[1][i]; col[1][i] = t; }
        const float t = lam[0]; lam[0] = lam[1]; lam[1] = t;
    }
    if (lam[2] < lam[0]) {
        for (int i = 0; i < 3; ++i) { const float t = col[0][i]; col[0][i] = col[2][i]; col[2][i] = t; }
        const float t = lam[0]; lam[0] = lam[2]; lam[2] = t;
    }
    if (lam[2] < lam[1]) {
        for (int i = 0; i < 3; ++i) { const float t = col[1][i]; col[1][i] = col[2][i]; col[2][i] = t; }
        const float t = lam[1]; lam[1] = lam[2]; lam[2] = t;
    }
    // 每列按分量和定符号：((R10 + R00) + R20) < 0 → 取反【0x1807AAFA7～0x1807AAFB3】
    for (int c = 0; c < 3; ++c) {
        const float sm = (col[c][1] + col[c][0]) + col[c][2];
        const float fac = (sm < 0.0f) ? -1.0f : 1.0f;
        col[c][1] = col[c][1] * fac;
        col[c][0] = col[c][0] * fac;
        col[c][2] = col[c][2] * fac;
    }
    for (int c = 0; c < 3; ++c) {
        out.lambda[c] = lam[c];
        for (int i = 0; i < 3; ++i) out.vec[c][i] = col[c][i];
    }
}

}  // namespace

void SolveSym3Scalar(const float in6[6], Eigen3& out) { SolveImpl(in6, out, true); }
void SolveSym3Avx(const float in6[6], Eigen3& out) { SolveImpl(in6, out, false); }

}  // namespace zfo

#if defined(_MSC_VER)
#pragma float_control(pop)
#endif
