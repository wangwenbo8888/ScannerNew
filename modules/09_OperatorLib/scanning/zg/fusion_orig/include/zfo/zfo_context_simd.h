#pragma once
// ============================================================================
// zfo_context_simd.h — 【261129 原版复刻引擎 ZFO】阶段 4 上下文用到的两条「非 IEEE」运算的软件复刻
// ----------------------------------------------------------------------------
// 原版本机走模式 2（AVX，8 路）。它的四级流水里有两种运算不是 IEEE 精确的，逐位对账必须照抄：
//   · VRSQRTPS（近似平方根倒数，12 位精度）—— A 级 dir、B 级 n1/n2、D 级 B 向量三处归一化；
//   · 向量 exp 0x1807E8840（1024 项查表＋线性余项）—— D 级权重 w′ 里的 exp(−2·dist²/r²)。
// 这里都用纯标量 C++ 复刻（不需要 /arch:AVX，任何 x86/任何编译器都逐位相同），表在 zfo_context_tables.cpp。
// 单元测试可以直接调这两个函数核对（tests/test_zfo_context.cpp）。
// ============================================================================
#include <cstdint>

namespace zfo {
namespace ctx_detail {

/// VRSQRTPS 表：[指数奇偶][尾数高 10 位] → 结果尾数高 12 位（结果尾数域 = 表值 << 11）
extern const uint16_t kRsqrtT[2][1024];
/// 向量 exp 的 1024 项表：2^(i/1024) 的尾数域（无指数位）
extern const uint32_t kExpT[1024];

/// VRSQRTPS 的软件复刻（参考机 Intel Core i7-9850H 的实测量值；特殊输入本机复核）。
/// 规则：y = rsqrt(x)，x 的指数 e、尾数 m（23 位）。
///   NaN   ：→ 安静 NaN（符号、载荷保留，置安静位；实测 7F800001→7FC00001）
///   e==0  ：x 为 ±0 或非规格化（当作 0）→ ±∞，符号同输入（实测 80000000→FF800000）
///   符号位为 1 的其余情况（负有限数、−∞）→ 实数不定值 NaN 0xFFC00000
///   e==255 且为正：+∞ → +0
///   否则  ：idx = m >> 13（尾数高 10 位）；表 kRsqrtT[e & 1][idx] 给出结果尾数高 12 位（<< 11）；
///          偶指数表的结果指数域为 127、奇指数表为 126；再按 shift = −(e − 127) >> 1（算术右移）平移指数。
/// （流水里 len2 ≥ 0，负数分支只为指令语义完整；符号位只在 ±0/±∞/NaN 的特殊值上有意义。）
float RsqrtApprox(float x);

/// 原版模式 2 的归一化后处理（0x1807CB940 / 0x1807CBBC0 / 0x1807CC5F0 三处同构）：
///   y = VRSQRTPS(len2)；h = y·0.5；y′ = (h + y) − (((h·y)·y)·len2)；返回 y′（乘回向量由调用方做）
float RsqrtRefined(float len2);

/// 原版向量 exp（0x1807E8840）的标量复刻，逐位同模式 2 的 D 级权重：
///   |x| > 88 → x 夹到 [−88, 88]；n = rne(x·C1)；r = x − n·C2；
///   exp(x) = (r + 1.0) × float(kExpT[n & 1023] | (((n + 0x1FC00) >> 10) << 23))
/// （C1 = 0x44B8AA3B，C2 = 0x3A317218，表 kExpT 见 zfo_context_tables.cpp）
float VectorExp(float x);

}  // namespace ctx_detail
}  // namespace zfo
