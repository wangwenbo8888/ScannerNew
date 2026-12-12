#pragma once
// ============================================================================
// vfg_math.h — K0/K1/K5/M3 数值纪律法典
// ============================================================================
// CPU 金标准 vf_impl.cpp ↔ CUDA 表达式逐行对照（票据值派生链全 double；
// 左结合；禁 FMA——本 TU 编于 -fmad=false 且表达式显式 __d*_rn 双保险；
// 除法禁乘逆；除 sqrt 外禁任何超越函数——出现即 bug）：
//
//   CPU（vf_impl.cpp，截至 261123）         | 本头函数
//   ---------------------------------------|--------------------------
//   :367-371 world=float(R·p) 逐分量        | vfgRotRow
//   :63-66  w=world_f+t；u=w−t              | vfgWorldPlusT/vfgWorldMinusT
//   :67-69  ul=sqrt；ul<1e-12 跳点；u/=ul   | vfgRayNorm/vfgDivRay（跳点归调用方）
//   :71-73  c=(int)floor(w/grid)            | vfgFloorCell
//   :77     (d2i*grid)*grid > tau*tau 跳    | vfgSphereReject
//   :79-81  v=((c+d)+0.5)*grid              | vfgVoxelCenter
//   :82     r=v−w                           | vfgDelta
//   :83     along=(rx*ux+ry*uy)+rz*uz       | vfgAlong
//   :84-85  lat2=((rr)+rz²)−along²；>latWin2| vfgLat2/vfgLateralReject
//   :89     clamp(along/tau,−1,1)           | vfgClampSdf（三目链）
//
// 【M1 Task 10 追加】K5 float 域递推（CPU vf_impl.cpp:98-106 逐字符镜像；
// 与上表 double 链不同源——本段全 float 域，CPU 侧 e->tsdf/e->weight 均
// float，MSVC /fp:precise SSE2 不收缩＝与 __f*_rn 逐位同）：
//   :100    e->tsdf=sdf; e->weight=1.0f     | 新格直写（内核内联，无须函数）
//   :104    e->weight+=1.0f                 | vfgVoteWeightNext
//   :105    e->tsdf=(tsdf*(w−1.0f)+sdf)/w   | vfgVoteRecurseTsdf（w＝已自增）
//
// 【M3 Task 17 追加】MC 发射数学（CPU vf_core.cpp MarchingCubes 镜像；iso=0
// 口径；见文件尾部 M3 段——每函数旁注 CPU 行号）：
//   :268-270 插值 t（|b−a|≤1e-12→0.5；clamp） | vfgMcInterpT/vfgMcClampT
//   :271-273 顶点分量 float(c0+t·(c1−c0))     | vfgMcVertexComp
//   :279-282 D-MC1' 棱键（端点键有序混合）     | vfgMcEdgeKey
//   :320-322 dir＝oo/no−io/ni                 | vfgMcDir（累加序在核内）
//   :342-350 pairwise L1（raw pos）           | vfgMcL1
//   :357-371 绕向位 (u×w)·dir<0               | vfgMcWoundBit（raw pos 幂等口径）
//
// 【M3 Task 18 追加】M3 归并数学（世界化＋法向段——float 域链；见文件尾部
// M3 段；行号截至 261123）：
//   impl:395  world＝pos×g（float×float）        | vfgMcWorldComp
//   core:385-393 面法向 float 叉积（key 空间）   | vfgMcFaceNormal
//   core:401-403 法向长 sqrt((xx+yy)+zz)         | vfgMcNormalLen
//   core:400-412 归一（<1e-20f→(0,0,1)）         | vfgMcNormalFinalize
//
// host 预计算（FrameParams 派生一次，kernel 实参传值）：
//   r=(int)ceil(tau/grid)+1（:70/:120）、tau2=tau*tau（:77 右侧）、
//   latWin2=(1.5*grid)*(1.5*grid)（:85）——CPU 同款 double 表达式。
//   ⚠ grid² 禁预乘：:77 左侧是左结合 ((d2i*grid)*grid)——逐次乘。
//
// 精度用点（Task 5 实测产线终态，最高优先）：产线 Initialize＋SetGrid 后
//   opt.grid_size ＝ float(g)（如 0.3f＝0.30000001192092896）
//   trunc         ＝ 3.0×double(g)（如 0.89999999999999991）——两者不同源！
// 窗数学 grid＝double(grid_size)（float 提升值）——球窗 d²=9 环因此被
// 严格大于判掉（93 vs 123 格差的根因）。本头 grid 形参一律传该口径。
//
// —— 同步义务（I-1 登记）——
// CPU 侧窗口数学在 vf_impl.cpp 有**两份内副本**（:62-90 per_frame_vote 分支
// ／:111-143 plain 分支——窗口/票值数学逐位同、聚合路径不同）。改动任一副本
// 须同步：本法典（本文件）＋ tests/test_zg_capacity_probe.cpp countTickets
// 复刻件＋ tests/test_zg_gpu_fusion.cpp refSplatTickets 复刻件（plan 附录 C
// 同步义务清单已扩充）。
//
// host 分支＝普通 C++ 运算（MSVC 默认 /fp:precise 不收缩、x64 SSE2——
// 与 __d*_rn 逐位同）；测试侧参照须独立复刻（不得 include 本头）。
// ============================================================================
#include <cmath>
#include <cstdint>

// IEEE 原语分派：#ifdef __CUDA_ARCH__ 是 nvcc 认可的 __host__ __device__
// 函数内设备内在分支写法（host 编译趟见普通运算，device 编译趟见 __d*_rn
// 显式逐位运算——禁 FMA 收缩，-fmad=false 之下双保险）。
#ifdef __CUDACC__
#define VFG_MATH_FN __host__ __device__ inline
#else
#define VFG_MATH_FN inline
#endif

#ifdef __CUDA_ARCH__
#define VFG_ADD(a, b) __dadd_rn(a, b)
#define VFG_SUB(a, b) __dsub_rn(a, b)
#define VFG_MUL(a, b) __dmul_rn(a, b)
#define VFG_DIV(a, b) __ddiv_rn(a, b)
#define VFG_SQRT(x) __dsqrt_rn(x)
#else
#define VFG_ADD(a, b) ((a) + (b))
#define VFG_SUB(a, b) ((a) - (b))
#define VFG_MUL(a, b) ((a) * (b))
#define VFG_DIV(a, b) ((a) / (b))
#define VFG_SQRT(x) std::sqrt(x)
#endif

// 【M1 Task 10】float 域分派（K5 递推——同上双保险形态；__f*_rn 显式逐位
// 运算，禁 FMA 收缩）
#ifdef __CUDA_ARCH__
#define VFG_FADD(a, b) __fadd_rn(a, b)
#define VFG_FSUB(a, b) __fsub_rn(a, b)
#define VFG_FMUL(a, b) __fmul_rn(a, b)
#define VFG_FDIV(a, b) __fdiv_rn(a, b)
#define VFG_FSQRT(x) __fsqrt_rn(x)
#else
#define VFG_FADD(a, b) ((a) + (b))
#define VFG_FSUB(a, b) ((a) - (b))
#define VFG_FMUL(a, b) ((a) * (b))
#define VFG_FDIV(a, b) ((a) / (b))
#define VFG_FSQRT(x) std::sqrt(x)
#endif

namespace vfg {

/// :368-371 —— world 分量＝float(((R0*x + R1*y) + R2*z))（x/y/z float
/// 提升 double 后乘加；窄转 float 是 K0 的输出契约——后续链从 float 再提升）
VFG_MATH_FN float vfgRotRow(double R0, double R1, double R2, float x, float y,
                            float z) {
    return static_cast<float>(
        VFG_ADD(VFG_ADD(VFG_MUL(R0, static_cast<double>(x)),
                        VFG_MUL(R1, static_cast<double>(y))),
                VFG_MUL(R2, static_cast<double>(z))));
}

/// :63-66 —— w＝world_f + t（world 先窄转 float 再提升 double 相加）
VFG_MATH_FN double vfgWorldPlusT(float world_f, double t0) {
    return VFG_ADD(static_cast<double>(world_f), t0);
}

/// :66 —— u 分量＝w − t
VFG_MATH_FN double vfgWorldMinusT(double w, double t0) {
    return VFG_SUB(w, t0);
}

/// :67 —— ul＝sqrt((ux*ux + uy*uy) + uz*uz)（左结合；正确舍入 sqrt）
VFG_MATH_FN double vfgRayNorm(double ux, double uy, double uz) {
    return VFG_SQRT(VFG_ADD(VFG_ADD(VFG_MUL(ux, ux), VFG_MUL(uy, uy)),
                            VFG_MUL(uz, uz)));
}

/// :69 —— u/=ul（逐分量独立除法——禁乘逆）
VFG_MATH_FN double vfgDivRay(double c, double ul) { return VFG_DIV(c, ul); }

/// :71-73 —— c＝(int)floor(w / grid)（floor 精确；强转截断语义同 CPU）
VFG_MATH_FN int vfgFloorCell(double w, double grid) {
    return static_cast<int>(::floor(VFG_DIV(w, grid)));
}

/// :77 —— 球窗剔除：((d2i*grid)*grid) > tau2 严格大于（d2i＝int 积 d²；
/// 左结合两次乘——grid² 禁预乘；tau2 可预乘——:77 右侧独立子表达式）
VFG_MATH_FN bool vfgSphereReject(int d2i, double grid, double tau2) {
    return VFG_MUL(VFG_MUL(static_cast<double>(d2i), grid), grid) > tau2;
}

/// :79-81 —— 格心 v＝((c + d) + 0.5) * grid（int 和→double→+0.5 精确；一次乘）
VFG_MATH_FN double vfgVoxelCenter(int c, int d, double grid) {
    return VFG_MUL(static_cast<double>(c + d) + 0.5, grid);
}

/// :82 —— r＝v − w
VFG_MATH_FN double vfgDelta(double v, double w) { return VFG_SUB(v, w); }

/// :83 —— along＝((rx*ux + ry*uy) + rz*uz)（左结合点积）
VFG_MATH_FN double vfgAlong(double rx, double ry, double rz, double ux,
                            double uy, double uz) {
    return VFG_ADD(VFG_ADD(VFG_MUL(rx, ux), VFG_MUL(ry, uy)),
                   VFG_MUL(rz, uz));
}

/// :84 —— lat2＝((rx*rx + ry*ry) + rz*rz) − along*along（左结合）
VFG_MATH_FN double vfgLat2(double rx, double ry, double rz, double along) {
    return VFG_SUB(
        VFG_ADD(VFG_ADD(VFG_MUL(rx, rx), VFG_MUL(ry, ry)), VFG_MUL(rz, rz)),
        VFG_MUL(along, along));
}

/// :85 —— 横向窗剔除：lat2 > latWin2 严格大于（等号入票）
VFG_MATH_FN bool vfgLateralReject(double lat2, double latWin2) {
    return lat2 > latWin2;
}

/// :89 —— q＝along/tau 后 clamp：三目链复刻 std::max(-1.0, std::min(1.0, q))
///   std::min(1.0,q)＝(q<1.0)?q:1.0；std::max(-1.0,s)＝(−1.0<s)?s:−1.0
///   （禁 fmin/fmax——NaN 语义不同：std 链 NaN→1.0，fmin→NaN。本链 NaN
///   不可达，但语义复刻是纪律）
VFG_MATH_FN double vfgClampSdf(double along, double tau) {
    const double q = VFG_DIV(along, tau);
    const double inner = (q < 1.0) ? q : 1.0;
    return (-1.0 < inner) ? inner : -1.0;
}

// ============================================================
// 【M1 Task 10】K5 场更新递推（float 域——CPU vf_impl.cpp:98-106 镜像）
// ============================================================

/// :104 —— w1＝weight + 1.0f（CPU 时序钉子：先自增权重、后消费于 :105 的
/// 分子 (w1−1.0f) 与分母 w1——设备侧同序：先算 w1 再递推）
VFG_MATH_FN float vfgVoteWeightNext(float weight) {
    return VFG_FADD(weight, 1.0f);
}

/// :105 —— tsdf_new＝((tsdf_old * (w1 − 1.0f)) + med) / w1（字面形照抄：
/// 分子左结合 mul→add、除最后一发；w1＝已自增权重＝vfgVoteWeightNext 返
/// 回值。权重为小整数 float 精确，(w1−1.0f)＝旧权重——但照抄 CPU 字面形
/// 防呆：禁改写为 tsdf+=Δ/w 或 (旧*旧w+med)/w1 等代数形——舍入序不同即
/// 位级漂移。新格路径 :100 为直写（tsdf=med/weight=1.0f），无须函数。
VFG_MATH_FN float vfgVoteRecurseTsdf(float tsdfOld, float med, float w1) {
    return VFG_FDIV(VFG_FADD(VFG_FMUL(tsdfOld, VFG_FSUB(w1, 1.0f)), med),
                    w1);
}

// ============================================================
// 【M3 Task 17】MC 发射数学（CPU 金标准 vf_core.cpp MarchingCubes 镜像；
// 行号截至 261123。double 链 VFG_* 宏同源；iso=0 口径——CPU 调用点
// Reconstruct→MarchingCubes(hash) 默认 iso=0.0f，提升 double 即 0.0）
// ============================================================

/// :268-269 —— t＝0.5；|b−a|>1e-12 时 t＝(iso−a)/(b−a)（iso=0；CPU 字面
/// (iso−a) 是 float 0.0f 提升 double——与 0.0 位级同）
VFG_MATH_FN double vfgMcInterpT(double a, double b) {
    double t = 0.5;
    if (::fabs(VFG_SUB(b, a)) > 1e-12)
        t = VFG_DIV(VFG_SUB(0.0, a), VFG_SUB(b, a));
    return t;
}

/// :270 —— clamp [0,1]：std::max(0.0, std::min(1.0, t)) 三目链展开
///   （std::min(1.0,t)＝(t<1.0)?t:1.0；std::max(0.0,s)＝(0.0<s)?s:0.0
///   ——vfgClampSdf 同式；禁 fmin/fmax，NaN 语义不同）
VFG_MATH_FN double vfgMcClampT(double t) {
    const double inner = (t < 1.0) ? t : 1.0;
    return (0.0 < inner) ? inner : 0.0;
}

/// :271-273 —— 顶点分量＝float(c0 + t·(c1−c0))。**字面形防呆**：CPU 的
/// (cs[c1].x − cs[c0].x) 是 int32 减法先在 int 域算完再提升 double（角偏移
/// {0,1} 差恒 −1/0/+1 精确，但形态照抄防走样）；窄转 float 是插值输出契约
VFG_MATH_FN float vfgMcVertexComp(int c0, int c1, double t) {
    return static_cast<float>(
        VFG_ADD(static_cast<double>(c0),
                VFG_MUL(t, static_cast<double>(c1 - c0))));
}

/// :279-282 —— D-MC1' 棱键：两端点键有序混合（次序无关——同棱必同键共享；
/// 纯整数运算，无浮点面）
VFG_MATH_FN uint64_t vfgMcEdgeKey(uint64_t k0, uint64_t k1) {
    return (k0 < k1) ? (k0 * 0x9E3779B97F4A7C15ull ^ k1)
                     : (k1 * 0x9E3779B97F4A7C15ull ^ k0);
}

/// :320-322 —— dir 分量＝oo/no − io/ni（质心累加由调用方按 i 升序完成——
/// double 加法序是位级契约，见核内循环注释）
VFG_MATH_FN double vfgMcDir(double oo, double io, int no, int ni) {
    return VFG_SUB(VFG_DIV(oo, static_cast<double>(no)),
                   VFG_DIV(io, static_cast<double>(ni)));
}

/// :342-344 —— pairwise L1＝(|dx|+|dy|)+|dz|（raw pos float 提升double；
/// fabs 精确无舍入——非超越函数，纪律允许）
VFG_MATH_FN double vfgMcL1(float x1, float y1, float z1, float x0, float y0,
                           float z0) {
    return VFG_ADD(
        VFG_ADD(::fabs(VFG_SUB(static_cast<double>(x1),
                               static_cast<double>(x0))),
                ::fabs(VFG_SUB(static_cast<double>(y1),
                               static_cast<double>(y0)))),
        ::fabs(VFG_SUB(static_cast<double>(z1), static_cast<double>(z0))));
}

/// :357-371 —— 绕向位：u＝p1−p0、w＝p2−p0、n＝u×w（double 展开同序），
/// wound＝(n·dir < 0)（点积左结合）。CPU 对**注册后**（混合）位置判 swap；
/// 设计 §2.3 顶点混合幂等性（(p+p)·0.5=p 精确——首写即终值）下 raw pos
/// 与注册后位置位级同 → 本 raw-pos 判定与 CPU swap 决策等价
VFG_MATH_FN bool vfgMcWoundBit(float p0x, float p0y, float p0z, float p1x,
                               float p1y, float p1z, float p2x, float p2y,
                               float p2z, double dirx, double diry,
                               double dirz) {
    const double ux = VFG_SUB(static_cast<double>(p1x),
                              static_cast<double>(p0x));
    const double uy = VFG_SUB(static_cast<double>(p1y),
                              static_cast<double>(p0y));
    const double uz = VFG_SUB(static_cast<double>(p1z),
                              static_cast<double>(p0z));
    const double wx = VFG_SUB(static_cast<double>(p2x),
                              static_cast<double>(p0x));
    const double wy = VFG_SUB(static_cast<double>(p2y),
                              static_cast<double>(p0y));
    const double wz = VFG_SUB(static_cast<double>(p2z),
                              static_cast<double>(p0z));
    const double nx = VFG_SUB(VFG_MUL(uy, wz), VFG_MUL(uz, wy));
    const double ny = VFG_SUB(VFG_MUL(uz, wx), VFG_MUL(ux, wz));
    const double nz = VFG_SUB(VFG_MUL(ux, wy), VFG_MUL(uy, wx));
    return VFG_ADD(VFG_ADD(VFG_MUL(nx, dirx), VFG_MUL(ny, diry)),
                   VFG_MUL(nz, dirz)) < 0.0;
}

// ============================================================
// 【M3 Task 18】M3 归并数学（CPU 金标准：世界化＝vf_impl.cpp:401-402
// Reconstruct 尾 ×grid 循环；法向＝vf_core.cpp:380-413 面法向累加/归一段。
// 本段全 **float 域**（CPU 法向段逐运算 float——mesh.vertices/normals 均
// vector<float>，MSVC /fp:precise SSE2 不收缩＝与 __f*_rn 逐位同）。
// ⚠ 法向输入＝key 空间位置：CPU 法向段在 MarchingCubes 内部（Reconstruct
// 的 ×grid 世界化在其后）——世界化不动法向。
// ============================================================

/// vf_impl.cpp:402 —— world 分量＝pos×g（CPU `v *= g` 字面形：float×float；
/// g＝opt.grid_size **float 原值**——精度口径在 mcCompact 接口处锁死）
VFG_MATH_FN float vfgMcWorldComp(float pos, float grid) {
    return VFG_FMUL(pos, grid);
}

/// vf_core.cpp:385-393 —— 面法向（float 域）：e1＝p1−p0、e2＝p2−p0（float
/// 减），n＝e1×e2（float 乘、减——左结合，禁 FMA 收缩）。输入＝**注册后**
/// 顶点位置＝key 空间（幂等口径下＝raw 代表位置——见 vfg_mc.h C2 注）
VFG_MATH_FN void vfgMcFaceNormal(float p0x, float p0y, float p0z, float p1x,
                                 float p1y, float p1z, float p2x, float p2y,
                                 float p2z, float& nx, float& ny, float& nz) {
    const float e1x = VFG_FSUB(p1x, p0x), e1y = VFG_FSUB(p1y, p0y),
                e1z = VFG_FSUB(p1z, p0z);
    const float e2x = VFG_FSUB(p2x, p0x), e2y = VFG_FSUB(p2y, p0y),
                e2z = VFG_FSUB(p2z, p0z);
    nx = VFG_FSUB(VFG_FMUL(e1y, e2z), VFG_FMUL(e1z, e2y));
    ny = VFG_FSUB(VFG_FMUL(e1z, e2x), VFG_FMUL(e1x, e2z));
    nz = VFG_FSUB(VFG_FMUL(e1x, e2y), VFG_FMUL(e1y, e2x));
}

/// vf_core.cpp:401-403 —— 法向长度＝sqrt((x*x + y*y) + z*z)（float 域
/// 左结合；正确舍入 sqrt）
VFG_MATH_FN float vfgMcNormalLen(float x, float y, float z) {
    return VFG_FSQRT(VFG_FADD(VFG_FADD(VFG_FMUL(x, x), VFG_FMUL(y, y)),
                              VFG_FMUL(z, z)));
}

/// vf_core.cpp:400-412 —— 法向归一：n<1e-20f → (0,0,1)（CPU 字面 int
/// 0/1 → 0.0f/1.0f 位级同——退化约定照抄）；否则逐分量 /= n（float 除，
/// 禁乘逆）。累加初值 0.0f 由调用方起（CPU assign(0.0f) 位级同源——
/// 0.0f+x=x 精确，首加等值）
VFG_MATH_FN void vfgMcNormalFinalize(float x, float y, float z, float& ox,
                                     float& oy, float& oz) {
    const float n = vfgMcNormalLen(x, y, z);
    if (n < 1e-20f) {
        ox = 0.0f;
        oy = 0.0f;
        oz = 1.0f;
    } else {
        ox = VFG_FDIV(x, n);
        oy = VFG_FDIV(y, n);
        oz = VFG_FDIV(z, n);
    }
}

}  // namespace vfg
