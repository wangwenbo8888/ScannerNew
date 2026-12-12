#pragma once
// ============================================================================
// zfo_splat.h — 【261129 原版复刻引擎 ZFO】阶段 4 铺开：线段记录、权重、角点窗口
// ----------------------------------------------------------------------------
// 对应原版 1.6.0 的 0x1807CDF10（铺开）＋参数对象 0x1807AE570/0x1807EA930；证据：
// docs/plans/orig-port/05-stages-and-weights.md §2.6/§2.7（伪码＋反汇编）。
// 铺开按「线段」工作：数组里相邻两点 p[i]→p[i+1] 构成一段，经过门后算出权重，再枚举
// 落在「线段两端 ± r 的外接立方体」里的全部格子角点；每个角点与这条线段配成一对，交给
// 上下文（zfo_context.h）算出 40 字节观测记录。
// 全部函数按原版的单精度运算次序书写（对账口径 A：逐位相同）。
// ============================================================================
#include <cstdint>
#include <vector>

#include "zfo/zfo_types.h"

namespace zfo {

/// 参数对象（原版 0x30 字节，0x1807EA930 每帧填）
struct SplatParams {
    float grid = 0.5f;      // Impl+0x00
    float gridCoef = 0.0f;  // +0x04：格子×系数
    float r = 0.0f;         // +0x08：窗口半径＝(格子×系数)×wparam
    float coef = 1.5f;      // +0x0C：Impl+0x08
    float wparam = 0.2f;    // +0x10：Impl+0x0C
    float minR2 = 0.0f;     // +0x14：min(自适应半径², Options[0x18]²)
    float invGrid = 2.0f;   // +0x1C：(float)(1/(double)格子)
    float invO34 = 0.0f;    // 线程记录 +0x38：(float)(1/(double)Options[0x34])
    int n = 0;              // +0x20：点数
};

/// 填参数对象【译：0x1807F62B0 ＋ 0x1807EA930】。windowScale＝铺开窗口倍数（261201 调参键；1＝原版）
SplatParams MakeSplatParams(float grid, float coef, float wparam, float radius2, float o18sq, float o34, int n,
                            float windowScale = 1.0f);

/// 点记录（原版 64 字节）：一段线段
struct SegmentRecord {
    float p0[3];    // pts[i]   世界系
    float p1[3];    // pts[i+1]
    float t0[3];    // 阶段 3 之后的切向 buf3[i]
    float t1[3];    // buf3[i+1]
    float w;        // 权重
    float pen;      // 罚项（EXE 路径恒 0）
    float minScore; // 不是记录的一部分：本段用的最小分值 m（决定半径缩放）
};

/// 角点记录（原版 24 字节）
struct CornerRecord {
    float xyz[3];      // (float)ix·格子, (float)iy·格子, (float)iz·格子
    int32_t ix, iy, iz;
};

/// 一个分片的全部有效线段（按 i 递增）【译：0x1807CDF10 主循环，S05-20～28】。
/// pts/T/Z/R 是分片起点（局部下标），S（分值 buf4）是整帧的（绝对下标）。
std::vector<SegmentRecord> SplatSegments(const Pnf* pts, const float* T, const float* S, const float* Z, const float* R,
                                         int begin, int count, int n, const SplatParams& P);

/// 一段线段的角点窗口，按原版生成顺序：ix 外、iz 中、iy 内【译：S05-29/30】
std::vector<CornerRecord> SplatCorners(const SegmentRecord& s, const SplatParams& P);

}  // namespace zfo
