#pragma once
// ============================================================================
// zfo_types.h — 【261129 原版复刻引擎 ZFO】数据结构：照搬对标软件
// PointFusion_vc140u.dll（RigelScan 2025.3.19，1.6.0.1112）的布局。
// 每个结构的偏移都在注释里标了原版出处；字段含义未知的先按字节保留，读清后再命名。
// 纯头文件、无依赖；实现见 zg/fusion_orig/src/。设计与对账口径：
// docs/plans/2026-11-29-orig-fusion-port-design.md。
// ============================================================================
#include <cstdint>

namespace zfo {

#pragma pack(push, 1)

/// 原版点格式 tagPointNormal3f（28 字节）：位置、法线、status。status 第 0 字节非零＝点有效
/// （阶段 2 看；为 0 时该点被判无效）。【译：InsertFrames 第①个参数】
struct Pnf {
    float x, y, z;
    float nx, ny, nz;
    uint32_t status;
};

/// 阶段 1 之后、阶段 4 铺开之前的逐点缓冲（Impl 内四块，每帧复用、不清零）：
///   +0x73B0 bufZ[n]   传感器深度 p.z（阶段 1 写）
///   +0x73B8 bufR2[n]  图像项（阶段 1 写）
///   +0x73C0 vecC[3n]  切向（阶段 2 写、阶段 3 平滑后写回）
///   +0x73C8 bufD[n]   分值（阶段 2 写）
/// 这里按值保存一份，便于对账与单测；引擎内部实现用同样的布局。

#pragma pack(pop)

static_assert(sizeof(Pnf) == 28, "tagPointNormal3f must be 28 bytes");

/// 位姿：行主序 4×4（原版 InsertFrames 的第③个参数，16 个 double；平移在第 3/7/11 个）。
struct Pose {
    double m[16];
    double r(int row, int col) const { return m[row * 4 + col]; }
    double t(int row) const { return m[row * 4 + 3]; }
};

#pragma pack(push, 1)
/// 观测记录 Obs（原版 40 字节）：上下文 A→D 四级的输出＝线程 B 的输入。
///   a＝采样点相对格点角点的偏移；b＝切向（02b：法线候选＝两个特征向量叉积，故 b 是切向）；
///   voxel＝体素编号（z 低、y 中、x 高）；w＝权重；flag＝「对偶」标志（参考数据里恒 0）。
struct Obs {
    float a[3];
    float b[3];
    uint64_t voxel;
    float w;
    uint8_t flag;
    uint8_t pad[3];
};
#pragma pack(pop)
static_assert(sizeof(Obs) == 40, "Obs must be 40 bytes");

}  // namespace zfo
