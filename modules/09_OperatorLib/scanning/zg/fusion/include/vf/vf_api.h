// vf_api.h -- exported interface of the PointFusion_vc140u rebuild.
// Primary member surface of ZGAPI_PointFusion (57 exports in the original;
// stub-only surfaces collapsed, design D-8). The GPU pipeline runs as CPU
// equivalents (D-1); Marching Cubes is the evidenced classic table
// algorithm, math-equivalent.
#pragma once

#include <vector>

#include "common/scanner_api.h"
#include "vf/vf_types.h"

#define VF_EXPORT SCANNER_API

/// Progress callback: percent 0..100.
typedef void (*VfProgressCb)(int percent);

class VF_EXPORT ZGAPI_PointFusion {
public:
    ZGAPI_PointFusion();
    ~ZGAPI_PointFusion();
    ZGAPI_PointFusion& operator=(const ZGAPI_PointFusion&);

    void Initialize(const vfm::Options& opt);
    void SetGrid(double grid);
    /// 【zg_chain 261121】主面法向注入（非零时 sdf 写入改法向投影——
    /// 消斜视角 1/cosθ 度量偏差的视角混叠；[0,0,0]=保持视线口径原味）
    void SetSurfNormal(const double n[3]);
    /// 【ZG InstantMesh BlurVoxelPoints 复刻 261121】tsdf 六邻面模糊
    /// （w=0.5；IM 官方融合引擎内建操作——非后处理）。Reconstruct 前调用。
    /// 【261129 平面拟合积分】平面模式下：模糊只改取值；之后再 `InsertFrames` 并取值会从累积量整体重算。
    void BlurField(int rounds);
    double GetGridSize() const;

    /// Online main entry: fuse a posed point frame (pose = row-major 4x4
    /// world-from-sensor, 16 doubles). Applies the evidenced keyframe
    /// gate (squared displacement > grid / 15 -- Options +0xDC divisor,
    /// D insf kernel 0x7F6DA1-0x7F6DBD, default ctor value 15 -- or
    /// sensor x-axis rotation > 0.05 DEGREES, Options +0xE0 default
    /// 0.05f, 0x7F6E0C).
    /// Returns the number of points fused (0 when gated out).
    int InsertFrames(const float* pts, int n, const double* pose4x4);
    /// 【261129 平面拟合积分】带法线与权重的灌入（normals＝传感器系单位法线 3×n；
    /// weights＝每点权重 n，可为空＝全 1）。integrate_mode=0 时等价于 3 参版本（忽略
    /// 法线/权重）；integrate_mode=1 且 normals 为空直接返回 0（不喂）。
    int InsertFrames(const float* pts, const float* normals, const float* weights,
                     int n, const double* pose4x4);
    /// 【261129 平面拟合积分】积分方式：0＝沿视线；1＝平面拟合。radiusMm＞0＝铺开半径
    /// （≤0＝用 τ）。返回 false＝不支持（未知方式，或显卡引擎——平面模式只在处理器路径
    /// 实现）：调用方须报错，不得静默回退。
    /// 须在 `Initialize` 之后、灌帧之前调用；灌过帧后再切换方式或改半径返回 false。
    /// `radiusMm` 须有限。平面模式不支持与 `SaveVoxelData`/`ReadVoxelData` 混用（存档不含每格累积量）。
    bool SetIntegrateMode(int mode, double radiusMm = 0.0);
    /// 【261129 平面拟合积分】当前积分方式（0＝沿视线；1＝平面拟合）
    int GetIntegrateMode() const;
    /// R7: D returns bool = (ext pose t.z != 0, NaN -> true) from the
    /// stored matrix (0x8259A0 tail vucomisd/jp/jne); stores the first
    /// three rows at impl+0x79E0 (R8 refinement; 12 doubles, t.z slot
    /// +0x7A38).
    bool SetTransformMatrix(const double* pose4x4);

    /// Reconstruct: marching cubes over the voxel hash; fills the vertex
    /// / index / normal arrays. Returns the triangle count.
    int Reconstruct(VfProgressCb cb);

    const float* GetVertexs() const;
    int GetVerticesNum() const;
    const uint32_t* GetTriangleIndices() const;
    int GetTriangleNum() const;
    const float* GetNormals() const;
    double GetNumEstimatedTriangleRate() const;  // active x 1.1 / frames

    // ---- voxel data management -------------------------------------------
    bool SaveVoxelData(const char* path);
    bool ReadVoxelData(const char* path);
    void ClearVoxelData();
    void ClearAll();
    /// Interactive erase: soft-delete voxels inside the axis-aligned box.
    /// 【261129 平面拟合积分】平面模式（integrate_mode=1）下本接口未适配。
    void DeleteData(float xmin, float ymin, float zmin, float xmax,
                    float ymax, float zmax);
    /// Frame-voxel view walk (structural: one view per fused frame).
    int GetFrameVoxelsCount(int frame) const;
    bool SetToNextVoxelFrame();

    void SetFramesFilterProportion(double v);
    void SetFramesFilterRMS(double v);
    void SetFramesFilterStrength(double v);

    void autoclassinit2(unsigned int size);

private:
    void* m_impl;
};
