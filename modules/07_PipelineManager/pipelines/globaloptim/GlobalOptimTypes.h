#pragma once
// ============================================================================
// GlobalOptimTypes.h — D 全局优化对象自有类型（GlobalOptimOutput，纯数据）
// ============================================================================
#include <string>
#include <vector>

#include "base/types.h"
#include "core/marker/marker_cloud_fuse_cpu/marker_cloud_fuse_cpu.h"   // MarkerCloudPoint
#include "scanning/global_optim/global_ba_cpu.h"                       // GlobalMarker/GlobalBAStats

#ifdef JMW_BUILD_CUDA
#include "scanning/fusion/laser_cloud_fuse_cuda/laser_cloud_fuse_cuda.h"  // LaserCloudFuseDeviceContext
#endif

namespace Scanner::pipeline {

// GlobalOptimOutput — D 对象单次 run 的产物（修正位姿 + 修正后点云 + 报告量）
struct GlobalOptimOutput {
    std::vector<Scanner::Pose> poses;                  // 修正位姿数组（序=观测快照序；
                                                       // GBA 失败兜底=初值；取消=已产部分）
    std::vector<calib::MarkerCloudPoint> markerCloud;  // 修正后 marker 点云（重融合重放产物）
    std::vector<calib::GlobalMarker> gbaMarkers;       // GBA 优化后全局点（软先验锚定检视）
    calib::GlobalBAStats gbaStats;                     // GBA 统计（RMSE/迭代数/闭环）

    bool gbaSuccess = false;
    std::string gbaMessage;          // GBA 失败消息（成功时空）
    bool laserReplayed = false;      // 激光重融合真重放（false=无激光帧或降级近似未重放）
    bool laserDegraded = false;      // 激光缓存降级：沿初值融合结果不重算激光（简化近似）
    bool cancelled = false;          // 取消退出（GBA 后/重融合帧间检查点）
    size_t frameCount = 0;           // 参与本轮的观测帧数
    Scanner::QualityFlag quality = Scanner::QualityFlag::Normal;
    // 261212 自 zg_chain 沙盒移植：BA 后逐帧体检隔离数 ＋ 原版融合复刻重放构网产出
    size_t healthQuarantinedFrames = 0;
    bool zgOrigMeshGenerated = false;
    std::string zgOrigMeshPath;
    size_t zgOrigMeshVerts = 0;
    size_t zgOrigMeshTris = 0;
    std::vector<float> zgOrigVertsOcv;      // OpenCV 世界系顶点（3*nv，供关闭会话后直接上屏）
    std::vector<uint32_t> zgOrigTrisOcv;    // OpenCV 世界系三角索引（3*nt，绕序已对齐）

#ifdef JMW_BUILD_CUDA
    // 激光重放累积器设备上下文（模数：laserReplayed 时有效）——外部渲染器指针：
    // 调用方注意 GlobalOptimObject 析构（下一次 run 重建前）内有效。
    calib::LaserCloudFuseDeviceContext laserCtx{};
    // 终版激光融合云 host 拷贝（n×3 交错 float；260920 完善流程：入仓/显示——
    // 值拷贝长生命周期，消费方无悬垂顾虑）
    std::vector<float> laserXyzFinal;
    // 261206 终版激光融合云的视线法线（3n 交错 float，与 laserXyzFinal 逐点对齐；空＝重放
    // 适配器不提供）。定义与扫描中头灯着色一致：法线＝「点位置 − 采集它的那一帧的相机
    // 光心」方向，光心取修正后位姿的 t（人工「带上法线」——关闭会话后的终版显示带着色）
    std::vector<float> laserNrmFinal;
    // 261220 终版点云来源：true＝laserXyzFinal/laserNrmFinal 取自 TSDF 构网顶点；
    // false＝首点重放（含 finalCloud=tsdf 但回退的情形——看 07 日志 WARN）
    bool finalCloudFromTsdf = false;
    // 261220 终局构网实际采用的 TSDF 格长（mm）：收工定档后可能粗于请求格长；0＝未走 GPU 构网器
    double finalTsdfGridMm = 0.0;
#endif
};

} // namespace Scanner::pipeline
