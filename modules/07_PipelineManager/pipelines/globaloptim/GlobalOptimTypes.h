#pragma once
// ============================================================================
// GlobalOptimTypes.h — D 全局优化对象自有类型（GlobalOptimOutput，纯数据）
// ============================================================================
#include <string>
#include <vector>

#include "base/types.h"
#include "core/marker/marker_cloud_fuse_cpu/marker_cloud_fuse_cpu.h"   // MarkerCloudPoint
#include "scanning/global_optim/global_ba_cpu.h"                       // GlobalMarker/GlobalBAStats

#include "pipelines/pointcloud_final_source.h"   // FinalCloudSource（终版点云来源，三级回退）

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
    // 261226 收工「TSDF 接 MC」、261227 融合构网退役至两条线改名：收工 TSDF＋MC 出的成品网格（顶点即终版点云）。
    // finalMeshGenerated/Path 只在 tsdf_shell_mc.exportMesh 时填；finalMeshVertsOcv/TrisOcv 无论落盘与否都填（供显示）
    size_t healthQuarantinedFrames = 0;
    bool finalMeshGenerated = false;
    std::string finalMeshPath;
    size_t finalMeshVerts = 0;
    size_t finalMeshTris = 0;
    std::vector<float> finalMeshVertsOcv;      // OpenCV 世界系顶点（3*nv，供关闭会话后直接上屏）
    std::vector<uint32_t> finalMeshTrisOcv;    // OpenCV 世界系三角索引（3*nt，绕序已对齐）

#ifdef JMW_BUILD_CUDA
    // 终版激光点云 host 拷贝（n×3 交错 float；260920 完善流程：入仓/显示——
    // 值拷贝长生命周期，消费方无悬垂顾虑）
    std::vector<float> laserXyzFinal;
    // 终版点云的法线（3n 交错 float，与 laserXyzFinal 逐点对齐）——框架算的视线法线：每个点指向
    // 最近的采集光心（光心＝重放各帧实际使用的位姿 t；261220 真机验证：后处理定向背向 0.33%；
    // 人工「带上法线」——关闭会话后的终版显示带着色）。空＝来源为未替换
    std::vector<float> laserNrmFinal;
    // 261226 三期全切：终版点云来源与回退原因（三级回退见 pointcloud_final_source.h）。
    // None＝未替换——laserXyzFinal/laserNrmFinal 为空，02 保留仓库里的会话层快照
    FinalCloudSource finalCloudSource = FinalCloudSource::None;
    std::string finalCloudReason;
    // 261220 终局构网实际采用的 TSDF 格长（mm）：收工定档后可能粗于请求格长；0＝未走 GPU 构网器
    double finalTsdfGridMm = 0.0;
#endif
};

} // namespace Scanner::pipeline
