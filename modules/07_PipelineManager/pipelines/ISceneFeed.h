// ISceneFeed.h — 渲染推送窄接口（07 定义，03/app 场景内容侧实现）
// 兑现 PipelineDeps.h 中 class ISceneFeed 的前向声明（同名空间，无需改动该文件）
#pragma once

#include "base/types.h"
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

namespace Scanner::pipeline {

struct CloudViewHandle {
    const void* hostMarker = nullptr;   // const std::vector<calib::MarkerCloudPoint>*
    const void* deviceLaser = nullptr;  // 预留 GPU 句柄（未实施）
    const float* hostLaser = nullptr;   // 激光点 host xyz（n×3 平铺；FuseConsumer
                                        // 帧块下载直推——2026-08-31 激光显示）
    size_t laserCount = 0;              // hostLaser 点数
    bool laserAppend = false;           // 261018 增量推送：hostLaser＝自上次推送后
                                        // 的新增尾部（融合云追加语义——显示端只
                                        // 追加不重建；false＝全量替换口径）
    size_t laserTotal = 0;              // 增量时＝融合云累计全量点数（计数对账）
    // 261205 激光点法线 host（n×3 单位向量·世界系，与 hostLaser 逐点对齐）。人工
    // 定义法线＝采集视线（该点与左相机光心的连线）。null＝本次推送无法线（显示端
    // 不着色）；(0,0,0)＝该点法线未知（同样不着色）。只供显示——不进仓库。
    const float* hostLaserNormal = nullptr;
};  // 句柄式，实施期细化

/// 261212 自 zg_chain 沙盒移植：实时三角面预览句柄（显卡直连顶点流或 Host 回退网格）
struct LiveMeshHandle {
    bool direct = false;              // true＝显存直连；false＝Host 顶点＋索引
    bool indexed = false;             // 261213 true＝索引直连（dVerts=去重 float3[nv]，dTris=uint32[3*nt]）
    const void* dVerts = nullptr;     // 显卡顶点指针（direct==true 时有效）
    const void* dTris = nullptr;      // 显卡索引指针（direct && indexed 时有效）
    int nv = 0;
    int nt = 0;
    long long gen = 0;
    std::shared_ptr<const std::vector<float>> verts;
    std::shared_ptr<const std::vector<uint32_t>> tris;
    bool bboxValid = false;
    double bbox[6] = {0, 0, 0, 0, 0, 0};
    bool showBackdropPoints = true;
    // 显存生命期护栏：渲染侧在 D2D 拷贝期间持 deviceLock 并检查 *deviceAlive
    std::shared_ptr<std::mutex> deviceLock;
    std::shared_ptr<std::atomic<bool>> deviceAlive;
    // 直连失败回调（通知引擎线程改走 Host 路径）
    std::function<void()> onDirectFailed;
};

class ISceneFeed {
public:
    virtual ~ISceneFeed() = default;
    virtual void pushPostureView(const Scanner::Pose& live, int confirmedCount,
                                 const std::vector<uint8_t>& markerDetected) = 0;
    virtual void pushCloudSnapshot(CloudViewHandle cloud) = 0;
    virtual void notifyFreeze(bool frozen) = 0;
    /// 261018 轻计数通道：会话激光融合累计点数（host 计数器，逐帧零成本）——
    /// 与重推送（3s 节流）解耦，UI 统计列表亚秒刷新用。默认 no-op 兼容测试
    virtual void notifyLaserCount(size_t sessionPts) { (void)sessionPts; }
    /// 261115 扫描仪位姿通道：每帧配准位姿（R 设备→世界行主 9 元、T 平移 3 元）
    /// ——UI 第一人称视角跟随（所见即扫描仪所见，用户口径 261115）。采集线程
    /// 直调零拷贝读；默认 no-op 兼容测试实现。03 侧自节流/避让拖拽。
    virtual void notifyScannerPose(const double R[9], const double T[3]) { (void)R; (void)T; }
    /// 261212 实时三角面预览通道（GPU 实时构网＋显卡直连显示；默认 no-op 兼容测试）
    virtual void pushLiveMesh(LiveMeshHandle mesh) { (void)mesh; }
    virtual void clearLiveMesh() {}
    /// 261212 暂停编辑态隐藏实时三角面、续采恢复显示（避免实体三角面挡住点云编辑）
    virtual void setLiveMeshVisible(bool visible) { (void)visible; }
    /// 261212 收工成品三角网格推送（Z6 原版复刻构网产物直接上屏；默认 no-op 兼容测试）
    virtual void pushFinalMesh(std::shared_ptr<const std::vector<float>> verts,
                               std::shared_ptr<const std::vector<uint32_t>> tris) {
        (void)verts; (void)tris;
    }
};

} // namespace Scanner::pipeline
