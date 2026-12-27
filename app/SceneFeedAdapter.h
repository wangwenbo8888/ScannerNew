#pragma once
// ============================================================================
// SceneFeedAdapter.h — ISceneFeed 首个实现（渲染加固计划 P2；兑现 02 侧 TODO）
//
// 线程纪律（计划 §2.1 铁律）：
//   - pushCloudSnapshot 在流水线线程（FuseConsumer/D）被调——**调用线程立即
//     值拷贝** marker 点集（数百点级，廉价），之后只传值；严禁跨线程持有
//     融合器内部 vector 的引用（消费方随后仍在写同一存储）。
//   - UI 侧经 Qt queued signal 收值（MainWindow 连到 OSGWidget::loadMarkerPoints）。
//   - notifyFreeze：原子标志——冻结期 ingest 丢弃（画面保持末帧）。
//   - deviceLaser 恒 nullptr（契约现状——激光互操作另立计划，P4 接口位）。
//   - pushPostureView：A 姿态实时视图——01 侧接入期接线（暂记日志 TODO）。
// ============================================================================
#include <atomic>
#include <mutex>
#include <vector>

#include <QObject>
#include <QVector>

#include "opencv2/core.hpp"

#include "pipelines/ISceneFeed.h"

namespace Scanner::data { struct MarkerRecord; }   // 06 标志点记录（latestMarkers 缓存）

class SceneFeedAdapter : public QObject, public Scanner::pipeline::ISceneFeed {
    Q_OBJECT
public:
    explicit SceneFeedAdapter(QObject* parent = nullptr);

    // —— ISceneFeed（流水线线程调用）——
    void pushPostureView(const Scanner::Pose& live, int confirmedCount,
                         const std::vector<uint8_t>& markerDetected) override;
    void pushCloudSnapshot(Scanner::pipeline::CloudViewHandle cloud) override;
    void notifyFreeze(bool frozen) override;

    // —— 观测（任意线程）——
    bool isFrozen() const { return frozen_.load(std::memory_order_acquire); }
    uint64_t pushedClouds() const { return pushedClouds_.load(std::memory_order_relaxed); }
    uint64_t droppedByFreeze() const { return droppedByFreeze_.load(std::memory_order_relaxed); }

    /// 最近一次推送的标志点点云快照（含法线；任意线程）。空=尚无推送。
    /// 扫描合账时由 app 落 06 PointCloudBuffer（A 模式的"生成标志点点云"出口）
    std::vector<Scanner::data::MarkerRecord> latestMarkers() const;

    /// ⑤重置全清联动（261004）：清 latestMarkers 缓存——与 06 仓库 clear 对齐，
    /// 防 canEnterEditSession 等读口拿到已亡会话的残留
    void clearCache();

    /// 261018 轻计数通道实现：会话激光融合累计点数（消费线程逐帧 store——
    /// host 计数器零成本；UI 轮询读）
    void notifyLaserCount(size_t sessionPts) override {
        latestLaserCount_.store(sessionPts, std::memory_order_release);
    }
    size_t laserFusedCount() const { return latestLaserCount_.load(std::memory_order_acquire); }

    /// 261115 位姿通道透传：值拷贝进 QVector 跨线程投递（12 个 double 级开销；
    /// 261213 补注册 QVector<double> 元类型＋30ms 节流防 130Hz 刷爆主线程队列）
    void notifyScannerPose(const double R[9], const double T[3]) override;

    /// 261212 实时三角面预览通道（GPU 实时构网＋显卡直连显示）
    void pushLiveMesh(Scanner::pipeline::LiveMeshHandle mesh) override;
    void clearLiveMesh() override;
    void setLiveMeshVisible(bool visible) override;
    /// 261212 收工成品三角网格推送（原 Z6 原版复刻构网直接上屏；261226 起为收工 TSDF＋MC 网格）
    void pushFinalMesh(std::shared_ptr<const std::vector<float>> verts,
                       std::shared_ptr<const std::vector<uint32_t>> tris) override;

signals:
    void liveMeshUpdated(Scanner::pipeline::LiveMeshHandle mesh);
    void liveMeshCleared();
    void liveMeshVisibilityChanged(bool visible);
    void finalMeshReady(std::shared_ptr<const std::vector<float>> verts,
                        std::shared_ptr<const std::vector<uint32_t>> tris);
    // UI 线程消费（MainWindow 接 OSGWidget::loadMarkerPoints；metatype 在 cpp 注册）
    // normals 与 points 等长对齐（NaN 滤除同步）——定向圆盘渲染用（世界系固定朝向）
    void markerCloudUpdated(const std::vector<cv::Point3f>& points,
                            const std::vector<cv::Vec3f>& normals);
    /// 261205 激光点随推送携带法线（人工定义法线＝采集视线；与 points 等长对齐，
    /// NaN 滤除同步；空＝本次无法线→显示端不着色）
    void laserCloudUpdated(const std::vector<cv::Point3f>& points,
                           const std::vector<cv::Vec3f>& normals);   // 激光点（host 块直推，2026-08-31）
    /// 261018 增量追加（laserAppend 句柄）：points＝自上次推送后的新增尾部
    /// ——显示端只追加不重建整幅；全量纠正仍走 laserCloudUpdated
    void laserCloudAppended(const std::vector<cv::Point3f>& points,
                            const std::vector<cv::Vec3f>& normals);
    /// 261115 扫描仪位姿（第一人称视角跟随）：R 设备→世界行主 9 元/T 平移 3 元
    /// ——采集线程 emit，UI 队列投递（须在 SceneFeedAdapter.cpp 经 qRegisterMetaType 注册，
    /// Qt5 不将 QVector<double> 预注册为运行时队列元类型）
    void scannerPoseUpdated(const QVector<double>& R, const QVector<double>& T);
    void freezeChanged(bool frozen);

private:
    std::atomic<bool>     frozen_{false};
    std::atomic<uint64_t> pushedClouds_{0};
    std::atomic<uint64_t> droppedByFreeze_{0};
    std::atomic<size_t>   latestLaserCount_{0};   // 261018 轻计数（notifyLaserCount 写/UI 读）
    std::atomic<int64_t>  lastPoseEmitMs_{0};     // 261213 位姿推送节流时间戳（steady_clock ms）

    mutable std::mutex markersMtx_;                          // latestMarkers 缓存锁
    std::vector<Scanner::data::MarkerRecord> latestMarkers_; // 末次推送快照（推线程写/任意读）
};
