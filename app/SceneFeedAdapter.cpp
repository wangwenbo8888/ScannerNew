// ============================================================================
// SceneFeedAdapter.cpp — 实现见头注释（渲染加固计划 P2）
// ============================================================================
#include "SceneFeedAdapter.h"

#include "PointCloudBuffer.h"   // Scanner::data::MarkerRecord（latestMarkers 缓存）
#include "core/marker/marker_cloud_fuse_cpu/marker_cloud_fuse_cpu.h"   // calib::MarkerCloudPoint

#include <chrono>
#include <cmath>

#include <spdlog/spdlog.h>
#include "jmw_logging.h"

#include <QMetaType>

Q_DECLARE_METATYPE(std::vector<cv::Point3f>)
Q_DECLARE_METATYPE(std::vector<cv::Vec3f>)
Q_DECLARE_METATYPE(Scanner::pipeline::LiveMeshHandle)
Q_DECLARE_METATYPE(std::shared_ptr<const std::vector<float>>)
Q_DECLARE_METATYPE(std::shared_ptr<const std::vector<uint32_t>>)

SceneFeedAdapter::SceneFeedAdapter(QObject* parent) : QObject(parent) {
    // queued signal 跨线程传自定义类型须注册（一次性）
    qRegisterMetaType<std::vector<cv::Point3f>>("std::vector<cv::Point3f>");
    qRegisterMetaType<std::vector<cv::Vec3f>>("std::vector<cv::Vec3f>");
    qRegisterMetaType<Scanner::pipeline::LiveMeshHandle>("Scanner::pipeline::LiveMeshHandle");
    qRegisterMetaType<std::shared_ptr<const std::vector<float>>>("std::shared_ptr<const std::vector<float>>");
    qRegisterMetaType<std::shared_ptr<const std::vector<uint32_t>>>("std::shared_ptr<const std::vector<uint32_t>>");
    // 261213 视角不按左相机跟随根因修复：Qt 5.15 不预注册 QVector<double> 运行时元类型，
    // 此前跨线程 QueuedConnection 每次 emit 均被 Qt 静默丢弃（163996 帧全丢、applyScannerPoseView 0 次触发）
    qRegisterMetaType<QVector<double>>("QVector<double>");
}

void SceneFeedAdapter::pushPostureView(const Scanner::Pose& /*live*/,
                                       int /*confirmedCount*/,
                                       const std::vector<uint8_t>& /*markerDetected*/) {
    // TODO(01 接入期): A 姿态实时视图推送——CalibrationWorkflow deps.sceneFeed 接线时落地
    JMW_LOG_DEBUG("app-SceneFeed", "[SceneFeedAdapter] pushPostureView（01 接入期待接线）");
}

std::vector<Scanner::data::MarkerRecord> SceneFeedAdapter::latestMarkers() const {
    std::lock_guard<std::mutex> lock(markersMtx_);
    return latestMarkers_;
}

void SceneFeedAdapter::clearCache() {
    std::lock_guard<std::mutex> lock(markersMtx_);
    if (!latestMarkers_.empty())
        JMW_LOG_INFO("app-SceneFeed", "[SceneFeedAdapter] ⑤重置联动：latestMarkers 缓存清（{} 点）",
                     latestMarkers_.size());
    latestMarkers_.clear();
    latestLaserCount_.store(0, std::memory_order_release);   // 261018 轻计数同清
    lastPoseEmitMs_.store(0, std::memory_order_relaxed);     // 261213 新会话首帧立即投递位姿
}

void SceneFeedAdapter::notifyScannerPose(const double R[9], const double T[3]) {
    if (frozen_.load(std::memory_order_acquire)) return;
    // 261213 限频 ~30Hz（30ms 窗）：采集 130fps 下无需每 7.7ms 分配 QVector 塞 UI 队列
    //（UI 渲染定时器 33ms）；首帧 lastPoseEmitMs_==0 必放行
    constexpr int64_t kPoseMinIntervalMs = 30;
    const int64_t nowMs = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    int64_t prev = lastPoseEmitMs_.load(std::memory_order_relaxed);
    if (prev > 0 && (nowMs - prev) < kPoseMinIntervalMs) return;
    if (!lastPoseEmitMs_.compare_exchange_strong(prev, nowMs, std::memory_order_relaxed))
        return;
    QVector<double> r(9), t(3);
    for (int i = 0; i < 9; ++i) r[i] = R[i];
    for (int i = 0; i < 3; ++i) t[i] = T[i];
    emit scannerPoseUpdated(r, t);
}

void SceneFeedAdapter::pushCloudSnapshot(Scanner::pipeline::CloudViewHandle cloud) {
    pushedClouds_.fetch_add(1, std::memory_order_relaxed);
    if (frozen_.load(std::memory_order_acquire)) {
        droppedByFreeze_.fetch_add(1, std::memory_order_relaxed);
        return;                                   // 冻结期：丢 ingest 保末帧
    }

    // ★调用线程（FuseConsumer/D）立即值拷贝——跨线程零共享引用。
    // hostMarker 实指融合算子内部 std::vector<calib::MarkerCloudPoint> 的稳定
    // 地址（FuseConsumer 适配器保证调用期间有效）；数百点级，廉价。
    // deviceLaser 恒 nullptr（契约现状——激光互操作 P4 另立计划）。
    std::vector<cv::Point3f> pts;
    std::vector<cv::Vec3f> normals;                // 与 pts 等长对齐（定向圆盘渲染）
    std::vector<Scanner::data::MarkerRecord> recs;
    if (cloud.hostMarker) {
        const auto& src =
            *static_cast<const std::vector<calib::MarkerCloudPoint>*>(cloud.hostMarker);
        pts.reserve(src.size());
        normals.reserve(src.size());
        recs.reserve(src.size());
        uint32_t idx = 0;                         // globalId=下标（07 seed 对接口径同源）
        for (const auto& p : src) {
            if (!(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z)))
                continue;                         // 入口先滤一道（P1 同款防御）
            pts.emplace_back(p.x, p.y, p.z);
            normals.emplace_back(p.nx, p.ny, p.nz);
            Scanner::data::MarkerRecord r;
            r.globalId = idx++;
            r.pos = cv::Point3f(p.x, p.y, p.z);
            r.normal = cv::Vec3f(p.nx, p.ny, p.nz);
            recs.push_back(std::move(r));
        }
    }
    {   // 末次快照缓存（扫描合账落 06 仓库的取数口——A 模式标志点点云出口）
        std::lock_guard<std::mutex> lock(markersMtx_);
        latestMarkers_ = std::move(recs);
    }
    emit markerCloudUpdated(pts, normals);        // queued → UI 线程

    // 激光 host 块（n×3 float 平铺——调用线程立即值拷贝后 queued）
    if (cloud.hostLaser && cloud.laserCount > 0) {
        // 261205 法线随点走：与点同一道有限性过滤（逐点对齐）；空＝本次无法线
        const bool hasNrm = cloud.hostLaserNormal != nullptr;
        std::vector<cv::Point3f> laser;
        std::vector<cv::Vec3f> laserNrm;
        laser.reserve(cloud.laserCount);
        laserNrm.reserve(hasNrm ? cloud.laserCount : 0);
        for (size_t i = 0; i < cloud.laserCount; ++i) {
            const float x = cloud.hostLaser[i * 3 + 0];
            const float y = cloud.hostLaser[i * 3 + 1];
            const float z = cloud.hostLaser[i * 3 + 2];
            if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
                laser.emplace_back(x, y, z);
                if (hasNrm)
                    laserNrm.emplace_back(cloud.hostLaserNormal[i * 3 + 0],
                                          cloud.hostLaserNormal[i * 3 + 1],
                                          cloud.hostLaserNormal[i * 3 + 2]);
            }
        }
        // 261018 增量口径分派：追加推 appended（UI 只补新增）、全量推 Updated
        if (cloud.laserAppend) emit laserCloudAppended(laser, laserNrm);
        else                    emit laserCloudUpdated(laser, laserNrm);
    }
}

void SceneFeedAdapter::notifyFreeze(bool frozen) {
    const bool was = frozen_.exchange(frozen, std::memory_order_acq_rel);
    if (was != frozen)
        emit freezeChanged(frozen);               // queued → UI（可挂状态条提示）
}

void SceneFeedAdapter::pushLiveMesh(Scanner::pipeline::LiveMeshHandle mesh) {
    if (frozen_.load(std::memory_order_acquire)) return;
    emit liveMeshUpdated(std::move(mesh));
}

void SceneFeedAdapter::clearLiveMesh() {
    emit liveMeshCleared();
}

void SceneFeedAdapter::setLiveMeshVisible(bool visible) {
    emit liveMeshVisibilityChanged(visible);
}

void SceneFeedAdapter::pushFinalMesh(std::shared_ptr<const std::vector<float>> verts,
                                     std::shared_ptr<const std::vector<uint32_t>> tris) {
    if (!verts || !tris || verts->empty() || tris->empty()) return;
    emit finalMeshReady(std::move(verts), std::move(tris));
}
