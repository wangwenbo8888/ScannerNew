// ============================================================================
// qt_test_scene_feed_pose.cpp — 261213 左相机视角跟随回归单测
// 验证两件事：
//   1. SceneFeedAdapter::notifyScannerPose 跨线程（std::thread → Qt::QueuedConnection）
//      真正能把 QVector<double>(9) / QVector<double>(3) 送达主线程槽函数（此前因 Qt 5.15
//      未注册 QVector<double> 运行时元类型，100% 被静默丢弃），且 30ms 节流、clearCache
//      复位、notifyFreeze 冻结门均生效。
//   2. OSG 四元数 swing+twist 完整朝向插值（与 OSGWidget::stepSmoothCamera 同式）：
//      涵盖纯滚转 180° 翻转与复合偏航/俯仰/滚转，确认中间步正交归一化、终点精确对齐
//      fwdTgt 与 upTgt。
// ============================================================================
#include <gtest/gtest.h>

#include <QCoreApplication>
#include <QEventLoop>
#include <QObject>
#include <QVector>

#include <osg/Quat>
#include <osg/Vec3d>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <thread>
#include <vector>

#include "PointCloudBuffer.h"
#include "SceneFeedAdapter.h"

namespace {

// 确保进程内存在唯一 QCoreApplication（QueuedConnection 需要事件循环）
QCoreApplication& ensureQtApp() {
    static int argc = 1;
    static char arg0[] = "test_scene_feed_pose";
    static char* argv[] = { arg0, nullptr };
    static QCoreApplication app(argc, argv);
    return app;
}

void pumpEventsMs(int ms) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
    while (std::chrono::steady_clock::now() < deadline) {
        QCoreApplication::processEvents(QEventLoop::AllEvents, 5);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    QCoreApplication::processEvents(QEventLoop::AllEvents);
}

// 与 OSGWidget::stepSmoothCamera 完全同式的完整朝向（前向+滚转）插值步
void stepOrientationSwingTwist(const osg::Vec3d& fwdCur, const osg::Vec3d& upCurIn,
                               const osg::Vec3d& fwdTgt, const osg::Vec3d& upTgtIn,
                               double alpha, osg::Vec3d& nDir, osg::Vec3d& nUp) {
    osg::Vec3d upCur = upCurIn - fwdCur * (upCurIn * fwdCur);
    upCur.normalize();
    osg::Vec3d upTgt = upTgtIn - fwdTgt * (upTgtIn * fwdTgt);
    upTgt.normalize();

    osg::Quat qSwing;
    qSwing.makeRotate(fwdCur, fwdTgt);
    osg::Vec3d upMid = qSwing * upCur;
    upMid -= fwdTgt * (upMid * fwdTgt);
    if (upMid.length2() > 1e-12) upMid.normalize();
    const double cosTw = std::max(-1.0, std::min(1.0, upMid * upTgt));
    const double sinTw = (upMid ^ upTgt) * fwdTgt;
    const osg::Quat qTwist(std::atan2(sinTw, cosTw), fwdTgt);
    osg::Quat qFull = qSwing * qTwist;
    if (qFull.w() < 0.0) qFull = -qFull;
    osg::Quat qStep;
    qStep.slerp(alpha, osg::Quat(), qFull);
    nDir = qStep * fwdCur;
    nUp  = qStep * upCur;
}

} // namespace

TEST(SceneFeedPose, CrossThreadQueuedDeliveryThrottleResetAndFreeze) {
    ensureQtApp();

    SceneFeedAdapter feed;
    QObject receiver;
    std::vector<QVector<double>> gotR, gotT;
    QObject::connect(&feed, &SceneFeedAdapter::scannerPoseUpdated, &receiver,
                     [&](const QVector<double>& R, const QVector<double>& T) {
                         gotR.push_back(R);
                         gotT.push_back(T);
                     },
                     Qt::QueuedConnection);

    const double R1[9] = { 1, 0, 0,  0, 1, 0,  0, 0, 1 };
    const double T1[3] = { 12.5, -34.25, 310.0 };
    const double R2[9] = { 0, -1, 0,  1, 0, 0,  0, 0, 1 };
    const double T2[3] = { 50.0, 60.0, 280.0 };

    // 1. 工作线程 10 连发（模拟 130Hz）：跨线程必到 1 帧，其余 9 帧被 30ms 节流合并
    std::thread worker1([&] {
        for (int i = 0; i < 10; ++i)
            feed.notifyScannerPose(R1, T1);
    });
    worker1.join();
    pumpEventsMs(20);

    ASSERT_EQ(gotR.size(), 1u) << "QVector<double> 跨线程队列投递必须送达首帧，且同窗内节流";
    ASSERT_EQ(gotR[0].size(), 9);
    ASSERT_EQ(gotT[0].size(), 3);
    EXPECT_DOUBLE_EQ(gotT[0][0], 12.5);
    EXPECT_DOUBLE_EQ(gotT[0][1], -34.25);
    EXPECT_DOUBLE_EQ(gotT[0][2], 310.0);

    // 2. 等待超过 30ms 节流窗后，工作线程再次发送应送达第 2 帧
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    std::thread worker2([&] { feed.notifyScannerPose(R2, T2); });
    worker2.join();
    pumpEventsMs(20);
    ASSERT_EQ(gotR.size(), 2u);
    EXPECT_DOUBLE_EQ(gotR[1][1], -1.0);
    EXPECT_DOUBLE_EQ(gotT[1][2], 280.0);

    // 3. clearCache 立即复位节流窗：紧接着发送无需等 30ms 即送达
    feed.clearCache();
    std::thread worker3([&] { feed.notifyScannerPose(R1, T1); });
    worker3.join();
    pumpEventsMs(20);
    ASSERT_EQ(gotR.size(), 3u);

    // 4. 冻结态不投递；解冻且过窗后恢复
    feed.notifyFreeze(true);
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    std::thread worker4([&] { feed.notifyScannerPose(R2, T2); });
    worker4.join();
    pumpEventsMs(20);
    EXPECT_EQ(gotR.size(), 3u);

    feed.notifyFreeze(false);
    std::thread worker5([&] { feed.notifyScannerPose(R2, T2); });
    worker5.join();
    pumpEventsMs(20);
    EXPECT_EQ(gotR.size(), 4u);
}

TEST(SceneFeedPose, SwingTwistInterpolatesRollAndCompoundRotation) {
    // 场景 A：光轴不变 (+Z)，仅 up 翻转 180°（旧版 fwd-only 插值会完全卡死不转）
    const osg::Vec3d fwdZ(0, 0, 1);
    const osg::Vec3d upPos(0, 1, 0);
    const osg::Vec3d upNeg(0, -1, 0);
    osg::Vec3d midDir, midUp, endDir, endUp;
    stepOrientationSwingTwist(fwdZ, upPos, fwdZ, upNeg, 0.5, midDir, midUp);
    EXPECT_NEAR((midDir - fwdZ).length(), 0.0, 1e-6);
    EXPECT_NEAR(midUp.length(), 1.0, 1e-6);
    EXPECT_NEAR(midUp * fwdZ, 0.0, 1e-6);
    EXPECT_NEAR(std::fabs(midUp.x()), 1.0, 1e-6) << "半程应滚转至 90°（±X），而非停在 +Y";

    stepOrientationSwingTwist(fwdZ, upPos, fwdZ, upNeg, 1.0, endDir, endUp);
    EXPECT_NEAR((endDir - fwdZ).length(), 0.0, 1e-6);
    EXPECT_NEAR((endUp - upNeg).length(), 0.0, 1e-6);

    // 场景 B：复合偏航+俯仰+滚转
    osg::Vec3d fwdTgt(0.4, -0.3, 0.8660254);
    fwdTgt.normalize();
    osg::Vec3d upTgt(-0.2, -0.95, -0.1);
    upTgt -= fwdTgt * (upTgt * fwdTgt);
    upTgt.normalize();

    stepOrientationSwingTwist(fwdZ, upPos, fwdTgt, upTgt, 0.5, midDir, midUp);
    EXPECT_NEAR(midDir.length(), 1.0, 1e-6);
    EXPECT_NEAR(midUp.length(), 1.0, 1e-6);
    EXPECT_NEAR(midDir * midUp, 0.0, 1e-6);

    stepOrientationSwingTwist(fwdZ, upPos, fwdTgt, upTgt, 1.0, endDir, endUp);
    EXPECT_NEAR((endDir - fwdTgt).length(), 0.0, 1e-6);
    EXPECT_NEAR((endUp - upTgt).length(), 0.0, 1e-6);
}
