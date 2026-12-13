#include "OSGWidget.h"
#include "file_io.h"
#include "RenderSanity.h"
#include "LassoMask.h"   // 261118 P2-13：圈选多边形栅格化掩码
#ifdef JMW_BUILD_LIVE_MESH
#include "live_mesh_api.h"
#include <windows.h>
#include <GL/gl.h>
#endif

#include <chrono>
#include <cstring>
#include <atomic>
#include <cmath>
#include <thread>         // 261213 实时三角面圈选按顶点并行投影
#include <unordered_set>  // 261018 圈选删除去重（软删计数口径）
#include <cstdlib>        // 261205 getenv（JMW_LASER_SHADE 头灯着色开关）
#include <filesystem>      // 261205 config/laser_shade_off.flag（现场免环境变量开关）

#include <spdlog/spdlog.h>
#include "jmw_logging.h"

#include <osg/Geode>
#include <osg/Geometry>
#include <osg/Point>
#include <osg/PointSprite>
#include <osg/Material>
#include <osg/LightModel>
#include <osgDB/ReadFile>
#include <osg/LineWidth>
#include <osg/PolygonOffset>
#include <osg/BlendFunc>
#include <osg/Program>
#include <osg/Shader>
#include <osg/Uniform>
#include <osgText/Text>
#include <osg/ComputeBoundsVisitor>

#include <QMouseEvent>
#include <QWheelEvent>
#include <QApplication>
#include <QMessageBox>
#include <QMenu>
#include <QImage>
#include <QPainter>
#include <QFont>
#include <QOpenGLContext>

#include <algorithm>
#include <limits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <Eigen/Dense>

#include <osgUtil/CullVisitor>
#include <osgUtil/Optimizer>
#include <osgUtil/SmoothingVisitor>



OSGWidget::OSGWidget(QWidget *parent)
    : QOpenGLWidget(parent)
    , m_timer(new QTimer(this))
    , m_streamTimer(new QTimer(this))
    , m_lastMouseX(0)
    , m_lastMouseY(0)
    , m_firstMouse(true)
    , m_pcaSum(0, 0, 0)
    , m_pcaSumXX(0), m_pcaSumXY(0), m_pcaSumXZ(0)
    , m_pcaSumYY(0), m_pcaSumYZ(0), m_pcaSumZZ(0)
    , m_pcaCount(0), m_pcaTicks(0)
{
    m_root = new osg::Group();
    m_root->getOrCreateStateSet()->setMode(GL_LIGHTING, osg::StateAttribute::OFF);

    // 261120 R3-B1 帧节拍根修：PreciseTimer（Windows 1ms 分辨率路径）。缺省
    // CoarseTimer 走 SetTimer 被 15.625ms 槽量化：33ms→3 槽＝46.88ms＝21.3fps
    // 硬顶（R1 铁证：空闲 fps=7=1/(3×46.88ms) 精确吻合），扫描期 WM_TIMER 低
    // 优先级再被排队推迟到 62.5ms（17~21fps）。timer 类型是 QTimer 对象属性
    // ——stop/start（含 tryResumeRender 的 start(33)）全程保持
    m_timer->setTimerType(Qt::PreciseTimer);

    connect(m_timer, &QTimer::timeout, this, [this]() {
        // 261118 P1-9 自适应帧率（**跳帧版**）：恒定 33ms 定时器不动，空闲
        //（交互 3s / 数据 1s / 位姿 2s 窗全过）只每 kIdleFrameDiv 跳画一帧。
        // 曾用 setInterval(100) 降频——实测偶发空闲绘制冻结（p1_idle_diag1
        // frames 冻结 vs diag3 同逻辑不冻＝Qt 绘制投递层时序敏感），恒定
        // 节拍＋跳帧在 diag2/diag3 双跑验证稳定，弃 setInterval 路线。
        // 261120 R3-B1：除数常量化——Coarse 时代 33ms 实发 46.88ms，除 3＝
        // ~7fps 空闲；Precise 后真 33ms 节拍下＝10.1fps（verify A3 门 [5,12] 口径）
        ++m_dbgTimerTicks;
        const auto now = std::chrono::steady_clock::now();
        if (!m_tickHzValid) {          // 261120 R3-B1：tickHz 计时原点＝首跳
            m_tickHzT0 = now;
            m_tickHzValid = true;
        }
        const bool active =
            (now - m_lastInteractTime < std::chrono::seconds(3)) ||
            (now - m_lastFrameActivity < std::chrono::seconds(1)) ||
            (now - m_lastPoseViewTime < std::chrono::seconds(2));
        if (active || (m_dbgTimerTicks % kIdleFrameDiv) == 0)
            update();
    });
    m_timer->start(33);                 // 渲染 30fps（原 16ms≈60，降半省资源）

    connect(m_streamTimer, &QTimer::timeout, this, &OSGWidget::streamNextBatch);
}

OSGWidget::~OSGWidget()
{
    m_timer->stop();
    m_streamTimer->stop();
    if (m_streamFile.is_open())
        m_streamFile.close();
    clearLiveMesh();
}

// 261108 需求：点大小随用户体素分辨率（密度档）——voxel×6px（0.5mm→3px
// 出厂基准）。app 组合根会话启动时注入；m_cloudRoot 惰性创建先存值。
void OSGWidget::setCloudVoxelMm(double mm)
{
    m_cloudVoxelMm = mm;
    if (m_cloudRoot && mm > 0.0) {
        osg::ref_ptr<osg::Point> ps = new osg::Point;
        ps->setSize(static_cast<float>(mm * 6.0));
        m_cloudRoot->getOrCreateStateSet()->setAttribute(ps);
    }
}

void OSGWidget::setSceneData(osg::Node *node)
{
    m_root->removeChildren(0, m_root->getNumChildren());
    if (node)
        m_root->addChild(node);
}

void OSGWidget::setCenterOverlayVisible(bool visible)
{
    m_centerOverlayVisible = visible;
    if (!m_centerOverlayCamera.valid()) return;

    if (visible) {
        m_centerOverlayCamera->setNodeMask(0xffffffff);
        // 确保 camera 在 sceneRoot 中
        osg::Group* sceneRoot = m_viewer.valid() ? m_viewer->getSceneData()->asGroup() : nullptr;
        if (sceneRoot && m_centerOverlayCamera->getNumParents() == 0)
            sceneRoot->addChild(m_centerOverlayCamera.get());
    } else {
        m_centerOverlayCamera->setNodeMask(0);
        // 从场景图中彻底移除
        while (m_centerOverlayCamera->getNumParents() > 0)
            m_centerOverlayCamera->getParent(0)->removeChild(m_centerOverlayCamera.get());
    }
    printf("  setCenterOverlayVisible(%d): parents=%d\n",
           visible ? 1 : 0, m_centerOverlayCamera->getNumParents());
    noteRenderActivity();   // 261120 R3-B2：叠加层开关＝显示内容变化（空闲跳帧期当拍生效）
    update();
}

void OSGWidget::clearScene(){
    // 诊断（2026-08-31"停止后点消失"）：清场动作留痕——谁在扫描停止链上清场景
    //（261206 附带作废的待物理化下标数——跨会话残留按编号误隐藏新会话的点）
    JMW_LOG_INFO("03-OSGWidget", "[OSGWidget] clearScene 执行（场景子节点={} 被清；作废待物理化下标 {} 个）",
                 m_root->getNumChildren(), m_pendingCloudDel.size());
    m_root->removeChildren(0, m_root->getNumChildren());
    m_viewLocked = false;  // 解除视图锁定
    m_lastFitRadius = -1.0;   // 视角跟随基准复位（新会话重新首取景）
    m_lastFitTime = {};
    m_lastPoseViewTime = {};  // 261213 清场同步复位位姿跟随窗（不压制新会话首取景）
    m_userInteracting = false;  // 261114：拖拽避让旗标复位——Release 丢失（右键菜单/拖出窗）会永久卡 true，maybeAutoFrame 全程短路＝「扫描中左相机视角消失」根因
    m_streamTimer->stop();
    if (m_streamFile.is_open())
        m_streamFile.close();
    m_streamLoaded = 0;
    m_streamDone = true;
    m_streamBBoxValid = false;
    m_highlights.clear();
    m_deleteHistory.clear();
    // 261206：待物理化下标账本随场景一并作废——它按下标隐藏重推的激光点（见
    // laserRebuildChunks 尾段），撤销历史已清而账本独留时，跨会话残留会按编号误
    // 隐藏新会话的点（真机实证：⑤重置后 343 万条旧下标带进下一趟，约 46 万个点
    // 在三维视图里被误隐藏，直到关闭会话才被 forgetDeleteHistory 清掉）
    m_pendingCloudDel.clear();
    m_selectedPolylines.clear();
    // 261120 R3-B2/B-7：账本清空补全（红队升格——头文件 :168 早已承诺"清空
    // 时机：…／clearScene"但实现未清＝文档-实现背离真 bug：跨会话残留的
    // pending 下标会物理化到新会话错位点）。软删计数同清（回扣来源已随撤销
    // 账本清空，残留即跨会话虚增）；激光块表清空（撤销账本持块几何裸指针——
    // 账本已清，块对象可安全析构；旧版摘场景不析构＝visibleLaserCount 仍计
    // 已摘离块＝统计栏脏值）
    m_pendingMarkerDel.clear();
    m_pendingCloudDel.clear();
    m_laserSoftDeleted = 0;
    m_laserChunks.clear();
    clearLiveMesh();
    m_streamCamDiag = -1.0f;   // 261120 R3-B4：流式取景门复位（新加载首批必取景）
    noteRenderActivity();   // 261120 R3-B2：清场＝显示内容变化（空闲跳帧期立即 blank）
    update();
}

void OSGWidget::setCameraManipulator(osgGA::CameraManipulator *manipulator)
{
    if (m_viewer.valid())
        m_viewer->setCameraManipulator(manipulator);
}

// 视点缩放（260927 按键 View 上下文接线）：factor<1 拉近（R 键上调＝zoom in），
// >1 拉远（L 键下调）——沿当前视线平移视点保持注视点不动；经 setByMatrix 通用
// 于任意 manipulator（Trackball 无 distance API）
void OSGWidget::zoomView(double factor)
{
    osgGA::CameraManipulator* manip =
        m_viewer.valid() ? m_viewer->getCameraManipulator() : nullptr;
    if (!manip || factor <= 0.0) return;
    noteRenderActivity();   // 261118 P1-9：按键视点缩放＝相机活动
    m_camTarget.valid = false;   // 261118 P1-7：缩放＝用户接管（弃平滑目标）
    osg::Vec3d eye, center, up;
    manip->getMatrix().getLookAt(eye, center, up);
    const osg::Vec3d dir = center - eye;
    manip->setByMatrix(osg::Matrixd::lookAt(center - dir * factor, center, up));
}

void OSGWidget::home()
{
    noteRenderActivity();   // 261118 P1-9：视角复位＝相机活动
    m_camTarget.valid = false;   // 261118 P1-7：复位＝用户接管（弃平滑目标）
    if (m_viewer.valid() && m_viewer->getCameraManipulator())
        m_viewer->getCameraManipulator()->home(0);
}

// 显示远近档（261002 §3.3.2；261004 定版）：**合成滚轮事件**缩放——与鼠标
// 滑轮完全同一代码路径（TrackballManipulator 内部处理：保留旋转/平移，只沿
// 视轴缩放）。历史教训（261004 真机四轮实证，全部废除）：
//   ① home 绝对锚版——用户转视角后首换档相机跳回 home 朝向＝画面整体平移；
//   ② setByMatrix 版——Orbit 系 manipulator 距离语义不完整采纳：无响应或点云
//     左右移动；③控件内档号锚——档号持久化跨重启失步＝首按方向反（先放大再
//     缩小）；方向改由调用方按事件序列前后档差推（zoomGears 有符号档数）。
// 本 manipulator SCROLL_UP＝拉远（真机实证）——拉近须发 DOWN
void OSGWidget::setViewDistanceLadder(int idx) { (void)idx; /* 兼容壳：档号语义已废 */ }

// 显示远近按键缩放（261004 终版）：**TrackballManipulator::setDistance 直控**——
// 每档距离 ×/÷ 常数（精确互逆，来回零漂移）。历史教训（真机五轮实证，全废）：
//   ① home 绝对锚——换档跳回 home 朝向＝画面平移；② setByMatrix——Orbit 系距离
//   语义不完整＝无响应/点云横移；③滚轮合成——每刻度进出系数 0.9/1.1 非互逆
//   （0.9×1.1=0.99），一来回净漂 9%＝反复缩放点云持续向镜头移动根因；④控件内
//   档号锚——跨重启失步＝首按反向。setDistance 与 fitCloudOptimal 同款成熟路径
void OSGWidget::zoomGears(int gears) {
    if (gears == 0) return;
    noteRenderActivity();   // 261118 P1-9：键盘缩放不设交互时间戳——显式记账
    m_camTarget.valid = false;   // 261118 P1-7：缩放键＝用户接管（弃平滑目标）
    osgGA::CameraManipulator* manip =
        m_viewer.valid() ? m_viewer->getCameraManipulator() : nullptr;
    if (!manip) return;
    constexpr double kPerGear = 2.36;      // 每档缩放系数（261004 定版：×4.72 步子
                                            // 过大一按即过头真机实证；范围由档位数
                                            // 承担——梯扩 9 档后最大≈中位×31）
    if (auto* tb = dynamic_cast<osgGA::TrackballManipulator*>(manip)) {
        const double d = tb->getDistance();
        if (d <= 0.0) return;
        tb->setDistance(gears > 0 ? d / kPerGear : d * kPerGear);
        return;
    }
    // 非 Trackball 兜底：滚轮合成（本工程两处创建均 Trackball，理论不达）
    if (!m_gw || !m_gw->getEventQueue()) return;
    const osgGA::GUIEventAdapter::ScrollingMotion dir =
        gears > 0 ? osgGA::GUIEventAdapter::SCROLL_DOWN
                  : osgGA::GUIEventAdapter::SCROLL_UP;
    constexpr int kNotchesPerGear = 9;
    const int notches = (gears > 0 ? gears : -gears) * kNotchesPerGear;
    for (int i = 0; i < notches; ++i)
        m_gw->getEventQueue()->mouseScroll(dir);
}

void OSGWidget::createAxesIndicator()
{
    m_axesCamera = new osg::Camera();
    m_axesCamera->setRenderOrder(osg::Camera::POST_RENDER);
    m_axesCamera->setClearMask(GL_DEPTH_BUFFER_BIT);
    m_axesCamera->setReferenceFrame(osg::Transform::ABSOLUTE_RF);
    m_axesCamera->setViewMatrix(osg::Matrix::identity());
    m_axesCamera->setAllowEventFocus(false);
    m_axesCamera->setGraphicsContext(m_gw.get());

    int s = devicePixelRatio();
    int axesSize = 200;
    int margin = 10;
    m_axesCamera->setViewport(margin, margin, axesSize * s, axesSize * s);
    m_axesCamera->setProjectionMatrixAsOrtho(-2.5f, 2.5f, -2.5f, 2.5f, -2.5f, 2.5f);

    m_axesGroup = new osg::Group();
    m_axesGroup->getOrCreateStateSet()->setMode(GL_LIGHTING, osg::StateAttribute::OFF);
    m_axesCamera->addChild(m_axesGroup.get());

    float shaftLen = 1.2f;
    float coneR = 0.1f;
    float coneH = 0.3f;

    auto makeAxis = [&](const osg::Vec3& dir, const osg::Vec4& color, const osg::Vec3& conePos)
    {
        osg::ref_ptr<osg::Geode> geode = new osg::Geode();

        osg::ref_ptr<osg::Geometry> line = new osg::Geometry();
        osg::ref_ptr<osg::Vec3Array> verts = new osg::Vec3Array();
        verts->push_back(osg::Vec3(0, 0, 0));
        verts->push_back(dir * shaftLen);
        line->setVertexArray(verts);
        line->addPrimitiveSet(new osg::DrawArrays(GL_LINES, 0, 2));

        osg::ref_ptr<osg::Vec4Array> lc = new osg::Vec4Array();
        lc->push_back(color);
        line->setColorArray(lc, osg::Array::BIND_OVERALL);
        line->getOrCreateStateSet()->setAttribute(new osg::LineWidth(3.0f));
        geode->addDrawable(line);

        m_axesGroup->addChild(geode);

        // Build cone tip as triangle fan: tip at conePos + dir*coneH, base at conePos
        osg::ref_ptr<osg::Geometry> coneGeom = new osg::Geometry();
        osg::ref_ptr<osg::Vec3Array> cv = new osg::Vec3Array();
        osg::Vec3 tip = conePos + dir * coneH;
        cv->push_back(tip);
        int segs = 16;
        for (int i = 0; i <= segs; ++i) {
            float a = (float)i / segs * 2.0f * osg::PI;
            osg::Vec3 sideDir(dir.y() * cos(a) + dir.z() * sin(a),
                              dir.z() * cos(a) + dir.x() * sin(a),
                              dir.x() * cos(a) + dir.y() * sin(a));
            // Project sideDir onto the plane perpendicular to dir
            sideDir = sideDir - dir * (sideDir * dir);
            float len = sideDir.length();
            if (len > 1e-6f) sideDir *= coneR / len; else sideDir = osg::Vec3(0, 0, 0);
            cv->push_back(conePos + sideDir);
        }
        coneGeom->setVertexArray(cv);
        coneGeom->addPrimitiveSet(new osg::DrawArrays(GL_TRIANGLE_FAN, 0, segs + 2));
        osg::ref_ptr<osg::Vec4Array> cc = new osg::Vec4Array();
        cc->push_back(color);
        coneGeom->setColorArray(cc, osg::Array::BIND_OVERALL);
        osg::ref_ptr<osg::Geode> coneGeode = new osg::Geode();
        coneGeode->addDrawable(coneGeom);
        m_axesGroup->addChild(coneGeode);
    };

    // X: red cone at (shaftLen, 0, 0), pointing +X
    makeAxis(osg::Vec3(1, 0, 0), osg::Vec4(1, 0, 0, 1), osg::Vec3(shaftLen, 0, 0));
    // Y: green cone at (0, shaftLen, 0), pointing +Y
    makeAxis(osg::Vec3(0, 1, 0), osg::Vec4(0, 1, 0, 1), osg::Vec3(0, shaftLen, 0));
    // Z: blue cone at (0, 0, shaftLen), pointing +Z
    makeAxis(osg::Vec3(0, 0, 1), osg::Vec4(0, 0, 1, 1), osg::Vec3(0, 0, shaftLen));

    // Axis labels
    auto makeLabel = [&](const osg::Vec3& pos, const std::string& text, const osg::Vec4& color)
    {
        osg::ref_ptr<osgText::Text> label = new osgText::Text();
        label->setText(text);
        label->setCharacterSize(0.25f);
        label->setColor(color);
        label->setPosition(pos);
        label->setAlignment(osgText::Text::CENTER_CENTER);
        label->setAxisAlignment(osgText::Text::SCREEN);
        osg::ref_ptr<osg::Geode> labelGeode = new osg::Geode();
        labelGeode->addDrawable(label);
        m_axesGroup->addChild(labelGeode);
    };
    makeLabel(osg::Vec3(shaftLen + coneH + 0.2f, -0.2f, 0), "X", osg::Vec4(1, 1, 1, 1));
    makeLabel(osg::Vec3(-0.2f, shaftLen + coneH + 0.2f, 0), "Y", osg::Vec4(1, 1, 1, 1));
    makeLabel(osg::Vec3(-0.2f, 0, shaftLen + coneH + 0.2f), "Z", osg::Vec4(1, 1, 1, 1));

    osg::ref_ptr<osg::Geode> originGeode = new osg::Geode();
    osg::ref_ptr<osg::Sphere> sphere = new osg::Sphere(osg::Vec3(0, 0, 0), 0.03f);
    osg::ref_ptr<osg::ShapeDrawable> sphereDraw = new osg::ShapeDrawable(sphere);
    sphereDraw->setColor(osg::Vec4(0.2f, 0.2f, 0.2f, 1));
    originGeode->addDrawable(sphereDraw);
    m_axesGroup->addChild(originGeode);

    // Add axes camera to the scene root (which already contains m_root)
    osg::Group* sceneRoot = m_viewer->getSceneData()->asGroup();
    if (sceneRoot)
        sceneRoot->addChild(m_axesCamera.get());
}

void OSGWidget::updateAxesView()
{
    if (!m_axesCamera.valid() || !m_viewer.valid())
        return;

    osg::Matrix vm = m_viewer->getCamera()->getViewMatrix();
    vm.setTrans(0, 0, 0);
    // 诊断（2026-08-31 HUD Y 轴上下跳）：261120 R3-A5 升级为**角度门**——符号
    // 翻转≠跳变：平滑相机连续飞行中 Z 行分量过零（dot≈1）是固有噪声（baseline
    // 14 条中 11 条属此）；dot<0.9（>~25°/帧）＝离散位姿跳（双视角源打架/目标
    // 吸附/home 落位——真信号）。verify A5 的 0 门不变，判式在此收紧
    static osg::Matrix lastVm;
    static bool hasLast = false;
    static auto lastLog = std::chrono::steady_clock::now() - std::chrono::seconds(2);
    if (hasLast) {
        const bool signFlip = ((vm(2, 0) > 0) != (lastVm(2, 0) > 0)) ||
                              ((vm(2, 1) > 0) != (lastVm(2, 1) > 0));
        if (signFlip) {
            const float d2 = lastVm(2, 0) * vm(2, 0) + lastVm(2, 1) * vm(2, 1) +
                             lastVm(2, 2) * vm(2, 2);
            // 261120 R3-B5：启动豁免——GL init 后首段取景（framesDrawn<60）是
            // 合法的初次落位（默认 identity→取景位），不计跳变
            if (d2 < 0.9f && m_framesDrawn >= 60) {
                const auto now = std::chrono::steady_clock::now();
                if (now - lastLog > std::chrono::seconds(1)) {
                    lastLog = now;
                    JMW_LOG_INFO("03-OSGWidget",
                        "[OSGWidget] view Z行跳变: 前=({:.2f},{:.2f},{:.2f}) "
                        "后=({:.2f},{:.2f},{:.2f}) dot={:.2f} tgt={} src={}",
                        lastVm(2, 0), lastVm(2, 1), lastVm(2, 2),
                        vm(2, 0), vm(2, 1), vm(2, 2), d2,
                        m_camTarget.valid ? 1 : 0,
                        m_camTarget.valid ? m_camTarget.src : "none");
                }
            }
        }
    }
    lastVm = vm;
    hasLast = true;
    // 261118 P2-16：if-changed 守卫——相机静止帧（空闲多数时间）跳过
    // setViewMatrix（未变时 set 置脏触发 HUD 子树冗余重剔除）
    static osg::Matrix lastSet;
    static bool hasSet = false;
    if (!hasSet ||
        std::memcmp(lastSet.ptr(), vm.ptr(), sizeof(float) * 16) != 0) {
        m_axesCamera->setViewMatrix(vm);
        lastSet = vm;
        hasSet = true;
    }
}

namespace {
// 261017 方块点相机参数同步（每帧）：uPixPerMm（视口高/2tan(fov/2)）＋相机
// 右/上轴（世界系＝视图矩阵旋转列——行向量约定，identity 时 right=(1,0,0)）
struct SquareCamSync : public osg::NodeCallback {
    osg::Uniform *ppm, *right, *up;
    osg::Camera* cam;
    SquareCamSync(osg::Uniform* a, osg::Uniform* r, osg::Uniform* u, osg::Camera* c)
        : ppm(a), right(r), up(u), cam(c) {}
    void operator()(osg::Node* n, osg::NodeVisitor* nv) override {
        if (cam) {
            double fovY = 30.0, aspect = 1.0, zn = 1.0, zf = 1e6;
            cam->getProjectionMatrixAsPerspective(fovY, aspect, zn, zf);
            const osg::Viewport* vp = cam->getViewport();
            const float h = vp ? static_cast<float>(vp->height()) : 1080.0f;
            const double t = std::tan(fovY * 0.5 * (osg::PI / 180.0));
            if (t > 1e-6 && ppm) ppm->set(h / static_cast<float>(2.0 * t));
            const osg::Matrixd V = cam->getViewMatrix();
            if (right) right->set(osg::Vec3f(
                static_cast<float>(V(0, 0)), static_cast<float>(V(1, 0)),
                static_cast<float>(V(2, 0))));
            if (up) up->set(osg::Vec3f(
                static_cast<float>(V(0, 1)), static_cast<float>(V(1, 1)),
                static_cast<float>(V(2, 1))));
        }
        traverse(n, nv);
    }
};
// 方块点顶点着色器（每点 4 顶点＋aCorner 四角，相机朝向扩边；GL_POINTS 本机
// 恒圆点故弃点路线）：屏幕边长=√体素mm×12×相机比例/距离，钳 [5,24]px；
// uWorldSize<=0＝固定 4px（旧观感兜底）。vCorner 透传片元做软边抗锯齿
const char* kSquarePointVs =
    "uniform float uWorldSize;\n"
    "uniform float uPixPerMm;\n"
    "uniform vec3 uCamRight;\n"
    "uniform vec3 uCamUp;\n"
    // 261205 头灯着色（视线法线）：uShadeMode 0=不着色（缺省——仓库快照/导入云
    // 不挂此 uniform）、1=按「法线·视线」算明暗；uShadeAmb=环境光下限（明暗 amb..1）；
    // aNrm=逐点法线（通用属性 9；未启用/零长=(0,0,0)＝未知→该点不着色）
    "uniform float uShadeMode;\n"
    "uniform float uShadeAmb;\n"
    "attribute vec3 aNrm;\n"
    "attribute vec2 aCorner;\n"
    "varying vec2 vCorner;\n"
    "void main() {\n"
    "  vec4 world = gl_Vertex;\n"
    "  vec4 mv0 = gl_ModelViewMatrix * world;\n"
    "  float d = max(1.0, length(mv0.xyz));\n"
    "  float px = (uWorldSize > 0.0)\n"
    "      ? clamp(12.0 * sqrt(uWorldSize) * uPixPerMm / d, 5.0, 24.0)\n"
    "      : 4.0;\n"
    "  float halfW = px * d / uPixPerMm * 0.5;\n"
    "  world.xyz += (uCamRight * aCorner.x + uCamUp * aCorner.y) * halfW;\n"
    "  vCorner = aCorner;\n"
    "  gl_Position = gl_ProjectionMatrix * gl_ModelViewMatrix * world;\n"
    // 261205 头灯着色：眼空间法线 nE 与视线（眼→点）夹角——正对亮、斜视渐暗
    //（取 abs：法线朝向无关）。mv0=扩边前的点心眼空间坐标
    "  float shade = 1.0;\n"
    "  if (uShadeMode > 0.5) {\n"
    "    vec3 nE = gl_NormalMatrix * aNrm;\n"
    "    float l2 = dot(nE, nE);\n"
    "    float vl = length(mv0.xyz);\n"
    "    if (l2 > 1e-6 && vl > 1e-3) {\n"
    "      float ndv = abs(dot(nE, mv0.xyz)) / (sqrt(l2) * vl);\n"
    "      shade = uShadeAmb + (1.0 - uShadeAmb) * ndv;\n"
    "    }\n"
    "  }\n"
    "  gl_FrontColor = vec4(gl_Color.rgb * shade, gl_Color.a);\n"
    "}\n";
// 261017 方块点软边抗锯齿（片元）：角空间距边做 smoothstep 渐隐——MSAA 对该
// 路径无效（实测硬边锯齿），软边带=25% 半宽（5px 方块≈0.6px/24px≈3px 渐隐），
// 方形轮廓保留、锯齿消除；须开混合（applySquarePointState 统一设）
// 261211（沙盒 P1-8）：透明点（软删 alpha=0）首行 discard——不再走混合、不再写
// 深度（原先 alpha=0 仍写深度，会挡住其后的点＝遮挡伪象）
const char* kSquarePointFs =
    "varying vec2 vCorner;\n"
    "void main() {\n"
    "  if (gl_Color.a == 0.0) discard;\n"
    "  float m = max(abs(vCorner.x), abs(vCorner.y));\n"
    "  float a = 1.0 - smoothstep(0.75, 1.0, m);\n"
    "  gl_FragColor = vec4(gl_Color.rgb, gl_Color.a * a);\n"
    "}\n";
} // namespace

// 261017 方块点共享材质（懒建一次）：激光/仓库快照/导入云 buildCloudGeode 全部
// 走此——GL_POINTS 光栅在驱动+8x MSAA 下实测恒圆点（三轮教训），真四边形根治
void OSGWidget::applySquarePointState(osg::StateSet* ss, osg::Node* cbHost)
{
    if (!ss) return;
    if (!m_laserWorldSizeUni) {
        m_laserWorldSizeUni = new osg::Uniform("uWorldSize", m_laserPointWorldMm);
        m_laserPixPerMmUni = new osg::Uniform("uPixPerMm", 1000.0f);
        m_laserCamRightUni = new osg::Uniform(osg::Uniform::FLOAT_VEC3, "uCamRight");
        m_laserCamUpUni = new osg::Uniform(osg::Uniform::FLOAT_VEC3, "uCamUp");
    }
    if (!m_sqProg) {
        m_sqProg = new osg::Program;
        m_sqProg->addBindAttribLocation("aCorner", 8);
        m_sqProg->addBindAttribLocation("aNrm", 9);   // 261205 逐点法线（激光块绑定；其它几何不绑→常量 0）
        osg::ref_ptr<osg::Shader> vs = new osg::Shader(osg::Shader::VERTEX, kSquarePointVs);
        osg::ref_ptr<osg::Shader> fs = new osg::Shader(osg::Shader::FRAGMENT, kSquarePointFs);
        m_sqProg->addShader(vs.get());
        m_sqProg->addShader(fs.get());
    }
    ss->setAttributeAndModes(m_sqProg.get(), osg::StateAttribute::ON);
    ss->addUniform(m_laserWorldSizeUni.get());
    ss->addUniform(m_laserPixPerMmUni.get());
    ss->addUniform(m_laserCamRightUni.get());
    ss->addUniform(m_laserCamUpUni.get());
    ss->setMode(GL_LIGHTING, osg::StateAttribute::OFF);
    // 软边抗锯齿须开混合（仓库快照/导入云链原先无混合——统一在此设）
    ss->setMode(GL_BLEND, osg::StateAttribute::ON);
    osg::ref_ptr<osg::BlendFunc> bf = new osg::BlendFunc;
    bf->setFunction(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    ss->setAttributeAndModes(bf.get(), osg::StateAttribute::ON);
    if (cbHost && m_viewer)
        cbHost->addUpdateCallback(new SquareCamSync(
            m_laserPixPerMmUni.get(), m_laserCamRightUni.get(),
            m_laserCamUpUni.get(), m_viewer->getCamera()));
}

osg::ref_ptr<osg::Geode> OSGWidget::buildCloudGeode(const std::vector<osg::Vec3>& points,
                                                    const std::vector<osg::Vec4ub>* colors)
{
    // 261017 方块点：每点扩 4 顶点（QUADS＋aCorner 四角）——真四边形恒方形
    // （原 GL_POINTS 3px 在本机光栅呈圆点）。颜色改 Vec4ubArray（圈选命中/
    // 删除/高亮三路只认 ub——原 Vec4Array float 色致快照云整体圈不中删不掉，
    // 261017「只取表面删不掉任何点」根因）。分配集中于此——调用方挂场景前
    // 构建（异常可弃，旧画面不动）
    const size_t n = points.size();
    osg::ref_ptr<osg::Vec3Array> v = new osg::Vec3Array();
    osg::ref_ptr<osg::Vec4ubArray> c = new osg::Vec4ubArray();
    osg::ref_ptr<osg::Vec2Array> corners = new osg::Vec2Array();
    v->reserve(n * 4);
    c->reserve(n * 4);
    corners->reserve(n * 4);
    static const osg::Vec2 kQ[4] = {osg::Vec2(-1.f, -1.f), osg::Vec2(1.f, -1.f),
                                    osg::Vec2(1.f, 1.f), osg::Vec2(-1.f, 1.f)};
    for (size_t i = 0; i < n; ++i) {
        const osg::Vec4ub col = (colors && i < colors->size())
            ? (*colors)[i]
            : osg::Vec4ub(0, 154, 205, 255);   // 261114 杰魔点蓝——与 kLaserColor 同源（GBA 终版云/仓库快照/导入云无逐点色时的默认；原 134,206,250 系误抄网格材质色致全局优化后变色）
        for (int k = 0; k < 4; ++k) {
            v->push_back(points[i]);
            c->push_back(col);
            corners->push_back(kQ[k]);
        }
    }

    osg::ref_ptr<osg::Geometry> geom = new osg::Geometry();
    geom->setUseVertexBufferObjects(true);
    geom->setUseDisplayList(false);
    geom->setDataVariance(osg::Object::DYNAMIC);
    geom->setVertexArray(v.get());
    geom->setColorArray(c.get(), osg::Array::BIND_PER_VERTEX);
    geom->setVertexAttribArray(8 /* aCorner（addBindAttribLocation 同值）*/,
                               corners.get());
    geom->setVertexAttribBinding(8, osg::Geometry::BIND_PER_VERTEX);
    geom->addPrimitiveSet(
        new osg::DrawArrays(osg::PrimitiveSet::QUADS, 0, static_cast<int>(n * 4)));

    osg::ref_ptr<osg::Geode> geode = new osg::Geode();
    geode->addDrawable(geom.get());
    applySquarePointState(geode->getOrCreateStateSet(), geode.get());
    return geode;
}

void OSGWidget::fitCameraToRoot()
{
    // 相机定位到数据，并保留 manipulator 供旋转/缩放操作（原 loadPointCloud 尾块）
    osg::BoundingSphere bs = m_root->getBound();
    if (bs.valid() && bs.radius() > 0 && m_viewer.valid()) {
        double r = bs.radius();
        osg::Vec3d ctr(bs.center());
        osg::Vec3d eye(ctr.x(), ctr.y() - r * 3.0, ctr.z() + r * 0.5);
        osg::Vec3d up(0, 0, 1);

        double zNear = r * 0.1;
        double zFar = r * 100.0;
        const osg::GraphicsContext::Traits* traits = m_gw->getTraits();
        double aspect = static_cast<double>(traits->width) / static_cast<double>(traits->height);
        m_viewer->getCamera()->setProjectionMatrixAsPerspective(30.0, aspect, zNear, zFar);
        m_userProjection = m_viewer->getCamera()->getProjectionMatrix();

        m_viewLocked = false;
        // 261120 R3-B5：瞬时落位退役——改走平滑目标管线（τ=250ms 大跳柔化；
        // 旧版新建 manipulator＋home(0)＝单帧跳变，A5 角度门的靶点之一）
        setCameraTargetSmooth(eye, ctr, up, 250.0, "fitroot");
    }
}

void OSGWidget::fitCloudOptimal(const std::vector<osg::Vec3>& points)
{
    if (points.empty() || !m_viewer.valid() || !m_gw.valid()) return;

    // 质心＋PCA 协方差
    Eigen::Vector3d mean = Eigen::Vector3d::Zero();
    for (const auto& p : points) mean += Eigen::Vector3d(p.x(), p.y(), p.z());
    mean /= static_cast<double>(points.size());
    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    for (const auto& p : points) {
        const Eigen::Vector3d d(p.x() - mean.x(), p.y() - mean.y(), p.z() - mean.z());
        cov += d * d.transpose();
    }
    cov /= static_cast<double>(points.size());
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(cov);
    const auto& eig = solver.eigenvectors();          // 列升序：col(0)最小＝法向，col(2)最大＝面内主轴
    osg::Vec3d normal(eig.col(0)(0), eig.col(0)(1), eig.col(0)(2));
    osg::Vec3d upv(eig.col(2)(0), eig.col(2)(1), eig.col(2)(2));
    if (normal.length2() < 1e-20 || upv.length2() < 1e-20) return;
    normal.normalize();
    upv.normalize();                                  // 面内主轴⊥法向（对称阵特征向量正交）
    if (std::fabs(normal * upv) > 0.99) upv = osg::Vec3d(0, 0, 1) - normal * (normal * osg::Vec3d(0, 0, 1));

    // 包围球（相对质心）
    double r2 = 0.0;
    for (const auto& p : points) {
        const osg::Vec3d d(p.x() - mean.x(), p.y() - mean.y(), p.z() - mean.z());
        r2 = std::max(r2, static_cast<double>(d * d));
    }
    const double r = std::sqrt(r2);
    if (!(r > 0.0)) return;
    placeOptimalCamera(osg::Vec3d(mean.x(), mean.y(), mean.z()), normal, upv, r);
    JMW_LOG_INFO("03-OSGWidget", "[fitCloudOptimal] {} 点 半径{:.1f}mm（法向面视）",
                 points.size(), r);
}

void OSGWidget::placeOptimalCamera(const osg::Vec3d& ctr, const osg::Vec3d& normal,
                                   const osg::Vec3d& upv, double radiusMm)
{
    if (!m_viewer.valid() || !m_gw.valid() || !(radiusMm > 0.0)) return;
    constexpr double kVfovDeg = 30.0;
    constexpr double kPi = 3.14159265358979323846;
    const auto* traits = m_gw->getTraits();
    const double aspect = static_cast<double>(traits->width) / static_cast<double>(traits->height);
    const double halfV = kVfovDeg * 0.5 * kPi / 180.0;
    const double halfH = std::atan(std::tan(halfV) * aspect);
    const double half = std::min(halfV, halfH);
    const double dist = (radiusMm / std::sin(half)) * 1.08;

    const osg::Vec3d eye = ctr + normal * dist;      // 沿法向外退（面视主平面）

    const double zNear = std::max(dist - radiusMm, radiusMm * 1e-3) * 0.5;   // 紧致近裁剪（深度精度）
    const double zFar = (dist + radiusMm) * 10.0;
    m_viewer->getCamera()->setProjectionMatrixAsPerspective(kVfovDeg, aspect, zNear, zFar);
    m_userProjection = m_viewer->getCamera()->getProjectionMatrix();

    m_viewLocked = false;
    // 261120 R3-B5：瞬时落位退役——改走平滑目标管线（导入/流式完成取景）
    setCameraTargetSmooth(eye, ctr, upv, 250.0, "optimal");
}

void OSGWidget::loadPointCloud(const std::vector<osg::Vec3>& points)
{
    if (points.empty()) return;
    noteRenderActivity();   // 261118 P1-9：导入云＝数据活动

    osg::ref_ptr<osg::Geode> geode = buildCloudGeode(points, nullptr);
    // 261121 修「导入云藏不住」：原 geode 直接挂 m_root（无成员引用——右键
    // 三开关均管不到）；改挂 m_cloudRoot（「显示激光点」开关口径），新载换旧
    // 防叠加，创建即随开关（与 loadPointCloudWithNormals 同口径）
    if (!m_cloudRoot) {
        m_cloudRoot = new osg::Group;
        m_root->addChild(m_cloudRoot);
        m_cloudRoot->setNodeMask(m_laserVisible ? ~0u : 0u);
    }
    m_cloudRoot->removeChildren(0, m_cloudRoot->getNumChildren());
    m_cloudRoot->addChild(geode.get());
    fitCloudOptimal(points);
}

void OSGWidget::loadPointCloud(const std::vector<osg::Vec3>& points,
                                const std::vector<osg::Vec4ub>& colors)
{
    if (points.empty()) return;
    noteRenderActivity();   // 261118 P1-9：导入云＝数据活动

    osg::ref_ptr<osg::Geode> geode = buildCloudGeode(points, &colors);
    // 261121 同上：挂 m_cloudRoot（可被「显示激光点」开关隐藏）
    if (!m_cloudRoot) {
        m_cloudRoot = new osg::Group;
        m_root->addChild(m_cloudRoot);
        m_cloudRoot->setNodeMask(m_laserVisible ? ~0u : 0u);
    }
    m_cloudRoot->removeChildren(0, m_cloudRoot->getNumChildren());
    m_cloudRoot->addChild(geode.get());
    fitCloudOptimal(points);
}

// ============================================================================
// P1 摄入加固：四道闸（RenderSanity）→ 先建后换（原子替换）→ 版本记账
// （解 PointCloudBuffer 耦合 2026-09-01：快照拉取归调用方——渲染只吃
// 值类型，不再 include 06 实现类；跨层 include 挂账清账）
// ============================================================================
void OSGWidget::loadCloudSnapshot(uint64_t version,
                                  const std::vector<cv::Point3f>& points,
                                  const std::vector<cv::Vec3b>& colors) {
    // 原实现 pcb->getSnapshot 由调用方完成；sanitize 就地压缩（NaN 滤除/
    // 抽稀）——值语义下拷局部（渲染摄入 500ms 一次，拷贝可接受）
    if (points.empty()) return;
    std::vector<cv::Point3f> pts = points;
    std::vector<cv::Vec3b> cols = colors;

    // ① 净化与判定（版本短路/空/NaN/尺寸不配/包围盒/超预算抽稀）
    const auto d = Scanner::render::sanitizeSnapshot(
        pts, cols, version, m_lastIngestVersion,
        m_maxIngestPoints, m_maxIngestExtentMm);
    if (!d.accept) {
        if (std::strcmp(d.reason, "unchanged") != 0)   // 版本未变=正常静默路径
            reportFault(static_cast<int>(Scanner::render::RenderEvent::SnapshotRejected),
                        std::string("快照拒绝: ") + d.reason);
        return;                                        // 拒绝→保留现画面
    }

    // ② 先建后换：构建完整才触碰场景（构建期异常→旧画面保留，0x0302）
    osg::ref_ptr<osg::Geode> geode;
    try {
        std::vector<osg::Vec3> osgPoints;
        osgPoints.reserve(pts.size());
        for (const auto& p : pts)
            osgPoints.emplace_back(p.x, p.y, p.z);

        if (!cols.empty()) {
            std::vector<osg::Vec4ub> osgColors;
            osgColors.reserve(cols.size());
            for (const auto& c : cols)
                osgColors.emplace_back(c[0], c[1], c[2], 255);
            geode = buildCloudGeode(osgPoints, &osgColors);
        } else {
            geode = buildCloudGeode(osgPoints, nullptr);
        }
    } catch (const std::bad_alloc&) {
        reportFault(static_cast<int>(Scanner::render::RenderEvent::BuildDegraded),
                    "场景构建内存不足，保留旧画面");
        return;
    } catch (const std::exception& e) {
        reportFault(static_cast<int>(Scanner::render::RenderEvent::BuildDegraded),
                    std::string("场景构建异常，保留旧画面: ") + e.what());
        return;
    } catch (...) {
        reportFault(static_cast<int>(Scanner::render::RenderEvent::BuildDegraded),
                    "场景构建未知异常，保留旧画面");
        return;
    }

    // ③ 原子替换：仅替换点云 geode——不再 clearScene（曾把标志点几何一并
    // 清掉，与标志点信号形成"清-建-清-建"循环=标志点闪烁+双视角源（此处
    // fitCameraToRoot z-up vs setLeftCameraView -y-up）交替=HUD Y 轴上下跳
    // 的共同根因 2026-08-31）；定时器直读路径不动视角
    if (m_pcbGeode && m_pcbGeode->getNumParents() > 0)
        m_root->removeChild(m_pcbGeode.get());
    m_pcbGeode = geode;
    m_pcbGeode->setNodeMask(m_laserVisible ? ~0u : 0u);  // 261212 P15：仓库快照重载承袭激光点显隐开关，不强行蹦出点云
    // 261030 修「只隐藏部分激光点」：仓库快照层随激光开关（终版云也是激光点
    // ——关会话后 cloudTimer 灌入此层，原不吃开关）
    geode->setNodeMask(m_laserVisible ? ~0u : 0u);
    m_root->addChild(geode.get());

    m_lastIngestVersion = version;
    ++m_ingestCount;
    if (d.truncated) {
        reportFault(static_cast<int>(Scanner::render::RenderEvent::DegradeChanged),
                    "摄入点数超预算，已均匀抽稀至 " + std::to_string(d.keptCount) + " 点");
    }
}

void OSGWidget::setIngestBudget(size_t maxPoints, double maxExtentMm) {
    m_maxIngestPoints = maxPoints > 0 ? maxPoints : 1;
    m_maxIngestExtentMm = maxExtentMm > 0.0 ? maxExtentMm : 1.0e6;
    m_degradeLevel = 0;                    // 外部显式设预算＝退出自动降级阶梯
    m_overBudgetStreak = 0;
    applyLaserDisplayThinning();           // 261118 P1-6：级别复位＝显示抽稀同步还原
}

bool OSGWidget::loadTestData(int numPoints)
{
    clearScene();

    double vol = 200.0 * 100.0 * 50.0;
    double step = std::cbrt(vol / numPoints * 1.2);
    int nx = int(200.0 / step);
    int ny = int(100.0 / step);
    int nz = int(50.0 / step);
    int estimate = int(nx * ny * nz * 0.85);

    osg::ref_ptr<osg::Vec3Array> v = new osg::Vec3Array();
    osg::ref_ptr<osg::Vec4ubArray> c = new osg::Vec4ubArray();
    v->reserve(estimate);
    c->reserve(estimate);

    int written = 0;
    for (int iz = 0; iz < nz; ++iz)
    {
        float z = (iz + 0.5f) * step;
        if (z < 0.0f || z > 50.0f) continue;

        for (int iy = 0; iy < ny; ++iy)
        {
            float y = -50.0f + (iy + 0.5f) * step;
            if (y < -50.0f || y > 50.0f) continue;

            for (int ix = 0; ix < nx; ++ix)
            {
                float x = -100.0f + (ix + 0.5f) * step;
                if (x < -100.0f || x > 100.0f) continue;

                if (y > 25.0f && z > 35.0f) continue;

                float hx1 = x - 50.0f, hy1 = y - 25.0f;
                float hx2 = x + 50.0f, hy2 = y - 25.0f;
                float hx3 = x - 50.0f, hy3 = y + 25.0f;
                float hx4 = x + 50.0f, hy4 = y + 25.0f;
                float d1 = hx1 * hx1 + hy1 * hy1;
                float d2 = hx2 * hx2 + hy2 * hy2;
                float d3 = hx3 * hx3 + hy3 * hy3;
                float d4 = hx4 * hx4 + hy4 * hy4;
                if (d1 < 49.0f || d2 < 49.0f || d3 < 49.0f || d4 < 49.0f) continue;

                v->push_back(osg::Vec3(x, y, z));

                float minD = std::min({ d1, d2, d3, d4 });
                osg::Vec4ub color;
                if (minD < 81.0f)
                    color.set(220, 60, 60, 255);
                else if (y > 20.0f && z > 30.0f)
                    color.set(60, 120, 220, 255);
                else if (z < 5.0f)
                    color.set(140, 180, 140, 255);
                else
                    color.set(180, 180, 190, 255);
                c->push_back(color);

                ++written;
            }
        }
    }

    if (v->empty()) return false;

    osg::ref_ptr<osg::Geometry> geom = new osg::Geometry();
    geom->setVertexArray(v.get());
    geom->setColorArray(c.get());
    geom->setColorBinding(osg::Geometry::BIND_PER_VERTEX);
    geom->addPrimitiveSet(new osg::DrawArrays(GL_POINTS, 0, v->size()));

    osg::ref_ptr<osg::Geode> geode = new osg::Geode();
    geode->addDrawable(geom.get());
    geode->getOrCreateStateSet()->setAttribute(new osg::Point(1.0f));

    m_root->addChild(geode.get());

    osg::ComputeBoundsVisitor cbv;
    geode->accept(cbv);
    osg::BoundingBox bb = cbv.getBoundingBox();
    double diag = (bb._max - bb._min).length();
    double znear = diag * 0.001;
    double zfar = diag * 10.0;

    if (m_viewer.valid())
    {
        osg::Camera* cam = m_viewer->getCamera();
        cam->setProjectionMatrixAsPerspective(45.0,
            static_cast<double>(width() * devicePixelRatio()) /
            static_cast<double>(height() * devicePixelRatio()), znear, zfar);
        m_userProjection = cam->getProjectionMatrix();
        if (m_viewer->getCameraManipulator())
            m_viewer->getCameraManipulator()->home(0);
    }

    return true;
}

bool OSGWidget::loadTestDataFromPLY(const std::string& filepath, int numPoints)
{
    clearScene();
    m_streamTimer->stop();
    if (m_streamFile.is_open())
        m_streamFile.close();
    m_streamLoaded = 0;
    m_streamDone = false;

    m_streamFile.open(filepath, std::ios::binary);
    if (!m_streamFile.is_open())
        return false;
    m_streamFileBuf = std::vector<char>(1 << 20, '\0');          // 1MB 大缓冲：
    m_streamFile.rdbuf()->pubsetbuf(m_streamFileBuf.data(),      // 整批 read 少走 OS 页
        static_cast<std::streamsize>(m_streamFileBuf.size()));   // 调用（方案 B）

    std::string line;
    int vertexCount = 0;
    bool binaryFormat = false;
    bool headerEnd = false;

    while (std::getline(m_streamFile, line))
    {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n'))
            line.pop_back();
        if (line == "end_header") { headerEnd = true; break; }
        if (line.compare(0, 14, "element vertex") == 0)
            vertexCount = std::stoi(line.substr(15));
        if (line.find("binary_little_endian") != std::string::npos)
            binaryFormat = true;
    }
    if (!headerEnd || vertexCount <= 0 || !binaryFormat)
    {
        m_streamFile.close();
        return false;
    }

    m_streamTotal = (numPoints > 0 && numPoints < vertexCount) ? numPoints : vertexCount;
    m_streamPath = filepath;
    m_streamBatch = 50000;
    m_streamStart = std::chrono::steady_clock::now();   // 耗时打点起

    m_streamTimer->start(8);

    return true;
}

void OSGWidget::updateStreamCameraView()
{
    if (!m_viewer.valid() || !m_viewer->getCameraManipulator())
        return;

    float diag = 1.0f;
    if (m_streamBBoxValid)
        diag = (m_streamBBoxMax - m_streamBBoxMin).length();
    if (diag < 1.0f) diag = 1.0f;

    double aspect = static_cast<double>(width() * devicePixelRatio()) /
                    static_cast<double>(height() * devicePixelRatio());
    double znear = diag * 0.001;
    double zfar = diag * 10.0;
    m_viewer->getCamera()->setProjectionMatrixAsPerspective(45.0, aspect, znear, zfar);
    m_userProjection = m_viewer->getCamera()->getProjectionMatrix();

    // 261120 R3-B5：home(0)+setDistance 瞬跳退役——保向取景（保留用户当前
    // 旋转朝向，仅重定中心与距离＝流式加载中最不打扰的取景方式），走平滑
    // 目标管线（τ=250ms；A5 角度门靶点最后一处）。dist 口径同旧版：工件
    // 填满 ~85% 视口高＝diag*1.44
    {
        osgGA::TrackballManipulator* tb =
            dynamic_cast<osgGA::TrackballManipulator*>(m_viewer->getCameraManipulator());
        if (tb) {
            const osg::Vec3d bbCtr =
                (osg::Vec3d(m_streamBBoxMin) + osg::Vec3d(m_streamBBoxMax)) * 0.5;
            osg::Vec3d eye, cCur, upCur;
            tb->getMatrix().getLookAt(eye, cCur, upCur);
            osg::Vec3d fwd = cCur - eye;
            const double distCur = fwd.length();
            if (distCur > 1e-6 && upCur.length2() > 1e-12) {
                fwd /= distCur;
                setCameraTargetSmooth(bbCtr - fwd * diag * 1.44, bbCtr, upCur,
                                      250.0, "stream");
            }
        }
    }
}

void OSGWidget::adjustViewToMaxProjection()
{
    if (m_pcaCount < 10 || !m_viewer.valid() || !m_viewer->getCameraManipulator())
        return;

    double n = static_cast<double>(m_pcaCount);
    osg::Vec3 mean = m_pcaSum / static_cast<float>(n);

    double cxx = m_pcaSumXX / n - mean.x() * mean.x();
    double cxy = m_pcaSumXY / n - mean.x() * mean.y();
    double cxz = m_pcaSumXZ / n - mean.x() * mean.z();
    double cyy = m_pcaSumYY / n - mean.y() * mean.y();
    double cyz = m_pcaSumYZ / n - mean.y() * mean.z();
    double czz = m_pcaSumZZ / n - mean.z() * mean.z();

    Eigen::Matrix3d cov;
    cov << cxx, cxy, cxz,
           cxy, cyy, cyz,
           cxz, cyz, czz;

    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(cov);
    Eigen::Vector3d ev = solver.eigenvectors().col(0);
    osg::Vec3 normal(ev(0), ev(1), ev(2));
    normal.normalize();

    osgGA::TrackballManipulator* tb =
        dynamic_cast<osgGA::TrackballManipulator*>(m_viewer->getCameraManipulator());
    if (tb)
    {
        osg::Quat rot;
        rot.makeRotate(osg::Vec3(0, 0, -1), normal);
        tb->setRotation(rot);
    }
}

void OSGWidget::streamNextBatch()
{
    if (m_streamDone || !m_streamFile.is_open())
    {
        m_streamTimer->stop();
        return;
    }
    noteRenderActivity();   // 261118 P1-9：PLY 流式批次＝数据活动（长加载全程 30fps）

    int remaining = m_streamTotal - m_streamLoaded;
    int batch = std::min(m_streamBatch, remaining);

    if (batch <= 0)
    {
        m_streamFile.close();
        m_streamDone = true;
        m_streamTimer->stop();
        return;
    }

    // 批量整块读：一点 15B（3×f32 坐标+3×u8 颜色）——一次 read 拉整批到内存再解析，
    // 消除原逐字节 6 次/点的流调用（2000 万点=1.2 亿次 ifstream 调用，加载主瓶颈）
    static constexpr size_t kBytesPerPoint = 15;
    m_streamReadBuf.assign(batch * kBytesPerPoint, '\0');
    m_streamFile.read(m_streamReadBuf.data(), m_streamReadBuf.size());
    const size_t got = static_cast<size_t>(m_streamFile.gcount());
    const bool fileOk = m_streamFile.good() || got == m_streamReadBuf.size();

    osg::ref_ptr<osg::Vec3Array> v = new osg::Vec3Array();
    osg::ref_ptr<osg::Vec4ubArray> c = new osg::Vec4ubArray();
    v->reserve(batch);
    c->reserve(batch);

    osg::Vec3 batchMin(1e30f, 1e30f, 1e30f);
    osg::Vec3 batchMax(-1e30f, -1e30f, -1e30f);
    int batchCount = 0;

    const size_t nAvail = got / kBytesPerPoint;
    for (size_t i = 0; i < nAvail; ++i)
    {
        const char* p = m_streamReadBuf.data() + i * kBytesPerPoint;
        float x, y, z;
        std::memcpy(&x, p, 4);
        std::memcpy(&y, p + 4, 4);
        std::memcpy(&z, p + 8, 4);

        if (fileOk && std::isfinite(x) && std::isfinite(y) && std::isfinite(z)
            && std::fabs(x) < 1e5f && std::fabs(y) < 1e5f && std::fabs(z) < 1e5f)
        {
            v->push_back(osg::Vec3(x, y, z));
            c->push_back(osg::Vec4ub(135, 206, 250, 255));  // light blue
            if (x < batchMin.x()) batchMin.x() = x;
            if (y < batchMin.y()) batchMin.y() = y;
            if (z < batchMin.z()) batchMin.z() = z;
            if (x > batchMax.x()) batchMax.x() = x;
            if (y > batchMax.y()) batchMax.y() = y;
            if (z > batchMax.z()) batchMax.z() = z;
            batchCount++;

            m_pcaSum.x() += x;
            m_pcaSum.y() += y;
            m_pcaSum.z() += z;
            m_pcaSumXX += x * x;
            m_pcaSumXY += x * y;
            m_pcaSumXZ += x * z;
            m_pcaSumYY += y * y;
            m_pcaSumYZ += y * z;
            m_pcaSumZZ += z * z;
            m_pcaCount++;
        }
    }

    if (v->empty())
    {
        m_streamFile.close();
        m_streamDone = true;
        m_streamTimer->stop();
        return;
    }

    osg::ref_ptr<osg::Geometry> geom = new osg::Geometry();
    geom->setVertexArray(v.get());
    geom->setColorArray(c.get());
    geom->setColorBinding(osg::Geometry::BIND_PER_VERTEX);
    geom->addPrimitiveSet(new osg::DrawArrays(GL_POINTS, 0, v->size()));

    osg::ref_ptr<osg::Geode> geode = new osg::Geode();
    geode->addDrawable(geom.get());
    geode->getOrCreateStateSet()->setAttribute(new osg::Point(1.0f));

    // 批容器记账（挂 m_streamCloudRoot 而非直挂 m_root——loadedCloudPoints
    // 等离线工具经容器遍历读取；clearScene 摘除后失效自证）
    m_root->addChild(geode.get());

    m_streamLoaded += batch;



    if (m_streamBBoxValid)
    {
        if (batchMin.x() < m_streamBBoxMin.x()) m_streamBBoxMin.x() = batchMin.x();
        if (batchMin.y() < m_streamBBoxMin.y()) m_streamBBoxMin.y() = batchMin.y();
        if (batchMin.z() < m_streamBBoxMin.z()) m_streamBBoxMin.z() = batchMin.z();
        if (batchMax.x() > m_streamBBoxMax.x()) m_streamBBoxMax.x() = batchMax.x();
        if (batchMax.y() > m_streamBBoxMax.y()) m_streamBBoxMax.y() = batchMax.y();
        if (batchMax.z() > m_streamBBoxMax.z()) m_streamBBoxMax.z() = batchMax.z();
    }
    else
    {
        m_streamBBoxMin = batchMin;
        m_streamBBoxMax = batchMax;
        m_streamBBoxValid = true;
    }

    // 261120 R3-B4/F 流式相机劫持修复：原每批（8ms）updateStreamCameraView→
    // home(0)＋setDistance＝持续踩掉用户拖动视角。改仅首批（未取过景）或包围
    // 盒对角线增长 >20%（新区域显著出画；双侧带外＝缩小也放行——与
    // maybeAutoFrame 半径带同口径防"停后不回"）。完成态 PCA 最优取景不受影响
    if (m_streamBBoxValid) {
        const float diag = (m_streamBBoxMax - m_streamBBoxMin).length();
        if (m_streamCamDiag < 0.0f || diag > m_streamCamDiag * 1.2f) {
            updateStreamCameraView();
            m_streamCamDiag = diag;
        }
    }

    m_pcaTicks++;
    //if (m_pcaTicks >= 25 || m_streamDone)
    //{
    //    adjustViewToMaxProjection();
    //    m_pcaTicks = 0;
    //    m_pcaCount = 0;
    //    m_pcaSum.set(0, 0, 0);
    //    m_pcaSumXX = m_pcaSumXY = m_pcaSumXZ = 0;
    //    m_pcaSumYY = m_pcaSumYZ = m_pcaSumZZ = 0;
    //}

    emit streamProgress(m_streamLoaded, m_streamTotal);

    if (m_streamLoaded >= m_streamTotal)
    {
        m_streamFile.close();
        m_streamDone = true;
        m_streamTimer->stop();
        // 加载耗时打点（性能口径：批读优化后 2000 万点目标 <10s）
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - m_streamStart).count();
        JMW_LOG_INFO("03-OSGWidget", "[OSGWidget] PLY 流式加载完成: {} 点 / {} ms（{} 点/秒）",
                     m_streamLoaded, ms,
                     ms > 0 ? static_cast<long long>(m_streamLoaded) * 1000 / ms : 0);
        // 最优取景（2026-09-05）：PCA 累计器（质心/协方差）＋包围盒角半径——
        // 与 fitCloudOptimal 同一落位（流式路径原先只转朝向不配距离/居中）
        if (m_pcaCount > 3 && m_streamBBoxValid) {
            const osg::Vec3d meanV = m_pcaSum / static_cast<double>(m_pcaCount);   // m_pcaSum=osg::Vec3d
            const double mx = meanV.x(), my = meanV.y(), mz = meanV.z();
            const double n = static_cast<double>(m_pcaCount);
            Eigen::Matrix3d cov;
            cov << m_pcaSumXX / n - mx * mx,
                   m_pcaSumXY / n - mx * my,
                   m_pcaSumXZ / n - mx * mz,
                   m_pcaSumXY / n - mx * my,
                   m_pcaSumYY / n - my * my,
                   m_pcaSumYZ / n - my * mz,
                   m_pcaSumXZ / n - mx * mz,
                   m_pcaSumYZ / n - my * mz,
                   m_pcaSumZZ / n - mz * mz;
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(cov);
            const auto& eig = solver.eigenvectors();
            osg::Vec3d normal(eig.col(0)(0), eig.col(0)(1), eig.col(0)(2));
            osg::Vec3d upv(eig.col(2)(0), eig.col(2)(1), eig.col(2)(2));
            normal.normalize();
            upv.normalize();
            if (std::fabs(normal * upv) > 0.99)
                upv = osg::Vec3d(0, 0, 1) - normal * (normal * osg::Vec3d(0, 0, 1));
            // 包围半径：bbox 角点到质心最大距离（对角近似）
            double r2 = 0.0;
            const osg::Vec3d ctrMean(mx, my, mz);
            for (int cx = 0; cx < 2; ++cx)
                for (int cy = 0; cy < 2; ++cy)
                    for (int cz = 0; cz < 2; ++cz) {
                        const osg::Vec3d corner(
                            cx ? static_cast<double>(m_streamBBoxMax.x()) : static_cast<double>(m_streamBBoxMin.x()),
                            cy ? static_cast<double>(m_streamBBoxMax.y()) : static_cast<double>(m_streamBBoxMin.y()),
                            cz ? static_cast<double>(m_streamBBoxMax.z()) : static_cast<double>(m_streamBBoxMin.z()));
                        const osg::Vec3d d = corner - ctrMean;
                        r2 = std::max(r2, static_cast<double>(d * d));
                    }
            placeOptimalCamera(ctrMean, normal, upv, std::sqrt(r2));
            JMW_LOG_INFO("03-OSGWidget", "[流式完成·最优取景] 半径{:.1f}mm", std::sqrt(r2));
        }
    }
}

void OSGWidget::initializeGL()
{
    m_viewer = new osgViewer::Viewer();
    m_viewer->setThreadingModel(osgViewer::Viewer::SingleThreaded);

    int w = width() * devicePixelRatio();
    int h = height() * devicePixelRatio();

    osg::ref_ptr<osg::Camera> camera = new osg::Camera();
    camera->setViewport(0, 0, w, h);
    camera->setProjectionMatrixAsPerspective(45.0,
        static_cast<double>(w) / static_cast<double>(h), 1.0, 10000.0);
    m_userProjection = camera->getProjectionMatrix();
    camera->setClearColor(osg::Vec4(0.89f, 0.89f, 0.89f, 1.0f));   // 261114 对齐 1.jpg 浅白背景（原中灰 0.412——同时对比令同色 mesh 显浅）

    m_gw = new osgViewer::GraphicsWindowEmbedded(0, 0, w, h);
    camera->setGraphicsContext(m_gw.get());

    m_viewer->setCamera(camera.get());

    osg::ref_ptr<osg::Group> sceneRoot = new osg::Group();
    sceneRoot->getOrCreateStateSet()->setMode(GL_LIGHTING, osg::StateAttribute::OFF);
    sceneRoot->addChild(m_root.get());
    m_viewer->setSceneData(sceneRoot.get());

    // 背景垂直渐变（261114 一轮·已废弃改清色方案）：PRE_RENDER 子相机方案存在
    // 被主相机清屏覆盖的疑点，弃用——背景由 setClearColor 直接给浅白 0.89。

    osgGA::TrackballManipulator* manip = new osgGA::TrackballManipulator();
    manip->setAllowThrow(false);
    m_viewer->setCameraManipulator(manip);

    createAxesIndicator();
    // createCenterOverlay();  // 暂时禁用 center.png 背景叠加

    // CullCallback captures the EXACT rendering matrices for hit-testing
    m_hitTestCallback = new HitTestCullCallback(
        &m_capturedMVP, &m_camProjAfterFrame, &m_camViewAfterFrame);
    m_viewer->getCamera()->addCullCallback(m_hitTestCallback.get());
}

void OSGWidget::resizeGL(int w, int h)
{
    int s = devicePixelRatio();
    qDebug("3D viewport size: %d x %d", w * s, h * s);
    m_gw->resized(0, 0, w * s, h * s);
    m_viewer->getCamera()->setViewport(0, 0, w * s, h * s);

    // 保持当前投影的 fov/near/far，仅更新 aspect（避免旋转操作时 resize 重置视角）
    {
        double fov, aspect, zNear, zFar;
        m_userProjection.getPerspective(fov, aspect, zNear, zFar);
        aspect = static_cast<double>(w * s) / static_cast<double>(h * s);
        m_viewer->getCamera()->setProjectionMatrixAsPerspective(fov, aspect, zNear, zFar);
        m_userProjection = m_viewer->getCamera()->getProjectionMatrix();
    }

    if (m_axesCamera.valid())
    {
        int axesSize = 200;
        int margin = 10;
        m_axesCamera->setViewport(margin, margin, axesSize * s, axesSize * s);
        m_axesCamera->setProjectionMatrixAsOrtho(-2.5f, 2.5f, -2.5f, 2.5f, -2.5f, 2.5f);
    }

    // createCenterOverlay();
}

void OSGWidget::paintGL()
{
    if (!m_viewer.valid())
        return;
    if (m_renderSuspended)
        return;                          // 挂起态：不画，保留末帧（timer 已停）

    // 261120 R3-B1 帧间隔直方图：量 paint **到达间隔**（定时器节拍＋事件循环
    // 排队＋合成阻塞全在内——frameMs 只量 frame() 内部，看不到节拍缺口）。
    // 时间戳取 paintGL 最前（红队定序：flush/矩阵恢复等成本归下一帧 delta＝
    // 真实节拍）；>1000ms 离群（挂起恢复/长冻结）不入桶；首帧只置锚
    {
        const auto paintNow = std::chrono::steady_clock::now();
        if (m_hasLastPaint) {
            const double dms = std::chrono::duration<double, std::milli>(
                                   paintNow - m_lastPaintClock).count();
            if (dms < 1000.0) {
                uint32_t b = 0;
                if (dms >= 50.0)       b = 3;
                else if (dms >= 34.0)  b = 2;
                else if (dms >= 20.0)  b = 1;
                ++m_frameDeltaHist[b];
            }
        }
        m_lastPaintClock = paintNow;
        m_hasLastPaint = true;
    }

    if (m_gw.valid())
        m_gw->makeCurrent();

    // 261120 R3-B2/B-5：套索几何合帧 flush——拖拽中多点并入一拍（OSG 数组无
    // 局部 dirty，整幅重传上界≈几千顶点×12B；每渲染拍 ≤1 次；位置在直方图
    // 时间戳之后＝红队定序，flush 成本归下一帧 delta）
    if (m_lassoGeomDirty) {
        m_lassoGeomDirty = false;
        if (m_lassoVerts.valid() && m_lassoDrawArrays.valid()) {
            m_lassoVerts->dirty();
            m_lassoDrawArrays->setCount(static_cast<int>(m_lassoVerts->size()));
        }
    }

    // 恢复投影矩阵（OSG 内部可能在 frame() 中修改）——if-changed 守卫
    //（261120 P2-16 重做：Camera 投影为 Matrixf，memcmp float×16 同型比较）
    if (std::memcmp(m_viewer->getCamera()->getProjectionMatrix().ptr(),
                    m_userProjection.ptr(), sizeof(float) * 16) != 0)
        m_viewer->getCamera()->setProjectionMatrix(m_userProjection);

    // 恢复锁定的视图矩阵
    if (m_viewLocked)
        m_viewer->getCamera()->setViewMatrix(m_userView);

    stepSmoothCamera();   // 261118 P1-7：目标制相机帧级插值（frame() 前落位）

    updateAxesView();

    // P1 渲染护栏：渲染无权弄死 App——frame() 异常→挂起循环＋上报，Qt 事件循环存活
    // P2.2 帧耗时探针：连续 5 帧 >50ms → 预算降一级自动抽稀（0x0311）
    const auto t0 = std::chrono::steady_clock::now();
    try {
        m_viewer->frame();
        ++m_framesDrawn;

        // Capture matrices that OSG actually used for this frame
        m_camViewAfterFrame = m_viewer->getCamera()->getViewMatrix();
        m_camProjAfterFrame = m_viewer->getCamera()->getProjectionMatrix();
    } catch (const std::exception& e) {
        suspendRender(std::string("渲染帧异常: ") + e.what());
    } catch (...) {
        suspendRender("渲染帧未知异常");
    }
    m_lastFrameMs = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
    if (m_lastFrameMs > 50.0) {
        if (++m_overBudgetStreak >= 5 && m_degradeLevel < 3) {
            ++m_degradeLevel;
            m_overBudgetStreak = 0;
            m_goodFrameStreak = 0;
            m_maxIngestPoints = kDegradeBudgets[m_degradeLevel];
            applyLaserDisplayThinning();   // 261118 P1-6：降级立即作用于已上屏几何
            reportFault(static_cast<int>(Scanner::render::RenderEvent::FrameOverbudget),
                        "渲染连续超 50ms，摄入预算降级至 level " +
                            std::to_string(m_degradeLevel));
        }
    } else {
        m_overBudgetStreak = 0;
        // 261118 P1-6 降级自愈（强迟滞防振荡）：连续 150 帧低耗时（<25ms，
        // 30fps 下 5s）逐级回落——预算与显示抽稀同步还原
        if (m_degradeLevel > 0) {
            if (++m_goodFrameStreak >= 150) {
                --m_degradeLevel;
                m_goodFrameStreak = 0;
                m_maxIngestPoints = kDegradeBudgets[m_degradeLevel];
                applyLaserDisplayThinning();
                reportFault(static_cast<int>(Scanner::render::RenderEvent::DegradeChanged),
                            "帧耗时持续达标，降级回落至 level " +
                                std::to_string(m_degradeLevel));
            }
        } else {
            m_goodFrameStreak = 0;
        }
    }

    // 261118 P1-9 自适应帧率（跳帧版）：决策移至渲染定时器 lambda（见 ctor）——
    // paintGL 不再改定时器（setInterval 降频路线实测偶发空闲绘制冻结，弃）
}

// ============================================================================
// P1 渲染加固实现件
// ============================================================================
const size_t OSGWidget::kDegradeBudgets[4] = {
    size_t{8} << 20,   // level 0：8M（默认）
    size_t{4} << 20,   // level 1：4M
    size_t{1} << 20,   // level 2：1M
    size_t{256} << 10, // level 3：256K
};

OSGWidget::RenderStats OSGWidget::renderStats() const {
    RenderStats s;
    s.framesDrawn = m_framesDrawn;
    s.ingestCount = m_ingestCount;
    s.lastFrameMs = m_lastFrameMs;
    s.degradeLevel = m_degradeLevel;
    s.suspended = m_renderSuspended;
    s.frameDeltaHist = m_frameDeltaHist;   // 261120 R3-B1：直方图快照（清零权在打印方）
    return s;
}

void OSGWidget::reportFault(int code, const std::string& msg)
{
    if (m_faultSink)
        m_faultSink(code, msg);          // app 装配桥接（EventBus/日志）
    else
        qWarning("[OSGWidget] render event 0x%04X: %s", code, msg.c_str());
}

void OSGWidget::suspendRender(const std::string& why)
{
    if (m_renderSuspended) return;       // 幂等（只报首个异常）
    m_renderSuspended = true;
    m_timer->stop();
    reportFault(static_cast<int>(Scanner::render::RenderEvent::RenderSuspended),
                why + "（循环已挂起，UI 存活；tryResumeRender 可恢复）");
}

bool OSGWidget::tryResumeRender()
{
    if (!m_renderSuspended) return true;
    m_renderSuspended = false;
    m_timer->start(33);            // 与 ctor 同节拍（跳帧决策在定时器 lambda 内）
    reportFault(static_cast<int>(Scanner::render::RenderEvent::RenderResumed),
                "渲染循环恢复");
    return true;
}

// 261118 P1-6 显示级抽稀：降级**立即**作用于已上屏几何——每块 DrawArrays 只画
// 前 pts>>L 个点（块＝扫描时序段，跨块合观均匀；瞬时生效/瞬时可逆——count
// 恒可由 ch.pts 无损复原）。旧机制只砍未来摄入预算，已上屏的点一个不少＝
// 降级"无感"的设计缺口。快照层（终版云）同式（m_pcbShownPts 建块记账）。
// 已知边界：圈选命中遍历完整顶点数组——抽稀期被隐藏点仍可被圈中（降级为
// 过载应急态，通常不与编辑并存，接受；导入云不抽稀——无记账层）
void OSGWidget::applyLaserDisplayThinning()
{
    const unsigned shift = static_cast<unsigned>(m_degradeLevel);
    for (auto& ch : m_laserChunks) {
        if (auto* da = dynamic_cast<osg::DrawArrays*>(ch.geom->getPrimitiveSet(0)))
            da->setCount(static_cast<int>((ch.pts >> shift) * 4));
    }
    if (m_pcbGeode.valid() && m_pcbShownPts > 0) {
        if (osg::Geode* g = m_pcbGeode->asGeode()) {
            if (g->getNumDrawables() > 0)
                if (osg::Geometry* geom = g->getDrawable(0)->asGeometry())
                    if (auto* da = dynamic_cast<osg::DrawArrays*>(geom->getPrimitiveSet(0)))
                        da->setCount(static_cast<int>((m_pcbShownPts >> shift) * 4));
        }
    }
    noteRenderActivity();   // 显示内容变化＝需要重画
}

void OSGWidget::mouseMoveEvent(QMouseEvent *event)
{
    if (m_lassoMode)
    {
        // 套索手绘：按住左键拖拽连续加点（≥2.5px 去抖——鼠标事件高频抖动/过密，
        // 降噪＋限制点密度：命中测试与几何刷新的代价受控；平滑在闭合时另行割角处理）
        if (m_lassoDragging && m_lassoToolType == LassoTool::Lasso)
        {
            const QPointF p = event->pos();
            if (!m_hasLassoWidgetPos ||
                (p - m_lastLassoWidgetPos).manhattanLength() >= 2.5)
            {
                m_lastLassoWidgetPos = p;
                m_hasLassoWidgetPos = true;
                addLassoPoint(p.x(), p.y());
            }
        }
        return;
    }
    if ((event->buttons() & Qt::RightButton) &&
        (event->globalPos() - m_rightPressGlobalPos).manhattanLength() > 6)
        m_suppressContextMenu = true;       // 右键拖拽＝平移视角，松开不弹菜单
    if (event->buttons() != Qt::NoButton)
        m_lastInteractTime = std::chrono::steady_clock::now();   // 真拖拽中持续刷新（避让时间窗）
    if (!m_gw.valid()) return;
    float x = event->pos().x();
    float y = event->pos().y();

    if (m_firstMouse)
    {
        m_lastMouseX = x;
        m_lastMouseY = y;
        m_firstMouse = false;
    }

    m_lastMouseX = x;
    m_lastMouseY = y;

    // 261120 R3-B2/B4：事件坐标→物理像素（resizeGL 的 gw 窗口域为 w*dpr——高
    // DPI 下逻辑坐标小于窗口域，旋转/平移锚点与缩放中心偏移）。m_lastMouseX/Y
    // 为内部逻辑坐标记录，保持不乘
    const qreal dpr = devicePixelRatioF();
    m_gw->getEventQueue()->mouseMotion(static_cast<float>(x * dpr),
                                       static_cast<float>(y * dpr));
}

void OSGWidget::mousePressEvent(QMouseEvent *event)
{
    m_userInteracting = true;              // 视角跟随避让（Release 复位；超时自愈见 maybeAutoFrame）
    m_lastInteractTime = std::chrono::steady_clock::now();
    m_camTarget.valid = false;             // 261118 P1-7：用户按下＝弃平滑目标接管
    if (m_lassoMode)
    {
        if (event->button() == Qt::LeftButton)
        {
            if (m_lassoToolType == LassoTool::Lasso)
            {
                // 套索：按下开始手绘，拖拽连续加点，Release 自动闭合
                m_lassoDragging = true;
                m_lastLassoWidgetPos = event->pos();
                m_hasLassoWidgetPos = true;
                addLassoPoint(event->pos().x(), event->pos().y());
            }
            else
            {
                // 多段线：逐点落子
                addLassoPoint(event->pos().x(), event->pos().y());
            }
        }
        else if (event->button() == Qt::RightButton) {
            m_suppressContextMenu = true;   // 圈选右键＝闭合多段线，松开不弹菜单
            closeLasso();
        }
        return;
    }
    if (event->button() == Qt::RightButton) {
        m_rightPressGlobalPos = event->globalPos();
        m_suppressContextMenu = false;      // 右键按下记账（Move 拖拽阈值判定）
    }
    if (!m_gw.valid()) return;
    m_firstMouse = true;
    unsigned int button = Qt::LeftButton;
    if (event->button() == Qt::MidButton)     button = osgGA::GUIEventAdapter::MIDDLE_MOUSE_BUTTON;
    else if (event->button() == Qt::RightButton) button = osgGA::GUIEventAdapter::RIGHT_MOUSE_BUTTON;
    else                                          button = osgGA::GUIEventAdapter::LEFT_MOUSE_BUTTON;

    // 261120 R3-B2/B4：DPI 口径（×dpr 对齐 gw 物理像素域）＋即时上屏（消除
    // 空闲跳帧态最坏 3 拍的首帧延迟——Qt update 自并聚无重绘风暴）
    const qreal dpr = devicePixelRatioF();
    m_gw->getEventQueue()->mouseButtonPress(
        static_cast<float>(event->pos().x() * dpr),
        static_cast<float>(event->pos().y() * dpr), button);
    update();
}

void OSGWidget::mouseReleaseEvent(QMouseEvent *event)
{
    m_userInteracting = false;             // 视角跟随恢复（Press 置位处）
    if (m_lassoMode)
    {
        // 套索：松开左键＝自动闭合圈选（拖拽手绘结束）
        if (event->button() == Qt::LeftButton && m_lassoDragging &&
            m_lassoToolType == LassoTool::Lasso)
        {
            m_lassoDragging = false;
            closeLasso();
        }
        return;
    }
    if (!m_gw.valid()) return;
    unsigned int button = Qt::LeftButton;
    if (event->button() == Qt::MidButton)     button = osgGA::GUIEventAdapter::MIDDLE_MOUSE_BUTTON;
    else if (event->button() == Qt::RightButton) button = osgGA::GUIEventAdapter::RIGHT_MOUSE_BUTTON;
    else                                          button = osgGA::GUIEventAdapter::LEFT_MOUSE_BUTTON;

    const qreal dpr = devicePixelRatioF();   // 261120 R3-B2/B4：DPI 口径
    m_gw->getEventQueue()->mouseButtonRelease(
        static_cast<float>(event->pos().x() * dpr),
        static_cast<float>(event->pos().y() * dpr), button);
}

void OSGWidget::mouseDoubleClickEvent(QMouseEvent *event)
{
    if (m_lassoMode)
    {
        closeLasso();                       // 双击闭合（多段线工具口径，2026-09-05）
        return;
    }
    if (!m_gw.valid()) return;
    const qreal dpr = devicePixelRatioF();   // 261120 R3-B2/B4：DPI 口径
    m_gw->getEventQueue()->mouseDoubleButtonPress(
        static_cast<float>(event->pos().x() * dpr),
        static_cast<float>(event->pos().y() * dpr),
        osgGA::GUIEventAdapter::LEFT_MOUSE_BUTTON);
}

void OSGWidget::wheelEvent(QWheelEvent *event)
{
    if (m_lassoMode)
        return;
    if (!m_gw.valid()) return;
    noteRenderActivity();   // 261118 P1-9：滚轮不设交互时间戳——显式记账
    m_camTarget.valid = false;   // 261118 P1-7：滚轮＝用户接管（弃平滑目标）
    int delta = event->angleDelta().y();
    m_gw->getEventQueue()->mouseScroll(
        delta > 0 ? osgGA::GUIEventAdapter::SCROLL_UP : osgGA::GUIEventAdapter::SCROLL_DOWN);
    update();   // 261120 R3-B2：滚轮即时上屏（记账保后续拍，直调保首拍）
}

// ============================================================================
// 右键菜单：显示/隐藏标志点、激光点（NodeMask 开关；右键拖拽平移/圈选闭合不弹）
// ============================================================================
void OSGWidget::contextMenuEvent(QContextMenuEvent *event)
{
    if (m_lassoMode || m_suppressContextMenu) {
        m_suppressContextMenu = false;
        return;
    }

    QMenu menu(this);
    QAction* actMarkers = menu.addAction(QStringLiteral("显示标志点"));
    actMarkers->setCheckable(true);
    actMarkers->setChecked(m_markersVisible);
    QAction* actLaser = menu.addAction(QStringLiteral("显示激光点"));
    actLaser->setCheckable(true);
    actLaser->setChecked(m_laserVisible);
    // 261121 网格开关（后处理回显/导入网格/实时三角面的显隐；无网格时置灰）
    QAction* actMesh = menu.addAction(QStringLiteral("显示mesh"));
    actMesh->setCheckable(true);
    actMesh->setChecked(m_meshVisible);
    actMesh->setEnabled(m_meshGeode.valid() || m_liveMeshGeode.valid());

    QAction* chosen = menu.exec(event->globalPos());
    if (chosen == actMarkers)
        setMarkerPointsVisible(actMarkers->isChecked());
    else if (chosen == actLaser)
        setLaserPointsVisible(actLaser->isChecked());
    else if (chosen == actMesh)
        setMeshVisible(actMesh->isChecked());
}

void OSGWidget::setMarkerPointsVisible(bool visible)
{
    m_markersVisible = visible;
    if (m_markerRoot.valid())
        m_markerRoot->setNodeMask(visible ? ~0u : 0u);
    update();
}

// 261121 网格显示开关（右键菜单；NodeMask 0=隐藏；261212 同步控制实时三角面与成品网格）
void OSGWidget::setMeshVisible(bool visible)
{
    m_meshVisible = visible;
    if (m_meshGeode.valid())
        m_meshGeode->setNodeMask(visible ? ~0u : 0u);
    if (m_liveMeshGeode.valid())
        m_liveMeshGeode->setNodeMask(visible ? ~0u : 0u);
    noteRenderActivity();
    update();
}

void OSGWidget::setLaserPointsVisible(bool visible)
{
    m_laserVisible = visible;
    if (m_laserRoot.valid())
        m_laserRoot->setNodeMask(visible ? ~0u : 0u);
    // 261030 修「只隐藏了部分激光点」：激光来源共三层几何——①扫描会话层
    // （m_laserRoot）②仓库快照层（m_pcbGeode——关会话后 cloudTimer 灌终版云）
    // ③导入云层（m_cloudRoot）。原只切①——快照层原样露出＝"只隐藏了部分"
    if (m_pcbGeode.valid())
        m_pcbGeode->setNodeMask(visible ? ~0u : 0u);
    if (m_cloudRoot.valid())
        m_cloudRoot->setNodeMask(visible ? ~0u : 0u);
    update();
}

// ---- Lasso / Polyline selection ----

void OSGWidget::enterLassoDeleteMode(LassoTool tool)
{
    m_lassoDeleteMode = true;
    enterLassoMode(tool);                  // 260920 套索：工具栏区分 套索(Lasso)/多段线(Polyline)
}

void OSGWidget::enterLassoMode(LassoTool tool)
{
    clearHighlight();
    m_lassoMode = true;
    // 261212 P11 选 B：编辑/删除时保持显示当前三角面（绝不蹦出点云），圈选直接隐藏相关三角面
    m_lassoToolType = tool;                   // Polyline=逐点落子 / Lasso=按住拖拽
    m_lassoDragging = false;
    m_hasLassoWidgetPos = false;
    m_lassoPoints = new osg::Vec2Array();
    m_lassoSmoothCtl = -1;       // 261120 R3-B2/B-5：增量态复位（新圈选退全量）
    m_lassoGeomDirty = false;
    m_selectedPolylines.clear();

    m_lassoCamera = new osg::Camera();
    m_lassoCamera->setRenderOrder(osg::Camera::POST_RENDER, 5);
    m_lassoCamera->setClearMask(GL_DEPTH_BUFFER_BIT);
    m_lassoCamera->setReferenceFrame(osg::Transform::ABSOLUTE_RF);
    m_lassoCamera->setViewMatrix(osg::Matrix::identity());
    m_lassoCamera->setAllowEventFocus(false);
    m_lassoCamera->setGraphicsContext(m_gw.get());

    int s = devicePixelRatio();
    int vpw = width() * s;
    int vph = height() * s;
    m_lassoCamera->setViewport(0, 0, vpw, vph);
    m_lassoCamera->setProjectionMatrixAsOrtho2D(-vpw * 0.5f, vpw * 0.5f, -vph * 0.5f, vph * 0.5f);
    m_lassoCamera->getOrCreateStateSet()->setMode(GL_LIGHTING, osg::StateAttribute::OFF);

    m_lassoVerts = new osg::Vec3Array();
    m_lassoGeom = new osg::Geometry();
    // 261211：逐帧更新的几何——关显示列表、开顶点缓冲（规则与依据见 RenderSanity.h
    // DynamicGeomPolicy）。OSG 新建的几何缺省走显示列表：首帧编译后只回放，套索加点
    // 只给数组标脏、改 count 不会重编译＝线画不出（261118 沙盒「合帧刷新」的回归；
    // 旧版靠每点 addPrimitiveSet 的副作用才画得出）
    {
        const Scanner::render::DynamicGeomPolicy policy = Scanner::render::dynamicUpdateGeomPolicy();
        m_lassoGeom->setUseDisplayList(policy.useDisplayList);
        m_lassoGeom->setUseVertexBufferObjects(policy.useVertexBufferObjects);
        if (!Scanner::render::dynamicGeomUpdatable(m_lassoGeom->getUseDisplayList(),
                                                   m_lassoGeom->getUseVertexBufferObjects()))
            JMW_LOG_ERROR("03-OSGWidget",
                "[OSGWidget] 套索几何渲染方式不可逐帧更新（显示列表未关）——圈选线将不显示");
    }
    m_lassoGeom->setVertexArray(m_lassoVerts);

    osg::ref_ptr<osg::Vec4Array> colors = new osg::Vec4Array();
    colors->push_back(osg::Vec4(0.0f, 1.0f, 0.0f, 1.0f));
    m_lassoGeom->setColorArray(colors, osg::Array::BIND_OVERALL);

    m_lassoDrawArrays = new osg::DrawArrays(GL_LINE_STRIP, 0, 0);
    m_lassoGeom->addPrimitiveSet(m_lassoDrawArrays);

    osg::ref_ptr<osg::Geode> geode = new osg::Geode();
    geode->addDrawable(m_lassoGeom);
    geode->getOrCreateStateSet()->setAttribute(new osg::LineWidth(3.0f));
    m_lassoCamera->addChild(geode);

    osg::Group* sceneRoot = m_viewer->getSceneData()->asGroup();
    if (sceneRoot)
        sceneRoot->addChild(m_lassoCamera.get());
}

void OSGWidget::deleteSelectedPoints()
{
    noteRenderActivity();   // 261118 P1-9：删除（工具栏/快捷键触发，不经 GL 件鼠标）
    if (m_highlights.empty())
        return;

    for (auto& entry : m_highlights)
    {
        pushDeleteUndo(entry.geom, entry.indices, entry.originalColors);

        osg::Vec4ubArray* colors = dynamic_cast<osg::Vec4ubArray*>(
            entry.geom->getColorArray());
        if (!colors) continue;

        for (unsigned int vi : entry.indices)
        {
            if (vi < colors->size())
                (*colors)[vi] = osg::Vec4ub(0, 0, 0, 0);
        }
        colors->dirty();
        entry.geom->setColorArray(colors);

        osg::StateSet* ss = entry.geom->getOrCreateStateSet();
        ss->setMode(GL_BLEND, osg::StateAttribute::ON);
        osg::ref_ptr<osg::BlendFunc> bf = new osg::BlendFunc();
        bf->setFunction(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        ss->setAttribute(bf);
    }

    clearHighlight();
    m_selectedPolylines.clear();
}

void OSGWidget::exitLassoMode()
{
    m_lassoMode = false;
    m_lassoDragging = false;
    if (m_lassoPoints.valid())
        m_lassoPoints->clear();

    if (m_lassoCamera.valid())
    {
        osg::Group* sceneRoot = m_viewer->getSceneData()->asGroup();
        if (sceneRoot)
            sceneRoot->removeChild(m_lassoCamera.get());
        m_lassoCamera = nullptr;
    }
    m_lassoGeom = nullptr;
    m_lassoVerts = nullptr;
    m_lassoDrawArrays = nullptr;
}

void OSGWidget::addLassoPoint(float mx, float my)
{
    int s = devicePixelRatio();
    int vpw = width() * s;
    int vph = height() * s;

    float sx = mx * s - vpw * 0.5f;
    float sy = vph * 0.5f - my * s;

    m_lassoPoints->push_back(osg::Vec2(sx, sy));
    updateLassoGeometry();

    if (m_lassoPoints->size() > 2 && m_lassoToolType == LassoTool::Polyline)
    {
        const osg::Vec2& first = m_lassoPoints->front();
        float dx = sx - first.x();
        float dy = sy - first.y();
        if (dx * dx + dy * dy < 100.0f)
        {
            closeLasso();
            return;
        }
    }
}

void OSGWidget::debugValidateProjection()
{
    if (!m_viewer.valid()) return;

    osg::Matrix P = m_userProjection;
    osg::Matrix V = m_viewer->getCamera()->getViewMatrix();
    osg::Matrix iV = osg::Matrix::inverse(V);
    osg::Matrix captured = m_capturedMVP;

    int vpw = m_hitTestVpw > 0 ? m_hitTestVpw : (width() * devicePixelRatio());
    int vph = m_hitTestVph > 0 ? m_hitTestVph : (height() * devicePixelRatio());

    // Compare V with manipulator matrices
    osgGA::TrackballManipulator* tb =
        dynamic_cast<osgGA::TrackballManipulator*>(m_viewer->getCameraManipulator());
    osg::Matrix manipMat, manipInv;
    if (tb) { manipMat = tb->getMatrix(); manipInv = tb->getInverseMatrix(); }

    double diffInv = 0, diffMat = 0;
    for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) {
        diffInv += fabs(V(r,c) - manipInv(r,c));
        diffMat += fabs(V(r,c) - manipMat(r,c));
    }

    // Find a sample point
    osg::Vec3 sample(0,0,0);
    bool found = false;
    for (unsigned int ci = 0; ci < m_root->getNumChildren() && !found; ++ci) {
        osg::Geode* g = m_root->getChild(ci)->asGeode();
        if (!g) continue;
        for (unsigned int di = 0; di < g->getNumDrawables() && !found; ++di) {
            osg::Geometry* geom = g->getDrawable(di)->asGeometry();
            if (!geom) continue;
            osg::Vec3Array* v = dynamic_cast<osg::Vec3Array*>(geom->getVertexArray());
            if (v && !v->empty()) { sample = (*v)[0]; found = true; }
        }
    }

    auto toScreen = [vpw, vph](const osg::Matrix& mvp, const osg::Vec3& w, float& sx, float& sy) -> bool {
        osg::Vec4 clip = mvp * osg::Vec4(w.x(), w.y(), w.z(), 1.0);
        if (fabs(clip.w()) < 1e-10) return false;
        if (clip.w() < 0) { clip.x()=-clip.x(); clip.y()=-clip.y(); clip.z()=-clip.z(); clip.w()=-clip.w(); }
        float ndx = clip.x()/clip.w(), ndy = clip.y()/clip.w();
        if (ndx<-1||ndx>1||ndy<-1||ndy>1) return false;
        sx = ndx*vpw*0.5f; sy = ndy*vph*0.5f;
        return true;
    };

    float s1x, s1y, s2x, s2y, s3x, s3y;
    bool ok1 = toScreen(P * V, sample, s1x, s1y);
    bool ok2 = toScreen(P * iV, sample, s2x, s2y);
    bool ok3 = toScreen(captured, sample, s3x, s3y);

    auto matStr = [](const osg::Matrix& m) {
        QString s;
        for (int r = 0; r < 4; ++r)
            s += QString("  [%1 %2 %3 %4]\n")
                .arg(m(r,0),8,'f',3).arg(m(r,1),8,'f',3).arg(m(r,2),8,'f',3).arg(m(r,3),8,'f',3);
        return s;
    };

    QString msg;
    msg += "=== Projection Validation ===\n\n";
    msg += QString("getViewMatrix() vs manip.getInverseMatrix() L1: %1\n").arg(diffInv,0,'f',4);
    msg += QString("getViewMatrix() vs manip.getMatrix()        L1: %2\n").arg(diffMat,0,'f',4);
    msg += (diffInv < diffMat) ? "→ getViewMatrix() IS the view matrix (world→eye)\n" : "→ getViewMatrix() IS the placement matrix (eye→world)\n";

    if (found) {
        msg += QString("\nSample point: (%1, %2, %3)\n").arg(sample.x(),0,'f',1).arg(sample.y(),0,'f',1).arg(sample.z(),0,'f',1);
        msg += QString("P * V  (correct Proj*View):   ");
        msg += ok1 ? QString("(%1, %2)\n").arg(s1x,0,'f',0).arg(s1y,0,'f',0) : "OFF SCREEN\n";
        msg += QString("P * iV (wrong, for ref):      ");
        msg += ok2 ? QString("(%1, %2)\n").arg(s2x,0,'f',0).arg(s2y,0,'f',0) : "OFF SCREEN\n";
        msg += QString("captured MVP (mv*proj, wrong):");
        msg += ok3 ? QString("(%1, %2)\n").arg(s3x,0,'f',0).arg(s3y,0,'f',0) : "OFF SCREEN\n";
    }

    // Compare raw vs after-frame matrices
    osg::Matrix selV = m_hitTestView;
    osg::Matrix selP = m_hitTestProj;
    osg::Matrix afterV = m_camViewAfterFrame;
    osg::Matrix afterP = m_camProjAfterFrame;
    double dV = 0, dP = 0;
    for (int r=0;r<4;++r) for(int c=0;c<4;++c) {
        dV += fabs(selV(r,c)-afterV(r,c));
        dP += fabs(selP(r,c)-afterP(r,c));
    }
    msg += QString("\n--- Selection vs frame-after matrices ---\n");
    msg += QString("View diff: %1  Proj diff: %2\n").arg(dV,0,'f',4).arg(dP,0,'f',4);

    msg += "\nSelection V (m_hitTestView):\n" + matStr(selV);
    msg += "\nSelection P (m_hitTestProj):\n" + matStr(selP);
    msg += "\nAfter-frame V:\n" + matStr(afterV);
    msg += "\nAfter-frame P:\n" + matStr(afterP);

    msg += "\n--- Raw camera matrices ---\n";
    msg += "\nV matrix (getViewMatrix):\n" + matStr(V);
    msg += "\niV matrix:\n" + matStr(iV);
    msg += "\ncapturedMVP (V*P from cull):\n" + matStr(captured);

    QMessageBox::information(this, "Projection Debug", msg);
}

namespace {
/// Catmull-Rom 样条采样（曲线经过每个控制点，平滑无过冲抖动）。
/// 闭式（closed=true）用环绕索引成环；开式两端做 clamp 幻影点。
osg::ref_ptr<osg::Vec2Array> sampleCatmullRom(const osg::Vec2Array* pts,
                                              bool closed, int samplesPerSeg)
{
    if (!pts || pts->size() < 3) return nullptr;
    const int n = static_cast<int>(pts->size());
    const int segs = closed ? n : (n - 1);
    const int sps = samplesPerSeg > 0 ? samplesPerSeg : 10;

    auto get = [&](int idx) -> osg::Vec2 {
        if (closed)
        {
            idx = idx % n;
            if (idx < 0) idx += n;
            return (*pts)[static_cast<unsigned int>(idx)];
        }
        // 开式 clamp 幻影端点
        if (idx < 0) idx = 0;
        if (idx > n - 1) idx = n - 1;
        return (*pts)[static_cast<unsigned int>(idx)];
    };

    osg::ref_ptr<osg::Vec2Array> out = new osg::Vec2Array();
    out->reserve(static_cast<size_t>(segs) * sps + 1);
    for (int i = 0; i < segs; ++i)
    {
        const osg::Vec2 p0 = get(i - 1);
        const osg::Vec2 p1 = get(i);
        const osg::Vec2 p2 = get(i + 1);
        const osg::Vec2 p3 = get(i + 2);
        for (int s = 0; s < sps; ++s)
        {
            const float t = static_cast<float>(s) / static_cast<float>(sps);
            const float t2 = t * t;
            const float t3 = t2 * t;
            const osg::Vec2 q =
                ((p1 + p1) + (p2 - p0) * t +
                 (p0 * 2.0f - p1 * 5.0f + p2 * 4.0f - p3) * t2 +
                 (p3 + p1 * 3.0f - p2 * 3.0f - p0) * t3) * 0.5f;
            out->push_back(q);
        }
    }
    if (closed)
    {
        // 收尾点＝起点，保证闭合环无缝
        out->push_back((*pts)[0]);
    }
    else
    {
        out->push_back((*pts)[n - 1]);
    }
    return out;
}
} // namespace

void OSGWidget::closeLasso()
{
    if (m_closingLasso)
    {   // 261120 R3-B2：重入护栏——QMessageBox::question 模态循环派发挂起的
        // 鼠标事件（双击/右键二次闭合/近首点自动闭合）可嵌套进入＝高亮/删除
        // 账本双份＋确认框叠开（mouseDoubleClickEvent 直调路径实证可触发）
        JMW_LOG_WARN("03-OSGWidget", "[closeLasso] 重入忽略（护栏）");
        return;
    }
    m_closingLasso = true;
    struct ClosingReset { bool& f; ~ClosingReset() { f = false; } } closingReset{m_closingLasso};

    JMW_LOG_INFO("03-OSGWidget", "[closeLasso] 进入（点数={} delete模式={}）",
                 m_lassoPoints.valid() ? m_lassoPoints->size() : 0, m_lassoDeleteMode);
    if (!m_lassoPoints.valid() || m_lassoPoints->size() < 3)
    {
        exitLassoMode();
        emit lassoCompleted();
        return;
    }

    // 套索手绘平滑：Catmull-Rom 样条采样（曲线经控制点、无锯齿）。显示与命中
    // 测试共用同一平滑点集（m_selectedPolylines 拷贝）——所见即所选（260920）
    osg::ref_ptr<osg::Vec2Array> finalPts = m_lassoPoints;
    if (m_lassoToolType == LassoTool::Lasso)
    {
        osg::ref_ptr<osg::Vec2Array> smooth = sampleCatmullRom(m_lassoPoints.get(), true, 10);
        if (smooth.valid() && smooth->size() >= 10)
            finalPts = smooth;
    }

    m_selectedPolylines.push_back(new osg::Vec2Array(*finalPts));

    // 261120 R3-B2：闭合期冻结平滑相机飞行——删除确认模态期间渲染定时器仍
    // 驱动 paintGL/stepSmoothCamera，飞行会令画面漂移＝多边形（钉死屏幕坐标）
    // 与点云错位。与 mousePressEvent/wheelEvent 的用户接管同口径（冗余保险：
    // 闭合入口均在 Press 之后，Press 已弃目标——零成本双保险）
    m_camTarget.valid = false;

    // Show the fully closed polygon FIRST
    m_lassoVerts->clear();
    for (unsigned int i = 0; i < finalPts->size(); ++i)
    {
        const osg::Vec2& pt = (*finalPts)[i];
        m_lassoVerts->push_back(osg::Vec3(pt.x(), pt.y(), 0.0f));
    }
    m_lassoVerts->dirty();
    m_lassoGeom->removePrimitiveSet(0, m_lassoGeom->getNumPrimitiveSets());
    m_lassoDrawArrays = new osg::DrawArrays(GL_LINE_LOOP, 0, m_lassoVerts->size());
    m_lassoGeom->addPrimitiveSet(m_lassoDrawArrays);
    m_lassoGeomDirty = false;   // 261120 R3-B2：闭合自管 dirty/count——flush 不再介入
    noteRenderActivity();       // 261120 R3-B2：闭合环上屏＝显示内容变化（活动窗保模态期每拍画）
    update();                   // processEvents() 已退役（R3-B2）——它除强制一帧外
                                // 还派发挂起的用户输入（重入根源）＋打乱模态前事件序

    // 261120 R3-B2：命中矩阵改读「最近一次成功 frame()」快照（paintGL 每帧后
    // 写 m_camViewAfterFrame/m_camProjAfterFrame＝用户所见帧，口径自洽——多边形
    // 屏幕点集本就分布在历史帧上）。冷启动兜底（m_framesDrawn==0 尚无 frame()，
    // 快照为 identity）：读相机/manipulator 现值（getInverseMatrix 即视图矩阵，
    // debugValidateProjection 实证口径；Matrixd→Matrixf 非 explicit 转换合法）
    if (m_framesDrawn == 0) {
        m_hitTestView = (m_viewer->getCameraManipulator()
                             ? m_viewer->getCameraManipulator()->getInverseMatrix()
                             : m_viewer->getCamera()->getViewMatrix());
        m_hitTestProj = m_viewer->getCamera()->getProjectionMatrix();
    } else {
        m_hitTestView = m_camViewAfterFrame;
        m_hitTestProj = m_camProjAfterFrame;
    }

    m_hitTestVpw = width() * devicePixelRatio();
    m_hitTestVph = height() * devicePixelRatio();

    if (m_lassoDeleteMode)
    {
        QMessageBox::StandardButton reply = QMessageBox::question(
            this,
QStringLiteral("确认删除"),
                    QStringLiteral("确定要删除%s圈定的区域内的点吗？")
                        .arg(m_lassoToolType == LassoTool::Lasso
                                 ? QStringLiteral("套索")
                                 : QStringLiteral("多段线")),
            QMessageBox::Yes | QMessageBox::No,
            QMessageBox::No);

        if (reply == QMessageBox::Yes)
            deletePointsInPolyline();

        m_lassoDeleteMode = false;
        exitLassoMode();
        emit lassoCompleted();
    }
    else
    {
        highlightSelectedPoints();
        exitLassoMode();
        update();
        emit lassoCompleted();
    }
}

// 261120 R3-B2/B-5：采样率具名常量（R3 红队细则——校验式与采样率强耦合，
// 魔法数散落两处会烂；闭口重采样仍用字面 10 为独立口径）
namespace { constexpr int kLassoSps = 6; }

void OSGWidget::updateLassoGeometry()
{
    if (!m_lassoVerts.valid() || !m_lassoGeom.valid())
        return;
    // 261120 R3-B2/B-2：套索加点＝渲染活动——旧版拖拽期 3s 交互窗会过期
    //（mouseMove 套索分支提前 return 不刷 m_lastInteractTime）→空闲 3 跳一帧
    //＝套索线 99ms 卡顿；活动窗内每 tick 必画
    noteRenderActivity();

    const int n = m_lassoPoints.valid() ? static_cast<int>(m_lassoPoints->size()) : 0;
    const bool smooth = (m_lassoToolType == LassoTool::Lasso) && n >= 3;

    if (smooth && m_lassoSmoothCtl == n - 1 &&
        static_cast<int>(m_lassoVerts->size()) == (n - 2) * kLassoSps + 1)
    {
        // 261120 R3-B2/B-5 增量：只重采样末两段（开式 Catmull-Rom 局部性——
        // 段 i 仅依赖控制点 i-1..i+2（clamp 幻影），段 0..n-4 与新点无关；
        // 段 n-3 的 p3 由幻影 P[n-2] 变真实 P[n-1]、段 n-2 为新尾段（p3 幻影
        // ＝P[n-1]）、尾端点 P[n-1]——每点 O(12 采样)，旧版全量 O(6n)×n＝O(n²)。
        // 系数式与 sampleCatmullRom 逐字一致
        const osg::Vec2Array& P = *m_lassoPoints;
        auto get = [&P, n](int idx) -> osg::Vec2 {
            if (idx < 0) idx = 0;          // 开式 clamp 幻影端点
            if (idx > n - 1) idx = n - 1;
            return P[static_cast<unsigned int>(idx)];
        };
        auto putSeg = [&](int i, unsigned int at) {
            const osg::Vec2 p0 = get(i - 1), p1 = get(i), p2 = get(i + 1), p3 = get(i + 2);
            for (int s = 0; s < kLassoSps; ++s) {
                const float t = static_cast<float>(s) / kLassoSps;
                const float t2 = t * t;
                const float t3 = t2 * t;
                const osg::Vec2 q =
                    ((p1 + p1) + (p2 - p0) * t +
                     (p0 * 2.0f - p1 * 5.0f + p2 * 4.0f - p3) * t2 +
                     (p3 + p1 * 3.0f - p2 * 3.0f - p0) * t3) * 0.5f;
                (*m_lassoVerts)[at + static_cast<unsigned int>(s)] =
                    osg::Vec3(q.x(), q.y(), 0.0f);
            }
        };
        m_lassoVerts->resize(static_cast<unsigned int>((n - 1) * kLassoSps + 1));
        putSeg(n - 3, static_cast<unsigned int>((n - 3) * kLassoSps));   // 改写段 n-3
        putSeg(n - 2, static_cast<unsigned int>((n - 2) * kLassoSps));   // 追加段 n-2
        (*m_lassoVerts)[static_cast<unsigned int>((n - 1) * kLassoSps)] =
            osg::Vec3(P[static_cast<unsigned int>(n - 1)].x(),
                      P[static_cast<unsigned int>(n - 1)].y(), 0.0f);   // 尾端点
        // DrawArrays 复用：不重建 PrimitiveSet（count 由 paintGL flush 统一 set）
    }
    else
    {
        // 全量：非平滑（多段线工具/n<3 折线）、首次进入平滑、点数跳变或缓冲
        // 长度对不上（防御）——旧路径，仅去掉每点重建 PrimitiveSet
        osg::ref_ptr<osg::Vec2Array> drawPts = m_lassoPoints;
        if (smooth) {
            osg::ref_ptr<osg::Vec2Array> smoothPts =
                sampleCatmullRom(m_lassoPoints.get(), false, kLassoSps);
            if (smoothPts.valid() && smoothPts->size() >= 3)
                drawPts = smoothPts;
        }
        m_lassoVerts->clear();
        for (unsigned int i = 0; i < drawPts->size(); ++i) {
            const osg::Vec2& pt = (*drawPts)[i];
            m_lassoVerts->push_back(osg::Vec3(pt.x(), pt.y(), 0.0f));
        }
        if (m_lassoGeom->getNumPrimitiveSets() == 0) {   // enterLassoMode 已建——防御
            m_lassoDrawArrays = new osg::DrawArrays(GL_LINE_STRIP, 0, 0);
            m_lassoGeom->addPrimitiveSet(m_lassoDrawArrays);
        }
    }
    m_lassoSmoothCtl = smooth ? n : -1;
    m_lassoGeomDirty = true;   // 33ms 合帧：CPU 顶点即时就绪，dirty()/setCount
                               // 延后 paintGL——OSG dirty 整幅重传，每渲染拍 ≤1 次
}

bool OSGWidget::isPointInPolygon2D(const osg::Vec2d& point, const osg::Vec2Array& polygon)
{
    bool inside = false;
    int n = polygon.size();
    for (int i = 0, j = n - 1; i < n; j = i++)
    {
        if (((polygon[i].y() > point.y()) != (polygon[j].y() > point.y())) &&
            (point.x() < (polygon[j].x() - polygon[i].x()) * (point.y() - polygon[i].y())
                / (polygon[j].y() - polygon[i].y()) + polygon[i].x()))
        {
            inside = !inside;
        }
    }
    return inside;
}

// ---- 圈选命中收集（高亮/删除共用；含栏3 对象类型过滤与视图向深度）----
void OSGWidget::collectLassoHits(const osg::Vec2Array* poly, std::vector<LassoHit>& hits) {
    hits.clear();
    if (!poly || poly->size() < 3 || !m_viewer.valid()) return;

    const osg::Matrix mvp = computeRenderingMVP(m_hitTestProj, m_hitTestView);
    // GL 列向量约定的 view（同 computeRenderingMVP 的转置逻辑）：深度取其
    // 行 2——原始 OSG 行向量矩阵须用列 2，此处先转置统一（2026-09-05 深度
    // 过滤无效根因：约定混用）
    osg::Matrix viewGL;
    for (int r = 0; r < 4; ++r)
        for (int cc = 0; cc < 4; ++cc)
            viewGL(r, cc) = m_hitTestView(cc, r);
    const int vpw = m_hitTestVpw;
    const int vph = m_hitTestVph;

    // 多边形屏幕包围盒预筛（域外一次淘汰）
    double minX = 1e30, minY = 1e30, maxX = -1e30, maxY = -1e30;
    const size_t nEdges = poly->size();
    std::vector<double> px(nEdges), py(nEdges);
    for (size_t i = 0; i < nEdges; ++i) {
        const double x = (*poly)[i].x(), y = (*poly)[i].y();
        px[i] = x; py[i] = y;
        if (x < minX) minX = x; if (x > maxX) maxX = x;
        if (y < minY) minY = y; if (y > maxY) maxY = y;
    }

    // 261118 P2-13 栅格化掩码：多边形一次扫描线填充（O(E·H)），逐点判断从
    // O(N·E) 射线奇偶（旧 isPointInPolygon2D 内联式）降为 O(1) 查表——
    // Catmull-Rom 平滑后边数数千（800 控制点×10 采样），百万顶点×数千边
    // ＝秒级冻结；掩码版 <100ms。半分辨率（shift=2）边界差 ≤2 物理像素
    //（圈选手感无感；4K 视口掩码 ≈2MB 临时）
    // **261120 人测修复：原点平移**——多边形/投影点均为屏幕中心原点
    //（addLassoPoint 的 sx=mx-vpw/2 口径，范围 ±半屏），而掩码按左上原点
    //（0..vpw）光栅化——负半边全落掩码外＝命中恒 0（P2 集成 bug，单测的
    // 0 起点坐标测不出；旧射线法在任何坐标系成立故从前无恙）。建表与查表
    // 统一 +半屏平移。
    Scanner::render::LassoMask lassoMask;
    {
        std::vector<double> mx(nEdges), my(nEdges);
        const double ox = vpw * 0.5, oy = vph * 0.5;
        for (size_t i = 0; i < nEdges; ++i) {
            mx[i] = px[i] + ox;
            my[i] = py[i] + oy;
        }
        Scanner::render::buildLassoMask(mx, my, vpw, vph, 2, lassoMask);
    }

    // 场景 Geode 收集（递归入 Group——标志点/激光云挂容器下；分类：
    // m_markerRoot 子树＝Markers，其余＝Clouds——栏3 掩码过滤）
    std::vector<std::pair<osg::Geode*, int>> geodes;
    std::function<void(osg::Node*, int)> collect = [&](osg::Node* n, int cat) {
        if (!n) return;
        if (n->getNodeMask() == 0) return;   // 隐藏子树（显示开关关）不可圈选/删除
        if (osg::Geode* g = n->asGeode()) { geodes.emplace_back(g, cat); return; }
        if (osg::Group* grp = n->asGroup())
            for (unsigned int k = 0; k < grp->getNumChildren(); ++k)
                collect(grp->getChild(k), cat);
    };
    for (unsigned int ci = 0; ci < m_root->getNumChildren(); ++ci) {
        osg::Node* child = m_root->getChild(ci);
        collect(child, child == m_markerRoot.get() ? LassoMarkers : LassoClouds);
    }

    hits.reserve(1024);
    for (const auto& kv : geodes) {
        if (!(m_lassoTargets & kv.second)) continue;   // 栏3 对象类型过滤
        for (unsigned int di = 0; di < kv.first->getNumDrawables(); ++di) {
            osg::Geometry* geom = kv.first->getDrawable(di)->asGeometry();
            if (!geom) continue;
            osg::Vec3Array* verts = dynamic_cast<osg::Vec3Array*>(geom->getVertexArray());
            osg::Vec4ubArray* colors = dynamic_cast<osg::Vec4ubArray*>(geom->getColorArray());
            if (!verts || !colors || verts->size() != colors->size()) continue;

            // 261120 R3-B2/B-6：降级抽稀感知上界——DrawArrays 只画前 (pts>>L)*4
            //（applyLaserDisplayThinning 口径），圈选遍历同口径截断：抽稀隐藏点
            // 不可选（所见即所选；防降级应急态把隐藏点灌进三条账本）。激光块查
            // 块表；快照层＝Geode 级比较（红队修正：getParent(0) 判不了归属且
            // 摘离态无父）；其余几何（导入云/网格/流式点）不抽稀，上界回落全量
            unsigned int nVerts = static_cast<unsigned int>(verts->size());
            const unsigned int shiftL = static_cast<unsigned int>(m_degradeLevel);
            if (shiftL > 0) {
                if (const LaserChunk* lch = laserChunkOf(geom))
                    nVerts = std::min(nVerts,
                        static_cast<unsigned int>((lch->pts >> shiftL) * 4));
                else if (kv.first == m_pcbGeode.get())
                    nVerts = std::min(nVerts,
                        static_cast<unsigned int>((m_pcbShownPts >> shiftL) * 4));
            }

            // 261118 P2-13 方块点几何（4 顶点重合/点）步长 4＋软删点跳过：
            // 投影测试量 -75%（同一点 4 顶点旧版重复测 4 遍）；alpha=0 点
            // 不参与命中（高亮/删除/回补三链全免）。首四点重合判式区分方块
            // 点（步 4）与圆盘/点精灵/流式点（步 1——圆盘 4 顶点不重合，
            // 逐点语义不变）。命中后补推 4 顶点——下游高亮逐顶点置色与 ÷4
            // 记账口径零改动
            const bool quadCoincident4 =
                nVerts >= 4 &&
                (*verts)[0] == (*verts)[1] && (*verts)[1] == (*verts)[2] &&
                (*verts)[2] == (*verts)[3];
            const unsigned int vstep = quadCoincident4 ? 4 : 1;

            for (unsigned int vi = 0; vi < nVerts; vi += vstep) {
                if ((*colors)[vi].a() == 0) continue;   // 软删点跳过
                const osg::Vec3& vp = (*verts)[vi];
                float cx = mvp(0,0)*vp.x() + mvp(0,1)*vp.y() + mvp(0,2)*vp.z() + mvp(0,3);
                float cy = mvp(1,0)*vp.x() + mvp(1,1)*vp.y() + mvp(1,2)*vp.z() + mvp(1,3);
                float cw = mvp(3,0)*vp.x() + mvp(3,1)*vp.y() + mvp(3,2)*vp.z() + mvp(3,3);
                if (cw < 1e-10f && cw > -1e-10f) continue;
                if (cw < 0.0f) { cx = -cx; cy = -cy; cw = -cw; }
                const float sx = (cx / cw) * vpw * 0.5f;
                const float sy = (cy / cw) * vph * 0.5f;
                if (sx < minX || sx > maxX || sy < minY || sy > maxY) continue;
                if (!lassoMask.lookup(sx + vpw * 0.5, sy + vph * 0.5)) continue;   // P2-13 查表（261120 原点平移同建表）
                // 视图向深度（GL 约定行 2；前向为正＝-z_eye）＋屏幕像素（射线分桶键）
                const float viewZ = viewGL(2,0)*vp.x() + viewGL(2,1)*vp.y()
                                  + viewGL(2,2)*vp.z() + viewGL(2,3);
                if (vstep == 4) {
                    for (unsigned int k = 0; k < 4 && vi + k < nVerts; ++k)
                        hits.push_back({geom, vi + k, (int)sx, (int)sy, -viewZ});
                } else {
                    hits.push_back({geom, vi, (int)sx, (int)sy, -viewZ});
                }
            }
        }
    }
}

// 只取表面（D3 栏2·射线首交语义，深度图＋滑窗最小滤波版）：
//   ① 命中点栅格化成视口深度图（每像素取最近）
//   ② 半径 kRadiusPx 的方形最小滤波（分离水平/垂直两趟——O(视口×窗口)，
//     与命中数无关；覆盖子像素错位）
//   ③ 保留 ⇔ 点深 ≤ 邻域最小＋margin（噪声/近重复层内不算遮挡）
//   性能：30M 云百万级命中从十分钟级 → 秒级（无逐点邻域扫描、无 map）
void OSGWidget::filterLassoFirstLayer(std::vector<LassoHit>& hits) {
    if (hits.empty()) return;
    constexpr int kRadiusPx = 4;                        // 屏幕邻域半径（px）
    const float margin = static_cast<float>(m_lassoFirstLayerTolMm);  // 深度差门槛
    const auto t0 = std::chrono::steady_clock::now();

    const int w = std::max(1, m_hitTestVpw);
    const int h = std::max(1, m_hitTestVph);
    const float kInf = 1e30f;

    // ① 深度图
    std::vector<float> zmin(static_cast<size_t>(w) * h, kInf);
    for (const auto& hit : hits) {
        int x = hit.px, y = hit.py;
        if (x < 0) x = 0; else if (x >= w) x = w - 1;
        if (y < 0) y = 0; else if (y >= h) y = h - 1;
        const size_t idx = static_cast<size_t>(y) * w + x;
        if (hit.depth < zmin[idx]) zmin[idx] = hit.depth;
    }

    // ② 分离式方形最小滤波（水平→垂直，窗口 2R+1）
    std::vector<float> ztmp(static_cast<size_t>(w) * h, kInf);
    std::vector<float> znb(static_cast<size_t>(w) * h, kInf);
    for (int y = 0; y < h; ++y) {
        float* row = &zmin[static_cast<size_t>(y) * w];
        float* out = &ztmp[static_cast<size_t>(y) * w];
        for (int x = 0; x < w; ++x) {
            float m2 = kInf;
            const int x0 = std::max(0, x - kRadiusPx), x1 = std::min(w - 1, x + kRadiusPx);
            for (int xx = x0; xx <= x1; ++xx) m2 = std::min(m2, row[xx]);
            out[x] = m2;
        }
    }
    for (int x = 0; x < w; ++x) {
        const int y0max = h - 1;
        for (int y = 0; y < h; ++y) {
            float m2 = kInf;
            const int y0 = std::max(0, y - kRadiusPx), y1 = std::min(y0max, y + kRadiusPx);
            for (int yy = y0; yy <= y1; ++yy)
                m2 = std::min(m2, ztmp[static_cast<size_t>(yy) * w + x]);
            znb[static_cast<size_t>(y) * w + x] = m2;
        }
    }

    // ③ 判定
    std::vector<LassoHit> kept;
    kept.reserve(hits.size());
    size_t occluded = 0;
    for (auto& hit : hits) {
        int x = hit.px, y = hit.py;
        if (x < 0) x = 0; else if (x >= w) x = w - 1;
        if (y < 0) y = 0; else if (y >= h) y = h - 1;
        if (hit.depth <= znb[static_cast<size_t>(y) * w + x] + margin) kept.push_back(hit);
        else ++occluded;
    }
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();
    JMW_LOG_WARN("03-OSGWidget",
                 "[只取表面·深度图] 命中={} 保留={} 遮挡剔除={} 视口{}x{} 用时{:.0f}ms（半径{}px 深度差{}mm）",
                 hits.size(), kept.size(), occluded, w, h, ms, kRadiusPx, margin);
    hits.swap(kept);
}

void OSGWidget::applyLassoHighlight(const std::vector<LassoHit>& hits) {
    std::map<osg::Geometry*, std::vector<unsigned int>> byGeom;
    for (const auto& h : hits) {
        // 261018 撤「同几何跳过」：跨圈选残留的旧条目会把第二次圈选高亮整个
        // 吞掉（用户「第二次圈选没效果」的反馈环之一）——同几何允许重复
        // 高亮（恢复按条目幂等，clearHighlight 已带已删跳过保护）
        byGeom[h.geom].push_back(h.vi);
    }
    for (auto& kv : byGeom) {
        osg::Geometry* geom = kv.first;
        auto* colors = dynamic_cast<osg::Vec4ubArray*>(geom->getColorArray());
        if (!colors) continue;
        HighlightEntry entry;
        entry.geom = geom;
        entry.indices = kv.second;
        entry.originalColors.reserve(kv.second.size());
        // 261120 R3-B2/B-3：整幅拷贝退役——原地写 geom 当前绑定数组（块成员 ref
        // 恒权威，laserChunkOf 同步分支删除；R3 红队核验：全库仅重灌/纠正两路径
        // 重拴成员，本改动后"geom 绑定≡lch->colors"不变式闭合）。旧版每圈选
        // new+拷贝整幅（快照层 8M 点＝128MB）＋重绑——分配/拷贝全免
        for (unsigned int vi : kv.second) {
            entry.originalColors.push_back((*colors)[vi]);
            (*colors)[vi] = osg::Vec4ub(0, 0, 255, 255);
        }
        colors->dirty();
        geom->setColorArray(colors, osg::Array::BIND_PER_VERTEX);   // 同指针重拴（undoDelete 先例——不触发重传，dirty 才是）
        geom->dirtyDisplayList();
        m_highlights.push_back(std::move(entry));
    }
}

void OSGWidget::highlightSelectedPoints() {
    clearHighlight();   // 261018 先清前次高亮（蓝→原色，已删点跳过）——防跨圈选
                        // 蓝色叠加污染二次高亮的 originalColors 快照
    std::vector<LassoHit> hits;
    collectLassoHits(m_selectedPolylines.empty()
                         ? nullptr : m_selectedPolylines.back().get(), hits);
    if (m_lassoFirstLayer) filterLassoFirstLayer(hits);
    applyLassoHighlight(hits);
}

void OSGWidget::applyLassoDelete(const std::vector<LassoHit>& hits) {
    ++m_deleteActionSeq;                        // 本次圈选删除＝一个动作组（跨几何）
    std::map<osg::Geometry*, std::vector<unsigned int>> byGeom;
    for (const auto& h : hits) byGeom[h.geom].push_back(h.vi);
    // 261206 诊断留痕：本次圈选删除的区域（数量／包围盒／质心）——人工删噪点时即留下
    //「哪些位置是噪点」的标注，供离线按帧归因（只记日志，不改行为）
    size_t dbgMarkerHits = 0, dbgLaserPts = 0;
    osg::Vec3 dbgLo(1e30f, 1e30f, 1e30f), dbgHi(-1e30f, -1e30f, -1e30f), dbgSum(0.f, 0.f, 0.f);
    // 261206 区域命中（geom＝nullptr：显示减负未上屏的全量点）不走显示级删除——
    // 由 deletePointsInPolyline 通知 app 真删；这里只处理场景里的几何
    byGeom.erase(nullptr);
    for (auto& kv : byGeom) {
        osg::Geometry* geom = kv.first;
        auto* colors = dynamic_cast<osg::Vec4ubArray*>(geom->getColorArray());
        if (!colors) continue;

        // 标志点几何 → 记录融合云下标（P4b 物理化口：圆盘 4 顶点/盘 ÷4；点精灵 1:1）
        if (geom == m_markerGeom.get() && !kv.second.empty()) {
            // 判断圆盘/精灵版：首个图元模式
            bool isDisc = false;
            if (m_markerGeom->getNumPrimitiveSets() > 0) {
                const auto* ps = m_markerGeom->getPrimitiveSet(0);
                isDisc = ps && ps->getMode() == osg::PrimitiveSet::QUADS;
            }
            const uint32_t divisor = isDisc ? 4 : 1;
            for (unsigned int vi : kv.second) {
                m_pendingMarkerDel.push_back(vi / divisor);
                ++dbgMarkerHits;
            }
        }
        // 激光块几何 → 记录融合云下标（P4b 激光侧）：261017 方块点后顶点 4:1
        // （QUADS 角顶点→点下标须 ÷4，否则错位到 4 倍远处别的点——贯穿模式
        // 「只删到表面一层」观感的 contributory 根因）。261103 分块后 vi 为
        // **块内**局部下标——全局点下标＝块基址＋vi/4（块基址＝Σ前块点数）
        std::vector<osg::Vec3> laserPosBatch;   // 261018 删除位置（终版云按位置剔除）
        std::vector<uint32_t> laserIdxBatch;    // 261103 删除时全局点下标快照
        LaserChunk* lch = laserChunkOf(geom);
        if (lch) {
            constexpr uint32_t divisor = 4;     // 块几何恒 QUADS（laserNewChunk 建）
            std::unordered_set<uint32_t> uniq;  // 261018 本批去重（软删计数口径）
            const auto* lverts = lch->coords.get();
            const size_t lbase = laserChunkBase(lch);
            for (unsigned int vi : kv.second) {
                const uint32_t pi =
                    static_cast<uint32_t>(lbase) + vi / divisor;
                m_pendingCloudDel.push_back(pi);
                // 261206：一个方块点 4 个顶点同坐标——多角命中时同一点曾记 4 次（真机实证：
                // 日志「已删位置 197604 个」而仓库只删 49526 点）。下标快照与位置每点只记一次
                if (uniq.insert(pi).second) {
                    laserIdxBatch.push_back(pi);
                    if (lverts && static_cast<size_t>(vi / divisor) * divisor
                                     < lverts->size())
                        laserPosBatch.push_back(
                            (*lverts)[static_cast<size_t>(vi / divisor) * divisor]);
                }
            }
            m_laserSoftDeleted += uniq.size();   // 统计栏「删除即变少」
            for (const auto& p : laserPosBatch) {   // 261206 诊断：删除区域包围盒／质心
                dbgLo.x() = std::min(dbgLo.x(), p.x()); dbgLo.y() = std::min(dbgLo.y(), p.y());
                dbgLo.z() = std::min(dbgLo.z(), p.z());
                dbgHi.x() = std::max(dbgHi.x(), p.x()); dbgHi.y() = std::max(dbgHi.y(), p.y());
                dbgHi.z() = std::max(dbgHi.z(), p.z());
                dbgSum += p;
            }
            dbgLaserPts += laserPosBatch.size();
        }

        std::vector<osg::Vec4ub> orig;
        orig.reserve(kv.second.size());
        // 261120 R3-B2/B-3：原地写（同 applyLassoHighlight 口径）——块成员数组
        // 即 geom 绑定数组恒权威；lch->colors 同步分支删除
        for (unsigned int vi : kv.second) {
            orig.push_back((*colors)[vi]);
            (*colors)[vi] = osg::Vec4ub(0, 0, 0, 0);   // alpha=0 软删（GL_BLEND）
        }
        pushDeleteUndo(geom, kv.second, orig);
        if (!laserIdxBatch.empty() && !m_deleteHistory.empty() &&
            m_deleteHistory.back().geom == geom) {
            m_deleteHistory.back().laserPos = std::move(laserPosBatch);
            m_deleteHistory.back().laserPointIdx = std::move(laserIdxBatch);
        }
        colors->dirty();
        geom->setColorArray(colors, osg::Array::BIND_PER_VERTEX);   // 同指针重拴（undoDelete 先例）
        geom->dirtyDisplayList();
        osg::StateSet* ss = geom->getOrCreateStateSet();
        ss->setMode(GL_BLEND, osg::StateAttribute::ON);
        osg::ref_ptr<osg::BlendFunc> bf = new osg::BlendFunc();
        bf->setFunction(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        ss->setAttribute(bf);
    }
    if (dbgLaserPts > 0 || dbgMarkerHits > 0) {
        const osg::Vec3 c = dbgLaserPts > 0 ? dbgSum / static_cast<float>(dbgLaserPts) : osg::Vec3(0.f, 0.f, 0.f);
        JMW_LOG_WARN("03-OSGWidget",
            "[删除区域] 本次圈选：激光点 {} 个｜包围盒 [{:.1f},{:.1f},{:.1f}]~[{:.1f},{:.1f},{:.1f}] mm｜"
            "质心 [{:.1f},{:.1f},{:.1f}]｜标志点顶点命中 {}（261206 诊断：人工删噪点＝区域标注）",
            dbgLaserPts, dbgLo.x(), dbgLo.y(), dbgLo.z(), dbgHi.x(), dbgHi.y(), dbgHi.z(),
            c.x(), c.y(), c.z(), dbgMarkerHits);
    }
}

void OSGWidget::deletePointsInPolyline() {
    const osg::Vec2Array* poly = m_selectedPolylines.empty()
                                     ? nullptr : m_selectedPolylines.back().get();
    std::vector<LassoHit> hits;
    collectLassoHits(poly, hits);
    const size_t shownHits = hits.size();
    // 261206 圈选按区域补删未上屏点（人工选 A）：显示减负隐藏的点不在场景里、上面命不中
    // ——把仓库全量点按 collectLassoHits 同一投影/多边形口径再判一遍，作为「区域命中」
    //（geom＝nullptr、vi＝全量点下标）并入 hits：深度模式（只删表面一层）对显示点与
    // 隐藏点一并过滤；applyLassoDelete 跳过区域命中，之后把仍在内的下标通知 app 真删
    std::vector<uint32_t> regionAll;                    // 圈内全量点下标（深度过滤前）
    if ((m_lassoTargets & LassoClouds) && m_lassoFullCloudProvider && poly && poly->size() >= 3) {
        const std::vector<float>* full = m_lassoFullCloudProvider();
        if (full && !full->empty()) {
            // 同 collectLassoHits：mvp 与 GL 列向量约定的 view（行 2 取视图向深度）
            const osg::Matrix mvpOsg = computeRenderingMVP(m_hitTestProj, m_hitTestView);
            Scanner::render::LassoProjection pr;
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c) {
                    pr.mvp[4 * r + c] = mvpOsg(r, c);
                    pr.viewGL[4 * r + c] = m_hitTestView(c, r);
                }
            pr.vpW = m_hitTestVpw;
            pr.vpH = m_hitTestVph;
            const size_t nEdges = poly->size();
            std::vector<double> px(nEdges), py(nEdges);
            for (size_t i = 0; i < nEdges; ++i) {
                px[i] = (*poly)[i].x();
                py[i] = (*poly)[i].y();
            }
            std::vector<Scanner::render::LassoScreenPoint> sc;
            Scanner::render::lassoSelectProjected(*full, pr, px, py, regionAll, &sc);
            hits.reserve(hits.size() + regionAll.size());
            for (size_t k = 0; k < regionAll.size(); ++k)
                hits.push_back({nullptr, regionAll[k], sc[k].px, sc[k].py, sc[k].depth});
        }
    }
    JMW_LOG_WARN("03-OSGWidget",
                 "[deletePointsInPolyline] 命中={} 首层={} 目标掩码={}（1=标志点 2=云）"
                 "｜圈内全量点 {} 个（含显示减负未上屏的）",
                 shownHits, m_lassoFirstLayer, m_lassoTargets, regionAll.size());
    if (m_lassoFirstLayer) filterLassoFirstLayer(hits);
    applyLassoDelete(hits);
    // 261212 P11 选 B：编辑时直接对着实时三角面隐藏圈内三角（支持 Ctrl+Z 撤销恢复；
    // 底层对应激光点已随 regionAll 进入删除账本，确认/关闭会话后一并真删）
    const uint64_t actId = (!m_deleteHistory.empty() && m_deleteHistory.back().actionId == m_deleteActionSeq)
                               ? m_deleteActionSeq
                               : ++m_deleteActionSeq;
    std::vector<float> hiddenMeshVerts;
    const size_t hiddenLiveTris = hideLiveMeshTrisInLasso(
        poly, actId, m_lassoMeshPosSink ? &hiddenMeshVerts : nullptr);
    // 补删通知：深度过滤后仍在圈内的全量点下标（含上了屏的——它们在视图撤销历史里，
    // 并入同批不影响语义，撤销时一并恢复）
    if ((!regionAll.empty() && m_lassoRegionSink) || hiddenLiveTris > 0) {
        std::vector<uint32_t> regionKept;
        for (const auto& h : hits)
            if (h.geom == nullptr) regionKept.push_back(h.vi);
        if ((!regionKept.empty() || hiddenLiveTris > 0) &&
            (m_deleteHistory.empty() || m_deleteHistory.back().actionId != actId)) {
            DeleteEntry placeholder;
            placeholder.geom = nullptr;
            placeholder.actionId = actId;
            m_deleteHistory.push_back(std::move(placeholder));
            JMW_LOG_WARN("03-OSGWidget",
                         "[deletePointsInPolyline] 记占位撤销条目（补删隐藏点 {} 个／隐藏三角面 {} 个，动作号 {}）",
                         regionKept.size(), hiddenLiveTris, actId);
        }
        if (!regionKept.empty() && m_lassoRegionSink)
            m_lassoRegionSink(actId, regionKept);
        if (!hiddenMeshVerts.empty() && m_lassoMeshPosSink)
            m_lassoMeshPosSink(actId, std::move(hiddenMeshVerts));
        JMW_LOG_WARN("03-OSGWidget",
                     "[deletePointsInPolyline] 圈内全量点 {} 个→补删 {} 个｜实时三角面隐藏 {} 个，动作号 {}",
                     regionAll.size(), regionKept.size(), hiddenLiveTris, actId);
    }
    clearHighlight();   // 261018 删除后清高亮残留条目（防后续误恢复/吞高亮）
    update();
    m_selectedPolylines.clear();
}
// 261018 激光删除位置集：撤销账本驱动（undo 弹栈后自动失效）——终版云
// （GBA 重放按下标找不回删除点）按空间位置剔除的唯一凭据。
// 261103 分块：按块归属判定（原单几何指针比对已退役）
std::vector<osg::Vec3> OSGWidget::laserDeletedPositions() const {
    std::vector<osg::Vec3> out;
    for (const auto& e : m_deleteHistory)
        if (laserChunkOf(e.geom))
            out.insert(out.end(), e.laserPos.begin(), e.laserPos.end());
    return out;
}

size_t OSGWidget::visibleMarkerCount() const
{    // 软删计数：标志点几何 alpha>0 顶点数（点精灵版＝顶点数；圆盘版＝4 顶点/盘
    // 折半为盘数——两版按当前几何类型换算）
    if (!m_markerGeom.valid()) return 0;
    const auto* colors =
        dynamic_cast<const osg::Vec4ubArray*>(m_markerGeom->getColorArray());
    const auto* verts =
        dynamic_cast<const osg::Vec3Array*>(m_markerGeom->getVertexArray());
    if (!colors || !verts || colors->size() != verts->size()) return 0;
    size_t visible = 0;
    for (const auto& c : *colors)
        if (c.a() > 0) ++visible;
    // 圆盘版 4 顶点/盘（有图元且为 QUADS 类型时折算）
    if (m_markerGeom->getNumPrimitiveSets() > 0) {
        const auto* ps = m_markerGeom->getPrimitiveSet(0);
        if (ps && ps->getMode() == osg::PrimitiveSet::QUADS) visible /= 4;
    }
    return visible;
}

size_t OSGWidget::visibleLaserCount() const
{
    // 软删计数（05 P4b 激光侧）：alpha>0 顶点数（口径与原单几何版一致）。
    // 261103 分块：逐块求和；读 geom 当前绑定色数组（高亮/删除以副本替换
    // 绑定时该数组才是权威）
    size_t visible = 0;
    for (const auto& ch : m_laserChunks) {
        if (!ch.geom) continue;
        const auto* colors =
            dynamic_cast<const osg::Vec4ubArray*>(ch.geom->getColorArray());
        if (!colors) {
            // 无逐顶点色（旧态）＝顶点计数兜底
            const auto* verts =
                dynamic_cast<const osg::Vec3Array*>(ch.geom->getVertexArray());
            visible += verts ? verts->size() : 0;
            continue;
        }
        for (const auto& c : *colors)
            if (c.a() > 0) ++visible;
    }
    return visible;
}

void OSGWidget::clearHighlight()
{
    for (auto& entry : m_highlights)
    {
        osg::Vec4ubArray* colors = dynamic_cast<osg::Vec4ubArray*>(
            entry.geom->getColorArray());
        if (!colors) continue;

        for (size_t i = 0; i < entry.indices.size(); ++i)
        {
            unsigned int vi = entry.indices[i];
            if (vi >= colors->size()) continue;
            // 261018 已删不复活：当前色 alpha=0＝该点已被删除路径置隐——
            // 恢复 originalColors 会把已删点拉回画面（二次圈选删除失效+
            // 首删点复活的根因）。只把「高亮蓝」还原成原色
            if ((*colors)[vi].a() == 0) continue;
            (*colors)[vi] = entry.originalColors[i];
        }
        colors->dirty();
        entry.geom->setColorArray(colors);
    }
    m_highlights.clear();
}

// 261206 圈选按区域补删：撤销账本里仍在的全部删除动作号（升序去重）——app 据此作废
// 已撤销圈选的隐藏点批次（撤销账本清空＝全部作废）
std::vector<uint64_t> OSGWidget::aliveDeleteActions() const {
    std::vector<uint64_t> out;
    out.reserve(m_deleteHistory.size());
    for (const auto& e : m_deleteHistory) out.push_back(e.actionId);
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

void OSGWidget::pushDeleteUndo(osg::Geometry* geom,
    const std::vector<unsigned int>& indices,
    const std::vector<osg::Vec4ub>& origColors)
{
    if (indices.empty()) return;
    DeleteEntry entry;
    entry.geom = geom;
    entry.indices = indices;
    entry.originalColors = origColors;
    entry.actionId = m_deleteActionSeq;
    m_deleteHistory.push_back(std::move(entry));
}

void OSGWidget::undoDelete()
{
    noteRenderActivity();   // 261118 P1-9：撤销（Ctrl+Z/菜单触发，不经 GL 件鼠标）
    if (m_deleteHistory.empty())
        return;

    // 按删除动作分组整批恢复（260919 修复：一次圈选跨几何＝点云+标志点各记
    // 一条，逐条 pop 曾致「恢复后标志点未恢复」——一条已弹一条还压栈）。同
    // 时撤销该动作在 pending 物理化账本的登记（防续采时把已恢复的点真删）
    const uint64_t actionId = m_deleteHistory.back().actionId;
    std::vector<uint32_t> undoMarkerIdx, undoCloudIdx;
    auto markerDivisor = [this]() {          // 圆盘 4 顶点/盘；点精灵 1:1
        if (m_markerGeom && m_markerGeom->getNumPrimitiveSets() > 0) {
            const auto* ps = m_markerGeom->getPrimitiveSet(0);
            if (ps && ps->getMode() == osg::PrimitiveSet::QUADS) return 4u;
        }
        return 1u;
    };
    while (!m_deleteHistory.empty() && m_deleteHistory.back().actionId == actionId) {
        const DeleteEntry entry = std::move(m_deleteHistory.back());
        m_deleteHistory.pop_back();
        // 261206 占位条目（圈内只有未上屏隐藏点的圈选）无几何——不恢复颜色，只随组弹出
        osg::Vec4ubArray* colors = entry.geom
                                       ? dynamic_cast<osg::Vec4ubArray*>(
                                             entry.geom->getColorArray())
                                       : nullptr;
        if (colors)
        {
            for (size_t i = 0; i < entry.indices.size(); ++i)
            {
                unsigned int vi = entry.indices[i];
                if (vi < colors->size())
                    (*colors)[vi] = entry.originalColors[i];
            }
            colors->dirty();
            entry.geom->setColorArray(colors);
        }
        // pending 物理化账本撤销登记
        if (entry.geom && entry.geom == m_markerGeom.get()) {
            const uint32_t div = markerDivisor();
            for (unsigned int vi : entry.indices) undoMarkerIdx.push_back(vi / div);
        } else if (laserChunkOf(entry.geom)) {
            // 261103 分块：indices 为块内局部下标且块布局随全量重建变化——
            // 账本 purge/软删回扣改用删除时快照的全局点下标（laserPointIdx），
            // 不受重建影响；上方颜色恢复循环仍按块内局部下标原地写（geom 即块）
            std::unordered_set<uint32_t> uniq;   // 261018 软删计数回扣（去重）
            for (uint32_t pi : entry.laserPointIdx) {
                undoCloudIdx.push_back(pi);
                uniq.insert(pi);
            }
            m_laserSoftDeleted -= std::min(m_laserSoftDeleted, uniq.size());
        }
    }
    // pending 物理化账本撤销登记（单趟集合差——逐元素 remove 扫全表在圈选
    // 数万点时 O(N×M) 卡死秒级；账本序无语义（消费方只遍历）可排序处理）
    auto purge = [](std::vector<uint32_t>& ledger, std::vector<uint32_t>& victims) {
        if (victims.empty() || ledger.empty()) return;
        std::sort(victims.begin(), victims.end());
        victims.erase(std::unique(victims.begin(), victims.end()), victims.end());
        std::sort(ledger.begin(), ledger.end());
        const auto it = std::set_difference(ledger.begin(), ledger.end(),
                                            victims.begin(), victims.end(),
                                            ledger.begin());
        ledger.erase(it, ledger.end());
    };
    purge(m_pendingMarkerDel, undoMarkerIdx);
    purge(m_pendingCloudDel, undoCloudIdx);
    // 261212 P11 选 B：若本次撤销动作曾隐藏过实时三角面，同步恢复这些三角面的显示
    bool restoredTris = false;
    while (!m_liveTriUndo.empty() && m_liveTriUndo.back().actionId == actionId) {
        const auto& u = m_liveTriUndo.back();
        for (uint32_t ti : u.triIndices) {
            if (ti < m_liveEditTriAlive.size()) {
                m_liveEditTriAlive[ti] = 1;
                restoredTris = true;
            }
        }
        m_liveTriUndo.pop_back();
    }
    if (restoredTris) {
        rebuildLiveEditIndices();
        noteRenderActivity();
        update();
    }
}

// 261205 关闭会话＝激光删除定案：清空激光撤销历史与待物理化下标账本（标志点账本
// m_pendingMarkerDel 不在此清——标志点删除的物理化在五链里另有缺口，未动）
void OSGWidget::forgetDeleteHistory() {
    JMW_LOG_INFO("03-OSGWidget", "[OSGWidget] forgetDeleteHistory: 清空激光删除撤销历史 {} 条／待物理化下标 {} 个（关闭会话＝删除定案）",
                 m_deleteHistory.size(), m_pendingCloudDel.size());
    m_deleteHistory.clear();
    m_pendingCloudDel.clear();
    m_liveTriUndo.clear();
    m_laserSoftDeleted = 0;
}
// ---- 圈选命中收集（高亮/删除共用；含栏3 对象类型过滤与视图向深度）----
void OSGWidget::createCenterOverlay()
{
    if (!m_viewer.valid())
        return;

    if (m_centerOverlayCamera.valid())
    {
        osg::Group* sceneRoot = m_viewer->getSceneData()->asGroup();
        if (sceneRoot)
            sceneRoot->removeChild(m_centerOverlayCamera.get());
        m_centerOverlayCamera = nullptr;
    }

    m_centerOverlayCamera = new osg::Camera();
    m_centerOverlayCamera->setRenderOrder(osg::Camera::POST_RENDER);
    m_centerOverlayCamera->setClearMask(GL_DEPTH_BUFFER_BIT);
    m_centerOverlayCamera->setReferenceFrame(osg::Transform::ABSOLUTE_RF);
    m_centerOverlayCamera->setViewMatrix(osg::Matrix::identity());
    m_centerOverlayCamera->setAllowEventFocus(false);
    m_centerOverlayCamera->setGraphicsContext(m_gw.get());

    int s = devicePixelRatio();
    int vpw = width() * s;
    int vph = height() * s;
    m_centerOverlayCamera->setViewport(0, 0, vpw, vph);
    m_centerOverlayCamera->setProjectionMatrixAsOrtho2D(-vpw * 0.5f, vpw * 0.5f, -vph * 0.5f, vph * 0.5f);
    m_centerOverlayCamera->getOrCreateStateSet()->setMode(GL_LIGHTING, osg::StateAttribute::OFF);

    osg::ref_ptr<osg::Geode> geode = new osg::Geode();

    // Load center.png as textured quad at viewport center
    QImage qimg(QStringLiteral("E:/workfold/20260509intergrate/center.png"));
    if (!qimg.isNull())
    {
        qimg = qimg.convertToFormat(QImage::Format_RGBA8888);
        int imgW = qimg.width(), imgH = qimg.height();

        unsigned char* data = new unsigned char[imgW * imgH * 4];
        for (int y = 0; y < imgH; ++y)
            memcpy(data + y * imgW * 4, qimg.constScanLine(imgH - 1 - y), imgW * 4);

        osg::ref_ptr<osg::Image> osgImg = new osg::Image();
        osgImg->setImage(imgW, imgH, 1, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE,
            data, osg::Image::USE_NEW_DELETE);

        osg::ref_ptr<osg::Texture2D> tex = new osg::Texture2D();
        tex->setImage(osgImg);
        tex->setFilter(osg::Texture2D::MIN_FILTER, osg::Texture2D::LINEAR);
        tex->setFilter(osg::Texture2D::MAG_FILTER, osg::Texture2D::LINEAR);

        osg::ref_ptr<osg::Geometry> tgeom = new osg::Geometry();
        osg::ref_ptr<osg::Vec3Array> tverts = new osg::Vec3Array();
        float imgW2 = vpw * 0.5f;
        float imgH2 = vph * 0.5f;
        tverts->push_back(osg::Vec3(-imgW2, -imgH2, 0.0f));
        tverts->push_back(osg::Vec3( imgW2, -imgH2, 0.0f));
        tverts->push_back(osg::Vec3( imgW2,  imgH2, 0.0f));
        tverts->push_back(osg::Vec3(-imgW2,  imgH2, 0.0f));
        tgeom->setVertexArray(tverts);
        tgeom->addPrimitiveSet(new osg::DrawArrays(GL_QUADS, 0, 4));

        osg::ref_ptr<osg::Vec2Array> ttc = new osg::Vec2Array();
        ttc->push_back(osg::Vec2(0.0f, 0.0f));
        ttc->push_back(osg::Vec2(1.0f, 0.0f));
        ttc->push_back(osg::Vec2(1.0f, 1.0f));
        ttc->push_back(osg::Vec2(0.0f, 1.0f));
        tgeom->setTexCoordArray(0, ttc);

        tgeom->getOrCreateStateSet()->setTextureAttributeAndModes(0, tex);
        tgeom->getOrCreateStateSet()->setMode(GL_BLEND, osg::StateAttribute::ON);
        tgeom->getOrCreateStateSet()->setRenderingHint(osg::StateSet::TRANSPARENT_BIN);

        geode->addDrawable(tgeom);
    }

    geode->getOrCreateStateSet()->setMode(GL_BLEND, osg::StateAttribute::ON);
    m_centerOverlayCamera->addChild(geode);
    m_centerOverlayCamera->setNodeMask(m_centerOverlayVisible ? 0xffffffff : 0);

    osg::Group* sceneRoot = m_viewer->getSceneData()->asGroup();
    if (sceneRoot)
        sceneRoot->addChild(m_centerOverlayCamera.get());
}

// ============================================================================
// LeadScan 移植：带法线的动态点云（VBO + DYNAMIC）
// ============================================================================
void OSGWidget::loadPointCloudWithNormals(const std::vector<osg::Vec3>& points,
                                          const std::vector<osg::Vec3>& normals,
                                          const osg::Vec4& color)
{
    if (points.empty()) return;

    // 首次创建
    if (!m_cloudRoot) {
        m_cloudRoot = new osg::Group;
        m_cloudGeode = new osg::Geode;
        m_cloudGeom = new osg::Geometry;
        m_cloudGeom->setUseVertexBufferObjects(true);
        m_cloudGeom->setUseDisplayList(false);
        m_cloudGeom->setDataVariance(osg::Object::DYNAMIC);
        m_cloudGeode->addDrawable(m_cloudGeom);
        m_cloudRoot->addChild(m_cloudGeode);
        m_root->addChild(m_cloudRoot);

        // 点大小：用户体素档优先（voxel×6px——261108 需求：显示分辨率跟随
        // 用户密度设置）；未注入时出厂 3.0px
        osg::ref_ptr<osg::Point> pointSize = new osg::Point;
        pointSize->setSize(m_cloudVoxelMm > 0.0
                               ? static_cast<float>(m_cloudVoxelMm * 6.0)
                               : 3.0f);
        m_cloudRoot->getOrCreateStateSet()->setAttribute(pointSize);

        m_cloudCoords = new osg::Vec3Array;
        m_cloudNormals = new osg::Vec3Array;
        m_cloudColors = new osg::Vec4Array;
        // 261030 导入云层创建即随激光开关（与快照层/会话层同口径）
        m_cloudRoot->setNodeMask(m_laserVisible ? ~0u : 0u);
    }

    // 设置数据
    m_cloudCoords->assign(points.begin(), points.end());
    m_cloudColors->resize(points.size(), color);

    m_cloudGeom->setVertexArray(m_cloudCoords);
    m_cloudGeom->setColorArray(m_cloudColors);
    m_cloudGeom->setColorBinding(osg::Geometry::BIND_PER_VERTEX);

    if (normals.size() == points.size()) {
        m_cloudNormals->assign(normals.begin(), normals.end());
        m_cloudGeom->setNormalArray(m_cloudNormals);
        m_cloudGeom->setNormalBinding(osg::Geometry::BIND_PER_VERTEX);
    }

    m_cloudGeom->setPrimitiveSet(0, new osg::DrawArrays(osg::DrawArrays::POINTS, 0, (int)points.size()));
    m_cloudGeom->setInitialBound(osg::BoundingBox(
        osg::Vec3(-100, -100, -100), osg::Vec3(100, 100, 100)));

    // 自动相机
    autoFitCamera();
}

// ============================================================================
// LeadScan 移植：加载网格文件（STL/OBJ，带光照材质）
// ============================================================================
bool OSGWidget::loadMesh(const QString& filepath)
{
    QByteArray ba = filepath.toUtf8();
    const char* cpath = ba.constData();
    noteRenderActivity();   // 261118 P1-9：网格导入＝数据活动（加载全程 30fps）

    FILE* lf = fopen("E:/workfold/framework/build/mesh_debug.log", "a");
    if (lf) fprintf(lf, "loadMesh: %s\n", cpath);

    // 用 file_io 解析
    Scanner::data::fileio::MeshData mesh;
    std::string spath(cpath);
    m_lastMeshTriangles = 0;   // 261017 失败清 0（树计数消费）
    if (!Scanner::data::fileio::importMesh(spath, mesh) || mesh.vertices.empty()) {
        if (lf) { fprintf(lf, "  importMesh failed\n"); fclose(lf); }
        return false;
    }
    // 261017 三角面计数（索引网格＝indices/3；非索引＝顶点数/3）＋诊断日志
    // （排障：真机首测显示 (0)——扩展名大小写拒载？路径异常？一次日志定位）
    m_lastMeshTriangles = mesh.indices.empty()
        ? mesh.vertices.size() / 3
        : mesh.indices.size() / 3;
    JMW_LOG_INFO("03-OSGWidget",
        "[loadMesh] 解析成功: 顶点={} 索引={} → 三角面={}（{}）",
        mesh.vertices.size(), mesh.indices.size(), m_lastMeshTriangles, spath);

    if (lf) { fprintf(lf, "  verts=%zu indices=%zu\n", mesh.vertices.size(), mesh.indices.size()); fclose(lf); }

    // file_io 点类型为 cv::Point3f——就地转 osg::Vec3 供渲染
    std::vector<osg::Vec3> mv(mesh.vertices.size());
    for (size_t i = 0; i < mesh.vertices.size(); ++i)
        mv[i].set(mesh.vertices[i].x, mesh.vertices[i].y, mesh.vertices[i].z);
    std::vector<osg::Vec3> mn(mesh.normals.size());
    for (size_t i = 0; i < mesh.normals.size(); ++i)
        mn[i].set(mesh.normals[i].x, mesh.normals[i].y, mesh.normals[i].z);

    osg::ref_ptr<osg::Vec3Array> verts = new osg::Vec3Array;
    osg::ref_ptr<osg::Vec3Array> norms = new osg::Vec3Array;
    verts->reserve(mv.size());
    norms->reserve(mv.size());

    if (!mesh.indices.empty()) {
        // 平面法线：用 STL 原始面法线（参照 K2），无平滑
        bool hasNormals = (mn.size() == mv.size());
        for (size_t i = 0; i + 2 < mesh.indices.size(); i += 3) {
            const auto& p0 = mv[mesh.indices[i]];
            const auto& p1 = mv[mesh.indices[i+1]];
            const auto& p2 = mv[mesh.indices[i+2]];
            verts->push_back(p0); verts->push_back(p1); verts->push_back(p2);
            if (hasNormals) {
                norms->push_back(mn[mesh.indices[i]]);
                norms->push_back(mn[mesh.indices[i+1]]);
                norms->push_back(mn[mesh.indices[i+2]]);
            } else {
                osg::Vec3 nm = (p1 - p0) ^ (p2 - p0); nm.normalize();
                norms->push_back(nm); norms->push_back(nm); norms->push_back(nm);
            }
        }
    } else {
        for (const auto& p : mv) verts->push_back(p);
    }

    if (verts->empty()) return false;

    osg::ref_ptr<osg::Geometry> geom = new osg::Geometry;
    geom->setUseVertexBufferObjects(true);
    geom->setVertexArray(verts);
    geom->setNormalArray(norms, osg::Array::BIND_PER_VERTEX);
    geom->addPrimitiveSet(new osg::DrawArrays(GL_TRIANGLES, 0, (int)verts->size()));

    // 着色（261114 十轮·用户定值基色＋十一轮手写渐变）：关光照，顶点色直写。
    // 基色 (20,130,180)＝3.png 对比图实测目标 P50（用户定值命中）；目标为
    // (0,87,114)→(20,130,180)→(70,178,219) 的渐变分布（P5/P50/P95），纯平色
    // 相当于只剩亮半区故观感偏浅。渐变在平滑法线后按 N·L 手写进顶点色。
    osg::ref_ptr<osg::StateSet> ss = geom->getOrCreateStateSet();
    ss->setMode(GL_NORMALIZE, osg::StateAttribute::ON);
    ss->setMode(GL_DEPTH_TEST, osg::StateAttribute::ON);
    ss->setMode(GL_CULL_FACE, osg::StateAttribute::OFF);
    ss->setMode(GL_LIGHTING, osg::StateAttribute::OFF);

    osg::ref_ptr<osg::Geode> geode = new osg::Geode;
    geode->addDrawable(geom);
    osgUtil::Optimizer optimizer;
    optimizer.optimize(geom);
    optimizer.reset();
    // 顶点法线平滑（261114）：STL 平面法线→每三角面一块明暗的马赛克观感，
    // 与 1.jpg 的柔和渐变不同源。手写面积加权平滑（逐面法线累加到三顶点再归一）
    // ——首版用 osgUtil::SmoothingVisitor::smooth 触发跨模块堆破坏（加载网格必崩，
    // 崩点漂移至 pause/OperatorLib——堆破坏典型形态），弃库调用改自有实现。
    {
        const size_t nv = verts->size();
        std::vector<osg::Vec3> acc(nv, osg::Vec3(0.f, 0.f, 0.f));
        const osg::Vec3Array* va = verts.get();
        for (size_t i = 0; i + 2 < nv; i += 3) {
            osg::Vec3 n = ((*va)[i + 1] - (*va)[i]) ^ ((*va)[i + 2] - (*va)[i]);
            acc[i] += n; acc[i + 1] += n; acc[i + 2] += n;
        }
        osg::ref_ptr<osg::Vec3Array> sm = new osg::Vec3Array;
        sm->reserve(nv);
        for (size_t i = 0; i < nv; ++i) { acc[i].normalize(); sm->push_back(acc[i]); }
        geom->setNormalArray(sm, osg::Array::BIND_PER_VERTEX);
        // 明暗渐变（261114 十一轮＋十二轮自动定标）：关光照下顶点色直通屏幕
        // （3.png 左半平色实测 P5=P50=P95 全等 (20,130,180)——无伽马失真实证）。
        // 十一轮教训：固定 ramp 下本马法线大面积正对光（t 中位 0.85），表面全
        // 挤亮端恒"不够深"——目标 t 中位 0.47（半数表面在暗区）。十二轮＝加载时
        // 按本网格实际 N·L 分布定标：中位 t→基色(0.5)、P95→亮端(1.0)、暗端到底。
        // 三锚点＝3.png 右半目标实测：暗(0,87,114)/基(20,130,180)/亮(70,178,221)。
        osg::Vec3 Ln(0.20f, -0.40f, 0.89f); Ln.normalize();
        std::vector<float> dots(nv, 0.f);
        for (size_t i = 0; i < nv; ++i) {
            float t = (*sm)[i] * Ln;
            dots[i] = t < 0.f ? 0.f : (t > 1.f ? 1.f : t);
        }
        std::vector<float> sortedD = dots;
        std::sort(sortedD.begin(), sortedD.end());
        // 261114 十三轮：可见面（朝相机）是全体顶点的偏亮子集——顶点中位在画面
        // 落 P25（5.png 实测 (20,129,178)≈基色），可见中位被顶到 (47,156,202)。
        // 定标锚改用顶点 P78（≈可见中位）→ 画面中位回落基色、暗区下沉。
        const float tMed = sortedD[(nv * 78) / 100];
        const float tHi  = sortedD[(nv * 95) / 100];
        const float dR = 0.f,   dG = 87.f,  dB = 114.f;
        const float bR = 20.f,  bG = 130.f, bB = 180.f;
        const float lR = 70.f,  lG = 178.f, lB = 221.f;
        // 261121 全动态着色改造：蓝渐变与背面绿全部移入片元着色器（眼空间
        // 光向——旋转物体明暗随视角实时变化，取代 261114 加载时烘焙的静态
        // 顶点色）。加载期仅保留分布定标：P78/P95 锚点（261114 十二轮口径，
        // 上方既有 tMed/tHi 声明）经 uniform uTMed/uTHi 传入，对比度标定不丢。
        geom->setNormalArray(sm, osg::Array::BIND_PER_VERTEX);
        {
            osg::ref_ptr<osg::StateSet> ss = geode->getOrCreateStateSet();
            osg::ref_ptr<osg::Uniform> uTMed = new osg::Uniform("uTMed", tMed);
            osg::ref_ptr<osg::Uniform> uTHi  = new osg::Uniform("uTHi", tHi);
            ss->addUniform(uTMed.get());
            ss->addUniform(uTHi.get());
        }
        geom->dirtyGLObjects();
    }
    // 261121 动态着色器：眼空间光向 L=(0.20,-0.40,0.89)（对角布光沿 261114
    // 定标口径）；N·L → 蓝渐变（暗(0,87,114)/基(20,130,180)/亮(70,178,221)）；
    // 背面判定 N·V < -0.2 → 鲜绿 (49,219,71)（死区沿十五轮口径）。相机在眼
    // 空间恒为原点 → 视线方向 = normalize(-fragPos)，零 uniform 管线。
    {
        static const char* kMeshVertSrc =
            "varying vec3 vN; varying vec3 vP;\n"
            "void main() {\n"
            "  vN = gl_NormalMatrix * gl_Normal;\n"
            "  vec4 ep = gl_ModelViewMatrix * gl_Vertex;\n"
            "  vP = ep.xyz;\n"
            "  gl_Position = gl_ProjectionMatrix * ep;\n"
            "}\n";
        static const char* kMeshFragSrc =
            "varying vec3 vN; varying vec3 vP;\n"
            "uniform float uTMed; uniform float uTHi;\n"
            "void main() {\n"
            "  vec3 n = normalize(vN);\n"
            "  vec3 v = normalize(-vP);\n"
            "  if (dot(n, v) < -0.2) {\n"
            "    gl_FragColor = vec4(49.0/255.0, 219.0/255.0, 71.0/255.0, 1.0);\n"
            "    return;\n"
            "  }\n"
            "  vec3 L = normalize(vec3(0.20, -0.40, 0.89));\n"
            "  float t0 = clamp(dot(n, L), 0.0, 1.0);\n"
            "  float t;\n"
            "  if (t0 <= uTMed) t = (uTMed > 1e-4) ? 0.5 * t0 / uTMed : 0.0;\n"
            "  else t = (uTHi - uTMed > 1e-4) ? 0.5 + 0.5 * (t0 - uTMed) / (uTHi - uTMed) : 1.0;\n"
            "  t = clamp(t, 0.0, 1.0);\n"
            "  vec3 dark = vec3(0.0, 87.0, 114.0) / 255.0;\n"
            "  vec3 base = vec3(20.0, 130.0, 180.0) / 255.0;\n"
            "  vec3 lite = vec3(70.0, 178.0, 221.0) / 255.0;\n"
            "  vec3 c = (t <= 0.5) ? mix(dark, base, t * 2.0)\n"
            "                      : mix(base, lite, (t - 0.5) * 2.0);\n"
            "  gl_FragColor = vec4(c, 1.0);\n"
            "}\n";
        osg::ref_ptr<osg::Program> prog = new osg::Program;
        prog->addShader(new osg::Shader(osg::Shader::VERTEX, kMeshVertSrc));
        prog->addShader(new osg::Shader(osg::Shader::FRAGMENT, kMeshFragSrc));
        osg::ref_ptr<osg::StateSet> ss = geode->getOrCreateStateSet();
        ss->setAttribute(prog);
        ss->setMode(GL_LIGHTING, osg::StateAttribute::OFF);
        ss->setMode(GL_DEPTH_TEST, osg::StateAttribute::ON);
        ss->setMode(GL_CULL_FACE, osg::StateAttribute::OFF);
    }
    // 261212 已有模型（扫描/全局优化后进入后处理）时保留当前相机视角，不触发 250ms 旋转复位（「蹦一圈」）；
    // 仅空场景（如文件导入网格先 clearScene）才自动取景。
    const bool hadContent = m_meshGeode.valid() || m_liveMeshGeode.valid()
        || (m_laserGeode.valid() && m_laserGeode->getNumDrawables() > 0)
        || (m_cloudGeom.valid() && m_cloudGeom->getVertexArray() != nullptr
            && m_cloudGeom->getVertexArray()->getNumElements() > 0);
    clearLiveMesh();
    // 261121 网格成员化：新载换旧（多次 loadMesh 不再叠加）＋按当前开关应用可见性
    if (m_meshGeode.valid())
        m_root->removeChild(m_meshGeode);
    m_meshGeode = geode;
    geode->setNodeMask(m_meshVisible ? ~0u : 0u);
    m_root->addChild(geode);

    // 仅空场景首次导入时自动取景；已有扫描/优化模型时原地替换、不甩动视角
    if (!hadContent) {
        osg::BoundingSphere bs = m_root->getBound();
        if (bs.valid() && bs.radius() > 0 && m_viewer.valid()) {
            double r = bs.radius();
            osg::Vec3d c(bs.center());
            osg::Vec3d eye(c.x(), c.y() - r * 3.0, c.z() + r * 0.5);
            osg::Vec3d up(0, 0, 1);

            double zNear = r * 0.1;
            double zFar = r * 100.0;
            const osg::GraphicsContext::Traits* traits = m_gw->getTraits();
            double aspect = static_cast<double>(traits->width) / static_cast<double>(traits->height);
            m_viewer->getCamera()->setProjectionMatrixAsPerspective(30.0, aspect, zNear, zFar);
            m_userProjection = m_viewer->getCamera()->getProjectionMatrix();

            m_viewLocked = false;
            // 261120 R3-B5：瞬时落位退役（漏转站点）——loadMesh 导入路径同走平滑目标
            setCameraTargetSmooth(eye, c, up, 250.0, "mesh");
        }
    }
    update();

    return true;
}

// ============================================================================
// LeadScan 移植：加载标志点（点精灵版——无法线数据时的回退）
// ============================================================================
void OSGWidget::loadMarkerPoints(const std::vector<osg::Vec3>& markers,
                                 const osg::Vec4& color)
{
    (void)color;   // 颜色参数退役：同心圆贴图样式（用户口径 2026-08-31）
    if (markers.empty()) return;
    noteRenderActivity();   // 261118 P1-9：标志点推＝数据活动

    if (!m_markerRoot || m_markerRoot->getNumParents() == 0) {
        // clearScene() 会 removeChildren 但不置空延迟指针——重建判定按"是否
        // 仍在场景树"（getNumParents==0=已被 clear，须重建重挂），否则二次
        // 扫描标志点永不显示（指针非空跳过创建，几何悬空在场景外）
        m_markerRoot = new osg::Group;
        m_markerGeode = new osg::Geode;
        m_markerGeom = new osg::Geometry;
        m_markerGeom->setUseVertexBufferObjects(true);
        m_markerGeom->setUseDisplayList(false);
        m_markerGeom->setDataVariance(osg::Object::DYNAMIC);
        m_markerGeode->addDrawable(m_markerGeom);
        m_markerRoot->addChild(m_markerGeode);
        m_root->addChild(m_markerRoot);

        // 同心圆样式（POINTS+点精灵路径——billboard 管线实测不可见弃用）：
        // 纹理 64×64 外黑环+内白圆（内6外10 比例），点尺寸 24px
        const int S = 64;
        QImage q(S, S, QImage::Format_RGBA8888);
        q.fill(Qt::transparent);
        {
            QPainter p(&q);
            p.setRenderHint(QPainter::Antialiasing);
            p.setPen(Qt::NoPen);
            p.setBrush(QColor(15, 15, 15, 255));
            p.drawEllipse(2, 2, S - 4, S - 4);
            const int inner = S * 36 / 60;   // 内径 = 外径 × 0.6（6/10）
            p.setBrush(QColor(250, 250, 250, 255));
            p.drawEllipse((S - inner) / 2, (S - inner) / 2, inner, inner);
        }
        m_markerTexture = new osg::Texture2D;
        osg::ref_ptr<osg::Image> img = new osg::Image;
        auto* px = new unsigned char[S * S * 4];
        std::memcpy(px, q.constBits(), static_cast<size_t>(S * S * 4));
        img->setImage(S, S, 1, GL_RGBA, GL_RGBA, GL_UNSIGNED_BYTE, px, osg::Image::USE_NEW_DELETE);
        m_markerTexture->setImage(img.get());
        // 过滤器必须显式 LINEAR：默认 MIN_FILTER=LINEAR_MIPMAP_LINEAR 而 setImage
        // 不自动生成 mipmap——采样全透明=点不可见（本次"无显示"根因）
        m_markerTexture->setFilter(osg::Texture::MIN_FILTER, osg::Texture::LINEAR);
        m_markerTexture->setFilter(osg::Texture::MAG_FILTER, osg::Texture::LINEAR);

        osg::StateSet* ss = m_markerRoot->getOrCreateStateSet();
        osg::ref_ptr<osg::Point> pointSize = new osg::Point;
        pointSize->setSize(24.0f);
        ss->setAttribute(pointSize);
        ss->setTextureAttributeAndModes(0, m_markerTexture.get(), osg::StateAttribute::ON);
        ss->setMode(GL_BLEND, osg::StateAttribute::ON);
        ss->setRenderingHint(osg::StateSet::TRANSPARENT_BIN);
        // 点精灵（纹理贴到点光栅上）
        osg::ref_ptr<osg::PointSprite> sprite = new osg::PointSprite;
        ss->setAttributeAndModes(sprite.get(), osg::StateAttribute::ON);
        ss->setMode(GL_LIGHTING, osg::StateAttribute::OFF);

        m_markerCoords = new osg::Vec3Array;
        m_markerColors = new osg::Vec4ubArray;
        m_leftCamViewApplied = false;    // 新会话首点——左相机视角重新设置
    }

    m_markerRoot->setNodeMask(m_markersVisible ? ~0u : 0u);   // 重建后承袭开关
    m_markerCoords->assign(markers.begin(), markers.end());
    m_markerColors = new osg::Vec4ubArray;
    m_markerColors->resize(markers.size(), osg::Vec4ub(255, 255, 255, 255));  // 白（贴图调制；Vec4ub——套索命中/删除链颜色路径统一）
    m_markerGeom->setVertexArray(m_markerCoords);
    m_markerGeom->setColorArray(m_markerColors);
    m_markerGeom->setColorBinding(osg::Geometry::BIND_PER_VERTEX);
    // 首次须 addPrimitiveSet：空图元列表上 setPrimitiveSet(0,...) 被 OSG 静默
    // 忽略（i<size 检查）——标志点从未渲染的根因（2026-08-31）
    if (m_markerGeom->getNumPrimitiveSets() == 0)
        m_markerGeom->addPrimitiveSet(new osg::DrawArrays(osg::DrawArrays::POINTS, 0, (int)markers.size()));
    else
        m_markerGeom->setPrimitiveSet(0, new osg::DrawArrays(osg::DrawArrays::POINTS, 0, (int)markers.size()));

    // 扫描视图跟框（生长感知+节流+交互避让；取景=左相机视角）——每次标志点
    // 到达都检查：半径带外（±20%）重设视角。此前"首点一次制"在场景含残留
    // 大物体时取景过远，点过小"看不见"，须导入触发 fit 才可见（2026-08-31）
    maybeAutoFrame();
}

// ============================================================================
// 定向圆盘版（2026-09-05）：按重建法线做世界系固定朝向圆盘——标志点与法线
// 不随视角变化（转视角盘不动、侧看变扁＝物理正确）；点精灵版永远正对相机为
// 旧观感。每标志点一 quad（4 顶点同盘），套索命中/alpha0 删除对 4 顶点全生效。
// ============================================================================
void OSGWidget::loadMarkerPoints(const std::vector<osg::Vec3>& markers,
                                 const std::vector<osg::Vec3>& normals)
{
    if (markers.empty()) return;
    noteRenderActivity();   // 261118 P1-9：标志点推＝数据活动
    // 排障插桩（260927 标志点不显示）：圆盘版入口留痕——261120 R3-B3 降频：
    // 泵 330ms 一推＝3 条/s 刷屏（D-24 曾清 setLaserPointWorldSize 的同类
    // 30 条/s 问题，此处漏网）；照抄 maybeAutoFrame sVfLastDiag 模式限 3s
    //（首次立即打；UI 线程调用——static 无竞争）
    static std::chrono::steady_clock::time_point sMkLastDiag{};
    {
        const auto now = std::chrono::steady_clock::now();
        if (now - sMkLastDiag >= std::chrono::seconds(3)) {
            osg::BoundingBox bb;
            for (const auto& p : markers) bb.expandBy(p);
            JMW_LOG_INFO("03-OSGWidget",
                "[标志点排障] 圆盘版加载 n={} 半径={}mm 包围盒=[{:.0f},{:.0f},{:.0f}]"
                "~[{:.0f},{:.0f},{:.0f}] 可见={} nodeMask=0x{:x}",
                markers.size(), m_markerDiscRadiusMm,
                bb.xMin(), bb.yMin(), bb.zMin(), bb.xMax(), bb.yMax(), bb.zMax(),
                m_markersVisible, m_markerRoot ? m_markerRoot->getNodeMask() : 0u);
            sMkLastDiag = now;
        }
    }

    if (!m_markerRoot || m_markerRoot->getNumParents() == 0) {
        // 重建判定/贴图同点精灵版（复用同心圆贴图）
        m_markerRoot = new osg::Group;
        m_markerGeode = new osg::Geode;
        m_markerGeom = new osg::Geometry;
        m_markerGeom->setUseVertexBufferObjects(true);
        m_markerGeom->setUseDisplayList(false);
        m_markerGeom->setDataVariance(osg::Object::DYNAMIC);
        m_markerGeode->addDrawable(m_markerGeom);
        m_markerRoot->addChild(m_markerGeode);
        m_root->addChild(m_markerRoot);

        const int S = 64;
        QImage q(S, S, QImage::Format_RGBA8888);
        q.fill(Qt::transparent);
        {
            QPainter p(&q);
            p.setRenderHint(QPainter::Antialiasing);
            p.setPen(Qt::NoPen);
            p.setBrush(QColor(15, 15, 15, 255));
            p.drawEllipse(2, 2, S - 4, S - 4);
            const int inner = S * 36 / 60;   // 内径 = 外径 × 0.6
            p.setBrush(QColor(250, 250, 250, 255));
            p.drawEllipse((S - inner) / 2, (S - inner) / 2, inner, inner);
        }
        m_markerTexture = new osg::Texture2D;
        osg::ref_ptr<osg::Image> img = new osg::Image;
        auto* px = new unsigned char[S * S * 4];
        std::memcpy(px, q.constBits(), static_cast<size_t>(S * S * 4));
        img->setImage(S, S, 1, GL_RGBA, GL_RGBA, GL_UNSIGNED_BYTE, px, osg::Image::USE_NEW_DELETE);
        m_markerTexture->setImage(img.get());
        m_markerTexture->setFilter(osg::Texture::MIN_FILTER, osg::Texture::LINEAR);
        m_markerTexture->setFilter(osg::Texture::MAG_FILTER, osg::Texture::LINEAR);

        osg::StateSet* ss = m_markerRoot->getOrCreateStateSet();
        ss->setTextureAttributeAndModes(0, m_markerTexture.get(), osg::StateAttribute::ON);
        ss->setMode(GL_BLEND, osg::StateAttribute::ON);
        ss->setRenderingHint(osg::StateSet::TRANSPARENT_BIN);
        ss->setMode(GL_LIGHTING, osg::StateAttribute::OFF);
        m_markerCoords = new osg::Vec3Array;
        m_markerColors = new osg::Vec4ubArray;
        m_leftCamViewApplied = false;
    }

    m_markerRoot->setNodeMask(m_markersVisible ? ~0u : 0u);   // 重建后承袭开关

    // 圆盘几何：中心＋重建法线 → 切平面基（t,b）→ 四角 quad
    const float r = m_markerDiscRadiusMm;
    const size_t n = markers.size();
    osg::ref_ptr<osg::Vec3Array> verts = new osg::Vec3Array;
    osg::ref_ptr<osg::Vec3Array> norms = new osg::Vec3Array;
    osg::ref_ptr<osg::Vec4ubArray> cols = new osg::Vec4ubArray;
    osg::ref_ptr<osg::Vec2Array> uv = new osg::Vec2Array;
    osg::ref_ptr<osg::DrawElementsUShort> quads =
        new osg::DrawElementsUShort(osg::PrimitiveSet::QUADS);
    verts->reserve(n * 4);
    norms->reserve(n * 4);
    cols->reserve(n * 4);
    uv->reserve(n * 4);
    quads->reserve(n * 4);

    for (size_t i = 0; i < n; ++i) {
        osg::Vec3 nr(0.0f, 0.0f, 1.0f);
        if (i < normals.size()) {
            osg::Vec3 cand(normals[i][0], normals[i][1], normals[i][2]);
            if (cand.length2() > 1e-12f) { cand.normalize(); nr = cand; }
        }
        // 切平面基：参考轴取 z，近平行时退 x
        osg::Vec3 ref(0.0f, 0.0f, 1.0f);
        if (std::fabs(nr * ref) > 0.99f) ref = osg::Vec3(1.0f, 0.0f, 0.0f);
        osg::Vec3 t = ref ^ nr;                   // 叉积＝切向
        t.normalize();
        const osg::Vec3 b = nr ^ t;

        const osg::Vec3& c = markers[i];
        const osg::Vec3 tR = t * r, bR = b * r;
        const unsigned short base = static_cast<unsigned short>(i * 4);
        // 四角（面向法线正方向的绕序）
        verts->push_back(c - tR - bR); uv->push_back(osg::Vec2(0, 0));
        verts->push_back(c + tR - bR); uv->push_back(osg::Vec2(1, 0));
        verts->push_back(c + tR + bR); uv->push_back(osg::Vec2(1, 1));
        verts->push_back(c - tR + bR); uv->push_back(osg::Vec2(0, 1));
        for (int k = 0; k < 4; ++k) {
            norms->push_back(nr);
            cols->push_back(osg::Vec4ub(255, 255, 255, 255));   // 白（贴图调制）
            quads->push_back(base + k);
        }
    }

    m_markerGeom->setVertexArray(verts.get());
    m_markerGeom->setNormalArray(norms.get());
    m_markerGeom->setNormalBinding(osg::Geometry::BIND_PER_VERTEX);
    m_markerGeom->setColorArray(cols.get());
    m_markerGeom->setColorBinding(osg::Geometry::BIND_PER_VERTEX);
    m_markerGeom->setTexCoordArray(0, uv.get());
    m_markerGeom->removePrimitiveSet(0, m_markerGeom->getNumPrimitiveSets());
    m_markerGeom->addPrimitiveSet(quads.get());

    m_markerCoords = verts;                       // 圈选命中读顶点（4/盘）
    m_markerColors = cols;
    maybeAutoFrame();
}

// ============================================================================
// 左相机视角——重建坐标系即左相机系（原点=左相机光心，+z 朝场景，y 向下）。
// eye 置于点云中心正后方（沿 -z），看向中心，up=(0,-1,0)——画面方向与左
// 相机原图一致（用户口径 2026-08-31）
// ============================================================================
// 261017 方块点尺寸注入：体素边长 mm（P-分辨率档值，存原值——屏幕边长在
// 着色器按 √档值×8 平方根映射，覆盖 27 档全区间 2~64px）；<=0 回退固定 4px。
// 几何未建时仅记账（loadLaserPoints 重建时按此初始化 uniform）；已建即时生效
void OSGWidget::setLaserPointWorldSize(float worldMm)
{
    const float v = worldMm > 0.0f ? worldMm : 0.0f;
    // 261211（沙盒 P0-4）：值未变早退——调用方每次激光推送都调本函数（app 两处
    // 推送 lambda），原先每次重设 uniform 并打一条日志（约 30 条/秒）
    if (v == m_laserPointWorldMm) return;
    m_laserPointWorldMm = v;
    if (m_laserWorldSizeUni) m_laserWorldSizeUni->set(m_laserPointWorldMm);
    JMW_LOG_INFO("03-OSGWidget",
        "[OSGWidget] 激光方块点尺寸: 体素 {}mm（√映射→约 {}px @800mm 口径，clamp[5,24]；0=固定 4px）",
        worldMm, worldMm > 0.0f ? 12.0 * std::sqrt(static_cast<double>(worldMm)) * 1900.0 / 800.0 : 4.0);
}

namespace {

// 261205 头灯着色开关（缺省开）：env JMW_LASER_SHADE=0 或运行目录存在空文件
// config/laser_shade_off.flag 即关——07 侧同名开关同时停发法线
bool osgLaserShadeOn() {
    static const bool on = [] {
        if (const char* e = std::getenv("JMW_LASER_SHADE"); e != nullptr && e[0] == '0') return false;
        std::error_code ec;
        return !std::filesystem::exists(std::filesystem::path("config") / "laser_shade_off.flag", ec);
    }();
    return on;
}
constexpr float kOsgLaserShadeAmb = 0.35f;   // 环境光下限：明暗范围 35%~100%

// 点法线（单位向量，与点等长）→ 归一化短整型（aNrm）。越界/零长/非有限→(0,0,0)
//（着色器判为未知→该点不着色）
osg::Vec3s osgPackLaserNormal(const std::vector<osg::Vec3>* normals, size_t i) {
    if (normals == nullptr || i >= normals->size()) return osg::Vec3s(0, 0, 0);
    const osg::Vec3& n = (*normals)[i];
    const float l = n.length();
    if (!std::isfinite(l) || l < 1e-6f) return osg::Vec3s(0, 0, 0);
    auto q = [l](float v) {
        const float t = v / l * 32767.0f;
        return static_cast<short>(t > 32767.0f ? 32767 : (t < -32767.0f ? -32767 : t));
    };
    return osg::Vec3s(q(n.x()), q(n.y()), q(n.z()));
}

// 激光块的法线属性绑定（aNrm＝通用属性 9，与 applySquarePointState 的
// addBindAttribLocation 同值；BIND_PER_VERTEX）
void osgBindLaserNormals(osg::Geometry* geom, osg::Vec3sArray* normals) {
    geom->setVertexAttribArray(9, normals);
    geom->setVertexAttribBinding(9, osg::Geometry::BIND_PER_VERTEX);
}

} // namespace

// ============================================================================
// 261103 激光分块几何辅助：块创建/归属/基址/重灌/块尾补点
// ============================================================================
OSGWidget::LaserChunk OSGWidget::laserNewChunk()
{
    LaserChunk ch;
    ch.geom = new osg::Geometry;
    ch.geom->setUseVertexBufferObjects(true);
    ch.geom->setUseDisplayList(false);
    ch.geom->setDataVariance(osg::Object::DYNAMIC);
    ch.coords = new osg::Vec3Array;
    ch.corners = new osg::Vec2Array;
    ch.colors = new osg::Vec4ubArray;
    // 261205 逐点法线：归一化短整型（VertexArrayState 按 array->getNormalize() 传
    // glVertexAttribPointer——着色器 aNrm 直接得 [-1,1]）
    ch.normals = new osg::Vec3sArray;
    ch.normals->setNormalize(true);
    // 容量一次到位：后续 resize 只到已填数×4（OSG 按数组**当前长度**上传
    // VBO——块半满只传半块；容量内增长零再分配）
    ch.coords->reserve(kLaserChunkPts * 4);
    ch.colors->reserve(kLaserChunkPts * 4);
    ch.normals->reserve(kLaserChunkPts * 4);
    // 261211（沙盒 P1-11）角属性静态化：建块时一次填满整块容量并标 STATIC——
    // 四角取值只取决于"顶点序号 mod 4"，与块内点数无关；此后追加/重灌不再
    // resize、不写值、不 dirty（DrawArrays 的 count 决定实际画多少顶点）。
    // 收益：追加与重灌每次少重传 8B/顶点（产线口径 30→22B/顶点，约 -27%）
    {
        static const osg::Vec2 kC[4] = {osg::Vec2(-1.f, -1.f), osg::Vec2(1.f, -1.f),
                                        osg::Vec2(1.f, 1.f), osg::Vec2(-1.f, 1.f)};
        ch.corners->resize(kLaserChunkPts * 4);
        for (size_t i = 0; i < kLaserChunkPts * 4; ++i)
            (*ch.corners)[i] = kC[i & 3];
        ch.corners->setDataVariance(osg::Object::STATIC);
    }
    ch.geom->setVertexArray(ch.coords.get());
    // aCorner 绑定 8（与 applySquarePointState 的 addBindAttribLocation 同值）
    // ＋BIND_PER_VERTEX——缺角属性绑定＝4 顶点重合零面积（激光不显示旧根因）
    ch.geom->setVertexAttribArray(8, ch.corners.get());
    ch.geom->setVertexAttribBinding(8, osg::Geometry::BIND_PER_VERTEX);
    osgBindLaserNormals(ch.geom.get(), ch.normals.get());   // 261205 aNrm＝9
    ch.geom->setColorArray(ch.colors.get(), osg::Array::BIND_PER_VERTEX);
    ch.geom->addPrimitiveSet(new osg::DrawArrays(osg::DrawArrays::QUADS, 0, 0));
    m_laserGeode->addDrawable(ch.geom.get());
    return ch;
}

const OSGWidget::LaserChunk* OSGWidget::laserChunkOf(const osg::Geometry* g) const
{
    if (!g) return nullptr;
    for (const auto& ch : m_laserChunks)
        if (ch.geom.get() == g) return &ch;
    return nullptr;   // 块数 ≤ 数百——线性查可忽略
}

OSGWidget::LaserChunk* OSGWidget::laserChunkOf(osg::Geometry* g)
{
    return const_cast<LaserChunk*>(
        static_cast<const OSGWidget*>(this)->laserChunkOf(g));
}

size_t OSGWidget::laserChunkBase(const LaserChunk* target) const
{
    size_t base = 0;
    for (const auto& ch : m_laserChunks) {
        if (&ch == target) break;
        base += ch.pts;
    }
    return base;
}

// 全量按块重灌（loadLaserPoints 主体）：块对象**复用不销毁**（撤销账本持块
// 几何裸指针，销毁＝悬垂）；点数缩小时多余块清零保留（count=0 不画），再
// 增长时原对象续用。重灌按满块顺序打包——除尾块外恒满，全局点序与融合云一致
void OSGWidget::laserRebuildChunks(const std::vector<osg::Vec3>& laser,
                                   const std::vector<osg::Vec3>* normals)
{
    const size_t n = laser.size();
    const size_t nChunks = (n + kLaserChunkPts - 1) / kLaserChunkPts;
    while (m_laserChunks.size() < nChunks)
        m_laserChunks.push_back(laserNewChunk());

    const osg::Vec4ub kLaserColor(0, 154, 205, 255);   // 261114 对齐原版杰模点云色（modelImport.cpp 硬编码 (0.0,0.6039,0.8039)）——原值 (134,206,250) 系 LeadScan 网格材质色误作点色，恒偏浅
    for (size_t ci = 0; ci < m_laserChunks.size(); ++ci) {
        LaserChunk& ch = m_laserChunks[ci];
        const size_t base = ci * kLaserChunkPts;
        const size_t cnt = base < n ? std::min(kLaserChunkPts, n - base) : 0;
        ch.pts = cnt;
        // 261211（产线侧对应沙盒 P1-5 的目的——免周期性整幅重传；机制不同：产线
        // 推送只带增量，沙盒"每泵喂一块"的轮换搬不过来）：坐标/法线**先比对后
        // 写**——内容未变的数组不 dirty，OSG 就不重传这块 VBO。比对只看每点第 0
        // 个顶点（追加/重灌写入口径＝4 顶点同值；坐标按位比较）；一旦发现不同，
        // 从该点起全部照写，之前的点已逐点验证相等。colors 每次照旧重置并
        // dirty——待物理化删除的隐藏态靠重灌重建，不参与比对。
        bool coordsSame = (ch.coords->size() == cnt * 4);
        bool normalsSame = (ch.normals->size() == cnt * 4);
        if (!coordsSame) ch.coords->resize(cnt * 4);
        if (!normalsSame) ch.normals->resize(cnt * 4);
        ch.colors->assign(cnt * 4, kLaserColor);   // 默认＝导入点云色（LeadScan 浅蓝）
        for (size_t i = 0; i < cnt; ++i) {
            const auto& p = laser[base + i];
            const osg::Vec3s nn = osgPackLaserNormal(normals, base + i);
            if (coordsSame)
                coordsSame = (std::memcmp(&(*ch.coords)[i * 4], &p, sizeof(float) * 3) == 0);
            if (normalsSame) normalsSame = ((*ch.normals)[i * 4] == nn);
            if (!coordsSame) {
                for (int c = 0; c < 4; ++c) (*ch.coords)[i * 4 + c] = p;
            }
            if (!normalsSame) {
                for (int c = 0; c < 4; ++c) (*ch.normals)[i * 4 + c] = nn;
            }
        }
        // 重灌后块内数组即权威（编辑链曾以副本替换绑定——统一重拴成员数组）
        ch.geom->setVertexArray(ch.coords.get());
        ch.geom->setVertexAttribArray(8, ch.corners.get());
        ch.geom->setVertexAttribBinding(8, osg::Geometry::BIND_PER_VERTEX);
        osgBindLaserNormals(ch.geom.get(), ch.normals.get());
        ch.geom->setColorArray(ch.colors.get(), osg::Array::BIND_PER_VERTEX);
        // 260915：同指针 setVertexArray 早退不重传 VBO——原地改必须显式 dirty
        // 261211：坐标/法线未变则不 dirty（见上）；corners 建块起静态、不再 dirty
        if (!coordsSame) ch.coords->dirty();
        ch.colors->dirty();
        if (!normalsSame) ch.normals->dirty();
        // 261103 质量审查建议 1/2：包围盒随重灌刷新＋DrawArrays 原地改 count
        ch.geom->dirtyBound();
        if (auto* da = dynamic_cast<osg::DrawArrays*>(ch.geom->getPrimitiveSet(0)))
            da->setCount(static_cast<int>(cnt * 4));
        else
            ch.geom->setPrimitiveSet(
                0, new osg::DrawArrays(osg::DrawArrays::QUADS, 0,
                                       static_cast<int>(cnt * 4)));
    }
    // 待物理化删除的融合云下标＝其 4 顶点 alpha=0 隐藏（周期重推不复活——
    // 物理化在就绪态续采/完成前）。全局点下标→块号/块内偏移（满块打包直除）
    for (uint32_t vi : m_pendingCloudDel) {
        if (vi >= n) continue;
        const size_t ci = vi / kLaserChunkPts;
        if (ci >= m_laserChunks.size()) continue;
        const size_t li = (vi % kLaserChunkPts) * 4;
        auto& cols = *m_laserChunks[ci].colors;
        for (int c = 0; c < 4; ++c)
            cols[li + c] = osg::Vec4ub(0, 0, 0, 0);
    }
}

// 块尾补点（追加路径主体）：resize 到已填数×4 后写值并 dirty——只标脏本块，
// OSG 仅重传本块 VBO（分块根治整幅重传的关键路径）
void OSGWidget::laserAppendRange(LaserChunk& ch, const std::vector<osg::Vec3>& add,
                                 const std::vector<osg::Vec3>* normals, size_t from, size_t cnt)
{
    const osg::Vec4ub kLaserColor(0, 154, 205, 255);   // 261114 对齐原版杰模点云色（modelImport.cpp 硬编码 (0.0,0.6039,0.8039)）——原值 (134,206,250) 系 LeadScan 网格材质色误作点色，恒偏浅
    const size_t v0 = ch.pts * 4;
    ch.coords->resize(v0 + cnt * 4);
    ch.colors->resize(v0 + cnt * 4, kLaserColor);
    ch.normals->resize(v0 + cnt * 4);   // 261205（零填充=(0,0,0)，下方逐点覆写）
    for (size_t i = 0; i < cnt; ++i) {
        const auto& p = add[from + i];
        const osg::Vec3s nn = osgPackLaserNormal(normals, from + i);   // 261205 视线法线
        for (int c = 0; c < 4; ++c) {
            (*ch.coords)[v0 + i * 4 + c] = p;
            (*ch.colors)[v0 + i * 4 + c] = kLaserColor;
            (*ch.normals)[v0 + i * 4 + c] = nn;
        }
    }
    ch.pts += cnt;
    // corners 建块时已按整块容量填满（261211 静态化）——追加不再 resize/写值/dirty
    ch.coords->dirty();
    ch.colors->dirty();
    ch.normals->dirty();
    // 261103 质量审查建议 1/2：包围盒随追加刷新（防扫描移区后新点被视锥剔除
    // 藏掉）＋DrawArrays 原地改 count（免每追加一次小对象分配）
    ch.geom->dirtyBound();
    if (auto* da = dynamic_cast<osg::DrawArrays*>(ch.geom->getPrimitiveSet(0)))
        da->setCount(static_cast<int>(ch.pts * 4));
    else
        ch.geom->setPrimitiveSet(
            0, new osg::DrawArrays(osg::DrawArrays::QUADS, 0,
                                   static_cast<int>(ch.pts * 4)));
}

// 261103 增量追加（分块版）：尾块补 4 顶点/点、写满开新块——只标脏被写块，
// 重传量从整幅（200 万点≈192MB/次）降到单块（kLaserChunkPts=16384→≈1.6MB，
// 261118 P0-3；原 65536 块为 6.3MB）。老段坐标/角/色
// 零重建（消费线程增量推送「只渲染增加的点」口径不变；UI 线程百万级重建
// 循环与整幅 VBO 重传全免）。显示总点数由 MainWindow 帽控
void OSGWidget::appendLaserPoints(const std::vector<osg::Vec3>& add,
                                  const std::vector<osg::Vec3>* normals) {
    if (add.empty()) return;
    noteRenderActivity();   // 261118 P1-9：激光增量＝数据活动
    if (!m_laserRoot || m_laserRoot->getNumParents() == 0 || m_laserChunks.empty()) {
        loadLaserPoints(add, normals);   // 未建几何＝首推，走全量路径
        return;
    }
    m_laserRoot->setNodeMask(m_laserVisible ? ~0u : 0u);
    const size_t n = add.size();
    size_t done = 0;
    while (done < n) {
        LaserChunk& ch = m_laserChunks.back();
        if (ch.pts >= kLaserChunkPts) {
            m_laserChunks.push_back(laserNewChunk());   // 尾块写满＝开新块
            continue;
        }
        const size_t take = std::min(kLaserChunkPts - ch.pts, n - done);
        laserAppendRange(ch, add, normals, done, take);
        done += take;
    }
}

void OSGWidget::loadLaserPoints(const std::vector<osg::Vec3>& laser,
                                const std::vector<osg::Vec3>* normals)
{
    if (laser.empty()) return;
    noteRenderActivity();   // 261118 P1-9：激光全量推＝数据活动
    if (!m_laserRoot || m_laserRoot->getNumParents() == 0) {
        // 重建判定同标志点（clearScene 摘除后指针不置空的坑）。clearScene 已
        // 清撤销账本——旧块几何随块表清空析构，无悬垂风险
        m_laserRoot = new osg::Group;
        m_laserGeode = new osg::Geode;
        m_laserChunks.clear();
        m_laserRoot->addChild(m_laserGeode);
        m_root->addChild(m_laserRoot);

        // 261017 方块点 v3（用户口径：一个点显示成一个方块）：GL_POINTS 光栅在
        // 本机驱动+8x MSAA 下实测恒呈圆点（三轮实测）——弃点路线，改**真四边
        // 形**：每点扩 4 顶点（aCorner 四角），共享方块材质（applySquarePoint
        // State——仓库快照/导入云同源）。上版缺 setVertexAttribBinding(8)＝角属
        // 性未启用→4 顶点重合零面积＝扫描中激光不显示的根因。
        // 261103 分块：块几何逐块挂 m_laserGeode（材质/混合状态在 root 级共享）
        applySquarePointState(m_laserRoot->getOrCreateStateSet(), m_laserRoot.get());
        m_laserRoot->getOrCreateStateSet()->setMode(GL_LIGHTING, osg::StateAttribute::OFF);
        // 混合开：软删 alpha=0 隐藏（05 P4b 激光删除链——旧版 BIND_OVERALL
        // 单色无逐顶点色，套索删除 dynamic_cast 失败直接跳过＝删了没反应）
        m_laserRoot->getOrCreateStateSet()->setMode(GL_BLEND, osg::StateAttribute::ON);
        osg::ref_ptr<osg::BlendFunc> lbf = new osg::BlendFunc;
        lbf->setFunction(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        m_laserRoot->getOrCreateStateSet()->setAttribute(lbf);
        // 261205 头灯着色（视线法线）：只给激光根挂 uShadeMode（仓库快照/导入云
        // 不挂＝缺省 0 不着色）；env JMW_LASER_SHADE=0 关
        m_laserRoot->getOrCreateStateSet()->addUniform(
            new osg::Uniform("uShadeMode", osgLaserShadeOn() ? 1.0f : 0.0f));
        m_laserRoot->getOrCreateStateSet()->addUniform(
            new osg::Uniform("uShadeAmb", kOsgLaserShadeAmb));
    }
    m_laserRoot->setNodeMask(m_laserVisible ? ~0u : 0u);      // 重建后承袭开关
    // 261103 分块重灌：坐标重复 4 份/点＋角属性＋逐顶点色（默认 LeadScan 浅
    // 蓝；待物理化删除点 alpha=0）——重灌细节见 laserRebuildChunks
    laserRebuildChunks(laser, normals);
    static std::atomic<uint64_t> s_laserLoadCnt{0};
    if (const auto k = s_laserLoadCnt.fetch_add(1); k % 30 == 0) {
        JMW_LOG_INFO("03-OSGWidget",
            "[OSGWidget] 激光点渲染（分块 quad）: {} 点 / {} 块（第 {} 次）nodeMask={} parents={}",
            laser.size(), m_laserChunks.size(), k + 1,
            m_laserRoot->getNodeMask(), m_laserRoot->getNumParents());
    }
    // 261029 扫描激光路径同标志点口径：取景走 maybeAutoFrame（左相机视角＋
    // 半径带/1s 节流/避让拖拽）——MainWindow 的强制 autoFitCamera（LeadScan
    // 斜视角）会在每次全量推后踩掉左相机视角（扫描中视角不对根因）
    maybeAutoFrame();
}

// ============================================================================
// 左相机视角（实现）——eye 沿 -z 看向点云中心、up=-y（OpenCV 系 y 向下）
// 261004 稳健化：取景基准优先 robustMarkerBounds（中位数中心＋90 分位半径）——
// 伪标志点离群值不再拉爆包围球（视角后拉＝扫描中点云"逐渐变小"根因）；
// 点数不足回退纯包围球（原口径）
// ============================================================================
bool OSGWidget::robustMarkerBounds(osg::Vec3d& ctr, double& radius) const
{
    if (!m_markerCoords || m_markerCoords->size() < 5) return false;
    const size_t n = m_markerCoords->size();
    // 中心＝逐轴中位数（离群不牵引）
    std::vector<double> xs(n), ys(n), zs(n);
    for (size_t i = 0; i < n; ++i) {
        xs[i] = (*m_markerCoords)[i].x();
        ys[i] = (*m_markerCoords)[i].y();
        zs[i] = (*m_markerCoords)[i].z();
    }
    const auto med = [](std::vector<double>& v) {
        std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
        return v[v.size() / 2];
    };
    ctr = osg::Vec3d(med(xs), med(ys), med(zs));
    // 半径＝点到中心距离 90 分位（≤10% 离群点不参与）；下限 10mm 防退化
    std::vector<double> d2(n);
    for (size_t i = 0; i < n; ++i) {
        const osg::Vec3d d((*m_markerCoords)[i].x() - ctr.x(),
                           (*m_markerCoords)[i].y() - ctr.y(),
                           (*m_markerCoords)[i].z() - ctr.z());
        d2[i] = d.length();
    }
    const size_t k90 = n * 9 / 10;                    // 90 分位下标（n≥5 恒有效）
    std::nth_element(d2.begin(), d2.begin() + k90, d2.end());
    radius = std::max(d2[k90], 10.0);
    return true;
}

void OSGWidget::setLeftCameraView()
{
    if (!m_viewer || !m_root) return;
    noteRenderActivity();   // 261118 P1-9：相机落位＝活动（含平滑过渡期 30fps）
    osg::Vec3d c;
    double r = 0.0;
    if (robustMarkerBounds(c, r)) {
        // 稳健口径：中位数中心＋90 分位半径（见头注）
    } else {
        // 回退：标志点包围球（与 maybeAutoFrame 同源——全场景 bound 会被
        // 残留点云污染）
        const osg::BoundingSphere bs =
            (m_markerRoot && m_markerRoot->getNumParents() > 0)
                ? m_markerRoot->getBound()
                : m_root->getBound();
        if (!bs.valid() || bs.radius() <= 0) return;
        c = osg::Vec3d(bs.center());
        r = bs.radius();
    }

    // 取景距离＝按有效半视场（含宽高比）留边 15%（2026-09-06 用户口径：1.2r
    // 过近看不清工件全貌；与 placeOptimalCamera 同式——工件全貌入画且留余量）
    constexpr double kPi = 3.14159265358979323846;
    const auto* traits = m_gw->getTraits();
    const double aspect = static_cast<double>(traits->width) / static_cast<double>(traits->height);
    const double halfV = 30.0 * 0.5 * kPi / 180.0;
    const double halfH = std::atan(std::tan(halfV) * aspect);
    const double half = std::min(halfV, halfH);
    const double dist = (r / std::sin(half)) * 1.15;
    const osg::Vec3d eye(c.x(), c.y(), c.z() - dist);
    const osg::Vec3d up(0.0, -1.0, 0.0);

    m_viewer->getCamera()->setProjectionMatrixAsPerspective(30.0, aspect, r * 0.01, r * 100.0);
    m_userProjection = m_viewer->getCamera()->getProjectionMatrix();

    // 261118 P1-7：目标制平滑落位（τ=250ms 大跳柔化）——原路径**新建**
    // manipulator＋home(0) 瞬跳（用户旋转状态全丢＋日志实证 5 次 view Z 行
    // 跳变＝启动/开扫/暂停/收尾整幅甩动）。现保留现有 manipulator 只写目标，
    // paintGL 每帧插值落位；用户按下鼠标/滚轮即弃目标接管
    m_camTarget.eye = eye;
    m_camTarget.center = c;
    m_camTarget.up = up;
    m_camTarget.tSet = std::chrono::steady_clock::now();
    m_camTarget.tauMs = 250.0;
    m_camTarget.src = "leftcam";   // 261120 R3-B5：来源标签（跳变定位）
    m_camTarget.valid = true;   // 步时钟不重置（跨目标持续走——见 stepSmoothCamera）
    if (!m_viewer->getCameraManipulator()) {   // 无 manipulator 才兜底建（常态已有）
        osg::ref_ptr<osgGA::TrackballManipulator> manip = new osgGA::TrackballManipulator;
        manip->setAllowThrow(false);
        m_viewer->setCameraManipulator(manip);
    }
}

// ============================================================================
// 261118 P1-7 目标制相机帧级插值（stepSmoothCamera）：
//   指数趋近 α=1-exp(-dt/τ)：eye/注视距 lerp；朝向＝当前前向→目标前向的
//   最短弧分数旋转（makeRotate+slerp——纯世界系；up 翻转如 (0,1,0)→(0,0,-1)
//   走最短弧不过零退化。首版教训：lookAt 矩阵四元数是"世界→眼"旋转，直接
//   乘世界前向＝空间混用→相机乱看画面全空）。收敛（位移 <0.5mm 且夹角
//   <0.3°）或目标 2s 停更＝吸附清账。落位走 Trackball setTransformation
//   （home 同款完整路径——setByMatrix 真机实证距离语义不完整，禁用）。
//   用户接管（按下鼠标/滚轮/缩放键）由各入口清 m_camTarget.valid
// ============================================================================
// 261120 R3-B5：目标写入统一口——瞬时 home(0) 全退役的最后收口（A5 残留
// 6 条真跳变的根源：fitCameraToRoot/placeOptimalCamera/autoFitCamera/
// updateStreamCameraView 四路仍瞬跳）。src 标签随跳变诊断日志带出（定位用）
void OSGWidget::setCameraTargetSmooth(const osg::Vec3d& eye, const osg::Vec3d& center,
                                      const osg::Vec3d& up, double tauMs, const char* src)
{
    if (!m_viewer) return;
    m_camTarget.eye = eye;
    m_camTarget.center = center;
    m_camTarget.up = up;
    m_camTarget.tSet = std::chrono::steady_clock::now();
    m_camTarget.tauMs = tauMs;
    m_camTarget.src = src;
    m_camTarget.valid = true;   // 步时钟不重置（P1-7 教训③：目标更新不得重置）
    if (!m_viewer->getCameraManipulator()) {   // 无 manipulator 才兜底建（常态已有）
        osg::ref_ptr<osgGA::TrackballManipulator> manip = new osgGA::TrackballManipulator;
        manip->setAllowThrow(false);
        m_viewer->setCameraManipulator(manip);
    }
}

void OSGWidget::stepSmoothCamera()
{
    if (!m_camTarget.valid || m_viewLocked) return;
    osgGA::TrackballManipulator* tb =
        m_viewer.valid()
            ? dynamic_cast<osgGA::TrackballManipulator*>(m_viewer->getCameraManipulator())
            : nullptr;
    if (!tb) { m_camTarget.valid = false; return; }

    const auto now = std::chrono::steady_clock::now();
    if (m_lastCamStep.time_since_epoch().count() == 0) m_lastCamStep = now;
    const double dt = std::max(1e-3, std::min(0.2,
        std::chrono::duration<double>(now - m_lastCamStep).count()));
    m_lastCamStep = now;   // 步时钟跨目标更新持续走（目标刷新不重置——曾因
                           // 重置致 α≈0.008/步，相机每步只挪 0.8%）
    const bool stale = (now - m_camTarget.tSet) > std::chrono::seconds(2);   // 261120 R3-B5：仅诊断用（吸附已改收敛-only，见下）

    // 当前位姿：eye/up/前向取 getLookAt（**center 恒在单位距 1**——OSG API
    // 设计，非真实注视点！首版踩坑：拿它算距离＝永远 1mm＝相机钉死云内
    // 空视野）；真实距离走 TrackballManipulator::getDistance()
    //
    // 261211：必须用 getInverseMatrix()（视图矩阵）。Matrix::getLookAt 按设计作用于
    // 视图矩阵（先求逆、取其平移作 eye；再用**传入矩阵**的旋转取 up/前向——见
    // osg/Matrix_implementation.cpp）。此前传的是 getMatrix()（视图矩阵的逆）：up/前向
    // 恰好仍对，但 eye 读成了相机自身坐标系下的位置（前两个分量取反）——每步从
    // 「镜像点」出发插值：取景目标一设，相机某轴每帧正负交替（每帧衰减到 0.876 倍）
    // ＝画面剧烈晃动，且永远到不了 0.5mm 收敛门、5s 被清弃（真机 261211：扫描开始
    // 标志点抖动厉害；后处理网格加载后相机停在离目标 832mm 处＝「三维点都消失」；
    // 全天 7 次平滑目标全部「5s 未收敛」）
    osg::Vec3d eye, center, up;
    tb->getInverseMatrix().getLookAt(eye, center, up);
    osg::Vec3d dir = center - eye;
    dir.normalize();
    const double distCur = tb->getDistance();
    const osg::Vec3d dirT = m_camTarget.center - m_camTarget.eye;
    const double distTgt = dirT.length();
    if (distCur < 1e-9 || distTgt < 1e-9) { m_camTarget.valid = false; return; }

    const double alpha = 1.0 - std::exp(-dt / (m_camTarget.tauMs * 1e-3));

    // 朝向插值：完整 SO(3) 旋转（前向摆动 qSwing ＋ 绕目标光轴滚转 qTwist），
    // 统一在世界系下对当前→目标相对旋转做最短弧 slerp。
    // 261213 修复：原版只做 makeRotate(fwdCur, fwdTgt) 漏了滚转角（up）插值——
    // 扫描持续移动时未命中 converged，画面滚转停在旧 up，停手收敛瞬间才整幅翻转。
    // 注意 OSG 四元数乘法序：q1 * q2 先施 q1 再施 q2（osg/Quat:200），故 qFull = qSwing * qTwist
    const osg::Vec3d fwdCur = dir;
    const osg::Vec3d fwdTgt = dirT / distTgt;
    osg::Vec3d upCur = up - fwdCur * (up * fwdCur);
    if (upCur.length2() < 1e-12) {
        upCur = (std::fabs(fwdCur.z()) < 0.9) ? osg::Vec3d(0, 0, 1) : osg::Vec3d(0, 1, 0);
        upCur -= fwdCur * (upCur * fwdCur);
    }
    upCur.normalize();
    osg::Vec3d upTgt = m_camTarget.up - fwdTgt * (m_camTarget.up * fwdTgt);
    if (upTgt.length2() < 1e-12) {
        upTgt = (std::fabs(fwdTgt.z()) < 0.9) ? osg::Vec3d(0, 0, 1) : osg::Vec3d(0, 1, 0);
        upTgt -= fwdTgt * (upTgt * fwdTgt);
    }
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
    if (qFull.w() < 0.0) qFull = -qFull;   // 保证 SO(3) 最短测地弧
    osg::Quat qStep;
    qStep.slerp(alpha, osg::Quat(), qFull);
    const osg::Vec3d nDir = qStep * fwdCur;
    const osg::Vec3d nUp  = qStep * upCur;

    // 位置/距离插值
    const osg::Vec3d nEye = eye + (m_camTarget.eye - eye) * alpha;
    const double nDist = distCur + (distTgt - distCur) * alpha;

    // 收敛判定：位移 <0.5mm 且前向/滚转夹角均 <0.3°——吸附清账。261120 R3-B5 修正：
    // **stale 不再瞬移**——旧版"2s 停更→无条件 setTransformation(目标)"＝单帧
    // 传送（扫描停止时位姿目标停在半途→2s 后整幅甩动，A5 的 src=none 跳变
    // 根因）。stale 语义改为：不再刷新时钟，让飞行按指数自然收敛到冻结目标；
    // 5s 仍未收敛（异常态）＝清目标不吸附＋告警
    const double posErr = (m_camTarget.eye - nEye).length();
    const double dot = std::max(-1.0, std::min(1.0, nDir * fwdTgt));
    const double angErr = std::acos(dot) * 180.0 / 3.14159265358979323846;
    const double dotUp = std::max(-1.0, std::min(1.0, nUp * upTgt));
    const double rollErr = std::acos(dotUp) * 180.0 / 3.14159265358979323846;
    const bool converged = (posErr < 0.5 && angErr < 0.3 && rollErr < 0.3);
    const bool zombie = (now - m_camTarget.tSet) > std::chrono::seconds(5);
    if (converged || zombie) {
        if (converged)
            tb->setTransformation(m_camTarget.eye, m_camTarget.center, m_camTarget.up);
        else
            JMW_LOG_WARN("03-OSGWidget",
                         "[smooth-cam] 目标 5s 未收敛即清弃（posErr={:.1f}mm angErr={:.0f}° rollErr={:.0f}° src={}）",
                         posErr, angErr, rollErr, m_camTarget.src);
        m_camTarget.valid = false;
        m_lastCamStep = {};
        return;
    }
    tb->setTransformation(nEye, nEye + nDir * nDist, nUp);
}

// ============================================================================
// 第一人称视角跟随（261115 用户口径：所见即扫描仪所见）
//   R 设备→世界（行主 9 元）、T 平移——左相机位于设备原点，光轴 +z_device，
//   图像 y 向下。eye=T（光心世界位）、前向=R 第 3 列、up=-R 第 2 列。
//   261118 P1-7：150ms 节流＋home(0) 瞬跳退役——改写平滑目标（τ=120ms，
//   每泵 33ms 刷目标＝延迟更低且无 5~7Hz 阶梯感）；拖拽避让（3s 窗）保留
// ============================================================================
void OSGWidget::applyScannerPoseView(const double R[9], const double T[3])
{
    if (!m_viewer) return;
    const auto now = std::chrono::steady_clock::now();
    if (m_userInteracting && now - m_lastInteractTime < std::chrono::seconds(3)) return;
    const osg::Vec3d fwd(R[2], R[5], R[8]);          // R·(0,0,1)：光轴世界向（行主第 3 列）
    if (fwd.length2() < 1e-12) return;
    osg::Vec3d up(-(R[1]), -(R[4]), -(R[7]));  // -R·(0,1,0)：图像上方（OpenCV y 向下）
    // 261120 R3-B5：up 退化守卫——螺旋起点近极点处 up 可能与 fwd 近平行
    //（lookAt 退化→OSG 任选 up→目标乱跳＝扫描初段 src=pose 单帧 180° 跳变
    // 根因）。正交化：up -= fwd·(up·fwd)；退化到 world-z 兜底
    {
        const double d = up * fwd;
        if (std::fabs(d) > 0.99) {
            up = osg::Vec3d(0.0, 0.0, 1.0);
        }
        up -= fwd * (up * fwd);
        if (up.length2() < 1e-12) up = osg::Vec3d(0.0, 1.0, 0.0);
        up.normalize();
    }
    const osg::Vec3d eye(T[0], T[1], T[2]);
    const osg::Vec3d center = eye + fwd * 300.0;     // 注视点沿光轴 300mm（对齐工作距，拖拽旋转围绕工件）
    const bool firstInSession = (m_lastPoseViewTime.time_since_epoch().count() == 0);
    m_camTarget.eye = eye;
    m_camTarget.center = center;
    m_camTarget.up = up;
    m_camTarget.tSet = now;
    m_camTarget.tauMs = 120.0;
    m_camTarget.src = "pose";    // 261120 R3-B5：来源标签（跳变定位）
    m_camTarget.valid = true;   // 步时钟不重置（跨目标持续走——见 stepSmoothCamera）
    m_lastPoseViewTime = now;
    if (firstInSession) {
        JMW_LOG_INFO("03-OSGWidget",
            "[VIEW-FOLLOW] 位姿跟随首帧接通: eye=({:.1f},{:.1f},{:.1f}) fwd=({:.3f},{:.3f},{:.3f}) up=({:.3f},{:.3f},{:.3f})",
            eye.x(), eye.y(), eye.z(), fwd.x(), fwd.y(), fwd.z(), up.x(), up.y(), up.z());
    }
}

// ============================================================================
// 扫描视角跟随——marker 云生长感知自动取景（P2 配套；UI 线程）
//   触发：首次有效更新，或场景半径较上次取景增长 >25%（新区域显著出画）
//   避让：用户拖拽中不抢视角；1s 节流防镜头抖动
// ============================================================================
void OSGWidget::maybeAutoFrame()
{
    const auto now = std::chrono::steady_clock::now();
    // 261115 拒因探针（定位「扫描中视角不随动」）：被任一门挡住即记（3s 限频）
    static std::chrono::steady_clock::time_point sVfLastDiag{};
    const auto vfDiag = [&](const char* reason) {
        if (now - sVfLastDiag >= std::chrono::seconds(3)) {
            JMW_LOG_WARN("03-OSGWidget",
                "[VIEW-FOLLOW] 拒: {}（autoFit={} interacting={} 距上次交互={}ms 上次半径={:.1f}）",
                reason, m_autoViewFit, m_userInteracting,
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    now - m_lastInteractTime).count(),
                m_lastFitRadius);
            sVfLastDiag = now;
        }
    };
    // 261114：拖拽避让改时间窗（3s）——Release 丢失（右键菜单/拖出窗）曾令
    // m_userInteracting 永久卡 true，扫描全程不再左相机取景（功能"消失"根因）
    if (!m_autoViewFit) { vfDiag("总开关关"); return; }
    // 261213：本会话一旦接通过左相机位姿跟随（m_lastPoseViewTime 非零），视角已由第一人称跟随＋
    // 用户拖拽接管，暂停超 2s／停止进入全局优化／推终版时不再由 maybeAutoFrame 擅自拉回初始全局视角
    //（直到 clearScene 新会话清零复位；纯导入/无位姿会话 m_lastPoseViewTime==0 仍照常兜底取景）
    if (m_lastPoseViewTime.time_since_epoch().count() != 0) { vfDiag("位姿跟随已接管"); return; }
    if (m_userInteracting && now - m_lastInteractTime < std::chrono::seconds(3)) { vfDiag("交互避让"); return; }
    if (m_lastFitRadius >= 0.0 && now - m_lastFitTime < std::chrono::seconds(1)) { vfDiag("1s节流"); return; }

    // 取景基准（261004 稳健化）：优先 robustMarkerBounds（中位数中心＋90 分位
    // 半径——伪标志点离群值不拉爆取景，扫描中点云"逐渐变小"根因修复）；
    // 点数不足回退标志点包围球（非全场景——残留点云 geode 会污染半径/中心，
    // 视角过远点过小"看不见"，须导入触发 fit 才可见的根因 2026-09-01）
    osg::Vec3d ctr;
    double radius = 0.0;
    if (!robustMarkerBounds(ctr, radius)) {
        const osg::BoundingSphere bs =
            (m_markerRoot && m_markerRoot->getNumParents() > 0)
                ? m_markerRoot->getBound()
                : osg::BoundingSphere();
        if (bs.valid() && bs.radius() > 0.0) {
            radius = bs.radius();
        } else {
            // 261027：无标志点时回退到激光点包围球（五链 fuseOnHold 诊断
            // 模式——补光灯故障期标志点全灭，取景从未被调用＝3D 无显示根因）
            const osg::BoundingSphere lbs =
                (m_laserRoot && m_laserRoot->getNumParents() > 0)
                    ? m_laserRoot->getBound()
                    : osg::BoundingSphere();
            if (!lbs.valid() || lbs.radius() <= 0.0) { vfDiag("无取景基准(标志点/激光均无)"); return; }
            radius = lbs.radius();
        }
    }
    // 已取过景且未显著变化（0.8×~1.25× 带内）——视角不动（防每 5 帧一跳）；
    // 带外（显著增大或缩小）都重取：缩小覆盖"停止扫描/二次会话"场景——
    // 此前只防增大，停止后一次跳走的视角永不回来，点云"消失"假象
    if (m_lastFitRadius >= 0.0 &&
        radius < m_lastFitRadius * 1.25 &&
        radius > m_lastFitRadius * 0.8) { vfDiag("半径带内(不变)"); return; }

    // 扫描标志点路径：取景用左相机视角（用户口径）——通用 fitCameraToRoot
    // 斜视角仅导入路径用
    JMW_LOG_INFO("03-OSGWidget", "[VIEW-FOLLOW] 取景执行: 半径={:.1f}（上次={:.1f}）",
                 radius, m_lastFitRadius);
    setLeftCameraView();
    m_lastFitRadius = radius;
    m_lastFitTime = now;
}

// ============================================================================
// LeadScan 移植：自动相机定位
// ============================================================================
void OSGWidget::autoFitCamera()
{
    if (!m_viewer || !m_root) return;
    noteRenderActivity();   // 261118 P1-9：取景＝相机活动

    osg::BoundingSphere bs = m_root->getBound();
    if (!bs.valid() || bs.radius() <= 0) return;

    // LeadScan 风格定位
    double radius = bs.radius();
    double viewDistance = radius;  // LeadScan 用 radius，不是 2.5*radius
    osg::Vec3d up(0.0, 0.0, 1.0);
    osg::Vec3d viewDirection(0.0, -1.0, 0.5);
    viewDirection.normalize();
    osg::Vec3d center = bs.center();
    center.y() -= radius;  // LeadScan 风格 Y 偏移
    osg::Vec3d eye = center + viewDirection * viewDistance;

    // 更新投影 near/far
    double zNear = radius * 0.01;
    double zFar = radius * 100.0;
    if (zNear < 0.001) zNear = 0.001;

    const osg::GraphicsContext::Traits* traits = m_gw->getTraits();
    double aspect = static_cast<double>(traits->width) / static_cast<double>(traits->height);
    m_viewer->getCamera()->setProjectionMatrixAsPerspective(30.0, aspect, zNear, zFar);
    m_userProjection = m_viewer->getCamera()->getProjectionMatrix();

    // 设置 manipulator——261120 R3-B5：home(0) 瞬跳退役（A5 靶点）：保留
    // setHomePosition（home 复位键的锚仍指向取景位），落位改走平滑目标
    osgGA::CameraManipulator* manip = m_viewer->getCameraManipulator();
    if (manip) {
        manip->setNode(m_root.get());
        manip->setHomePosition(eye, center, up);
    }
    setCameraTargetSmooth(eye, center, up, 250.0, "autofit");
    // 261118 P0-1：裸 m_viewer->frame() 删除（护栏旁路＋双帧）。视角由平滑
    // 目标管线逐帧趋近，update() 自然上屏
    update();
}

// ============================================================================
// 261212 自 zg_chain 沙盒移植：实时三角面预览（显卡直连 Drawable ＋ Host 回退）
// ----------------------------------------------------------------------------
// 同步修复了沙盒里排查出的三处显示缺陷：
//   1. 每帧传入精确世界系包围盒 setExtent + dirtyBound()，保证视锥裁剪与取景正确；
//   2. 显式关闭固定管线 GL_LIGHTING 并配双面头灯面片着色器（dFdx/dFdy 法线，零额外法线缓冲）；
//   3. 跨线程显存指针受 deviceLock + deviceAlive 保护，停机/出错安全释放并自动回退 Host 路径。
// ============================================================================
namespace {

osg::ref_ptr<osg::Program> createLiveMeshHeadlightProgram() {
    // 注意：#version 必须是第一行首字符（不能有前导换行或空格，否则驱动拒绝编译着色器）
    static const char* kVert =
        "#version 120\n"
        "varying vec3 vEyePos;\n"
        "void main() {\n"
        "    vec4 ep = gl_ModelViewMatrix * gl_Vertex;\n"
        "    vEyePos = ep.xyz;\n"
        "    gl_Position = gl_ProjectionMatrix * ep;\n"
        "}\n";
    static const char* kFrag =
        "#version 120\n"
        "varying vec3 vEyePos;\n"
        "void main() {\n"
        "    vec3 dx = dFdx(vEyePos);\n"
        "    vec3 dy = dFdy(vEyePos);\n"
        "    vec3 n = cross(dx, dy);\n"
        "    float len = length(n);\n"
        "    float shade = 0.65;\n"
        "    if (len > 1e-8) {\n"
        "        n /= len;\n"
        "        vec3 viewDir = normalize(-vEyePos);\n"
        "        shade = 0.28 + 0.72 * abs(dot(n, viewDir));\n"
        "    }\n"
        "    vec3 baseColor = vec3(0.48, 0.72, 0.92);\n"
        "    gl_FragColor = vec4(baseColor * shade, 1.0);\n"
        "}\n";
    osg::ref_ptr<osg::Program> prog = new osg::Program;
    prog->addShader(new osg::Shader(osg::Shader::VERTEX, kVert));
    prog->addShader(new osg::Shader(osg::Shader::FRAGMENT, kFrag));
    return prog;
}

#ifdef JMW_BUILD_LIVE_MESH
using PFN_LiveGlGenBuffers = void(APIENTRY*)(int, unsigned int*);
using PFN_LiveGlBindBuffer = void(APIENTRY*)(unsigned int, unsigned int);
using PFN_LiveGlBufferData = void(APIENTRY*)(unsigned int, ptrdiff_t, const void*, unsigned int);
using PFN_LiveGlDeleteBuffers = void(APIENTRY*)(int, const unsigned int*);
using PFN_LiveGlGetBufferSubData = void(APIENTRY*)(unsigned int, ptrdiff_t, ptrdiff_t, void*);

struct LiveGlFns {
    PFN_LiveGlGenBuffers genBuffers = nullptr;
    PFN_LiveGlBindBuffer bindBuffer = nullptr;
    PFN_LiveGlBufferData bufferData = nullptr;
    PFN_LiveGlDeleteBuffers deleteBuffers = nullptr;
    PFN_LiveGlGetBufferSubData getBufferSubData = nullptr;
    bool load() {
        if (genBuffers) return true;
        genBuffers = reinterpret_cast<PFN_LiveGlGenBuffers>(wglGetProcAddress("glGenBuffers"));
        bindBuffer = reinterpret_cast<PFN_LiveGlBindBuffer>(wglGetProcAddress("glBindBuffer"));
        bufferData = reinterpret_cast<PFN_LiveGlBufferData>(wglGetProcAddress("glBufferData"));
        deleteBuffers = reinterpret_cast<PFN_LiveGlDeleteBuffers>(wglGetProcAddress("glDeleteBuffers"));
        getBufferSubData = reinterpret_cast<PFN_LiveGlGetBufferSubData>(wglGetProcAddress("glGetBufferSubData"));
        return genBuffers && bindBuffer && bufferData && deleteBuffers;
    }
};

class LiveMeshDrawable : public osg::Drawable {
public:
    LiveMeshDrawable() {
        setSupportsDisplayList(false);
        setUseVertexBufferObjects(false);
    }

    ~LiveMeshDrawable() override {
        releaseInteropAndVbo();
    }

    void setPending(const void* dVerts, const void* dTris, bool indexed,
                    int nv, int nt, long long gen,
                    std::shared_ptr<std::mutex> devLock,
                    std::shared_ptr<std::atomic<bool>> devAlive,
                    std::function<void()> onDirectFailed) {
        std::lock_guard<std::mutex> lk(mtx_);
        pendVerts_ = dVerts;
        pendTris_ = dTris;
        pendIndexed_ = indexed;
        pendNv_ = nv;
        pendNt_ = nt;
        pendGen_ = gen;
        devLock_ = std::move(devLock);
        devAlive_ = std::move(devAlive);
        onDirectFailed_ = std::move(onDirectFailed);
    }

    void setExtent(const double bb[6]) {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            for (int k = 0; k < 6; ++k) bb_[k] = bb[k];
            bbValid_ = true;
        }
        dirtyBound();
    }

    void releaseInteropAndVbo() {
        interop_.release();
        eboInterop_.release();
        if (vbo_ != 0 && gl_.deleteBuffers) {
            gl_.deleteBuffers(1, &vbo_);
            vbo_ = 0;
            vboBytes_ = 0;
        }
        if (ebo_ != 0 && gl_.deleteBuffers) {
            gl_.deleteBuffers(1, &ebo_);
            ebo_ = 0;
            eboBytes_ = 0;
        }
        drawnNv_ = 0;
        drawnNt_ = 0;
        drawnIndexed_ = false;
        drawnGen_ = 0;
    }

    /// 261213 模块 A：编辑期从 GL VBO（去重顶点）＋ EBO（三角索引）一次性回读到 Host（省 63% 内存），
    /// 兼容非索引顶点汤老路径（须在 GL 上下文激活时调用）。
    bool readbackMesh(std::vector<float>& outVerts, std::vector<uint32_t>& outTris) const {
        outVerts.clear();
        outTris.clear();
        if (vbo_ == 0 || drawnNv_ <= 0 || !gl_.load() || !gl_.getBufferSubData) return false;
        const size_t vBytes = static_cast<size_t>(drawnNv_) * 3 * sizeof(float);
        if (vBytes > vboBytes_) return false;
        constexpr unsigned int kGlArrayBuffer = 0x8892;
        constexpr unsigned int kGlElementArrayBuffer = 0x8893;
        outVerts.resize(static_cast<size_t>(drawnNv_) * 3);
        gl_.bindBuffer(kGlArrayBuffer, vbo_);
        gl_.getBufferSubData(kGlArrayBuffer, 0, static_cast<ptrdiff_t>(vBytes), outVerts.data());
        gl_.bindBuffer(kGlArrayBuffer, 0);
        if (drawnIndexed_) {
            if (ebo_ == 0 || drawnNt_ <= 0) { outVerts.clear(); return false; }
            const size_t eBytes = static_cast<size_t>(drawnNt_) * 3 * sizeof(uint32_t);
            if (eBytes > eboBytes_) { outVerts.clear(); return false; }
            outTris.resize(static_cast<size_t>(drawnNt_) * 3);
            gl_.bindBuffer(kGlElementArrayBuffer, ebo_);
            gl_.getBufferSubData(kGlElementArrayBuffer, 0, static_cast<ptrdiff_t>(eBytes), outTris.data());
            gl_.bindBuffer(kGlElementArrayBuffer, 0);
        } else {
            const size_t nt = static_cast<size_t>(drawnNv_) / 3;
            outTris.resize(nt * 3);
            for (size_t i = 0; i < nt * 3; ++i) outTris[i] = static_cast<uint32_t>(i);
        }
        return !outVerts.empty() && !outTris.empty();
    }

    void releaseGLObjects(osg::State* state) const override {
        const_cast<LiveMeshDrawable*>(this)->releaseInteropAndVbo();
        osg::Drawable::releaseGLObjects(state);
    }

    osg::BoundingSphere computeBound() const override {
        osg::BoundingSphere bs;
        std::lock_guard<std::mutex> lk(mtx_);
        if (bbValid_) {
            const osg::Vec3 c(static_cast<float>((bb_[0] + bb_[3]) * 0.5),
                              static_cast<float>((bb_[1] + bb_[4]) * 0.5),
                              static_cast<float>((bb_[2] + bb_[5]) * 0.5));
            const osg::Vec3 d(static_cast<float>(bb_[3] - bb_[0]),
                              static_cast<float>(bb_[4] - bb_[1]),
                              static_cast<float>(bb_[5] - bb_[2]));
            bs.center() = c;
            bs.radius() = std::max(1.0f, d.length() * 0.5f);
        }
        return bs;
    }

    void drawImplementation(osg::RenderInfo& renderInfo) const override {
        if (failed_) return;
        // 261212 修复 P1：直接调裸 GL 缓冲/顶点数组前先清空 OSG State 缓存，画完后
        // 标脏 OSG 顶点数组状态并 push/pop 客户机状态——彻底杜绝污染后续标志点/圈选/网格绘制
        osg::State* st = renderInfo.getState();
        if (st) {
            st->disableAllVertexArrays();
            st->unbindVertexBufferObject();
            st->unbindElementBufferObject();
        }
        glPushClientAttrib(GL_CLIENT_VERTEX_ARRAY_BIT);
        drawCore();
        glPopClientAttrib();
        if (st) {
            st->dirtyAllVertexArrays();
        }
    }

    void drawCore() const {
        if (!gl_.load()) {
            triggerFail("GL 1.5 buffer functions unavailable");
            return;
        }

        const void* dv = nullptr;
        const void* dt = nullptr;
        bool indexed = false;
        int nv = 0, nt = 0;
        long long gen = 0;
        std::shared_ptr<std::mutex> devLock;
        std::shared_ptr<std::atomic<bool>> devAlive;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            dv = pendVerts_;
            dt = pendTris_;
            indexed = pendIndexed_;
            nv = pendNv_;
            nt = pendNt_;
            gen = pendGen_;
            devLock = devLock_;
            devAlive = devAlive_;
        }

        if (gen != drawnGen_) {
            const bool validSrc = (nt > 0 && nv > 0 && dv != nullptr && (!indexed || dt != nullptr));
            if (validSrc) {
                const size_t needVbo = static_cast<size_t>(nv) * 3 * sizeof(float);
                const size_t needEbo = indexed ? (static_cast<size_t>(nt) * 3 * sizeof(uint32_t)) : 0;
                if (!ensureBuffer(0x8892, vbo_, vboBytes_, interop_, needVbo)) return;
                if (indexed && !ensureBuffer(0x8893, ebo_, eboBytes_, eboInterop_, needEbo)) return;
                bool copied = false;
                auto doCopy = [&]() -> bool {
                    if (!interop_.copyDeviceToVbo(vbo_, vboBytes_, dv, needVbo)) return false;
                    if (indexed && !eboInterop_.copyDeviceToVbo(ebo_, eboBytes_, dt, needEbo)) return false;
                    return true;
                };
                if (devLock && devAlive) {
                    std::lock_guard<std::mutex> dlk(*devLock);
                    if (devAlive->load(std::memory_order_acquire)) {
                        copied = doCopy();
                    } else {
                        // 261212 会话已停（进入全局优化）：不再碰已释放的 CUDA 指针，
                        // 但保留当前已有 OpenGL VBO/EBO 继续绘制，等优化完成后再一帧替换
                        drawnGen_ = gen;
                        copied = false;
                    }
                } else {
                    copied = doCopy();
                }
                if (copied) {
                    drawnNv_ = nv;
                    drawnNt_ = nt;
                    drawnIndexed_ = indexed;
                    drawnGen_ = gen;
                } else if (drawnGen_ != gen) {
                    const char* detail = interop_.failed() ? interop_.lastError() : eboInterop_.lastError();
                    triggerFail((detail && detail[0]) ? detail : "CUDA-GL copyDeviceToVbo/Ebo failed");
                    return;
                }
            } else {
                drawnNv_ = 0;
                drawnNt_ = 0;
                drawnIndexed_ = false;
                drawnGen_ = gen;
            }
        }

        if (vbo_ != 0 && drawnNv_ > 0) {
            constexpr unsigned int kGlArrayBuffer = 0x8892;
            constexpr unsigned int kGlElementArrayBuffer = 0x8893;
            glEnableClientState(GL_VERTEX_ARRAY);
            gl_.bindBuffer(kGlArrayBuffer, vbo_);
            glVertexPointer(3, GL_FLOAT, 12, nullptr);
            if (drawnIndexed_ && ebo_ != 0 && drawnNt_ > 0) {
                gl_.bindBuffer(kGlElementArrayBuffer, ebo_);
                glDrawElements(GL_TRIANGLES, drawnNt_ * 3, GL_UNSIGNED_INT, nullptr);
                gl_.bindBuffer(kGlElementArrayBuffer, 0);
            } else {
                glDrawArrays(GL_TRIANGLES, 0, drawnNv_);
            }
            gl_.bindBuffer(kGlArrayBuffer, 0);
            glDisableClientState(GL_VERTEX_ARRAY);
        }
    }

private:
    bool ensureBuffer(unsigned int target, unsigned int& bufId, size_t& capBytes,
                      jmw::livemesh::LiveGlInterop& interop, size_t needBytes) const {
        constexpr unsigned int kGlDynamicDraw = 0x88E8;
        if (bufId != 0 && needBytes <= capBytes) return true;
        interop.release();
        if (bufId != 0 && gl_.deleteBuffers) {
            gl_.deleteBuffers(1, &bufId);
            bufId = 0;
            capBytes = 0;
        }
        // 261213 >64MB 改 1.25× 步进扩容，避免 5000 万点级 2× 预留多占一倍显存
        capBytes = (needBytes > (64ull << 20))
            ? (needBytes + needBytes / 4 + (4ull << 20))
            : (needBytes * 2 + (1ull << 20));
        gl_.genBuffers(1, &bufId);
        if (bufId == 0) {
            triggerFail("glGenBuffers failed");
            return false;
        }
        while (glGetError() != GL_NO_ERROR) {}  // 清 OSG 先前留下的无关 GL 错误码
        gl_.bindBuffer(target, bufId);
        gl_.bufferData(target, static_cast<ptrdiff_t>(capBytes), nullptr, kGlDynamicDraw);
        gl_.bindBuffer(target, 0);
        if (glGetError() != GL_NO_ERROR) {
            triggerFail("glBufferData error");
            return false;
        }
        return true;
    }

    void triggerFail(const char* reason) const {
        if (failed_) return;
        failed_ = true;
        JMW_LOG_WARN("03-OSGWidget",
            "[OSGWidget][LiveMesh] 显卡直连失败（{}）→ 自动通知引擎切回 Host 渲染", reason);
        std::function<void()> cb;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            cb = onDirectFailed_;
        }
        if (cb) cb();
    }

    mutable std::mutex mtx_;
    const void* pendVerts_ = nullptr;
    const void* pendTris_ = nullptr;
    bool pendIndexed_ = false;
    int pendNv_ = 0;
    int pendNt_ = 0;
    long long pendGen_ = 0;
    std::shared_ptr<std::mutex> devLock_;
    std::shared_ptr<std::atomic<bool>> devAlive_;
    std::function<void()> onDirectFailed_;
    double bb_[6] = {0, 0, 0, 0, 0, 0};
    bool bbValid_ = false;

    mutable LiveGlFns gl_;
    mutable jmw::livemesh::LiveGlInterop interop_;
    mutable jmw::livemesh::LiveGlInterop eboInterop_;
    mutable unsigned int vbo_ = 0;
    mutable size_t vboBytes_ = 0;
    mutable unsigned int ebo_ = 0;
    mutable size_t eboBytes_ = 0;
    mutable int drawnNv_ = 0;
    mutable int drawnNt_ = 0;
    mutable bool drawnIndexed_ = false;
    mutable long long drawnGen_ = 0;
    mutable bool failed_ = false;
};
#endif  // JMW_BUILD_LIVE_MESH

}  // namespace

void OSGWidget::setLiveMeshVisible(bool visible)
{
    if (m_liveMeshGeode.valid()) {
        m_liveMeshGeode->setNodeMask(visible ? ~0u : 0u);
    }
    if (!visible) {
        // 暂停进入编辑态隐藏实时三角面时，确保激光点云可见供圈选删除
        setLaserCloudVisible(true);
    }
    noteRenderActivity();
    update();
}

void OSGWidget::setLaserCloudVisible(bool visible)
{
    setLaserPointsVisible(visible);
    noteRenderActivity();
}

void OSGWidget::clearLiveEditState()
{
    m_liveEditVerts.clear();
    m_liveEditTris.clear();
    m_liveEditTriAlive.clear();
    m_liveEditGeom = nullptr;
    m_liveEditDe = nullptr;
    m_liveTriUndo.clear();
}

void OSGWidget::rebuildLiveEditIndices()
{
    if (!m_liveEditDe.valid() || m_liveEditTris.empty()) return;
    const size_t nt = std::min(m_liveEditTris.size() / 3, m_liveEditTriAlive.size());
    const uint8_t* alive = m_liveEditTriAlive.data();
    const uint32_t* src = m_liveEditTris.data();
    size_t aliveCnt = 0;
    for (size_t t = 0; t < nt; ++t) aliveCnt += alive[t] ? 1u : 0u;
    // 261213 直接原地写入 DrawElementsUInt（省去临时 vis 向量与二次整块拷贝）
    m_liveEditDe->resize(aliveCnt * 3);
    if (aliveCnt > 0) {
        uint32_t* dst = &(*m_liveEditDe)[0];
        size_t w = 0;
        for (size_t t = 0; t < nt; ++t) {
            if (!alive[t]) continue;
            dst[w + 0] = src[3 * t + 0];
            dst[w + 1] = src[3 * t + 1];
            dst[w + 2] = src[3 * t + 2];
            w += 3;
        }
    }
    m_liveEditDe->dirty();
    if (m_liveEditGeom.valid()) m_liveEditGeom->dirtyBound();
    m_lastMeshTriangles = aliveCnt;
}

size_t OSGWidget::hideLiveMeshTrisInLasso(const osg::Vec2Array* poly, uint64_t actionId,
                                          std::vector<float>* hiddenVertsOut)
{
    if (!poly || poly->size() < 3) return 0;
    if (!(m_lassoTargets & LassoClouds)) return 0;
    if (!m_liveMeshGeode.valid() || m_liveMeshGeode->getNodeMask() == 0u) return 0;

    // 若当前是 GPU 直连 Drawable 且尚未转成可编辑缓冲，一次性从 GL VBO/EBO 回读去重顶点与索引
#ifdef JMW_BUILD_LIVE_MESH
    if (m_liveEditTris.empty() && m_liveMeshDirect.valid()) {
        std::vector<float> vertsRb;
        std::vector<uint32_t> trisRb;
        if (context() && context()->isValid()) {
            makeCurrent();
            if (auto* d = dynamic_cast<LiveMeshDrawable*>(m_liveMeshDirect.get())) {
                d->readbackMesh(vertsRb, trisRb);
                if (!trisRb.empty()) d->releaseInteropAndVbo();
            }
            doneCurrent();
        }
        if (vertsRb.size() >= 9 && trisRb.size() >= 3) {
            const size_t nv = vertsRb.size() / 3;
            const size_t nt = trisRb.size() / 3;
            m_liveMeshDirect = nullptr;
            m_liveEditVerts = std::move(vertsRb);
            m_liveEditTris = std::move(trisRb);
            m_liveEditTriAlive.assign(nt, 1);

            m_liveEditGeom = new osg::Geometry;
            m_liveEditGeom->setUseDisplayList(false);
            m_liveEditGeom->setUseVertexBufferObjects(true);
            osg::ref_ptr<osg::Vec3Array> va = new osg::Vec3Array(nv);
            for (size_t i = 0; i < nv; ++i) {
                (*va)[i].set(m_liveEditVerts[3 * i + 0],
                             m_liveEditVerts[3 * i + 1],
                             m_liveEditVerts[3 * i + 2]);
            }
            m_liveEditGeom->setVertexArray(va.get());
            m_liveEditDe = new osg::DrawElementsUInt(osg::PrimitiveSet::TRIANGLES, m_liveEditTris.size());
            std::memcpy(&(*m_liveEditDe)[0], m_liveEditTris.data(), m_liveEditTris.size() * sizeof(uint32_t));
            m_liveEditGeom->addPrimitiveSet(m_liveEditDe.get());
            m_liveEditGeom->dirtyBound();
            m_liveMeshGeode->removeDrawables(0, m_liveMeshGeode->getNumDrawables());
            m_liveMeshGeode->addDrawable(m_liveEditGeom.get());
        }
    }
#endif
    if (m_liveEditVerts.empty() || m_liveEditTris.empty() || !m_liveEditDe.valid()) return 0;

    // 建 LassoMask（与 collectLassoHits 同投影、同半屏平移，O(1) 毫秒级判完百万三角）
    const size_t nEdges = poly->size();
    const double vpw = m_hitTestVpw;
    const double vph = m_hitTestVph;
    if (!(vpw >= 16.0 && vph >= 16.0)) return 0;
    const double ox = vpw * 0.5, oy = vph * 0.5;
    std::vector<double> mx(nEdges), my(nEdges);
    double minX = 1e30, minY = 1e30, maxX = -1e30, maxY = -1e30;
    for (size_t i = 0; i < nEdges; ++i) {
        const double px = (*poly)[i].x(), py = (*poly)[i].y();
        if (px < minX) minX = px; if (px > maxX) maxX = px;
        if (py < minY) minY = py; if (py > maxY) maxY = py;
        mx[i] = px + ox;
        my[i] = py + oy;
    }
    Scanner::render::LassoMask mask;
    Scanner::render::buildLassoMask(mx, my, static_cast<int>(vpw), static_cast<int>(vph), 2, mask);

    const osg::Matrix mvp = computeRenderingMVP(m_hitTestProj, m_hitTestView);
    const double m00 = mvp(0,0), m01 = mvp(0,1), m02 = mvp(0,2), m03 = mvp(0,3);
    const double m10 = mvp(1,0), m11 = mvp(1,1), m12 = mvp(1,2), m13 = mvp(1,3);
    const double m30 = mvp(3,0), m31 = mvp(3,1), m32 = mvp(3,2), m33 = mvp(3,3);

    auto ptInside = [&](float x, float y, float z) -> bool {
        double cx = m00 * x + m01 * y + m02 * z + m03;
        double cy = m10 * x + m11 * y + m12 * z + m13;
        double cw = m30 * x + m31 * y + m32 * z + m33;
        if (!(std::fabs(cw) > 1e-10)) return false;
        if (cw < 0.0) { cx = -cx; cy = -cy; cw = -cw; }
        const double sx = (cx / cw) * ox;
        const double sy = (cy / cw) * oy;
        if (!(sx >= minX && sx <= maxX && sy >= minY && sy <= maxY)) return false;
        return mask.lookup(sx + ox, sy + oy);
    };

    const size_t nv = m_liveEditVerts.size() / 3;
    const size_t nt = m_liveEditTris.size() / 3;
    // 261213 提速：先按去重顶点并行投影一次（原按三角面每面投 4 次，每顶点被 ~6 面共享＝多算 ~18 倍），
    // 再对三角面做 3 次字节查表，并用位图直接收集隐藏顶点（彻底省掉百万级 unordered_set 堆分配）
    std::vector<uint8_t> vtxIn(nv, 0);
    {
        const float* vptr = m_liveEditVerts.data();
        auto evalRange = [&](size_t beg, size_t end) {
            for (size_t v = beg; v < end; ++v) {
                vtxIn[v] = ptInside(vptr[3 * v + 0], vptr[3 * v + 1], vptr[3 * v + 2]) ? 1 : 0;
            }
        };
        const unsigned hw = std::thread::hardware_concurrency();
        const unsigned nThreads = (nv >= 100000 && hw > 1) ? std::min<unsigned>(8u, hw) : 1u;
        if (nThreads == 1u) {
            evalRange(0, nv);
        } else {
            std::vector<std::thread> workers;
            workers.reserve(nThreads - 1);
            const size_t chunk = (nv + nThreads - 1) / nThreads;
            for (unsigned th = 1; th < nThreads; ++th) {
                const size_t beg = th * chunk;
                if (beg >= nv) break;
                const size_t end = std::min(nv, beg + chunk);
                workers.emplace_back([&, beg, end] { evalRange(beg, end); });
            }
            evalRange(0, std::min(nv, chunk));
            for (auto& w : workers) w.join();
        }
    }

    std::vector<uint32_t> newlyHidden;
    newlyHidden.reserve(4096);
    std::vector<uint8_t> vtxHidden(hiddenVertsOut ? nv : 0, 0);
    const uint32_t* tptr = m_liveEditTris.data();
    const uint8_t* inPtr = vtxIn.data();
    for (size_t t = 0; t < nt; ++t) {
        if (!m_liveEditTriAlive[t]) continue;
        const uint32_t i0 = tptr[3 * t + 0];
        const uint32_t i1 = tptr[3 * t + 1];
        const uint32_t i2 = tptr[3 * t + 2];
        if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
        if (inPtr[i0] | inPtr[i1] | inPtr[i2]) {
            m_liveEditTriAlive[t] = 0;
            newlyHidden.push_back(static_cast<uint32_t>(t));
            if (hiddenVertsOut) {
                vtxHidden[i0] = 1;
                vtxHidden[i1] = 1;
                vtxHidden[i2] = 1;
            }
        }
    }
    if (newlyHidden.empty()) return 0;

    if (hiddenVertsOut) {
        size_t hCnt = 0;
        for (size_t v = 0; v < nv; ++v) hCnt += vtxHidden[v] ? 1u : 0u;
        hiddenVertsOut->clear();
        hiddenVertsOut->reserve(hCnt * 3);
        const float* vptr = m_liveEditVerts.data();
        for (size_t v = 0; v < nv; ++v) {
            if (!vtxHidden[v]) continue;
            hiddenVertsOut->push_back(vptr[3 * v + 0]);
            hiddenVertsOut->push_back(vptr[3 * v + 1]);
            hiddenVertsOut->push_back(vptr[3 * v + 2]);
        }
    }

    const size_t hiddenCnt = newlyHidden.size();
    m_liveTriUndo.push_back(LiveTriUndoEntry{actionId, std::move(newlyHidden)});
    rebuildLiveEditIndices();
    noteRenderActivity();
    update();
    return hiddenCnt;
}

void OSGWidget::clearLiveMesh()
{
#ifdef JMW_BUILD_LIVE_MESH
    if (m_liveMeshDirect.valid()) {
        if (context() && context()->isValid()) {
            makeCurrent();
            if (auto* d = dynamic_cast<LiveMeshDrawable*>(m_liveMeshDirect.get())) {
                d->releaseInteropAndVbo();
            }
            doneCurrent();
        }
        m_liveMeshDirect = nullptr;
    }
#endif
    clearLiveEditState();
    if (m_liveMeshGeode.valid()) {
        if (m_root.valid()) m_root->removeChild(m_liveMeshGeode.get());
        m_liveMeshGeode = nullptr;
    }
    m_liveMeshFramed = false;
    noteRenderActivity();
    update();
}

void OSGWidget::updateLiveMeshDirect(const void* dVerts, const void* dTris, bool indexed,
                                     int nv, int nt, long long gen,
                                     bool bboxValid, const double bbox[6],
                                     std::shared_ptr<std::mutex> devLock,
                                     std::shared_ptr<std::atomic<bool>> devAlive,
                                     std::function<void()> onDirectFailed)
{
#ifdef JMW_BUILD_LIVE_MESH
    if (!m_root.valid()) return;
    // 261213 暂停编辑护栏：已有未定案的三角面隐藏记录时，忽略后台迟到排队的残留 LiveMesh 帧，
    // 杜绝「第 1 次圈选删掉 455 万面，下一拍迟到的旧帧调用 clearLiveEditState() 把删掉的面全恢复回来」
    if (!m_liveTriUndo.empty()) return;
    clearLiveEditState();
    if (!m_liveMeshGeode.valid()) {
        m_liveMeshGeode = new osg::Geode;
        auto* ss = m_liveMeshGeode->getOrCreateStateSet();
        ss->setMode(GL_LIGHTING, osg::StateAttribute::OFF);
        ss->setMode(GL_CULL_FACE, osg::StateAttribute::OFF);
        ss->setMode(GL_DEPTH_TEST, osg::StateAttribute::ON);
        // 261212 修复 P1：多边形深度偏移让实体三角面微退，贴面标志点圆盘与激光点浮于前方不被遮挡
        ss->setAttributeAndModes(new osg::PolygonOffset(1.0f, 1.0f), osg::StateAttribute::ON);
        ss->setMode(GL_POLYGON_OFFSET_FILL, osg::StateAttribute::ON);
        if (!m_liveMeshProg.valid()) m_liveMeshProg = createLiveMeshHeadlightProgram();
        if (m_liveMeshProg.valid()) ss->setAttributeAndModes(m_liveMeshProg.get(), osg::StateAttribute::ON);
        m_liveMeshGeode->setNodeMask(m_meshVisible ? ~0u : 0u);
        m_root->addChild(m_liveMeshGeode.get());
    }
    auto* d = dynamic_cast<LiveMeshDrawable*>(m_liveMeshDirect.get());
    if (!d) {
        m_liveMeshGeode->removeDrawables(0, m_liveMeshGeode->getNumDrawables());
        d = new LiveMeshDrawable;
        m_liveMeshDirect = d;
        m_liveMeshGeode->addDrawable(d);
    }
    if (bboxValid && bbox) d->setExtent(bbox);
    d->setPending(dVerts, dTris, indexed, nv, nt, gen, std::move(devLock), std::move(devAlive),
                  std::move(onDirectFailed));
    m_lastMeshTriangles = static_cast<size_t>(std::max(0, nt));
    if (!m_liveMeshFramed && bboxValid && nt > 0) {
        m_liveMeshFramed = true;
        if (!m_userInteracting) autoFitCamera();
    }
    noteRenderActivity();
    update();
#else
    (void)dVerts; (void)dTris; (void)indexed; (void)nv; (void)nt; (void)gen; (void)bboxValid; (void)bbox;
    (void)devLock; (void)devAlive; (void)onDirectFailed;
#endif
}

void OSGWidget::updateLiveMeshHost(const std::vector<float>& verts,
                                   const std::vector<uint32_t>& tris,
                                   bool bboxValid, const double bbox[6])
{
    if (!m_root.valid()) return;
    clearLiveEditState();
    if (!m_liveMeshGeode.valid()) {
        m_liveMeshGeode = new osg::Geode;
        auto* ss = m_liveMeshGeode->getOrCreateStateSet();
        ss->setMode(GL_LIGHTING, osg::StateAttribute::OFF);
        ss->setMode(GL_CULL_FACE, osg::StateAttribute::OFF);
        ss->setMode(GL_DEPTH_TEST, osg::StateAttribute::ON);
        // 261212 修复 P1：多边形深度偏移让实体三角面微退，贴面标志点圆盘与激光点浮于前方不被遮挡
        ss->setAttributeAndModes(new osg::PolygonOffset(1.0f, 1.0f), osg::StateAttribute::ON);
        ss->setMode(GL_POLYGON_OFFSET_FILL, osg::StateAttribute::ON);
        if (!m_liveMeshProg.valid()) m_liveMeshProg = createLiveMeshHeadlightProgram();
        if (m_liveMeshProg.valid()) ss->setAttributeAndModes(m_liveMeshProg.get(), osg::StateAttribute::ON);
        m_liveMeshGeode->setNodeMask(m_meshVisible ? ~0u : 0u);
        m_root->addChild(m_liveMeshGeode.get());
    }
#ifdef JMW_BUILD_LIVE_MESH
    if (m_liveMeshDirect.valid()) {
        if (context() && context()->isValid()) {
            makeCurrent();
            if (auto* d = dynamic_cast<LiveMeshDrawable*>(m_liveMeshDirect.get())) {
                d->releaseInteropAndVbo();
            }
            doneCurrent();
        }
        m_liveMeshDirect = nullptr;
    }
#endif
    m_liveMeshGeode->removeDrawables(0, m_liveMeshGeode->getNumDrawables());
    const size_t nv = verts.size() / 3;
    const size_t nt = tris.size() / 3;
    if (nv > 0 && nt > 0) {
        m_liveEditVerts = verts;
        m_liveEditTris = tris;
        m_liveEditTriAlive.assign(nt, 1);

        m_liveEditGeom = new osg::Geometry;
        m_liveEditGeom->setUseDisplayList(false);
        m_liveEditGeom->setUseVertexBufferObjects(true);
        osg::ref_ptr<osg::Vec3Array> va = new osg::Vec3Array(nv);
        for (size_t i = 0; i < nv; ++i) {
            (*va)[i].set(verts[3 * i + 0], verts[3 * i + 1], verts[3 * i + 2]);
        }
        m_liveEditGeom->setVertexArray(va.get());
        m_liveEditDe = new osg::DrawElementsUInt(osg::PrimitiveSet::TRIANGLES, tris.size());
        std::memcpy(&(*m_liveEditDe)[0], tris.data(), tris.size() * sizeof(uint32_t));
        m_liveEditGeom->addPrimitiveSet(m_liveEditDe.get());
        if (bboxValid && bbox) {
            osg::BoundingBox obb(static_cast<float>(bbox[0]), static_cast<float>(bbox[1]),
                                 static_cast<float>(bbox[2]), static_cast<float>(bbox[3]),
                                 static_cast<float>(bbox[4]), static_cast<float>(bbox[5]));
            m_liveEditGeom->setInitialBound(obb);
        }
        m_liveEditGeom->dirtyBound();
        m_liveMeshGeode->addDrawable(m_liveEditGeom.get());
    }
    m_lastMeshTriangles = nt;
    if (!m_liveMeshFramed && bboxValid && nt > 0) {
        m_liveMeshFramed = true;
        if (!m_userInteracting) autoFitCamera();
    }
    noteRenderActivity();
    update();
}

void OSGWidget::loadMeshFromMemory(const std::vector<float>& verts,
                                   const std::vector<uint32_t>& tris)
{
    if (!m_root.valid()) return;
    const size_t nv = verts.size() / 3;
    const size_t nt = tris.size() / 3;
    if (nv == 0 || nt == 0) return;

    const bool hadContent = m_liveMeshGeode.valid() || m_meshGeode.valid()
        || (m_laserGeode.valid() && m_laserGeode->getNumDrawables() > 0)
        || (m_cloudGeom.valid() && m_cloudGeom->getVertexArray() != nullptr
            && m_cloudGeom->getVertexArray()->getNumElements() > 0);
    clearLiveMesh();
    if (m_meshGeode.valid()) {
        m_root->removeChild(m_meshGeode.get());
        m_meshGeode = nullptr;
    }

    osg::ref_ptr<osg::Geode> geode = new osg::Geode;
    auto* ss = geode->getOrCreateStateSet();
    ss->setMode(GL_LIGHTING, osg::StateAttribute::OFF);
    ss->setMode(GL_CULL_FACE, osg::StateAttribute::OFF);
    ss->setMode(GL_DEPTH_TEST, osg::StateAttribute::ON);
    ss->setAttributeAndModes(new osg::PolygonOffset(1.0f, 1.0f), osg::StateAttribute::ON);
    ss->setMode(GL_POLYGON_OFFSET_FILL, osg::StateAttribute::ON);
    if (!m_liveMeshProg.valid()) m_liveMeshProg = createLiveMeshHeadlightProgram();
    if (m_liveMeshProg.valid()) ss->setAttributeAndModes(m_liveMeshProg.get(), osg::StateAttribute::ON);

    osg::ref_ptr<osg::Geometry> g = new osg::Geometry;
    g->setUseDisplayList(false);
    g->setUseVertexBufferObjects(true);
    osg::ref_ptr<osg::Vec3Array> va = new osg::Vec3Array(nv);
    for (size_t i = 0; i < nv; ++i) {
        (*va)[i].set(verts[3 * i + 0], verts[3 * i + 1], verts[3 * i + 2]);
    }
    g->setVertexArray(va.get());
    osg::ref_ptr<osg::DrawElementsUInt> de =
        new osg::DrawElementsUInt(osg::PrimitiveSet::TRIANGLES, tris.size());
    std::memcpy(&(*de)[0], tris.data(), tris.size() * sizeof(uint32_t));
    g->addPrimitiveSet(de.get());
    g->dirtyBound();
    geode->addDrawable(g.get());
    geode->setNodeMask(m_meshVisible ? ~0u : 0u);

    m_meshGeode = geode;
    m_root->addChild(m_meshGeode.get());
    m_lastMeshTriangles = nt;
    JMW_LOG_INFO("03-OSGWidget",
        "[loadMeshFromMemory] Z6 成品网格上屏: 顶点={} 三角={}", nv, nt);
    // 261212 已有实时模型/网格时原地替换，不调用 autoFitCamera()（避免视角旋转「蹦一圈」）
    if (!hadContent) autoFitCamera();
    noteRenderActivity();
    update();
}
