// CalibDisplay.cpp
// 标定显示场景构建：标定板 + 标志点 + STL 姿态模型 + 偏差 HUD
// 移植自 calib_display_demo.cpp（去掉 main/相机/坐标轴，坐标轴复用 OSGWidget 现有 overlay）
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif
#include "CalibDisplay.h"

#include "jmw_logging.h"

#include <osg/Geode>
#include <osg/Geometry>
#include <osg/Array>
#include <osg/PrimitiveSet>
#include <osg/StateSet>
#include <osg/Material>
#include <osg/LineWidth>
#include <osg/MatrixTransform>
#include <osg/Camera>
#include <osg/BoundingBox>
#include <osg/BoundingSphere>
#include <osg/CopyOp>
#include <osg/LightModel>
#include <osg/BlendFunc>
#include <osgText/Text>
#include <osgDB/ReadFile>
#include <osgDB/Registry>

#include <QPainter>
#include <QPainterPath>
#include <QPointF>
#include <QRectF>
#include <algorithm>   // 261128 实时面板 std::min/max（NOMINMAX 已于文件头定义）

#include "calibration/client/client_calib_types.h"   // 261128 scal::BoardSpec（棋盘按真实板定义画）

#include <cmath>
#include <cstdio>
#include <vector>
#include <string>

namespace calib_display {

static const float kBoardW = 180.0f;
static const float kBoardH = 120.0f;
static const float kGridSpacing = 30.0f;
static const float kMarkerRadius = 3.0f;
static const int   kMarkerCols = 7;
static const int   kMarkerRows = 6;

// 标定板白色底板
static osg::Geometry* createBoardPlane()
{
    float hw = kBoardW * 0.5f;
    float hh = kBoardH * 0.5f;

    osg::ref_ptr<osg::Vec3Array> v = new osg::Vec3Array;
    v->push_back(osg::Vec3(-hw, -hh, 0));
    v->push_back(osg::Vec3(hw, -hh, 0));
    v->push_back(osg::Vec3(hw, hh, 0));
    v->push_back(osg::Vec3(-hw, hh, 0));

    osg::ref_ptr<osg::Vec3Array> n = new osg::Vec3Array;
    n->push_back(osg::Vec3(0, 0, 1));

    osg::ref_ptr<osg::Vec4Array> c = new osg::Vec4Array;
    c->push_back(osg::Vec4(0.95f, 0.95f, 0.95f, 1.0f));

    osg::ref_ptr<osg::Geometry> g = new osg::Geometry;
    g->setUseDisplayList(false);
    g->setVertexArray(v);
    g->setNormalArray(n);
    g->setNormalBinding(osg::Geometry::BIND_OVERALL);
    g->setColorArray(c);
    g->setColorBinding(osg::Geometry::BIND_OVERALL);
    g->addPrimitiveSet(new osg::DrawArrays(osg::PrimitiveSet::QUADS, 0, 4));
    return g.release();
}

// 网格线
static osg::Geometry* createGridLines()
{
    float hw = kBoardW * 0.5f;
    float hh = kBoardH * 0.5f;

    osg::ref_ptr<osg::Vec3Array> v = new osg::Vec3Array;
    for (float x = -hw; x <= hw + 0.01f; x += kGridSpacing) {
        v->push_back(osg::Vec3(x, -hh, 0.01f));
        v->push_back(osg::Vec3(x, hh, 0.01f));
    }
    for (float y = -hh; y <= hh + 0.01f; y += kGridSpacing) {
        v->push_back(osg::Vec3(-hw, y, 0.01f));
        v->push_back(osg::Vec3(hw, y, 0.01f));
    }

    osg::ref_ptr<osg::Vec4Array> c = new osg::Vec4Array;
    c->push_back(osg::Vec4(0.5f, 0.5f, 0.5f, 1.0f));

    osg::ref_ptr<osg::Geometry> g = new osg::Geometry;
    g->setUseDisplayList(false);
    g->setVertexArray(v);
    g->setColorArray(c);
    g->setColorBinding(osg::Geometry::BIND_OVERALL);
    g->addPrimitiveSet(new osg::DrawArrays(osg::PrimitiveSet::LINES, 0, v->size()));

    osg::ref_ptr<osg::LineWidth> lw = new osg::LineWidth(1.0f);
    g->getOrCreateStateSet()->setAttribute(lw);
    g->getOrCreateStateSet()->setMode(GL_LIGHTING, osg::StateAttribute::OFF);
    return g.release();
}

// 标志点（圆点 + 编号），绿=已扫 红=未扫
static osg::Group* createMarkers()
{
    osg::ref_ptr<osg::Group> grp = new osg::Group;

    int totalMarkers = kMarkerCols * kMarkerRows;
    std::vector<osg::Vec3> positions;
    float xMargin = 15.0f;
    float yMargin = 15.0f;
    float xStep = (kBoardW - 2 * xMargin) / (kMarkerCols - 1);
    float yStep = (kBoardH - 2 * yMargin) / (kMarkerRows - 1);
    for (int row = 0; row < kMarkerRows; ++row) {
        for (int col = 0; col < kMarkerCols; ++col) {
            float x = -kBoardW * 0.5f + xMargin + col * xStep;
            float y = -kBoardH * 0.5f + yMargin + row * yStep;
            positions.push_back(osg::Vec3(x, y, 0.1f));
        }
    }

    std::vector<bool> scanned(totalMarkers, false);
    for (int i = 0; i < 15 && i < totalMarkers; ++i) scanned[i] = true;

    const int segs = 32;
    for (size_t i = 0; i < positions.size(); ++i) {
        float cx = positions[i].x();
        float cy = positions[i].y();
        float cz = positions[i].z();

        osg::ref_ptr<osg::Vec3Array> v = new osg::Vec3Array;
        for (int s = 0; s < segs; ++s) {
            float a = (float)s / segs * 2.0f * 3.14159265f;
            v->push_back(osg::Vec3(cx + kMarkerRadius * cosf(a),
                                   cy + kMarkerRadius * sinf(a), cz));
        }
        osg::ref_ptr<osg::Vec4Array> c = new osg::Vec4Array;
        c->push_back(scanned[i] ? osg::Vec4(0, 1, 0, 1) : osg::Vec4(1, 0.3f, 0.3f, 1));

        osg::ref_ptr<osg::Geometry> circle = new osg::Geometry;
        circle->setUseDisplayList(false);
        circle->setVertexArray(v);
        circle->setColorArray(c);
        circle->setColorBinding(osg::Geometry::BIND_OVERALL);
        circle->addPrimitiveSet(new osg::DrawArrays(osg::PrimitiveSet::POLYGON, 0, segs));
        circle->getOrCreateStateSet()->setMode(GL_LIGHTING, osg::StateAttribute::OFF);

        osg::ref_ptr<osg::Geode> geode = new osg::Geode;
        geode->addDrawable(circle);

        osg::ref_ptr<osgText::Text> label = new osgText::Text;
        label->setText(std::to_string(i));
        label->setPosition(osg::Vec3(cx, cy, cz + 0.1f));
        label->setCharacterSize(12.0f);
        label->setAlignment(osgText::Text::CENTER_CENTER);
        label->setColor(osg::Vec4(1, 1, 1, 1));
        label->setAxisAlignment(osgText::Text::SCREEN);
        geode->addDrawable(label);

        grp->addChild(geode);
    }
    return grp.release();
}

// 递归计算节点包围盒
static osg::BoundingBox computeBoundingBox(osg::Node* node)
{
    osg::BoundingBox bb;
    if (auto* geode = dynamic_cast<osg::Geode*>(node)) {
        for (unsigned i = 0; i < geode->getNumDrawables(); ++i)
            bb.expandBy(geode->getDrawable(i)->getBoundingBox());
    }
    if (auto* group = dynamic_cast<osg::Group*>(node)) {
        for (unsigned i = 0; i < group->getNumChildren(); ++i)
            bb.expandBy(computeBoundingBox(group->getChild(i)));
    }
    return bb;
}

// 递归给节点所有 Geometry 设置统一颜色（关光照下也能显示）
static void applyColorRecursive(osg::Node* node, const osg::Vec4& color)
{
    if (auto* geode = dynamic_cast<osg::Geode*>(node)) {
        osg::ref_ptr<osg::Vec4Array> c = new osg::Vec4Array;
        c->push_back(color);
        for (unsigned i = 0; i < geode->getNumDrawables(); ++i) {
            osg::Geometry* geom = geode->getDrawable(i)->asGeometry();
            if (geom) {
                geom->setColorArray(c);
                geom->setColorBinding(osg::Geometry::BIND_OVERALL);
            }
        }
    }
    if (auto* group = dynamic_cast<osg::Group*>(node)) {
        for (unsigned i = 0; i < group->getNumChildren(); ++i)
            applyColorRecursive(group->getChild(i), color);
    }
}

// 手动解析 binary STL（绕过 osgDB 插件加载问题）
static osg::Geode* loadStlManual(const std::string& path)
{
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return nullptr;

    char header[80];
    if (fread(header, 1, 80, f) != 80) { fclose(f); return nullptr; }

    unsigned int numTris = 0;
    if (fread(&numTris, 4, 1, f) != 1) { fclose(f); return nullptr; }

    osg::ref_ptr<osg::Vec3Array> verts = new osg::Vec3Array;
    osg::ref_ptr<osg::Vec3Array> norms = new osg::Vec3Array;
    verts->reserve(numTris * 3);
    norms->reserve(numTris * 3);

    for (unsigned int i = 0; i < numTris; ++i) {
        float n[3], v[9];
        unsigned short attr;
        if (fread(n, 4, 3, f) != 3) break;
        if (fread(v, 4, 9, f) != 9) break;
        if (fread(&attr, 2, 1, f) != 1) break;

        verts->push_back(osg::Vec3(v[0], v[1], v[2]));
        verts->push_back(osg::Vec3(v[6], v[7], v[8]));  // p2 在前（交换 p1/p2 翻转绕序 CW→CCW）
        verts->push_back(osg::Vec3(v[3], v[4], v[5]));
        osg::Vec3 p0(v[0],v[1],v[2]), p1(v[3],v[4],v[5]), p2(v[6],v[7],v[8]);
        osg::Vec3 nm = (p2 - p0) ^ (p1 - p0);   // 与新绕序一致的叉积法线
        nm.normalize();
        for (int k = 0; k < 3; ++k) norms->push_back(nm);
    }
    fclose(f);

    osg::ref_ptr<osg::Geometry> geom = new osg::Geometry;
    geom->setUseDisplayList(false);
    geom->setVertexArray(verts);
    geom->setNormalArray(norms);
    geom->setNormalBinding(osg::Geometry::BIND_PER_VERTEX);
    geom->addPrimitiveSet(new osg::DrawArrays(osg::PrimitiveSet::TRIANGLES, 0, (int)verts->size()));

    // 第1项：LeadScan 式光照（叉积法线 + GL_LIGHTING + GL_LIGHT0 + twoSided + Material）
    osg::ref_ptr<osg::StateSet> ss = geom->getOrCreateStateSet();
    ss->setMode(GL_NORMALIZE, osg::StateAttribute::ON);
    ss->setMode(GL_LIGHTING, osg::StateAttribute::ON);
    ss->setMode(GL_LIGHT0, osg::StateAttribute::ON);
    osg::ref_ptr<osg::LightModel> lightModel = new osg::LightModel;
    lightModel->setTwoSided(true);  // 双面光照：翻转绕序后内表面法线朝里，需要twoSided才亮
    ss->setAttributeAndModes(lightModel.get());
    osg::ref_ptr<osg::Material> mat = new osg::Material;
    // alpha 0.15＝验证构建（260926：alpha 0.4 用户观感"没变"——0.75灰模型叠0.412灰
    // 背景混合后≈0.55 灰肉眼难辨；0.15 若模型近乎消失=混合生效，仅缺可透物）
    mat->setDiffuse(osg::Material::FRONT_AND_BACK, osg::Vec4(0.75f, 0.75f, 0.75f, 0.15f));
    mat->setAmbient(osg::Material::FRONT_AND_BACK, osg::Vec4(0.75f, 0.75f, 0.75f, 0.15f));
    mat->setSpecular(osg::Material::FRONT_AND_BACK, osg::Vec4(0.3f, 0.3f, 0.3f, 1.0f));
    mat->setShininess(osg::Material::FRONT_AND_BACK, 100.0f);
    ss->setAttributeAndModes(mat.get(), osg::StateAttribute::ON);
    // 透明双保险（260926 v3）：几何级也开混合＋透明桶——防父级 StateSet 模式被
    // 意外覆盖（xform 级已设；两处同设幂等）
    ss->setMode(GL_BLEND, osg::StateAttribute::ON);
    ss->setRenderingHint(osg::StateSet::TRANSPARENT_BIN);
    JMW_LOG_WARN("01-CalibDisplay",
        "[calib] createPoseModel v3：STL 已加载，材质 diffuse alpha=0.15（几何级混合开）");

    osg::ref_ptr<osg::Geode> geode = new osg::Geode;
    geode->addDrawable(geom);
    printf("  loadStlManual: %u 三角面, %zu 顶点\n", numTris, verts->size());
    return geode.release();
}

// STL 模型（使用 STL 原始坐标，不做居中/缩放/平移，颜色数组着色）
static osg::MatrixTransform* createPoseModel(const std::string& stlPath,
                                             float r, float g, float b)
{
    osg::ref_ptr<osg::Node> geo = loadStlManual(stlPath);
    {
        FILE* f = fopen("E:/workfold/20260509intergrate/calib_debug.log", "a");
        if (f) { fprintf(f, "createPoseModel stl=%s geo=%p\n", stlPath.c_str(), (void*)geo.get()); fclose(f); }
    }
    if (!geo) {
        printf("  STL 加载失败: %s\n", stlPath.c_str());
        return nullptr;
    }

    osg::BoundingBox bb = computeBoundingBox(geo);
    printf("  STL 包围盒: X[%.1f, %.1f] Y[%.1f, %.1f] Z[%.1f, %.1f]\n",
           bb.xMin(), bb.xMax(), bb.yMin(), bb.yMax(), bb.zMin(), bb.zMax());

    auto* xform = new osg::MatrixTransform;
    xform->setMatrix(osg::Matrix::identity());

    auto* cloned = dynamic_cast<osg::Node*>(geo->clone(osg::CopyOp::DEEP_COPY_NODES));
    osg::Node* child = cloned ? cloned : geo.get();
    applyColorRecursive(child, osg::Vec4(r, g, b, 1.0f));
    xform->addChild(child);

    osg::StateSet* ss = xform->getOrCreateStateSet();
    ss->setMode(GL_CULL_FACE, osg::StateAttribute::OFF);     // 不剔除，靠深度缓冲遮挡
    ss->setMode(GL_DEPTH_TEST, osg::StateAttribute::ON);     // 显式开启深度测试
    ss->setMode(GL_BLEND, osg::StateAttribute::ON);          // 半透明混合（配材质 alpha 0.4；
                                                             // 深度写保持默认开——外观除透明外零变化）
    // ⭐ 混合因子必须显式设（260926 真凶）：GL_BLEND ON 单开不透明——GL 默认因子
    // (ONE, ZERO)＝源完全替换目标；必须 (SRC_ALPHA, ONE_MINUS_SRC_ALPHA) 才按
    // alpha 混合（OSGWidget.cpp 各透明处同款写法）
    ss->setAttributeAndModes(new osg::BlendFunc(osg::BlendFunc::SRC_ALPHA,
                                                osg::BlendFunc::ONE_MINUS_SRC_ALPHA));
    ss->setRenderingHint(osg::StateSet::TRANSPARENT_BIN);    // 透明桶：排序绘制
    return xform;
}

// 偏差 HUD
static osg::Camera* createHud(int w, int h)
{
    auto* hud = new osg::Camera;
    hud->setReferenceFrame(osg::Transform::ABSOLUTE_RF);
    hud->setViewMatrix(osg::Matrix::identity());
    hud->setProjectionMatrix(osg::Matrix::ortho2D(0, w, 0, h));
    hud->setClearMask(GL_DEPTH_BUFFER_BIT);
    hud->setRenderOrder(osg::Camera::POST_RENDER, 10);

    auto* geode = new osg::Geode;
    hud->addChild(geode);

    osg::StateSet* ss = hud->getOrCreateStateSet();
    ss->setMode(GL_LIGHTING, osg::StateAttribute::OFF);
    ss->setMode(GL_DEPTH_TEST, osg::StateAttribute::OFF);

    struct Item { const char* label; float val; const char* unit; };
    Item items[] = {
        {"\xE5\x89\x8D\xE5\x90\x8E", 12.3f, "mm"},
        {"\xE5\xB7\xA6\xE5\x8F\xB3", -5.1f, "mm"},
        {"\xE8\xBF\x9C\xE8\xBF\x91",  8.7f, "mm"},
        {"\xE4\xBF\xAF\xE4\xBB\xB0",  2.1f, "\xC2\xB0"},
        {"\xE5\x81\x8F\xE8\x88\xAA", -1.3f, "\xC2\xB0"},
        {"\xE7\xBF\xBB\xE6\xBB\x9A",  0.5f, "\xC2\xB0"},
    };

    float panelX = (float)w - 260.0f;
    float panelH = 30.0f;
    float startY = (float)h - 40.0f;

    for (int i = 0; i < 6; ++i) {
        float y = startY - i * panelH;

        auto* label = new osgText::Text;
        label->setText(items[i].label);
        label->setPosition(osg::Vec3(panelX, y, 0));
        label->setCharacterSize(16.0f);
        label->setColor(osg::Vec4(1, 1, 1, 1));
        geode->addDrawable(label);

        char buf[32];
        snprintf(buf, sizeof(buf), "%+.1f%s", items[i].val, items[i].unit);
        auto* val = new osgText::Text;
        val->setText(buf);
        val->setPosition(osg::Vec3(panelX + 60, y, 0));
        val->setCharacterSize(16.0f);
        float level = fabsf(items[i].val) / (i < 3 ? 30.0f : 10.0f);
        level = std::min(level, 1.0f);
        val->setColor(osg::Vec4(level, 1 - level, 0, 1));
        geode->addDrawable(val);

        for (int j = 0; j < 5; ++j) {
            float segLevel = j / 4.0f;
            float alpha = (segLevel <= level) ? 1.0f : 0.2f;
            float bx = panelX + 150 + j * 18;
            float by = y - 2;

            osg::ref_ptr<osg::Vec3Array> v = new osg::Vec3Array;
            v->push_back(osg::Vec3(bx, by, 0));
            v->push_back(osg::Vec3(bx + 16, by, 0));
            v->push_back(osg::Vec3(bx + 16, by + 14, 0));
            v->push_back(osg::Vec3(bx, by + 14, 0));

            osg::ref_ptr<osg::Vec4Array> c = new osg::Vec4Array;
            c->push_back(osg::Vec4(segLevel, 1 - segLevel, 0, alpha));

            auto* seg = new osg::Geometry;
            seg->setUseDisplayList(false);
            seg->setVertexArray(v);
            seg->setColorArray(c);
            seg->setColorBinding(osg::Geometry::BIND_OVERALL);
            seg->addPrimitiveSet(new osg::DrawArrays(osg::PrimitiveSet::QUADS, 0, 4));
            geode->addDrawable(seg);
        }
    }
    return hud;
}

osg::Group* buildCalibScene(const std::string& stlPath)
{
    osg::ref_ptr<osg::Group> root = new osg::Group;

    // 仅扫描仪：3D 场景
    auto* scanGroup = new osg::MatrixTransform;
    scanGroup->setMatrix(osg::Matrix::translate(0.0f, 250.0f, 0.0f) *
                         osg::Matrix::rotate(osg::DegreesToRadians(90.0f), osg::Vec3(0, 0, 1)) *
                         osg::Matrix::scale(0.7f, 0.7f, 0.7f));
    {
        auto* target = createPoseModel(stlPath, 0, 1, 0);
        if (target)  scanGroup->addChild(target);
    }
    root->addChild(scanGroup);

    return root.release();
}

// ============================================================================
// CalibBoard2D — 客户端标定实时面板（261128 扩展；未激活时画原静态示意图）
// ============================================================================
CalibBoard2D::CalibBoard2D(QWidget* parent) : QWidget(parent)
{
    setAutoFillBackground(true);
    QPalette pal = palette();
    pal.setColor(QPalette::Window, Qt::white);
    setPalette(pal);
    setMinimumWidth(380);
}

void CalibBoard2D::setLiveFrame(const QImage& frame, const std::vector<QPointF>& dots,
                                const std::vector<int>& anchorIdx, bool numberingOk)
{
    frame_ = frame;
    dots_ = dots;
    anchor_ = anchorIdx;
    numberingOk_ = numberingOk;
    update();
}

void CalibBoard2D::setLiveText(const QString& title, const QString& target, const QString& hint)
{
    title_ = title;
    target_ = target;
    hint_ = hint;
    update();
}

void CalibBoard2D::setLiveReadings(const QString& distText, bool distOk,
                                   const QString& yawText, bool yawOk,
                                   const QString& pitchText, bool pitchOk)
{
    distText_ = distText; distOk_ = distOk;
    yawText_ = yawText;   yawOk_ = yawOk;
    pitchText_ = pitchText; pitchOk_ = pitchOk;
    update();
}

// 原静态示意图（旧五态循环采集流程回退时保持原样）
static void paintStaticBoard(QPainter& p, const QRect& r)
{
    const int w = r.width();
    const int h = r.height();
    p.fillRect(r, QColor(245, 245, 245));

    int margin = 40;
    int boardX = margin;
    int boardY = margin;
    int boardW = w - 2 * margin;
    int boardH = h - 2 * margin;

    p.fillRect(boardX, boardY, boardW, boardH, Qt::white);

    int cols = 7, rows = 6;
    p.setPen(QPen(QColor(200, 200, 200), 1));
    for (int i = 0; i <= cols; ++i) {
        int x = boardX + i * boardW / cols;
        p.drawLine(x, boardY, x, boardY + boardH);
    }
    for (int i = 0; i <= rows; ++i) {
        int y = boardY + i * boardH / rows;
        p.drawLine(boardX, y, boardX + boardW, y);
    }

    int markerCols = 6, markerRows = 7;
    float xMargin = boardW * 0.08f;
    float yMargin = boardH * 0.08f;
    float xStep = (boardW - 2 * xMargin) / (markerCols - 1);
    float yStep = (boardH - 2 * yMargin) / (markerRows - 1);
    float radius = 8.0f;

    p.setFont(QFont("Arial", 7));
    int idx = 0;
    for (int c = 0; c < markerCols; ++c) {
        for (int rr = 0; rr < markerRows; ++rr) {
            float cx = boardX + xMargin + c * xStep;
            float cy = boardY + yMargin + rr * yStep;

            p.setBrush(QBrush(QColor(200, 50, 50)));
            p.setPen(Qt::NoPen);
            p.drawEllipse(QPointF(cx, cy), radius, radius);

            p.setPen(QPen(Qt::white));
            p.drawText(QRectF(cx - 10, cy - 8, 20, 16), Qt::AlignCenter, QString::number(idx++));
        }
    }

    p.setPen(QPen(QColor(100, 100, 100), 2));
    p.setBrush(Qt::NoBrush);
    p.drawRect(boardX, boardY, boardW, boardH);
}

// 一行读数（达标绿✓／未达标红✗）
static int readingWidth(QPainter& p, const QString& text)
{
    return p.fontMetrics().boundingRect(text + QStringLiteral("  ✓ ")).width();
}

static void drawReading(QPainter& p, double x, double y, const QString& text, bool ok)
{
    p.setPen(QPen(ok ? QColor(0x2d, 0x8a, 0x2d) : QColor(0xd0, 0x50, 0x3a)));
    p.drawText(QRectF(x, y, 2000.0, 24.0), Qt::AlignLeft | Qt::AlignVCenter,
               text + (ok ? QStringLiteral("  ✓") : QStringLiteral("  ✗")));
}

void CalibBoard2D::paintEvent(QPaintEvent*)
{
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing);
    p.setRenderHint(QPainter::SmoothPixmapTransform);
    if (!live_) {
        paintStaticBoard(p, rect());
        return;
    }

    const int w = width();
    const int h = height();
    p.fillRect(rect(), QColor(250, 250, 250));
    const int m = 10;
    int y = m;
    auto line = [&](const QString& text, int px, bool bold, const QColor& color, int height) {
        if (text.isEmpty()) return;
        p.setPen(QPen(color));
        QFont f = font();
        f.setPixelSize(px);
        f.setBold(bold);
        p.setFont(f);
        p.drawText(QRectF(m, y, w - 2 * m, height), Qt::AlignLeft | Qt::AlignVCenter, text);
        y += height;
    };
    line(title_, 21, true, QColor(30, 30, 30), 32);       // 客户端标定  第 7/25 个姿态（已采 6）
    line(target_, 15, false, QColor(90, 90, 90), 24);     // 目标：距离 400mm · 倾斜 12° · 方位 45°
    line(hint_, 16, true, QColor(0, 102, 255), 26);       // 换位：抬高 8cm，俯视板心

    // 三项读数：宽则并排、窄则竖排——逐项达标着色
    {
        QFont f = font();
        f.setPixelSize(16);
        f.setBold(true);
        p.setFont(f);
        const int wD = readingWidth(p, distText_), wY = readingWidth(p, yawText_), wP = readingWidth(p, pitchText_);
        const double gap = 22.0;
        if (m + wD + gap + wY + gap + wP <= w - m) {
            drawReading(p, m, y, distText_, distOk_);
            drawReading(p, m + wD + gap, y, yawText_, yawOk_);
            drawReading(p, m + wD + gap + wY + gap, y, pitchText_, pitchOk_);
            y += 28;
        } else {
            drawReading(p, m, y, distText_, distOk_);   y += 24;
            drawReading(p, m, y, yawText_, yawOk_);     y += 24;
            drawReading(p, m, y, pitchText_, pitchOk_); y += 24;
        }
    }

    // 标记帧实时画面（等比缩放居中）＋编号成功的点
    const QRectF viewRect(m, y + 4, w - 2 * m, std::max(60.0, double(h - y - 4 - m)));
    p.setPen(QPen(QColor(170, 170, 170), 1));
    p.setBrush(QBrush(QColor(235, 235, 235)));
    p.drawRect(viewRect);
    auto centerText = [&](const QString& text) {
        p.setPen(QPen(QColor(110, 110, 110)));
        QFont f = font();
        f.setPixelSize(15);
        p.setFont(f);
        p.drawText(viewRect, Qt::AlignCenter, text);
    };
    if (frame_.isNull()) {
        centerText(QStringLiteral("等待相机画面…"));
        return;
    }
    const double sc = std::min(viewRect.width() / frame_.width(),
                               viewRect.height() / frame_.height());
    const double fw = frame_.width() * sc, fh = frame_.height() * sc;
    const double ox = viewRect.x() + (viewRect.width() - fw) / 2.0;
    const double oy = viewRect.y() + (viewRect.height() - fh) / 2.0;
    p.drawImage(QRectF(ox, oy, fw, fh), frame_);
    const QColor dotColor = numberingOk_ ? QColor(0x2d, 0x8a, 0x2d) : QColor(230, 150, 0);
    p.setBrush(Qt::NoBrush);
    for (size_t i = 0; i < dots_.size(); ++i) {
        const QPointF c(ox + dots_[i].x() * sc, oy + dots_[i].y() * sc);
        const bool anchor = (i < anchor_.size() && anchor_[i] >= 0);
        p.setPen(QPen(dotColor, anchor ? 3 : 2));
        p.drawEllipse(c, anchor ? 9.0 : 5.0, anchor ? 9.0 : 5.0);
    }
    if (!numberingOk_) {
        const QRectF strip(ox, oy + fh - 34.0, fw, 34.0);
        p.fillRect(strip, QColor(200, 50, 40, 215));
        p.setPen(QPen(Qt::white));
        QFont f = font();
        f.setPixelSize(16);
        f.setBold(true);
        p.setFont(f);
        p.drawText(strip, Qt::AlignCenter, QStringLiteral("未识别到标定板——对准板心"));
    }
}

// ============================================================================
// CalibBoardStatus — 标定板标志点状态图（261128：客户端标定分屏右半边的"棋盘"）
// ============================================================================
namespace {
constexpr double kBoardMarginMm = 15.0;   // 板外形留边（client_board.json boardMarginMm 同值——BoardSpec 不带该字段）

QString anchorLabel(int k) { return QString(QChar(static_cast<ushort>('A' + k))); }
}

CalibBoardStatus::CalibBoardStatus(QWidget* parent) : QWidget(parent)
{
    setAutoFillBackground(true);
    QPalette pal = palette();
    pal.setColor(QPalette::Window, Qt::white);
    setPalette(pal);
    setMinimumWidth(240);
}

void CalibBoardStatus::setBoardSpec(const scal::BoardSpec& spec)
{
    boardMm_ = QRectF();
    cellKind_.clear(); cellAnchor_.clear(); cellMm_.clear();
    anchorMm_.clear(); anchorInGrid_.clear();
    gridHit_.clear();   anchorHit_.clear();
    numberingOk_ = false;
    cols_ = spec.cols;
    rows_ = spec.rows;
    dotR_ = spec.dotRadiusMm;
    bigR_ = spec.bigDotRadiusMm;
    pitchMinMm_ = std::max(1.0, std::min(spec.pitchX(), spec.pitchY()));
    update();
    if (cols_ < 2 || rows_ < 2) return;    // 退化板定义：保持静态示意图

    const size_t cols = static_cast<size_t>(cols_), rows = static_cast<size_t>(rows_);
    const size_t n = cols * rows;
    cellKind_.assign(n, 0);
    cellAnchor_.assign(n, -1);
    cellMm_.reserve(n);
    for (int r = 0; r < rows_; ++r) {
        for (int c = 0; c < cols_; ++c) {
            const cv::Point2d mm = spec.dotAt(c, r);
            cellMm_.push_back(QPointF(mm.x, mm.y));
            if (spec.isMissing(c, r)) cellKind_[static_cast<size_t>(r) * cols + static_cast<size_t>(c)] = 1;
        }
    }
    const std::vector<cv::Point2d> anchors = spec.anchorsMm();
    for (size_t k = 0; k < anchors.size(); ++k) {
        anchorMm_.push_back(QPointF(anchors[k].x, anchors[k].y));
        bool inGrid = false;
        if (k < spec.bigDots.size()) {                    // 格位锚：落格位画大点
            const int c = spec.bigDots[k].x, r = spec.bigDots[k].y;
            if (c >= 0 && c < cols_ && r >= 0 && r < rows_) {
                const size_t i = static_cast<size_t>(r) * cols + static_cast<size_t>(c);
                cellKind_[i] = 2;
                cellAnchor_[i] = static_cast<int>(k);
                inGrid = true;
            }
        }
        anchorInGrid_.push_back(inGrid ? 1 : 0);
    }
    // 板外形：网格四角外扩（容纳网格外锚）＋留边
    double x0 = cellMm_.front().x(), y0 = cellMm_.front().y();
    double x1 = cellMm_[cols - 1].x();
    double y1 = cellMm_[(rows - 1) * cols].y();
    for (const QPointF& a : anchorMm_) {
        x0 = std::min(x0, a.x() - bigR_); x1 = std::max(x1, a.x() + bigR_);
        y0 = std::min(y0, a.y() - bigR_); y1 = std::max(y1, a.y() + bigR_);
    }
    boardMm_ = QRectF(x0 - kBoardMarginMm, y0 - kBoardMarginMm,
                      (x1 - x0) + 2.0 * kBoardMarginMm, (y1 - y0) + 2.0 * kBoardMarginMm);
    gridHit_.assign(n, 0);
    anchorHit_.assign(anchorMm_.size(), 0);
}

void CalibBoardStatus::setDetected(const std::vector<int>& anchorIdx, const std::vector<int>& col,
                                   const std::vector<int>& row, bool numberingOk)
{
    std::fill(gridHit_.begin(), gridHit_.end(), 0);
    std::fill(anchorHit_.begin(), anchorHit_.end(), 0);
    numberingOk_ = numberingOk;
    const size_t n = std::min({anchorIdx.size(), col.size(), row.size()});   // 三者等长；取最短防越界
    const size_t cols = static_cast<size_t>(cols_);
    for (size_t i = 0; i < n; ++i) {
        if (col[i] >= 0 && col[i] < cols_ && row[i] >= 0 && row[i] < rows_)
            gridHit_[static_cast<size_t>(row[i]) * cols + static_cast<size_t>(col[i])] = 1;
        if (anchorIdx[i] >= 0 && static_cast<size_t>(anchorIdx[i]) < anchorHit_.size())
            anchorHit_[static_cast<size_t>(anchorIdx[i])] = 1;
    }
    update();
}

void CalibBoardStatus::paintEvent(QPaintEvent*)
{
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing);
    if (boardMm_.isNull()) {                 // 无板定义（回退旧流程，无检测数据）：原静态示意图
        paintStaticBoard(p, rect());
        return;
    }
    const int w = width(), h = height();
    p.fillRect(rect(), QColor(250, 250, 250));
    const int m = 10;

    // 本帧检出统计（格位小点＋锚；缺孔不计）
    int hit = 0, total = 0, anchorHit = 0;
    for (size_t i = 0; i < cellKind_.size(); ++i) {
        if (cellKind_[i] == 1) continue;
        ++total;
        const bool isHit = cellKind_[i] == 2 ? anchorHit_[static_cast<size_t>(cellAnchor_[i])] != 0
                                             : gridHit_[i] != 0;
        if (isHit) ++hit;
    }
    for (size_t k = 0; k < anchorMm_.size(); ++k) {
        if (anchorInGrid_[k]) continue;
        ++total;
        if (anchorHit_[k]) ++hit;
    }
    for (char v : anchorHit_) anchorHit += v;

    int y = m;
    {
        const QRectF titleRect(m, y, w - 2 * m, 30);
        QFont f = font();
        f.setPixelSize(20);
        f.setBold(true);
        p.setFont(f);
        p.setPen(QPen(QColor(30, 30, 30)));
        p.drawText(titleRect, Qt::AlignLeft | Qt::AlignVCenter, QStringLiteral("标定板标志点"));
        f.setPixelSize(17);
        p.setFont(f);
        p.setPen(QPen(numberingOk_ && hit == total ? QColor(0x2d, 0x8a, 0x2d) : QColor(90, 90, 90)));
        p.drawText(titleRect, Qt::AlignRight | Qt::AlignVCenter,
                   QStringLiteral("本帧检出 %1 / %2（锚 %3/%4）")
                       .arg(hit).arg(total).arg(anchorHit).arg(static_cast<int>(anchorMm_.size())));
        y += 34;
    }
    {
        QFont f = font();
        f.setPixelSize(14);
        p.setFont(f);
        p.setPen(QPen(QColor(110, 110, 110)));
        p.drawText(QRectF(m, y, w - 2 * m, 20), Qt::AlignLeft | Qt::AlignVCenter,
                   QStringLiteral("绿＝本帧检出　红＝未检出　虚线＝缺孔　A 起＝锚点"));
        y += 24;
    }

    // 板：保持真实长宽比居中；有提示条时底部留一行
    const double availW = w - 2.0 * m;
    const double availH = std::max(60.0, double(h - y - m) - (notice_.isEmpty() ? 0.0 : 38.0));
    const double sc = std::min(availW / boardMm_.width(), availH / boardMm_.height());
    const double bw = boardMm_.width() * sc, bh = boardMm_.height() * sc;
    const double ox = m + (availW - bw) / 2.0, oy = y + (availH - bh) / 2.0;
    const double bx0 = boardMm_.left(), by0 = boardMm_.top();
    // 261128 用户指令：棋盘沿 Y 轴翻转（左右镜像，与左侧相机画面同向）——x 由板右缘
    // 反向映射；存储几何仍是真实板系，检出映射按 col/row 下标不走 mm，均不受影响
    const double bx1 = boardMm_.right();
    auto toPx = [&](const QPointF& mm) {
        return QPointF(ox + (bx1 - mm.x()) * sc, oy + (mm.y() - by0) * sc);
    };
    const size_t cols = static_cast<size_t>(cols_);

    p.setPen(QPen(QColor(150, 150, 150), 1));
    p.setBrush(QBrush(Qt::white));
    p.drawRoundedRect(QRectF(ox, oy, bw, bh), 6.0, 6.0);
    // 过点心的行列引导线
    p.setPen(QPen(QColor(228, 228, 228), 1));
    for (int c = 0; c < cols_; ++c)
        p.drawLine(toPx(cellMm_[static_cast<size_t>(c)]),
                   toPx(cellMm_[static_cast<size_t>(rows_ - 1) * cols + static_cast<size_t>(c)]));
    for (int r = 0; r < rows_; ++r)
        p.drawLine(toPx(cellMm_[static_cast<size_t>(r) * cols]),
                   toPx(cellMm_[(static_cast<size_t>(r) + 1) * cols - 1]));

    // 点径：真实比例，下限保可读、上限按最小间距封顶防重叠（小窗口）
    const QColor kHit(0x2d, 0x8a, 0x2d), kMiss(200, 50, 50);
    const double rSmall = std::min(std::max(9.0, dotR_ * sc), 0.36 * pitchMinMm_ * sc);
    const double rBig = std::max(rSmall + 2.0,
                                 std::min(std::max(13.0, bigR_ * sc), 0.46 * pitchMinMm_ * sc));
    auto drawDot = [&](const QPointF& c, double radius, bool isHit, const QString& label, bool isAnchor) {
        p.setPen(QPen(isAnchor ? QColor(40, 40, 40) : (isHit ? kHit : kMiss), isAnchor ? 2.5 : 1.0));
        p.setBrush(QBrush(isHit ? kHit : kMiss));
        p.drawEllipse(c, radius, radius);
        QFont f = font();
        f.setPixelSize(std::max(9, int(std::lround(radius * 1.15))));
        f.setBold(true);
        p.setFont(f);
        p.setPen(QPen(Qt::white));
        p.drawText(QRectF(c.x() - radius, c.y() - radius, 2.0 * radius, 2.0 * radius),
                   Qt::AlignCenter, label);
    };
    for (int r = 0; r < rows_; ++r) {
        for (int c = 0; c < cols_; ++c) {
            const size_t i = static_cast<size_t>(r) * cols + static_cast<size_t>(c);
            const QPointF cpx = toPx(cellMm_[i]);
            if (cellKind_[i] == 1) {                 // 缺孔：虚线空心圈＋灰编号（不计入统计）
                p.setPen(QPen(QColor(170, 170, 170), 1.2, Qt::DashLine));
                p.setBrush(Qt::NoBrush);
                p.drawEllipse(cpx, rSmall * 0.8, rSmall * 0.8);
                QFont f = font();
                f.setPixelSize(9);
                p.setFont(f);
                p.setPen(QPen(QColor(150, 150, 150)));
                p.drawText(QRectF(cpx.x() - rSmall, cpx.y() - rSmall, 2.0 * rSmall, 2.0 * rSmall),
                           Qt::AlignCenter, QString::number(c * rows_ + r));
                continue;
            }
            const bool isAnchor = cellKind_[i] == 2;
            const bool isHit = isAnchor ? anchorHit_[static_cast<size_t>(cellAnchor_[i])] != 0
                                        : gridHit_[i] != 0;
            drawDot(cpx, isAnchor ? rBig : rSmall, isHit,
                    isAnchor ? anchorLabel(cellAnchor_[i]) : QString::number(c * rows_ + r), isAnchor);
        }
    }
    for (size_t k = 0; k < anchorMm_.size(); ++k) {      // 网格外锚
        if (anchorInGrid_[k]) continue;
        drawDot(toPx(anchorMm_[k]), rBig, anchorHit_[k] != 0, anchorLabel(static_cast<int>(k)), true);
    }

    if (!notice_.isEmpty()) {
        const QRectF strip(m, oy + bh + 2.0, w - 2.0 * m, 32.0);
        p.fillRect(strip, noticeWarn_ ? QColor(200, 50, 40, 225) : QColor(90, 90, 90, 200));
        p.setPen(QPen(Qt::white));
        QFont f = font();
        f.setPixelSize(16);
        f.setBold(true);
        p.setFont(f);
        p.drawText(strip, Qt::AlignCenter, notice_);
    }
}

} // namespace calib_display
