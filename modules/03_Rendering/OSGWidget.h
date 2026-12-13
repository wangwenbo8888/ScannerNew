#pragma once

#include <QOpenGLWidget>
#include <QTimer>
#include <QLabel>
#include <QContextMenuEvent>

#include <opencv2/core.hpp>   // cv::Point3f/Vec3b（loadCloudSnapshot 值签名）

#include <osgViewer/GraphicsWindow>
#include <osgViewer/Viewer>
#include <osg/Group>
#include <osg/Array>     // 261205 Vec3sArray（激光法线属性——归一化短整型）
#include <osgGA/TrackballManipulator>

#include <osg/MatrixTransform>
#include <osg/Shape>
#include <osg/ShapeDrawable>
#include <osg/Camera>

#include <array>       // 261120 R3-B1：RenderStats 帧间隔直方图（std::array 值拷贝）
#include <atomic>
#include <chrono>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include <cstdint>


class OSGWidget : public QOpenGLWidget
{
    Q_OBJECT
public:
    explicit OSGWidget(QWidget *parent = nullptr);
    ~OSGWidget();

    void setSceneData(osg::Node *node);
    void setCenterOverlayVisible(bool visible);
    osgViewer::Viewer* viewer() { return m_viewer.get(); }
    osg::Group* root() { return m_root.get(); }

    /// 261108 点大小随体素分辨率（用户密度档）：点大小=voxel×6px（0.5mm→3px
    /// 出厂基准、0.25→1.5px、1.0→6px）。app 组合根在会话启动时注入（03 不
    /// 反向依赖 02/08——禁令口径）。mm<=0 忽略。
    void setCloudVoxelMm(double mm);

    void loadPointCloud(const std::vector<osg::Vec3>& points);
    void loadPointCloud(const std::vector<osg::Vec3>& points,
                        const std::vector<osg::Vec4ub>& colors);

    // LeadScan 移植：带法线的动态点云（VBO + DYNAMIC）
    void loadPointCloudWithNormals(const std::vector<osg::Vec3>& points,
                                  const std::vector<osg::Vec3>& normals,
                                  const osg::Vec4& color = osg::Vec4(0.0f, 0.604f, 0.804f, 1.0f));

    // LeadScan 移植：加载网格文件（STL/OBJ，带光照材质）
    bool loadMesh(const QString& filepath);
    /// 261017 最近一次 loadMesh 的三角面数（失败清 0；非索引网格＝顶点数/3）
    /// ——工程树「三角面 001」计数显示用
    size_t lastMeshTriangleCount() const { return m_lastMeshTriangles; }

    // 261212 自 zg_chain 沙盒移植：实时三角面预览（261213 升级支持索引直连 VBO+EBO / Host 回退）
    void updateLiveMeshDirect(const void* dVerts, const void* dTris, bool indexed,
                              int nv, int nt, long long gen,
                              bool bboxValid, const double bbox[6],
                              std::shared_ptr<std::mutex> devLock,
                              std::shared_ptr<std::atomic<bool>> devAlive,
                              std::function<void()> onDirectFailed);
    void updateLiveMeshHost(const std::vector<float>& verts,
                            const std::vector<uint32_t>& tris,
                            bool bboxValid, const double bbox[6]);
    void clearLiveMesh();
    void setLiveMeshVisible(bool visible);
    void setLaserCloudVisible(bool visible);
    /// 261212 直接从内存顶点/索引加载成品三角网格（Z6 原版复刻构网收工自动上屏）
    void loadMeshFromMemory(const std::vector<float>& verts,
                            const std::vector<uint32_t>& tris);

    // LeadScan 移植：加载标志点（点精灵版——无法线数据时的回退）
    void loadMarkerPoints(const std::vector<osg::Vec3>& markers,
                          const osg::Vec4& color = osg::Vec4(1.0f, 0.0f, 0.0f, 1.0f));
    /// 261205 normals（可空）：与 laser 等长的单位法线（人工定义＝采集视线），逐点
    /// 同下标；非空时方块点着色器按「法线·视线」算明暗（头灯）。(0,0,0)=该点未知→不着色
    void loadLaserPoints(const std::vector<osg::Vec3>& laser,
                         const std::vector<osg::Vec3>* normals = nullptr);   // 激光点云（青色小点，host 块直推）
    /// 261018 增量追加（用户口径：只渲染增加的点）：几何未建时回退全量路径；
    /// 已建则在尾部补 4 顶点/点（老段零重建——OSG dirty 整幅 VBO 重传仍在，
    /// 但 UI 线程的重建循环/色数组全免）。显示总点数由 MainWindow 帽控
    void appendLaserPoints(const std::vector<osg::Vec3>& add,
                           const std::vector<osg::Vec3>* normals = nullptr);
    /// 261018 软删计数：激光显示级已删点数（applyLassoDelete 增/undoDelete 减/
    /// 全量重建清零）——统计栏「删除即变少」口径（仓库真值随物理化对齐）
    size_t laserSoftDeleted() const { return m_laserSoftDeleted; }
    /// 261018 激光删除位置集（撤销账本驱动）：终版云（GBA 重放）按下标找不回
    /// 删除点（重放重排）——按空间位置剔除；返回当前有效删除位置
    std::vector<osg::Vec3> laserDeletedPositions() const;
    /// 261017 方块点（用户口径：按分辨率档显示大小不同的方块）：激光点按体素值
    /// 透视缩放 gl_PointSize（GL_POINTS 默认方形光栅化——顶点着色器逐点算屏幕
    /// 边长=体素 mm×增益×相机比例/距离）。worldMm<=0＝回退旧固定 4px 圆点口径
    void setLaserPointWorldSize(float worldMm);

    /// 定向圆盘版（2026-09-05）：按重建法线做**世界系固定朝向**圆盘——标志点
    /// 与法线不随视角变化（侧看变扁＝物理正确；点精灵版永远正对相机为旧观感）。
    /// normals 与 markers 等长（缺失/零向量回退点精灵样式朝上）；圆盘半径
    /// m_markerDiscRadiusMm（默认 2.5mm）。
    void loadMarkerPoints(const std::vector<osg::Vec3>& markers,
                          const std::vector<osg::Vec3>& normals);

    /// 261017 方块点共享材质：懒建 program＋uniforms（激光/仓库快照/导入云
    /// buildCloudGeode 全部走此——GL_POINTS 光栅本机恒圆点的根治替换）；
    /// cbHost 挂相机参数同步回调（每帧 uPixPerMm/uCamRight/uCamUp）
    void applySquarePointState(osg::StateSet* ss, osg::Node* cbHost);

    // LeadScan 移植：自动相机定位到场景包围球
    void autoFitCamera();
    bool loadTestData(int numPoints);
    bool loadTestDataFromPLY(const std::string& filepath, int numPoints);

    // 点云快照摄入（ADR7.8 窄接口——2026-09-01 解 PointCloudBuffer 耦合：
    // 快照拉取归调用方，渲染只吃值类型，不再前置声明 06 实现类）
    void loadCloudSnapshot(uint64_t version,
                           const std::vector<cv::Point3f>& points,
                           const std::vector<cv::Vec3b>& colors);
    void clearScene();

    // —— P1 渲染加固（docs/plans/2026-08-25-渲染模块加固计划.md）——
    // 轻量事件出口：03 不直接依赖 base/EventBus，app 装配桥接（码表 RenderSanity.h RenderEvent）
    using RenderFaultSink = std::function<void(int code, const std::string& msg)>;
    void setFaultSink(RenderFaultSink sink) { m_faultSink = std::move(sink); }
    // 摄入预算：点数上限（超限均匀抽稀＋0x0312 上报）与包围盒半径上限（mm，越界拒绝）
    void setIngestBudget(size_t maxPoints, double maxExtentMm);
    bool isRenderSuspended() const { return m_renderSuspended; }
    bool tryResumeRender();                  // 挂起后恢复（外部按钮/定时重试）
    uint64_t lastIngestedVersion() const { return m_lastIngestVersion; }

    // —— 扫描视角跟随（marker 云生长感知自动取景；SceneFeed 更新路径消费）——
    void setAutoViewFit(bool on) { m_autoViewFit = on; }
    /// 261115 第一人称视角跟随（public——app 位姿信号接线）：按配准位姿 R/T
    /// 设相机（所见即扫描仪所见）；内部 150ms 节流＋拖拽避让＋maybeAutoFrame 让位
    void applyScannerPoseView(const double R[9], const double T[3]);
    bool autoViewFit() const { return m_autoViewFit; }

    // 渲染观测（P3）：只读快照——app 装配喂 HardwareMonitor（processFps 等）
    struct RenderStats {
        uint64_t framesDrawn = 0;    // 成功执行的 frame() 次数
        uint64_t ingestCount = 0;    // 已摄入的快照份数（过闸计入）
        double   lastFrameMs = 0.0;  // 最近一帧渲染耗时
        int      degradeLevel = 0;   // 自动降级级别（0=未降级；帧超时阶梯加一）
        bool     suspended = false;  // 渲染循环挂起标志
        // 261120 R3-B1 帧间隔直方图：paintGL 到达间隔 4 桶（<20/20-34/34-50/
        // ≥50ms）。只累计不清零——读取方按需调 resetFrameDeltaHist() 定窗口。fps＝平均速率，直方图＝间隔分布
        // 形状（vsync 拍频/定时器量化档位归哪一桶一眼可辨）。<20ms 桶含
        // 交互直调 update() 的合法近距帧（R3 红队口径）；>1000ms 离群不入桶
        std::array<uint32_t, 4> frameDeltaHist{};
    };
    RenderStats renderStats() const;
    /// 261120 R3-B1：直方图清零（打印方每 5s 调——见 frameDeltaHist 窗口语义）
    void resetFrameDeltaHist() { m_frameDeltaHist.fill(0); }

    void setCameraManipulator(osgGA::CameraManipulator* manipulator);
    void zoomView(double factor);   // 视点缩放（按键 View 上下文：factor<1 拉近/>1 拉远）
    /// P-2 显示远近档（261002 按键域 §3.3.2）：档 1-5 按档值系数相对基准视点
    /// 拉远（基准＝placeOptimalCamera/home 所设距离；系数产线对账前占位）。
    /// 只改预览观看远近，不碰采集参数
    void setViewDistanceLadder(int idx);   // 兼容壳（未用可后续清）— 见 zoomGears
    /// 显示远近按键缩放（261004 定版）：gears>0＝拉近（放大）、<0＝拉远（缩小），
    /// 每档合成 3 个滚轮刻度（与鼠标滑轮同路径同语义）；0＝no-op。方向由调用方
    /// （事件序列前后档差）推——控件内部不再持档号锚（跨重启失步＝首按反向根因）
    void zoomGears(int gears);
    void home();

    // Lasso / polyline selection
    /// 圈选工具类型（D3 栏1：三栏正交开关之一）
    enum class LassoTool { Polyline, Lasso };
    void enterLassoMode(LassoTool tool = LassoTool::Polyline);
    void enterLassoDeleteMode(LassoTool tool = LassoTool::Polyline);
    void exitLassoMode();
    bool isLassoMode() const { return m_lassoMode; }
    LassoTool lassoTool() const { return m_lassoToolType; }

    /// 可见标志点数（软删后 alpha>0 顶点折算——左侧统计栏刷新用）
    size_t visibleMarkerCount() const;
    /// 可见激光点数（软删 alpha=0 不计——05 P4b 激光侧计数口径）
    size_t visibleLaserCount() const;

    /// 显示级软删的标志点融合云下标集（退出编辑时 MainWindow 路由到真账本——
    /// P4b 物理化口。每圈选删除追加；undoDelete 不回收（物理化前保留原序；
    /// 物理化＝一次性全量 removePoints 后清空）
    ///（圆盘版 4 顶点/盘 → 下标÷4＝融合云下标；点精灵版 1:1）
    /// 清空时机：applyMarkerDeletes 物理化后／clearScene
    std::vector<uint32_t> pendingMarkerDeleteIndices() const { return m_pendingMarkerDel; }
    void clearPendingMarkerDeletes() { m_pendingMarkerDel.clear(); }
    /// 显示级删除的激光融合云下标（05 P4b 激光侧物理化口）
    std::vector<uint32_t> pendingCloudDeleteIndices() const { return m_pendingCloudDel; }
    void clearPendingCloudDeletes() { m_pendingCloudDel.clear(); }
    /// 【261205】关闭会话＝激光删除定案（app 在已删位置同步进点云仓库之后调用）：清空
    /// 激光撤销历史与待物理化下标账本——被删点已在仓库真删，会话结束后 3D 由仓库快照
    /// 重载；旧账本若带进新会话，其「全局点下标」会按编号误隐藏新会话的点
    void forgetDeleteHistory();
    void deleteSelectedPoints();
    void undoDelete();

    // 圈选目标类型（05 D3 栏3·对象类型过滤——显示级删除链用；缺省全开）
    enum LassoTarget { LassoNone = 0, LassoMarkers = 1, LassoClouds = 2 };
    void setLassoTargets(int mask) { m_lassoTargets = mask; }
    int lassoTargets() const { return m_lassoTargets; }

    // —— 261206 圈选按区域补删未上屏点（人工选 A）——
    // 显示减负会把超过 displayMaxPoints 的点隔一隐藏（真机趟 3：融合云 161.7 万只显示
    // 一半），圈选删除只能命中上了屏的点；关闭会话后视图全额重载，被藏起来的点冒出＝
    //「删除的点又回来」。圈选确认时视图把圈内的全量点（含未上屏）按同一投影/多边形
    //（「只删表面一层」时同做深度过滤）求出并通知 app，真删由 app 令仓库执行——视图
    // 只做几何判定与通知，不发起流程控制。撤销：动作号与撤销账本条目同一 actionId。
    /// 全量点提供者：圈选删除确认时由视图调用；返回仓库全量点（交错 xyz，世界系 mm）
    /// 的指针（app 持有、本次圈选期间有效），nullptr＝本次不补删
    using LassoFullCloudProvider = std::function<const std::vector<float>*()>;
    /// 补删通知：actionSeq＝本次圈选删除的动作号；cloudIndices＝圈内全量点在提供者
    /// 所指数组里的下标（已按深度模式过滤）
    using LassoRegionSink =
        std::function<void(uint64_t actionSeq, const std::vector<uint32_t>& cloudIndices)>;
    /// 261212 实时三角面圈删顶点通知：把被藏三角面的顶点世界位置随同一 actionSeq 并入删除账本，
    /// 避免“屏幕上三角面藏掉了、底层关联点未进删除账、全局优化重放后边缘/浮片复活”
    using LassoMeshPosSink =
        std::function<void(uint64_t actionSeq, std::vector<float>&& worldXyz)>;
    void setLassoFullCloudProvider(LassoFullCloudProvider p) { m_lassoFullCloudProvider = std::move(p); }
    void setLassoRegionSink(LassoRegionSink s) { m_lassoRegionSink = std::move(s); }
    void setLassoMeshPosSink(LassoMeshPosSink s) { m_lassoMeshPosSink = std::move(s); }
    /// 撤销账本里仍在的全部删除动作号（升序去重）——app 据此作废已撤销的隐藏点批次
    std::vector<uint64_t> aliveDeleteActions() const;

    // 圈选深度模式（D3 栏2：贯穿=圈中即选；只取表面=仅视图向最近层
    // minDepth＋容差带内的点——遮挡跨几何生效）；容差单位 mm
    void setLassoFirstLayer(bool on) { m_lassoFirstLayer = on; }
    bool lassoFirstLayer() const { return m_lassoFirstLayer; }
    void setLassoFirstLayerTolerance(double mm) { m_lassoFirstLayerTolMm = mm > 0 ? mm : 5.0; }

    // 显示/隐藏开关（右键菜单口）：作用于 m_markerRoot/m_laserRoot 的 NodeMask；
    // clearScene 后重建承袭开关状态；隐藏子树不参与圈选
    void setMarkerPointsVisible(bool visible);
    void setLaserPointsVisible(bool visible);
    bool markerPointsVisible() const { return m_markersVisible; }
    bool laserPointsVisible() const { return m_laserVisible; }
    // 261121 网格显示开关（右键菜单第三项；作用于 m_meshGeode）
    void setMeshVisible(bool visible);
    bool meshVisible() const { return m_meshVisible; }

    /// 集合最优取景（2026-09-05）：PCA 主平面法向面视＋上向＝面内主轴，
    /// 按有效半视场（含宽高比）填充 ~92%，near/far 紧致（深度精度）——
    /// 点云/标志点集合通用（导入路径调用）
    void fitCloudOptimal(const std::vector<osg::Vec3>& points);

    // Debug: validate projection matrix math
    void debugValidateProjection();

    // Center overlay: two circles + text
    void createCenterOverlay();

private:
    void updateStreamCameraView();
    void createAxesIndicator();
    void updateAxesView();
    void adjustViewToMaxProjection();
    void addLassoPoint(float mx, float my);
    void closeLasso();
    void updateLassoGeometry();
    void deletePointsInPolyline();

    // 圈选命中收集（高亮/删除共用）：多边形内顶点＋屏幕像素＋视图向深度
    //（对象类型掩码生效；m_lassoFirstLayer 时再经 filterLassoFirstLayer）
    struct LassoHit { osg::Geometry* geom; unsigned int vi; int px, py; float depth; };
    void collectLassoHits(const osg::Vec2Array* poly, std::vector<LassoHit>& hits);
    // 只取表面（D3 栏2·射线首交语义）：每个屏幕像素射线仅保留最近点
    //（容差带内并列保留——近重复点）；跨几何生效
    void filterLassoFirstLayer(std::vector<LassoHit>& hits);
    void applyLassoHighlight(const std::vector<LassoHit>& hits);
    void applyLassoDelete(const std::vector<LassoHit>& hits);
    bool isPointInPolygon2D(const osg::Vec2d& point, const osg::Vec2Array& polygon);
    void highlightSelectedPoints();
    void clearHighlight();
    void pushDeleteUndo(osg::Geometry* geom, const std::vector<unsigned int>& indices,
                        const std::vector<osg::Vec4ub>& origColors);

    // —— P1 渲染加固实现件 ——
    void reportFault(int code, const std::string& msg);   // m_faultSink 出口（无 sink 仅 qWarning）
    void suspendRender(const std::string& why);           // 挂起渲染循环（保 UI 存活）
    /// 261118 P1-6 显示级抽稀：按 m_degradeLevel 对已上屏激光块/快照层
    /// DrawArrays count 折半^L（可逆——count 恒可由块内 pts 复原）
    void applyLaserDisplayThinning();
    /// 261118 P1-9 渲染活动记账：交互/数据/相机事件调用——刷新活动时间戳
    /// （跳帧决策在渲染定时器 lambda：活动窗内每跳必画，空闲每 3 跳一帧）
    void noteRenderActivity() {
        m_lastFrameActivity = std::chrono::steady_clock::now();
    }
    // 构建点云 Geode（VBO+DYNAMIC；分配集中于此——异常可弃，场景未动）
    osg::ref_ptr<osg::Geode> buildCloudGeode(const std::vector<osg::Vec3>& points,
                                             const std::vector<osg::Vec4ub>* colors);
    void fitCameraToRoot();                               // 相机定位到场景包围球（原 loadPointCloud 尾块）
    /// 最优取景落位（fitCloudOptimal/流式加载完成共用）：给定中心/法向/上向/
    /// 包围半径——fov30 有效半视场填充，Trackball home
    void placeOptimalCamera(const osg::Vec3d& ctr, const osg::Vec3d& normal,
                            const osg::Vec3d& upv, double radiusMm);
    void maybeAutoFrame();                                // 扫描视角跟随：生长感知＋节流＋交互避让
    void setLeftCameraView();                             // 左相机视角：eye 沿 -z 看向点云中心、up=-y（OpenCV 系 y 向下，画面方向与左相机取景一致）
    /// 稳健标志点界（261004 视角污染修）：中心＝逐轴中位数、半径＝点到中心
    /// 距离 90 分位（离群伪点≤10% 不参与取景）。点数<5 或无效＝false（回退
    /// 纯包围球）。m_markerCoords 为标志点圆盘中心集
    bool robustMarkerBounds(osg::Vec3d& ctr, double& radius) const;


protected:
    void initializeGL() override;
    void resizeGL(int w, int h) override;
    void paintGL() override;

    void mouseMoveEvent(QMouseEvent *event) override;
    void mousePressEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;
    void mouseDoubleClickEvent(QMouseEvent *event) override;
    void wheelEvent(QWheelEvent *event) override;
    void contextMenuEvent(QContextMenuEvent *event) override;

signals:
    void streamProgress(int loaded, int total);
    void lassoCompleted();

private slots:
    void streamNextBatch();

private:
    osg::ref_ptr<osgViewer::GraphicsWindowEmbedded> m_gw;
    osg::ref_ptr<osgViewer::Viewer> m_viewer;
    osg::ref_ptr<osg::Group> m_root;
    QTimer *m_timer;
    QTimer *m_streamTimer;

    float m_lastMouseX;
    float m_lastMouseY;
    bool m_firstMouse;

    std::ifstream m_streamFile;
    std::vector<char> m_streamFileBuf;   // 流文件 1MB 缓冲（pubsetbuf——须存活于读全程）
    std::string m_streamPath;
    std::chrono::steady_clock::time_point m_streamStart;   // 加载耗时打点
    std::vector<char> m_streamReadBuf;   // 批量整块读缓冲（批×15B，成员复用免每批分配）
    int m_streamTotal = 0;
    int m_streamLoaded = 0;
    int m_streamBatch = 500000;
    bool m_streamDone = false;

    osg::Vec3 m_streamBBoxMin;
    osg::Vec3 m_streamBBoxMax;
    float m_streamCamDiag = -1.0f;   // 261120 R3-B4：上次流式取景的对角线（-1=
                                      //   未取过；>20% 增长才重设——防每批
                                      //   home(0) 劫持用户视角）
    bool m_streamBBoxValid = false;

    osg::ref_ptr<osg::Camera> m_axesCamera;
    osg::ref_ptr<osg::Group> m_axesGroup;

    // PCA accumulators for 200ms batch view adjustment
    osg::Vec3 m_pcaSum;
    double m_pcaSumXX, m_pcaSumXY, m_pcaSumXZ;
    double m_pcaSumYY, m_pcaSumYZ, m_pcaSumZZ;
    int m_pcaCount;
    int m_pcaTicks;

    // 2D screen lasso (selection mode)
    bool m_lassoMode = false;
    bool m_lassoDeleteMode = false;
    LassoTool m_lassoToolType = LassoTool::Polyline;   // D3 栏1 工具类型（260920 套索实现）
    bool m_lassoDragging = false;                      // 套索手绘拖拽中（Press 置/Release 清）
    QPointF m_lastLassoWidgetPos;                      // 手绘去抖：最近落点屏幕坐标（260920）
    bool m_hasLassoWidgetPos = false;
    int m_lassoTargets = LassoMarkers | LassoClouds;   // 对象类型过滤（setLassoTargets）
    LassoFullCloudProvider m_lassoFullCloudProvider;    // 261206 圈选按区域补删：全量点提供者（可空＝不补删）
    LassoRegionSink m_lassoRegionSink;                  // 261206 圈选按区域补删：通知出口（可空）
    LassoMeshPosSink m_lassoMeshPosSink;                // 261212 隐藏实时三角面顶点同步入删除账（可空）
    bool m_lassoFirstLayer = false;                    // 深度模式（栏2：只取表面）
    double m_lassoFirstLayerTolMm = 1.0;               // 表面层厚度（mm——2026-09-05 裁定：统一 1mm；SelectionService 同款默认）
    osg::ref_ptr<osg::Camera> m_lassoCamera;
    osg::ref_ptr<osg::Geometry> m_lassoGeom;
    osg::ref_ptr<osg::Vec3Array> m_lassoVerts;
    osg::ref_ptr<osg::DrawArrays> m_lassoDrawArrays;
    osg::ref_ptr<osg::Vec2Array> m_lassoPoints;
    int m_lassoSmoothCtl = -1;      // 261120 R3-B2：上次平滑输出的控制点数（-1=
                                    //   非平滑态/点数跳变→下次退全量重采样）
    bool m_lassoGeomDirty = false;  // 261120 R3-B2：套索几何待 flush（paintGL 消费
                                    //   ——dirty()/setCount 合帧，≤1 次整幅重传/渲染拍）
    bool m_closingLasso = false;    // 261120 R3-B2：closeLasso 重入护栏——模态
                                    //   确认框 exec() 派发的鼠标事件可二次触发
                                    //   闭合＝双份账本＋确认框叠开
    std::vector<osg::ref_ptr<osg::Vec2Array>> m_selectedPolylines;



    // Highlight tracking
    struct HighlightEntry {
        osg::Geometry* geom;
        std::vector<unsigned int> indices;
        std::vector<osg::Vec4ub> originalColors;
    };
    std::vector<HighlightEntry> m_highlights;

    // Our own copy of the projection matrix — OSG internals can corrupt the camera's
    // projection matrix during frame(), so we restore from this copy before each frame.
    osg::Matrix m_userProjection;
    osg::Matrix m_userView;        // 锁定的视图矩阵（loadPointCloud 时设置）
    bool m_viewLocked = false;     // 是否锁定视图

    // Camera state captured right after frame() — the actual matrices used for rendering.
    osg::Matrix m_camViewAfterFrame;
    osg::Matrix m_camProjAfterFrame;
    int m_camViewportW = 0;
    int m_camViewportH = 0;



    // CullCallback that captures the projection*view matrix from OSG's CullVisitor (used for culling, not rendering).
    struct HitTestCullCallback : public osg::NodeCallback
    {
        osg::Matrix* capturedMVP;
        osg::Matrix* capturedProj;
        osg::Matrix* capturedView;
        HitTestCullCallback(osg::Matrix* mvp, osg::Matrix* proj, osg::Matrix* view)
            : capturedMVP(mvp), capturedProj(proj), capturedView(view) {}
        void operator()(osg::Node* node, osg::NodeVisitor* nv) override
        {
            osgUtil::CullVisitor* cv = dynamic_cast<osgUtil::CullVisitor*>(nv);
            if (cv)
            {
                osg::Matrix mv = *cv->getModelViewMatrix();
                osg::Matrix proj = *cv->getProjectionMatrix();
                if (capturedMVP)
                    *capturedMVP = proj * mv;
                if (capturedProj)
                    *capturedProj = proj;
                if (capturedView)
                    *capturedView = mv;
            }
            traverse(node, nv);
        }
    };
    osg::ref_ptr<HitTestCullCallback> m_hitTestCallback;
    osg::Matrix m_capturedMVP;

    // Compute the actual MVP that OpenGL uses for rendering.
    // OSG stores matrices in row-major layout. When uploaded to OpenGL via glLoadMatrix,
    // the _v array is read as column-major, so OpenGL effectively gets the transposed matrix.
    // OpenGL rendering: clip = P_GL * V_GL * v  where P_GL = transpose(P_osg), V_GL = transpose(V_osg)
    inline osg::Matrix computeRenderingMVP(const osg::Matrix& proj, const osg::Matrix& view) const
    {
        osg::Matrix pT, vT;
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c)
            {
                pT(r, c) = proj(c, r);
                vT(r, c) = view(c, r);
            }
        return pT * vT;
    }

    // 261120 R3-B2：closeLasso() 入口自 m_camViewAfterFrame/m_camProjAfterFrame
    // 快照（最近一次成功 frame() 的矩阵＝用户所见帧；processEvents 已退役，
    // 不再有"闭合期强制 paint 覆写快照"问题）。本组四成员仅供命中测试；
    // paintGL 不写它们。m_framesDrawn==0 冷启动兜底读相机/manipulator 现值
    osg::Matrix m_hitTestView;
    osg::Matrix m_hitTestProj;
    int m_hitTestVpw = 0;
    int m_hitTestVph = 0;

    // Undo history
    struct DeleteEntry {
        osg::Geometry* geom;
        std::vector<unsigned int> indices;
        std::vector<osg::Vec4ub> originalColors;
        uint64_t actionId = 0;   // 同一次圈选删除（跨几何：点云+标志点）同组——
                                 // undo 按组整批恢复（260919：逐条恢复曾致
                                 // 「恢复后标志点未恢复」=一条已弹一条还压栈）
        std::vector<osg::Vec3> laserPos;   // 261018 激光删除点的空间位置（几何
                                           // 下标跨 GBA 重放失效——按位置剔除）
        std::vector<uint32_t> laserPointIdx;   // 261103 删除时全局点下标快照
                                           //（分块后 indices 为块内局部下标且
                                           // 块布局随全量重建变化——账本 purge/
                                           // 软删回扣须用删除时的全局口径）
    };
    std::vector<DeleteEntry> m_deleteHistory;
    uint64_t m_deleteActionSeq = 0;   // 删除动作序号（applyLassoDelete 每次 ++）

    // Center overlay (two circles + text)
    osg::ref_ptr<osg::Camera> m_centerOverlayCamera;
    bool m_centerOverlayVisible = true;

    // LeadScan 移植：动态点云几何
    osg::ref_ptr<osg::Group> m_cloudRoot;       // 点云根节点
    double m_cloudVoxelMm = 0.0;                // 261108 用户体素档（0=未注入→出厂 3px）
    osg::ref_ptr<osg::Group> m_markerRoot;      // 标志点根节点
    osg::ref_ptr<osg::Geode> m_cloudGeode;      // 点云叶节点
    osg::ref_ptr<osg::Geode> m_markerGeode;     // 标志点叶节点
    osg::ref_ptr<osg::Geometry> m_cloudGeom;    // 点云几何（DYNAMIC）
    osg::ref_ptr<osg::Geometry> m_markerGeom;   // 标志点几何
    osg::ref_ptr<osg::Vec3Array> m_cloudCoords;
    osg::ref_ptr<osg::Vec3Array> m_cloudNormals;
    osg::ref_ptr<osg::Vec4Array> m_cloudColors;
    osg::ref_ptr<osg::Vec3Array> m_markerCoords;
    osg::ref_ptr<osg::Vec4ubArray> m_markerColors;
    std::vector<uint32_t> m_pendingMarkerDel;   // 显示级删除的融合云下标（物理化口 P4b）
    std::vector<uint32_t> m_pendingCloudDel;    // 显示级删除的激光融合云下标（物理化口 P4b·激光侧）

    // 坐标轴
    osg::ref_ptr<osg::Geode> m_axesGeode;

    // —— P1 渲染加固状态（UI 线程属主）——
    RenderFaultSink m_faultSink;                    // 可空（app 装配期注入）
    uint64_t m_lastIngestVersion = 0;               // 版本短路记账（上次已摄入版本）
    size_t m_maxIngestPoints = (size_t{8} << 20);   // 摄入点数预算（默认 8M）
    double m_maxIngestExtentMm = 1.0e6;             // 包围盒半径上限（mm）
    bool m_renderSuspended = false;                 // 渲染循环挂起标志（paintGL 短路）

    // —— P2.2 帧耗时探针＋自动降级（UI 线程属主）——
    uint64_t m_framesDrawn = 0;                     // 成功 frame() 计数
    uint64_t m_ingestCount = 0;                     // 摄入计数
    double m_lastFrameMs = 0.0;                     // 最近帧耗时
    int m_overBudgetStreak = 0;                     // 连续超阈帧计数（5 触发降级）
    int m_degradeLevel = 0;                         // 降级级别（0..3——预算阶梯索引）
    int m_goodFrameStreak = 0;                      // 261118 P1-6 连续低耗时帧（150 自愈回落）
    size_t m_pcbShownPts = 0;                       // 261118 P1-6 快照层点数记账（显示抽稀用）
    static const size_t kDegradeBudgets[4];         // 8M/4M/1M/256K（cpp 定义）

    // —— 261118 P1-9 自适应帧率（跳帧版，UI 线程属主）——
    static constexpr int kIdleFrameDiv = 3;        // 261120 R3-B1 常量化（空闲每
                                                   //   N 跳一帧；Coarse 时代教训
                                                   //   见 ctor 注释）
    std::chrono::steady_clock::time_point m_lastFrameActivity{};  // 最近数据/相机活动
    uint64_t m_dbgTimerTicks = 0;                   // 渲染定时器跳计数（跳帧决策＋周期打点）

    // —— 261120 R3-B1 帧节拍观测（UI 线程属主）——
    std::chrono::steady_clock::time_point m_lastPaintClock{};  // 上次 paintGL 时刻（直方图差分锚）
    bool m_hasLastPaint = false;                   // 首帧只置锚不入桶（启动 delta 无意义）
    std::array<uint32_t, 4> m_frameDeltaHist{};    // 帧间隔 4 桶（resetFrameDeltaHist 清零）
    std::chrono::steady_clock::time_point m_tickHzT0{};  // tickHz 计时原点（首跳置）
    bool m_tickHzValid = false;                    // 首跳前无效（分母保护）

    // —— 扫描视角跟随（UI 线程属主）——
    bool m_autoViewFit = true;                      // 总开关（默认开）

    // —— 261118 P1-7 目标制平滑相机（paintGL 帧级插值落位）——
    // applyScannerPoseView/setLeftCameraView 只写目标，stepSmoothCamera 每帧
    // 指数趋近（eye lerp＋朝向 slerp——up 翻转走最短弧）经 Trackball
    // setTransformation 落位；用户按下鼠标/滚轮/缩放键即弃目标接管
    struct CamTarget {
        osg::Vec3d eye, center, up;                 // 目标位姿
        std::chrono::steady_clock::time_point tSet{};   // 设定时刻（2s 停更＝吸附清账）
        double tauMs = 120.0;                       // 趋近时间常数（位姿 120/取景 250）
        const char* src = "";                       // 261120 R3-B5：来源标签（跳变定位）
        bool valid = false;
    } m_camTarget;
    std::chrono::steady_clock::time_point m_lastCamStep{};   // 插值步时钟（dt 用）
    void stepSmoothCamera();                        // paintGL 每帧调（frame() 前）
    /// 261120 R3-B5：目标写入统一口（瞬时 home(0) 全退役的最后收口）——
    /// fitCameraToRoot/placeOptimalCamera/autoFitCamera/updateStreamCameraView
    /// 经此走平滑管线（τ 默认 250ms 大跳柔化）
    void setCameraTargetSmooth(const osg::Vec3d& eye, const osg::Vec3d& center,
                               const osg::Vec3d& up, double tauMs, const char* src);
    bool m_leftCamViewApplied = false;                  // 左相机视角已设（标志点会话首点设一次；重建后重置）
    float m_markerDiscRadiusMm = 2.5f;                  // 定向圆盘半径（世界系 mm）
    osg::ref_ptr<osg::Group> m_markerBbGroup;       // 标志点 billboard 容器（同心圆贴图朝屏）
    osg::ref_ptr<osg::Texture2D> m_markerTexture;   // 同心圆纹理（内白外黑）
    osg::ref_ptr<osg::Geode> m_pcbGeode;            // PointCloudBuffer 直读点云 geode（原子替换用）
    osg::ref_ptr<osg::Group> m_laserRoot;           // 激光点容器（分块几何）
    osg::ref_ptr<osg::Geode> m_laserGeode;          // 块几何宿主（一 drawable 一块）
    // 261103 激光点云分块几何（性能根治）：旧版一整块几何三数组，追加新点
    // dirty() 让 OSG 整幅重传全部顶点（200 万点≈192MB/次）＝显示刷新的结构
    // 性瓶颈。现按 kLaserChunkPts 点/块切分：每块独立 Geometry＋三数组，扫描
    // 追加只标脏「当前块」（重传≈6.3MB/块）；全量重建按块重灌。对外 API、
    // 渲染效果（每点 4 顶点 QUADS 方块＋同色 Vec4ub）、软删/撤销语义不变
    struct LaserChunk {
        osg::ref_ptr<osg::Geometry> geom;       // 块几何（VBO+DYNAMIC）
        osg::ref_ptr<osg::Vec3Array> coords;    // 坐标（每点 4 顶点）
        osg::ref_ptr<osg::Vec2Array> corners;   // 方块四角属性（aCorner）——建块时一次填满
                                                //   整块容量并标 STATIC，此后不改不 dirty（261211）
        osg::ref_ptr<osg::Vec4ubArray> colors;  // 逐顶点色（软删 alpha=0）
        // 261205 逐顶点法线（通用属性 9＝aNrm；归一化短整型→着色器得 [-1,1]；
        // 与 coords 等长，(0,0,0)=未知不着色）——头灯着色原料
        osg::ref_ptr<osg::Vec3sArray> normals;
        size_t pts = 0;                         // 块内已填点数（≤kLaserChunkPts）
    };
    static constexpr size_t kLaserChunkPts = 16384; // 块容量（点）：261118 P0-3 由
                                                    //   65536 缩小——OSG dirty() 按数组
                                                    //   当前长度整块重传，尾块越满越贵
                                                    //   （65536 点≈6.3MB/泵）；16384 上限
                                                    //   ≈1.6MB（-75%）。块数 31→122/百万
                                                    //   点级：draw call 与线性查表均已
                                                    //   证非瓶颈（<0.3% 帧预算）
    std::vector<LaserChunk> m_laserChunks;      // 块表（顺序＝全局点序；除尾块外
                                                // 恒满——块基址＝Σ前块点数。全量
                                                // 重建缩点时多余块清零保留**不销
                                                // 毁**：撤销账本持块几何裸指针）

    // —— 261103 激光分块内部辅助（追加/重建/编辑链/计数共用；块表空安全）——
    LaserChunk laserNewChunk();                          // 新块（挂 m_laserGeode）
    LaserChunk* laserChunkOf(osg::Geometry* g);          // 几何→块（非激光块 nullptr）
    const LaserChunk* laserChunkOf(const osg::Geometry* g) const;
    size_t laserChunkBase(const LaserChunk* ch) const;   // 块基址（全局点下标＝Σ前块点数）
    void laserRebuildChunks(const std::vector<osg::Vec3>& laser,
                            const std::vector<osg::Vec3>* normals = nullptr);  // 全量按块重灌
    void laserAppendRange(LaserChunk& ch,                // 块尾补点（只标脏本块）
                          const std::vector<osg::Vec3>& add,
                          const std::vector<osg::Vec3>* normals, size_t from, size_t cnt);
    float m_laserPointWorldMm = 0.0f;               // 261017 方块点：体素边长 mm
                                                    //   （存原值，0=固定 4px 口径；
                                                    //   屏幕边长=着色器 √档值×12 平方
                                                    //   根映射——27 档全区间 5~24px）
    osg::ref_ptr<osg::Uniform> m_laserWorldSizeUni; // uWorldSize（setLaserPointWorldSize 同步）
    osg::ref_ptr<osg::Uniform> m_laserPixPerMmUni;  // uPixPerMm（每帧回调按相机同步）
    osg::ref_ptr<osg::Uniform> m_laserCamRightUni;  // uCamRight（每帧回调＝视图矩阵列 0）
    osg::ref_ptr<osg::Uniform> m_laserCamUpUni;     // uCamUp（每帧回调＝视图矩阵列 1）
    osg::ref_ptr<osg::Program> m_sqProg;            // 261017 方块点共享 program
                                                    //   （激光/仓库快照/导入云一份数据）
    bool m_userInteracting = false;                 // 鼠标拖拽中（Press/Release 维护——交互期不抢视角；丢失 Release 由超时窗自愈）
    std::chrono::steady_clock::time_point m_lastInteractTime{};   // 最近交互时刻（Press/按住拖拽刷新——避让 3s 时间窗）
    std::chrono::steady_clock::time_point m_lastPoseViewTime{};   // 261115 最近位姿视角时刻（活跃期 maybeAutoFrame 让位）
    bool m_markersVisible = true;                   // 标志点显示开关（右键菜单；NodeMask 0=隐藏）
    bool m_laserVisible = true;                     // 激光点显示开关（右键菜单；NodeMask 0=隐藏）
    osg::ref_ptr<osg::Geode> m_meshGeode;           // 261121 网格叶节点（loadMesh 产物；新载换旧＋右键可隐藏）
    bool m_meshVisible = true;                      // 261121 网格显示开关（右键菜单）
    osg::ref_ptr<osg::Geode> m_liveMeshGeode;       // 261212 实时三角面预览叶节点（GPU 直连 / Host 回退）
    osg::ref_ptr<osg::Drawable> m_liveMeshDirect;   // 261212 显卡直连 Drawable（LiveMeshDrawable）
    osg::ref_ptr<osg::Program> m_liveMeshProg;      // 261212 双面头灯面片着色器（dFdx/dFdy 法线）
    bool m_liveMeshFramed = false;                  // 261212 实时三角面首次有效包围盒取景标志
    // 261212 实时三角面编辑态（圈选先隐藏、Ctrl+Z 撤销恢复、确认/关会话后随底层点云真删）
    std::vector<float> m_liveEditVerts;
    std::vector<uint32_t> m_liveEditTris;
    std::vector<uint8_t> m_liveEditTriAlive;
    osg::ref_ptr<osg::Geometry> m_liveEditGeom;
    osg::ref_ptr<osg::DrawElementsUInt> m_liveEditDe;
    struct LiveTriUndoEntry {
        uint64_t actionId = 0;
        std::vector<uint32_t> triIndices;
    };
    std::vector<LiveTriUndoEntry> m_liveTriUndo;
    size_t hideLiveMeshTrisInLasso(const osg::Vec2Array* poly, uint64_t actionId,
                                   std::vector<float>* hiddenVertsOut = nullptr);
    void rebuildLiveEditIndices();
    void clearLiveEditState();
    size_t m_lastMeshTriangles = 0;                 // 261017 最近导入网格三角面数（树计数用）
    size_t m_laserSoftDeleted = 0;                  // 261018 软删计数（统计栏即时扣减口径）
    QPoint m_rightPressGlobalPos;                   // 右键按下位置（拖拽阈值判定）
    bool m_suppressContextMenu = false;             // 右键拖拽平移/圈选闭合后松开不弹菜单
    double m_lastFitRadius = -1.0;                  // 上次取景时场景半径（-1=未取过）
    std::chrono::steady_clock::time_point m_lastFitTime{};   // 上次取景时刻（1s 节流）
};
