> ⚠️ 本目录进度只写在这份文档：更新「现状/日志」须同批派生《开发进度.md》（头部滚动＋问题池），地图按结构变化定点刷——缺一即未完成；目标段与问题取舍由人定，AI 不自行发起更新（规范 §2.3）。

# 03_Rendering · 渲染显示

## 1. 目标

- 三维视窗：点云/标志点/激光点/网格实时显示（渲染定时器 33ms 约 30fps、PLY 流式 5 万点/批、标志点圆盘半径 2.5mm）；自动取景填充约 92%、扫描跟随 1s 节流拖拽不抢视角；套索圈选删除＋软删撤销；默认预算 8M 点、连续 5 帧 >50ms 阶梯降级（8M/4M/1M/256K）；**产品容量演进目标：最大支持 5000 万点云（对应约 8000 万~1 亿三角面）的流畅实时显示与编辑**（261213 人工定标）
- 注意点：纯显示，不反向控制任何流程
〔待人定稿〕——人确认前为 AI 代拟

## 2. 现状

- 三维视窗·点云显示：达成｜`OSGWidget.h/.cpp`（QOpenGLWidget 子类，.cpp 实测 3981 行，261211 复核；另有纯函数头 LassoMask.h 77 行）整机唯一 3D 画布；loadPointCloud 单色/逐顶点色＋loadPointCloudWithNormals（VBO＋DYNAMIC）
- 三维视窗·标志点圆盘（半径 2.5mm）：部分达成｜有什么：loadMarkerPoints 按重建法线做世界系固定朝向圆盘（半径 2.5mm）＋法线缺失回退朝上；缺：真机标志点不显示（树计数 19 渲染无点，问题段〔待定〕）
- 三维视窗·激光点：达成｜loadLaserPoints 专用几何原地更新不清场；NodeMask 显隐控制（隐藏子树不参与圈选）
- 三维视窗·网格：部分达成｜有什么：loadMesh STL/OBJ 三角展开可显（06 fileio 入口）；缺：后处理网格经 STL 落盘＋人工导入，MeshData→渲染内存直连未建
- 实时渲染 33ms 约 30fps：达成｜单 Qt UI 线程 QTimer 33ms 驱动 paintGL——261211 起 Qt::PreciseTimer（缺省粗精度档被系统量化到 46.88ms≈21fps；沙盒假数据实测 21.4→30.2fps，产线未实测）＋空闲跳帧（交互 3s/数据 1s/位姿 2s 窗全过则每 3 拍画一帧≈10fps，noteRenderActivity 记账）；跨线程数据值拷贝＋queued signal 切 UI 线程（增量渲染链真机复测挂账，问题段〔待定〕）
- PLY 流式 5 万点/批：达成｜loadTestDataFromPLY 二进制流式 5 万点/批＋streamProgress 信号
- 自动取景填充约 92%：达成｜fitCloudOptimal PCA 取景（填充约 92%）；Trackball 禁惯性；261211 起全部取景走目标制平滑相机（setCameraTargetSmooth 写目标、stepSmoothCamera 在 paintGL 帧级插值——位姿跟随/取景/导入云与网格同一入口，瞬时跳转退役）
- 扫描跟随 1s 节流拖拽不抢视角：达成｜maybeAutoFrame/setAutoViewFit 生长感知＋1s 节流＋用户拖拽期不抢视角（默认开）
- 套索圈选删除＋软删撤销：部分达成｜有什么：套索/多段线两工具（Catmull-Rom 平滑）＋collectLassoHits＋applyLassoDelete 软删记账＋undoDelete 整批恢复；缺：手感未验收（问题段〔待定〕）、真删靠 MainWindow 路由（05 接线前过渡）；261206 起圈选同时把圈内未上屏的全量点通知 app 补删；261211 起命中判定改 LassoMask 栅格掩码查表（Scanner::render::buildLassoMask，逐点射线法→查表；单测 test_lasso_mask）、画圈增量重采样＋合帧刷新、缩放比按 devicePixelRatioF 小数取、closeLasso 防重入（processEvents 退役）、高亮/删除原地写颜色不再整幅拷贝
- 默认预算 8M 点＋连续 5 帧 >50ms 阶梯降级：达成｜摄入防御四道闸＋默认预算 8M 点；RenderStats 帧探针连续 5 帧 >50ms 降级（8M/4M/1M/256K）；261211 起降级即时作用于已上屏几何（applyLaserDisplayThinning 对激光块/快照层 DrawArrays count 折半），连续 150 帧轻负载逐级自愈
- 纯显示不反向控制任何流程：达成｜数据入口五路只进不出；setFaultSink 仅出事件码 0x0301–0x0312（app 桥 EventBus）——无流程控制调用
- 激光点云分块几何 261103：达成｜OSGWidget 激光几何按块分块（LaserChunk 结构；261211 起块容量 16384 点），追加只标脏当前块——追加重传 192MB→6.3MB/次（30Hz 配置的总线压力从 5.8GB/s 降至 ~190MB/s）；软删/撤销/套索语义全保持（laserPointIdx 全局快照根治索引漂移，顺带关死 261017 存量 ÷4 下标 bug）；对外 API 零变化；261211 起角属性建块时按整块容量填满并标 STATIC（追加/重灌不再重传，每顶点 30→22B）、重灌坐标/法线先比对后写（未变不 dirty 不重传——周期纠正推送与收尾替换只重传变化的块）、片元着色器对透明点 discard、setLaserPointWorldSize 值不变早退

## 3. 问题与方法

- 〔规划中·261213 人工定标；第一期 A 索引直连与圈选提速已落地 `78f03c4`、`7ec33bd`〕问题：**面向 5000 万点云（约 8000 万~1 亿三角面）的 3D 实时渲染与编辑架构升级**。第一期已落地：`LiveMeshDrawable` 改索引绘制 `glDrawElements`（VBO+EBO，省 6~9 倍显存）与 `hideLiveMeshTrisInLasso` 按顶点并行投影＋位图去重＋原地写 EBO；二期仍待：空间分块增量 VBO/IBO（每帧仅更新脏块）与分块 LOD／视锥裁剪｜方法：待第一期真机满载压测后按 `docs/plans/2026-12-13-5000万点云架构演进-design.md` 推进二期｜提出 261213｜解决 —
- 〔待定〕问题：标志点三维窗不显示（树计数 19 渲染无点）｜方法：待真机重扫取证（插桩 46b63e5 已就位；原全局挂账迁入）｜提出 261102｜解决 —
- 〔待定〕问题：增量渲染链＋相机预览未真机复测｜方法：真机复测增量渲染与预览｜提出 261102｜解决 —
- 〔待定〕问题：套索平滑手感未验收｜方法：人工验收收尾（原全局挂账迁入）｜提出 261102｜解决 —
- 〔待定〕问题：两批沙盒回迁（`1eb6703`、`633c34a`）未做上屏目视；第二批「重灌先比对后写」为产线侧新写逻辑、沙盒无对应验证｜方法：人工冒烟——扫描中点云显示与视角跟随、空闲帧率、圈选→删除→撤销、约每 30 秒纠正推送后点云完整、收尾替换后终版云正确｜提出 261211｜解决 —
- 〔待定〕问题：沙盒 `sandbox/ui_render_bench` 渲染器拷贝件落后产线（缺 261205 法线/头灯着色与回迁后形态）；三项未回迁（顶点着色器视空间偏移改写／收尾替换容器复用／界面壳近远档方案）｜方法：产线→沙盒反向同步后再继续沙盒工作；三项去留与采用哪一档由人定｜提出 261211｜解决 —

## 4. 日志

- 261213｜5000 万第一期 A 索引直连绘制、首次圈删护栏、圈选 18× 提速与视角跟随双修（已提交推送 `78f03c4`、`7ec33bd`）：
  - **① 直连三角面改索引绘制 `glDrawElements` ＋ 首次圈删防迟到帧盖回**（`OSGWidget.h/.cpp`，`78f03c4`）：**问题描述**——原 `glDrawArrays` 顶点汤占 6~9× 显存；暂停后第一次圈选删除常被后台迟到的一帧直连推送盖回无效果；**原因分析**——未用 EBO 索引复用共享顶点；`updateLiveMeshDirect` 收到迟到帧无条件调 `clearLiveEditState()` 清掉刚建立的编辑态；**解决方案**——`LiveMeshDrawable` 改 VBO+EBO `glDrawElements` 直连与 `readbackMesh` 索引回读；`updateLiveMeshDirect` 首行加 `if (!m_liveTriUndo.empty()) return;` 护栏（续采定案后 `forgetDeleteHistory` 清撤销栈恢复直连）；**测试结果**——构建通过，真机 0.1 mm 索引直连与首次圈选删除均验收通过。
  - **② 实时三角面圈选 18× 提速**（`OSGWidget.cpp`，`7ec33bd`）：**问题描述**——上千万三角面圈选单次耗时 3.2~4.23 s；**原因分析**——`hideLiveMeshTrisInLasso` 单线程按三角面遍历、每面投影 4 次（同一顶点被 ~6 面共享＝多算 ~18 倍），且用 `std::unordered_set<uint64_t>` 对百万隐藏顶点做百万次堆分配，`rebuildLiveEditIndices` 额外分配临时 `vis` 二次拷贝；**解决方案**——先对去重顶点 `nv` 8 线程并行投影查 `LassoMask` 一次入 `vtxIn[nv]`，再扫三角面做 3 次字节查表并用 `vtxHidden[nv]` 位图收集隐藏顶点；`rebuildLiveEditIndices` 直接原地写入 `DrawElementsUInt`；**测试结果**——`test_render_sanity` 18/18 通过，真机隐藏 153 万三角面耗时 4.23 s→**0.23 s**（18× 提速）。
  - **③ 位姿跟随补滚转角插值 ＋ 进入全局优化不转视角**（`OSGWidget.cpp`，`78f03c4`、`7ec33bd`）：**问题描述**——接通左相机位姿跟随后移动期滚转角滞后直至停手才翻转，且点停止进全局优化时点云突然转回初始全局视角；**原因分析**——`stepSmoothCamera` 仅做 `makeRotate(fwdCur, fwdTgt)` 漏了绕光轴滚转；扫描全程位姿跟随压住 `maybeAutoFrame` 使 `m_lastFitRadius=-1.0`，停采 2 s 后尾推送标志点触发 `maybeAutoFrame` 误以为从未取景而调用 `setLeftCameraView`；**解决方案**——`stepSmoothCamera` 改 `qSwing * qTwist` 完整 SO(3) 最短弧 slerp 并加 `rollErr < 0.3°` 收敛门，`applyScannerPoseView` 注视距对齐 300 mm 并打首帧接通日志，`clearScene` 复位 `m_lastPoseViewTime`；`maybeAutoFrame` 改为本会话只要已接通位姿跟随（`m_lastPoseViewTime` 非零）即不再抢视角；**测试结果**——`test_scene_feed_pose` 2/2 通过（含 180° 纯滚转与复合旋转精度），真机视角跟随与进入全局优化稳定不转均验收通过。

- 261213｜纯三角面圈选删除顶点同步入账（已提交 `505e363`）：**问题描述**——纯三角面编辑模式圈选隐藏实时三角面后，关闭会话做全局优化时，被删区域边缘与浮片重新蹦出；**原因分析**——`hideLiveMeshTrisInLasso` 只要三角形质心或任一顶点在圈内即隐藏，而点云删除账仅登记严格在圈内的仓库点，被藏三角面的外缘顶点未入删除账；**解决方案**——`OSGWidget` 新增 `LassoMeshPosSink` / `setLassoMeshPosSink`，`hideLiveMeshTrisInLasso` 按 0.25 mm 格键去重收集被隐藏三角面的全部顶点，随同一 `actionId` 推送 app 并入删除账（Ctrl+Z 同批作废恢复）；**测试结果**——构建通过，配套 `test_lasso_region_delete` 5/5 绿，真机删完余 310.15 万→全局优化后 310.18 万不再蹦出残片。
- 261211｜渲染流畅性优化自沙盒 `sandbox/ui_render_bench` 回迁两批（人工「先把不需要人工干预的合并」「带」「继续合并后续」；已提交推送 `1eb6703`、`633c34a`）：**对账**——产线基线 `ff084d8` 三方函数级差账（`.cpp` 产线改 18 函数／沙盒改 48／两边都改 14；试验合并 10 个冲突块全落在 kSquarePointVs、applySquarePointState、laserNewChunk/laserAppendRange/laserRebuildChunks＝产线 261205 法线/头灯着色 vs 沙盒重写；祖先校验逐字一致）。**第一批（`1eb6703`，41 函数有变化＋新文件 `LassoMask.h` 与单测）**——定时器 Qt::PreciseTimer＋空闲跳帧／目标制平滑相机（位姿跟随、取景、导入云网格全改走）／套索栅格掩码查表＋增量重采样合帧刷新＋缩放比按小数＋closeLasso 防重入／删除高亮原地写＋clearScene 账本清全／降级对已上屏几何抽稀＋150 帧自愈／激光块 65536→16384；偏离沙盒原文：paintGL 摘除 uPixPerMm 同步段（产线相机回调已在做）与 [dbg-cam]/[dbg-laser]/[dbg-timer] 诊断打印。**第二批（`633c34a`）**——片元 discard 透明点／点尺寸早退／角属性建块静态填满（重传 30→22B/顶点）／**重灌先比对后写**（产线侧新逻辑：沙盒的「每泵喂一块」轮换依赖推送侧，产线推送只带增量搬不过来；坐标按位、法线按值比对，未变不 dirty；colors 照旧重置——待物理化删除的隐藏态靠重灌重建）｜验证：两批各一轮 Release 全量构建绿、全量 ctest 132/132；上屏目视待人工（问题段〔待定〕）｜**只报告**：沙盒回迁补丁 `docs/回迁diff-261119/*.patch` `git apply --check` 报 corrupt（缺行＋中文乱码，且早于沙盒末次修改）——本次按函数级装配未用它｜人工触发·AI 实施｜规范 §2.3
- 261206｜圈选按区域补删未上屏点（人工报「删除的点又回来」→ 归因显示减负 → 人工选 A →「可以，开始」；未提交）：**背景**——扫描中三维视图推送超过 `display_push.displayMaxPoints`（150 万）即隔一显示一（真机趟 3：融合云 161.7 万点只显示一半），圈选删除只能命中上了屏的点；关闭会话后视图从仓库重载（上限 200 万）把隐藏点全部显示出来。**做法**——`RenderSanity.h` 新增纯函数 `lassoSelectProjected`（`LassoProjection`：mvp／viewGL／视口；`LassoScreenPoint`：屏幕像素＋深度 −viewZ）：任意一批世界点按 `collectLassoHits` 同一投影／多边形口径判圈内（w<0 翻转、包围盒预筛、射线法；相机背后的点沿用既有翻转投影口径）。`OSGWidget` 新增 `setLassoFullCloudProvider`（圈选确认时取仓库全量点）／`setLassoRegionSink`（通知动作号＋圈内全量点下标）／`aliveDeleteActions`（撤销账本里仍在的动作号）；`deletePointsInPolyline` 把圈内全量点作为「区域命中」（geom＝nullptr）并入 hits，「只删表面一层」时与显示点一起做深度过滤（隐藏点被表面挡住的不删），`applyLassoDelete` 跳过区域命中（显示级删除不变），过滤后仍在内的下标经 sink 通知 app 真删；圈内只有隐藏点（显示点零命中）时补一条无几何的占位撤销条目，`undoDelete` 对占位条目跳过颜色恢复——否则 app 按账本收敛批次时会把这批当场作废（＝没删）。日志 `[deletePointsInPolyline] … 圈内全量点 N 个（含显示减负未上屏的）→深度过滤后补删 M 个`。视图只做几何判定与通知，仓库真删在 app（见 app 说明同日条）｜验证：TDD——`test_render_sanity` 新增 4 用例（方框／凹多边形／透视除法与相机背后／退化输入；实现前红、实现后 13/13）＋变异验证（多边形判定取反→3 条变红，还原转绿）；03 编入 exe，视图侧接线无自动化测试；全量 ctest 124/124（787s，占位条目修正前）；修正后构建绿（exe 12:58）；真机待人工（趟 3 同场景：圈选删除后关闭会话，被删区域不再冒出隐藏点）｜**失误记录**：上午加 `[删除区域]` 诊断时把 `applyLassoDelete` 的「命中按几何归并」写成了两遍（每个命中顶点在待删账本／撤销历史里记两次、日志「标志点顶点命中」翻倍；激光位置与下标有按点去重挡着、账本只按值清除，未造成误删）——下午通读新代码时发现并去掉｜人工触发·AI 实施｜规范 §2.3
- 261206｜圈选删除区域留痕（人工报「扫描中出现很多匹配不对的噪点」后的归因准备；未提交）：`applyLassoDelete` 每次圈选记一条 WARN `[删除区域]`——激光点数／包围盒／质心／标志点顶点命中数。人工删噪点即留下「哪些位置是噪点」的区域标注，供离线按帧归因（今天上午趟 1 删了 43% 的点却无从知道删的是哪里）；只记日志，不改删除行为｜验证：构建绿；真机待人工｜人工触发·AI 实施｜规范 §2.3
- 261206｜`clearScene` 作废待删下标账本＋圈选删除位置集去重（真机两趟实证；源码已改、构建通过，待真机日志核对；未提交）：①**账本跨会话残留**（原有）——`clearScene` 清撤销历史 `m_deleteHistory` 但不清 `m_pendingCloudDel`（`laserRebuildChunks` 尾段按下标把重推点的 4 顶点置 alpha=0 的账本）：趟 1 圈选删除后走 ⑤重置，343 万条（去重约 46 万个点）旧下标带进趟 2，每次重灌都按编号把趟 2 的同号点隐藏，直到关闭会话才被 `forgetDeleteHistory` 清掉；现 `clearScene` 一并清空（日志增「作废待物理化下标 N 个」）。标志点账本 `m_pendingMarkerDel` 未动（标志点真删设计已定待做；重置路径同样不清，只报告）。②**位置集 4 倍重复**——方块点每点 4 顶点同坐标，多角命中同一点时 `laserPosBatch`／`laserIdxBatch` 记 4 次（真机日志「已删位置 197604 个」而仓库真删 49526 点）；现随 `uniq` 每点只记一次（删除与仓库真删一直正确，日志数字与同步开销归正）。两处无单测（03 编入 exe）；真机核对＝「已删位置」应等于各次真删之和｜人工触发·AI 实施｜规范 §2.3
- 261205｜`OSGWidget::forgetDeleteHistory()`（人工裁定：关闭会话＝激光删除定案）：清空激光删除撤销历史 `m_deleteHistory` 与待物理化下标账本 `m_pendingCloudDel`（软删计数归零；标志点账本不动）——被删点已在 06 仓库真删（app 同步），会话结束后 3D 由仓库快照重载；旧下标若带进新会话会按「全局点下标」误隐藏新会话的点。app 在关闭会话的 materializeEdits 里调用｜验证：纯清账方法无单测；构建绿；真机待人工｜人工触发·AI 实施｜规范 §2.3
- 261205｜激光点头灯着色（视线法线——人工定义法线＝激光点与左相机光心连线）：方块点顶点着色器加 `aNrm`（通用属性 9）与 `uShadeMode`/`uShadeAmb`，眼空间 `shade=amb+(1−amb)·|n·v|`（零长法线=未知不着色；仓库快照/导入云不挂 uShadeMode＝不着色——OSG 对当前几何未用的顶点属性惰性禁用，`Geometry.cpp` lazyDisablingOfVertexAttributes，拿常量 (0,0,0)）；`LaserChunk` 加 `normals`（`Vec3sArray` 归一化短整型 24B/点；`VertexArrayState` 按 `array->getNormalize()` 传 glVertexAttribPointer）；`loadLaserPoints`/`appendLaserPoints` 加可空 normals 参数（重灌/追加同写，缺省 nullptr＝原行为）。开关：env `JMW_LASER_SHADE=0` 或运行目录空文件 `config/laser_shade_off.flag`｜验证：独立离屏工具（`%TEMP%\opencode\osg_shade_test`，同源着色器＋同绑定方式，pbuffer 读像素）NVIDIA GL4.6 PASS——朝相机点原色、垂直点 shade 0.457 与公式逐值一致、未知法线不着色、关闭模式全原色、glError=0；构建绿；真机目视待人工｜人工触发·AI 实施｜规范 §2.3
- 261103｜激光点云分块几何落地（64K 点/块，追加只重传当前块；两轮审查＋dirtyBound 收尾）——显示刷新结构性瓶颈根治，30Hz 定档达成｜人工触发｜规范 §2.3

- 261102｜现状改目标达成对照制（对象级细节精简，证据留真名）｜规范 §2.3
- 261102｜转四段新制：目标待人定稿；问题段自下一步+全局挂账迁入（均〔待定〕）｜规范 §2.3
- 261102｜现状段按存量文档颗粒度扩充（源：docs/存量档案/模块功能/03＋代码实测校准）｜—｜—
- 261102｜目标段升级：颗粒行＋量化锚（规范 §2.3 新规）｜人工触发·AI 代笔｜规范 §2.3
- 261102｜首次建立本说明（人工触发·AI 代笔，事实经代码实读核实）｜基线＝「现状」段｜—
