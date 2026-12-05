> ⚠️ 本目录进度只写在这份文档：更新「现状/日志」须同批派生《开发进度.md》（头部滚动＋问题池），地图按结构变化定点刷——缺一即未完成；目标段与问题取舍由人定，AI 不自行发起更新（规范 §2.3）。

# 03_Rendering · 渲染显示

## 1. 目标

- 三维视窗：点云/标志点/激光点/网格实时显示（渲染定时器 33ms 约 30fps、PLY 流式 5 万点/批、标志点圆盘半径 2.5mm）；自动取景填充约 92%、扫描跟随 1s 节流拖拽不抢视角；套索圈选删除＋软删撤销；默认预算 8M 点、连续 5 帧 >50ms 阶梯降级（8M/4M/1M/256K）
- 注意点：纯显示，不反向控制任何流程
〔待人定稿〕——人确认前为 AI 代拟

## 2. 现状

- 三维视窗·点云显示：达成｜`OSGWidget.h/.cpp`（QOpenGLWidget 子类，.cpp 实测 2693 行）整机唯一 3D 画布；loadPointCloud 单色/逐顶点色＋loadPointCloudWithNormals（VBO＋DYNAMIC）
- 三维视窗·标志点圆盘（半径 2.5mm）：部分达成｜有什么：loadMarkerPoints 按重建法线做世界系固定朝向圆盘（半径 2.5mm）＋法线缺失回退朝上；缺：真机标志点不显示（树计数 19 渲染无点，问题段〔待定〕）
- 三维视窗·激光点：达成｜loadLaserPoints 专用几何原地更新不清场；NodeMask 显隐控制（隐藏子树不参与圈选）
- 三维视窗·网格：部分达成｜有什么：loadMesh STL/OBJ 三角展开可显（06 fileio 入口）；缺：后处理网格经 STL 落盘＋人工导入，MeshData→渲染内存直连未建
- 实时渲染 33ms 约 30fps：达成｜单 Qt UI 线程 QTimer 33ms 驱动 paintGL；跨线程数据值拷贝＋queued signal 切 UI 线程（增量渲染链真机复测挂账，问题段〔待定〕）
- PLY 流式 5 万点/批：达成｜loadTestDataFromPLY 二进制流式 5 万点/批＋streamProgress 信号
- 自动取景填充约 92%：达成｜fitCloudOptimal PCA 取景（填充约 92%）；Trackball 禁惯性
- 扫描跟随 1s 节流拖拽不抢视角：达成｜maybeAutoFrame/setAutoViewFit 生长感知＋1s 节流＋用户拖拽期不抢视角（默认开）
- 套索圈选删除＋软删撤销：部分达成｜有什么：套索/多段线两工具（Catmull-Rom 平滑）＋collectLassoHits＋applyLassoDelete 软删记账＋undoDelete 整批恢复；缺：手感未验收（问题段〔待定〕）、真删靠 MainWindow 路由（05 接线前过渡）
- 默认预算 8M 点＋连续 5 帧 >50ms 阶梯降级：达成｜摄入防御四道闸＋默认预算 8M 点；RenderStats 帧探针连续 5 帧 >50ms 降级（8M/4M/1M/256K）
- 纯显示不反向控制任何流程：达成｜数据入口五路只进不出；setFaultSink 仅出事件码 0x0301–0x0312（app 桥 EventBus）——无流程控制调用
- 激光点云分块几何 261103：达成｜OSGWidget 激光几何按 64K 点/块分块（LaserChunk 结构），追加只标脏当前块——追加重传 192MB→6.3MB/次（30Hz 配置的总线压力从 5.8GB/s 降至 ~190MB/s）；软删/撤销/套索语义全保持（laserPointIdx 全局快照根治索引漂移，顺带关死 261017 存量 ÷4 下标 bug）；对外 API 零变化

## 3. 问题与方法

- 〔待定〕问题：标志点三维窗不显示（树计数 19 渲染无点）｜方法：待真机重扫取证（插桩 46b63e5 已就位；原全局挂账迁入）｜提出 261102｜解决 —
- 〔待定〕问题：增量渲染链＋相机预览未真机复测｜方法：真机复测增量渲染与预览｜提出 261102｜解决 —
- 〔待定〕问题：套索平滑手感未验收｜方法：人工验收收尾（原全局挂账迁入）｜提出 261102｜解决 —

## 4. 日志

- 261205｜`OSGWidget::forgetDeleteHistory()`（人工裁定：关闭会话＝激光删除定案）：清空激光删除撤销历史 `m_deleteHistory` 与待物理化下标账本 `m_pendingCloudDel`（软删计数归零；标志点账本不动）——被删点已在 06 仓库真删（app 同步），会话结束后 3D 由仓库快照重载；旧下标若带进新会话会按「全局点下标」误隐藏新会话的点。app 在关闭会话的 materializeEdits 里调用｜验证：纯清账方法无单测；构建绿；真机待人工｜人工触发·AI 实施｜规范 §2.3
- 261205｜激光点头灯着色（视线法线——人工定义法线＝激光点与左相机光心连线）：方块点顶点着色器加 `aNrm`（通用属性 9）与 `uShadeMode`/`uShadeAmb`，眼空间 `shade=amb+(1−amb)·|n·v|`（零长法线=未知不着色；仓库快照/导入云不挂 uShadeMode＝不着色——OSG 对当前几何未用的顶点属性惰性禁用，`Geometry.cpp` lazyDisablingOfVertexAttributes，拿常量 (0,0,0)）；`LaserChunk` 加 `normals`（`Vec3sArray` 归一化短整型 24B/点；`VertexArrayState` 按 `array->getNormalize()` 传 glVertexAttribPointer）；`loadLaserPoints`/`appendLaserPoints` 加可空 normals 参数（重灌/追加同写，缺省 nullptr＝原行为）。开关：env `JMW_LASER_SHADE=0` 或运行目录空文件 `config/laser_shade_off.flag`｜验证：独立离屏工具（`%TEMP%\opencode\osg_shade_test`，同源着色器＋同绑定方式，pbuffer 读像素）NVIDIA GL4.6 PASS——朝相机点原色、垂直点 shade 0.457 与公式逐值一致、未知法线不着色、关闭模式全原色、glError=0；构建绿；真机目视待人工｜人工触发·AI 实施｜规范 §2.3
- 261103｜激光点云分块几何落地（64K 点/块，追加只重传当前块；两轮审查＋dirtyBound 收尾）——显示刷新结构性瓶颈根治，30Hz 定档达成｜人工触发｜规范 §2.3

- 261102｜现状改目标达成对照制（对象级细节精简，证据留真名）｜规范 §2.3
- 261102｜转四段新制：目标待人定稿；问题段自下一步+全局挂账迁入（均〔待定〕）｜规范 §2.3
- 261102｜现状段按存量文档颗粒度扩充（源：docs/存量档案/模块功能/03＋代码实测校准）｜—｜—
- 261102｜目标段升级：颗粒行＋量化锚（规范 §2.3 新规）｜人工触发·AI 代笔｜规范 §2.3
- 261102｜首次建立本说明（人工触发·AI 代笔，事实经代码实读核实）｜基线＝「现状」段｜—
