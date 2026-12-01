> ⚠️ 本目录进度只写在这份文档：更新「现状/日志」须同批派生《开发进度.md》（头部滚动＋问题池），地图按结构变化定点刷——缺一即未完成；目标段与问题取舍由人定，AI 不自行发起更新（规范 §2.3）。

# intrinsic_calib · 棋盘格内参标定

## 1. 目标

- 棋盘格内参标定（单目/双目，OpenCV calibrateCameraRO），带物方点温度修正（α=5.0e-6/°C 玻璃/陶瓷板）与逐帧误差统计
- 默认棋盘 11×8 内角点、方格 15.0mm、图幅 2048×1536；FileStorage(YAML)/JSON 双持久化；供 07 CameraChain 与 01 消费
- 注意：此 α 与温度补偿模块铝合金 23.6e-6/°C 不是一回事，混用会算错物方点

〔待人定稿〕——人确认前为 AI 代拟

## 2. 现状

- 棋盘格内参标定＋物方点温度修正＋逐帧误差统计：达成｜主类 `IntrinsicCalibCPU` 左右各跑 OpenCV calibrateCameraRO，物方点方格边长×(1+α×ΔT)、α=5.0e-6/°C（板温默认 21°C），输出逐帧重投影误差＋有效帧数＋左右汇总均值/标准差；在用 07 CameraChain.cpp、01 calib_workflow.cpp（已知缺陷：reproj_error_threshold=0.012px 只打日志不拦）
- 默认参数与双持久化：达成｜默认棋盘 11×8 内角点/方格 15.0mm/图幅 2048×1536；FileStorage(YAML) 与 JSON 双轨 Save/Load（双目/单目两版）
- 客户端标定接口（261129）：达成｜`Execute` 两重载——三参（逐帧像点＋逐帧物点，各帧点数可不同）与五参（带内参初值 cameraMatrix0/distCoeffs0：物点非平面——板点三维修正后——时 OpenCV 要求 CALIB_USE_INTRINSIC_GUESS，上一轮内参作起点仍全量优化）；严格帧序校验（帧数/逐帧点数/≥4 点/非有限点，任一不符整体失败）；用例 7 条（tests/test_intrinsic_calib_cpu.cpp `IntrinsicCalibCpuClientTest.*`：新标准板非规则物点各帧子集可解＋五类拒绝＋非平面须初值）；在用 09 `calibration/client_compute/camera/camera_chain.cpp`（Execute 调用）＋`intrinsic_solver.cpp`

## 3. 问题与方法

- 〔待定〕问题：无挂账（如有人工裁定项随时补）｜提出 261102｜解决 —

## 4. 日志

- 261129｜客户端标定接口：`Execute` 增带内参初值重载（非平面物点）＋逐帧物点严格校验；公共头改动＝契约指纹变（依赖方成套重编）｜验证：新增 7 用例（IntrinsicCalibCpuClientTest）＋构建绿；在用 09 client_compute 相机链（intrinsic_solver）｜人工触发·AI 实施｜规范 §2.3
- 261102｜现状改目标达成对照制｜规范 §2.3
- 261102｜转四段新制：目标待人定稿；问题段自下一步迁入（均〔待定〕）｜规范 §2.3
- 261102｜现状段按存量参考卡颗粒度扩充（源：docs/存量档案/算子说明文档＋代码实测校准）｜—｜—
- 261102｜目标段升级：颗粒行＋量化锚（规范 §2.3 新规）｜人工触发·AI 代笔｜规范 §2.3
- 261102｜首次建立本说明（人工触发·AI 代笔，事实经代码实读核实）｜基线＝「现状」段｜—
