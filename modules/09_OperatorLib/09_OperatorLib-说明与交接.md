> ⚠️ 本目录进度只写在这份文档：更新「现状/日志」须同批派生《开发进度.md》（头部滚动＋问题池），地图按结构变化定点刷——缺一即未完成；目标段与问题取舍由人定，AI 不自行发起更新（规范 §2.3）。

# 09_OperatorLib · 算子库

## 1. 目标

- 全部算法算子：标志点链/激光链/预处理/融合/全局优化；OperatorLib.dll＋契约指纹热更；退役算子进 retired/
- 量化锚｜55 个算子目录（在用 46＋闲置/退役候选 9）；每目录自带 tests；指纹不符即拒绝加载
- 注意点｜算子统一三元组契约（Params/Result/Operator＋pImpl＋Stream&）；global_optim 不入三元组为独立组件

〔待人定稿〕——人确认前为 AI 代拟

## 2. 现状

- 标志点链：达成｜`core/marker/` 14 算子（image_split→zernike_edge→…→point_reconstruct＋配准 optical_flow_fuse/frame_fuse＋marker_cloud_fuse_cpu）
- 激光链：达成｜`core/laser/` CUDA Stream& 流亲和（steger→undistort_cuda→epipolar_interp→laser_reconstruct）＋`calibration/laser_calib/` 8 件（PJC 主链）＋扫描匹配 laser_match_scan_v3_split 主用
- 预处理：达成｜`core/vision/` 三工序 mask_extract/frame_filter/ccl（CUDA）＋`scanning/preprocess/` mask_separation
- 融合：达成｜`scanning/fusion/` 双轨——laser_cloud_fuse(_cuda) 体素哈希＋laser_cloud_normal(_cuda) 法线（07-E 消费）
- 全局优化：达成｜`scanning/global_optim/` global_ba_cpu＋ba_residuals＋pose_graph_residuals（Ceres GBA＋软先验＋Tukey＋卡方门控）
- OperatorLib.dll＋契约指纹热更：达成｜`api/jmw_op_contract.h`＋`jmw_op_contract_hash.h`（公共头闭包＋工具链串 SHA-256）
- 指纹不符即拒绝加载：达成｜指纹机制在库；「启动校验不一致直接拒绝」为本目录 AGENTS 口径〔待核：现状段无运行时证据〕
- 退役算子进 retired/：未达成｜`retired/` 尚不存在（首次退役算子时建）；闲置/退役候选 9 个去留未裁定（见问题段）
- 55 个算子目录（在用 46＋闲置/退役候选 9）：达成｜每算子目录带 tests/＋两件套；53×两件套铺设见日志 261102〔261115 +2：v4/v5 自沙盒回迁；待核：计数源自日志/问题段，现状段未点名〕
- 每目录自带 tests：部分达成｜绝大多数目录带 tests/＋两件套；epipolar_pair_cpu 明言无测试
- 三元组契约（Params/Result/Operator＋pImpl＋Stream&）：达成｜目录根 README.md＝契约速览（算子规范 v1.9）；Params validate/toJson/fromJson＋Operator 四口＋pImpl 禁拷贝＋QualityFlag 随 Result 不抛业务异常
- global_optim 不入三元组为独立组件：达成｜global_ba_cpu 为准三元组（无 Warmup）；gba_dataset_runner 独立 exe 不入库（BUILD_GLOBAL_OPTIM 门控）

- calibration/client 客户端标定算法（非算子目录，261123 落地；261128 沙盒同步）：达成｜board_numbering（四锚泛化：格位锚＋网格外锚、双间距、缺孔）＋board_config（client_board.json 装载器，逐字段校验）＋station_gate（PnP IPPE 双解时间锚点消歧、单判据 ±8°/±15mm、视界检查、JSON 站位表）＋client_calib_adapter（配置装载＋门控确认＋配置快照 config()）＋**client_capture_session**（采集编排核心：门控→3/5 滑窗截获→帧组零拷贝移交后台落盘＋manifest；帧形状 ClientCaptureFrame 由 app 转填）——与沙盒算法逐字一致，仅 include/命名空间适配

## 3. 问题与方法

- 〔待定〕问题：GBA 真机降级根因未查（迭代=0 初值兜底，疑观测帧/先验点条件不满足）｜方法：真机排查根因｜提出 261102｜解决 —
- 〔待定〕问题：v3 参数无产线出口（urBiasModel 等无源，现走算子默认参）｜方法：接通产线参数源并对拍评估精度｜提出 261102｜解决 —
- 〔已解决〕问题：A 模式 `mask_separation` 无激光工况未实测｜方法：真机实测（见 `docs/流水线/客户端扫描流水线.md` §3.4）——261102 在线调参已实测：laserKillSize=9/minArea=200/maxLongAxis=40 对齐在线口径｜提出 261102｜解决 261102
- 〔待定〕问题：闲置算子 9 个去留未裁定｜方法：endpoint/pose_optimize/virtual_camera/epipolar_intersect/edge_match/point_reconstruct/normal_cuda/epipolar_pair/laser_match_scan v1 逐个裁定｜提出 261102｜解决 —

## 4. 日志

- 261128｜客户端标定会话接入「校准设备」按钮（沙盒验证链同步主仓）（09 侧）：calibration/client 七文件同步沙盒真机验证版（新标准板/PnP 消歧/单判据容差），client_calib_types.h 换新 BoardSpec（双间距/bigDotMm/anchorsMm）＋GateReading 引导字段；公共头变更→契约指纹变（依赖方须成套重编）｜验证：全量构建绿（14:49 OperatorLib/DeviceManager/PipelineManager/LeadScannerK2 全部重链接，产物含新符号）＋09 `test_integration` 通过（旧板合成帧；**新增**新标准板段：`client_board.json` 装载→6×7＠35/45、4 锚、3 缺孔→合成帧编号成功）；全量 ctest 未跑（build 目录与摄影测量工作流共用——合入前建议人工跑一次全量回归）；真机未验（AI 纪律）｜人工指令·AI 实施｜规范 §2.3
- 261128｜GateReading 检测点回传（09 侧；主仓 UI 实时画面/棋盘用）：dotCenters/dotAnchorIdx（ae72241）之后增 dotCol/dotRow 网格位（与 dotCenters 同序，网格外锚＝-1）——沙盒 station_gate.h/.cpp 源头改、sync_09_client.py 同步（station_gate.cpp 逐字一致；类型在 client_calib_types.h 手工同步）；公共头变更→契约指纹变（15:47 全量重编）｜验证：全量构建绿；09 测试用例未跑（用户指令后置）｜人工指令·AI 实施｜规范 §2.3

- 261117｜fullgpu_optimize 迁出 TEST/ → 根级 sandbox/（同事窗口确认后执行）：git mv 1065 件保历史，date_in 4.94GB 随迁；随改两处路径（沙盒 CMake JMW_ROOT ../../../..→../..；本文件 SCR_SOURCE_DIR→${CMAKE_SOURCE_DIR}/sandbox/fullgpu_optimize）＋根 .gitignore 负向豁免（sandbox/*＋!sandbox/fullgpu_optimize/）——验证：v3_split 真数据用例执行非 SKIP＋沙盒新构建目录 configure 通过＋git 状态干净；TEST/ 仍存 speed_optimize（冻结），本模块沙箱条款继续适用｜人工触发·AI 代笔｜规范 §2.3
- 261117｜W1 指纹窗三笔落地（fb3c9b3/81600b9/c200303）：PJC 整体升级 fc 版（20.1→5.0s 战役全套＋JMW_PJC_ANALYTIC 回退开关，15→29 用例）＋CMTT 非对称档位（装机 10 档表再生能力恢复＋2 新用例）＋cmtt_cuda/curve_map_cuda 引入（OpenMP 启用＋vcomp140 交付补丁＋-fmad=false 红线）；新算子目录两件套已建；全量 110/111 零回归（唯一红＝steger_fast 计时门假红：隔离重跑 1.66ms<3ms 门，fc 文档同款在案）｜人工触发·AI 代笔｜规范 §2.3
- 261102｜在线调参：CCL/椭圆/增益修复＋标志点链打通；激光飞点未解（详见会话总结）｜—｜—
- 261102｜现状改目标达成对照制（对象级细节精简，证据留真名）｜规范 §2.3
- 261102｜转四段新制：目标待人定稿（含原全局决策注意点）；问题段自下一步+全局挂账迁入（均〔待定〕）｜规范 §2.3
- 261102｜现状段按存量文档颗粒度扩充（源：docs/存量档案/模块功能/09＋代码实测校准）｜—｜—
- 261102｜目标段升级：颗粒行＋量化锚（规范 §2.3 新规）｜人工触发·AI 代笔｜规范 §2.3
- 261102｜首次建立本说明（人工触发·AI 代笔，事实经代码实读核实；目录级 README 已存在，保留为契约速览）｜基线＝「现状」段｜—
- 261102｜算子目录两件套首批铺设（53 目录 × 说明＋AGENTS；调研发现 7 处闲置/退役候选与 2 处文档滞后已记入各目录说明「下一步」待人工裁定）｜见各算子目录说明｜—
