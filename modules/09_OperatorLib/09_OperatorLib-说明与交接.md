> ⚠️ 本目录进度只写在这份文档：更新「现状/日志」须同批派生《开发进度.md》（头部滚动＋问题池），地图按结构变化定点刷——缺一即未完成；目标段与问题取舍由人定，AI 不自行发起更新（规范 §2.3）。

# 09_OperatorLib · 算子库

## 1. 目标

- 全部算法算子：标志点链/激光链/预处理/融合/全局优化；OperatorLib.dll＋契约指纹热更；退役算子进 retired/
- 量化锚｜55 个算子目录（在用 46＋闲置/退役候选 9）；每目录自带 tests；指纹不符即拒绝加载；**产品最大点云处理规模目标：5000 万点**（对应约 8000 万~1 亿三角面；实时融合、LiveMesh 构网、终局重放与后处理均朝此规模架构演进，261213 人工定标）
- 注意点｜算子统一三元组契约（Params/Result/Operator＋pImpl＋Stream&）；global_optim 不入三元组为独立组件

〔待人定稿〕——人确认前为 AI 代拟

## 2. 现状

- 标志点链：达成｜`core/marker/` 14 算子（image_split→zernike_edge→…→point_reconstruct＋配准 optical_flow_fuse/frame_fuse＋marker_cloud_fuse_cpu）
- 激光链：达成｜`core/laser/` CUDA Stream& 流亲和（steger→undistort_cuda→epipolar_interp→laser_reconstruct）＋`calibration/laser_calib/` 8 件（PJC 主链）＋扫描匹配 laser_match_scan_v3_split 主用
- 预处理：达成｜`core/vision/` 三工序 mask_extract/frame_filter/ccl（CUDA）＋`scanning/preprocess/` mask_separation（261201 加自适应阈值选项，261202 起默认开；261206 加分块／两尺度阈值选项，缺省关；共享定义在 core/common/adaptive_threshold.h）
- 融合：达成｜`scanning/fusion/` 双轨——laser_cloud_fuse(_cuda) 体素哈希＋laser_cloud_normal(_cuda) 法线（07-E 消费）
- 全局优化：达成｜`scanning/global_optim/` global_ba_cpu＋ba_residuals＋pose_graph_residuals（Ceres GBA＋软先验＋Tukey＋卡方门控）
- OperatorLib.dll＋契约指纹热更：达成｜`api/jmw_op_contract.h`＋`jmw_op_contract_hash.h`（公共头闭包＋工具链串 SHA-256）
- 指纹不符即拒绝加载：达成｜指纹机制在库；「启动校验不一致直接拒绝」为本目录 AGENTS 口径〔待核：现状段无运行时证据〕
- 退役算子进 retired/：未达成｜`retired/` 尚不存在（首次退役算子时建）；闲置/退役候选 9 个去留未裁定（见问题段）
- 55 个算子目录（在用 46＋闲置/退役候选 9）：达成｜每算子目录带 tests/＋两件套；53×两件套铺设见日志 261102〔261115 +2：v4/v5 自沙盒回迁；待核：计数源自日志/问题段，现状段未点名〕
- 每目录自带 tests：部分达成｜绝大多数目录带 tests/＋两件套；epipolar_pair_cpu 明言无测试
- 三元组契约（Params/Result/Operator＋pImpl＋Stream&）：达成｜目录根 README.md＝契约速览（算子规范 v1.9）；Params validate/toJson/fromJson＋Operator 四口＋pImpl 禁拷贝＋QualityFlag 随 Result 不抛业务异常
- global_optim 不入三元组为独立组件：达成｜global_ba_cpu 为准三元组（无 Warmup）；gba_dataset_runner 独立 exe 不入库（BUILD_GLOBAL_OPTIM 门控）

- calibration/client 客户端标定算法（非算子目录，261123 落地；261128 沙盒同步）：达成｜board_numbering（四锚泛化：格位锚＋网格外锚、双间距、缺孔）＋board_config（client_board.json 装载器，逐字段校验）＋station_gate（PnP IPPE 双解时间锚点消歧、单判据 ±8°/±15mm、视界检查、JSON 站位表）＋client_calib_adapter（配置装载＋门控确认＋配置快照 config()）＋**client_capture_session**（采集编排核心：门控→3/5 滑窗截获→帧组零拷贝移交后台落盘＋manifest；帧形状 ClientCaptureFrame 由 app 转填；261202 主仓增量：站收口 wrap 帧兼做下一站首帧门控——每站到站判定提前一个灯序周期）——与沙盒算法逐字一致，仅 include/命名空间适配（261202 wrap 帧增量未同步沙盒）；主仓单测 tests/test_client_capture_session（合成板两站场景，261202 首建）
- calibration/client_compute 客户端标定计算链（非算子目录，261128 自沙盒 sandbox_client_calib 并入，261129~261130 定版）：达成｜相机链 `camera/`（camera_chain＋dot_detector＋dot_grid_mapper/grid_mapper＋eccentric/eccentricity_compensate＋intrinsic_solver）＋激光链 `laser/`（laser_bridge＝逐组 T/V/D/C：绑定→PJC 光心→发射曲线→温表；line_binding＝左右配对/先验绑定/迹线聚类 `clusterSegmentsByTrace`；laser_chain＝扫描链同款前端（ScanThreshold：阈值→圆点盘扣除→Steger σ=4；261201 阈值改自适应 CPU 孪生 `computeAdaptiveThresholdHost`，与扫描链 GPU 例程共用 common/adaptive_threshold.h、同帧 T 逐位同，α=1 无状态；`LaserChainConfig::sepAdaptive` 默认开，`--sep-adaptive 0` 为定值 L150/R80 对照臂；`CALIB_SEP_ADAPTIVE_LOG=1` 逐帧打印 T；261202 背景项加 P85 项 `max(P50+60,P85+35)`——标定帧由线峰项主导，200 帧 T 逐位不变；261206 分块分支：`sepAdaptiveParams` 的 `gridX/gridY/marginCref`（及两尺度 `peakCell` 等）随扫描链配置同源读入，`gridX·gridY>1` 或两尺度开启时前端走 `computeAdaptiveThresholdFieldHost` 逐像素阈值（与扫描链分块核同一取值函数），缺省 1×1 不进——缺省路径上改动前后 CPU 阈值函数 800 幅标定帧逐位一致）；laser_temp_table；pjc_wrapper；board_gate；distortion）＋`pipeline/calib_pipeline`（23 项门禁＋CMTT 温表生成）＋`client_calib_factory`（厂家格式全套输出）＋`client_calib_compute`（编排入口，app 调用）＋`client_calib_offline`（离线工具）＋`loader/session_loader`（会话装载/报告）；会话 capture_20261129_153431 离线实测：相机 rmsL 0.166/rmsR 0.177/极线 0.077 px（21/25 站）、激光 T 25 线 0.091／V 25 线 0.154／D 7 线 0.126／C 1 线 0.067 px（261201 自适应阈值；定值 L150/R80 对照臂 0.091/0.154/0.130/0.065，线段 857/821/205/32 vs 853/795/200/31）、门禁 23/23、四张温表各 10 档；真机未验

## 3. 问题与方法

- 〔规划中·261213 人工定标〕问题：**产品最大点云处理规模目标定为 5000 万点**（对应约 8000 万~1 亿三角面；原 3000 万目标升级）。当前瓶颈：①`live_mesh`（`LiveMeshEngine.dll`）GPU 持久化容量现为 30M 顶点／30M 三角／2M 桶（占 ~3.37 GB 显存），直连展开顶点汤（36 B/三角 × 3 槽 + VBO）在 12 GB 卡（RTX 4070 SUPER）上无法装下 8000 万~1 亿面；②实时融合 `LaserCloudFuseCuda`（50M 槽 ~2 GB）与 `LiveMesh` 各自独立持体素表，显存双份占用；③后处理（BPV／补洞／光顺）5000 万点在 12~16 GB 卡与单机内存上需分块处理｜方法：①直连渲染与构网改索引化（去重 `float3` 12 B/点＋`uint32×3` 12 B/三角，5000 万点＋8000 万面约 1.56 GB，比展开顶点汤省 6~9 倍显存）；②空间分块流式构网（Chunked LiveMesh），仅活工作区驻留显存、非活跃块驻留主机内存；③融合与构网体素减重/合一；④后处理大点云分块封装与流式落盘｜提出 261213｜解决 —
- 〔待定〕问题：GBA 真机降级根因未查（迭代=0 初值兜底，疑观测帧/先验点条件不满足）｜方法：真机排查根因｜提出 261102｜解决 —
- 〔待定〕问题：v3 参数无产线出口（urBiasModel 等无源，现走算子默认参）｜方法：接通产线参数源并对拍评估精度｜提出 261102｜解决 —
- 〔已解决〕问题：A 模式 `mask_separation` 无激光工况未实测｜方法：真机实测（见 `docs/流水线/客户端扫描流水线.md` §3.4）——261102 在线调参已实测：laserKillSize=9/minArea=200/maxLongAxis=40 对齐在线口径｜提出 261102｜解决 261102
- 〔待定〕问题：闲置算子 9 个去留未裁定｜方法：endpoint/pose_optimize/virtual_camera/epipolar_intersect/edge_match/point_reconstruct/normal_cuda/epipolar_pair/laser_match_scan v1 逐个裁定｜提出 261102｜解决 —
- 〔待定〕问题：客户端标定计算链真机验证未做（标定→确认保存→面片/精细/深孔扫描）｜方法：人工真机跑一轮，看激光点是否出全、远处是否偏少、深孔是否出点｜提出 261130｜解决 —
- 〔待定〕问题：标定链与扫描链右图阈值口径不一（标定按侧 L150/R80；扫描链 `config/fivechain_operators.json` 共用 150——《激光标定与扫描链纪律》B5 要求同参）｜方法：真机确认右图远处/暗线是否丢，再定是否改扫描链配置（生产 config 改动须人工批准）｜提出 261130｜解决 —
- 〔待定〕问题：温表观测区外全靠外推（板只采 300~420 mm，表覆盖 100~1000 mm；与厂家表同一 3D 点比，沿射线深度差中位 T 6.8 mm／V 29 mm，远离观测区更大）｜方法：采集加深度档（如 150/500 mm）｜提出 261130｜解决 —
- 〔待定〕问题：D 组首轮（config 无 D 先验）走平面 RANSAC，绑定随 GPU 浮点抖动变化——两次运行温表同键 uR 差中位 0.67 px／p95 3.4 px｜方法：首次保存后有先验即稳定（离线已验证）；如需首轮也确定，给 D 组布 initialT 起点｜提出 261130｜解决 —
- 〔待定〕问题：`calibration/client_compute` 无两件套（非算子目录，进度暂记本说明）｜方法：是否单建说明由人定｜提出 261130｜解决 —
- 〔待定〕问题：自适应阈值初值（暗线帧 k=0.45 偏保守，定值 80 点数更多但可能引弱杂线，须看 PJC 残差）——扫描链 config 开启与亮背景余量已于 261202 解决（见 mask_separation 说明 §3）｜方法：真机暗物/亮物/远距扫描比对后再定 k｜提出 261201｜解决 —
- 〔待定〕问题：中竖激光器（第 5 管）未装机，标定链与扫描链均只定义 4 管（T/V/C/D）｜方法：装机后扩链——灯序加一态、扫描链管号 4、温表命名、标定相位｜提出 261130｜解决 —
- 〔待定〕问题：客户端标定计算链每次运行结果不同（既有，261206 做阈值验证时发现）——同一套二进制、同一会话跑两遍，产物文件全部不同；去掉时间戳后日志前 533 行相同、第 535 行相机立体外参标定开始分叉（此前的标志点链路里，连通域稠密编号靠 GPU 原子加、下游椭圆拟合的 RANSAC 按点的先后顺序用固定种子抽样）；表现：离群站剔除与否会变（09005 会话第 1 站）、激光前端点数差几十个点（9530↔9480）、V 管线数 ±2、光心坐标差到毫米级（155104 会话一次 (30.90, −5.60, 7.75)、一次 (36.94, −11.47, 8.66) mm）；门禁始终 23/23｜方法：先由人定重复性要求（光心毫米级抖动、线数 ±2 是否可接受），要解决则查相机链路的确定性（连通域编号与排序、拟合对点序的依赖）｜提出 261206｜解决 —

## 4. 日志

- 261213｜实时构网与 ZG 提取五项真机故障闭环（已提交 `75a7aad`、`f4b36a1`、`505e363`、`c95bd75`）：
  - **① 预览网格千疮百孔、重扫打穿旧面**（`live_mesh_engine.cu`，`75a7aad`）：**问题描述**——实时预览三角面始终残缺成筛子、来回补扫难以连成整片；**原因分析**——原 `convertFrameToCards` 把相机视线直接当法向且新帧粗暴覆盖旧格，换视角重扫（哪怕 0 误差理想平面）导致 `w` 翻号、下游构网驱逐已成三角面（实验 B 实证：0° 完整 3200 面片经 +35° 稀疏重扫即掉 968 面/−30%）；另 `floor` 格原点偏置导致特定象限单遍即少一半面（3200→1599）；**解决方案**——在不改上游冻结件 `im/src/gpu/*` 前提下，调用层改用 `VoxelTsdfAccumulator` 2×2×2 跨帧三线性加权 TSDF 窄带＋同面夹角门（`dot>=0`）；**测试结果**——`test_live_mesh_engine` 实证：+35° 稀疏重扫 3362→3444（0 流失，zRms=0.10 mm），背面单遍 1599→3362 满面，1.5 mm 线间距覆盖率 21.9%→96.0%。
  - **② 0.1/0.2 mm 稀疏点虚高 4 倍碎面**（`live_mesh_engine.cu`，`c95bd75`）：**问题描述**——0.1/0.2 mm 扫描时面片数高达点云数的 4.0~4.6×（正常 0.4/1.0 mm 为 1.3~1.6×）；**原因分析**——2×2×2 窄带使每颗孤立点向 8 角点写入 ~0.145 权重，凭空裹出 ~4 个碎面并白耗显存；**解决方案**——导出卡片加最小累计权重门限 `kMinExportWeight=0.25f`（孤立点仍留在累计表内，邻点补齐达标即自动成面）；**测试结果**——新增 `SparseSubVoxelPointsDoNotInflate4xTriangles` 通过（900 稀疏点 0 碎面、3×3 mm 扫密精确 1800 满面），真机 0.1 mm 恢复为 583 万点 / 928 万面（1.59×）。
  - **③ 实时预览出现跨空间蜘蛛网长丝（`1.png` 红圈）＋ 12 GB 显卡换页卡死 55 秒**（`live_mesh_api.h`、`live_mesh_engine.cu`、`im_gpu_host.cu`，`505e363`/`c95bd75`）：**问题描述**——实时画面出现数百根横跨工件与桌面的细长直线且套索圈中段删不掉；扫至 ~924 万面时整张显卡骤慢 50 倍、暂停卡死 55 秒、停机拖尾 106 秒；**原因分析**——(a) `shouldPublish` 含 `!hasMore` 导致空队列时 128 Hz（7.7 ms）狂刷发布，3 槽 `dSoup_` 每 23 ms 绕圈覆盖且未与渲染线程 `copyDeviceToVbo` 互斥，拷出半新半旧撕裂三角形；(b) `retiredSoups_` 延迟到停机才释放累计囤积 ~4.4 GB 僵尸显存，叠加 30M 扩容（3.4 GB）＋五链（2.4 GB）撑破 12 GB 显存触发 WDDM 换页；**解决方案**——新增 `setDeviceMutex` 与渲染侧 `devLock` 共锁互斥写 `dSoup_`；去掉 `!hasMore` 狂刷改为 `pendingPublish`＋`wait_until(33ms)` 严格 ≤30 Hz 发布；`CollectLiveTrisKernel` 增加 `4.5×grid` 边长合法硬闸；`retiredSoups_` 记 `retireGen` 推进 16 代（≥0.5 s）自动 `cudaFree`＋3 槽轮换；GPU 持久化容量扩至 30M 顶点/30M 三角/2M 桶（带 15M/10M 阶梯保底＋`ResetStateInPlace()` 零抖动重置）；**测试结果**——`test_live_mesh_engine` 11/11 全绿（RTX 4070 SUPER 直接命中 30M/30M/2M）；真机 0.1 mm 扫至 4,427 万点 / 1,356 万面零崩溃、暂停瞬间完成，用户真机确认蜘蛛网长丝彻底消失。
  - **④ ZG 激光提取 9.4 倍提速（零精度损失）＋ 零点帧与精细扫描崩溃修复**（`laser_extract_zg_decode.cu`/`laser_extract_zg_impl.cu`/`laser_extract_zg.cpp`/`flat_center_impl.cu`，`505e363`/`c95bd75`）：**问题描述**——ZG 激光提取单目 6.68 ms / 双目 12.17 ms 锁死整机 61~88 fps；扫空零点帧时 `cv::cuda::countNonZero` 抛 `cv::Exception` 崩进程；切精细扫描时 `flat_center::finishFlat` 空指针崩进程；**原因分析**——CUDA Event 测绘实证 K1~K5（含 FP64 拟合 K5=0.11 ms）合计仅 0.25 ms，唯独 `D3 zgDecodeReconnect<<<1,1>>>` 单线程二分占 6.22 ms（95%）；零点帧调无流 `cv::cuda::countNonZero` 走 legacy 默认流撞 CUDA Graph 捕获窗抛异常；精细扫描 `finishFlat` 未判 `h_stats_` 空指针；**解决方案**——保持 K5 原版 FP64 不动，D3 改为预取 48B 线几何＋并行行桶 `rowBound[0..h]` O(1) 查表＋32 线程 Warp 协作规约；两处移除无流 `countNonZero` 改用零 GPU 开销的 `drops` 宿主判据；`finishFlat` 加 `!h_stats_` 防御；**测试结果**——`test_laser_extract_zg` 6/6 全绿（1688×1400 / 32,996 点 / 806 断线段与 CPU 宿主解码 `maxDiff=0.0` 逐位一致；单目 6.68→1.09 ms，双目叠加双流并行 12.17→1.29 ms），真机 `ext` 降到 1.13 ms，零点帧与精细扫描均不再崩溃。
- 261213｜产品最大点云处理规模定标 5000 万点（人工指令「我们的产品用户能扫描的最大点云个数是5000万个，要朝这个方向设计」「把最多要支持处理5000万点写入对应文档」）：写入本目录 §1 目标锚与 §3 架构规划，同步登记 03/07/06 与《开发进度.md》；作为 `LiveMeshEngine`（当前 30M 顶点/三角＋展开顶点汤）、体素融合与后处理后续显存/分块设计的硬指标｜人工触发·AI 登记｜规范 §2.3
- 261206｜分块局部阈值落地＋两尺度阈值实验＋分离算子四项修复（分块＝人工批准·设计 `docs/plans/2026-12-06-分块局部阈值-design.md`；其余＝实验与人工指令「把前面说的都修掉」；隔离 worktree 分支，未合并）：core/common/adaptive_threshold 加分块（块界／块心／整数双线性／余量权重／块内公式）与两尺度（小块峰值）纯函数＋CPU 孪生分块阈值场；mask_separation 三核＋设备状态＋诊断口、第④步分派修复（整算子 2.317→0.452 ms/图）、换尺寸状态重置、第①步边界回绕修复、注释清理；标定链 `ScanThreshold` 前端分块分支（缺省不进）｜验证：单测 共用层 41／算子 50／标定链配置 6；全量 ctest 119/122（逐项同基线）；缺省配置扫描链回放与改动前逐字节相同（边界修复前）；标定链缺省路径行为等价｜两项跨目录发现：标定链逐次波动已记入本说明问题段（client_compute 进度暂记本说明）；`core/marker/ellipse_fit` 的 `fitEllipse5Direct` 结果依赖调用上下文——不属本说明范围，只报告未登记（需人工触发该目录说明），见 `docs/plans/2026-12-06-分块与两尺度阈值-实验记录.md` §8｜人工触发·AI 实施｜规范 §2.3

- 261205｜调试存帧全量化（现场指令「把标定的图像都保存下来，我好做算法对照」；主仓增量未同步沙盒）：`ClientCaptureSession::feed` 的 `saveGateDebugFrames` 分支移到过渡帧甄别之前——标记相位**每一帧左右目**全量落盘（左 `gate_ok_NNNN.png`/`gate_fail_NNNN.png` 文件名沿沙盒 calib_gate_replay 口径，右加 `_R`），含零检出帧；原「FAIL 帧每 10 张存 1 张、只存左目」采样取消。开关由 app 侧 env/标志文件注入（见 app 说明），09 缺省不变｜验证：新增用例 `SavesAllGateFramesWhenEnabled`（黑帧不上报不触发但存 gate_fail、达标帧左右目同名落盘；析构排空后查文件），session 用例 3/3｜人工触发·AI 实施｜规范 §2.3
- 261202｜客户端标定流程提速 ③（人工触发，灯序不动）：ClientCaptureSession::feed 的 Guiding 态标记帧处理提为局部 lambda guideFrame，站收口 wrap 相位 0 帧推进站位后立即对新站门控——新站首个读数不再多等一个灯序周期（两帧制五态 ≈160ms），到站判定提前一周期；acceptor 已 reset，wrap 帧最多记 1 次达标（need=1 即为下一站合法 p0）。公共头仅状态机注释改（契约指纹变→全量重编）；文件头标「261202 主仓增量，未同步沙盒」｜验证：新增 calibration/client/tests/test_client_capture_session.cpp（主仓首个 session 用例：合成新标准板按已知位姿渲染两站场景，2/2；反向验证去掉门控行→2/2 红）；11-29 三会话真机帧回放（旧版 vs 新版同帧、160ms/周期）：上一站收口→下一站首读数 1 周期→0（表盘盲区 320→160ms/站），板未动的过渡（8/24、8/24、5/24）截获再提前 1 周期，wrap 帧门控 24/24 成功；全量 ctest 见《开发进度.md》｜真机未验｜人工触发·AI 实施｜规范 §2.3
- 261202｜精细组参数标定（人工指令）：产线 config 补 `flat_center_fine`（行模式实例此前从未建出——D 帧一直回落列模式，精细扫描等于失效，既有缺陷）并改 `mask_separation_fine` 自适应开；标定 D 帧 150 张实测：行模式 minRun 8 / segMerge 8 → 8.8k 点、7.4~7.7 线、96% 覆盖、与 Steger 参照 0.027 px；真机精细扫描未验（详见 flat_center／mask_separation 说明）
- 261202｜自适应阈值修订（人工批准）：背景项加 P85 项 `max(P50+60,P85+35)`＋默认开（代码默认＋生产 config 显式；D 精细组显式关）；common/adaptive_threshold.h 公式/参数/统计量（p85）同步，CPU 孪生同源；标定链参数随扫描链配置 adaptive* 键自动生效（标定帧线峰项主导，T 逐位不变）；单测 15/15＋31/31，全量重编绿｜详见 mask_separation 说明与《开发进度.md》｜真机未验
- 261201｜激光分离阈值自适应落地（人工触发·设计批准 docs/plans/2026-12-01-激光分离阈值自适应-design.md）：①core/common 新增 adaptive_threshold.h/.cpp（主机/设备共用：定点高斯/分位/公式/平滑纯函数＋CPU 孪生）＋单测 14 用例；②mask_separation 公共头加 `adaptive` 参数族＋`ReadAdaptiveThresholdDiag`，_impl.cu 两核＋第①步核模板化（默认关＝固定阈值逐位不变），单测 +9（31/31）；③标定链 laser_chain ScanThreshold 前端接 CPU 孪生（`sepAdaptive` 默认开、α=1；`--sep-adaptive 0` 对照臂；`--sep-threshold` 给定即关）；④契约指纹变→全量重编绿｜验证：GPU 与 CPU 孪生逐位同（5 尺寸×stride 1~4，含 GpuMat 直输与 07 大图捕获路径）；真机帧设备端 T 与 Python 复刻一致（石膏 L148/R154、远站 V L81/R64）；ABAB 计时 +0.017~+0.022 ms/图；离线回放四类帧 Steger 点均不劣于固定 150（远站 V 8~18 倍）；标定会话 153431 自适应 vs 定值：线数不变、残差 0.091/0.154/0.126/0.067 vs 0.091/0.154/0.130/0.065、门禁 23/23；生产 config 未动（待批）；真机未验｜规范 §2.3
- 261130｜客户端标定计算链·激光定版：①发射曲线改「沿 TLS 主方向的抛物线」（光心取 PJC；残差 T 0.091／V 0.154／D 0.125／C 0.065 px）替代 261129 取直——实测光面是曲面（单站整条线 3D 共线 rms 1.0 mm），取直表与厂家表同 (xL,row,lid) 的 uR 差中位 35 px；②线序空间重编号（左图中心行 z=300 mm 处光面 x 升序，#1 最外侧；T 找回厂家丢弃的原 8/9/10/17/18/25）；③两阶段②改曲率感知迹线聚类 `clusterSegmentsByTrace`（T 853/854 段归属，原 8 号线由底部 7 段补成全线）；④光心弱轴钉定（先验／initialT 谷底，残差 ≤105% 才采用；T/V 温表逐位可复现）；⑤门禁 pjcRmsMax 0.15→0.30（finalSampsonRms 改记真像素垂距，取直时代为归一化口径）；⑥D/C 也读先验；⑦预期线数加平面残差质量门；⑧单线模式 C 档补 f/主点（先验原 0 匹配）｜验证：离线会话 153431 门禁 23/23、四表各 10 档；标注工具目视 T/V/D 经人工确认；真机未验｜人工触发·AI 实施｜规范 §2.3
- 261129｜客户端标定计算链并入后定版：相机链模式 A（全量重解＋内参 A/B 择优：新解两侧都优 ≥25% 才采用，否则沿用现役 K/D）＋板点三维修正；激光链换扫描链同款前端（mask_separation＋Steger σ=4，按侧阈值 L150/R80）＋先验引导绑定（`bindSegmentsWithPrior`／`clusterSegmentsByPrior`）＋预期线数约束（D=7／C=1）＋温表光心坐标系修正（矫正左系）＋深度窗 [100,1000] 对齐厂家＋单线模式（C）；相机算子 extrinsic/intrinsic 增客户端接口（见各算子说明）｜验证：离线＋真机标定一轮（261129 15:56 保存，门禁过）；当轮扫描用未取直的圆锥曲线表→深度弥散（16:00 复现），随后取直（261130 又被抛物线取代）；真机复扫未做｜人工触发·AI 实施｜规范 §2.3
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
