> ⚠️ 本目录进度只写在这份文档：更新「现状/日志」须同批派生《开发进度.md》（头部滚动＋问题池），地图按结构变化定点刷——缺一即未完成；目标段与问题取舍由人定，AI 不自行发起更新（规范 §2.3）。

# mask_separation · 激光/标记点掩膜分离

## 1. 目标

- 功能：同帧掩膜宽度域分离——一张灰度图出激光/标记点两张掩膜（扫描链预处理-01）
- 方法/参数：高斯＋二值化后按宽度差分级腐蚀（laserKillSize=9／markerKillSize=37）＋边缘膨胀补偿；细激光形态 v2＝高斯→分级腐蚀＋top-hat
- 自适应阈值（261201 设计批准，docs/plans/2026-12-01-激光分离阈值自适应-design.md；261202 修订批准）：第①步二值化阈值按帧按侧自适应——定点高斯 2×2 子采样直方图 → P50/P85/P99.9 → `T=max(min(k·P99.9,cap), max(P50+60, P85+35))` → 时域平滑；全程设备端（零回读零分配，+2 图节点，实测整链 +0.2 ms/帧）；标定链 CPU 孪生同源（同帧 T 逐位同）；**默认开**（261202 人工决定，生产 config 显式 true；D 精细组同规则——261202 精细参数标定）
- 注意点：分离前提「激光细、标记点宽」；A 模式（无激光）未实测，实测前勿默认正确

〔待人定稿〕——人确认前为 AI 代拟

## 2. 现状

- 一张灰度图出激光/标记点两张掩膜（扫描链预处理-01）：达成｜主类 `LaserMarkingSeparationCUDA`（laser_markingpoint_mask_separation_cuda.h，pimpl 见 _pimpl.h）：CV_8UC1 → LaserMarkingSeparationResult（d_laserMask＋d_markingPointMask）；在用：07 fivechain FiveChainAdapter sepL_/sepR_（左右相机各一）＋harness＋07 test_fc_replay
- 高斯＋二值化＋宽度差分级腐蚀＋边缘膨胀补偿：达成｜v2 代码实测默认：threshold=80、noiseErodeSize=3；laserKillSize=9（对付激光宽 4-7px）／markerKillSize=37（标记点 ~35px＋2px 余量）；laserEdgeDilateSize=9／markingEdgeDilateSize=7 补回 ~3px/边
- 细激光形态 v2（高斯→分级腐蚀＋top-hat）：达成｜减法＝掩膜−膨胀(腐蚀)、默认圆形结构元；存量卡 v1 六步形态学全自定义 CUDA 内核骨架沿用、参数表已换血（卡「激光粗 20-40px/标记点细 5-10px」预设与 v2 正相反已过时，只报告）
- 约束（分离前提「激光细、标记点宽」/非线程安全）：达成（已固化）｜Debug 有 inProcess_ 并发检测、左右相机各持独立实例
- A 模式（纯标记点、无激光）：未达成｜工况未经设计验证、待联调实测——备选退回 mask_extract 旧前段（《客户端扫描流水线.md》§3.4，问题段挂账）
- 单测：达成｜tests/test_laser_markingpoint_mask_separation_cuda.cpp（example_usage.cpp 被 CMake 排除）
- 自适应阈值（261201，人工触发·设计批准）：达成（**261202 起默认开**）｜`LaserMarkingSeparationParams::adaptive`（`AdaptiveThresholdParams`，common/adaptive_threshold.h 主机/设备共用：定点高斯/分位/公式/平滑纯函数＋CPU 孪生 `computeAdaptiveThresholdHost`）；JSON 键与本节点平铺 `adaptiveThreshold/adaptiveK/adaptiveMargin/adaptiveCap/adaptiveTMin/adaptiveEmaAlpha/adaptiveSnapDelta/adaptiveStride`（缺键＝取默认值；`adaptiveThreshold` 自 261202 起默认 true）；GPU 侧 `_impl.cu` 两核（子采样直方图核＋256 线程分位/公式/平滑核，直方图自清零）＋第①步核模板化（`<false>` 原路径代码不变，`<true>` 读设备端 T）；状态（256bin 直方图/EMA/T）构造期一次分配地址固定→自图/07 大图可捕获；`Warmup/SetParams` 重置 EMA 回首帧（warmup 全零图会污染，已实测防住）；诊断口 `ReadAdaptiveThresholdDiag`（阻塞 D2H，仅测试/诊断）。实测：GPU 与 CPU 孪生逐位同（5 尺寸 × stride 1~4）；真机帧设备端 T 与 Python 复刻一致（石膏 L148/R154、远站 V L81/R64、C 管 R75）；强制 T=150 的自适应与固定 150 逐位一致；ABAB 计时增量 +0.017~+0.022 ms/图（分离算子 2.25 ms 的 0.8~1.0%）；离线回放（Steger 点 L/R）：石膏 34405/30589 vs 固定 150 34385/29127、近站 T 20735/21056 vs 18385/15238、远站 V 12484/13361 vs 1561/761、远站 C 1401/1369 vs 922/700｜单测 31/31（新增 9）＋ core/common/tests/test_adaptive_threshold.cpp 14/14｜公共头改动＝契约指纹变＝全量重编（261201 已做）｜**261202 修订（人工批准）**：背景项改 `max(P50+60, P85+35)`（新参数 `adaptiveMarginHigh`，T 核多算一个分位、统计量加 p85）；代码默认开＋生产 config `operators.mask_separation` 显式 `adaptiveThreshold:true`、新增 `mask_separation_fine` 节（D 精细组固定 150/关，保持此前现状）；验证：单测 15/15＋31/31；算子级 Steger 点（固定 150→自适应）石膏 L −0.2%/R +10.9%（R/L 0.922 达验收线）、10-06 L +14.0%/R +90.4%；标定 200 帧 T 与旧规则逐位同；全量重编绿
- 分块局部阈值＋两尺度阈值（261206；分块＝人工批准·设计 `docs/plans/2026-12-06-分块局部阈值-design.md`，两尺度＝实验）：代码达成、**缺省关＝现状逐位不变**、未合并（分支 `feature/tiled-local-threshold`→`experiment/tiled-two-scale`）｜分块：`adaptiveGridX/adaptiveGridY/adaptiveMarginCref`（定稿 6×5、cref=150），阈值按块取分位＋块心整数双线性插值、余量随块内对比度缩放；共用层纯函数＋CPU 孪生 `computeAdaptiveThresholdFieldHost`＋三核（分块直方图／每块算 T／二值化读阈值场）＋诊断口 `ReadAdaptiveTileThresholds`；标定链 `ScanThreshold` 前端同源分支｜两尺度：`adaptivePeakCell/adaptivePeakPermille/adaptivePeakProminence/adaptivePeakShadow`（取值 16/990/40/60＝小块 32px、P99），线峰项与余量权重改用「显著且不在更亮邻块阴影里」的小块峰值；须同时放宽 `markerKillSize` 37→45｜验证：单测（算子 50／共用层 41／标定链配置 6）；缺省配置扫描链回放 15 份 CSV 与改动前逐字节相同；真实算子 176 幅：定稿 C 标注 137/140，两尺度 32px＋宽门 45 140/140（噪声候选 12.9→13.9/图、激光掩膜面积 +10%、宽块面积 +22%）；耗时：定稿 C 对固定阈值 +0.047 ms/图、两尺度 +0.061；**下游效果依赖数据**——newcal05 五趟有效标志点 +10.9%/+11.6%，10-06 的 399 帧有效标志点 −8.4%/−6.0%、激光三维点 −16.5%/−23.2%；标定链缺省路径行为等价｜全过程与数字见 `docs/plans/2026-12-06-分块与两尺度阈值-实验记录.md`｜是否进产线配置待人定
- 261206 四项修复（同上实验分支，人工指令「把前面说的都修掉」；每项单独提交）：达成｜①第④步分派——产线 `markerKillSize` 39→37 后腐蚀半径 18／还原半径 19 对不上块核分支，两半回落逐像素核；两个发射器补 case，整算子（产线自适应配置）2.317→0.452 ms/图，输出逐字节不变；同批给 `blockDilateSubKernel` 空白跳过分支对空指针的写加判空（compute-sanitizer 167,200→0）｜②换图像尺寸时阈值平滑状态回首帧（GPU 两个入口＋CPU 孪生；产线尺寸固定不走该分支）｜③第①步二值化核边界回绕——`blockIdx` 无符号下标回绕使最左两列／最上两行的高斯晕圈取到对侧边缘；转有符号再钳位＝复制边界。影响面（真实 176 幅修复前后 A/B）：差异像素全在左／上边缘 64 px 内（二值图全在最左 2 列／最上 2 行），标志点掩膜前景 +0.24%；扫描链缺省回放最终有效标志点 769 个里 755 个不变、7 个换、7 个三维坐标变化 ≤0.045 mm；耗时不变｜④注释：31 行乱码重写、两处过期注释｜验证：全量 ctest 119/122（3 项环境受限，逐项同基线）；回归基线换为边界修复后｜回归中发现的两项既有问题（标定链逐次波动、`fitEllipse5Direct` 结果依赖调用上下文）不在本目录，只记录在实验记录 §8、未登记问题

## 3. 问题与方法

- 〔待定〕问题：A 模式（无激光）工况实测定案｜方法：实测走本件或退回 mask_extract 旧前段｜提出 261102｜解决 —
- 〔已解决〕问题：自适应阈值在生产 config（`config/fivechain_operators.json` → operators.mask_separation）开启——开启须人工批准（AI 工作纪律 §三.4）｜方法：离线回放证三类帧均不劣于固定 150；261202 人工批准「默认使用自适应阈值」：代码默认开＋config 显式 `adaptiveThreshold:true`，D 精细组加显式 `mask_separation_fine`（固定 150/关）｜提出 261201｜解决 261202
- 〔待定〕问题：自适应初值标定——暗线帧 k=0.45 偏保守（远站 V 右 T=64，定值 80 时点数更多但可能引入弱杂线，须看 PJC 残差）；亮背景余量经 261202 P85 项已解决（石膏 R/L 0.889→0.922）｜方法：真机暗物/亮物/远距各扫一段（probe 转储）比对逐帧 laserMatched 与点云质量后再定 k｜提出 261201｜解决 —
- 〔已解决〕问题：背景项 P50+60 对「亮且不均匀」背景偏低——10-06 399 帧数据集上 T 中位 135/149 < 150，Steger 点比固定 150 少 9.1%/6.2%；最优 T 跟 P85~P90 走而非 P50｜方法：改 bg=max(P50+60, P85+35)（261202 人工批准）：石膏 L −0.2%/R +10.9%，10-06 L +14.0%/R +90.4%；200 张标定帧 T 与旧规则逐位同；标记点在三组数据里均饱和 255｜提出 261201｜解决 261202
- 〔待定〕问题：分块 C／两尺度是否进产线配置——下游效果依赖数据（newcal05 五趟有效标志点 +10.9%／+11.6%；10-06 的 399 帧有效标志点 −8.4%／−6.0%，激光三维点 −16.5%／−23.2%）；两尺度须同时放宽 `markerKillSize` 37→45，单图增量 0.061 ms 略超预算 0.05；参数在 176 幅上选取、有过拟合风险；新数据上激光三维点未测｜方法：人工看两套回放的点云后定；采用则在 `config/fivechain_operators.json` 的 `mask_separation` 节加键｜提出 261206｜解决 —
- 〔待定〕问题：第③步「杀激光」（腐蚀 9＋还原膨胀 11）仍走逐像素核，0.194 ms/图，第④步修复后是分离算子最大项（占管线 31%）｜方法：评估接块内融合核（原注释认为小半径走逐点更快，须实测后定）｜提出 261206｜解决 —

## 4. 日志

- 261102｜现状改目标达成对照制｜规范 §2.3
- 261102｜转四段新制：目标待人定稿；问题段自下一步+全局挂账迁入（均〔待定〕）｜规范 §2.3
- 261102｜现状段按存量参考卡颗粒度扩充（源：docs/存量档案/算子说明文档＋代码实测校准）｜—｜—
- 261102｜目标段升级：颗粒行＋量化锚（规范 §2.3 新规）｜人工触发·AI 代笔｜规范 §2.3
- 261102｜首次建立本说明（人工触发·AI 代笔，事实经代码实读核实）｜基线＝「现状」段｜—
- 261201｜自适应阈值落地（人工触发·设计批准 docs/plans/2026-12-01-激光分离阈值自适应-design.md）：公共头加 `adaptive` 参数族＋`ReadAdaptiveThresholdDiag`（契约指纹变，exe/07/09 全量重编 128 s）；_impl.cu 两核＋第①步核模板化；core/common 新增 adaptive_threshold.h/.cpp（主机/设备共用）＋ test_adaptive_threshold 14 用例；本算子单测 +9（31/31）；性能复测 ABAB +0.017~+0.022 ms/图；离线回放四类帧均不劣于固定阈值｜标定链同批接入（见 09 说明 client_compute 行）｜生产 config 未动（待批）
- 261202｜自适应阈值修订（人工批准两项：背景项加 P85 项、默认使用）：①公式 `max(min(k·P99.9,cap), max(P50+60, P85+35))`，新参数 `adaptiveMarginHigh`，T 核多算一个分位，统计量加 p85；②`enabled` 默认 true；生产 config `operators.mask_separation` 显式 `adaptiveThreshold:true`＋`_c_` 说明，新增 `mask_separation_fine` 节（D 精细组固定 150/关，保持此前现状；删节即继承基准组）；运行时副本 build/bin/Release/config 已同步（构建只补种不覆盖）｜验证：单测 15/15（新增亮而不均匀背景用例）＋31/31（固定路径回归用例显式关）；全量重编绿；算子级 Steger 点固定 150→自适应：石膏 L −0.2%/R +10.9%、10-06 L +14.0%/R +90.4%；标定 3 会话/整链 100 帧/ABAB 见《开发进度.md》③ 12-02 节｜真机三工况未验
- 261202｜精细组参数标定（人工指令）：本机无 D 管扫描帧（所有转储皆面片），用标定 D 帧 3 会话×25 站×左右=150 张、产线精细路径（分离→flat_center）评估，参照＝标定链口径（原始灰度≥115→Steger σ4）中心。发现：①产线 config 从未含 `flat_center_fine` 节（git 历史亦无）→ 07 不建行模式实例 `flatRowL_/R_`，D 帧回落 flat_center **列模式**：每图仅 250~430 点、3.5~4.3 线（应 7）、行覆盖 14~21%、中心偏 4~6 px——产线精细扫描此前等于失效（既有问题）；②行模式（scanAxis=1）下自适应阈值（D 帧→115）最优：7.6k~7.8k 点/图、6.9~7.1 线、行覆盖 92~94%、与 Steger 参照偏差 0.027 px（p95 0.17），固定 60/80/150 分别 5.5k/7.2k/7.0k 点、6.2~7.2 线；③行模式 minRunLength 12（261107 旧值）在本机 D 线宽 8~12 px 下切掉第 7 线，改 8 → 8.8k 点、7.4~7.7 线、96% 覆盖、92% 匹配；segMergeGap 0/8/16 在干净标定帧无差别，保留 8 应对扫描斑驳带。定版：`mask_separation_fine` 自适应开（同基准规则）、新增 `flat_center_fine`（scanAxis 1 / minRun 8 / segMerge 8，其余同 flat_center）；bin 运行时副本同步；config 回归用例同步（09/07）。探针 fine_eval（%TEMP%，不入库）｜真机精细扫描未验（扫描时 D 带可能更宽/斑驳，需真机确认 minRun/segMerge）
- 261206｜分块局部阈值落地（人工批准·设计 `docs/plans/2026-12-06-分块局部阈值-design.md`）：公共头三参数（缺省关）；core/common 主机/设备共用纯函数（块界／块心／整数双线性／余量权重／块内公式）＋CPU 孪生 `computeAdaptiveThresholdFieldHost`；分离算子三核＋设备状态＋诊断口 `ReadAdaptiveTileThresholds`；标定链 `ScanThreshold` 前端分块分支（同源同参）；单测：共用层 39＋算子 50＋标定链配置 6（代码审查后共用层增至 41）；缺省配置扫描链回放 15 份 CSV 与改动前逐字节相同｜分支 `feature/tiled-local-threshold`（未合并）
- 261206｜两尺度阈值实验（借鉴标志点／激光线提取算法的思路）：线峰项与余量权重改用目标尺度的小块峰值（缺省关）；真实算子 176 幅——标注 140/140（定稿 C 137）、碎块 41.5（48.0）、噪声候选 13.9/图（12.9）、激光掩膜面积 +10%；对固定阈值增量 +0.061 ms/图；下游回放两套数据方向相反（见问题段）；标定链缺省路径行为等价（CPU 阈值函数 800 幅标定帧逐位一致）｜分支 `experiment/tiled-two-scale`（未合并）｜记录 `docs/plans/2026-12-06-分块与两尺度阈值-实验记录.md`
- 261206｜分离算子四项修复（人工指令「把前面说的都修掉」）：第④步分派＋块核判空、换尺寸状态重置、第①步边界回绕、注释清理——内容见「现状」对应行；验证：全量 ctest 119/122（逐项同基线）、真实数据回归（4224 文件）、扫描链缺省回放量化；回放中定位出两项既有问题（标定链逐次波动、`ellipse_fit_vendor.cpp` 的 `fitEllipse5Direct` 结果依赖调用上下文），不属本目录、只报告（实验记录 §8）
