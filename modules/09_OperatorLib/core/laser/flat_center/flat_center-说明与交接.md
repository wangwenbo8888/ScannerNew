> ⚠️ 本目录进度只写在这份文档：更新「现状/日志」须同批派生《开发进度.md》（头部滚动＋问题池），地图按结构变化定点刷——缺一即未完成；目标段与问题取舍由人定，AI 不自行发起更新（规范 §2.3）。

# flat_center · 平顶激光中心提取

## 1. 目标

- 功能：平顶激光中心提取——剖面分类，每段恰出 1 点，结构上消灭双肩双点
- 方法/参数：灰度图＋掩膜/标签剖面分类，复用 common/steger_types.h 驻点输出 StegerResult
- 注意：steger_fast 的替代/备用（沙箱 speed_optimize 验证中）；lowThreshold 灰度域与 steger_fast 的 |λ| 域无可比性

〔待人定稿〕——人确认前为 AI 代拟

## 2. 现状

- 平顶激光剖面分类提取，每段恰出 1 点（结构上消灭双肩双点）：达成｜主类 FlatCenterExtractor，输出 StegerResult（复用 common/steger_types.h 驻点）
- 替代/备用 steger_fast：部分达成｜07 fivechain harness.h＋FiveChainAdapter.cpp 已引用 8 处，但沙箱 speed_optimize 验收未完，产线去留待人工验收
- lowThreshold 阈值域隔离：达成｜灰度域与 steger_fast 的 |λ| 域（0.5）无可比性——数值不可照搬（在册）
- 单测：部分达成｜目录内无 tests/，覆盖在五链对拍
- 行模式（scanAxis=1）与产线 `flat_center_fine` 节：达成（261202）｜261107 为 D 精细竖直激光带增行模式（1 线程/行、段沿 x、段内去背景亮度质心）＋segMergeGap 段合并；07 FiveChainAdapter 仅在 config 含 `flat_center_fine` 时建行模式实例 `flatRowL_/R_`（D 帧 tubeIdx=3 选路）——此前全仓 config 从未含该节，D 帧一直回落列模式（列模式对竖线每列只出 1 点：标定 D 帧 250~430 点/图、3.5~4.3 线、中心偏 4~6 px＝精细扫描失效）。261202 精细参数标定（标定 D 帧 150 张，参照 Steger σ4）：行模式 minRun 8 / segMerge 8 → 8.8k 点/图、7.4~7.7 线、行覆盖 96%、与参照偏差 0.027 px（p95 0.18）；minRun 12（旧值）在本机 D 线宽 8~12 px 下切掉第 7 线。产线 config 已加 `flat_center_fine`（scanAxis 1 / minRun 8 / segMerge 8，其余同 flat_center）

## 3. 问题与方法

- 〔待定〕问题：沙箱 speed_optimize 验收后定产线去留｜方法：拆分待人工验收｜提出 261102｜解决 —
- 〔待定〕问题：行模式精细参数（minRun 8 / segMerge 8）只在标定 D 帧（0.4 ms 曝光、线宽 8~12 px 的干净线）上标定，本机无 D 管扫描帧——扫描时 D 带形态（261107 旧机记载 30~100 px 斑驳宽带）可能不同｜方法：真机精细扫描一段（probe 转储 L/R 帧）后用 fine_eval 口径复核 minRun/segMerge 与掩膜连续性｜提出 261202｜解决 —

## 4. 日志

- 261102｜现状改目标达成对照制｜规范 §2.3
- 261102｜转四段新制：目标待人定稿；问题段自下一步迁入（均〔待定〕）｜规范 §2.3
- 261102｜现状段按存量参考卡颗粒度扩充（源：docs/存量档案/算子说明文档＋代码实测校准；本算子无存量卡，按文件内事实小幅扩写）｜—｜—
- 261102｜目标段升级：颗粒行＋量化锚（规范 §2.3 新规）｜人工触发·AI 代笔｜规范 §2.3
- 261102｜首次建立本说明（人工触发·AI 代笔，事实经代码实读核实）｜基线＝「现状」段｜—
- 261202｜精细组参数标定（人工指令，见 mask_separation 说明同日日志）：产线 config 补 `flat_center_fine`（行模式实例此前从未被建出）；标定 D 帧 150 张实测定 minRun 8 / segMerge 8；真机精细扫描未验
