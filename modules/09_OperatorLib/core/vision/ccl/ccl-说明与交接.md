> ⚠️ 本目录进度只写在这份文档：更新「现状/日志」须同批派生《开发进度.md》（头部滚动＋问题池），地图按结构变化定点刷——缺一即未完成；目标段与问题取舍由人定，AI 不自行发起更新（规范 §2.3）。

# ccl · 连通域分析

## 1. 目标

- 功能：全 GPU 8 连通分析＋统计＋面积过滤＋重编号；标定/姿态/扫描三链共用前段
- 方法/参数：GPU 8 连通→逐像素 atomic 统计面积/包围盒→面积过滤（minArea=100px）＋稠密重编号→压缩回传
- 注意：固定 connectivity=8；仅回传极小统计结果；扫描链引用名 ccl_cpu.h 名实不符勿改名；1 项单测

〔待人定稿〕——人确认前为 AI 代拟

## 2. 现状

- 全 GPU 8 连通分析＋统计＋面积过滤＋重编号：达成｜主类 RegionAnalyzerCUDA：逐像素 atomic 统计面积/包围盒→minArea=100px 过滤＋稠密重编号（1 起）→压缩回传；固定 connectivity=8
- 标定/姿态/扫描三链共用前段：达成｜07 calibcompute/LaserChain.cpp（标定）＋posture PosturePipeline.cpp（姿态）＋fivechain harness.h/ccl_cpu.h（扫描-02）在用
- 仅回传极小统计＋名实不符勿改名：达成｜D2H 仅 2 次小传输（pinned memory）；扫描链引用名 ccl_cpu.h 历史遗留（指纹红线）
- 单测：达成｜tests/test_region_analyze_cuda.cpp 1 项

## 3. 问题与方法

- 〔待定〕问题：暂无——待人工提出｜方法：—｜提出 261102｜解决 —

## 4. 日志

- 261102｜现状改目标达成对照制｜规范 §2.3
- 261102｜转四段新制：目标待人定稿；问题段自下一步迁入（均〔待定〕）｜规范 §2.3
- 261102｜现状段按存量参考卡颗粒度扩充（源：docs/存量档案/算子说明文档＋代码实测校准）｜—｜—
- 261102｜目标段升级：颗粒行＋量化锚（规范 §2.3 新规）｜人工触发·AI 代笔｜规范 §2.3
- 261102｜首次建立本说明（人工触发·AI 代笔，事实经代码实读核实）｜基线＝「现状」段｜—
- 261206｜文末加勘误行：「标定/姿态/扫描三链共用」不准——扫描五链走 GPU 行程编码＋CPU 连通域，不经本算子；面积门取配置 200/30000（做阈值验证时核对文档发现；按规范附·勘误，不改正文）

勘误｜261206｜§1、§2 写的「标定/姿态/扫描三链共用（前段）」｜扫描五链不经本算子：走 GPU 行程编码＋CPU 连通域 runCclCpuFromRuns（07 fivechain/FiveChainAdapter.cpp:584、ccl_cpu.h），面积门取算子配置 ccl 节（config/fivechain_operators.json：minArea=200、maxArea=30000；无节点时缺省 800，harness.h:559）。本算子（全 GPU、缺省 minArea=100）现由标定链（calibcompute/LaserChain.cpp:87、client_compute/camera/dot_detector.cpp:38）与姿态链（posture/PosturePipeline.cpp:424）使用
