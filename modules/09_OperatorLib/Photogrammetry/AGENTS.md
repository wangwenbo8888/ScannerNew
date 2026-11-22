# Photogrammetry AGENTS — 摄影测量算子族（沙盒移植落点）

> 先读：模块 [`../AGENTS.md`](../AGENTS.md)；契约 [`docs/规范与模板/算子规范.md`]；设计 `docs/plans/2026-11-22-摄影测量功能-design.md`（验收门 G1~G5/终门 F 权威源）

## 一行速记

三算子＋统一数据形态（`photogram_types.h`）：photogram_detect 检测 → photogram_reconstruct 重建定尺 → photogram_report 精度报告；骨架 261122，移植按阶段 1（计划 Task 2~7）落地，精度由 ctest 数字门证明。

## 本目录禁令

- **内核数学逐位不动**：沙盒（pgstudio_cpp / optimize_v3·v5）移植只做重表达＋C1 清洗（零友商字样、来源注释删改），数值路径禁止改动——G1 逐字节门＋G3/G4 数字门兜底
- 验收门判据以设计文档 §二为准，禁止放宽；终门 F 只认 A 级点（分级口径：A ≥10 视角且残差 ≤0.5px / B ≥6 且 ≤0.8px / C 不入测量）
- 法务存疑项挂 C2 门不入发布分支（PostProcessing 先例）
- 新算子照算子规范三元组契约；`test_data/photogrammetry/` 数据不入库

## 构建与测试

```powershell
cmake --build build --config Release
ctest --test-dir build -C Release -R test_photogram_golden --output-on-failure
```
