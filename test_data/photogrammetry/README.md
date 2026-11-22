# photogrammetry — 摄影测量金标准数据（G1 检测逐字节门）

> 261122 建（计划 Task 3）。消费方：`modules/09_OperatorLib/Photogrammetry/tests/test_photogram_golden.cpp`
> （ctest 名＝`test_photogram_golden`；本目录数据缺席时该测试 GTEST_SKIP，不算失败）。
> **本目录内容不入库**（`test_data/.gitignore`，仅本 README 随库）。

## 内容

| 路径 | 内容 | 来源 |
|---|---|---|
| `photos/` | 190 张源照片 `000000.png`~`000189.png`（8bit 灰度，约 200MB） | `factory_calib/data_in/continuous/20261121_170224/left/`（厂家标定只读区——只复制不写入） |
| `golden/` | 认证检测输出 190 个 `000000.points.csv`~`000189.points.csv` | 沙盘认证产物 `D:\photogrammet\g\_coded_v2\`（`bit_order=msb`） |
| `params_coded_target.json` | 认证检测参数（＝`DetectParams` 默认值，测试内有一致性断言） | 沙盒 `D:\photogrammet\g\params_coded_target.json` |

认证 totals（`_coded_v2/summary.json`，测试断言锚点）：`images=190, detected=149264, coded=2770, overexposed=0, errors=0`。

## 再生成（PowerShell，仓库根执行）

```powershell
$src='D:\photogrammet\g'; $dst='test_data\photogrammetry'
New-Item -ItemType Directory -Force "$dst\photos","$dst\golden" | Out-Null
Copy-Item "$src\_coded_v2\*.points.csv" "$dst\golden\"
Copy-Item "factory_calib\data_in\continuous\20261121_170224\left\*.png" "$dst\photos\"
Copy-Item "$src\params_coded_target.json" "$dst\"
```

金标准本身（`_coded_v2`）如需重产：沙盒 `pgstudio_cpp` 的 `detect_photos`，`bit_order=msb`，参数＝`params_coded_target.json`（写出代码 `core/pg/IoPhotos.cpp`——CSV 列 `point_id,type,code,u_px,v_px,quality,overexposed`，`%.3f/%.3f/%.4f`，ofstream 文本模式＝CRLF 行尾）。

## 运行门

```powershell
ctest --test-dir build -C Release -R test_photogram_golden --output-on-failure
```
