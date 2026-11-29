// client_calib_compute.h -- 客户端标定计算链对外唯一入口（261128 并入主仓）
//
// 定位：采集会话目录 → 相机链（内参/立体外参/矫正）→ 激光链（逐激光组 T/V/D/C：激光线
//   提取·左右配对·跨姿态绑定·平面拟合 PJC）→ 激光温度表（CMTT，逐组）→ 质量门禁 →
//   落盘 ＋ 厂家格式标定档。app 装配层（主程序流程）与离线工具 client_calib_offline 共用
//   本入口——同一份代码，结果一致。
// 线程：同步执行（秒级~十几秒），调用方放工作线程；进度经回调上报（阶段级）。
// 本头不含 OpenCV 类型（app/Qt 侧轻依赖）；实现见 client_calib_compute.cpp。
#pragma once

#include <functional>
#include <string>
#include <vector>

namespace Scanner {
namespace calibration {

// 产品口径配置
struct ClientCalibComputeConfig {
    int minDotsPerView = 20;   // 每视图最少编号点数（实机帧边缘点常被裁；0=全板契约）
    int pjcMinPoses = 3;       // 激光平面拟合每线最少姿势数（算子下限 3）
    bool cameraOnly = false;   // 诊断：只跑相机链（跳过激光/温表）
    // 诊断：把逐激光组逐物理线的 3D 点（矫正左相机系）导出到该目录（<组>.bin；空＝不导出）
    // ——离线对拍用（如：实测点检验厂家模型），产品流程不设
    std::string dumpPointsDir;
};

// 进度回调：阶段名 / 进度 0..1 / 明细（空＝不上报）
using ClientCalibProgressFn =
    std::function<void(const std::string& stage, double fraction, const std::string& detail)>;

// 门禁逐项（精度弹窗按此逐项展示并着色）
struct ClientCalibMetric {
    std::string name;        // 门禁项名（内部门禁键）
    std::string unit;        // "px" / "" 等
    double value = 0.0;
    double threshold = 0.0;
    bool pass = false;
};

// 一个激光组（T/V/D/C）的拟合摘要
struct ClientCalibLaserGroup {
    std::string name;
    bool ok = false;
    int lines = 0;               // 绑定出的物理线数
    int poses = 0;               // 有线段的姿态数
    int segments = 0;            // 三角化成功的线段数
    double pjcRms = 0.0;         // PJC 末态 Sampson RMS
    double fanStepDeg = 0.0;     // 相邻物理线法向夹角（规则扇形）
    double projectorT[3] = {0, 0, 0};   // 光心（矫正左相机系，mm）
    std::string message;
};

// 厂家格式标定档的一个文件（name＝config/ 下相对文件名）
struct ClientCalibFile {
    std::string name;
    std::string bytes;
};

struct ClientCalibComputeResult {
    bool success = false;           // 管线跑通（相机链＋主激光组）；结论看 overall
    std::string message;            // 失败原因 / 门禁摘要
    std::string overall;            // "Normal"（全过）/ "Degraded"（有未过项）/ "Fault"（关键产物缺）
    bool readyForScan = false;      // = overall=="Normal"
    std::string gateSummary;
    std::vector<ClientCalibMetric> metrics;

    // —— 相机链 ——
    int viewsTotal = 0, viewsUsed = 0;
    double rmsL = 0, rmsR = 0, rmsStereo = 0, epipolarMean = 0;   // px
    double fxL = 0, fyL = 0, cxL = 0, cyL = 0;
    double fxR = 0, fyR = 0, cxR = 0, cyR = 0;
    int mapFailViews = 0;
    double rectFocal = 0;           // 矫正焦距 P1(0,0)（厂家现役口径 α=1 下约 1225）

    // —— 激光链 ——
    bool laserOk = false;           // 主组 T
    double pjcRms = 0;              // 主组 PJC 末态 Sampson RMS
    double pjcCondition = 0;        // 主组雅可比条件数
    int lineCount = 0;              // 主组采用的线数
    std::vector<ClientCalibLaserGroup> laserGroups;   // 逐组

    // —— 温表 ——
    bool cmttOk = false;            // 主组温表生成成功
    int cmttTiers = 0;              // 主组温表档数
    std::string cmttMessage;

    // —— 产物 ——
    std::string sessionDir, artifactsDir, calibJsonPath, verifyJsonPath;
    // 厂家格式标定档（相机恒有；激光/温表按组成功才有）——"确认保存"用其替换 config/ 现役文件
    std::vector<ClientCalibFile> factoryFiles;
    std::vector<std::string> factoryNotes;     // 未产出的文件及原因
};

// 装载会话→计算→落盘。outDir 空＝会话目录。产物：calibration.json＋verify_report.json
// （内部格式，追溯用）＋逐组温表 cmtt_laser_<组>.bin；结果另带厂家格式全套 factoryFiles。
// 会话不完整等异常在内部转成 success=false。
ClientCalibComputeResult runClientCalibCompute(const std::string& sessionDir,
                                               const std::string& outDir,
                                               const ClientCalibComputeConfig& cfg,
                                               const ClientCalibProgressFn& onProgress);

}  // namespace calibration
}  // namespace Scanner
