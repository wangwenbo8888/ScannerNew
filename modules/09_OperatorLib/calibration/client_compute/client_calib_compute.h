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
    bool pjcRightTerm = true;  // 激光 PJC 右目残差项（261129 人工批准启用；厂家口径 rightTermUsed=true）
    // 261129 激光前端＝扫描链同款：scanOperatorsJson＝扫描链算子配置（config/fivechain_operators.json 的
    // mask_separation/steger_fast 节），空＝尝试 ./config/fivechain_operators.json，不可读则用链内快照值；
    // legacyLaserFrontend＝对照臂（沙盒口径：阈值 80/60＋σ=1.5＋扫描列过滤）
    std::string scanOperatorsJson;
    bool legacyLaserFrontend = false;
    bool scanChainMask = false;        // 诊断：激光掩膜改用扫描链分离算子（默认＝阈值＋圆点扣除）
    // 261129 先验引导绑定：现役激光档目录（laser_calib.json／laser_calib_right_skew.json／camera_calib.json 的 R1）
    // 空＝取 scanOperatorsJson 所在目录（再空＝./config）；文件缺省＝该组无先验（纯 RANSAC）
    std::string priorLaserDir;
    // 261129 内参择优（默认开）：现役内参 vs 新解内参，同一批观测上各跑一遍相机链（同一套板点修正＋
    // 离群站剔除），在两臂公共存活视图上比较最终内参残差。规则（261129 人工定）：现役内参能拟合
    // 同样好就一律沿用现役；只有新解左右都比现役好 ≥ intrinsicAdoptMargin（镜头确实变了）才采用新解。
    // 沿用现役时外参与激光在其下重解。现役档＝priorLaserDir/camera_calib.json；缺档＝不比较（采用新解）。
    bool intrinsicSelect = true;
    double intrinsicAdoptMargin = 0.25;
    // 诊断：覆盖扫描链 Steger 口径（<0＝不覆盖，沿用 scanOperatorsJson/快照）
    float stegerSigmaOverride = -1.f, stegerLowOverride = -1.f, stegerMaxLineWidthOverride = -1.f;
    int sepKillOverrideL = -1, sepKillOverrideR = -1;   // 诊断：分离算子 laserKillSize 按侧覆盖
    int sepThresholdOverride = -1;                      // 诊断：激光掩膜阈值覆盖（默认 150；给定即关闭自适应）
    int sepAdaptiveOverride = -1;                       // 诊断：自适应阈值 0=关（沿用按侧定值）1=开；-1=不覆盖（默认开）
    double priorTolOverride = -1;                       // 诊断：先验归属容差覆盖 px（默认 6）
    bool cameraOnly = false;   // 诊断：只跑相机链（跳过激光/温表）
    // 诊断：把逐激光组逐物理线的 3D 点（矫正左相机系）导出到该目录（<组>.bin；空＝不导出）
    // ——离线对拍用（如：实测点检验厂家模型），产品流程不设
    std::string dumpPointsDir;
    // 诊断：激光链改用该相机档（厂家格式 camera_calib.json）的内外参与矫正参数——同一相机系下
    // 对拍厂家激光档；空＝用本链相机结果
    std::string externalCameraJson;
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
    bool rightTerm = false;            // 右目残差项是否生效（算子 Phase B）
    double urBiasPre = 0, urBiasPost = 0;   // Phase B 入口/结束 |ΔuR| rms（px）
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
    // —— 板点修正（261129）：标定板圆点实际位置 vs 名义坐标的逐点三维修正 ——
    bool boardRefined = false;
    double boardDeltaMedianMm = 0; // 已观测圆点 |面内修正| 的中位（mm）
    double rmsBeforeRefine = 0;    // 板点修正前的内参 rms（左右均值，px）
    double rmsAfterRefine = 0;     // 板点修正后、剔除离群站前
    int rejectedByMono = 0;        // 修正后按逐帧残差剔除的站数
    // —— 内参择优（261129）——
    bool intrinsicCompared = false;        // 现役内参臂成功且已比较
    bool intrinsicAdoptedNew = true;       // true＝采用新解；false＝沿用现役内参
    double rmsNewL = 0, rmsNewR = 0, rmsOldL = 0, rmsOldR = 0;   // 两臂最终内参残差 px
    std::string intrinsicNote;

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
