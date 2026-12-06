// 261128 并入自沙盒 sandbox/sandbox_client_calib/src/laser/laser_params.h（客户端标定计算链并入主仓 09：
// 算法与沙盒一致，仅 include 路径/命名空间适配。此后以主仓为准——沙盒 C++ 计算链冻结）
// =============================================================================
// laser_params.h -- M4 激光链参数组（R4A §2.3/§2.5 激光链块）
//
// 与 src/camera 解耦：交接点②（StereoParams）在本链的轻量形态——不 include
// src/camera/**，全部为值拷贝 cv::Mat（组包深拷贝语义由上游交接保证，本链只读）。
//
// 口径（R4A §2.5 全链唯一参数表）：
//   laser.depthMin/depthMax = 100/1000 mm（L2 重建过滤窗，A-02）
//     —— laser_match 视差窗【不单列配置键】：max_disparity = fx(P1)·baseline/depthMin
//        运行时换算（baseline = |P2(0,3)|/fx(P1)），默认 ≈1838×131/100 ≈ 2408px
//   pjc.initialT = {80,3,3} mm（A-09：anomalyRms=0.15px 像素域）
//   tempSpec = 25℃ / cte 23.6e-6 / ±10℃ / 0.2℃（=101 档，相机链同源）
// =============================================================================
#pragma once

#include <opencv2/core.hpp>

#include "common/adaptive_threshold.h"   // 261201 自适应阈值参数（标定链 CPU 孪生与扫描链 GPU 例程同源）

#include <cmath>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace calib {
namespace laser {

// ---------------------------------------------------------------------------
// 交接点②形态：标定后参数组（原始系内参/畸变＋立体外参＋矫正组）
// ---------------------------------------------------------------------------
struct LaserStereoParams {
    cv::Mat K_L, D_L;          // 左原始系内参 3×3 / 畸变 1×N（CV_64F）
    cv::Mat K_R, D_R;          // 右原始系
    cv::Mat R, T;              // 立体外参：X_r = R·X_l + T（mm，T 为 3×1）
    cv::Mat R1, R2, P1, P2, Q; // 矫正组（flags=1024 显式、alpha=0.0 产物）
    cv::Size imageSize{2048, 1536};

    void validate() const {
        const std::string c = "LaserStereoParams";
        auto chk3x3 = [&](const cv::Mat& m, const char* n) {
            if (m.empty() || m.rows != 3 || m.cols != 3 || m.type() != CV_64F)
                throw std::invalid_argument(std::string(c) + "::" + n +
                                            " must be 3x3 CV_64F");
        };
        auto chkD = [&](const cv::Mat& m, const char* n) {
            if (m.empty() || m.total() < 4 || m.total() > 8 || m.type() != CV_64F)
                throw std::invalid_argument(std::string(c) + "::" + n +
                                            " must be 4~8 elements CV_64F");
        };
        chk3x3(K_L, "K_L");
        chk3x3(K_R, "K_R");
        chkD(D_L, "D_L");
        chkD(D_R, "D_R");
        chk3x3(R, "R");
        if (T.empty() || T.rows != 3 || T.cols != 1 || T.type() != CV_64F)
            throw std::invalid_argument(c + "::T must be 3x1 CV_64F");
        chk3x3(R1, "R1");
        chk3x3(R2, "R2");
        if (P1.empty() || P1.rows != 3 || P1.cols != 4 || P1.type() != CV_64F)
            throw std::invalid_argument(c + "::P1 must be 3x4 CV_64F");
        if (P2.empty() || P2.rows != 3 || P2.cols != 4 || P2.type() != CV_64F)
            throw std::invalid_argument(c + "::P2 must be 3x4 CV_64F");
        if (Q.empty() || Q.rows != 4 || Q.cols != 4 || Q.type() != CV_64F)
            throw std::invalid_argument(c + "::Q must be 4x4 CV_64F");
        if (imageSize.width <= 0 || imageSize.height <= 0)
            throw std::invalid_argument(c + "::imageSize must be positive");
    }
};

// ---------------------------------------------------------------------------
// 温度口径：厂家现役口径 61 档（22.5℃ ±15℃ / 0.5℃；cte 2.36e-5 与厂家同值）——
// 261128 并入主仓改定（沙盒原 25/±10/0.2 ⇒ 101 档，与现役部署文件不一致）
// ---------------------------------------------------------------------------
struct LaserTempSpec {
    double refTemp = 22.5;
    double cte = 23.6e-6;
    double rangeMin = -15.0;
    double rangeMax = 15.0;
    double step = 0.5;

    int tierCount() const {
        return static_cast<int>(std::floor((rangeMax - rangeMin) / step + 0.5)) + 1;
    }
};

// ---------------------------------------------------------------------------
// 激光链配置（R4A §2.5 laser/pjc/tempSpec 块＋L0 前段 factory 默认）
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// 实机帧跨姿态绑线参数/账目（261128；实现见 laser/line_binding.cpp）
// ---------------------------------------------------------------------------
struct BindParams {
    int minSegmentPoints = 30;      // 进绑定的线段最少点数
    // —— 左右配对（板平面判据；沙盒 laser_lines_extract.py pair_eval 同口径）——
    double planeInlierMm = 2.0;     // 板平面内点门限：|n·(X−p0)| < 2mm（配对判据＋重建点滤波）
    double pairMinInlierRatio = 0.8;// 配对接受：内点率 ≥ 80%
    int pairMinInliers = 20;        // 配对接受：内点数 ≥ 20
    double pairMinDepthMm = 150.0;  // 视差上限换算的深度下限（视差下限恒 20px）
    int pairRowTol = 1;             // 同行容差（栅格行）
    int minLinesForFit = 2;         // PJC 至少的物理线数（单线定不了光心——不出该组标定）
    int sampleCount = 40;           // 每线段中段等距重采样点数（RANSAC 用）
    double midFraction = 0.5;       // 只取线段中段（T/V 为大半径圆弧，中段可近似直线）
    int minPoses = 4;               // 一个物理面至少覆盖的姿态数
    double clusterGapPx = 10.0;     // 261129 两阶段②：按现役曲线距离聚类的间隙阈（px；相邻线 ~31px）
    // 261130 迹线聚类（clusterSegmentsByTrace）：光面是曲面（各线在虚拟像面的切线角随 v 变 ~7°），直线先验
    // 只能覆盖线的中段；剩余段按"相对邻近已绑线的局部横向偏移"定位。
    double clusterNearPx = 3.0;     // 离某参考线迹线 ≤ 此值的剩余段回收进该线（同线端段，px）
    double clusterMinNewPx = 15.0;  // 离两侧参考线都 < 此值的段＝同线偏差段（非新线），作废
    double clusterMergePx = 3.0;    // v 覆盖窄的参考线若整体落在新线迹线 ≤ 此值内 → 同一物理线，并入新线
    // 261129 离群站剔除：站残差（各段到本线拟合曲线 |Sampson| 中位 → 站内中位）>
    // max(rejectPoseFactor×全体中位, rejectPoseFloorPx) 的站剔除后重解（最多 2 轮；须残差改善）
    double rejectPoseFactor = 2.0;
    double rejectPoseFloorPx = 0.08;
    int ransacIters = 3000;         // 每个平面的采样次数
    double inlierRmsMm = 0.8;       // 线段内点判据：点到平面距离 RMS
    double inlierMaxMm = 3.0;       // 线段内点判据：最大（容忍弧端个别坏点）
    double mergeAngleDeg = 1.5;     // 碎片合并：法向夹角下限
    double mergeGapMm = 1.5;        // 碎片合并：平面间距
    int reliablePoses = 12;         // 格点间距估计用的"可靠平面"姿态数门
    uint64_t seed = 11;
};

struct BindReport {
    int segmentsIn = 0, lines = 0, unassigned = 0, rejected = 0;
    // 261129 先验引导绑定账目
    int priorAssigned = 0;           // 归属到现役曲线的线段数
    int priorLines = 0;              // 由现役曲线成线的物理线数
    int newLines = 0;                // 剩余段 RANSAC 新增的物理线数
    int traceRecycled = 0;           // 261130 迹线聚类：回收进参考线的剩余段数（同线端段）
    int traceDissolved = 0;          // 261130 迹线聚类：被解散（可疑窄覆盖/并入新线）的参考线数
    double fanStepDeg = 0.0;        // 相邻物理线法向夹角中位数（规则扇形；0＝可靠线不足）
};

// ---------------------------------------------------------------------------
// 激光链配置（R4A §2.5 laser/pjc/tempSpec 块＋L0 前段 factory 默认）
// ---------------------------------------------------------------------------
struct LaserChainConfig {
    // ---- L0 前段（4-1..4-4）----
    // 注：掩膜阈值/腐蚀核为合成线宽适配口径（台架 σ_w∈[0.8,1.5]px 线宽 3~6px；
    //     算子结构体默认 threshold=80/erode=5 会把 <5px 宽的线整体腐蚀掉，
    //     台架档取 40/3/3——真机轮按实际线宽重定档，见 M4 报告）。
    int maskThreshold = 40;
    int maskErodeSize = 3;
    int maskDilateSize = 3;
    int minArea = 100;
    int maxArea = 100000;
    int maxLabels = 256;
    float stegerSigma = 1.5f;        // factory 默认
    float stegerLowThreshold = 2.0f; // factory 默认
    // 4-4 引擎（R6批3，对齐 factory v3 主链）：
    //   Fast=factory 主程序在用 StegerExtractorFast（默认）；
    //   Old =factory retired 版 StegerExtractorCUDA（renormalize 修复版，回退臂）；
    //   Local=沙盒 CPU 等效实现 stegerLocal（双精度参照/排障臂）。
    // 历史注记：旧拷贝 #12 的 w_sum 除零缺陷（g'/g'' 核权重和≈0，理想线 0 出点，
    //   probe_steger.cpp 实证）已在 factory retired/fast 两版修复（g 核归一、
    //   导数核不除 w_sum），本字段替代原 useOperatorSteger。
    enum class StegerEngine { Fast, Local, Old };
    StegerEngine stegerEngine = StegerEngine::Fast;
    // 261129 前端口径：ScanChain＝扫描链现役（fivechain）同款——LaserMarkingSeparationCUDA 宽度域
    // 分离（激光细 4~7px／标记点 ~35px，阈值 150）→ 激光掩膜连通域标签（不做扫描列过滤）→
    // StegerExtractorFast σ=4——与扫描时同一中心定义（标定/扫描口径不一致会直接带偏重建）。
    // Legacy＝沙盒合成帧口径（mask 80/60＋腐蚀 3＋σ=1.5＋laser_label 扫描列过滤）：标定帧斜向
    // 扇形不穿过扫描列的段被整个丢弃（实测 25 线只出 12 段），仅留作对照臂。
    // 261129 实测：分离算子（扫描口径）在标定帧（0.4ms 曝光）右图上每隔一条掩膜碎裂/丢失（内部
    // top-hat/差分对这种条纹形态失效，与 laserKillSize 无关）。故默认改为 ScanThreshold：
    //   阈值 sepThreshold 取条纹核心（饱和；圆点 60~160 多数在下）→ 圆点盘扣除（标记相位圆心＋
    //   标记帧饱和圆斑半径＋dotExcludePadPx）→ Steger 扫描口径（σ/低阈/线宽/去重同 fivechain）。
    //   中心定义与扫描链一致；只换「哪些像素算激光」的规则，且透明可查。ScanChain＝分离算子（对照）。
    enum class Frontend { ScanThreshold, ScanChain, Legacy };
    Frontend frontend = Frontend::ScanThreshold;
    int dotExcludePadPx = 4;         // 圆点盘扣除边距（px）
    // ScanChain 参数来源：scanOperatorsJson（扫描链算子配置，如 config/fivechain_operators.json 的
    // operators.mask_separation / operators.steger_fast 节）可读则用之，否则用下列快照（261129 现役值）
    std::string scanOperatorsJson;
    bool scanParamsFromJson = true;   // false＝不读配置，沿用/覆盖下列字段（诊断覆盖用）
    int sepThreshold = 150, sepNoiseErodeSize = 3, sepLaserKillSize = 9, sepMarkerKillSize = 37;
    int sepLaserEdgeDilateSize = 9, sepMarkingEdgeDilateSize = 7, sepKernelShape = 1;
    int sepThresholdSide[2] = {150, 80};   // 261129 按侧阈值（0=左 1=右；<0＝沿用 sepThreshold）。右相机看激光线明显
    // 偏暗：远站 V 帧 ≥150 像素右 0.14% vs 左 0.88%，但 ≥60 的右 1.95% vs 左 2.50%——线在、只是没到 150。
    // 左右共用 150 会切掉右图外缘线（厂家 V#25 右图全站 0 点→无左右配对→该线丢失）和远站线（站 22~24
    // 右图仅 42~1964 点 vs 左 8600~9300）。定值 261129（会话 153431 实测）：左 150（饱和核心，与扫描链
    // 同）/ 右 80——右 80 时远站右图点数与左图持平（站 24 V 9243 vs 8643），V 组由 24 线恢复为 25 线
    //（厂家 #25 全对上），T/V/D 残差不变。环境变量 CALIB_SEP_THRESHOLD_SIDE="左,右" 可临时覆盖。
    // ⚠ 扫描链（fivechain mask_separation）261201 起有自适应阈值选项（adaptiveThreshold；261202 人工决定默认开，生产 config
    //    开启已批准——261206 勘误：此处原写「默认关；开启须人工批准」是 261201 初版口径）——开启后两条链同源：GPU 例程与本链
    //    CPU 孪生共用 common/adaptive_threshold.h，同帧 T 逐位同。
    // 261201 自适应阈值（设计 docs/plans/2026-12-01-激光分离阈值自适应-design.md §5.2，已批准）：默认开——
    // 每帧每侧按「定点高斯 2×2 子采样直方图 → P50/P99.9 → 公式」算阈值，替代上面的按侧定值 150/80；
    // sepAdaptive=false 时沿用 sepThresholdSide/sepThreshold（对照臂）。参数取扫描链配置 operators.mask_separation
    // 的 adaptive* 键（applyScanOperatorJson），缺省为设计初值；标定链恒 emaAlpha=1（无状态：每站每相位只几帧，
    // 站间亮度差是真实差异不是噪声，跨站平滑会拖尾）。
    bool sepAdaptive = true;
    AdaptiveThresholdParams sepAdaptiveParams;   // enabled 字段无意义（开关＝sepAdaptive）；emaAlpha 强制 1
    // 261206 分块局部阈值：gridX/gridY/marginCref 随 sepAdaptiveParams 从扫描链配置同源读入（B5 同参）；
    // gridX·gridY>1 时 extractScan 走 computeAdaptiveThresholdFieldHost（逐像素阈值，与扫描链分块核同一取值函数）
    int sepLaserKillSizeSide[2] = {-1, -1};   // 诊断：按侧覆盖 laserKillSize（<0＝用 sepLaserKillSize；0＝左 1＝右）
    float stegerSigmaScan = 4.0f, stegerLowThresholdScan = 0.5f, stegerMaxLineWidth = 16.0f;
    int stegerDedupMode = 1;
    // 261129 先验引导绑定：现役激光档（T=laser_calib.json，V=laser_calib_right_skew.json；空＝无先验，
    // 纯 RANSAC）。段的 3D 点经 toPrior＝R1_现役·R1_本链ᵀ 变到现役矫正左相机系后与现役曲线比对，
    // 最近曲线距离中位 ≤ priorTolPx 且与次近相差 ≥ priorAmbigPx 才归属；其余段走 RANSAC。
    std::string priorLaserJson[4];
    cv::Mat priorR1;                 // 现役相机档 rectify.R1（3×3 CV_64F；空＝与本链同系）
    double priorTolPx = 6.0;          // 现役曲线 31px 外才是别的线；3~6px 多为同线段的姿态偏差
    double priorAmbigPx = 1.5;
    // 261129 预期线数约束（按组名；0/缺省＝不约束）：无先验走 RANSAC 的组会混入杂线——实测 D 组
    // 12 线＝7 强线（4.5k~10k 点）＋同线被切成的第二段（相距 0.7px）＋离强线 ~7px 的弱杂线
    //（点数仅强线 8%）＋最左一对倾斜杂线。处理：各线点投影到虚拟像面做 TLS 直线，按点数降序，
    // 离更强线距离中位 ≤ lineMergeTolPx 者并入，否则自成一线；保留最强 N 条，其余丢弃（杂线
    // 不并入以免带偏）。T/V 不约束（线数由先验/聚类决定；缺线须从采集端补）。
    std::map<std::string, int> expectedLines = {{"D", 7}, {"C", 1}};
    double lineMergeTolPx = 2.0;
    // ---- L2 后段（4-5..4-8）----
    // 极线栅格行距：0.67＝扫描链现役口径（config/fivechain_operators.json 的
    // epipolar_row_step=0.67，现役 CMTT 表头同值）——标定链与扫描链须同栅格，温表才对得上。
    // 261128 并入主仓改定（沙盒 0.5）
    float epipolarRowStep = 0.67f;
    // 4-6 引擎：恒 Dual（EpipolarInterpDualCuda，Labeled 模式；主程序在用版本）。
    // 261128 并入主仓：沙盒的 Old 回退臂（retired 版 EpipolarInterpCuda）砍除——主仓里新旧
    // 两个极线算子头同文件包含会类型重定义，且旧参数结构接口已变。
    float depthMin = 100.0f;         // A-02 深度过滤窗（视差窗由此换算）
    float depthMax = 1000.0f;
    // ---- L3 PJC ----
    cv::Vec3d initialT{80.0, 3.0, 3.0};  // mm（R4A §2.5 pjc.initialT）
    // ---- L4 5-3 ----
    LaserTempSpec tempSpec;
    // —— 实机帧源绑定参数（261128；几何绑线替代 x 序名次绑定）——
    BindParams bind;
    // ---- e2e 激光链路径（R6批7；261128 并入主仓：合成渲染/真值捷径两臂不入库，
    //    下列 render*/useTruthShortcut 字段保留占位不消费）----
    // true（默认）=真值 3D 点直入 PJC（M6 口径）；false=渲染单管帧→L0→L2 图像级
    // 全链（蓝本阶段 4 口径；链已实现且 m4 手工完美参数下全档绿——h-c22 σ_w
    // 0.8/1.0/1.5＋parity，steger_fast/dual/undistort 新内核经 m4 全链验证）。
    // 【R6批7 挂账】e2e 真标定参数下图像级链有 ~4% z 系统偏（对照实验链式定位：
    // 真值 3D 点喂 PJC rms=0.0000 完美｜真值投影点直喂 Reconstruct 同偏——
    // Frontend 无罪｜根因=标定输出参数组（cx_R 残差 ~1px 等）与渲染真值参数组
    // 的失配在双目三角化复合放大（焦距缩放 1838→1807 传导视差 −1.7%），
    // PJC 残差 268px 非刚体分布放大所致）。需专门轮次做参数闭环研究后切换
    // 默认；非本次替换引入的回归（裸调标定时代同级残差，捷径臂从未暴露）。
    bool useTruthShortcut = true;
    int renderTubeCount = 8;
    uint64_t renderSeed = 42;
    double renderSigmaGray = 0.0;  // e2e 基线无噪；扰动用例注入
    // ---- 261123 实机激光帧源（默认 Synthetic=渲染/捷径；Real=消费视图携带的
    //      p1~p5 采集帧——按前端 labels 分线逐线 Reconstruct，lineId=(相位,相位内
    //      x 序) 跨站绑定；env CALIB_LASER_REAL=1 开）----
    enum class Source { Synthetic, Real };
    Source source = Source::Synthetic;
    // 261123 PJC 每线最少姿势数（实机 x 序绑定碎片化时放宽；算子下限 3）
    int pjcMinPoses = 5;
    // 261129 F8 右目残差项（算子 Phase B）：人工批准启用——厂家现役 T/V 两档 rightTermUsed=true
    // 同口径，且可约束扇形公共轴（弱轴）方向的光心。算子默认（enableRightTerm=false）不动，仅本链
    // 包装层按此开关置位；仅 baseline>0 时生效（projector_joint_calib AGENTS 禁令）。
    bool pjcRightTerm = true;
    // 261130 发射曲线模型：false（默认）＝各线曲线为"沿 TLS 主方向的抛物线"（光心取 PJC；见 laser_bridge
    // refitParabolic 注释）；true＝旧的"曲线取直"（过光心平面），仅作对照。实测光面是曲面且左图射线掠射，
    // 取直后温表与厂家表同 (xL,row,lid) 的 uR 差中位 35px（T）/27px（V）——取直表不可用于匹配。
    bool straightenCurves = false;
    // ---- 4-4b 板范围门控（v2.5 流程；默认关——env CALIB_BOARD_GATE=1 开）----
    // 门控对象是激光帧 steger 出点 ⇒ 真值捷径臂无帧可裁：boardGate=true 时
    // 强制走图像级全链（RunLaserChainFromPoses 内生效）。
    // marker 帧来源＝CameraViewData::markerGrayL/R（循环首帧标记点图，与相机链
    // 检测同源同帧）；K0＝阶段0 初始内参（makeBoardRegion 理想像面路线）。
    bool boardGate = false;
    double boardGateMarginMm = 7.5;  // 板范围外扩边距（pitch/2 口径）
    int boardGateMinAreaPx = 20;     // numberBoard 斑块面积下限
};

// ---------------------------------------------------------------------------
// A-02 视差窗运行时换算 + PJC f/主点←P1 派生（实现在 laser_chain.cpp）
// ---------------------------------------------------------------------------
// baseline = |P2(0,3)| / fx(P1)（mm）
double baselineMmFromP(const cv::Mat& P1, const cv::Mat& P2);
// max_disparity = fx(P1) · baseline / depthMin（px；min_disparity=0 恒定）
double maxDisparityFromDepth(const cv::Mat& P1, const cv::Mat& P2, double depthMin);
// PJC 焦距/主点从 P1 3×3 派生（X-2：消费端注释自证；fyOut 可空）
double pjcFocalFromP1(const cv::Mat& P1, double* fyOut = nullptr);
cv::Point2d pjcPrincipalFromP1(const cv::Mat& P1);

}  // namespace laser
}  // namespace calib
