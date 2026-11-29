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

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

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
