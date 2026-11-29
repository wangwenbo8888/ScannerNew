// 261128 并入自沙盒 sandbox/sandbox_client_calib/src/camera/intrinsic_solver.h（客户端标定计算链并入主仓 09：
// 算法与沙盒一致，仅 include 路径/命名空间适配。此后以主仓为准——沙盒 C++ 计算链冻结）
// =============================================================================
// intrinsic_solver.h -- B2 内参迭代（R4A §2.2-B2 / §3.3 迭代编排 / §4.1 剔除重入）
//
// 迭代顺序（F-ECC-02）：B2a calibrateCamera（A-04 纯 calibrateCamera，useRO=false）
//   → B2b 偏心补偿（≤2 轮，|Δfx|<convergeFxPx=0.05px 绝对 且 |Δcx|+|Δcy|<0.05px 停）
//   → calibrateCamera →（可选再一轮 B2b）；B2c 边缘重拟合默认关（实验开关）。
// B2d per-view 剔除重入：残差>max(3×全体中位数,0.5px) 剔；每轮 ≤2；剔除后 <minViews
//   停止＋Degraded；接口契约（F-RISK-4）：视图剔除同步剔除下轮补偿所用 rvecs/tvecs。
// 板点单源（S-2）：temperature_coeff=0、plate_temp=20（膨胀显式关）；物点钉死。
// =============================================================================
#pragma once

#include "camera_types.h"
#include "eccentricity_compensate.h"

#include <opencv2/core.hpp>

#include <memory>
#include <string>
#include <vector>

namespace calib {

class IntrinsicCalibCPU;      // F#1 拷贝算子（operators/）
struct MonocularCalibResult;  // 其结果类型

namespace camera {

struct SolverParams {
    // 内参入口（A-04）
    bool useRO = false;                 // 恒 false（纯 calibrateCamera，物点钉死）
    int calibFlags = 0;                 // 可注入 CALIB_USE_INTRINSIC_GUESS（D-D34 扰动档）
    bool haveInitialGuess = false;      // true 时以 initialK/initialD 为初值
    cv::Matx33d initialK;               // initialParams K（D-D34 扰动注入位）
    std::vector<double> initialD;
    // 偏心补偿（B2b）
    bool eccentricityEnabled = true;
    int maxEccRounds = 2;               // ≤2 轮
    double convergeFxPx = 0.05;         // 绝对 px（R4C §1.5 config 单源）
    // B2c 边缘重拟合（默认关、实验开关；开须证净收益）
    bool edgeRefitEnabled = false;
    // per-view 剔除（B2d / §4.1，R4C §1.5 perViewReject 中位数式）
    bool perViewRejectEnabled = true;
    double rejectMedianFactor = 3.0;
    double rejectFloorPx = 0.5;
    int maxRejectPerRound = 2;
    int minViews = 8;
    // 图像尺寸
    cv::Size imageSize{2048, 1536};
    // 其他
    bool useAMS = true;
};

struct SolverDiag {
    int eccRounds = 0;
    bool converged = false;             // 补偿收敛（未达上限轮数即停）
    std::vector<double> fxPerRound;     // 每轮后 fx（含 B2a 轮 0）
    std::vector<double> deltaFxPerRound;
    std::vector<double> deltaCPerRound; // |Δcx|+|Δcy|
    EccStats lastEccStats;
    std::vector<int> viewsCompensated;  // N-U09④：实际参与补偿的视图索引（=存活集）
    int rejectRounds = 0;
    std::vector<int> rejectedViews;     // 累计剔除（原始视图索引）
};

struct SolverResult {
    bool success = false;
    std::string message;
    int qualityFlag = 0;  // 0=Normal 1=Degraded 2=Warning（简化三值）
    cv::Mat K, D;
    std::vector<cv::Mat> rvecs, tvecs;   // 存活视图位姿（与 viewIds 对齐）
    std::vector<int> viewIds;            // 存活视图原始索引
    double rms = 0.0;
    std::vector<double> perViewErrors;   // 与 viewIds 对齐
    SolverDiag diag;
};

class IntrinsicSolver {
public:
    IntrinsicSolver(BoardDef board, SolverParams p = {});

    // views：每姿态行主序观测（cols×rows 点；NaN 点由调用方先行整姿态剔除）
    SolverResult solve(const std::vector<std::vector<cv::Point2f>>& views);

    const BoardDef& board() const { return board_; }
    const SolverParams& params() const { return p_; }

private:
    BoardDef board_;
    SolverParams p_;
};

}  // namespace camera
}  // namespace calib
