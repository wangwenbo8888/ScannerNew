// 261128 并入自沙盒 sandbox/sandbox_client_calib/src/camera/dot_grid_mapper.h（客户端标定计算链并入主仓 09：
// 算法与沙盒一致，仅 include 路径/命名空间适配。此后以主仓为准——沙盒 C++ 计算链冻结）
// =============================================================================
// dot_grid_mapper.h -- B1 网格拓扑对应（R4A §3.2，A-01 全面改写版）
//
// 职责：无序圆点中心 → 行主序物点一一对应。主判据=候选 PnP 姿态 roll 对照
//       会话目标表（score=angle(R_k,R_target)）；平面 RMS 降级为 L/R 指派一致性
//       辅助诊断（不 gating）；手性检查删除（det=+1 真旋转恒过=死代码）。
// 会话级：首个通过姿态锁定约定 g₀；后续姿态 rotId 须一致，不一致→g₀ 强制重排。
//
// 规范不变量（F-GRID-01）：完整网格全局旋转错指派不改变 K/D/R/T/Q（B 段不变量）；
//       消歧防的是「会话内约定混用」与 A 段语义错位。
// =============================================================================
#pragma once

#include "camera_types.h"

#include <string>
#include <vector>

namespace calib {
namespace camera {

// 姿态级拒绝原因码（N-U11：显式拒绝，不得静默错排）
enum class GridRejectReason {
    None = 0,        // 通过
    TooFewPoints,    // 点数 < 12 无法估格基
    PitchMismatch,   // 间距估计与板定义不符（粗尺度错档）
    OffGrid,         // 离格点（含 N-U11 离格插入点/行列滑移，指派残差>0.3 pitch）
    DuplicateCell,   // 复制点/同格双点
    Ambiguous,       // margin < 30°（并列无法消歧）或目标表未注入
    AllDimFiltered,  // 四候选全被维度过滤（观测网格形状与板不符）
    Incomplete,      // fillRatio<1.0（含缺点/截断→空洞化；不进 B2）
    LowFill,         // fillRatio < fillRatioMin(0.90) → 姿态剔除
    TargetInconsistent  // 指派与目标表不一致（score>45°：陈旧目标/装反板/δ 漂移）
};

const char* gridRejectReasonName(GridRejectReason r);

struct GridMapResult {
    bool ok = false;               // ok=true ⇔ 完整检出（fillRatio==1.0）且消歧通过
    GridRejectReason reason = GridRejectReason::None;
    int rotId = -1;                // 消歧旋转 k*（0..3，board 面内 90°×k）
    double scoreDeg = -1.0;        // 最优候选 score=angle(R_k,R_target)
    double marginDeg = -1.0;       // 次优−最优（维度过滤后候选集）
    double pitchEstMm = 0.0;
    double fillRatio = 0.0;
    bool conventionChecked = true;   // rotId 与 g₀ 一致（或经 g₀ 强制重排）
    bool forcedByConvention = false;// 曾发生 g₀ 强制重排
    double planeRmsPx = -1.0;        // L/R 一致性辅助诊断（链层填入；-1=未算）
    double assignResidMaxPitch = 0.0;  // 最大指派残差（pitch 单位，诊断）
    std::vector<double> scores;      // 4 候选 score（NaN=被维度过滤）
    std::vector<cv::Point2f> ordered;  // 行主序 cols×rows（洞=NaN；ok 时全有效）
    std::vector<uchar> detected;       // 行主序检出掩码
    std::string message;
};

class DotGridMapper {
public:
    struct Params {
        double pitchTolPct = 0.05;     // 格基 pitch 校验 5%（§3.2-1）
        double assignTolPitch = 0.3;   // 指派容差 0.3×pitch（§3.2-2）
        double marginDeg = 30.0;       // 并列判据（§3.2-4）
        double fillRatioMin = 0.90;    // 姿态剔除阈（§2.2-B1）
    };

    DotGridMapper(BoardDef board, Params p = {});

    // 会话约定：g₀ = 指派偏移 δ（rotId − targetRotId, mod 4）——同一物理板在
    // 位姿 roll 变化下 rotId 随之变化，恒定的是相对目标的偏移（F-GRID-01 口径）
    bool hasConvention() const { return convention_ >= 0; }
    int convention() const { return convention_; }
    void setConvention(int deltaOffset) { convention_ = deltaOffset; }
    void clearConvention() { convention_ = -1; }

    // 单姿态映射（targets=会话目标表；targetHit=-1 时首姿态全表取 min）
    GridMapResult map(const std::vector<cv::Point2d>& centers,
                      const cv::Matx33d& K, const std::vector<double>& D,
                      const std::vector<TargetPose>& targets, int targetHit);

    // L/R 指派一致性（辅助 sanity，§3.2-5）：三角化后板面拟合 RMS。
    //   P1/P2 为 3×4 投影矩阵（左参考系），orderedL/R 须等长且同 convention。
    static double planeRmsLr(const std::vector<cv::Point2f>& orderedL,
                             const std::vector<cv::Point2f>& orderedR,
                             const cv::Matx34d& P1, const cv::Matx34d& P2);

    const BoardDef& board() const { return board_; }
    const Params& params() const { return p_; }

    // 诊断接口：PnP 候选姿态集合（平面二义性双解；测试侧对拍用）
    static std::vector<cv::Matx33d> debugPnpPoseCandidates(const std::vector<cv::Point3f>& obj,
                                                           const std::vector<cv::Point2f>& img,
                                                           const cv::Matx33d& K,
                                                           const std::vector<double>& D);

private:
    BoardDef board_;
    Params p_;
    int convention_ = -1;
};

}  // namespace camera
}  // namespace calib
