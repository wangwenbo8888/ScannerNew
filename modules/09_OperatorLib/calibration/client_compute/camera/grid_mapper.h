// 261128 并入自沙盒 sandbox/sandbox_client_calib/src/camera/grid_mapper.h（客户端标定计算链并入主仓 09：
// 算法与沙盒一致，仅 include 路径/命名空间适配。此后以主仓为准——沙盒 C++ 计算链冻结）
// grid_mapper.h -- M3 圆点网格拓扑对应 + A-01 消歧（roll 主判据；RMS/手性已按 F-GRID-01 删除）
#pragma once
#include <opencv2/core.hpp>
#include <string>
#include <vector>
#include "calibration/client/client_calib_types.h"

namespace scal {

struct GridMapResult {
    bool success = false;
    std::string reason;   // OK/DUPLICATE/OFFGRID/DIM_MISMATCH/MISSING_POINTS/EXTRA_POINTS/PNP_FAIL
    std::string message;
    std::vector<int> boardIdx;  // 每检测点 → BoardSpec::allDots() 行主序索引
    int rotId = -1;             // 选中的旋转变体 0/90/180/270
    bool ambiguous = false;     // 无 Rtarget → 按会话约定，标注依据不足
    std::vector<int> candidates;    // 维度过滤后候选
    std::vector<double> scoresDeg;  // 与 candidates 对齐（-1=洞位检查否决）
    double bestScoreDeg = -1, secondScoreDeg = -1;
    double planeRmsDeg = -1;    // 辅助诊断（不作判据，F-GRID-01）
};

// centers: 任意顺序的检测中心（原始畸变坐标）
// K0/dist0: 初始参数（PnP 评分用；扰动容忍由最近档间距保证）
// Rtarget: 该视图目标位姿旋转（左相机系）；null → 消歧依据不足
// sessionConvention: 会话约定 g0（0/90/180/270）；Rtarget 缺席时按此指派并标 ambiguous
// forceRotId: 测试钩子（≥0 强制变体；N-U10b⑤ 规范不变量断言用）
GridMapResult mapDotsToBoard(const std::vector<cv::Point2f>& centers,
                             const scal::BoardSpec& board,
                             const cv::Matx33d& K0, const cv::Mat& dist0,
                             const cv::Matx33d* Rtarget,
                             int sessionConvention = 0,
                             int forceRotId = -1,
                             int rotOffsetDeg = 0);  // 仅 0/180：叠加在选定变体上（不变量对拍用）

// 规范不变量辅助：两变体各自的重投影 RMS（应相等——完整网格旋转错指派不变量）
double variantReprojRms(const std::vector<cv::Point2f>& centers,
                        const scal::BoardSpec& board, int rotId,
                        const cv::Matx33d& K0, const cv::Mat& dist0);

// ---- 261121 Task B：锚点编号交叉匹配（numberBoard ID → 精确检测中心）----
// 对每个精确检测链中心（Zernike+ellipse）在 numberBoard 的 blob 质心中找最近邻，
// 距离 ≤ tolPx 才转移其 (col,row)（boardIdx=行主序格位索引）。
// 两链分工红线：blob 质心只提供编号，标定消费的仍是精确中心。
// 失败语义（success=false）：任一中心无近邻 / 格位重复指派——调用方拒绝该视图。
// meanDistPx（可选出参）：全中心最近邻平均距离（诊断）。
struct NumberingResult;  // board_numbering.h 前置声明（实现侧 include）
GridMapResult mapDotsToBoardByAnchor(const std::vector<cv::Point2f>& centers,
                                     const struct NumberingResult& numbered,
                                     const scal::BoardSpec& board,
                                     double tolPx, double* meanDistPx = nullptr);

// 261122 直通模式：numberBoard 编号即身份、blob 质心即中心（实机帧工厂椭圆链退化
// 时的回退——精度 ~0.2-0.5px，流程可用性优先；调用方 camera_chain 在交叉匹配
// 失败时启用并计数）。
GridMapResult mapDotsToBoardByNumbering(const struct NumberingResult& numbered,
                                        const scal::BoardSpec& board);

}  // namespace scal
