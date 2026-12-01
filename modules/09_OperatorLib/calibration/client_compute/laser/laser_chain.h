// 261128 并入自沙盒 sandbox/sandbox_client_calib/src/laser/laser_chain.h（客户端标定计算链并入主仓 09：
// 算法与沙盒一致，仅 include 路径/命名空间适配。此后以主仓为准——沙盒 C++ 计算链冻结）
// =============================================================================
// laser_chain.h -- M4 激光链编排（R4A §2.3 L0 前段 4-1..4-4 ＋ L2 后段 4-5..4-8）
//
// L0 前段（每姿势每管对 L/R；算子实例左右独立、全链共享一条 CUDA Stream）：
//   4-1 mask_extract → 4-2 ccl(region_analyze) → 4-3 laser_label → 4-4 steger
//   输出 host 亚像素中心点（原始畸变系）；跳管不 fail（空结果＋计数，归上层）
//
// L2 后段（单管一次调用，4-5..4-8）：
//   4-5 undistort_cuda（K/D/R/P 左右各持实例）→ 4-6 epipolar_interp（row_step=0.5、
//   lineIdCheck）→ 4-7 laser_match（视差窗运行时换算 A-02：min=0、
//   max=fx(P1)·baseline/depthMin）→ 4-8 laser_reconstruct（Q 三角化＋深度过滤窗
//   [depthMin,depthMax]=[100,1000]mm 参数化；W=Q[14]d+Q[15]≤0 剔除）
//   输出：矫正左相机系 3D 点（PosePointSet 形态，与 PJC 输入直接对接）
//
// 失败语义（R4A L0/L2）：空插值/零匹配→跳管；姿态点数<50→不进 PJC＋计数（上层）。
// =============================================================================
#pragma once

#include "laser_params.h"
#include "projector_joint_calib.h"  // calib::PosePointSet

#include <opencv2/core.hpp>
#include <opencv2/core/cuda.hpp>

#include <memory>
#include <string>
#include <vector>

namespace calib {
namespace laser {

// ---------------------------------------------------------------------------
// L0：单帧（单管单侧）前段输出
// ---------------------------------------------------------------------------
struct LaserFramePoints {
    bool ok = false;
    std::string message;
    int componentCount = 0;              // 4-2 连通域数（0=空帧，跳管）
    std::vector<cv::Point2f> points;     // 4-4 steger 亚像素中心（原始畸变系）
    std::vector<int> labels;             // 帧内线号（laser_label 1-indexed）
};

class LaserFrontend {
public:
    explicit LaserFrontend(const LaserChainConfig& cfg);
    ~LaserFrontend();
    LaserFrontend(const LaserFrontend&) = delete;
    LaserFrontend& operator=(const LaserFrontend&) = delete;

    // side: 0=左 / 1=右（各持独立算子实例组；gray 为 CV_8UC1 host 帧）
    // exclude（可选，CV_8U，非零＝从激光掩膜扣除——圆点盘）；仅 ScanThreshold/ScanChain 口径消费
    LaserFramePoints Extract(const cv::Mat& gray, int side, const cv::Mat& exclude = cv::Mat());

    void Destroy();

private:
    struct Impl;
    std::unique_ptr<Impl> pImpl_;
};

// ---------------------------------------------------------------------------
// L2：单管重建诊断（点数守恒/视差窗断言的账目来源，H-C22 消费）
// ---------------------------------------------------------------------------
struct TubeRebuildStats {
    int stegerL = 0;            // 前段左点数
    int stegerR = 0;            // 前段右点数
    int interpL = 0;            // 4-6 左插值点数
    int interpR = 0;            // 4-6 右插值点数
    int matched = 0;            // 4-7 匹配数
    int valid3d = 0;            // 4-8 过滤后点数（W>0 且 Z∈[depthMin,depthMax]）
    float maxDisparityUsed = 0; // 4-7 运行时换算传入值（A-02）
    float disparityMin = 0;     // 实测视差范围（matched 集，诊断/守恒断言）
    float disparityMax = 0;
    int legacyWindowDrop = 0;   // 视差>500px 的匹配数（旧固定窗 [0,500] 会误滤的账）
    int rowOverlap = 0;         // 双侧 0.5 行栅格交集（零匹配排障诊断）
    bool dbg = false;           // 排障开关（打印首批插值行/线号）
};

class LaserBackend {
public:
    LaserBackend(const LaserStereoParams& sp, const LaserChainConfig& cfg);
    ~LaserBackend();
    LaserBackend(const LaserBackend&) = delete;
    LaserBackend& operator=(const LaserBackend&) = delete;

    // 单管重建：输入左右原始系点集（任意顺序，内部按 y 排序满足 4-6 相邻性假设）
    // 输出矫正左相机系 3D 点（lineIds 全为 tubeId）；空/零匹配返回空集（跳管）
    PosePointSet Reconstruct(const std::vector<cv::Point2f>& ptsL,
                             const std::vector<cv::Point2f>& ptsR,
                             int tubeId, TubeRebuildStats* stats = nullptr);

    double maxDisparity() const;  // 4-7 视差窗（运行时换算值，编排外暴供断言）
    double baselineMm() const;    // |P2(0,3)|/fx(P1)

    void Destroy();

private:
    struct Impl;
    std::unique_ptr<Impl> pImpl_;
};

}  // namespace laser
}  // namespace calib
