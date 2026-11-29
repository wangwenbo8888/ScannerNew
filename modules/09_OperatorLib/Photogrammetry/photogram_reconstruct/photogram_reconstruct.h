#pragma once
// photogram_reconstruct.h —— 编码点像点 → 标志点场（重建算子公开面）
//
// 驱动流程＝沙盒编码点认证管线（recon_v2 / recon_main / optimize_v3 阶段A+B）的
// C++ 装配层重表达，数学内核消费本目录五件套（Orientation/Solver/IntersectionScale/
// Num/Rng），消费方只经本头文件进入（内核围栏，见模块说明与交接.md）：
//   1 去畸变（Brown 反解 30 轮迭代 → F0=(FX+FY)/2 中心帧，去畸变中心＝(W/2,H/2)）
//   2 连续窗口选片（窗口内观测数最大；N=190 时全选）
//   3 增量定向（初始对按公共编码数排序试对＋相对定向 rms<10 → 逐片 resectionRobust
//     (rms<20) → 交会新点 → 每 5 片 mini-BBA）
//   4 全局 BBA（LM 50 轮）＋ 3 轮粗差降权（thr=max(3×median,2.0px)，权重 1e-10）
//   5 双距离最小二乘定尺 s=Σ(t·d)/Σ(d²)（点/摄站同乘）
//   6 标尺约束 BBA（sigma 阶梯收紧，PASS 即停；约束行＝距离残差×雅可比）
//   7 分级 A(≥10 视角且逐点 rms≤0.5px)/B(≥6 且 ≤0.8)/C
//
// 认证内参（config/camera_calib_1688.json intrinsic.left，22.5°C 参考值）当前为
// 默认常量；config 化（温度表/标尺注册表）见 Task 8。
#include "../photogram_types.h"
#include <vector>

namespace calib {

struct ReconstructParams {
    int    windowN = 190;         // 选片窗口
    // sigma 阶梯（认证 v3/v5b 同款 11 级同伦：弱约束起步、逐级收紧——末三级
    // 才真正强制距离；原截短 {0.5,0.1,0.05,0.01} 缺失强制尾段，收敛网不动）
    double sigmaLadder[11] = {2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.02,
                              0.01, 0.005, 0.002, 0.001};
    int    rejectRounds = 3;
};

/// 编码点像点 → 标志点场（含标尺约束阶梯）。coded 至少含标尺 ID 的观测。
/// 失败（定向不成网等）→ converged=false（点场/位姿为空或部分结果）。
PhotogramResult photogramReconstruct(const std::vector<ImageObservation>& coded,
                                     const std::vector<ScaleBarCfg>& scaleBars,
                                     const ReconstructParams& p = {});

/// 稠密网（Task 5b）：编码管线建网 → 未编码轨迹入网（单应匹配＋模型化指派）
/// → 大网 BBA＋剔除 → 定尺＋约束阶梯 → 逐点分级。
/// uncoded 为检测的未编码观测（原始像素，内部去畸变）；minViews 指派保留门。
PhotogramResult photogramReconstructDense(const std::vector<ImageObservation>& coded,
                                          const std::vector<ImageObservation>& uncoded,
                                          const std::vector<ScaleBarCfg>& scaleBars,
                                          const ReconstructParams& p = {},
                                          int minTrackViews = 6);

} // namespace calib
