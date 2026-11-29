// 261128 并入自沙盒 sandbox/sandbox_client_calib/src/laser/laser_temp_table.h（客户端标定计算链并入主仓 09：
// 算法与沙盒一致，仅 include 路径/命名空间适配。此后以主仓为准——沙盒 C++ 计算链冻结）
// =============================================================================
// laser_temp_table.h -- L4（5-3）激光外参温度表（R4A §2.3-L4，101 档）
//
// 推导（R4A §2.3-L4，virtual→L/R 外参刚体复合）：
//   v2l = (I, projectorT)                     ——虚拟相机与左相机同向
//   v2r = (stereoR, stereoR·projectorT + stereoT)   ——X_r=R·X_l+T 复合
// 逐温缩放（laser_extrinsic_compensate，F#19）：仅 T 缩放、R 不变
//   T(T)=T₀·(1+cte·ΔT)——CTE 假设支架形变沿 T 方向（F-LAS-03 模型近似注记）。
//
// 坐标系口径：PJC 输出 projectorT 在【矫正左相机系】；本表与 plane_map 消费链
// 同口径用【原始左系】——用 ProjectorTToLeftFrame（X_left=R1ᵀ·X_rect）先变换。
// =============================================================================
#pragma once

#include "laser_params.h"
#include "laser_extrinsic_compensate_cpu.h"

#include <opencv2/core.hpp>

namespace calib {
namespace laser {

// 矫正左系 → 原始左系（矫正左相机与原左相机同光心，仅差 R1 旋转）
cv::Vec3d ProjectorTToLeftFrame(const cv::Vec3d& projectorTRect, const cv::Mat& R1);

struct LaserExtrinsicTable {
    LaserExtrinsicCompensateCPUResult result;  // v2l/v2r 双表（101 档）
    cv::Vec3d v2lT;                            // 参考档 = projectorTLeft
    cv::Vec3d v2rT;                            // 参考档 = R·projectorTLeft + T
};

// L4（5-3）：projectorTLeft 为原始左系表达；档数=spec.tierCount()（默认 101，
// 相机链同源口径；≠101 由上层记 Degraded）。R/T 取 LaserStereoParams 的立体外参。
LaserExtrinsicTable BuildLaserExtrinsicTempTable(const cv::Vec3d& projectorTLeft,
                                                 const LaserStereoParams& sp,
                                                 const LaserTempSpec& spec);

}  // namespace laser
}  // namespace calib
