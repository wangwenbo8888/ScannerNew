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
// 坐标系口径（261129 修正）：PJC 输出 projectorT 在【矫正左相机系】；本表按算子库约定同用矫正左系、
// 不作变换——TempParamInterpolator（CMTT 生成）把 v2l.T 直取为 virtualT，与 P1/P2 的 f/主点/基线
// 同系；黄金测试与 07 旧链 LaserChain 均为 pjc.projectorT 直灌，厂家文件首档 T≈projectorT 可证。
// 历史教训：沙盒期曾先转到原始左系再建表，致 CMTT 生成器光心偏 ~4.7mm（表相对 PJC 直线偏移
// 0.07~1.5px）——勿再引入任何坐标系转换。
// （原"同口径用原始左系、先 ProjectorTToLeftFrame 变换"的做法已撤销。）
// =============================================================================
#pragma once

#include "laser_params.h"
#include "laser_extrinsic_compensate_cpu.h"

#include <opencv2/core.hpp>

namespace calib {
namespace laser {

// （261129 删除）原 ProjectorTToLeftFrame（矫正左系→原始左系）：使 CMTT 光心偏 4.7mm，勿再引入。

struct LaserExtrinsicTable {
    LaserExtrinsicCompensateCPUResult result;  // v2l/v2r 双表（101 档）
    cv::Vec3d v2lT;                            // 参考档 = projectorTRect
    cv::Vec3d v2rT;                            // 参考档 = R·projectorTRect + T（与 07 旧链同式）
};

// L4（5-3）：projectorTRect 为矫正左系表达（= pjc.projectorT，不转换）；档数=spec.tierCount()（默认 101，
// 相机链同源口径；≠101 由上层记 Degraded）。R/T 取 LaserStereoParams 的立体外参。
LaserExtrinsicTable BuildLaserExtrinsicTempTable(const cv::Vec3d& projectorTRect,
                                                 const LaserStereoParams& sp,
                                                 const LaserTempSpec& spec);

}  // namespace laser
}  // namespace calib
