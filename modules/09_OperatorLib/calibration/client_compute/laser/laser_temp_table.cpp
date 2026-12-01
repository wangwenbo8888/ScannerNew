// 261128 并入自沙盒 sandbox/sandbox_client_calib/src/laser/laser_temp_table.cpp（客户端标定计算链并入主仓 09：
// 算法与沙盒一致，仅 include 路径/命名空间适配。此后以主仓为准——沙盒 C++ 计算链冻结）
// =============================================================================
// laser_temp_table.cpp -- L4（5-3）激光外参温度表实现
// =============================================================================
#include "laser_temp_table.h"

namespace calib {
namespace laser {

// 261129：原 ProjectorTToLeftFrame（矫正左系→原始左系）已删除——它让 CMTT 生成器拿到偏 4.7mm 的
// 光心（见头文件坐标系口径）。本表全程矫正左系，projectorTRect 即 pjc.projectorT。
LaserExtrinsicTable BuildLaserExtrinsicTempTable(const cv::Vec3d& projectorTRect,
                                                 const LaserStereoParams& sp,
                                                 const LaserTempSpec& spec) {
    LaserExtrinsicTable tab;
    tab.v2lT = projectorTRect;

    // v2l = (I, projectorT)；v2r = (stereoR, stereoR·projectorT + stereoT)
    cv::Matx33d Rst;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) Rst(r, c) = sp.R.at<double>(r, c);
    const cv::Vec3d st(sp.T.at<double>(0), sp.T.at<double>(1), sp.T.at<double>(2));
    tab.v2rT = Rst * projectorTRect + st;

    CameraExtrinsics v2l;
    v2l.R[0] = v2l.R[4] = v2l.R[8] = 1.0;  // 其余默认 0（I）
    for (int i = 0; i < 3; ++i) v2l.T[i] = tab.v2lT(i);
    v2l.referenceTemp = spec.refTemp;

    CameraExtrinsics v2r;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) v2r.R[r * 3 + c] = Rst(r, c);
    for (int i = 0; i < 3; ++i) v2r.T[i] = tab.v2rT(i);
    v2r.referenceTemp = spec.refTemp;

    LaserExtrinsicCompensateCPUParams p;
    p.cte = spec.cte;
    p.tempStep = spec.step;
    p.tempRangeMin = spec.rangeMin;
    p.tempRangeMax = spec.rangeMax;

    LaserExtrinsicCompensateCPU op(p);
    tab.result = op.Execute(v2l, v2r);  // 内部对两组外参分别调 02 算子（仅 T 缩放、R 不变）
    return tab;
}

}  // namespace laser
}  // namespace calib
