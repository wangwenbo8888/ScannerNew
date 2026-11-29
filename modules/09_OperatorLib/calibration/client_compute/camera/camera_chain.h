// 261128 并入自沙盒 sandbox/sandbox_client_calib/src/camera/camera_chain.h（客户端标定计算链并入主仓 09：
// 算法与沙盒一致，仅 include 路径/命名空间适配。此后以主仓为准——沙盒 C++ 计算链冻结）
// camera_chain.h -- M3 B 段相机链（圆点适配：映射→迭代偏心补偿→剔除→外参→矫正→温表×3）
#pragma once
#include <opencv2/core.hpp>
#include <string>
#include <vector>
#include "calibration/client/client_calib_types.h"
#include "grid_mapper.h"
#include "intrinsic_compensate_cpu.h"
#include "extrinsic_compensate_cpu.h"
#include "stereo_rectify_temp_table_cpu.h"

namespace scal {

struct CameraChainConfig {
    bool eccentricCompensation = true;   // E-E25 A/B 臂开关
    int maxEccIter = 3;
    double convergeFxPx = 0.05;
    double rejectFactor = 3.0;           // 逐姿态剔除：max(3×中位, floor)
    double rejectFloorPx = 0.5;
    int maxRejectRounds = 2;
    // 温表网格：厂家现役口径 61 档（22.5℃ ±15℃ / 0.5℃）——261128 并入主仓改定
    //（沙盒原 101 档@0.2℃，与现役部署文件不一致）
    double refTemp = 22.5, tempStep = 0.5, tempHalfRange = 15.0;
    double boardCte = 5e-6;              // 板膨胀（板点已补偿口径由调用方负责）
    cv::Size imageSize{2048, 1536};
    int minViews = 8;
    int sessionConvention = 0;
    int forceRotId = -1;                 // 测试钩子（N-U10b⑤ 不变量）
    int rotOffsetDeg = 0;                // 0/180：叠加在自动变体上（不变量对拍用）
    // R6批4：相机三件内核开关——true（默认）=factory #1/#2/#3（主程序在用），
    // false=回退原裸 OpenCV 路径（B3 剔除评分恒为裸调，非产物路径不随此开关）
    bool useFactoryKernels = true;
    // ---- 261121 Task B：锚点编号 ID 源（默认关；env CALIB_ANCHOR_ID=1 开）----
    // 开=per view per side numberBoard(markerGray) 五锚指纹 → 交叉匹配把 (col,row)
    // 转移给精确检测中心——替代 mapDotsToBoard(PnP+roll) 作 ID 源；
    // blob 质心只用于编号，绝不进标定（两链分工）。失败视图=拒绝+计数（不回退）。
    bool anchorIdEnabled = false;
    double anchorMatchTolPx = 3.0;  // 精确中心↔blob 质心最近邻匹配窗（px）
    // 261122 部分网格支持（实机帧边缘点常被裁 74-99/99）：>0 时逐视图按 L/R 共同
    // 编号交集进链（立体契约）；0=全板契约（R6批4 factory #1 原行为）。
    int minDotsPerView = 0;
    // 矫正缩放 α：1.0＝厂家口径（261128 实证——用厂家内外参 α=1 重做矫正，P1/R1 与厂家
    // rectify 逐位一致；沙盒原 0.0 使矫正焦距 2.6 倍于现役，扫描链温表/匹配表全部对不上）
    double rectAlpha = 1.0;
};

struct CameraViewData {
    int poseId = -1;
    std::vector<cv::Point2f> centersL, centersR;  // 检测中心（原始畸变坐标，任意序）
    cv::Matx33d Rtarget;                          // 目标位姿（左相机系）
    double temperature = 25.0;
    // 261121 Task A/B：循环首帧无激光标记点灰度图（CV_8UC1，与 centersL/R 同源同帧）。
    // 可选——缺省空时门控/锚点编号两特性均走旧路径（计数 fallback）。
    cv::Mat markerGrayL, markerGrayR;
    // 261123 实机激光路径：五态激光帧（p1_T..p5_E，CV_8UC1，左右各 5）。
    // 空＝该站激光数据缺席（实机源模式下跳过该站并计数）。
    cv::Mat laserGrayL[5], laserGrayR[5];
};

struct CameraChainOutput {
    bool success = false;
    std::string message;
    cv::Mat KL, DL, KR, DR, R, T, R1, R2, P1, P2, Q;
    cv::Rect roiL, roiR;
    double rmsL = 0, rmsR = 0, rmsStereo = 0, epipolarMean = 0, epipolarMax = 0;
    std::vector<int> usedViews, rejectedViews;
    std::vector<double> viewRms;        // 存活视图逐姿态 RMS（留存）
    int eccIters = 0;
    bool eccFallback = false;
    int mapFailViews = 0;
    int rotMismatchViews = 0;
    // ---- 261121 Task B 锚点 ID 账目（anchorIdEnabled=false 时恒 0/-1）----
    int anchorIdViews = 0;         // 锚点 ID 指派成功进链的视图数（双目侧都过）
    int anchorIdRejectViews = 0;   // numberBoard/交叉匹配失败被拒的视图数（拒绝不回退）
    int anchorIdFallbackViews = 0; // 开关开但缺 marker 帧回退 mapDotsToBoard 的视图数
    double anchorIdMatchPx = -1.0; // 交叉匹配最近邻平均距离（px；-1=未启用）
    int anchorDirectViews = 0;     // 261122 直通回退侧数（L/R 各计 1）
    std::vector<std::string> anchorRejectNotes;   // 261122 拒绝原因（排障账目）
    calib::IntrinsicCompensateCPUResult tempIntrinsic;
    calib::IntrinsicCompensateCPUResult tempIntrinsicR;   // 右相机内参温表（厂家档 intrinsicTempTableR）
    calib::ExtrinsicCompensateCPUResult tempExtrinsic;
    calib::StereoRectifyTempTableResult tempRectify;
    std::vector<cv::Mat> rvecsL, tvecsL, rvecsR, tvecsR;  // 存活视图（供 conic/PJC 复用）
};

CameraChainOutput runCameraChain(const std::vector<CameraViewData>& views,
                                 const scal::BoardSpec& board,
                                 const cv::Matx33d& K0L, const cv::Mat& D0L,
                                 const cv::Matx33d& K0R, const cv::Mat& D0R,
                                 const CameraChainConfig& cfg);

}  // namespace scal
