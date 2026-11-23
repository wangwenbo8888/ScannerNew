// station_gate.h -- 站位门控（真机采集：纯逻辑，无设备/Qt 依赖）
//
// 链路：标记帧 → scal::numberBoard → cv::solvePnP → 三项容差判定 → 引导。
// 261123 从沙盒 station_gate.h 精简——类型移入 client_calib_types.h。
// 姿态分解约定（v3c 方案 B 手持语义）见 client_calib_types.h 注释。
#pragma once
#include "client_calib_types.h"
#include "board_numbering.h"
#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace scal {

// ---------------------------------------------------------------------------
// 单帧门控
// ---------------------------------------------------------------------------
GateReading gateStation(const cv::Mat& markerGray, const scal::BoardSpec& spec,
                        const StationTarget& target, const scal::CameraIntrinsics& K0,
                        const RectCtx& rect = RectCtx{});

// ---------------------------------------------------------------------------
// 连续稳定判定器（到站截获判据）——双档容差
// ---------------------------------------------------------------------------
struct StationAcceptor {
    int need = 3;
    int window = 5;
    double captureTolMm = 8.0;
    double captureTolDeg = 4.0;
    void reset() { for (int& v : hist_) v = 0; n_ = 0; idx_ = 0; }
    bool feed(const GateReading& r) {
        const bool hit = r.ok && std::abs(r.dDistMm) <= captureTolMm &&
                         std::abs(r.dYawDeg) <= captureTolDeg &&
                         std::abs(r.dPitchDeg) <= captureTolDeg;
        if (n_ < window) ++n_;
        hist_[idx_] = hit ? 1 : 0;
        idx_ = (idx_ + 1) % 5;
        if (!hit) return false;
        int c = 0;
        for (int i = 0; i < n_; ++i) c += hist_[i];
        return c >= need;
    }
private:
    int hist_[5] = {0, 0, 0, 0, 0};
    int n_ = 0;
    int idx_ = 0;
};

// ---------------------------------------------------------------------------
// 站位表构建（"file:<路径>"|"file"|"rigel24"|"t25"|"t25m"|"frontal"）
// ---------------------------------------------------------------------------
std::vector<StationTarget> buildStations(const char* kind, const scal::StereoRig& rig,
                                          const scal::BoardSpec& spec, int width,
                                          int height, std::vector<std::string>& skippedNotes);

}  // namespace scal
