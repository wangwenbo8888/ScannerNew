// station_gate.h -- 站位门控（客户端标定：纯逻辑，无设备/Qt 依赖）
//
// 链路：标记帧 → scal::numberBoard → cv::solvePnP（IPPE 双解＋时间锚点消歧）→ 单判据
// 容差判定 → 引导。261123 从沙盒 station_gate.h 精简——类型在 client_calib_types.h。
// 261128 同步沙盒最新版：PnP 平面二义性消歧、单判据容差（±8°/±15mm）、视界检查、
// JSON 站位表（config/client_stations.json）。
#pragma once
#include "client_calib_types.h"
#include "board_numbering.h"
#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace scal {

// ---------------------------------------------------------------------------
// 单帧门控。markerGray＝左相机标记帧（补光无激光）；失败返回 ok=false＋message，不抛异常。
// ---------------------------------------------------------------------------
GateReading gateStation(const cv::Mat& markerGray, const scal::BoardSpec& spec,
                        const StationTarget& target, const scal::CameraIntrinsics& K0,
                        const RectCtx& rect = RectCtx{});

// ---------------------------------------------------------------------------
// 连续稳定判定器（到站截获判据）：3/5 滑窗——灯切换过渡帧/瞬时检测失败不打断连击。
// 采集口径＝单判据 kCaptureTol*（与表盘绿/hint「可截获」同一标准）。线程不安全（单采集流使用）。
// ---------------------------------------------------------------------------
struct StationAcceptor {
    int need = 3;
    int window = 5;
    double captureTolMm = kCaptureTolMm;
    double captureTolDeg = kCaptureTolDeg;
    void reset() { for (int& v : hist_) v = 0; n_ = 0; idx_ = 0; }
    bool feed(const GateReading& r) {
        const bool hit = r.ok && std::abs(r.dDistMm) <= captureTolMm &&
                         std::abs(r.dYawDeg) <= captureTolDeg &&
                         std::abs(r.dPitchDeg) <= captureTolDeg;
        if (n_ < window) ++n_;
        hist_[idx_] = hit ? 1 : 0;
        idx_ = (idx_ + 1) % 5;
        if (!hit) return false;   // 触发帧必须达标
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
// 站位表构建（"file:<路径>"|"file"|"rigel24"|"t25"|"t25m"|"frontal"）＋可见性过滤
// ---------------------------------------------------------------------------
std::vector<StationTarget> buildStations(const char* kind, const scal::StereoRig& rig,
                                         const scal::BoardSpec& spec, int width,
                                         int height, std::vector<std::string>& skippedNotes);

}  // namespace scal
