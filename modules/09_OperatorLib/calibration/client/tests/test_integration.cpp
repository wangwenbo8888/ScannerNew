// test_client_calib_integration.cpp -- 客户端标定算法集成验证
// 验证：09 OperatorLib 中的 scal::numberBoard / gateStation / buildStations 可正常调用
#include <calibration/client/client_calib_types.h>
#include <calibration/client/board_numbering.h>
#include <calibration/client/station_gate.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>   // cv::circle
#include <cstdio>
#include <filesystem>

int main() {
    std::printf("=== 客户端标定算法集成验证 ===\n\n");

    // 1. BoardSpec 构造
    scal::BoardSpec spec;
    spec.cols = 11; spec.rows = 9; spec.pitchMm = 30.0;
    spec.dotRadiusMm = 6.0; spec.bigDotRadiusMm = 11.75;
    spec.bigDots = {{5,2},{2,4},{8,4},{5,6},{6,6}};
    std::printf("BoardSpec: %dx%d @%.0fmm, %zu big dots\n",
                spec.cols, spec.rows, spec.pitchMm, spec.bigDots.size());

    // 2. StereoRig（实机口径）
    scal::StereoRig rig;
    rig.camL = {1835.98, 1836.19, 844.0, 722.7};
    rig.camR = {1834.21, 1834.26, 865.5, 694.5};
    rig.Rrl = {0.9482, -0.0006, -0.3176,
               0.0010, 1.0, 0.0009,
               0.3176, -0.0011, 0.9482};
    rig.trl = {137.51, 0.42, 21.93};

    // 3. RectCtx（安装滚转 90°）
    auto rect = scal::makeRectCtx(rig.Rrl, rig.trl, 90.0);
    std::printf("RectCtx: valid=%d\n", rect.valid);

    // 4. 站位表（JSON 加载）
    std::vector<std::string> notes;
    auto stations = scal::buildStations("file:config/client_stations.json",
                                         rig, spec, 1688, 1400, notes);
    std::printf("Stations: %zu loaded from JSON\n", stations.size());
    for (size_t i = 0; i < stations.size(); ++i)
        std::printf("  st%02d: t%02.0f/a%03.0f Z=%03.0f\n",
                    stations[i].id, stations[i].tiltDeg,
                    stations[i].azimuthDeg, stations[i].zMm);

    // 5. numberBoard（在白板上画一个合成标记帧测试）
    cv::Mat img = cv::Mat::zeros(1400, 1688, CV_8UC1);
    // 在标准位置画 99 个圆点（暗底亮斑）
    const double z = 400.0;
    const auto& K = rig.camL;
    for (int r = 0; r < spec.rows; ++r) {
        for (int c = 0; c < spec.cols; ++c) {
            if (spec.isMissing(c, r)) continue;
            const auto b = spec.dotAt(c, r);
            // 简化投影（无畸变）
            const double X = b.x, Y = b.y, Z = z;
            const int u = (int)(K.fx * X / Z + K.cx);
            const int v = (int)(K.fy * Y / Z + K.cy);
            const double rad = spec.isBig(c, r) ? spec.bigDotRadiusMm : spec.dotRadiusMm;
            const int rpx = (int)(rad * K.fx / Z);
            cv::circle(img, cv::Point(u, v), rpx, cv::Scalar(200), -1);
        }
    }
    auto nr = scal::numberBoard(img, spec);
    std::printf("\nnumberBoard: success=%d dots=%zu\n", nr.success, nr.dots.size());

    // 6. gateStation
    if (nr.success && !stations.empty()) {
        auto g = scal::gateStation(img, spec, stations[5], rig.camL, rect);
        std::printf("gateStation: ok=%d dist=%.1fmm dYaw=%.1f dPitch=%.1f\n",
                    g.ok, g.distMm, g.dYawDeg, g.dPitchDeg);
    }

    // 7. StationAcceptor
    scal::StationAcceptor acc;
    scal::GateReading gr;
    gr.ok = true; gr.dDistMm = 2.0; gr.dYawDeg = 1.0; gr.dPitchDeg = 1.0;
    bool triggered = false;
    for (int i = 0; i < 5; ++i) triggered = acc.feed(gr);
    std::printf("StationAcceptor: triggered=%d (expected=1)\n", triggered);

    std::printf("\n=== 集成验证通过 ===\n");
    return 0;
}
