// test_integration.cpp -- 客户端标定算法集成验证（09 OperatorLib）
// 验证：scal::numberBoard / gateStation / buildStations(JSON) / StationAcceptor 可正常调用。
// 261125 修复：CTEST 工作目录是 build/modules/09_OperatorLib——相对路径
// config/client_stations.json 找不到文件 → buildStations throw → 无捕获崩
// （0xC0000409 实证）。改为自 CWD 逐级向上定位仓库根 config/；异常捕获
// 报错返回非零（原版恒返 0＝假绿）。
#include <calibration/client/client_calib_types.h>
#include <calibration/client/board_numbering.h>
#include <calibration/client/board_config.h>
#include <calibration/client/station_gate.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>   // cv::circle
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace {
// 自 CWD 逐级向上找 rel（最多 6 级）——覆盖 ctest CWD（build/modules/
// 09_OperatorLib → 仓库根）与仓库根直跑两种口径。空＝未找到。
std::string locateRepoFile(const std::string& rel) {
    namespace fs = std::filesystem;
    fs::path dir = fs::current_path();
    for (int i = 0; i < 6; ++i) {
        const fs::path cand = dir / rel;
        if (fs::exists(cand)) return cand.string();
        if (!dir.has_parent_path() || dir.parent_path() == dir) break;
        dir = dir.parent_path();
    }
    return std::string();
}
} // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("=== 客户端标定算法集成验证 ===\n\n");
    int failures = 0;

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
    if (!rect.valid) { std::printf("[FAIL] RectCtx 无效\n"); ++failures; }

    // 4. 站位表（JSON 加载——逐级向上定位仓库根 config/）
    const std::string jsonPath = locateRepoFile("config/client_stations.json");
    std::printf("Stations JSON: %s\n",
                jsonPath.empty() ? "<未找到——将回退内置 t25m>" : jsonPath.c_str());
    std::vector<std::string> notes;
    std::vector<scal::StationTarget> stations;
    try {
        stations = jsonPath.empty()
            ? scal::buildStations("t25m", rig, spec, 1688, 1400, notes)
            : scal::buildStations(("file:" + jsonPath).c_str(), rig, spec, 1688, 1400, notes);
    } catch (const std::exception& e) {
        std::printf("[FAIL] buildStations 异常: %s\n", e.what());
        ++failures;
    }
    std::printf("Stations: %zu loaded\n", stations.size());
    if (stations.size() < 6) { std::printf("[FAIL] 站数 <6（gateStation 需要 st5）\n"); ++failures; }
    for (size_t i = 0; i < stations.size() && i < 3; ++i)
        std::printf("  st%02d: t%02.0f/a%03.0f Z=%03.0f\n",
                    stations[i].id, stations[i].tiltDeg,
                    stations[i].azimuthDeg, stations[i].zMm);

    // 5. numberBoard（合成标记帧）
    cv::Mat img = cv::Mat::zeros(1400, 1688, CV_8UC1);
    const double z = 400.0;
    const auto& K = rig.camL;
    for (int r = 0; r < spec.rows; ++r) {
        for (int c = 0; c < spec.cols; ++c) {
            if (spec.isMissing(c, r)) continue;
            const auto b = spec.dotAt(c, r);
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
    if (!nr.success || nr.dots.empty()) { std::printf("[FAIL] numberBoard 失败\n"); ++failures; }

    // 6. gateStation（正对合成帧 × st5——读数应接近站目标）
    if (nr.success && stations.size() > 5) {
        auto g = scal::gateStation(img, spec, stations[5], rig.camL, rect);
        std::printf("gateStation: ok=%d dist=%.1fmm dYaw=%.1f dPitch=%.1f\n",
                    g.ok, g.distMm, g.dYawDeg, g.dPitchDeg);
        if (!g.ok) { std::printf("[FAIL] gateStation ok=false\n"); ++failures; }
    }

    // 7. StationAcceptor（3/5 滑窗）
    scal::StationAcceptor acc;
    scal::GateReading gr;
    gr.ok = true; gr.dDistMm = 2.0; gr.dYawDeg = 1.0; gr.dPitchDeg = 1.0;
    bool triggered = false;
    for (int i = 0; i < 5; ++i) triggered = acc.feed(gr);
    std::printf("StationAcceptor: triggered=%d (expected=1)\n", triggered);
    if (!triggered) { std::printf("[FAIL] 5 帧达标未触发\n"); ++failures; }

    // 8. 新标准板（261128 沙盒同步）：config/client_board.json 装载器＋合成帧编号＋门控
    //    ——按钮流程依赖的正是这条路径（旧板手工构造覆盖不到装载器/网格外锚/缺孔）
    {
        const std::string boardPath = locateRepoFile("config/client_board.json");
        if (boardPath.empty()) {
            std::printf("[FAIL] 未找到 config/client_board.json\n"); ++failures;
        } else {
            try {
                const auto bc = scal::loadClientBoard(boardPath);
                std::printf("\n新标准板: %dx%d @%.0f/%.0fmm 锚=%d 缺孔=%zu\n",
                            bc.spec.cols, bc.spec.rows, bc.spec.pitchX(), bc.spec.pitchY(),
                            bc.spec.anchorCount(), bc.spec.missingDots.size());
                if (bc.spec.cols != 6 || bc.spec.rows != 7 || bc.spec.anchorCount() != 4) {
                    std::printf("[FAIL] 新标准板参数不符（期望 6x7 四锚）\n"); ++failures;
                }
                cv::Mat img2 = cv::Mat::zeros(1400, 1688, CV_8UC1);
                const auto draw = [&](const cv::Point2d& b, double radMm) {
                    const int u = (int)(K.fx * b.x / z + K.cx), v = (int)(K.fy * b.y / z + K.cy);
                    cv::circle(img2, cv::Point(u, v), (int)(radMm * K.fx / z), cv::Scalar(200), -1);
                };
                for (int rr = 0; rr < bc.spec.rows; ++rr)
                    for (int cc = 0; cc < bc.spec.cols; ++cc)
                        if (!bc.spec.isBig(cc, rr)) draw(bc.spec.dotAt(cc, rr), bc.spec.dotRadiusMm);
                for (const auto& a : bc.spec.anchorsMm()) draw(a, bc.spec.bigDotRadiusMm);
                const auto nr2 = scal::numberBoard(img2, bc.spec);
                std::printf("新标准板 numberBoard: success=%d msg=%s\n", nr2.success, nr2.message.c_str());
                if (!nr2.success) ++failures;
            } catch (const std::exception& e) {
                std::printf("[FAIL] loadClientBoard 异常: %s\n", e.what()); ++failures;
            }
        }
    }

    if (failures == 0) {
        std::printf("\n=== 集成验证通过 ===\n");
        return 0;
    }
    std::printf("\n=== 集成验证失败：%d 项 ===\n", failures);
    return 1;
}
