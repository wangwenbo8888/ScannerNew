// 261202 客户端标定采集会话回归（主仓首个 session 用例——此前只有沙盒 tests/m12）：
// wrap 帧兼做下一站首帧门控（client_capture_session.cpp feed 的 261202 主仓增量）。
//
// 合成板（新标准板 6×7＠35/45＋4 锚＋3 缺孔，config/client_board.json 同口径）按已知位姿
// 渲染成暗底亮斑标记帧 → 逐帧喂 ClientCaptureSession（五态灯序口径：p0 标记/p1..p4 激光），
// 不依赖真机数据。板倾斜 15°（IPPE 双解误差悬殊，门控稳定取真解）。
//   站 0：Z=400mm 姿态 P；站 1：同一姿态、目标 Z=405（差 5mm——wrap 帧对站 1 达标但读数可辨）
// 断言：① Guiding 态 p0 逐帧门控，第 3 帧触发；② wrap 帧收口站 0 后立即对站 1 门控
//（onGate 计数 +1、回调时 stationIndex 已是 1、读数按站 1 目标 dDist≈−5）、状态仍 Guiding
//（acceptor 已 reset，不会单帧触发）；③ 其后再 2 帧（非 3 帧）即触发站 1＝到站判定提前一周期；
// ④ Done 后不再门控；⑤ 落盘 2 站 × 10 PNG ＋ manifest 2 条。
#include <gtest/gtest.h>

#include "calibration/client/client_capture_session.h"

#include <opencv2/imgproc.hpp>
#include <nlohmann/json.hpp>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <vector>

namespace fs = std::filesystem;
using namespace Scanner::calibration;

namespace {

constexpr int kW = 1688, kH = 1400;

// 板绕 x 轴倾斜 15°（IPPE 双解重投影误差悬殊——门控稳定取真解，无时间锚依赖）
cv::Matx33d tiltX15() {
    const double a = 15.0 * CV_PI / 180.0, c = std::cos(a), sn = std::sin(a);
    return cv::Matx33d(1, 0, 0, 0, c, -sn, 0, sn, c);
}

// 新标准板（config/client_board.json 同口径）
scal::BoardSpec newBoard() {
    scal::BoardSpec s;
    s.cols = 6;
    s.rows = 7;
    s.pitchMm = 40.0;
    s.pitchXMm = 35.0;
    s.pitchYMm = 45.0;
    s.dotRadiusMm = 3.5;
    s.bigDotRadiusMm = 5.5;
    s.bigDots = {{2, 3}};
    s.bigDotMm = {{-17.4, -30.1}, {12.7, -29.7}, {12.6, 29.9}};
    s.missingDots = {{2, 2}, {3, 2}, {3, 4}};
    return s;
}

// 按板→相机位姿 (R,t) 渲染标记帧：暗底（灰度 8）＋亮点（灰度 200），半径 = r_mm·fx/Z
cv::Mat renderMarker(const scal::BoardSpec& spec, const scal::CameraIntrinsics& K,
                     const cv::Matx33d& R, const cv::Vec3d& t) {
    cv::Mat img(kH, kW, CV_8UC1, cv::Scalar(8));
    const auto put = [&](const cv::Point2d& b, double rMm) {
        const cv::Vec3d p = R * cv::Vec3d(b.x, b.y, 0.0) + t;
        ASSERT_GT(p(2), 50.0);
        const double u = K.fx * p(0) / p(2) + K.cx;
        const double v = K.fy * p(1) / p(2) + K.cy;
        cv::circle(img, cv::Point(cvRound(u), cvRound(v)),
                   std::max(2, cvRound(rMm * K.fx / p(2))), cv::Scalar(200), -1, cv::LINE_AA);
    };
    for (const auto& a : spec.anchorsMm()) put(a, spec.bigDotRadiusMm);
    for (int r = 0; r < spec.rows; ++r)
        for (int c = 0; c < spec.cols; ++c)
            if (!spec.isMissing(c, r) && !spec.isBig(c, r)) put(spec.dotAt(c, r), spec.dotRadiusMm);
    return img;
}

struct Obs {
    int gateCalls = 0;
    int markerCalls = 0;
    int summaryCalls = 0;
    std::vector<int> stationAtGate;          // 每次 onGate 时的 stationIndex
    std::vector<int> capturedAtGate;         // 每次 onGate 时的 capturedCount
    scal::GateReading last;
};

struct TmpDir {
    fs::path p;
    explicit TmpDir(const char* name) : p(fs::temp_directory_path() / name) {
        std::error_code ec;
        fs::remove_all(p, ec);
    }
    ~TmpDir() {
        std::error_code ec;
        fs::remove_all(p, ec);
    }
};

// 两站会话装配（五态口径：phaseCount=5——与 app 一致）
ClientCaptureSessionConfig twoStationCfg(const fs::path& outDir, const scal::BoardSpec& spec,
                                         const scal::CameraIntrinsics& K, const cv::Matx33d& R,
                                         double z0, double z1, int acceptorNeed) {
    ClientCaptureSessionConfig cfg;
    cfg.spec = spec;
    cfg.K0 = K;
    scal::StationTarget s0, s1;
    s0.id = 0; s0.R = R; s0.t = cv::Vec3d(0.0, 0.0, z0); s0.zMm = z0; s0.tiltDeg = 15.0;
    s1.id = 1; s1.R = R; s1.t = cv::Vec3d(0.0, 0.0, z1); s1.zMm = z1; s1.tiltDeg = 15.0;
    cfg.stations = {s0, s1};
    cfg.outDir = outDir.string();
    cfg.info.mode = "test";
    cfg.info.device = "synthetic";
    cfg.info.stationsKind = "synthetic-2";
    cfg.info.boardJson = "client_board.json";
    cfg.info.intrinsicsJson = "synthetic";
    cfg.acceptorNeed = acceptorNeed;
    cfg.phaseCount = 5;
    return cfg;
}

void hook(ClientCaptureSession& s, Obs& o) {
    s.onGate = [&o, &s](const scal::GateReading& g) {
        ++o.gateCalls;
        o.stationAtGate.push_back(s.stationIndex());
        o.capturedAtGate.push_back(s.capturedCount());
        o.last = g;
    };
    s.onMarker = [&o](const ClientCaptureFrame&, const scal::GateReading&) { ++o.markerCalls; };
    s.onSummary = [&o](const std::string&) { ++o.summaryCalls; };
    s.onLog = [](const std::string&) {};
}

}  // namespace

// 主线：wrap 帧兼做下一站首帧门控；到站判定提前一周期
TEST(ClientCaptureSession, WrapFrameGatesNextStation) {
    TmpDir tmp("jmw_test_client_capture_session");
    const scal::BoardSpec spec = newBoard();
    const scal::CameraIntrinsics K(1500.0, 1500.0, 844.0, 700.0);
    const cv::Matx33d R = tiltX15();
    const cv::Mat img400 = renderMarker(spec, K, R, {0.0, 0.0, 400.0});
    cv::Mat laser(kH / 4, kW / 4, CV_8UC1, cv::Scalar(3));   // 激光相位帧：任意非空图

    ClientCaptureSession session(twoStationCfg(tmp.p, spec, K, R, 400.0, 405.0, /*need*/ 3));
    Obs o;
    hook(session, o);
    const auto feedP0 = [&](const cv::Mat& img) {
        ClientCaptureFrame f; f.leftGray = img; f.rightGray = img;
        session.feed(f, 0);
    };
    const auto feedLasers = [&] {
        for (int p = 1; p < 5; ++p) {
            ClientCaptureFrame f; f.leftGray = laser; f.rightGray = laser;
            session.feed(f, p);
        }
    };

    // —— 站 0 引导：Guiding 态 p0 逐帧门控，第 3 帧达标触发 ——
    for (int i = 0; i < 3; ++i) {
        feedP0(img400);
        if (i < 2) EXPECT_EQ(session.state(), ClientCaptureSession::State::Guiding) << "第 " << i + 1 << " 帧不得触发";
    }
    ASSERT_EQ(session.state(), ClientCaptureSession::State::Capturing) << "第 3 帧应触发站 0";
    ASSERT_EQ(o.gateCalls, 3);
    EXPECT_TRUE(o.last.ok) << o.last.message;
    EXPECT_TRUE(o.last.inTol);
    EXPECT_NEAR(o.last.dDistMm, 0.0, 0.5);
    EXPECT_EQ(o.last.dotsUsed, 42);

    // —— 站 0 截获窗：p1..p4 落槽（不门控）——
    feedLasers();
    EXPECT_EQ(o.gateCalls, 3);

    // —— wrap 帧：收口站 0 ＋ 立即对站 1 门控 ——
    feedP0(img400);
    ASSERT_EQ(session.capturedCount(), 1) << "wrap 帧应收口站 0";
    ASSERT_EQ(session.stationIndex(), 1);
    ASSERT_EQ(o.gateCalls, 4) << "wrap 帧须兼做站 1 首帧门控（原实现不门控＝3）";
    EXPECT_EQ(o.stationAtGate.back(), 1) << "门控回调时站位须已推进到站 1";
    EXPECT_EQ(o.capturedAtGate.back(), 1) << "门控回调须在站 0 落账之后";
    EXPECT_TRUE(o.last.ok) << o.last.message;
    EXPECT_NEAR(o.last.dDistMm, -5.0, 0.6) << "读数须按站 1 目标（Z=405）计算，而非站 0";
    EXPECT_TRUE(o.last.inTol) << "wrap 帧对站 1 达标（差 5mm）";
    EXPECT_EQ(session.state(), ClientCaptureSession::State::Guiding) << "acceptor 已 reset：wrap 帧不得单独触发站 1";

    // —— 再 2 帧（非 3 帧）即触发站 1 ＝ 到站判定提前一周期 ——
    feedP0(img400);
    EXPECT_EQ(session.state(), ClientCaptureSession::State::Guiding) << "wrap+1 帧＝2 次达标，未到 3";
    feedP0(img400);
    ASSERT_EQ(session.state(), ClientCaptureSession::State::Capturing) << "wrap+2 帧＝3 次达标，应触发站 1";
    EXPECT_EQ(o.gateCalls, 6);

    // —— 站 1 截获窗 ＋ wrap → Done；Done 后不再门控 ——
    feedLasers();
    feedP0(img400);
    EXPECT_EQ(session.capturedCount(), 2);
    EXPECT_EQ(session.allDone(), true);
    EXPECT_EQ(session.state(), ClientCaptureSession::State::Done);
    EXPECT_EQ(o.summaryCalls, 1);
    const int gateAtDone = o.gateCalls;
    feedP0(img400);
    EXPECT_EQ(o.gateCalls, gateAtDone) << "Done 态不再门控";
    EXPECT_EQ(o.markerCalls, o.gateCalls) << "每帧门控恰一次 onMarker（同一帧两回调成对）";

    // —— 落盘契约：2 站 × (p0..p4)×(L/R) ＋ manifest 2 条 ——
    session.waitAllSaved();
    for (int st = 0; st < 2; ++st) {
        const fs::path d = tmp.p / ("station_0" + std::to_string(st));
        for (const char* pre : {"p0_marker", "p1_T", "p2_V", "p3_D", "p4_C"}) {
            EXPECT_TRUE(fs::exists(d / (std::string(pre) + "_L.png"))) << d.string() << " " << pre;
            EXPECT_TRUE(fs::exists(d / (std::string(pre) + "_R.png")));
        }
        EXPECT_TRUE(fs::exists(d / "pose_target.json"));
        EXPECT_TRUE(fs::exists(d / "pose_measured.json"));
    }
    {
        std::ifstream f(tmp.p / "capture.json");
        ASSERT_TRUE(f);
        nlohmann::json j;
        f >> j;
        ASSERT_EQ(j["captured"].size(), 2u);
        EXPECT_EQ(j["captured"][0]["station"], 0);
        EXPECT_EQ(j["captured"][1]["station"], 1);
        EXPECT_EQ(j["captured"][1]["phasesSaved"].size(), 5u);
        EXPECT_EQ(j["acceptorNeed"], 3);
    }
}

// 边界：acceptorNeed=1 时 wrap 帧本身就是站 1 的合法 p0——收口站 0 的同一帧即触发站 1
TEST(ClientCaptureSession, WrapFrameTriggersWhenNeedIsOne) {
    TmpDir tmp("jmw_test_client_capture_session_need1");
    const scal::BoardSpec spec = newBoard();
    const scal::CameraIntrinsics K(1500.0, 1500.0, 844.0, 700.0);
    const cv::Matx33d R = tiltX15();
    const cv::Mat img = renderMarker(spec, K, R, {0.0, 0.0, 400.0});
    ClientCaptureSession session(twoStationCfg(tmp.p, spec, K, R, 400.0, 400.0, /*need*/ 1));
    Obs o;
    hook(session, o);
    const auto feedP0 = [&](const cv::Mat& m) {
        ClientCaptureFrame f; f.leftGray = m; f.rightGray = m;
        session.feed(f, 0);
    };
    const auto feedLasers = [&] {
        for (int p = 1; p < 5; ++p) { ClientCaptureFrame f; f.leftGray = img; f.rightGray = img; session.feed(f, p); }
    };
    feedP0(img);
    ASSERT_EQ(session.state(), ClientCaptureSession::State::Capturing);
    feedLasers();
    feedP0(img);   // wrap：收口站 0 ＋ 对站 1 门控（need=1 → 本帧即触发）
    EXPECT_EQ(session.capturedCount(), 1);
    EXPECT_EQ(session.stationIndex(), 1);
    EXPECT_EQ(session.state(), ClientCaptureSession::State::Capturing) << "need=1：wrap 帧即站 1 的 p0";
    EXPECT_EQ(o.gateCalls, 2);
    feedLasers();
    feedP0(img);
    EXPECT_EQ(session.allDone(), true);
    EXPECT_EQ(o.gateCalls, 2) << "Done 后不再门控";
    session.waitAllSaved();
    EXPECT_EQ(session.capturedCount(), 2);
}

// 261205 全量存帧（现场指令「标定的图像都保存下来，我好做算法对照」）：saveGateDebugFrames=true 时
// 标记相位每一帧左右目都落盘——达标帧 gate_ok_NNNN[/_R].png，未达标帧 gate_fail_NNNN[/_R].png，
// 含零检出帧（黑帧：板不在视野/过渡帧），且存帧不影响门控语义（黑帧仍不上报 onGate）。
TEST(ClientCaptureSession, SavesAllGateFramesWhenEnabled) {
    TmpDir tmp("jmw_test_client_capture_session_saveframes");
    const scal::BoardSpec spec = newBoard();
    const scal::CameraIntrinsics K(1500.0, 1500.0, 844.0, 700.0);
    const cv::Matx33d R = tiltX15();
    const cv::Mat img = renderMarker(spec, K, R, {0.0, 0.0, 400.0});
    cv::Mat laser(kH / 4, kW / 4, CV_8UC1, cv::Scalar(3));
    ClientCaptureSessionConfig cfg = twoStationCfg(tmp.p, spec, K, R, 400.0, 400.0, /*need*/ 3);
    cfg.saveGateDebugFrames = true;
    cv::Mat black(kH, kW, CV_8UC1, cv::Scalar(0));
    {
        ClientCaptureSession session(cfg);
        Obs o;
        hook(session, o);
        const auto feed = [&](const cv::Mat& L, const cv::Mat& Rr, int phase) {
            ClientCaptureFrame f; f.leftGray = L; f.rightGray = Rr;
            session.feed(f, phase);
        };
        feed(black, black, 0);                 // 零检出：不上报、不触发，但存 gate_fail
        EXPECT_EQ(o.gateCalls, 0);
        EXPECT_EQ(session.state(), ClientCaptureSession::State::Guiding);
        feed(img, img, 0);                     // 达标：存 gate_ok（左右目同名 _R 后缀）
        ASSERT_EQ(o.gateCalls, 1);
        feed(laser, laser, 1);
    }   // 析构＝异步 PNG 写线程排空（调试帧队列无公开等待口；产品路径同此——会话对象
        // 在下次启动/closeAll 时析构，帧全落盘）
    const fs::path d = tmp.p;
    for (const char* n : {"gate_fail_0000.png", "gate_fail_0000_R.png", "gate_ok_0000.png", "gate_ok_0000_R.png"})
        EXPECT_TRUE(fs::exists(d / n)) << "缺 " << n;
    EXPECT_FALSE(fs::exists(d / "gate_ok_0001.png")) << "只喂了一张达标标记帧";
}
