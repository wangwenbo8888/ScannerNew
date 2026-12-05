// 261128 同步自沙盒 sandbox/sandbox_client_calib（新标准板/PnP 消歧/单判据容差真机验证版）
// ——仅 include 路径与命名空间适配；算法与沙盒逐字一致
// 261202 主仓增量（未同步沙盒）：feed 的 wrap 帧兼做下一站首帧门控（见 feed 内 guideFrame 注）
// capture_session.cpp -- 采集编排核心实现（B3；状态机与落盘契约见头注）
//
// 实现要点：门控只在 Guiding 态相位0帧做；触发帧即 p0（免重采）；wrap 相位0
//   闭合六态组（wrap 帧不参与新站门控）。manifest 每站重写（崩溃可查已采账）。
#include "calibration/client/client_capture_session.h"

#include <opencv2/imgcodecs.hpp>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace Scanner {
namespace calibration {
namespace {

// 相位→文件名前缀（T左斜/V右斜/D精细/C深孔/E中竖——mcu_serial.h 六态语义）
constexpr const char* kPhasePrefix[6] = {"p0_marker", "p1_T", "p2_V", "p3_D", "p4_C", "p5_E"};

std::string two(int v) {
    char b[8];
    std::snprintf(b, sizeof(b), "%02d", v);
    return b;
}

std::string isoNow() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t t = std::chrono::system_clock::to_time_t(now);
    std::tm tm{};
    localtime_s(&tm, &t);
    char b[32];
    std::snprintf(b, sizeof(b), "%04d-%02d-%02dT%02d:%02d:%02d", tm.tm_year + 1900,
                  tm.tm_mon + 1, tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec);
    return b;
}

nlohmann::json toJson(const cv::Matx33d& R) {
    return nlohmann::json::array({{R(0, 0), R(0, 1), R(0, 2)},
                                  {R(1, 0), R(1, 1), R(1, 2)},
                                  {R(2, 0), R(2, 1), R(2, 2)}});
}
nlohmann::json toJson(const cv::Vec3d& t) {
    return nlohmann::json::array({t(0), t(1), t(2)});
}
nlohmann::json toJson(const scal::CameraIntrinsics& K) {
    nlohmann::json j;
    j["fx"] = K.fx;
    j["fy"] = K.fy;
    j["cx"] = K.cx;
    j["cy"] = K.cy;
    j["dist"] = K.dist;
    return j;
}

void log(const std::function<void(const std::string&)>& sink, const std::string& line) {
    if (sink) sink(line);
}

}  // namespace

// ---------------------------------------------------------------------------
// 内参 json 装载
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// CaptureSession
// ---------------------------------------------------------------------------
ClientCaptureSession::ClientCaptureSession(ClientCaptureSessionConfig cfg) : cfg_(std::move(cfg)) {
    if (cfg_.stations.empty())
        throw std::runtime_error("CaptureSession: 站位表为空（buildStations 全被可见性过滤？）");
    acceptor_.need = cfg_.acceptorNeed > 0 ? cfg_.acceptorNeed : 3;
    startTimeIso_ = isoNow();
    std::error_code ec;
    std::filesystem::create_directories(cfg_.outDir, ec);
    if (ec)
        throw std::runtime_error("CaptureSession: 会话目录创建失败 " + cfg_.outDir + "（" + ec.message() + "）");
    writeManifest();   // 空账建档（崩溃可查）
    log(onLog, "会话启动：" + cfg_.outDir + "（" + std::to_string(cfg_.stations.size()) + " 站）");
}

ClientCaptureSession::~ClientCaptureSession() {
    stationWriter_.stop();   // 261128：站帧组后台落盘排空（其任务会重写 manifest——先于调试帧收口）
    pngWriter_.stop();       // 261122：异步写线程收口（队列排空后退出）
}

const scal::StationTarget& ClientCaptureSession::currentStation() const {
    return cfg_.stations[static_cast<size_t>(idx_)];
}

void ClientCaptureSession::feed(const ClientCaptureFrame& f, int lightPhase) {
    drainPendingLogs();   // 261128：后台落盘日志上屏（Done 态也要排空）
    if (state_ == State::Done) return;

    // 【261202 主仓增量，未同步沙盒】Guiding 态标记帧处理：门控→过渡帧甄别→调试存帧→UI 回调→
    // 到站判定。两个调用点：① Guiding 态的每个相位 0 帧；② 站收口的 wrap 相位 0 帧——兼做
    // 下一站首帧门控。原实现 wrap 帧只收口不门控，下一站首个读数要再等一个完整灯序周期
    // （两帧制五态＝10 帧 ≈160ms），期间表盘无更新；板未动时 wrap 帧就是下一站的首个达标
    // 样本，到站判定整体提前一周期。acceptor 刚 reset，wrap 帧最多记 1 次达标（need≥2 时
    // 不会在本帧触发；need=1 时本帧即为下一站合法 p0，语义自洽）。
    const auto guideFrame = [&](const ClientCaptureFrame& frame) {
        // 261122 教训存档：曾加"中位亮度<25 丢弃"的黑帧门——实机标记帧为暗底亮斑，
        // 正常帧中位亮度仅 5-8，该门误杀全部帧（0 读数）。已移除。
        const scal::GateReading g =
            scal::gateStation(frame.leftGray, cfg_.spec, cfg_.stations[static_cast<size_t>(idx_)],
                              cfg_.K0, cfg_.rect);
        // 261122 过渡帧甄别（161615 会话分析：~18% 失败帧全部是灯切换过渡——
        // MCU 写线程负载高时 N10 晚于触发脉冲，帧仍是旧灯态：暗场或激光打回反板
        // 的单个大亮团，dots=0）。静默跳过：不清表盘（免 "--" 闪烁）、不喂到站
        // 判定、不落盘（截获帧组）。真失败（检出部分点但编号失败）仍正常报告。
        const bool transition = !g.ok && g.dotsUsed == 0;
        // ---- 调试存帧（cfg_.saveGateDebugFrames；产品缺省关）＋逐帧打印 ----
        // 【261205 主仓增量，未同步沙盒｜现场指令「标定的图像都保存下来，我好做算法对照」】
        // 开关打开时标记相位每一帧左右目全量落盘：gate_ok_NNNN.png（左，文件名沿沙盒
        // calib_gate_replay 口径）＋ gate_ok_NNNN_R.png（右）；未达标帧 gate_fail_NNNN[_R].png
        // ——含零检出帧（过渡帧/板不在视野），故置于过渡帧甄别之前。原「FAIL 帧每 10 张存
        // 1 张、只存左目」采样取消。异步落盘（AsyncPngWriter 队列 64 满即丢，不阻塞回调）。
        if (cfg_.saveGateDebugFrames) {
            const auto& st = cfg_.stations[static_cast<size_t>(idx_)];
            static int dbgOk = 0, dbgFail = 0;
            const bool ok = g.ok;
            const int fidx = ok ? dbgOk++ : dbgFail++;
            if (ok) {
                const cv::Matx31d n =
                    cfg_.rect.Q * cv::Matx31d(g.R(0,2), g.R(1,2), g.R(2,2));
                std::printf("[gate] OK st#%d(t%.0f/a%.0f/z%.0f) dots=%d | n=(%+.3f,%+.3f,%+.3f) "
                            "abs(y/p/r)=%+.1f/%+.1f/%+.0f | d=(%+.0fmm,%+.1f,%+.1f) dXY=(%+.0f,%+.0f)\n",
                            st.id, st.tiltDeg, st.azimuthDeg, st.zMm, g.dotsUsed,
                            n(0), n(1), n(2), g.yawDeg, g.pitchDeg, g.rollDeg,
                            g.dDistMm, g.dYawDeg, g.dPitchDeg, g.dXMm, g.dYMm);
            } else {
                std::printf("[gate] FAIL st#%d dots=%d | %s\n",
                            st.id, g.dotsUsed, g.message.c_str());
            }
            char base[512];
            std::snprintf(base, sizeof(base), "%s/gate_%s_%04d", cfg_.outDir.c_str(),
                          ok ? "ok" : "fail", fidx);
            pngWriter_.enqueue(std::string(base) + ".png", frame.leftGray);
            if (!frame.rightGray.empty())
                pngWriter_.enqueue(std::string(base) + "_R.png", frame.rightGray);
        }
        if (transition) return;
        if (onGate) onGate(g);
        if (onMarker) onMarker(frame, g);   // 261128 UI 实时显示：标记帧＋检测点
        if (acceptor_.feed(g)) {
            slots_[0] = frame;
            have_ = {};
            have_[0] = true;
            measured_ = g;
            state_ = State::Capturing;
            log(onLog, "站 #" + std::to_string(cfg_.stations[static_cast<size_t>(idx_)].id) +
                           " 连续 " + std::to_string(acceptor_.need) +
                           " 帧达标——截获六态帧组（本帧=p0）");
        }
    };

    if (lightPhase == 0) {
        if (state_ == State::Guiding) {
            guideFrame(f);
        } else {  // Capturing：wrap 相位0 → 本站闭合
            saveStation();
            ++idx_;
            acceptor_.reset();
            if (idx_ >= static_cast<int>(cfg_.stations.size())) {
                state_ = State::Done;
                writeManifest();
                const std::string s = "全部 " + std::to_string(idx_) + " 站采集完成，产物目录：" + cfg_.outDir;
                log(onLog, s);
                if (onSummary) onSummary(s);
            } else {
                state_ = State::Guiding;
                const auto& st = cfg_.stations[static_cast<size_t>(idx_)];
                log(onLog, "→ 下一站 #" + std::to_string(st.id) + "（Z=" +
                               std::to_string(static_cast<int>(st.zMm)) + "mm tilt=" +
                               std::to_string(static_cast<int>(st.tiltDeg)) + "° az=" +
                               std::to_string(static_cast<int>(st.azimuthDeg)) + "°）");
                guideFrame(f);   // 【261202】wrap 帧兼做下一站首帧门控（见 guideFrame 注）
            }
        }
        return;
    }

    if (state_ == State::Capturing && lightPhase >= 1 && lightPhase < cfg_.phaseCount) {
        if (have_[static_cast<size_t>(lightPhase)])
            log(onLog, "相位 p" + std::to_string(lightPhase) + " 重复帧（覆盖旧帧）");
        slots_[static_cast<size_t>(lightPhase)] = f;
        have_[static_cast<size_t>(lightPhase)] = true;
    }
}

bool ClientCaptureSession::abortCapture(const std::string& reason) {
    if (state_ != State::Capturing) return false;
    have_ = {};
    state_ = State::Guiding;
    acceptor_.reset();   // 重新累计连续达标帧（触发时的满计数不可沿用——否则首个达标帧即重触发）
    log(onLog, "⚠ 站 #" + std::to_string(cfg_.stations[static_cast<size_t>(idx_)].id) +
                   " 截获中止（" + reason + "）——已落槽帧作废，本站重新对位");
    return true;
}

std::string ClientCaptureSession::stationDirOf(int stationId) const {
    return cfg_.outDir + "/station_" + two(stationId);
}

void ClientCaptureSession::saveStation() {
    const auto& st = cfg_.stations[static_cast<size_t>(idx_)];
    const std::string dir = stationDirOf(st.id);
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        log(onLog, "station dir 创建失败：" + dir + "（" + ec.message() + "）——本站跳过落盘");
        return;
    }

    StationRecord rec;
    rec.stationId = st.id;
    rec.dir = dir;
    rec.tempC = have_[0] ? slots_[0].tempC : -1.0;

    // 261128 帧组零拷贝移交后台：ClientCaptureFrame 的 Mat 是相机回调 clone 出的独立副本
    //（galaxy_camera.cpp），移出槽位即独占——槽位本就只服务本站（下一站触发时重填）
    std::vector<std::pair<int, ClientCaptureFrame>> frames;
    for (int p = 0; p < cfg_.phaseCount; ++p) {
        if (!have_[static_cast<size_t>(p)]) {
            log(onLog, "相位 p" + std::to_string(p) + " 缺帧——该相位不落盘");
            continue;
        }
        if (slots_[static_cast<size_t>(p)].leftGray.empty() || slots_[static_cast<size_t>(p)].rightGray.empty()) {
            log(onLog, "相位 p" + std::to_string(p) + " 图像为空——该相位不落盘");
            continue;
        }
        rec.phasesSaved.push_back(p);
        frames.emplace_back(p, std::move(slots_[static_cast<size_t>(p)]));
    }
    have_ = {};
    std::string targetText;

    // pose_target.json —— 站位目标（板→左相机期望位姿＋构造参数）
    {
        nlohmann::json j;
        j["station"] = st.id;
        j["R"] = toJson(st.R);
        j["t"] = toJson(st.t);
        j["zMm"] = st.zMm;
        j["tiltDeg"] = st.tiltDeg;
        j["azimuthDeg"] = st.azimuthDeg;
        targetText = j.dump(2);
    }
    // pose_measured.json —— 触发帧实测（门控读数快照）
    {
        nlohmann::json j;
        j["ok"] = measured_.ok;
        j["R"] = toJson(measured_.R);
        j["t"] = toJson(measured_.t);
        j["distMm"] = measured_.distMm;
        j["dDistMm"] = measured_.dDistMm;
        j["dXMm"] = measured_.dXMm;
        j["dYMm"] = measured_.dYMm;
        j["yawDeg"] = measured_.yawDeg;
        j["pitchDeg"] = measured_.pitchDeg;
        j["rollDeg"] = measured_.rollDeg;
        j["dYawDeg"] = measured_.dYawDeg;
        j["dPitchDeg"] = measured_.dPitchDeg;
        j["dRollDeg"] = measured_.dRollDeg;
        j["inTol"] = measured_.inTol;
        j["dotsUsed"] = measured_.dotsUsed;
        j["distHint"] = measured_.distHint;
        j["yawHint"] = measured_.yawHint;
        j["pitchHint"] = measured_.pitchHint;
        rec.measuredJsonText = j.dump(2);
    }
    // temp.txt —— 触发帧温度（℃；-1=未收到温度帧）
    std::string tempText;
    {
        char b[32];
        std::snprintf(b, sizeof(b), "%.2f", rec.tempC);
        tempText = b;
    }
    {
        std::lock_guard<std::mutex> lock(manifestMtx_);
        records_.push_back(rec);       // 账目即时更新（capturedCount/进度条不等落盘）
    }
    // 261128 后台按序落盘：PNG 编码＋写文件（原 UI 线程同步 ~250ms 阻塞）→ json/温度 → 重写 manifest
    stationWriter_.enqueue([this, dir, rec, frames = std::move(frames), targetText,
                            measuredText = rec.measuredJsonText, tempText]() mutable {
        int written = 0;
        for (auto& pf : frames) {
            const std::string pre = dir + "/" + kPhasePrefix[pf.first];
            if (!cv::imwrite(pre + "_L.png", pf.second.leftGray) ||
                !cv::imwrite(pre + "_R.png", pf.second.rightGray)) {
                logFromWorker("相位 p" + std::to_string(pf.first) + " imwrite 失败：" + pre);
            } else {
                ++written;
            }
        }
        frames.clear();                // 帧内存在后台释放（12×2.4MB）
        auto put = [](const std::string& path, const std::string& text) {
            std::ofstream(path, std::ios::binary) << text;
        };
        put(dir + "/pose_target.json", targetText);
        put(dir + "/pose_measured.json", measuredText);
        put(dir + "/temp.txt", tempText);
        {
            std::lock_guard<std::mutex> lock(manifestMtx_);
            writeManifestLocked();
        }
        logFromWorker("站 #" + std::to_string(rec.stationId) + " 落盘完成 → " + dir +
                      "（相位 " + std::to_string(written) + "/" + std::to_string(cfg_.phaseCount) + "，后台）");
    });
    log(onLog, "站 #" + std::to_string(st.id) + " 帧组已移交后台落盘 → " + dir + "（相位 " +
                   std::to_string(rec.phasesSaved.size()) + "/" + std::to_string(cfg_.phaseCount) + "）");
    if (onStationCaptured) onStationCaptured(idx_);
}

void ClientCaptureSession::logFromWorker(const std::string& line) const {
    std::lock_guard<std::mutex> lk(logMtx_);
    pendingLogs_.push_back(line);
}

void ClientCaptureSession::drainPendingLogs() const {
    std::vector<std::string> lines;
    {
        std::lock_guard<std::mutex> lk(logMtx_);
        lines.swap(pendingLogs_);
    }
    for (const auto& s : lines) log(onLog, s);
}

void ClientCaptureSession::waitAllSaved() {
    stationWriter_.waitIdle();
    drainPendingLogs();
}

void ClientCaptureSession::writeManifest() const {
    drainPendingLogs();                 // 后台落盘日志顺带上屏（UI 线程）
    std::lock_guard<std::mutex> lock(manifestMtx_);
    writeManifestLocked();
}

void ClientCaptureSession::writeManifestLocked() const {
    nlohmann::json j;
    j["tool"] = "LeadScannerK2-client-calib";
    j["version"] = "v2 (261128 沙盒同步)";
    j["mode"] = cfg_.info.mode;
    j["device"] = cfg_.info.device;
    j["time"] = startTimeIso_;
    j["outDir"] = cfg_.outDir;
    j["stations"] = nlohmann::json{
        {"kind", cfg_.info.stationsKind},
        {"kept", cfg_.stations.size()},
        {"skippedNotes", cfg_.info.skippedNotes},
    };
    {
        nlohmann::json b;
        b["json"] = cfg_.info.boardJson;
        b["cols"] = cfg_.spec.cols;
        b["rows"] = cfg_.spec.rows;
        b["pitchMm"] = cfg_.spec.pitchMm;
        // 261128 双间距（新标准板 35/45；正方形板两键＝pitchMm，旧会话缺键回退）
        b["pitchXMm"] = cfg_.spec.pitchX();
        b["pitchYMm"] = cfg_.spec.pitchY();
        b["dotRadiusMm"] = cfg_.spec.dotRadiusMm;
        b["bigDotRadiusMm"] = cfg_.spec.bigDotRadiusMm;
        b["pointCount"] = cfg_.spec.pointCount();
        j["board"] = b;
    }
    j["K0"] = toJson(cfg_.K0);
    if (cfg_.hasK0R) j["K0R"] = toJson(cfg_.K0R);   // 261122 B5：右目初始内参（旧会话缺此键=左右共用）
    j["intrinsicsJson"] = cfg_.info.intrinsicsJson;
    j["acceptorNeed"] = acceptor_.need;
    nlohmann::json cap = nlohmann::json::array();
    for (const auto& r : records_) {
        nlohmann::json e;
        e["station"] = r.stationId;
        e["dir"] = std::filesystem::path(r.dir).filename().string();
        e["tempC"] = r.tempC;
        e["phasesSaved"] = r.phasesSaved;
        e["pose_measured"] = nlohmann::json::parse(r.measuredJsonText);
        cap.push_back(e);
    }
    j["captured"] = cap;
    std::ofstream(cfg_.outDir + "/capture.json", std::ios::binary) << j.dump(2);
}

}  // namespace calibration
}  // namespace Scanner
