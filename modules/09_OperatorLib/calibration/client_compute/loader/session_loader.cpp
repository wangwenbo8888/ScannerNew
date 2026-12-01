// 261128 并入自沙盒 sandbox/sandbox_client_calib/src/capture/session_loader.cpp（客户端标定计算链并入主仓 09：
// 算法与沙盒一致，仅 include 路径/命名空间适配。此后以主仓为准——沙盒 C++ 计算链冻结）
// session_loader.cpp -- 真数据装载器＋计算编排实现（B4）
//
// 实现要点：装载即校验（manifest 解析→板装载→逐站 12 png＋pose/temp）；
//   管线输入构建与 m67 calib_test_cache 逐块同构（detectDots 缺省参、
//   CameraViewData 五字段、runCalibPipeline 直调）——B4 零算法复制红线。
#include "session_loader.h"

#include "calibration/client/board_config.h"
#include "camera/dot_detector.h"

#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace calibcap {
namespace {

// —— 小工具（capture_session.cpp 同款口径，只读侧独立实现） ——
std::string two(int v) {
    char b[8];
    std::snprintf(b, sizeof(b), "%02d", v);
    return b;
}

[[noreturn]] void fail(const std::string& msg) { throw std::runtime_error(msg); }

nlohmann::json parseJsonFile(const std::string& path, const char* what) {
    std::ifstream f(path, std::ios::binary);
    if (!f) fail(std::string(what) + " 无法打开：" + path);
    nlohmann::json j;
    try {
        f >> j;
    } catch (const std::exception& e) {
        fail(std::string(what) + " 解析失败：" + path + "（" + e.what() + "）");
    }
    if (!j.is_object()) fail(std::string(what) + " 顶层必须是 JSON 对象：" + path);
    return j;
}

cv::Matx33d parseR(const nlohmann::json& j, const std::string& ctx) {
    if (!j.is_array() || j.size() != 3) fail(ctx + "：R 必须是 3x3 数组");
    cv::Matx33d R;
    for (int i = 0; i < 3; ++i)
        for (int k = 0; k < 3; ++k) R(i, k) = j.at(i).at(k).get<double>();
    return R;
}

cv::Vec3d parseT(const nlohmann::json& j, const std::string& ctx) {
    if (!j.is_array() || j.size() != 3) fail(ctx + "：t 必须是 [x,y,z]");
    return {j.at(0).get<double>(), j.at(1).get<double>(), j.at(2).get<double>()};
}

// 相位 png 路径（<dir>/<prefix>_<L|R>.png）
std::string pngPath(const std::string& dir, int phase, bool left) {
    return dir + "/" + kPhasePrefixLoaded[phase] + (left ? "_L.png" : "_R.png");
}

}  // namespace

// ---------------------------------------------------------------------------
// loadSession
// ---------------------------------------------------------------------------
LoadedSession loadSession(const std::string& sessionDir) {
    namespace fs = std::filesystem;
    LoadedSession s;
    s.dir = sessionDir;
    if (!fs::exists(sessionDir)) fail("会话目录不存在：" + sessionDir);

    // —— manifest ——
    const std::string manifestPath = sessionDir + "/capture.json";
    if (!fs::exists(manifestPath)) fail("manifest 缺失：" + manifestPath);
    const nlohmann::json j = parseJsonFile(manifestPath, "capture.json");

    for (const char* k : {"mode", "board", "K0", "captured"})
        if (!j.contains(k)) fail(std::string("capture.json 缺少字段 ") + k);
    s.mode = j.at("mode").get<std::string>();
    if (j.contains("device") && j.at("device").is_string())
        s.device = j.at("device").get<std::string>();
    if (j.contains("stations") && j.at("stations").is_object()) {
        const auto& st = j.at("stations");
        if (st.contains("kind") && st.at("kind").is_string())
            s.stationsKind = st.at("kind").get<std::string>();
        if (st.contains("kept") && st.at("kept").is_number_integer())
            s.manifestKept = st.at("kept").get<int>();
        if (st.contains("skippedNotes"))
            for (const auto& n : st.at("skippedNotes"))
                if (n.is_string()) s.skippedNotes.push_back(n.get<std::string>());
    }
    if (j.contains("board") && j.at("board").is_object() &&
        j.at("board").contains("json") && j.at("board").at("json").is_string())
        s.boardJsonPath = j.at("board").at("json").get<std::string>();
    if (j.contains("intrinsicsJson") && j.at("intrinsicsJson").is_string())
        s.intrinsicsJsonPath = j.at("intrinsicsJson").get<std::string>();

    // —— 板装载：board.json 全量（含锚）优先，失效则 manifest 内联降级 ——
    const auto& jb = j.at("board");
    for (const char* k : {"cols", "rows", "pitchMm"})
        if (!jb.contains(k) || !jb.at(k).is_number())
            fail(std::string("capture.json board.") + std::string(k) + " 缺失或非数值");
    const int mCols = jb.at("cols").get<int>();
    const int mRows = jb.at("rows").get<int>();
    const double mPitch = jb.at("pitchMm").get<double>();
    // 261128 双间距 manifest（旧会话缺键回退 pitchMm）
    const double mPitchX = jb.contains("pitchXMm") ? jb.at("pitchXMm").get<double>() : mPitch;
    const double mPitchY = jb.contains("pitchYMm") ? jb.at("pitchYMm").get<double>() : mPitch;
    const double mDotR = jb.contains("dotRadiusMm") ? jb.at("dotRadiusMm").get<double>() : 3.0;
    const double mBigR = jb.contains("bigDotRadiusMm") ? jb.at("bigDotRadiusMm").get<double>()
                                                       : 6.0;
    if (mCols < 3 || mRows < 3 || mPitch <= 0.0 || mPitchX <= 0.0 || mPitchY <= 0.0)
        fail("capture.json board 参数非法（cols/rows/pitch）");

    // 261128 路径解析加固：manifest 记的是相对路径（采集时相对工作目录），离线计算的工作目录
    // 可能不同——依次尝试：原样 → 相对会话目录 → 相对会话目录上两级（<运行目录>/calib_sessions/
    // <会话> → <运行目录>/）。均失效才回退内联板（无锚点）。261128 真机复算实证：工作目录一换，
    // 锚点板就装载失败 → 24 视图全被拒。
    std::vector<std::string> boardCandidates;
    if (!s.boardJsonPath.empty()) {
        boardCandidates.push_back(s.boardJsonPath);
        boardCandidates.push_back(sessionDir + "/" + s.boardJsonPath);
        boardCandidates.push_back(sessionDir + "/../../" + s.boardJsonPath);
    }
    std::string boardResolved;
    for (const auto& cand : boardCandidates)
        if (fs::exists(cand)) { boardResolved = cand; break; }

    bool jsonLoaded = false;
    if (!boardResolved.empty()) {
        try {
            const auto bcfg = scal::loadClientBoard(boardResolved);
            // 一致性对账（板 json 与 manifest 不同源＝会话身份不明——拒收）
            // 261128 口径：比对实际生效间距 pitchX/pitchY（正方形旧板＝pitchMm）
            if (bcfg.spec.cols != mCols || bcfg.spec.rows != mRows ||
                std::abs(bcfg.spec.pitchX() - mPitchX) > 1e-9 ||
                std::abs(bcfg.spec.pitchY() - mPitchY) > 1e-9 ||
                std::abs(bcfg.spec.dotRadiusMm - mDotR) > 1e-9) {
                fail("板参数不一致：manifest board(" + std::to_string(mCols) + "x" +
                     std::to_string(mRows) + "@" + std::to_string(mPitchX) + "/" +
                     std::to_string(mPitchY) + ") vs board.json(" +
                     std::to_string(bcfg.spec.cols) + "x" + std::to_string(bcfg.spec.rows) +
                     "@" + std::to_string(bcfg.spec.pitchX()) + "/" +
                     std::to_string(bcfg.spec.pitchY()) + ")：" + boardResolved);
            }
            s.board = bcfg.spec;
            jsonLoaded = true;
            s.boardHasAnchors = !s.board.bigDots.empty() || !s.board.bigDotMm.empty();
            if (!s.boardHasAnchors)
                s.boardNotes.push_back("board.json 无 bigDots 锚点（" + boardResolved +
                                       "）——锚点编号/板门控不可用");
        } catch (const std::exception& e) {
            s.boardNotes.push_back("board.json 装载失败（" + std::string(e.what()) +
                                   "）——回退 manifest 内联板（无锚点）");
        }
    } else if (!s.boardJsonPath.empty()) {
        s.boardNotes.push_back("board.json 路径失效（" + s.boardJsonPath +
                               "；已尝试原样/相对会话目录/相对运行目录）——回退 manifest 内联板"
                               "（无锚点；锚点编号/板门控不可用）");
    } else {
        s.boardNotes.push_back("manifest 未登记 board.json 路径——用内联板（无锚点）");
    }
    if (!jsonLoaded) {
        s.board = scal::BoardSpec{};
        s.board.cols = mCols;
        s.board.rows = mRows;
        s.board.pitchMm = mPitch;
        s.board.dotRadiusMm = mDotR;
        s.board.bigDotRadiusMm = mBigR;
        s.boardHasAnchors = false;
    }

    // —— K0（左目初始）＋K0R（右目初始；261122 B5 可选键——旧会话缺省=左右共用） ——
    {
        const auto& jk = j.at("K0");
        for (const char* k : {"fx", "fy", "cx", "cy"})
            if (!jk.contains(k) || !jk.at(k).is_number())
                fail(std::string("capture.json K0.") + std::string(k) + " 缺失或非数值");
        s.K0.fx = jk.at("fx").get<double>();
        s.K0.fy = jk.at("fy").get<double>();
        s.K0.cx = jk.at("cx").get<double>();
        s.K0.cy = jk.at("cy").get<double>();
        if (jk.contains("dist"))
            for (const auto& d : jk.at("dist"))
                if (d.is_number()) s.K0.dist.push_back(d.get<double>());
        if (s.K0.fx <= 0.0 || s.K0.fy <= 0.0) fail("capture.json K0 焦距非法（≤0）");
        if (j.contains("K0R") && j.at("K0R").is_object()) {
            const auto& jr = j.at("K0R");
            auto getNum = [&](const char* k, double def) {
                return jr.contains(k) && jr.at(k).is_number() ? jr.at(k).get<double>() : def;
            };
            s.K0R.fx = getNum("fx", s.K0.fx);
            s.K0R.fy = getNum("fy", s.K0.fy);
            s.K0R.cx = getNum("cx", s.K0.cx);
            s.K0R.cy = getNum("cy", s.K0.cy);
            if (jr.contains("dist"))
                for (const auto& d : jr.at("dist"))
                    if (d.is_number()) s.K0R.dist.push_back(d.get<double>());
            if (s.K0R.fx <= 0.0 || s.K0R.fy <= 0.0) fail("capture.json K0R 焦距非法（≤0）");
            s.hasK0R = true;
        }
        if (!s.hasK0R) s.K0R = s.K0;   // 旧会话无 K0R：右初始镜像左值（原共用口径）
    }

    // —— 逐站装载（captured 序） ——
    const auto& cap = j.at("captured");
    if (!cap.is_array() || cap.empty()) fail("capture.json captured 为空（无可计算站位）");
    s.stations.reserve(cap.size());
    for (size_t i = 0; i < cap.size(); ++i) {
        const auto& e = cap.at(i);
        if (!e.is_object() || !e.contains("station") || !e.contains("dir"))
            fail("capture.json captured[" + std::to_string(i) + "] 缺 station/dir");
        LoadedStation st;
        st.stationId = e.at("station").get<int>();
        st.dir = (fs::path(sessionDir) / e.at("dir").get<std::string>()).string();
        if (!fs::exists(st.dir))
            fail("站 #" + std::to_string(st.stationId) + " 目录缺失：" + st.dir);

        // 相位完整性（12 png 契约）。261128：p5 中竖 E 改为可选——主仓 08 标定灯序是
        // 五态（无 E；E 管实机恒暗不用），主程序采的会话 phasesSaved=5 须可计算
        if (e.contains("phasesSaved") && e.at("phasesSaved").is_array()) {
            const auto& ph = e.at("phasesSaved");
            if (ph.size() != 6 && ph.size() != 5)
                fail("站 #" + std::to_string(st.stationId) + " 相位不齐（phasesSaved=" +
                     std::to_string(ph.size()) + "，须 5〔无 E〕或 6；缺帧站位不参与计算）");
        }

        // 12 png 在场＋可读＋尺寸一致（p5_E 缺席则留空——激光链按空帧跳管）
        for (int p = 0; p < 6; ++p) {
            for (int side = 0; side < 2; ++side) {
                const std::string path = pngPath(st.dir, p, side == 0);
                if (!fs::exists(path) && p == 5)
                    continue;   // 261128 E 相位可选
                if (!fs::exists(path))
                    fail("站 #" + std::to_string(st.stationId) + " 缺相位图：" + path);
                cv::Mat img = cv::imread(path, cv::IMREAD_GRAYSCALE);
                if (img.empty())
                    fail("站 #" + std::to_string(st.stationId) + " 相位图不可读：" + path);
                if (img.cols <= 0 || img.rows <= 0)
                    fail("站 #" + std::to_string(st.stationId) + " 相位图尺寸非法：" + path);
                if (s.stations.empty() && p == 0 && side == 0) {
                    s.imageSize = cv::Size(img.cols, img.rows);
                } else if (img.cols != s.imageSize.width || img.rows != s.imageSize.height) {
                    fail("站 #" + std::to_string(st.stationId) + " 相位图尺寸不一致：" + path +
                         "（" + std::to_string(img.cols) + "x" + std::to_string(img.rows) +
                         " vs 首帧 " + std::to_string(s.imageSize.width) + "x" +
                         std::to_string(s.imageSize.height) + "）");
                }
                st.png[static_cast<size_t>(p * 2 + side)] = img;
            }
        }

        // pose_target.json（视图 Rtarget＋激光臂位姿源——必需）
        {
            const nlohmann::json jt =
                parseJsonFile(st.dir + "/pose_target.json", "pose_target.json");
            const std::string ctx = "站 #" + std::to_string(st.stationId) + " pose_target.json";
            if (!jt.contains("R") || !jt.contains("t")) fail(ctx + " 缺 R/t");
            st.Rtarget = parseR(jt.at("R"), ctx);
            st.tTarget = parseT(jt.at("t"), ctx);
            if (jt.contains("zMm") && jt.at("zMm").is_number())
                st.zMm = jt.at("zMm").get<double>();
            if (jt.contains("tiltDeg") && jt.at("tiltDeg").is_number())
                st.tiltDeg = jt.at("tiltDeg").get<double>();
            if (jt.contains("azimuthDeg") && jt.at("azimuthDeg").is_number())
                st.azimuthDeg = jt.at("azimuthDeg").get<double>();
            if (jt.contains("station") && jt.at("station").is_number_integer()) {
                const int idJ = jt.at("station").get<int>();
                if (idJ != st.stationId)
                    fail(ctx + " station 字段（" + std::to_string(idJ) +
                         "）与 manifest captured.station（" + std::to_string(st.stationId) +
                         "）不一致");
            }
        }
        // pose_measured.json（触发帧实测——数据质量账目；契约文件必需在场）
        {
            const nlohmann::json jm =
                parseJsonFile(st.dir + "/pose_measured.json", "pose_measured.json");
            const std::string ctx = "站 #" + std::to_string(st.stationId) + " pose_measured.json";
            if (!jm.contains("R") || !jm.contains("t")) fail(ctx + " 缺 R/t");
            st.Rmeasured = parseR(jm.at("R"), ctx);
            st.tMeasured = parseT(jm.at("t"), ctx);
            st.measuredOk = jm.contains("ok") ? jm.at("ok").get<bool>() : false;
            st.measuredInTol = jm.contains("inTol") ? jm.at("inTol").get<bool>() : false;
            auto getNum = [&](const char* k) {
                return jm.contains(k) && jm.at(k).is_number() ? jm.at(k).get<double>() : 0.0;
            };
            st.dXMm = getNum("dXMm");
            st.dYMm = getNum("dYMm");
            st.dDistMm = getNum("dDistMm");
            st.dYawDeg = getNum("dYawDeg");
            st.dPitchDeg = getNum("dPitchDeg");
            st.dRollDeg = getNum("dRollDeg");
            st.dotsUsed = jm.contains("dotsUsed") && jm.at("dotsUsed").is_number_integer()
                              ? jm.at("dotsUsed").get<int>()
                              : 0;
        }
        // temp.txt（触发帧温度；缺/坏→缺省档 25＋告警——温度在契约为可选打点）
        {
            const std::string path = st.dir + "/temp.txt";
            std::ifstream f(path, std::ios::binary);
            double t = -1.0;
            if (f) f >> t;
            if (f && t > -273.15) {
                st.tempC = t;
                st.tempValid = true;
            } else {
                s.boardNotes.push_back("站 #" + std::to_string(st.stationId) +
                                       " temp.txt 缺失或非数值——温度取缺省档 25℃");
            }
        }
        s.stations.push_back(std::move(st));
    }
    return s;
}

// ---------------------------------------------------------------------------
// buildPipelineInput（m67 calib_test_cache 视图构建同构）
// ---------------------------------------------------------------------------
SessionPipelineInput buildPipelineInput(const LoadedSession& s) {
    SessionPipelineInput in;
    in.views.reserve(s.stations.size());
    in.poseTable.reserve(s.stations.size());
    for (const auto& st : s.stations) {
        // p0 标记帧 → detectDots（m67 同检测路径：缺省参、白底黑点原帧）
        scal::DotDetectParams dp;   // 缺省（m67 calib_test_cache 口径）——左相机
        auto dL = scal::detectDots(st.png[0], dp);
        // 261122 实机右相机偏暗（点核心亮度卡缺省阈 80 边缘——L 峰 192-233 vs
        // R 峰 156-187，"too few dots 1-4"）：右帧降阈 40（暗底 med 3-8 远低，
        // minArea 60 滤噪不变）
        scal::DotDetectParams dpR = dp;
        dpR.maskThreshold = 40;
        auto dR = scal::detectDots(st.png[1], dpR);
        if (!dL.success || !dR.success) {
            in.detectionSkips.push_back("站 #" + std::to_string(st.stationId) + " p0 检测失败（L:" +
                                        (dL.success ? "ok" : dL.message) + " R:" +
                                        (dR.success ? "ok" : dR.message) + "）——视图跳过");
            continue;
        }
        scal::CameraViewData vd;
        vd.poseId = st.stationId;
        vd.Rtarget = st.Rtarget;              // pose_target.json（任务书口径）
        vd.temperature = st.tempValid ? st.tempC : 25.0;
        for (auto& d : dL.dots) vd.centersL.push_back(d.center);
        for (auto& d : dR.dots) vd.centersR.push_back(d.center);
        vd.markerGrayL = st.png[0];           // cv::Mat 引用计数共享（只读）
        vd.markerGrayR = st.png[1];
        // 261123 实机激光路径：五态激光帧入视图（p1_T..p5_E ↔ png[2..11]）
        for (int ph = 0; ph < 5; ++ph) {
            vd.laserGrayL[(size_t)ph] = st.png[(size_t)(2 + ph * 2)];
            vd.laserGrayR[(size_t)ph] = st.png[(size_t)(3 + ph * 2)];
        }
        in.views.push_back(std::move(vd));

        scal::StationTarget pt;
        pt.id = st.stationId;
        pt.R = st.Rtarget;
        pt.t = st.tTarget;
        pt.tiltDeg = st.tiltDeg;
        pt.azimuthDeg = st.azimuthDeg;
        pt.zMm = st.zMm;
        in.poseTable.push_back(std::move(pt));
        in.stationIds.push_back(st.stationId);
    }
    return in;
}

// ---------------------------------------------------------------------------
// verify 报告（e-e24 门禁输出镜像＋会话账目）
// ---------------------------------------------------------------------------
nlohmann::json serializeVerifyReport(const LoadedSession& s, const SessionPipelineInput& in,
                                     const scal::PipelineOutput& out, double tempMean) {
    nlohmann::json j;
    j["tool"] = "calib_compute";
    j["version"] = "B4 (261121)";
    {
        nlohmann::json js;
        js["dir"] = s.dir;
        js["mode"] = s.mode;
        if (!s.device.empty()) js["device"] = s.device;
        if (!s.stationsKind.empty()) js["stationsKind"] = s.stationsKind;
        js["stations"] = s.stations.size();
        js["board"] = {{"cols", s.board.cols},
                       {"rows", s.board.rows},
                       {"pitchMm", s.board.pitchMm},
                       {"dotRadiusMm", s.board.dotRadiusMm},
                       {"pointCount", s.board.pointCount()},
                       {"hasAnchors", s.boardHasAnchors}};
        js["K0"] = {{"fx", s.K0.fx},
                    {"fy", s.K0.fy},
                    {"cx", s.K0.cx},
                    {"cy", s.K0.cy},
                    {"dist", s.K0.dist}};
        js["tempMeanC"] = tempMean;
        if (!s.boardNotes.empty()) js["notes"] = s.boardNotes;
        if (!in.detectionSkips.empty()) js["detectionSkips"] = in.detectionSkips;
        // 逐站账（实测 vs 目标——采集质量留存）
        nlohmann::json stArr = nlohmann::json::array();
        for (const auto& st : s.stations) {
            stArr.push_back({{"station", st.stationId},
                             {"zMm", st.zMm},
                             {"tiltDeg", st.tiltDeg},
                             {"azimuthDeg", st.azimuthDeg},
                             {"tempC", st.tempValid ? st.tempC : -1.0},
                             {"measuredOk", st.measuredOk},
                             {"inTol", st.measuredInTol},
                             {"dXMm", st.dXMm},
                             {"dYMm", st.dYMm},
                             {"dDistMm", st.dDistMm},
                             {"dYawDeg", st.dYawDeg},
                             {"dPitchDeg", st.dPitchDeg},
                             {"dRollDeg", st.dRollDeg},
                             {"dotsUsed", st.dotsUsed}});
        }
        js["perStation"] = stArr;
        j["session"] = js;
    }
    {   // camera（e-e24 打印口径全量镜像）
        const auto& c = out.camera;
        nlohmann::json jc;
        jc["success"] = c.success;
        jc["rmsL"] = c.rmsL;
        jc["rmsR"] = c.rmsR;
        jc["rmsStereo"] = c.rmsStereo;
        jc["epipolarMean"] = c.epipolarMean;
        jc["epipolarMax"] = c.epipolarMax;
        if (!c.KL.empty()) {
            jc["fxL"] = c.KL.at<double>(0, 0);
            jc["fyL"] = c.KL.at<double>(1, 1);
            jc["cxL"] = c.KL.at<double>(0, 2);
            jc["cyL"] = c.KL.at<double>(1, 2);
        }
        if (!c.KR.empty()) {
            jc["fxR"] = c.KR.at<double>(0, 0);
            jc["fyR"] = c.KR.at<double>(1, 1);
            jc["cxR"] = c.KR.at<double>(0, 2);
            jc["cyR"] = c.KR.at<double>(1, 2);
        }
        jc["totalViews"] = out.totalViews;
        jc["usedViews"] = c.usedViews.size();
        jc["rejectedViews"] = c.rejectedViews.size();
        jc["mapFailViews"] = c.mapFailViews;
        jc["rotMismatchViews"] = c.rotMismatchViews;
        jc["eccIters"] = c.eccIters;
        jc["eccFallback"] = c.eccFallback;
        jc["validRoiL"] = c.roiL.area();
        // 261129 内参择优与板点修正账目（报告对照用）：intrinsicsFixed＝true 表示沿用现役内参只重解外参与激光；
        // boardRefined/boardRefineIters/boardDeltaMedianMm/rmsBefore→After＝板点三维修正（圆点偏心）；
        // rejectedByMono＝按单目残差剔除的站；viewRmsL/R＝逐站重投影 rms
        jc["intrinsicsFixed"] = c.intrinsicsFixed;
        jc["boardRefined"] = c.boardRefined;
        jc["boardRefineIters"] = c.boardRefineItersDone;
        jc["boardDeltaMedianMm"] = c.boardDeltaMedianMm;
        jc["rmsBeforeRefine"] = c.rmsBeforeRefine;
        jc["rmsAfterRefine"] = c.rmsAfterRefine;
        jc["rejectedByMono"] = c.rejectedByMono;
        jc["viewRmsL"] = c.viewRmsL;
        jc["viewRmsR"] = c.viewRmsR;
        jc["validRoiR"] = c.roiR.area();
        jc["anchorId"] = {{"views", c.anchorIdViews},
                          {"rejectViews", c.anchorIdRejectViews},
                          {"fallbackViews", c.anchorIdFallbackViews},
                          {"matchPx", c.anchorIdMatchPx}};
        if (!c.success) jc["message"] = c.message;
        j["camera"] = jc;
        {   // 261129 内参择优账目
            const auto& sel = out.intrinsicSelect;
            j["intrinsicSelect"] = {{"compared", sel.compared}, {"adoptedNew", sel.adoptedNew},
                                    {"rmsNewL", sel.rmsNewL}, {"rmsNewR", sel.rmsNewR},
                                    {"rmsOldL", sel.rmsOldL}, {"rmsOldR", sel.rmsOldR},
                                    {"usedNew", sel.usedNew}, {"usedOld", sel.usedOld}, {"note", sel.note}};
        }
    }
    {   // laser（逐组：前段账目＋绑定＋PJC＋门控）
        const auto& l = out.laser;
        nlohmann::json jl;
        jl["success"] = l.success;
        jl["message"] = l.message;
        nlohmann::json groups = nlohmann::json::array();
        for (const auto& g : l.groups) {
            const auto& p = g.pjc.result;
            groups.push_back({
                {"phase", g.phase}, {"name", g.name},
                {"success", g.success}, {"message", g.message},
                {"epipolarRowStep", g.epipolarRowStep},
                {"posesConsumed", g.posesConsumed}, {"posesNoPlane", g.posesNoPlane},
                {"segments", g.segments},
                {"pairs", g.pairs}, {"pairRejected", g.pairRejected},
                {"pairPlaneRms", g.pairPlaneRms}, {"framesSkipped", g.framesSkipped},
                {"gate", {{"enabled", g.gateEnabled}, {"poses", g.gatePoses},
                          {"regionFail", g.gateRegionFail}, {"noFrame", g.gateNoFrame},
                          {"droppedTotal", (double)g.gateDroppedTotal},
                          {"seenTotal", (double)g.gateSeenTotal}}},
                {"bind", {{"segmentsIn", g.bind.segmentsIn}, {"lines", g.bind.lines},
                          {"unassigned", g.bind.unassigned}, {"rejected", g.bind.rejected},
                          {"fanStepDeg", g.bind.fanStepDeg},
                          {"priorAssigned", g.bind.priorAssigned},   // 261129 先验引导绑定：归属到现役曲线的段数
                          {"priorLines", g.bind.priorLines},         //   由现役曲线成线的物理线数
                          {"newLines", g.bind.newLines}}},           //   剩余段聚类新增的物理线数
                {"posesPerLine", g.posesPerLine}, {"pointsPerLine", g.pointsPerLine},
                {"rejectedPoses", g.rejectedPoses},                  // 261129 离群站剔除：被剔站号
                {"lineRmsMm", g.lineRmsMm},
                {"pjc", {{"projectorT", {p.projectorT[0], p.projectorT[1], p.projectorT[2]}},
                         {"initialSampsonRms", p.initialSampsonRms},
                         {"finalSampsonRms", p.finalSampsonRms},
                         {"improvementRatio", p.improvementRatio},
                         {"conditionNumber", p.jacobianConditionNumber},
                         {"lineCount", p.lineCount}, {"poseCount", p.poseCount},
                         // 261129 F8 右目残差项诊断（Phase B）：是否启用、前后 uR 偏差 rms、迭代数、A 段光心
                         {"rightTermUsed", p.rightTermUsed},
                         {"urBiasPreRms", p.urBiasPreRms}, {"urBiasPostRms", p.urBiasPostRms},
                         {"phaseBIters", p.phaseBIters},
                         {"phaseAT", {p.phaseAT[0], p.phaseAT[1], p.phaseAT[2]}},
                         {"success", p.success}}},
                {"tempTableOk", g.tempTable.result.success},
            });
        }
        jl["groups"] = std::move(groups);
        j["laser"] = std::move(jl);
    }
    {   // cmtt（逐组）
        nlohmann::json arr = nlohmann::json::array();
        for (size_t gi = 0; gi < out.cmtt.size(); ++gi) {
            const auto& cm = out.cmtt[gi];
            arr.push_back({{"group", gi < out.laser.groups.size() ? out.laser.groups[gi].name : "?"},
                           {"success", cm.success}, {"message", cm.message},
                           {"sidecarBytes", (double)cm.sidecarBytes.size()},
                           {"okCount", cm.okCount()}, {"tierCount", (double)cm.tiers.size()}});
        }
        j["cmtt"] = std::move(arr);
    }
    {   // gate（三态）
        nlohmann::json items = nlohmann::json::array();
        for (const auto& it : out.gate.items)
            items.push_back({{"name", it.name},
                             {"value", it.value},
                             {"threshold", it.threshold},
                             {"pass", it.pass}});
        j["gate"] = {{"overall", out.gate.overall == scal::GateReport::Overall::Normal
                                     ? "Normal"
                                     : out.gate.overall == scal::GateReport::Overall::Degraded
                                           ? "Degraded"
                                           : "Fault"},
                     {"summary", out.gate.summary},
                     {"readyForScan", out.gate.readyForScan},
                     {"items", items}};
    }
    j["pipeline"] = {{"success", out.success}, {"message", out.message}};
    return j;
}

// ---------------------------------------------------------------------------
// runSessionCompute
// ---------------------------------------------------------------------------
SessionComputeReport runSessionCompute(const std::string& sessionDir,
                                       const std::string& outJsonPathIn,
                                       const std::string& verifyJsonPathIn,
                                       const scal::PipelineConfig* cfgIn,
                                       const scal::CalibProgressFn& onProgress) {
    namespace fs = std::filesystem;
    SessionComputeReport rep;
    rep.imageSize = cv::Size(2048, 1536);

    if (onProgress) onProgress("装载会话", 0.02, sessionDir);
    LoadedSession s = loadSession(sessionDir);
    rep.stations = (int)s.stations.size();
    {
        double sum = 0.0;
        int n = 0;
        for (const auto& st : s.stations)
            if (st.tempValid) { sum += st.tempC; ++n; }
        rep.sessionTempMeanC = n > 0 ? sum / n : 25.0;
    }

    if (onProgress) onProgress("标记点检测", 0.05, "逐站标记帧亚像素中心");
    rep.in = buildPipelineInput(s);
    if (rep.in.views.size() < 8) {
        // 261122：失败即打印跳过账目前 6 条（verify 报告此时尚未落盘——排障需要）
        std::string acct;
        for (size_t i = 0; i < rep.in.detectionSkips.size() && i < 6; ++i)
            acct += "\n  " + rep.in.detectionSkips[i];
        fail("可计算视图不足：p0 检测存活 " + std::to_string(rep.in.views.size()) +
             " 视图 < 相机链 minViews=8（跳过账目 " +
             std::to_string(rep.in.detectionSkips.size()) + " 条）" + acct);
    }

    // 路径决策：calibration.json（默认 <session>/calibration.json）＋同目录 verify_report.json
    std::string outJsonPath =
        outJsonPathIn.empty() ? (fs::path(sessionDir) / "calibration.json").string() : outJsonPathIn;
    fs::path outP(outJsonPath);
    rep.artifactsDir = outP.parent_path().empty() ? "." : outP.parent_path().string();
    rep.outJsonPath = (fs::path(rep.artifactsDir) / outP.filename()).string();
    rep.verifyJsonPath =
        verifyJsonPathIn.empty() ? (fs::path(rep.artifactsDir) / "verify_report.json").string()
                                 : verifyJsonPathIn;

    // 管线（K0/D0 左初始；右初始=manifest K0R——261122 B5 per-camera 板门控口径，
    // 旧会话无 K0R 键时镜像左值＝原左右共用行为；env 开关管线内 honored）
    cv::Mat K = cv::Mat::eye(3, 3, CV_64F);
    K.at<double>(0, 0) = s.K0.fx;
    K.at<double>(1, 1) = s.K0.fy;
    K.at<double>(0, 2) = s.K0.cx;
    K.at<double>(1, 2) = s.K0.cy;
    cv::Mat D((int)s.K0.dist.size(), 1, CV_64F);
    for (int i = 0; i < (int)s.K0.dist.size(); ++i) D.at<double>(i) = s.K0.dist[i];
    if (D.rows < 4) {   // calibrateCamera 需 ≥4 系数（不足补零——装载侧防御）
        cv::Mat D2 = cv::Mat::zeros(5, 1, CV_64F);
        D.rowRange(0, D.rows).copyTo(D2.rowRange(0, D.rows));
        D = D2;
    }
    cv::Mat KR = cv::Mat::eye(3, 3, CV_64F);
    KR.at<double>(0, 0) = s.K0R.fx;
    KR.at<double>(1, 1) = s.K0R.fy;
    KR.at<double>(0, 2) = s.K0R.cx;
    KR.at<double>(1, 2) = s.K0R.cy;
    cv::Mat DR((int)s.K0R.dist.size(), 1, CV_64F);
    for (int i = 0; i < (int)s.K0R.dist.size(); ++i) DR.at<double>(i) = s.K0R.dist[i];
    if (DR.rows < 4) {
        cv::Mat D2 = cv::Mat::zeros(5, 1, CV_64F);
        DR.rowRange(0, DR.rows).copyTo(D2.rowRange(0, DR.rows));
        DR = D2;
    }

    scal::PipelineConfig cfg;
    if (cfgIn) cfg = *cfgIn;          // 产品口径显式配置（env 开关仍可在管线内叠加——离线工具用）
    cfg.imageSize = s.imageSize;
    cfg.cameraCfg.imageSize = s.imageSize;   // 261128 缺陷修正：相机链内部尺寸原为缺省台架
    // 2048×1536（没人转抄）——矫正按错尺寸算、温表有效区域越界（invalid roi 根因）
    rep.imageSize = s.imageSize;
    rep.out = scal::runCalibPipeline(rep.in.views, rep.in.poseTable, s.board, K, D, KR, DR, cfg,
                                     onProgress);
    rep.success = rep.out.success;
    rep.message = rep.out.message;
    // 261122：相机链失败时打印锚点拒绝原因（前 8 条——排障账目）
    // 261128：有拒收即打印（前 32 条）——实机 25 站 8 站 mapFail 需逐站定位
    if (!rep.out.camera.anchorRejectNotes.empty()) {
        const size_t nPr = rep.out.camera.success ? 32 : 8;
        for (size_t i = 0; i < rep.out.camera.anchorRejectNotes.size() && i < nPr; ++i)
            std::printf("  [anchor-reject] %s\n", rep.out.camera.anchorRejectNotes[i].c_str());
    }

    if (onProgress) onProgress("落盘", 0.99, rep.artifactsDir);
    // 落盘：writeCalibArtifacts 全套（calibration.json/cmtt_laser.bin/per_view_rms.json/
    // verify/threshold_probe.json）＋verify_report.json（失败也落盘——诊断账目）
    if (!scal::writeCalibArtifacts(rep.out, rep.artifactsDir))
        fail("标定产物落盘失败：" + rep.artifactsDir);
    if (outP.filename() != "calibration.json") {
        // --out 显式给了别名：按用户路径补一份（writeCalibArtifacts 固定名之外的副本）
        std::error_code ec;
        fs::copy_file(fs::path(rep.artifactsDir) / "calibration.json", rep.outJsonPath,
                      fs::copy_options::overwrite_existing, ec);
        if (ec) fail("calibration.json 复制到指定输出路径失败：" + rep.outJsonPath);
    }
    {
        std::ofstream f(rep.verifyJsonPath, std::ios::binary);
        if (!f) fail("verify 报告写入失败：" + rep.verifyJsonPath);
        f << serializeVerifyReport(s, rep.in, rep.out, rep.sessionTempMeanC).dump(2) << "\n";
    }
    return rep;
}

}  // namespace calibcap
