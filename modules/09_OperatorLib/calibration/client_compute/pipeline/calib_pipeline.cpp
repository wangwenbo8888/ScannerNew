// 261128 并入自沙盒 sandbox/sandbox_client_calib/src/pipeline/calib_pipeline.cpp（客户端标定计算链并入
// 主仓 09）。并入时改造：① 图像尺寸转抄进相机链（原缺省台架尺寸致矫正/温表有效区域越界）；
// ② 激光链逐组（T/V/D/C）各自出 CMTT 温表；③ 温表口径对齐厂家现役（22.5℃；激光温表 10 档 ×
// 4℃ 下 2 上 7、深度窗 [200,500]、行距随激光链）；④ 门禁/序列化/落盘按组。此后以主仓为准。
#include "pipeline/calib_pipeline.h"

#include "laser/laser_bridge.h"

#include "cmtt_cuda.h"
#include "curve_map_temp_table.h"

#include <opencv2/calib3d.hpp>

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

namespace scal {

// ============ 质量门禁（三态：Normal 全过 / Degraded 有未过但产物齐 / Fault 关键产物缺）============
GateReport evaluateGate(const PipelineOutput& out, const GateThresholds& th) {
    GateReport r;
    auto& c = out.camera;
    auto mkItem = [&](const std::string& n, double v, double t, bool pass) {
        r.items.push_back({n, v, t, pass});
    };

    // 关键产物：相机三件套 / 主激光组（T）/ 主组温表
    const bool stereoMissing = c.KL.empty() || c.R.empty() || c.Q.empty();
    const bool laserMissing = !out.laser.success;
    bool cmttMissing = true;
    if (!out.cmtt.empty() && out.cmtt[0].success && !out.cmtt[0].sidecarBytes.empty())
        cmttMissing = false;

    // 1~4. 相机：内参 RMS（左右）、立体重投影、极线
    mkItem("intrinsicRmsL", c.rmsL, th.intrinsicRmsMax, c.rmsL <= th.intrinsicRmsMax);
    mkItem("intrinsicRmsR", c.rmsR, th.intrinsicRmsMax, c.rmsR <= th.intrinsicRmsMax);
    mkItem("stereoReproj", c.rmsStereo, th.stereoReprojMax, c.rmsStereo <= th.stereoReprojMax);
    mkItem("epipolarMean", c.epipolarMean, th.epipolarMeanMax, c.epipolarMean <= th.epipolarMeanMax);
    // 5. 激光平面拟合：各成功组的残差/条件数逐组出项；汇总项取最差者
    {
        double rms = 0.0, cond = 0.0;
        for (const auto& g : out.laser.groups) {
            if (!g.success) continue;
            const double grms = g.pjc.result.finalSampsonRms;
            const double gcond = g.pjc.result.jacobianConditionNumber;
            mkItem("pjcRms_" + g.name, grms, th.pjcRmsMax, grms <= th.pjcRmsMax);
            mkItem("pjcCondition_" + g.name, gcond, th.pjcConditionMax, gcond <= th.pjcConditionMax);
            rms = std::max(rms, grms);
            cond = std::max(cond, gcond);
        }
        mkItem("pjcCondition", cond, th.pjcConditionMax, cond <= th.pjcConditionMax);
        mkItem("pjcRms", rms, th.pjcRmsMax, rms <= th.pjcRmsMax);
    }
    // 6. 温表档数（相机矫正温表）
    {
        int entries = 0;
        if (c.tempRectify.success) entries = c.tempRectify.tableSize;
        mkItem("tempTableEntries", entries, th.tempTableEntriesMin, entries >= th.tempTableEntriesMin);
    }
    // 7. validRoi
    mkItem("validRoiL", c.roiL.area(), 1, c.roiL.area() > 0);
    // 8. 映射失败视图占比（允许少量站位因缺点/编号失败被拒）
    {
        const double ratio = out.totalViews > 0 ? static_cast<double>(c.mapFailViews) / out.totalViews : 1.0;
        mkItem("mapFailRatio", ratio, 0.2, ratio <= 0.2);
    }
    // 9. 剔除视图占比
    {
        const double ratio = out.totalViews > 0 ? static_cast<double>(c.rejectedViews.size()) / out.totalViews : 1.0;
        mkItem("rejectedRatio", ratio, 0.3, ratio <= 0.3);
    }
    // 10. 主组温表非空
    {
        const size_t bytes = out.cmtt.empty() ? 0 : out.cmtt[0].sidecarBytes.size();
        mkItem("cmttSize", static_cast<double>(bytes), 1000, bytes > 1000);
    }
    // 11~12. 主激光组 / 相机链成功；13. 各激光组（有线段者）全部拟合成功
    //        （261129：单线激光组——绑定线数 <2——一条线定不了光心，本就无法联合标定，不计失败）
    mkItem("laserSuccess", out.laser.success ? 1 : 0, 1, out.laser.success);
    mkItem("cameraSuccess", c.success ? 1 : 0, 1, c.success);
    {
        int failed = 0, present = 0;
        for (const auto& g : out.laser.groups) {
            if (g.segments <= 0) continue;       // 无激光数据的组不计（如深孔 C 帧太暗）
            if (!g.success && g.bind.lines < 2) continue;   // 单线组（如 C）：不可联合标定，不计
            ++present;
            if (!g.success) ++failed;
        }
        mkItem("laserGroupsFailed", failed, 0, failed == 0);
    }
    // 14. 逐组温表：拟合成功的组都应有温表
    {
        int missing = 0;
        for (size_t gi = 0; gi < out.laser.groups.size(); ++gi) {
            if (!out.laser.groups[gi].success) continue;
            if (gi >= out.cmtt.size() || !out.cmtt[gi].success || out.cmtt[gi].sidecarBytes.empty()) ++missing;
        }
        mkItem("cmttGroupsMissing", missing, 0, missing == 0);
    }

    int passCount = 0;
    std::string fails;
    for (auto& it : r.items) {
        if (it.pass) { ++passCount; continue; }
        if (!fails.empty()) fails += ", ";
        fails += it.name + "(" + std::to_string(it.value) + "/" + std::to_string(it.threshold) + ")";
    }
    const int total = static_cast<int>(r.items.size());
    if (stereoMissing || laserMissing || cmttMissing) {
        r.overall = GateReport::Overall::Fault;
        r.summary = "calib gate FAULT (missing: " +
                    std::string(stereoMissing ? "stereo " : "") +
                    std::string(laserMissing ? "laser " : "") +
                    std::string(cmttMissing ? "cmtt" : "") + ")";
    } else if (passCount == total) {
        r.overall = GateReport::Overall::Normal;
        r.summary = "calib gate " + std::to_string(passCount) + "/" + std::to_string(total) + " pass";
    } else {
        r.overall = GateReport::Overall::Degraded;
        r.summary = "calib gate " + std::to_string(passCount) + "/" + std::to_string(total) +
                    " pass | fail: " + fails;
    }
    r.ok = (r.overall != GateReport::Overall::Fault);
    r.readyForScan = (r.overall == GateReport::Overall::Normal);
    return r;
}

// ============ 序列化（内部格式：stereo/tempTables/laser/cmtt/pjc/planeMap/quality/meta）============
static nlohmann::json matToJson(const cv::Mat& m) {
    if (m.empty()) return nullptr;
    nlohmann::json arr = nlohmann::json::array();
    cv::Mat d = m.reshape(1, 1);
    for (int i = 0; i < d.cols; ++i) arr.push_back(d.at<double>(0, i));
    return arr;
}

static nlohmann::json gateItems(const GateReport& gate) {
    nlohmann::json items = nlohmann::json::array();
    for (auto& it : gate.items)
        items.push_back({{"name", it.name}, {"value", it.value},
                         {"threshold", it.threshold}, {"pass", it.pass}});
    return items;
}

nlohmann::json serializeCalib(const PipelineOutput& out) {
    using nlohmann::json;
    json j;
    auto& c = out.camera;
    j["stereo"] = {
        {"cameraMatrixL", matToJson(c.KL)}, {"distCoeffsL", matToJson(c.DL)},
        {"cameraMatrixR", matToJson(c.KR)}, {"distCoeffsR", matToJson(c.DR)},
        {"R", matToJson(c.R)}, {"T", matToJson(c.T)},
        {"R1", matToJson(c.R1)}, {"R2", matToJson(c.R2)},
        {"P1", matToJson(c.P1)}, {"P2", matToJson(c.P2)}, {"Q", matToJson(c.Q)},
        {"rmsIntrinsicL", c.rmsL}, {"rmsIntrinsicR", c.rmsR},
        {"rmsStereo", c.rmsStereo}, {"epipolarMean", c.epipolarMean},
    };
    {   // 相机温表（内参左右各一＋外参＋矫正）
        json tt;
        if (c.tempIntrinsic.success) tt["intrinsicL"] = c.tempIntrinsic.toJson();
        if (c.tempIntrinsicR.success) tt["intrinsicR"] = c.tempIntrinsicR.toJson();
        if (c.tempExtrinsic.success) tt["extrinsic"] = c.tempExtrinsic.toJson();
        if (c.tempRectify.success) tt["rectify"] = c.tempRectify.toJson();
        j["tempTables"] = std::move(tt);
    }
    {   // 激光链（逐组）
        json groups = json::array();
        for (const auto& g : out.laser.groups) {
            const auto& p = g.pjc.result;
            json x = {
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
                          {"fanStepDeg", g.bind.fanStepDeg}}},
                {"posesPerLine", g.posesPerLine}, {"pointsPerLine", g.pointsPerLine},
                {"lineRmsMm", g.lineRmsMm},
                {"pjc", {{"projectorT", {p.projectorT[0], p.projectorT[1], p.projectorT[2]}},
                         {"initialSampsonRms", p.initialSampsonRms},
                         {"finalSampsonRms", p.finalSampsonRms},
                         {"improvementRatio", p.improvementRatio},
                         {"conditionNumber", p.jacobianConditionNumber},
                         {"lineCount", p.lineCount}, {"poseCount", p.poseCount},
                         {"success", p.success}}},
                {"tempTableOk", g.tempTable.result.success},
            };
            if (g.tempTable.result.success)
                j["tempTables"]["laserExtrinsic_" + g.name] = g.tempTable.result.toJson();
            groups.push_back(std::move(x));
        }
        j["laser"] = {{"success", out.laser.success}, {"message", out.laser.message},
                      {"groups", std::move(groups)}};
    }
    {   // 激光温表（逐组）
        json arr = json::array();
        for (size_t gi = 0; gi < out.cmtt.size(); ++gi) {
            const auto& cm = out.cmtt[gi];
            arr.push_back({{"group", gi < out.laser.groups.size() ? out.laser.groups[gi].name : "?"},
                           {"success", cm.success}, {"message", cm.message},
                           {"sidecarBytes", (double)cm.sidecarBytes.size()},
                           {"okCount", cm.okCount()},
                           {"tierCount", (double)cm.tiers.size()}});
        }
        j["cmtt"] = std::move(arr);
    }
    {   // 261129 板点修正（逐槽位名义坐标＋修正量＋观测数）
        nlohmann::json slots = nlohmann::json::array();
        for (size_t i = 0; i < c.boardDelta.size(); ++i)
            slots.push_back({{"slot", i},
                             {"nominal", {c.boardNominal[i].x, c.boardNominal[i].y, c.boardNominal[i].z}},
                             {"delta", {c.boardDelta[i][0], c.boardDelta[i][1], c.boardDelta[i][2]}},
                             {"obs", c.boardObsCount[i]}});
        {   // 261129 内参择优账目
            const auto& sel = out.intrinsicSelect;
            j["intrinsicSelect"] = {{"compared", sel.compared}, {"adoptedNew", sel.adoptedNew},
                                    {"rmsNewL", sel.rmsNewL}, {"rmsNewR", sel.rmsNewR},
                                    {"rmsOldL", sel.rmsOldL}, {"rmsOldR", sel.rmsOldR},
                                    {"usedNew", sel.usedNew}, {"usedOld", sel.usedOld}, {"note", sel.note}};
        }
        j["boardRefinement"] = {
            {"applied", c.boardRefined}, {"iterations", c.boardRefineItersDone},
            {"rmsBefore", c.rmsBeforeRefine}, {"rmsAfter", c.rmsAfterRefine},
            {"deltaMedianMm", c.boardDeltaMedianMm}, {"rejectedByMono", c.rejectedByMono},
            {"viewRmsL", c.viewRmsL}, {"viewRmsR", c.viewRmsR}, {"slots", std::move(slots)}};
    }
    j["planeMap"] = {
        {"totalPairs", (double)out.laser.planeMap.totalPairs},
        {"cmttSize", out.cmtt.empty() ? 0.0 : (double)out.cmtt[0].sidecarBytes.size()},
    };
    j["quality"] = {
        {"overall", out.gate.overall == GateReport::Overall::Normal ? "Normal"
                    : out.gate.overall == GateReport::Overall::Degraded ? "Degraded" : "Fault"},
        {"summary", out.gate.summary},
        {"readyForScan", out.gate.readyForScan},
        {"items", gateItems(out.gate)},
    };
    j["meta"] = {
        {"version", "client-calib-main-1"},
        {"timestamp", std::chrono::duration_cast<std::chrono::seconds>(
                          std::chrono::system_clock::now().time_since_epoch()).count()},
        {"referenceTemp", 22.5},
        {"tempStep", 0.5},
        {"rectAlpha", 1.0},
    };
    return j;
}

bool writeCalibArtifacts(const PipelineOutput& out, const std::string& dir) {
    try {
        std::filesystem::create_directories(dir);
        {
            std::ofstream f(dir + "/calibration.json");
            f << serializeCalib(out).dump(2) << "\n";
        }
        // 逐组 CMTT sidecar
        for (size_t gi = 0; gi < out.cmtt.size(); ++gi) {
            if (out.cmtt[gi].sidecarBytes.empty()) continue;
            const std::string name = gi < out.laser.groups.size() ? out.laser.groups[gi].name : std::to_string(gi);
            std::ofstream f(dir + "/cmtt_laser_" + name + ".bin", std::ios::binary);
            f.write(reinterpret_cast<const char*>(out.cmtt[gi].sidecarBytes.data()),
                    static_cast<std::streamsize>(out.cmtt[gi].sidecarBytes.size()));
        }
        {   // 留存：逐视图 RMS
            nlohmann::json jr = nlohmann::json::array();
            for (double v : out.camera.viewRms) jr.push_back(v);
            std::ofstream f(dir + "/per_view_rms.json");
            f << jr.dump(2) << "\n";
        }
        if (out.camera.boardRefined) {   // 261129 板点修正结果（随会话保存；追溯/复用）
            nlohmann::json jb;
            jb["_note"] = "标定板圆点三维修正（mm，板系）：refined = nominal + delta；obs=左右合计观测数（0=未观测）";
            jb["rmsBefore"] = out.camera.rmsBeforeRefine;
            jb["rmsAfter"] = out.camera.rmsAfterRefine;
            jb["deltaMedianMm"] = out.camera.boardDeltaMedianMm;
            jb["iterations"] = out.camera.boardRefineItersDone;
            jb["rejectedByMono"] = out.camera.rejectedByMono;
            nlohmann::json slots = nlohmann::json::array();
            for (size_t i = 0; i < out.camera.boardDelta.size(); ++i)
                slots.push_back({{"slot", i},
                    {"nominal", {out.camera.boardNominal[i].x, out.camera.boardNominal[i].y, out.camera.boardNominal[i].z}},
                    {"delta", {out.camera.boardDelta[i][0], out.camera.boardDelta[i][1], out.camera.boardDelta[i][2]}},
                    {"obs", out.camera.boardObsCount[i]}});
            jb["slots"] = std::move(slots);
            std::ofstream fb(dir + "/board_refined.json");
            fb << jb.dump(2) << "\n";
        }
        std::filesystem::create_directories(dir + "/verify");
        {
            nlohmann::json jp;
            for (auto& it : out.gate.items)
                jp[it.name] = {{"value", it.value}, {"threshold", it.threshold}, {"pass", it.pass}};
            std::ofstream f(dir + "/verify/threshold_probe.json");
            f << jp.dump(2) << "\n";
        }
        return true;
    } catch (...) { return false; }
}

// ============ B 段总装 ============
namespace {
// env 覆盖（离线工具用；产品侧走 PipelineConfig 显式字段）：值 "1" 开；其余（含未设）关。
bool envFlag(const char* name) {
    const char* v = std::getenv(name);
    return v && v[0] == '1';
}
// cv::Mat 形态初始内参 → 链内形态（makeBoardRegion K0 理想像面路线消费）
scal::CameraIntrinsics toRenderK(const cv::Matx33d& K, const cv::Mat& D) {
    std::vector<double> d;
    if (!D.empty()) d.assign(D.begin<double>(), D.end<double>());
    return scal::CameraIntrinsics(K(0, 0), K(1, 1), K(0, 2), K(1, 2), std::move(d));
}
}  // namespace

PipelineOutput runCalibPipeline(
    const std::vector<CameraViewData>& views,
    const std::vector<scal::StationTarget>& poseTable,
    const scal::BoardSpec& board,
    const cv::Matx33d& K0L, const cv::Mat& D0L,
    const cv::Matx33d& K0R, const cv::Mat& D0R,
    const PipelineConfig& cfgIn,
    const CalibProgressFn& onProgress) {
    PipelineOutput out;
    out.totalViews = static_cast<int>(views.size());

    PipelineConfig cfg = cfgIn;
    if (envFlag("CALIB_BOARD_GATE")) cfg.laserCfg.boardGate = true;
    if (envFlag("CALIB_ANCHOR_ID")) cfg.cameraCfg.anchorIdEnabled = true;
    if (const char* md = std::getenv("CALIB_MIN_DOTS"); md && std::atoi(md) > 0)
        cfg.cameraCfg.minDotsPerView = std::atoi(md);
    if (envFlag("CALIB_BARE_KERNELS")) cfg.cameraCfg.useFactoryKernels = false;
    if (const char* mp = std::getenv("CALIB_MIN_POSES"); mp && std::atoi(mp) >= 3)
        cfg.laserCfg.pjcMinPoses = std::atoi(mp);
    if (envFlag("CALIB_CAMERA_ONLY")) cfg.cameraOnly = true;
    // 261128 缺陷修正：图像尺寸转抄进相机链——相机链内部用自己那份缺省台架尺寸
    //（2048×1536），没人把会话实测尺寸抄过去：矫正按错尺寸算（α=0 下矫正焦距随尺寸变）、
    // 矫正温表有效区域越界 → 温表生成 invalid roi
    cfg.cameraCfg.imageSize = cfg.imageSize;
    // 激光外参温表与相机矫正温表同参考温（温表生成器要求两表参考温一致）
    cfg.laserCfg.tempSpec.refTemp = cfg.refTemp;

    // 相机链
    if (onProgress) onProgress("相机标定", 0.10, "内参＋立体外参＋矫正");
    out.camera = runCameraChain(views, board, K0L, D0L, K0R, D0R, cfg.cameraCfg);
    out.usedViews = static_cast<int>(out.camera.usedViews.size());
    if (!out.camera.success) {
        out.message = "camera chain fail: " + out.camera.message;
        out.gate = evaluateGate(out, cfg.gateCfg);
        return out;
    }
    // 261129 内参择优：A（全参数解，上面已得）vs B（内参固定为现役，只解位姿/外参）。规则（人工定）：新解须在
    // 左右两侧都比现役好 ≥ intrinsicAdoptMargin（默认 25%）才采用新解，否则沿用现役 K/D——设备相对出厂只有
    // 小变化，重解内参的收益抵不过把噪声拟进内参的风险。仅在未外部指定相机参数（cfg.xKL 空）且有现役内参时做。
    if (cfg.intrinsicSelect && !cfg.priorKL.empty() && cfg.xKL.empty()) {
        if (onProgress) onProgress("相机标定", 0.25, "内参择优：现役内参下重解位姿与外参");
        auto& sel = out.intrinsicSelect;
        sel.rmsNewL = out.camera.rmsL;          // 先记 A 臂全体存活站的 rms（下方有公共站集时覆盖）
        sel.rmsNewR = out.camera.rmsR;
        sel.usedNew = static_cast<int>(out.camera.usedViews.size());
        try {
            // B 臂：内参锁现役（fixIntrinsics＋fixK/D），其余同 A
            scal::CameraChainConfig cfgB = cfg.cameraCfg;
            cfgB.fixIntrinsics = true;
            cfgB.fixKL = cfg.priorKL; cfgB.fixDL = cfg.priorDL;
            cfgB.fixKR = cfg.priorKR; cfgB.fixDR = cfg.priorDR;
            auto camB = runCameraChain(views, board, K0L, D0L, K0R, D0R, cfgB);
            if (camB.success) {
                sel.compared = true;
                // 公平比较：两臂剔除的站可能不同，取公共存活视图集，各按自己的 K/D 在同一批站上算均方根
                std::vector<int> common;
                for (int v : out.camera.usedViews)
                    if (std::find(camB.usedViews.begin(), camB.usedViews.end(), v) != camB.usedViews.end())
                        common.push_back(v);
                // rmsOn：在子集 sub 上，按 used→perView 的下标对应关系汇总逐站 rms（站数 <4 不改用全体 rms）
                auto rmsOn = [](const std::vector<int>& used, const std::vector<double>& perView,
                                const std::vector<int>& sub, double* outRms) {
                    double s2 = 0.0;
                    size_t n = 0;
                    for (int v : sub) {
                        const auto it = std::find(used.begin(), used.end(), v);
                        if (it == used.end() || perView.size() != used.size()) continue;
                        const double r = perView[static_cast<size_t>(it - used.begin())];
                        s2 += r * r;
                        ++n;
                    }
                    *outRms = n ? std::sqrt(s2 / static_cast<double>(n)) : 0.0;
                };
                double aL = out.camera.rmsL, aR = out.camera.rmsR, bL = camB.rmsL, bR = camB.rmsR;
                if (common.size() >= 4) {
                    rmsOn(out.camera.usedViews, out.camera.viewRmsL, common, &aL);
                    rmsOn(out.camera.usedViews, out.camera.viewRmsR, common, &aR);
                    rmsOn(camB.usedViews, camB.viewRmsL, common, &bL);
                    rmsOn(camB.usedViews, camB.viewRmsR, common, &bR);
                }
                sel.rmsNewL = aL;
                sel.rmsNewR = aR;
                sel.rmsOldL = bL;
                sel.rmsOldR = bR;
                sel.usedOld = static_cast<int>(common.size());
                const double m = 1.0 - cfg.intrinsicAdoptMargin;     // 现役能拟合同样好（差不到余量）→ 沿用现役
                sel.adoptedNew = aL <= m * bL && aR <= m * bR;
                if (!sel.adoptedNew) out.camera = std::move(camB);    // 沿用现役内参
                out.usedViews = static_cast<int>(out.camera.usedViews.size());
                out.perViewRms = out.camera.viewRms;
            } else {
                sel.note = "现役内参臂失败：" + camB.message;
            }
        } catch (const std::exception& e) {
            sel.note = std::string("现役内参臂异常：") + e.what();
        }
    }

    // 诊断：相机专用模式（跳过激光/温表）
    if (cfg.cameraOnly) {
        out.success = true;
        out.message = "camera-only mode: camera chain ok（激光/CMTT 跳过）";
        out.gate = evaluateGate(out, cfg.gateCfg);
        return out;
    }

    if (!cfg.xKL.empty()) {   // 261129 诊断：激光链用给定相机参数（位姿保留——板系位姿与矫正系无关）
        auto& c = out.camera;
        c.KL = cfg.xKL.clone(); c.DL = cfg.xDL.clone();
        c.KR = cfg.xKR.clone(); c.DR = cfg.xDR.clone();
        c.R = cfg.xR.clone(); c.T = cfg.xT.clone();
        c.R1 = cfg.xR1.clone(); c.R2 = cfg.xR2.clone();
        c.P1 = cfg.xP1.clone(); c.P2 = cfg.xP2.clone(); c.Q = cfg.xQ.clone();
        c.roiL = cv::Rect(0, 0, cfg.imageSize.width, cfg.imageSize.height);
        c.roiR = c.roiL;
    }

    // 激光链（实机帧：逐姿态提取配对重建 → 逐组绑定 → PJC → 外参温表）
    if (onProgress) onProgress("激光标定", 0.50, "激光线提取·跨姿态绑定·平面拟合");
    try {
        const scal::CameraIntrinsics k0l = toRenderK(K0L, D0L);
        const scal::CameraIntrinsics k0r = toRenderK(K0R, D0R);
        int laserStages = 0;   // 261129 逐组阶段文字：进度 0.50→0.78 随阶段数推进
        out.laser = calib::laser::RunLaserChainFromPoses(
            poseTable, out.camera, board, cfg.laserCfg, &views, &k0l, &k0r,
            [&](const std::string& s) {
                if (!onProgress) return;
                const double f = std::min(0.78, 0.50 + 0.02 * static_cast<double>(laserStages++));
                onProgress("激光标定", f, s);
            });
    } catch (const std::exception& e) {
        out.laser.success = false;
        out.laser.message = std::string("laser chain exception: ") + e.what();
    }
    if (!out.laser.success) {
        out.message = "激光链失败：" + out.laser.message;
        out.gate = evaluateGate(out, cfg.gateCfg);
        return out;
    }

    // 激光温度表（CMTT）：逐组；厂家现役口径——10 档 × 4℃（下 2 上 7）、深度窗
    // [100,1000]（261129 对齐厂家部署件表头，见 CalibPipelineConfig 注）、rowStep 随激光链（与扫描链同栅格）。
    // CUDA 引擎失败回落 CPU。
    if (onProgress) onProgress("温度补偿表", 0.85, "激光温度表（CMTT）");
    out.cmtt.resize(out.laser.groups.size());
    for (size_t gi = 0; gi < out.laser.groups.size(); ++gi) {
        auto& g = out.laser.groups[gi];
        if (!g.success) continue;
        try {
            auto& rect = out.camera.tempRectify;   // 引用避免 move-only 拷贝
            auto& lext = g.tempTable.result;
            calib::CurveMapTempTableGenParams p;
            p.referenceTemp = cfg.refTemp;
            p.tiersBelow = cfg.cmttTiersBelow;
            p.tiersAbove = cfg.cmttTiersAbove;
            p.tempStep = static_cast<float>(cfg.cmttTempStep);
            p.rowStep = cfg.laserCfg.epipolarRowStep;   // 与激光链单源
            p.depthMin = cfg.cmttDepthMin;
            p.depthMax = cfg.cmttDepthMax;
            p.tierThreads = 1;                          // 线程数无关确定性
            bool usedCuda = false;
            if (cfg.cmttEngine != "cpu") {
                try {
                    calib::CmttCudaGenerator gen(p);
                    out.cmtt[gi] = gen.Generate(g.pjc.result.emissionCurves, rect, lext, cfg.imageSize);
                    usedCuda = true;
                } catch (const std::exception& e) {
                    out.cmtt[gi].message = std::string("CMTT cuda fallback: ") + e.what() + "; ";
                }
            }
            if (!usedCuda || !out.cmtt[gi].success) {
                calib::CurveMapTempTableGenerator gen(p);
                out.cmtt[gi] = gen.Generate(g.pjc.result.emissionCurves, rect, lext, cfg.imageSize);
                if (usedCuda) out.cmtt[gi].message += "cuda engine failed, cpu rerun";
            }
            out.cmtt[gi].message += (usedCuda && out.cmtt[gi].success)
                                        ? std::string(" [engine=cuda]")
                                        : std::string(" [engine=cpu]");
        } catch (const std::exception& e) {
            out.cmtt[gi].success = false;
            out.cmtt[gi].message = std::string("CMTT exception: ") + e.what();
        }
    }

    // 质量门
    if (onProgress) onProgress("质量门禁", 0.97, "");
    out.gate = evaluateGate(out, cfg.gateCfg);
    out.success = out.camera.success && out.laser.success;
    out.message = out.gate.summary;
    return out;
}

}  // namespace scal
