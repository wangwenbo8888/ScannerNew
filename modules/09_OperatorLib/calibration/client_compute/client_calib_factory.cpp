// client_calib_factory.cpp -- 客户端标定结果 → 厂家格式标定档（261128；设计见 client_calib_factory.h）
// 温表子文档直接取各温表算子（厂家同款算子）结果的 toJson()——与厂家现役文件同构。
#include "client_calib_factory.h"

#include "laser/laser_bridge.h"
#include "laser/pjc_wrapper.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <string>

namespace Scanner {
namespace calibration {

namespace {

using nlohmann::json;

// cv::Mat → 嵌套数组（按行；T 3×1 → [[x],[y],[z]]）
json matToArray(const cv::Mat& m) {
    json rows = json::array();
    for (int r = 0; r < m.rows; ++r) {
        json row = json::array();
        for (int c = 0; c < m.cols; ++c) row.push_back(m.at<double>(r, c));
        rows.push_back(std::move(row));
    }
    return rows;
}

json vec3(const cv::Vec3d& v) { return json::array({v(0), v(1), v(2)}); }

// 畸变系数 → 一行二维数组 [[k1,k2,p1,p2,k3]]（厂家口径；D 不论 1×n 还是 n×1 都按元素排成一行）。
// 261129 事故：曾写成 json::array({matToArray(D)}) → 三层嵌套，DataManager matFromJson 读第三层时
// get<double>() 抛 type_error，扫描启动线程无保护 → abort。消费端（CalibrationRepository）只认二维。
json distToArray(const cv::Mat& D) {
    json row = json::array();
    if (!D.empty()) {
        CV_Assert(D.type() == CV_64F && D.dims == 2);
        for (int r = 0; r < D.rows; ++r)
            for (int c = 0; c < D.cols; ++c) row.push_back(D.at<double>(r, c));
    }
    return json::array({std::move(row)});
}

// 温表网格反推：相对参考温的最低/最高温＋档距（结果不存参数，从表读）
void tempGrid(const std::vector<double>& temps, double refTemp, double& tMin, double& tMax, double& step) {
    tMin = tMax = step = 0.0;
    if (temps.empty()) return;
    tMin = tMax = temps.front() - refTemp;
    for (double t : temps) {
        tMin = std::min(tMin, t - refTemp);
        tMax = std::max(tMax, t - refTemp);
    }
    if (temps.size() >= 2) step = temps[1] - temps[0];
}

std::string dump(const json& j) { return j.dump(2) + "\n"; }

json rectJson(const cv::Rect& r) {
    return {{"x", r.x}, {"y", r.y}, {"w", r.width}, {"h", r.height}};
}

}  // namespace

// ============================================================================
// 相机档
// ============================================================================
std::string buildFactoryCameraJson(const scal::CameraChainOutput& c, int totalViews,
                                   const cv::Size& imageSize) {
    json j;
    j["schema"] = "factory_calib.camera_calib.v1";
    j["_producer"] = "LeadScannerK2 客户端标定（09 calibration/client_compute，261128）";
    j["_note"] = "rvecs/tvecs 为板中心原点系（客户端标定链口径）；扫描链不读这两项";

    const auto& ti = c.tempIntrinsic;
    j["cte"] = ti.success ? ti.cte : 2.36e-05;
    j["referenceTemp"] = ti.success ? ti.referenceTemp : 22.5;
    {
        double tMin = 0.0, tMax = 0.0, step = 0.0;
        if (ti.success && !ti.table.empty()) {
            std::vector<double> temps;
            for (const auto& e : ti.table) temps.push_back(e.temperature);
            tempGrid(temps, ti.referenceTemp, tMin, tMax, step);
        }
        j["tempRangeMin"] = tMin;
        j["tempRangeMax"] = tMax;
        j["tempStep"] = step;
    }
    j["imageSize"] = json::array({imageSize.width, imageSize.height});

    // —— 内参（dist_coeffs 为二维数组——厂家口径）——
    const int used = static_cast<int>(c.usedViews.size());
    auto side = [&](const cv::Mat& K, const cv::Mat& D, double rms, const std::vector<cv::Mat>& rvecs,
                    const std::vector<cv::Mat>& tvecs) {
        json s;
        s["camera_matrix"] = matToArray(K);
        s["dist_coeffs"] = distToArray(D);
        s["rms_error"] = rms;
        s["valid_frame_count"] = used;
        json rv = json::array(), tv = json::array();
        for (const auto& r : rvecs) rv.push_back(matToArray(r));
        for (const auto& t : tvecs) tv.push_back(matToArray(t));
        s["rvecs"] = std::move(rv);
        s["tvecs"] = std::move(tv);
        s["per_view_errors"] = json::array();
        return s;
    };
    j["intrinsic"] = {
        {"left", side(c.KL, c.DL, c.rmsL, c.rvecsL, c.tvecsL)},
        {"right", side(c.KR, c.DR, c.rmsR, c.rvecsR, c.tvecsR)},
        {"reproj_error_mean", 0.5 * (c.rmsL + c.rmsR)},
        {"reproj_error_std", std::abs(c.rmsL - c.rmsR)},
        {"total_frames_input", totalViews},
        {"valid_frames_count", used},
    };

    // —— 外参（E/F 由 R、T 推导：E=[t]×R，t=T/|T|；F=KR⁻ᵀ·E·KL⁻¹）——
    {
        json e;
        e["R"] = matToArray(c.R);
        e["T"] = matToArray(c.T);
        e["camera_matrix_l"] = matToArray(c.KL);
        e["camera_matrix_r"] = matToArray(c.KR);
        e["dist_coeffs_l"] = distToArray(c.DL);
        e["dist_coeffs_r"] = distToArray(c.DR);
        e["success"] = c.success;
        e["stereoReprojError"] = c.rmsStereo;
        e["epipolarErrorMean"] = c.epipolarMean;
        e["epipolarErrorStd"] = 0.0;
        e["epipolarErrorMax"] = c.epipolarMax;
        e["perViewEpipolarErrors"] = json::array();
        e["perViewErrors"] = json::array();
        e["message"] = c.success ? "" : c.message;
        e["qualityFlag"] = c.success ? 0 : 1;
        {
            cv::Matx33d R(c.R), KL(c.KL), KR(c.KR);
            cv::Vec3d t(c.T.at<double>(0), c.T.at<double>(1), c.T.at<double>(2));
            const double nt = cv::norm(t);
            if (nt > 1e-12) {
                t *= 1.0 / nt;
                const cv::Matx33d tx(0, -t(2), t(1), t(2), 0, -t(0), -t(1), t(0), 0);
                const cv::Matx33d E = tx * R;
                const cv::Matx33d F = KR.inv().t() * E * KL.inv().t();
                e["E"] = json::array({json::array({E(0, 0), E(0, 1), E(0, 2)}),
                                      json::array({E(1, 0), E(1, 1), E(1, 2)}),
                                      json::array({E(2, 0), E(2, 1), E(2, 2)})});
                e["F"] = json::array({json::array({F(0, 0), F(0, 1), F(0, 2)}),
                                      json::array({F(1, 0), F(1, 1), F(1, 2)}),
                                      json::array({F(2, 0), F(2, 1), F(2, 2)})});
            }
        }
        j["extrinsic"] = std::move(e);
    }

    // —— 矫正五件套＋有效区域（α=1：厂家口径）——
    {
        json rc;
        rc["R1"] = matToArray(c.R1);
        rc["R2"] = matToArray(c.R2);
        rc["P1"] = matToArray(c.P1);
        rc["P2"] = matToArray(c.P2);
        rc["Q"] = matToArray(c.Q);
        rc["message"] = "";
        rc["qualityFlag"] = 0;
        rc["success"] = true;
        rc["validRoiLeft"] = rectJson(c.roiL);
        rc["validRoiRight"] = rectJson(c.roiR);
        j["rectify"] = std::move(rc);
    }

    // —— 温表 ×4（相机内参左右各一＋外参＋矫正；算子 toJson 与厂家子文档同构）——
    if (c.tempIntrinsic.success) j["intrinsicTempTableL"] = c.tempIntrinsic.toJson();
    if (c.tempIntrinsicR.success) j["intrinsicTempTableR"] = c.tempIntrinsicR.toJson();
    if (c.tempExtrinsic.success) j["extrinsicTempTable"] = c.tempExtrinsic.toJson();
    if (c.tempRectify.success) j["stereoRectifyTempTable"] = c.tempRectify.toJson();
    if (c.boardRefined) {   // 261129 板点修正摘要（私有键，装载端忽略）：slots=[槽位, dx, dy, dz, 观测数]…
        nlohmann::json slots = nlohmann::json::array();
        for (size_t i = 0; i < c.boardDelta.size(); ++i)
            if (c.boardObsCount[i] > 0)
                slots.push_back({i, c.boardDelta[i][0], c.boardDelta[i][1], c.boardDelta[i][2], c.boardObsCount[i]});
        j["_boardRefinement"] = {{"rmsBefore", c.rmsBeforeRefine}, {"rmsAfter", c.rmsAfterRefine},
                                 {"deltaMedianMm", c.boardDeltaMedianMm},
                                 {"rejectedByMono", c.rejectedByMono}, {"slots", std::move(slots)}};
    }

    return dump(j);
}

// ============================================================================
// 激光档（一组）
// ============================================================================
std::string buildFactoryLaserJson(const calib::laser::LaserGroupResult& g,
                                  const calib::CurveMapTempTableResult* cmtt,
                                  const std::string& binName, double epipolarRowStep) {
    const auto& p = g.pjc.result;
    const auto& d = g.pjc.diag;
    json j;
    j["schema"] = "factory_calib.laser_calib.v2";
    j["build"] = "client-calib-261128";
    j["status"] = g.success ? "ok" : "error";
    j["verdict"] = !g.success ? "FAULT"
                  : (p.finalSampsonRms <= 0.15 ? "PASS" : "DEGRADED");
    {
        json pjc;
        pjc["acceptance"] = json::object();     // 厂家 A1~A7 细项验收本链未实现——留空
        pjc["baseline"] = d.baselineMm;
        {
            json curves = json::array();
            for (size_t k = 0; k < p.emissionCurves.size(); ++k) {
                const auto& c = p.emissionCurves[k];
                json cf = json::array();
                for (int q = 0; q < 6; ++q) cf.push_back(c.coeffs[q]);
                curves.push_back({{"coeffs", std::move(cf)},
                                  {"discriminant", c.discriminant},
                                  {"lineId", (k < p.usedLineIdx.size() ? p.usedLineIdx[k] : static_cast<int>(k)) + 1},
                                  {"pointCount", c.pointCount}});
            }
            pjc["emissionCurves"] = std::move(curves);
        }
        pjc["epipolarRowStep"] = epipolarRowStep;
        pjc["f"] = d.fx;
        pjc["principalPoint"] = json::array({d.principal.x, d.principal.y});
        pjc["projectorT"] = vec3(p.projectorT);
        //（initialT 为求解器初值而非结果，多线结果不携带——本档不记）
        pjc["initialSampsonRms"] = p.initialSampsonRms;
        pjc["finalSampsonRms"] = p.finalSampsonRms;
        pjc["improvementRatio"] = p.improvementRatio;
        pjc["jacobianConditionNumber"] = p.jacobianConditionNumber;
        pjc["lineCount"] = p.lineCount;
        pjc["poseCount"] = p.poseCount;
        pjc["totalPointCount"] = p.totalPointCount;
        // F8 右目残差项诊断：取结果实际值（261129 人工批准启用，cfg.pjcRightTerm；算子默认仍 false）
        pjc["rightTermUsed"] = p.rightTermUsed;
        pjc["urBiasPreRms"] = p.urBiasPreRms;
        pjc["urBiasPostRms"] = p.urBiasPostRms;
        pjc["urGateCount"] = p.urGateCount;
        pjc["urRowCount"] = p.urRowCount;
        pjc["urCrossAngleMedianDeg"] = p.urCrossAngleMedianDeg;
        {
            json perLine = json::array();
            for (const auto& ld : p.perLine)
                perLine.push_back({{"lineIdx", ld.lineIdx},
                                   {"meanPoseWeight", ld.meanPoseWeight},
                                   {"outlierRatio", ld.outlierRatio},
                                   {"p95", ld.p95},
                                   {"pointCount", ld.pointCount},
                                   {"rms", ld.rms}});
            pjc["perLine"] = std::move(perLine);
        }
        j["pjc"] = std::move(pjc);
    }
    // 虚拟相机（矫正左系）：K=P1 3×3、R=I、T=光心
    {
        json K = json::array();
        for (int r = 0; r < 3; ++r) {
            json row = json::array();
            for (int c = 0; c < 3; ++c) row.push_back(g.virtualK(r, c));
            K.push_back(std::move(row));
        }
        j["virtualK"] = std::move(K);
        j["virtualR"] = json::array({json::array({1.0, 0.0, 0.0}),
                                     json::array({0.0, 1.0, 0.0}),
                                     json::array({0.0, 0.0, 1.0})});
        j["virtualT"] = vec3(p.projectorT);
    }
    // 激光外参温表（左/右双表；算子 toJson 与厂家子文档同构）
    if (g.tempTable.result.success) j["laserExtrinsicTempTable"] = g.tempTable.result.toJson();
    // 激光温度表（CMTT sidecar）信息块
    {
        json cm;
        cm["path"] = binName;
        cm["success"] = (cmtt != nullptr && cmtt->success);
        cm["message"] = cm["success"] ? std::string("4-14 ok") : std::string("CMTT 未生成");
        cm["sha256"] = "";                    // 未计算（运行期不校验；现役文件此字段仅供追溯）
        cm["gridHash"] = cmtt ? cmtt->gridHash : 0;
        cm["clampedRatio"] = cmtt ? cmtt->clampedRatio : 0.0f;
        if (cmtt) {
            double base = 0.0, step = 0.0;
            int okCount = 0;
            for (size_t k = 0; k < cmtt->tiers.size(); ++k) {
                if (cmtt->tiers[k].ok) ++okCount;
                if (cmtt->tiers[k].flags & 1) base = cmtt->tiers[k].temperature;   // bit0＝参考档
            }
            if (cmtt->tiers.size() >= 2)
                step = cmtt->tiers[1].temperature - cmtt->tiers[0].temperature;
            cm["tempBase"] = base;
            cm["tempStep"] = step;
            cm["tierCount"] = static_cast<int>(cmtt->tiers.size());
            cm["tierCountOk"] = okCount;
        } else {
            cm["tempBase"] = 0.0;
            cm["tempStep"] = 0.0;
            cm["tierCount"] = 0;
            cm["tierCountOk"] = 0;
        }
        j["curveMapTempTable"] = std::move(cm);
    }
    j["haveCurveMapTable"] = (cmtt != nullptr && cmtt->success);
    j["haveLaserExtrin"] = g.tempTable.result.success;
    j["haveVirtualPose"] = g.success;
    j["posesProcessed"] = p.poseCount;
    j["accumulatedPoints3D"] = p.totalPointCount;
    // 绑定账目（追溯用；厂家格式无此键——多余键装载端忽略）
    {
        json b;
        b["group"] = g.name;
        b["segments"] = g.bind.segmentsIn;
        b["lines"] = g.bind.lines;
        b["unassigned"] = g.bind.unassigned;
        b["rejected"] = g.bind.rejected;
        b["fanStepDeg"] = g.bind.fanStepDeg;
        b["posesPerLine"] = g.posesPerLine;
        b["lineRmsMm"] = g.lineRmsMm;
        j["_binding"] = std::move(b);
    }
    return dump(j);
}

// ============================================================================
// 全套
// ============================================================================
ClientCalibFactoryFiles buildFactoryCalibFiles(const scal::PipelineOutput& out,
                                               const cv::Size& imageSize) {
    ClientCalibFactoryFiles ff;
    const auto& c = out.camera;
    if (!c.success || c.KL.empty() || c.DL.empty() || c.R.empty() || c.Q.empty()) {
        ff.message = "相机标定未成功，无法生成厂家格式标定档";
        return ff;
    }
    ff.cameraOk = true;
    const std::string cam = buildFactoryCameraJson(c, out.totalViews, imageSize);
    ff.files.push_back({"calibration.json", cam});
    ff.files.push_back({"camera_calib.json", cam});

    // 激光组 → 文件名（T/V 为现役部署的两份；C/D 的 JSON 现役未部署，随档留存备查）
    static const struct {
        const char* group;
        const char* jsonName;
        const char* binName;
    } kGroup[4] = {
        {"T", "laser_calib.json", "curve_map_temp_table.bin"},
        {"V", "laser_calib_right_skew.json", "curve_map_temp_table_V.bin"},
        {"D", "laser_calib_D.json", "curve_map_temp_table_D.bin"},
        {"C", "laser_calib_C.json", "curve_map_temp_table_C.bin"},
    };
    for (const auto& g : out.laser.groups) {
        const int gi = g.phase;
        if (gi < 0 || gi > 3) continue;
        const std::string name = kGroup[gi].group;
        if (!g.success) {
            ff.notes.push_back(name + " 组激光拟合失败：" + g.message);
            continue;
        }
        const calib::CurveMapTempTableResult* cm = nullptr;
        if (gi < static_cast<int>(out.cmtt.size()) && out.cmtt[static_cast<size_t>(gi)].success)
            cm = &out.cmtt[static_cast<size_t>(gi)];
        ff.files.push_back({kGroup[gi].jsonName,
                            buildFactoryLaserJson(g, cm, kGroup[gi].binName, g.epipolarRowStep)});
        if (cm && !cm->sidecarBytes.empty()) {
            ff.files.push_back({kGroup[gi].binName,
                                std::string(cm->sidecarBytes.begin(), cm->sidecarBytes.end())});
        } else {
            ff.notes.push_back(name + " 组激光温度表未生成——该组现役温表文件保留"
                               "（与新的相机参数不完全配套，建议重新标定）");
        }
    }
    return ff;
}

}  // namespace calibration
}  // namespace Scanner
