// client_calib_compute.cpp -- 客户端标定计算链对外入口实现（薄封装：显式配置→会话计算→
// 结果映射→厂家格式档）
#include "client_calib_compute.h"

#include "client_calib_factory.h"
#include "loader/session_loader.h"
#include "pipeline/calib_pipeline.h"

#include <opencv2/core.hpp>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace Scanner {
namespace calibration {

namespace {

double at(const cv::Mat& m, int r, int c) {
    return (m.empty() || m.type() != CV_64F) ? 0.0 : m.at<double>(r, c);
}

const char* unitOf(const std::string& name) {
    // 门禁项单位（精度弹窗展示用）：误差类 px，其余无单位
    if (name == "intrinsicRmsL" || name == "intrinsicRmsR" || name == "stereoReproj" ||
        name == "epipolarMean")
        return "px";
    return "";
}

}  // namespace

ClientCalibComputeResult runClientCalibCompute(const std::string& sessionDir,
                                               const std::string& outDir,
                                               const ClientCalibComputeConfig& cfg,
                                               const ClientCalibProgressFn& onProgress) {
    ClientCalibComputeResult r;
    r.sessionDir = sessionDir;
    r.overall = "Fault";
    try {
        // 产品口径显式配置（不走 env）：锚点编号作 ID 源（新标准板必需）；相机内外参走 09 算子的
        // 客户端标定接口（261129：逐帧二维圆心＋已知三维点，各帧点数可不同）；实机激光帧源＋板门控
        scal::PipelineConfig pc;
        pc.cameraCfg.anchorIdEnabled = true;
        pc.cameraCfg.useFactoryKernels = true;   // 261121~261128 曾因算子只收规则棋盘而走裸调——已回到算子
        pc.cameraCfg.minDotsPerView = std::max(0, cfg.minDotsPerView);
        pc.laserCfg.source = calib::laser::LaserChainConfig::Source::Real;
        pc.laserCfg.boardGate = true;
        pc.laserCfg.pjcMinPoses = std::max(3, cfg.pjcMinPoses);
        pc.laserCfg.pjcRightTerm = cfg.pjcRightTerm;
        pc.laserCfg.scanOperatorsJson = cfg.scanOperatorsJson.empty()
                                              ? std::string("config/fivechain_operators.json")
                                              : cfg.scanOperatorsJson;
        if (cfg.legacyLaserFrontend) pc.laserCfg.frontend = calib::laser::LaserChainConfig::Frontend::Legacy;
        if (cfg.scanChainMask) pc.laserCfg.frontend = calib::laser::LaserChainConfig::Frontend::ScanChain;
        {
            // 先验＝现役标定档（即将被本次标定替换的文件）：T/V 激光档＋相机档 R1
            namespace fs = std::filesystem;
            fs::path dir(cfg.priorLaserDir.empty()
                             ? (cfg.scanOperatorsJson.empty() ? std::string("config") : cfg.scanOperatorsJson)
                             : cfg.priorLaserDir);
            if (dir.has_filename() && fs::exists(dir) && !fs::is_directory(dir)) dir = dir.parent_path();
            const auto laserOf = [&](const char* fn) {
                const fs::path p = dir / fn;
                return fs::exists(p) ? p.string() : std::string();
            };
            pc.laserCfg.priorLaserJson[0] = laserOf("laser_calib.json");
            pc.laserCfg.priorLaserJson[1] = laserOf("laser_calib_right_skew.json");
            // 261130：D/C 也读先验（本链保存后 config/ 才有；厂家未提供）。无先验时 D 每次走平面 RANSAC，
            // 绑定随 GPU 浮点抖动变化、光心沿竖直公共轴随机落点（同键 uR 两次运行差 p95 35px）；有先验则确定。
            pc.laserCfg.priorLaserJson[2] = laserOf("laser_calib_D.json");
            pc.laserCfg.priorLaserJson[3] = laserOf("laser_calib_C.json");
            const fs::path camPath = dir / "camera_calib.json";
            if (fs::exists(camPath)) {
                std::ifstream fc(camPath);
                nlohmann::json jc;
                fc >> jc;
                std::function<void(const nlohmann::json&, std::vector<double>&)> flat =
                    [&](const nlohmann::json& x, std::vector<double>& v) {
                    if (x.is_array()) { for (const auto& e : x) flat(e, v); } else v.push_back(x.get<double>());
                };
                std::vector<double> v;
                flat(jc.at("rectify").at("R1"), v);
                if (v.size() == 9) {
                    pc.laserCfg.priorR1 = cv::Mat(3, 3, CV_64F);
                    std::copy(v.begin(), v.end(), pc.laserCfg.priorR1.ptr<double>(0));
                }
                // 261129 内参择优：现役 K/D（左右各 3×3＋畸变前 5 系数）
                auto readSide = [&](const char* side, cv::Mat& K, cv::Mat& Dm) {
                    const auto& s = jc.at("intrinsic").at(side);
                    v.clear(); flat(s.at("camera_matrix"), v);
                    if (v.size() != 9) return;
                    K = cv::Mat(3, 3, CV_64F);
                    std::copy(v.begin(), v.end(), K.ptr<double>(0));
                    v.clear(); flat(s.at("dist_coeffs"), v);
                    if (v.size() < 4) { K.release(); return; }
                    v.resize(5, 0.0);
                    Dm = cv::Mat(1, 5, CV_64F);
                    std::copy(v.begin(), v.begin() + 5, Dm.ptr<double>(0));
                };
                try {
                    readSide("left", pc.priorKL, pc.priorDL);
                    readSide("right", pc.priorKR, pc.priorDR);
                } catch (const std::exception&) { pc.priorKL.release(); }
            }
            pc.intrinsicSelect = cfg.intrinsicSelect && !pc.priorKL.empty() && cfg.externalCameraJson.empty();
            pc.intrinsicAdoptMargin = cfg.intrinsicAdoptMargin;
        }
        // —— 诊断覆盖（离线工具命令行；主程序不传即全走扫描链配置 scanParamsFromJson）——
        if (cfg.stegerSigmaOverride > 0 || cfg.stegerLowOverride > 0 || cfg.stegerMaxLineWidthOverride >= 0)
            pc.laserCfg.scanParamsFromJson = false;                      // 诊断覆盖优先于扫描链配置
        if (cfg.stegerSigmaOverride > 0) pc.laserCfg.stegerSigmaScan = cfg.stegerSigmaOverride;
        if (cfg.stegerLowOverride > 0) pc.laserCfg.stegerLowThresholdScan = cfg.stegerLowOverride;
        if (cfg.stegerMaxLineWidthOverride >= 0) pc.laserCfg.stegerMaxLineWidth = cfg.stegerMaxLineWidthOverride;
        pc.laserCfg.sepLaserKillSizeSide[0] = cfg.sepKillOverrideL;
        pc.laserCfg.sepLaserKillSizeSide[1] = cfg.sepKillOverrideR;
        if (cfg.priorTolOverride > 0) pc.laserCfg.priorTolPx = cfg.priorTolOverride;
        if (cfg.sepThresholdOverride >= 0) {
            pc.laserCfg.sepThreshold = cfg.sepThresholdOverride;
            pc.laserCfg.scanParamsFromJson = false;       // 阈值覆盖优先于扫描链配置
            pc.laserCfg.sepAdaptive = false;               // 显式定值 → 关自适应（261201）
        }
        if (cfg.sepAdaptiveOverride >= 0)                  // 261201 --sep-adaptive 0/1（最后生效，可覆盖上一行）
            pc.laserCfg.sepAdaptive = cfg.sepAdaptiveOverride != 0;
        pc.cameraOnly = cfg.cameraOnly;
        if (!cfg.externalCameraJson.empty()) {   // 261129 诊断：读厂家相机档
            std::ifstream fj(cfg.externalCameraJson);
            if (!fj) throw std::runtime_error("相机档打不开：" + cfg.externalCameraJson);
            nlohmann::json jc;
            fj >> jc;
            auto flat = [](const nlohmann::json& a) {   // 任意层嵌套数组 → 扁平 double（厂家档矩阵/向量层数不一）
                std::vector<double> v;
                std::function<void(const nlohmann::json&)> f = [&](const nlohmann::json& x) {
                    if (x.is_array()) { for (const auto& e : x) f(e); }
                    else v.push_back(x.get<double>());
                };
                f(a);
                return v;
            };
            auto toMat = [&](const nlohmann::json& a, int rows, int cols) {
                const auto v = flat(a);
                if (static_cast<int>(v.size()) != rows * cols)
                    throw std::runtime_error("相机档矩阵尺寸不符：" + std::to_string(v.size()) +
                                             " vs " + std::to_string(rows * cols));
                cv::Mat m(rows, cols, CV_64F);
                std::copy(v.begin(), v.end(), m.ptr<double>(0));
                return m;
            };
            auto distOf = [&](const nlohmann::json& side) {   // 取前 5 系数（k1,k2,p1,p2,k3）
                auto v = flat(side.at("dist_coeffs"));
                if (v.size() < 4) throw std::runtime_error("相机档畸变系数不足 4 个");
                v.resize(5, 0.0);
                cv::Mat m(1, 5, CV_64F);
                std::copy(v.begin(), v.begin() + 5, m.ptr<double>(0));
                return m;
            };
            const auto& il = jc.at("intrinsic").at("left");
            const auto& ir = jc.at("intrinsic").at("right");
            pc.xKL = toMat(il.at("camera_matrix"), 3, 3); pc.xDL = distOf(il);
            pc.xKR = toMat(ir.at("camera_matrix"), 3, 3); pc.xDR = distOf(ir);
            const auto& ex = jc.at("extrinsic"); const auto& rc = jc.at("rectify");
            pc.xR = toMat(ex.at("R"), 3, 3); pc.xT = toMat(ex.at("T"), 3, 1);
            pc.xR1 = toMat(rc.at("R1"), 3, 3); pc.xR2 = toMat(rc.at("R2"), 3, 3);
            pc.xP1 = toMat(rc.at("P1"), 3, 4); pc.xP2 = toMat(rc.at("P2"), 3, 4);
            pc.xQ = toMat(rc.at("Q"), 4, 4);
        }
        pc.cameraCfg.keepDiagnostics = !cfg.dumpPointsDir.empty();   // 导出诊断点集时才保留

        const std::string outJson =
            outDir.empty() ? std::string()
                           : (std::filesystem::path(outDir) / "calibration.json").string();
        const calibcap::SessionComputeReport rep =
            calibcap::runSessionCompute(sessionDir, outJson, "", &pc, onProgress);

        const auto& out = rep.out;
        const auto& c = out.camera;
        r.success = out.success;
        r.message = out.message;
        r.overall = out.gate.overall == scal::GateReport::Overall::Normal
                        ? "Normal"
                        : (out.gate.overall == scal::GateReport::Overall::Degraded ? "Degraded"
                                                                                  : "Fault");
        r.readyForScan = out.gate.readyForScan;
        r.gateSummary = out.gate.summary;
        for (const auto& it : out.gate.items)
            r.metrics.push_back({it.name, unitOf(it.name), it.value, it.threshold, it.pass});

        r.viewsTotal = out.totalViews;
        r.viewsUsed = static_cast<int>(c.usedViews.size());
        r.mapFailViews = c.mapFailViews;
        r.rmsL = c.rmsL; r.rmsR = c.rmsR; r.rmsStereo = c.rmsStereo;
        r.epipolarMean = c.epipolarMean;
        r.fxL = at(c.KL, 0, 0); r.fyL = at(c.KL, 1, 1); r.cxL = at(c.KL, 0, 2); r.cyL = at(c.KL, 1, 2);
        r.fxR = at(c.KR, 0, 0); r.fyR = at(c.KR, 1, 1); r.cxR = at(c.KR, 0, 2); r.cyR = at(c.KR, 1, 2);
        r.rectFocal = at(c.P1, 0, 0);
        // 261129 相机链账目回填（结果摘要/报告用）：内参择优结论、板点修正前后残差与剔除站数
        r.intrinsicCompared = out.intrinsicSelect.compared;
        r.intrinsicAdoptedNew = out.intrinsicSelect.compared ? out.intrinsicSelect.adoptedNew : true;
        r.rmsNewL = out.intrinsicSelect.rmsNewL; r.rmsNewR = out.intrinsicSelect.rmsNewR;
        r.rmsOldL = out.intrinsicSelect.rmsOldL; r.rmsOldR = out.intrinsicSelect.rmsOldR;
        r.intrinsicNote = out.intrinsicSelect.note;
        r.boardRefined = c.boardRefined;
        r.boardDeltaMedianMm = c.boardDeltaMedianMm;
        r.rmsBeforeRefine = c.rmsBeforeRefine;
        r.rmsAfterRefine = c.rmsAfterRefine;
        r.rejectedByMono = static_cast<int>(c.rejectedByMono.size());

        r.laserOk = out.laser.success;
        for (const auto& g : out.laser.groups) {
            ClientCalibLaserGroup x;
            x.name = g.name;
            x.ok = g.success;
            x.lines = static_cast<int>(g.posesPerLine.size());
            x.poses = g.posesConsumed;
            x.segments = g.segments;
            x.pjcRms = g.pjc.result.finalSampsonRms;
            x.fanStepDeg = g.bind.fanStepDeg;
            x.projectorT[0] = g.pjc.result.projectorT[0];
            x.projectorT[1] = g.pjc.result.projectorT[1];
            x.projectorT[2] = g.pjc.result.projectorT[2];
            x.rightTerm = g.pjc.result.rightTermUsed;
            x.urBiasPre = g.pjc.result.urBiasPreRms;
            x.urBiasPost = g.pjc.result.urBiasPostRms;
            x.message = g.message;
            if (g.phase == 0) {                 // 主组 T
                r.pjcRms = g.pjc.result.finalSampsonRms;
                r.pjcCondition = g.pjc.result.jacobianConditionNumber;
                r.lineCount = g.pjc.result.lineCount;
            }
            r.laserGroups.push_back(std::move(x));
        }
        if (!out.cmtt.empty()) {
            r.cmttOk = out.cmtt[0].success;
            r.cmttTiers = static_cast<int>(out.cmtt[0].tiers.size());
            r.cmttMessage = out.cmtt[0].message;
        }
        if (!r.cmttOk) r.cmttMessage += r.cmttMessage.empty() ? "主组温表未生成" : "";

        r.artifactsDir = rep.artifactsDir;
        r.calibJsonPath = rep.outJsonPath;
        r.verifyJsonPath = rep.verifyJsonPath;

        // 厂家格式标定档（"确认保存"用）：相机链成功即可出相机档；激光/温表按组
        if (c.success) {
            auto ff = buildFactoryCalibFiles(out, rep.imageSize);
            r.factoryFiles = std::move(ff.files);
            r.factoryNotes = std::move(ff.notes);
        }

        if (!cfg.dumpPointsDir.empty()) {
            // 逐线 3D 点导出（小端）：magic i32 / version i32 / lineCount i32 / 逐线 poseCount i32 /
            //   逐姿态 poseId i32, nPts i32, nPts×3×f32
            namespace fs = std::filesystem;
            std::error_code ec;
            fs::create_directories(cfg.dumpPointsDir, ec);
            auto putI32 = [](std::ofstream& f, int32_t v) {
                f.write(reinterpret_cast<const char*>(&v), 4);
            };
            for (const auto& g : out.laser.groups) {
                if (g.linePoints.empty()) continue;
                std::ofstream f(fs::path(cfg.dumpPointsDir) / (g.name + ".bin"), std::ios::binary | std::ios::trunc);
                putI32(f, 0x4C4E5054);
                putI32(f, 1);
                putI32(f, static_cast<int32_t>(g.linePoints.size()));
                for (size_t li = 0; li < g.linePoints.size(); ++li) {
                    const auto& poses = g.linePoints[li];
                    putI32(f, static_cast<int32_t>(poses.size()));
                    for (size_t pi = 0; pi < poses.size(); ++pi) {
                        putI32(f, pi < g.linePoseIds[li].size() ? g.linePoseIds[li][pi] : -1);
                        putI32(f, static_cast<int32_t>(poses[pi].points3d.size()));
                        for (const auto& q : poses[pi].points3d) {
                            const float v[3] = {q[0], q[1], q[2]};
                            f.write(reinterpret_cast<const char*>(v), 12);
                        }
                    }
                }
            }
            // 相机链进标定的匹配点（camera.bin）：magic i32 / version i32 / nViews i32 / 逐视图 viewIdx i32,
            //   nPts i32, 逐点 obj xyz f32 ＋ rawL uv f32 ＋ rawR uv f32 ＋ useL uv f32 ＋ useR uv f32
            //   （viewIdx＝views 下标，与厂家档 rvecs/tvecs 同序；raw＝算子链原始圆心，use＝偏心补偿后）
            if (!out.camera.diagObj.empty()) {
                std::ofstream f(fs::path(cfg.dumpPointsDir) / "camera.bin", std::ios::binary | std::ios::trunc);
                putI32(f, 0x43414D50);
                putI32(f, 1);
                const size_t nv = out.camera.diagObj.size();
                putI32(f, static_cast<int32_t>(nv));
                for (size_t i = 0; i < nv; ++i) {
                    const int vi = i < out.camera.usedViews.size() ? out.camera.usedViews[i] : -1;
                    const auto& o = out.camera.diagObj[i];
                    putI32(f, vi);
                    putI32(f, static_cast<int32_t>(o.size()));
                    for (size_t k = 0; k < o.size(); ++k) {
                        const float v[11] = {o[k].x, o[k].y, o[k].z,
                                             out.camera.diagRawL[i][k].x, out.camera.diagRawL[i][k].y,
                                             out.camera.diagRawR[i][k].x, out.camera.diagRawR[i][k].y,
                                             out.camera.diagUseL[i][k].x, out.camera.diagUseL[i][k].y,
                                             out.camera.diagUseR[i][k].x, out.camera.diagUseR[i][k].y};
                        f.write(reinterpret_cast<const char*>(v), sizeof(v));
                    }
                }
            }
        }

        if (onProgress) onProgress("完成", 1.0, r.gateSummary);
    } catch (const std::exception& e) {
        r.success = false;
        r.message = std::string("客户端标定计算异常：") + e.what();
        r.overall = "Fault";
        if (onProgress) onProgress("失败", 1.0, r.message);
    }
    return r;
}

}  // namespace calibration
}  // namespace Scanner
