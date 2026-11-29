// client_calib_compute.cpp -- 客户端标定计算链对外入口实现（薄封装：显式配置→会话计算→
// 结果映射→厂家格式档）
#include "client_calib_compute.h"

#include "client_calib_factory.h"
#include "loader/session_loader.h"
#include "pipeline/calib_pipeline.h"

#include <opencv2/core.hpp>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>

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
        // 产品口径显式配置（不走 env）：锚点编号作 ID 源（新标准板必需）；裸 OpenCV 路径
        //（部分网格时工厂内核要求全帧等点数）；实机激光帧源＋板范围门控
        scal::PipelineConfig pc;
        pc.cameraCfg.anchorIdEnabled = true;
        pc.cameraCfg.useFactoryKernels = false;
        pc.cameraCfg.minDotsPerView = std::max(0, cfg.minDotsPerView);
        pc.laserCfg.source = calib::laser::LaserChainConfig::Source::Real;
        pc.laserCfg.boardGate = true;
        pc.laserCfg.pjcMinPoses = std::max(3, cfg.pjcMinPoses);
        pc.cameraOnly = cfg.cameraOnly;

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
