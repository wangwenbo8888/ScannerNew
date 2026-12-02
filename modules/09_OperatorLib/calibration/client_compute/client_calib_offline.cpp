// client_calib_offline.cpp -- 客户端标定计算链离线入口（261128 并入主仓；开发/验证用）
//
// 读采集会话目录 → 走主程序同一份计算代码（runClientCalibCompute）→ 落盘＋控制台摘要。
// 不接设备：算法迭代用已采会话离线验证，结果与主程序流程一致。
//
// 用法：client_calib_offline --session <会话目录> [--out-dir <产物目录>] [--min-dots N]
//                                  [--min-poses N] [--camera-only] [--dump-dir <目录>] [--dump-points <目录>]
//   产物：--dump-dir 厂家格式标定档另存到该目录（查看/对拍用，不动 config/）
//         --dump-points 逐激光组逐物理线的 3D 点导出到该目录（离线对拍用）
//         --camera-json <json> 外部相机档（跳过相机链，直接用给定内外参跑激光链）
//   对照臂（默认＝主程序口径，改任一项即偏离产线，仅用于离线实验）：
//         --no-right-term 关闭 PJC 右目残差项（默认开，261129 人工批准）
//         --legacy-frontend 激光前端退回沙盒口径（默认＝扫描链同款 mask_separation＋Steger σ=4）
//         --no-intrinsic-select 关闭内参择优（默认开：新解两侧都优 ≥25% 才采用，见 --adopt-margin）
//         --prior-tol <px> 先验归属容差（默认 6）  --prior-dir <目录> 先验激光档目录（默认 config/；
//           261130 诊断：用上一次输出当先验复跑，验证"保存后再标定"的稳定性）
//   前端参数覆盖（默认取扫描链 fivechain_operators.json；--scanchain-mask 仅掩膜分离走扫描链口径）：
//         --scan-operators <json>  --sep-threshold <灰度>（给定即关自适应）  --sep-adaptive 0|1（默认 1＝自适应，0＝定值 150/80 对照臂）
//         --sep-kill-l/-r <核>  --steger-sigma/-low/-maxw
//         诊断：环境变量 CALIB_SEP_ADAPTIVE_LOG=1 逐帧打印自适应阈值（P50/P99.9/T）
// 退出码：0=管线成功（门禁结论见摘要）｜1=管线失败｜2=参数错｜3=会话异常
#include "client_calib_compute.h"

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <string>

namespace {

void usage(const char* argv0) {
    std::printf(
        "用法：%s --session <会话目录> [--out-dir <产物目录>] [--min-dots N] [--min-poses N]\n"
        "                                  [--camera-only] [--camera-json <json>] [--dump-dir <目录>]\n"
        "                                  [--dump-points <目录>] [--prior-dir <目录>] [--scan-operators <json>]\n"
        "  读取采集会话（capture.json ＋ station_XX/），运行客户端标定计算链（相机链＋激光链＋温表），\n"
        "  落盘 calibration.json ＋ verify_report.json（＋逐组温表），打印精度摘要。\n"
        "  对照臂：--no-right-term / --legacy-frontend / --no-intrinsic-select / --adopt-margin / --prior-tol\n"
        "  前端覆盖：--scanchain-mask / --sep-threshold / --sep-adaptive 0|1 / --sep-kill-l / --sep-kill-r / --steger-sigma / --steger-low / --steger-maxw\n",
        argv0);
}

// 结果摘要：相机链（含板点修正/内参择优两段账目）＋逐激光组（线数/姿态/线段/残差/光心/右目项）
void printResult(const Scanner::calibration::ClientCalibComputeResult& r) {
    std::printf("—— 标定结果 ——\n");
    std::printf("  视图 %d/%d（映射失败 %d）\n", r.viewsUsed, r.viewsTotal, r.mapFailViews);
    if (r.fxL > 0.0) {
        std::printf("  相机链：rmsL=%.4f rmsR=%.4f stereo=%.4f 极线=%.4f (px)\n", r.rmsL, r.rmsR,
                    r.rmsStereo, r.epipolarMean);
        std::printf("           fxL=%.2f fyL=%.2f cxL=%.2f cyL=%.2f | fxR=%.2f fyR=%.2f cxR=%.2f cyR=%.2f\n",
                    r.fxL, r.fyL, r.cxL, r.cyL, r.fxR, r.fyR, r.cxR, r.cyR);
        std::printf("           矫正焦距=%.2f（厂家现役 1224.32）\n", r.rectFocal);
        // 261129 板点修正（圆点偏心三维修正）：修正前后残差、修正量中位、按单目残差剔除的站数
        if (r.boardRefined)
            std::printf("           板点修正：残差 %.4f → %.4f px，圆点修正量中位 %.4f mm，剔除离群站 %d\n",
                        r.rmsBeforeRefine, r.rmsAfterRefine, r.boardDeltaMedianMm, r.rejectedByMono);
        // 261129 内参择优：新解 vs 现役两侧 rms 对照，结论＝采用新解或沿用现役
        if (r.intrinsicCompared)
            std::printf("           内参择优：新解 %.4f/%.4f px vs 现役内参 %.4f/%.4f px → %s%s\n",
                        r.rmsNewL, r.rmsNewR, r.rmsOldL, r.rmsOldR,
                        r.intrinsicAdoptedNew ? "采用新解内参" : "沿用现役内参（只重解外参与激光）",
                        r.intrinsicNote.empty() ? "" : ("（" + r.intrinsicNote + "）").c_str());
        else if (!r.intrinsicNote.empty())
            std::printf("           内参择优：%s\n", r.intrinsicNote.c_str());
    }
    for (const auto& g : r.laserGroups) {
        char rt[80];
        if (g.rightTerm) std::snprintf(rt, sizeof rt, " 右目项 ΔuR %.3f→%.3fpx", g.urBiasPre, g.urBiasPost);
        else std::snprintf(rt, sizeof rt, " 右目项 关");
        std::printf("  激光组 %s：%s 线数=%d 姿态=%d 线段=%d 残差=%.4f 扇角间隔=%.3f° 光心=(%.2f,%.2f,%.2f)mm%s\n",
                    g.name.c_str(), g.ok ? "成功" : "失败", g.lines, g.poses, g.segments,
                    g.pjcRms, g.fanStepDeg, g.projectorT[0], g.projectorT[1], g.projectorT[2], rt);
        if (!g.ok && !g.message.empty()) std::printf("        %s\n", g.message.c_str());
    }
    std::printf("  温表：success=%d 档数=%d（%s）\n", r.cmttOk ? 1 : 0, r.cmttTiers, r.cmttMessage.c_str());
    std::printf("  门禁：%s\n", r.gateSummary.c_str());
    for (const auto& m : r.metrics)
        std::printf("        %-20s %12.5g / %-12.5g %s%s\n", m.name.c_str(), m.value, m.threshold,
                    m.pass ? "通过 " : "未过 ", m.unit.c_str());
    std::printf("  厂家格式档：%d 个文件", static_cast<int>(r.factoryFiles.size()));
    for (const auto& f : r.factoryFiles)
        std::printf(" %s(%dKB)", f.name.c_str(), static_cast<int>(f.bytes.size() / 1024));
    std::printf("\n");
    for (const auto& n : r.factoryNotes) std::printf("        缺：%s\n", n.c_str());
    std::printf("  产物：%s\n        %s\n", r.calibJsonPath.c_str(), r.verifyJsonPath.c_str());
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);   // 崩溃防御：保住已打印行
    std::string sessionDir, outDir, dumpDir;
    Scanner::calibration::ClientCalibComputeConfig cfg;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* what) -> std::string {
            if (i + 1 >= argc) {
                std::printf("参数 %s 缺少取值\n", what);
                std::exit(2);
            }
            return argv[++i];
        };
        // —— 输入/产物 ——
        if (a == "--session") sessionDir = next("--session");
        else if (a == "--out-dir") outDir = next("--out-dir");
        else if (a == "--dump-dir") dumpDir = next("--dump-dir");
        else if (a == "--dump-points") cfg.dumpPointsDir = next("--dump-points");
        else if (a == "--camera-json") cfg.externalCameraJson = next("--camera-json");
        // —— 对照臂（默认＝主程序口径）——
        else if (a == "--no-right-term") cfg.pjcRightTerm = false;
        else if (a == "--legacy-frontend") cfg.legacyLaserFrontend = true;
        else if (a == "--no-intrinsic-select") cfg.intrinsicSelect = false;
        else if (a == "--adopt-margin") cfg.intrinsicAdoptMargin = std::atof(next("--adopt-margin").c_str());
        else if (a == "--prior-tol") cfg.priorTolOverride = std::atof(next("--prior-tol").c_str());
        else if (a == "--prior-dir") cfg.priorLaserDir = next("--prior-dir");   // 261130 诊断：先验目录（默认 config/）
        // —— 前端参数覆盖（默认取扫描链 fivechain_operators.json）——
        else if (a == "--scanchain-mask") cfg.scanChainMask = true;
        else if (a == "--scan-operators") cfg.scanOperatorsJson = next("--scan-operators");
        else if (a == "--sep-threshold") cfg.sepThresholdOverride = std::atoi(next("--sep-threshold").c_str());
        else if (a == "--sep-adaptive") cfg.sepAdaptiveOverride = std::atoi(next("--sep-adaptive").c_str());   // 261201：0=定值对照臂 1=自适应（默认）
        else if (a == "--steger-sigma") cfg.stegerSigmaOverride = static_cast<float>(std::atof(next("--steger-sigma").c_str()));
        else if (a == "--steger-low") cfg.stegerLowOverride = static_cast<float>(std::atof(next("--steger-low").c_str()));
        else if (a == "--steger-maxw") cfg.stegerMaxLineWidthOverride = static_cast<float>(std::atof(next("--steger-maxw").c_str()));
        else if (a == "--sep-kill-l") cfg.sepKillOverrideL = std::atoi(next("--sep-kill-l").c_str());
        else if (a == "--sep-kill-r") cfg.sepKillOverrideR = std::atoi(next("--sep-kill-r").c_str());
        // —— 其它 ——
        else if (a == "--min-dots") cfg.minDotsPerView = std::atoi(next("--min-dots").c_str());
        else if (a == "--min-poses") cfg.pjcMinPoses = std::atoi(next("--min-poses").c_str());
        else if (a == "--camera-only") cfg.cameraOnly = true;
        else if (a == "--help" || a == "-h") { usage(argv[0]); return 0; }
        else { std::printf("未知参数：%s\n\n", a.c_str()); usage(argv[0]); return 2; }
    }
    if (sessionDir.empty()) { usage(argv[0]); return 2; }
    std::printf("client_calib_offline：会话=%s%s%s\n", sessionDir.c_str(),
                outDir.empty() ? "" : "  产物目录=", outDir.c_str());

    try {
        const auto r = Scanner::calibration::runClientCalibCompute(
            sessionDir, outDir, cfg,
            [](const std::string& stage, double fraction, const std::string& detail) {
                std::printf("[进度] %5.1f%%  %s%s%s\n", fraction * 100.0, stage.c_str(),
                            detail.empty() ? "" : "  ", detail.c_str());
            });
        printResult(r);
        if (!dumpDir.empty()) {
            std::error_code ec;
            std::filesystem::create_directories(dumpDir, ec);
            for (const auto& f : r.factoryFiles) {
                std::ofstream out(std::filesystem::path(dumpDir) / f.name, std::ios::binary | std::ios::trunc);
                out.write(f.bytes.data(), static_cast<std::streamsize>(f.bytes.size()));
            }
            std::printf("  厂家格式档已另存：%s\n", dumpDir.c_str());
        }
        return r.success ? 0 : 1;
    } catch (const std::exception& e) {
        std::printf("会话装载/计算异常：%s\n", e.what());
        return 3;
    }
}
