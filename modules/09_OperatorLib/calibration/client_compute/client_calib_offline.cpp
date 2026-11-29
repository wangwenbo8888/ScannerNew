// client_calib_offline.cpp -- 客户端标定计算链离线入口（261128 并入主仓；开发/验证用）
//
// 读采集会话目录 → 走主程序同一份计算代码（runClientCalibCompute）→ 落盘＋控制台摘要。
// 不接设备：算法迭代用已采会话离线验证，结果与主程序流程一致。
//
// 用法：client_calib_offline --session <会话目录> [--out-dir <产物目录>] [--min-dots N]
//                                  [--min-poses N] [--camera-only] [--dump-dir <目录>] [--dump-points <目录>]
//   --dump-dir：把厂家格式标定档另存到该目录（查看/对拍用，不动 config/）
//   --dump-points：把逐激光组逐物理线的 3D 点导出到该目录（离线对拍用）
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
        "                                  [--camera-only] [--dump-dir <目录>]\n"
        "  读取采集会话（capture.json ＋ station_XX/），运行客户端标定计算链（相机链＋激光链＋温表），\n"
        "  落盘 calibration.json ＋ verify_report.json（＋逐组温表），打印精度摘要。\n",
        argv0);
}

void printResult(const Scanner::calibration::ClientCalibComputeResult& r) {
    std::printf("—— 标定结果 ——\n");
    std::printf("  视图 %d/%d（映射失败 %d）\n", r.viewsUsed, r.viewsTotal, r.mapFailViews);
    if (r.fxL > 0.0) {
        std::printf("  相机链：rmsL=%.4f rmsR=%.4f stereo=%.4f 极线=%.4f (px)\n", r.rmsL, r.rmsR,
                    r.rmsStereo, r.epipolarMean);
        std::printf("           fxL=%.2f fyL=%.2f cxL=%.2f cyL=%.2f | fxR=%.2f fyR=%.2f cxR=%.2f cyR=%.2f\n",
                    r.fxL, r.fyL, r.cxL, r.cyL, r.fxR, r.fyR, r.cxR, r.cyR);
        std::printf("           矫正焦距=%.2f（厂家现役 1224.32）\n", r.rectFocal);
    }
    for (const auto& g : r.laserGroups) {
        std::printf("  激光组 %s：%s 线数=%d 姿态=%d 线段=%d 残差=%.4f 扇角间隔=%.3f° 光心=(%.2f,%.2f,%.2f)mm\n",
                    g.name.c_str(), g.ok ? "成功" : "失败", g.lines, g.poses, g.segments,
                    g.pjcRms, g.fanStepDeg, g.projectorT[0], g.projectorT[1], g.projectorT[2]);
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
        if (a == "--session") sessionDir = next("--session");
        else if (a == "--out-dir") outDir = next("--out-dir");
        else if (a == "--dump-dir") dumpDir = next("--dump-dir");
        else if (a == "--dump-points") cfg.dumpPointsDir = next("--dump-points");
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
