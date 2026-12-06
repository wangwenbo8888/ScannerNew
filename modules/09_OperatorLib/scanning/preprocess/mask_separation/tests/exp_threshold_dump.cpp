// exp_threshold_dump.cpp -- 261206 实验·两尺度阈值验证工具（不入 ctest；CMake 目标 exp_threshold_dump，EXCLUDE_FROM_ALL）
//
//   用真实 LaserMarkingSeparationCUDA 跑一批灰度帧，导出 激光掩膜 / 标志点掩膜 / 激光原始掩膜（膨胀前）/ 第①步二值图
//   （PNG，0/255），供离线评估脚本按原型测试同一口径统计指标（评估脚本不入库；指标与结论见 docs/plans/2026-12-06-分块与两尺度阈值-实验记录.md）。
//   每幅图用一个全新算子实例（首帧、无时域状态）——与原型探索脚本（逐帧独立、无 EMA）同口径。
//
//   用法：exp_threshold_dump <list.txt> <outDir> [--time N] [--steps] [key=value ...]
//     list.txt 每行：<图像路径> <标签>（标签用于输出文件名；# 开头为注释；路径不能含空格——按第一个空格切分）
//     --time N   每幅图额外重复 N 次，报告算子耗时的中位数（ms）：设备输入路径（先上传一次），CUDA 事件只夹
//                「D2D 入驻＋全部分步核」，不含上传/下载。与 --steps 同给时走事件逐核的诊断路径，数字与单独 --time 不可比
//     --steps   逐步骤耗时（事件计时路径，走 JMW_SEPTIME 诊断模式，不用图），每个 STEPS 行输出到标准输出
//     key=value  LaserMarkingSeparationParams 的 JSON 键（与 config/fivechain_operators.json 的 mask_separation 节点平铺键同名）
//     输出目录 <outDir> 不存在则创建；任一 PNG 写失败时以非 0 退出（不会只剩计数行）
//     key=value  LaserMarkingSeparationParams 的 JSON 键（与 config/fivechain_operators.json 的 mask_separation 节点平铺键同名）
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/core/cuda.hpp>
#include <opencv2/core/cuda_stream_accessor.hpp>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "../laser_markingpoint_mask_separation_cuda.h"

namespace {

nlohmann::json parseValue(const std::string& v) {
    if (v == "true") return true;
    if (v == "false") return false;
    try { return std::stoi(v); } catch (...) {}
    try { return std::stod(v); } catch (...) {}
    return v;
}

bool save(const std::string& path, const cv::Mat& m) {              // 写失败要报出来（此前 imwrite 返回值未检查，静默无产物）
    if (cv::imwrite(path, m)) return true;
    std::cerr << "cannot write " << path << "\n";
    return false;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: exp_threshold_dump <list.txt> <outDir> [--time N] [--steps] [key=value ...]\n";
        return 2;
    }
    const std::string listPath = argv[1], outDir = argv[2];
    std::error_code ec;
    std::filesystem::create_directories(outDir, ec);              // 输出目录不存在则创建（此前写失败是静默的）
    if (ec) { std::cerr << "cannot create output dir " << outDir << ": " << ec.message() << "\n"; return 2; }
    int repeat = 0;
    bool steps = false;
    nlohmann::json j = nlohmann::json::object();
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--time" && i + 1 < argc) { repeat = std::atoi(argv[++i]); continue; }
        if (a == "--steps") { steps = true; continue; }          // 逐算子步骤计时（走事件计时路径：JMW_SEPTIME 诊断模式，不用图）
        const size_t eq = a.find('=');
        if (eq == std::string::npos) { std::cerr << "bad arg: " << a << "\n"; return 2; }
        j[a.substr(0, eq)] = parseValue(a.substr(eq + 1));
    }
    if (steps) _putenv_s("JMW_SEPTIME", "1");                   // 须在构造算子之前：算子按该环境变量选诊断路径
    std::ifstream in(listPath);
    if (!in) { std::cerr << "cannot open " << listPath << "\n"; return 2; }
    struct Item { std::string path, tag; };
    std::vector<Item> items;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        const size_t sp = line.find(' ');
        if (sp == std::string::npos) continue;
        items.push_back({line.substr(0, sp), line.substr(sp + 1)});
    }
    try {
        calib::LaserMarkingSeparationParams p = calib::LaserMarkingSeparationParams::fromJson(j);
        p.dumpAllSteps = true;                       // 导出激光原始掩膜（碎块统计用）
        std::cout << "params: " << p.toJson().dump() << "\n";
        cv::cuda::Stream stream;
        std::vector<double> medians;
        for (const auto& it : items) {
            cv::Mat g = cv::imread(it.path, cv::IMREAD_GRAYSCALE);
            if (g.empty()) { std::cerr << "cannot read " << it.path << "\n"; return 1; }
            calib::LaserMarkingSeparationCUDA sep(p);    // 全新实例：首帧、无时域状态
            auto r = sep.Execute(g, stream);
            stream.waitForCompletion();
            if (!r.success) { std::cerr << "separation failed on " << it.path << ": " << r.message << "\n"; return 1; }
            cv::Mat laser, mark, laserRaw, bin;
            r.d_laserMask->download(laser, stream);
            r.d_markingPointMask->download(mark, stream);
            r.d_laserRaw->download(laserRaw, stream);
            r.d_step1_binary->download(bin, stream);
            stream.waitForCompletion();
            const std::string base = outDir + "/" + it.tag;
            if (!save(base + "_laser.png", laser) || !save(base + "_mark.png", mark) || !save(base + "_laserraw.png", laserRaw)
                || !save(base + "_step1.png", bin)) return 1;
            // 261206 追问（第④步单独抽样实验的输入/对照）：③ 幸存支（第④步的输入）与 ④ 标记点原始掩膜（第④步的输出，膨胀前）
            if (r.d_survivorMask) {
                cv::Mat surv, markRaw;
                r.d_survivorMask->download(surv, stream);
                r.d_markingRaw->download(markRaw, stream);
                stream.waitForCompletion();
                if (!save(base + "_survivor.png", surv) || !save(base + "_markraw.png", markRaw)) return 1;
            }
            if (steps) {
                const calib::MaskSeparationTimings& t = r.timings;
                std::cout << "STEPS " << it.tag
                          << " s1=" << t.step1_gaussian_threshold_ms << " s2=" << t.step2_noise_erode_ms
                          << " s3=" << t.step3_laser_extract_ms << " s4=" << t.step4_marking_extract_ms
                          << " s5=" << t.step5_edge_dilate_ms << " total=" << t.total_pipeline_ms
                          << " upload=" << t.upload_ms << "\n";
            }
            double ms = 0.0;
            if (repeat > 0) {
                // 计时：设备输入路径（无 H2D），CUDA 事件只量一次出帧的管线 GPU 时间（D2D 入驻＋全部分步核）；取中位数
                cv::cuda::GpuMat dGray;
                dGray.upload(g, stream);
                stream.waitForCompletion();
                const cudaStream_t cs = cv::cuda::StreamAccessor::getStream(stream);
                cudaEvent_t ev0 = nullptr, ev1 = nullptr;
                cudaEventCreate(&ev0);
                cudaEventCreate(&ev1);
                std::vector<float> ts;
                for (int k = 0; k < repeat + 3; ++k) {           // 前 3 次预热不计
                    cudaEventRecord(ev0, cs);
                    sep.Execute(dGray, stream);
                    cudaEventRecord(ev1, cs);
                    stream.waitForCompletion();
                    float dt = 0.f;
                    cudaEventElapsedTime(&dt, ev0, ev1);
                    if (k >= 3) ts.push_back(dt);
                }
                cudaEventDestroy(ev0);
                cudaEventDestroy(ev1);
                std::sort(ts.begin(), ts.end());
                ms = ts[ts.size() / 2];
                medians.push_back(ms);
            }
            std::cout << it.tag << " laser=" << cv::countNonZero(laser) << " mark=" << cv::countNonZero(mark)
                      << " laserRaw=" << cv::countNonZero(laserRaw) << (repeat > 0 ? " ms=" + std::to_string(ms) : "") << "\n";
        }
        if (!medians.empty()) {
            std::sort(medians.begin(), medians.end());
            std::cout << "TIME median-of-images " << medians[medians.size() / 2] << " ms (n=" << medians.size()
                      << ", repeat=" << repeat << ")\n";
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
