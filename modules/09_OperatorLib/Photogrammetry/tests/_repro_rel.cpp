// _repro_rel.cpp — 隔离复现: 直接调用 relativeOrientationRobust（真实 000033+000106 输入）
// 用途: 栈溢出定位（增量打印阶段标记）
#include "Orientation.h"
#include <cstdio>
#include <cmath>
#include <string>
#include <vector>
#include <memory>

using namespace pg;

static constexpr double FX = 1835.98, FY = 1836.19;
static constexpr double CX = 844.004, CY = 722.696;
static constexpr double K1 = -0.07323, K2 = 0.09669, P1 = -0.000892, P2 = -0.000994, K3 = 0.27300;
static constexpr double F0 = (FX + FY) / 2.0;
static constexpr int W = 1688, H = 1400;
static constexpr double W2 = W / 2.0, H2 = H / 2.0;

struct IO : DistortionIO {
    std::pair<double, double> corrected_pixel(double, double) const override { return {0, 0}; }
};

int main() {
    // 认证对拍值（[对拍] 探针输出的首两点 + 23 点规模）——以 CSV 真实数据重建
    // 直接读 golden CSV 提取 000033/000106 的编码点，走与驱动一致的 undistort
    std::fprintf(stderr, "[1] 读 CSV...\n");
    // 与驱动同款 undistort
    auto und = [&](double u, double v) {
        double x0 = (u - CX) / FX, y0 = (v - CY) / FY;
        double x = x0, y = y0;
        for (int it = 0; it < 30; ++it) {
            double r2 = x * x + y * y;
            double icd = 1.0 / (1.0 + K1 * r2 + K2 * r2 * r2 + K3 * r2 * r2 * r2);
            double dx = 2 * P1 * x * y + P2 * (r2 + 2 * x * x);
            double dy = P1 * (r2 + 2 * y * y) + 2 * P2 * x * y;
            x = (x0 - dx) * icd; y = (y0 - dy) * icd;
        }
        return std::make_pair(x * F0 + W2, y * F0 + H2);
    };
    auto loadCsv = [&](const char* name, std::vector<std::tuple<int, double, double>>& out) {
        char path[256];
        std::snprintf(path, sizeof(path),
                      "test_data/photogrammetry/golden/%s.points.csv", name);
        FILE* f = std::fopen(path, "r");
        if (!f) { std::fprintf(stderr, "open fail %s\n", path); return false; }
        char line[512];
        if (!std::fgets(line, sizeof(line), f)) { std::fclose(f); return false; }
        while (std::fgets(line, sizeof(line), f)) {
            int pid, type; double u, v;
            if (std::sscanf(line, "%d,%d,%*d,%lf,%lf", &pid, &type, &u, &v) >= 4)
                if (type == 0 && pid >= 0) out.emplace_back(pid, u, v);
        }
        std::fclose(f);
        return true;
    };
    std::vector<std::tuple<int, double, double>> a, b;
    if (!loadCsv("000033", a) || !loadCsv("000106", b)) return 2;
    std::fprintf(stderr, "[2] 000033=%d 点, 000106=%d 点\n", (int)a.size(), (int)b.size());
    std::vector<std::tuple<int, double, double>> L1, L2;
    for (auto& t : a) { for (auto& s : b) if (std::get<0>(t) == std::get<0>(s)) { L1.push_back(t); break; } }
    for (auto& t : b) { for (auto& s : a) if (std::get<0>(t) == std::get<0>(s)) { L2.push_back(t); break; } }
    std::fprintf(stderr, "[3] L1=%d L2=%d; 去畸变...\n", (int)L1.size(), (int)L2.size());
    for (auto& t : L1) { auto p = und(std::get<1>(t), std::get<2>(t)); std::get<1>(t) = p.first; std::get<2>(t) = p.second; }
    for (auto& t : L2) { auto p = und(std::get<1>(t), std::get<2>(t)); std::get<1>(t) = p.first; std::get<2>(t) = p.second; }
    std::fprintf(stderr, "L1[0]=(%d,%.6f,%.6f)\n", std::get<0>(L1[0]), std::get<1>(L1[0]), std::get<2>(L1[0]));

    auto io = std::make_shared<IO>();
    CoordinateTransformation ct(W, H);
    OriCamera cam(W, H, io, F0, ct);
    std::fprintf(stderr, "[4] 调 relativeOrientationRobust...\n");
    auto rr = relativeOrientationRobust(cam, cam, L1, L2, 10.0);
    std::fprintf(stderr, "[5] 返回 ret=%g\n", rr.ret);
    return 0;
}
