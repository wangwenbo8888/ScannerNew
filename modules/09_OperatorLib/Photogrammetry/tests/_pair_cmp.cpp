// _pair_cmp.cpp — 单对匹配对拍（000095/000096, 与 Python 沙盒同输入）
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <map>

#include "track_matching.h"

using namespace calib;

// 与驱动同款去畸变（认证内参）
static constexpr double FX = 1835.98, FY = 1836.19;
static constexpr double CX = 844.004, CY = 722.696;
static constexpr double K1 = -0.07323, K2 = 0.09669;
static constexpr double Pc1 = -0.000892, Pc2 = -0.000994, Kc3 = 0.27300;
static constexpr double F0 = (FX + FY) / 2.0;
static constexpr int Wi = 1688, Hi = 1400;

static std::pair<double, double> und(double u, double v) {
    double x0 = (u - CX) / FX, y0 = (v - CY) / FY;
    double x = x0, y = y0;
    for (int it = 0; it < 30; ++it) {
        double r2 = x * x + y * y;
        double icd = 1.0 / (1.0 + K1 * r2 + K2 * r2 * r2 + Kc3 * r2 * r2 * r2);
        double dx = 2 * Pc1 * x * y + Pc2 * (r2 + 2 * x * x);
        double dy = Pc1 * (r2 + 2 * y * y) + 2 * Pc2 * x * y;
        x = (x0 - dx) * icd;
        y = (y0 - dy) * icd;
    }
    return {x * F0 + Wi / 2.0, y * F0 + Hi / 2.0};
}

static void loadCsv(const std::string& dir, const char* nm,
                    std::map<int, std::pair<double, double>>& coded,
                    std::vector<std::pair<double, double>>& unc) {
    std::ifstream f(dir + "/" + nm + ".points.csv");
    std::string line;
    std::getline(f, line);
    while (std::getline(f, line)) {
        std::vector<std::string> cols;
        std::stringstream ss(line);
        std::string c;
        while (std::getline(ss, c, ',')) cols.push_back(c);
        if (cols.size() < 5) continue;
        int pid = std::atoi(cols[0].c_str());
        int type = std::atoi(cols[1].c_str());
        double u = std::atof(cols[3].c_str()), v = std::atof(cols[4].c_str());
        auto uv = und(u, v);
        if (type == 0 && pid >= 0) coded[pid] = uv;
        else unc.push_back(uv);
    }
}

int main() {
    const std::string dir = "test_data/photogrammetry/golden";
    std::map<int, std::pair<double, double>> cA, cB;
    std::vector<std::pair<double, double>> uA, uB;
    loadCsv(dir, "000095", cA, uA);
    loadCsv(dir, "000096", cB, uB);
    std::vector<std::pair<double, double>> sA, sB;
    for (auto& kv : cA)
        if (cB.count(kv.first)) { sA.push_back(kv.second); sB.push_back(cB[kv.first]); }
    printf("coded %d/%d common %d, uncoded %d/%d\n", (int)cA.size(), (int)cB.size(),
           (int)sA.size(), (int)uA.size(), (int)uB.size());
    auto m = matchPairByHomography(sA, sB, uA, uB);
    printf("matches %d\n", (int)m.size());
    for (int i = 0; i < 5 && i < (int)m.size(); ++i)
        printf("  (%d,%d)\n", m[i].first, m[i].second);
    return 0;
}
