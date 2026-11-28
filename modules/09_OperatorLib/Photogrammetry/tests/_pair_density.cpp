// _pair_density.cpp — 匹配密度诊断：逐对统计 H 内点数/中位残差/匹配数
#include "track_matching.h"
#include <cstdio>
#include <fstream>
#include <sstream>
#include <map>
#include <set>
#include <algorithm>

using namespace calib;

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
        x = (x0 - dx) * icd; y = (y0 - dy) * icd;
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
    // 载入前 30 张
    std::vector<std::string> names;
    for (int i = 0; i < 30; ++i) {
        char nm[8];
        std::snprintf(nm, sizeof(nm), "%06d", i);
        names.push_back(nm);
    }
    std::vector<std::map<int, std::pair<double, double>>> codedMap(names.size());
    std::vector<std::vector<std::pair<double, double>>> unc(names.size());
    for (size_t i = 0; i < names.size(); ++i)
        loadCsv(dir, names[i].c_str(), codedMap[i], unc[i]);

    // 逐对统计
    int totalMatches = 0, totalPairs = 0, totalOK = 0;
    for (size_t i = 0; i < names.size(); ++i) {
        for (size_t j = i + 1; j < names.size(); ++j) {
            std::set<int> pidsJ;
            for (auto& kv : codedMap[j]) pidsJ.insert(kv.first);
            std::vector<std::pair<double, double>> cA, cB;
            for (auto& kv : codedMap[i])
                if (pidsJ.count(kv.first)) {
                    cA.push_back(kv.second);
                    cB.push_back(codedMap[j][kv.first]);
                }
            if ((int)cA.size() < 6) continue;
            ++totalPairs;
            auto m = matchPairByHomography(cA, cB, unc[i], unc[j]);
            if (!m.empty()) {
                ++totalOK;
                totalMatches += (int)m.size();
                if (totalOK <= 15)
                    printf("%s+%s: common=%d matches=%d\n",
                           names[i].c_str(), names[j].c_str(),
                           (int)cA.size(), (int)m.size());
            }
        }
    }
    printf("\n前30张: 对%d OK%d (%.0f%%) 匹配%d avg=%.0f/OK对\n",
           totalPairs, totalOK, 100.0*totalOK/totalPairs,
           totalMatches, (double)totalMatches/std::max(totalOK,1));
    return 0;
}
