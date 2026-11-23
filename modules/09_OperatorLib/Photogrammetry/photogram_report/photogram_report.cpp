// photogram_report.cpp —— 报告算子实现（见 photogram_report.h 头注）
#include "photogram_report.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace calib {

GridStat gridStatistics(const PhotogramResult& r, double nominal,
                        double bandLo, double bandHi, double tol) {
    GridStat s;
    // A/B 级点收集
    std::vector<std::array<double, 3>> P;
    P.reserve(r.points.size());
    for (const auto& p : r.points) {
        if (p.grade == PointGrade::A || p.grade == PointGrade::B) {
            P.push_back({p.X, p.Y, p.Z});
        }
    }
    const size_t n = P.size();
    if (n < 2) return s;

    std::vector<double> errs;
    errs.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        double best = std::numeric_limits<double>::infinity();
        for (size_t j = 0; j < n; ++j) {
            if (i == j) continue;
            const double dx = P[i][0] - P[j][0];
            const double dy = P[i][1] - P[j][1];
            const double dz = P[i][2] - P[j][2];
            const double d = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (d < best) best = d;
        }
        if (best >= bandLo && best <= bandHi) {
            errs.push_back(std::fabs(best - nominal));
        }
    }
    s.nPairs = static_cast<int>(errs.size());
    if (errs.empty()) return s;
    std::sort(errs.begin(), errs.end());
    const auto q = [&](double f) {
        const double idx = f * static_cast<double>(errs.size() - 1);
        const size_t lo = static_cast<size_t>(idx);
        const size_t hi = std::min(lo + 1, errs.size() - 1);
        const double w = idx - static_cast<double>(lo);
        return errs[lo] * (1.0 - w) + errs[hi] * w;
    };
    s.medianErr = q(0.5);
    s.p95Err = q(0.95);
    s.maxErr = errs.back();
    s.ratioWithin = std::count_if(errs.begin(), errs.end(),
                                  [&](double e) { return e <= tol; }) /
                    static_cast<double>(errs.size());
    return s;
}

std::vector<std::tuple<int, int, double>> distanceTable(const PhotogramResult& r) {
    std::vector<const PhotogramPoint*> coded;
    coded.reserve(r.points.size());
    for (const auto& p : r.points) {
        if (p.pointId >= 0) coded.push_back(&p);
    }
    std::vector<std::tuple<int, int, double>> out;
    out.reserve(coded.size() * (coded.size() - 1) / 2);
    for (size_t i = 0; i < coded.size(); ++i) {
        for (size_t j = i + 1; j < coded.size(); ++j) {
            const int a = std::min(coded[i]->pointId, coded[j]->pointId);
            const int b = std::max(coded[i]->pointId, coded[j]->pointId);
            const double dx = coded[i]->X - coded[j]->X;
            const double dy = coded[i]->Y - coded[j]->Y;
            const double dz = coded[i]->Z - coded[j]->Z;
            out.emplace_back(a, b, std::sqrt(dx * dx + dy * dy + dz * dz));
        }
    }
    std::sort(out.begin(), out.end(),
              [](const auto& x, const auto& y) { return std::get<2>(x) < std::get<2>(y); });
    return out;
}

} // namespace calib
