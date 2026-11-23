// test_photogram_debug.cpp —— 临时对拍工具（Task 5 开发期专用，提交前删除）
// 从 golden CSV（＝沙盘认证输入，%.3f 像素）直接构造 coded 观测跑重建，
// 环境变量 JMW_PHOTOGRAM_DEBUG=1 输出各阶段中间量与沙盒日志对拍。
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "photogram_reconstruct.h"

// 临时诊断：直接消费内核头（开发期对拍件，提交前删除）
#include "../photogram_reconstruct/Orientation.h"
#include "../photogram_reconstruct/IntersectionScale.h"

#include <Eigen/Dense>
#include <fstream>
#include <sstream>

namespace fs = std::filesystem;

#ifndef JMW_TESTDATA_SOURCE_DIR
#define JMW_TESTDATA_SOURCE_DIR ""
#endif

namespace {

std::vector<calib::ImageObservation> loadCodedFromGoldenCsv() {
    const std::string goldenDir = std::string(JMW_TESTDATA_SOURCE_DIR) + "/photogrammetry/golden";
    std::vector<calib::ImageObservation> coded;
    std::vector<fs::path> files;
    for (auto& e : fs::directory_iterator(goldenDir))
        if (e.is_regular_file() && e.path().extension().string() == ".csv")
            files.push_back(e.path());
    std::sort(files.begin(), files.end());
    static const std::string kSuffix = ".points.csv";
    for (auto& f : files) {
        std::string fn = f.filename().string();
        std::string img = fn.substr(0, fn.size() - kSuffix.size());
        std::ifstream in(f.string());
        std::string line;
        std::getline(in, line);   // header
        while (std::getline(in, line)) {
            if (line.size() && line.back() == '\r') line.pop_back();
            // point_id,type,code,u_px,v_px,quality,overexposed
            std::sscanf(line.c_str(), "") == 0 ? 0 : 0;
            std::vector<std::string> cols;
            std::stringstream ss(line);
            std::string c;
            while (std::getline(ss, c, ',')) cols.push_back(c);
            if (cols.size() < 7 || cols[1] != "0") continue;   // type 0 = coded
            int pid = std::atoi(cols[0].c_str());
            if (pid < 0) continue;
            calib::ImageObservation o;
            o.imageName = img;
            o.pointId = pid;
            o.u = std::atof(cols[3].c_str());
            o.v = std::atof(cols[4].c_str());
            coded.push_back(o);
        }
    }
    return coded;
}

double pointDist(const calib::PhotogramResult& r, int a, int b) {
    const calib::PhotogramPoint* pa = nullptr;
    const calib::PhotogramPoint* pb = nullptr;
    for (auto& p : r.points) {
        if (p.pointId == a) pa = &p;
        if (p.pointId == b) pb = &p;
    }
    if (!pa || !pb) return -1.0;
    double dx = pa->X - pb->X, dy = pa->Y - pb->Y, dz = pa->Z - pb->Z;
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

}  // namespace

TEST(PhotogramDebug, ResectionAgainstCertState) {
    // 认证 5 片态（沙盒探针转储）+ 000020（沙盒在网此态上以 8.222px 入网）
    const char* stateFile = std::getenv("CERT_STATE5");
    if (!stateFile || !fs::exists(stateFile)) GTEST_SKIP() << "CERT_STATE5 未指配";
    std::vector<calib::ImageObservation> coded = loadCodedFromGoldenCsv();
    // 载入状态
    std::map<std::string, std::pair<Eigen::Vector3d, Eigen::Matrix3d>> poses;
    std::map<int, Eigen::Vector3d> pts;
    {
        std::ifstream in(stateFile);
        std::string tag;
        int nc = 0;
        in >> tag >> nc;
        EXPECT_EQ(tag, "cams");
        for (int k = 0; k < nc; ++k) {
            std::string name;
            Eigen::Vector3d C;
            Eigen::Matrix3d R;
            in >> name >> C[0] >> C[1] >> C[2];
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) in >> R(r, c);
            poses[name] = {C, R};
        }
        int npt = 0;
        in >> tag >> npt;
        EXPECT_EQ(tag, "pts");
        for (int k = 0; k < npt; ++k) {
            int pid;
            Eigen::Vector3d P;
            in >> pid >> P[0] >> P[1] >> P[2];
            pts[pid] = P;
        }
    }
    // 相机
    struct IdentIO : pg::DistortionIO {
        std::pair<double, double> corrected_pixel(double x, double y, double) const override {
            return {x, y};
        }
    };
    auto io = std::make_shared<IdentIO>();
    pg::CoordinateTransformation ct(1688, 1400);
    pg::OriCamera cam(1688, 1400, io, (1835.98 + 1836.19) / 2.0, ct);

    // 认证口径：观测经 undistort_uv（recon_v2 常量）
    auto und = [](double u, double v) {
        constexpr double FX = 1835.98, FY = 1836.19, CX = 844.004, CY = 722.696;
        constexpr double K1 = -0.07323, K2 = 0.09669, P1 = -0.000892, P2 = -0.000994,
                         K3 = 0.27300;
        constexpr double F = (FX + FY) / 2, W = 1688, H = 1400;
        double x0 = (u - CX) / FX, y0 = (v - CY) / FY, x = x0, y = y0;
        for (int i = 0; i < 30; ++i) {
            double r2 = x * x + y * y;
            double icd = 1.0 / (1.0 + K1 * r2 + K2 * r2 * r2 + K3 * r2 * r2 * r2);
            double dx = 2 * P1 * x * y + P2 * (r2 + 2 * x * x);
            double dy = P1 * (r2 + 2 * y * y) + 2 * P2 * x * y;
            x = (x0 - dx) * icd;
            y = (y0 - dy) * icd;
        }
        return std::make_pair(x * F + W / 2, y * F + H / 2);
    };

    for (const char* target : {"000020", "000030", "000032"}) {
        std::vector<std::tuple<int, double, double>> obs2D;
        for (auto& o : coded) {
            if (o.imageName != target || !pts.count(o.pointId)) continue;
            auto [u2, v2] = und(o.u, o.v);
            obs2D.emplace_back(o.pointId, u2, v2);
        }
        std::vector<std::pair<int, Eigen::Vector3d>> pts3D(pts.begin(), pts.end());
        auto r = pg::resectionRobust(cam, obs2D, pts3D, 20.0);
        std::printf("[diag] %s: obs %zu → ok=%d rms=%.3f 剔除%zu\n", target, obs2D.size(),
                    (int)r.ok, r.rms, r.erroneous_ids.size());
    }
}

TEST(PhotogramDebug, FromGoldenCsv) {
    std::vector<calib::ImageObservation> coded = loadCodedFromGoldenCsv();
    ASSERT_GT(coded.size(), size_t{0});
    std::printf("[debug] coded observations: %zu\n", coded.size());
    std::vector<calib::ScaleBarCfg> bars = {{139, 45, 318.0}, {175, 152, 265.0}};
    calib::PhotogramResult r = calib::photogramReconstruct(coded, bars);
    std::printf("[debug] converged=%d rms2d=%.4f d(139,45)=%.6f d(175,152)=%.6f nPts=%zu\n",
                (int)r.converged, r.rms2dPx, pointDist(r, 139, 45), pointDist(r, 175, 152),
                r.points.size());
    EXPECT_TRUE(r.converged);
}
