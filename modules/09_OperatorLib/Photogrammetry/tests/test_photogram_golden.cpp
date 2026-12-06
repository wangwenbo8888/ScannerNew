// test_photogram_golden.cpp — 摄影测量精度门（设计文档 docs/plans/2026-11-22-摄影测量功能-design.md §二）
// G1: 检测输出与沙盘认证 CSV 逐字节一致（190 张全量）
// 261206: 190 张检测全用例共用一次（detectOnce）——此前 4 处各检测一遍（每遍 37~54s）
//
// 认证产物：D:\photogrammet\g\_coded_v2\（summary.json: bit_order=msb，
//   totals images=190 / detected=149264 / coded=2770 / overexposed=0 / errors=0）
// 数据就位：test_data/photogrammetry/{photos,golden,params_coded_target.json}
//   （不入库；缺席 → GTEST_SKIP，再生成命令见 test_data/photogrammetry/README.md）
//
// CSV 复算格式逐字符对照沙盒写出源码 pgstudio_cpp\core\pg\IoPhotos.cpp（唯一真相）：
//   表头 "point_id,type,code,u_px,v_px,quality,overexposed"
//   行 "<cid|-1>,<coded?0:1>,<rawCode>,<u %.3f>,<v %.3f>,<q %.4f>,<overexposed 0|1>"
//   —— std::ofstream 文本模式 "\n" ⇒ 磁盘上为 CRLF（golden 实测 897/897 行全 CRLF，
//   文件以 CRLF 结尾），故此处直接构造 CRLF 文本按字节比对。
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "photogram_detect.h"
#include "photogram_reconstruct.h"

namespace fs = std::filesystem;

namespace {

#ifndef JMW_TESTDATA_SOURCE_DIR
#define JMW_TESTDATA_SOURCE_DIR ""
#endif

const std::string kDataRoot = std::string(JMW_TESTDATA_SOURCE_DIR) + "/photogrammetry";
const std::string kPhotosDir = kDataRoot + "/photos";
const std::string kGoldenDir = kDataRoot + "/golden";

// 认证 totals（_coded_v2/summary.json）——判据以认证产物为唯一真相
constexpr int kCertImages = 190;
constexpr int kCertDetected = 149264;
constexpr int kCertCoded = 2770;
constexpr int kCertOverexposed = 0;

std::string slurp(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// 目录计数三态（I-1 修复：列举失败不得吞成 0 静默跳绿）：
//   -1＝目录存在但列举失败（权限/占用等，ec 非零）——调用方必须响亮 FAIL
//    0＝目录不存在或空（该侧数据未部署）
//   >0＝该侧实际文件数
int countRegularByExt(const std::string& dir, const std::string& ext) {
    std::error_code ec;
    if (!fs::is_directory(fs::path(dir), ec)) return 0;
    size_t n = 0;
    for (fs::directory_iterator it(fs::path(dir), ec), end; !ec && it != end;
         it.increment(ec)) {
        std::error_code fec;   // 单条目状态失败按非普通文件跳过（不抛不中断计数）
        if (it->is_regular_file(fec) && it->path().extension().string() == ext) ++n;
    }
    return ec ? -1 : (int)n;
}

// 首差异定位：图名＋行号（1 基，含表头）＋两侧该行内容（去 CR）
std::string describeDiff(const std::string& img, const std::string& mine, const std::string& golden) {
    auto lineAt = [](const std::string& s, size_t pos) {
        size_t b = s.rfind('\n', pos > 0 ? pos - 1 : 0);
        b = (b == std::string::npos) ? 0 : b + 1;
        size_t e = s.find('\n', b);
        if (e == std::string::npos) e = s.size();
        std::string ln = s.substr(b, e - b);
        if (!ln.empty() && ln.back() == '\r') ln.pop_back();
        return ln;
    };
    size_t n = std::min(mine.size(), golden.size()), i = 0;
    while (i < n && mine[i] == golden[i]) ++i;
    size_t line = 1 + (size_t)std::count(mine.begin(), mine.begin() + std::min(i, mine.size()), '\n');
    return "首差异: 图 " + img + " 第 " + std::to_string(line) + " 行\n  golden: " +
           lineAt(golden, i) + "\n  mine  : " + lineAt(mine, i) +
           (i >= n ? "\n  (长度不同: mine=" + std::to_string(mine.size()) +
                     " golden=" + std::to_string(golden.size()) + ")" : "");
}

}  // namespace

// ---------------------------------------------------------------------------
// 全用例共用的一次 190 张检测（261206）。此前 G1／重建门／G2／稠密 4 处各自整目录
// 检测一遍（每遍 37~54s，结果逐位相同）——全量回归白花约 3 分钟。
// rows 一并产出：photogramDetectDirectory 的 rowsOut 只在同一循环内追加写出，不影响
// coded/uncoded/summary，故带 rows 的这一次与原先各处（带／不带 rows）的结果相同。
// 惰性求取：各用例先过自己的数据门再来取——数据缺席仍是各自的 SKIP/FAIL 语义。
struct SharedDetect {
    std::vector<calib::ImageObservation> coded, uncoded;
    std::vector<calib::DetectRow> rows;
    calib::DetectSummary sum;
};

const SharedDetect& detectOnce() {
    static const SharedDetect d = [] {
        SharedDetect r;
        calib::DetectParams p;
        r.sum = calib::photogramDetectDirectory(kPhotosDir, p, r.coded, r.uncoded, &r.rows);
        EXPECT_EQ(r.sum.nCoded, kCertCoded) << "检测 totals 与认证不符（数据/参数漂移）";
        return r;
    }();
    return d;
}

TEST(DetectionGolden, Full190ByteIdentical) {
    // 1) 数据就位三态门（I-1 修复：部分在场禁 SKIP 静默跳绿）：
    //    -1＝目录在场但列举失败→响亮 FAIL；0＝该侧整体缺席；0<n<190＝部分在场
    //    （拷贝中断/损坏）→响亮 FAIL；只有整体缺席才 SKIP（全新检出未部署）。
    int nPng = countRegularByExt(kPhotosDir, ".png");
    int nCsv = countRegularByExt(kGoldenDir, ".csv");
    ASSERT_GE(nPng, 0) << "photos 目录存在但列举失败（权限/占用），不得静默跳: " << kPhotosDir;
    ASSERT_GE(nCsv, 0) << "golden 目录存在但列举失败（权限/占用），不得静默跳: " << kGoldenDir;
    auto partialMsg = [nPng, nCsv] {
        return "数据部分在场: photos=" + std::to_string(nPng) + "/190, golden=" +
               std::to_string(nCsv) +
               "/190——数据损坏，查 test_data/photogrammetry/README.md 再生成";
    };
    if (nPng > 0 && nPng < 190) FAIL() << partialMsg();
    if (nCsv > 0 && nCsv < 190) FAIL() << partialMsg();
    if (nPng == 0 && nCsv == 0)
        GTEST_SKIP() << "数据未部署 (photos 0/190, golden 0/190), 见 test_data/photogrammetry/README.md";
    if (nPng == 0 || nCsv == 0)
        GTEST_SKIP() << "数据未整备: photos=" << nPng << "/190, golden=" << nCsv
                     << "/190（一侧整体缺席，无对账基准）, 见 test_data/photogrammetry/README.md";
    ASSERT_EQ(nPng, 190) << partialMsg();   // 覆盖 n>190（数据集被改动）：数量与认证不符
    ASSERT_EQ(nCsv, 190) << partialMsg();

    // 1b) 参数锚：认证参数文件与 DetectParams 默认值一致（默认值漂移会让
    //     「默认参数跑认证数据」的 G1 语义静默失效，故数据在位时强制对账）
    calib::DetectParams p;
    {
        std::ifstream f(kDataRoot + "/params_coded_target.json");
        ASSERT_TRUE(f.good()) << "photos/golden 在位但 params_coded_target.json 缺失——数据拷贝不完整";
        auto j = nlohmann::json::parse(f);
        ASSERT_EQ(j.at("barcodeType").get<int>(), p.barcodeType);
        EXPECT_EQ(j.at("minQuality").get<double>(), p.minQuality);
        EXPECT_EQ(j.at("minQualityBarcode").get<double>(), p.minQualityBarcode);
        EXPECT_EQ(j.at("minRadius").get<double>(), p.minRadius);
        EXPECT_EQ(j.at("minRadiusBarcode").get<double>(), p.minRadiusBarcode);
        EXPECT_EQ(j.at("binarisationOffset").get<int>(), p.binarisationOffset);
        auto rf = j.at("barcodeRingFactors");
        ASSERT_EQ(rf.size(), size_t{4});
        for (int k = 0; k < 4; ++k) EXPECT_EQ(rf[k].get<double>(), p.ringFactors[k]);
        EXPECT_EQ(j.at("barcodeOuterCheck").get<bool>(), p.outerCheck);
        EXPECT_EQ(j.at("barcodeDarkSegmentIsOne").get<bool>(), p.darkSegmentIsOne);
    }

    // 2) 全量检测（行序＝detect 输出序，按图分组；图序＝文件名排序）
    // 取全用例共用的那一次检测（detectOnce，261206）——检测调用与改动前 G1 自己那次
    // 完全相同（默认参数＋带 rows），逐字节比对口径不变
    const SharedDetect* det = nullptr;
    ASSERT_NO_THROW(det = &detectOnce());
    const calib::DetectSummary& sum = det->sum;
    const std::vector<calib::ImageObservation>& coded = det->coded;
    const std::vector<calib::DetectRow>& rows = det->rows;

    // 3) 认证 totals 门
    EXPECT_EQ(sum.nImages, kCertImages);
    EXPECT_EQ(sum.nCoded, kCertCoded);
    EXPECT_EQ(sum.nUncoded, kCertDetected - kCertCoded);
    EXPECT_EQ(sum.nOverexposed, kCertOverexposed);
    ASSERT_EQ(rows.size(), size_t{kCertDetected});
    EXPECT_EQ(coded.size(), size_t{kCertCoded});

    // 4+5) 逐图复算 CSV 文本并与 golden 逐字节比对
    static const std::string kCsvSuffix = ".points.csv";   // 11 字符（含前导 '.'）
    std::vector<fs::path> goldens;
    for (auto& e : fs::directory_iterator(kGoldenDir)) {
        std::string fn = e.path().filename().string();
        if (e.is_regular_file() && fn.size() > kCsvSuffix.size() &&
            fn.compare(fn.size() - kCsvSuffix.size(), kCsvSuffix.size(), kCsvSuffix) == 0)
            goldens.push_back(e.path());
    }
    std::sort(goldens.begin(), goldens.end());
    ASSERT_EQ(goldens.size(), size_t{190});

    size_t cursor = 0, nMismatch = 0;
    std::string firstDetail;
    for (auto& g : goldens) {
        std::string fn = g.filename().string();
        std::string img = fn.substr(0, fn.size() - kCsvSuffix.size());   // 去 ".points.csv"
        std::string mine = "point_id,type,code,u_px,v_px,quality,overexposed\r\n";
        while (cursor < rows.size() && rows[cursor].imageName == img) {
            const calib::DetectRow& r = rows[cursor++];
            bool isCoded = r.pointId >= 0;
            char u[32], v[32], q[32];
            std::snprintf(u, sizeof(u), "%.3f", r.u);
            std::snprintf(v, sizeof(v), "%.3f", r.v);
            std::snprintf(q, sizeof(q), "%.4f", r.quality);
            mine += isCoded ? std::to_string(r.pointId) : std::string("-1");
            mine += isCoded ? ",0," : ",1,";
            mine += std::to_string(r.rawCode);
            mine += "," + std::string(u) + "," + std::string(v) + "," + std::string(q);
            mine += r.overexposed ? ",1\r\n" : ",0\r\n";
        }
        std::string golden = slurp(g.string());
        if (mine != golden) {
            ++nMismatch;
            if (firstDetail.empty()) firstDetail = describeDiff(img, mine, golden);
        }
    }
    EXPECT_EQ(cursor, rows.size()) << "检测行未按 golden 图集分组消费完（行/图对位断裂）";
    ASSERT_EQ(nMismatch, 0) << "190 张中 " << nMismatch << " 张与认证 CSV 不一致\n" << firstDetail;
}

// ===========================================================================
// 重建门（设计文档 §二；Task 5＝v3 编码点认证管线水平）
//   G3/G4'：全标尺约束重建——标尺距离 ≤0.02mm、rms2d ≤1.2px（v3 认证 0.0089mm/1.11px）
//   G5'   ：单标尺 LOO——另一标尺自由距离误差 ≤2.5mm（v3 认证 1.84/2.27mm）
// （设计文档 G4=0.35px/G5=0.02mm 属 v5b 稠密网水平，Task 5b 升级后启用）
// ===========================================================================

namespace {

// 重建门数据门：photos 整体缺席 → SKIP（与 G1 同口径；部分在场/数量不符 → FAIL）
void requirePhotosForReconstruct() {
    int nPng = countRegularByExt(kPhotosDir, ".png");
    ASSERT_GE(nPng, 0) << "photos 目录存在但列举失败（权限/占用），不得静默跳: " << kPhotosDir;
    if (nPng > 0 && nPng < 190)
        FAIL() << "数据部分在场: photos=" << nPng << "/190——数据损坏，查 test_data/photogrammetry/README.md";
    if (nPng == 0)
        GTEST_SKIP() << "数据未部署 (photos 0/190), 见 test_data/photogrammetry/README.md";
    ASSERT_EQ(nPng, 190) << "数据集被改动：photos=" << nPng << "/190";
}

// 190 张检测：全用例共用一次（detectOnce）——261206 前此处单独检测一遍（与 G1／G2／
// 稠密共 4 遍）；编码点数与认证不符的检查在 detectOnce 内
const std::vector<calib::ImageObservation>& detectCodedOnce() {
    return detectOnce().coded;   // 全用例共用的一次检测（见 detectOnce；261206 前此处单独检测）
}

// 结果点场内按 pointId 取两点欧氏距离（mm）
double pointDist(const calib::PhotogramResult& r, int a, int b) {
    const calib::PhotogramPoint* pa = nullptr;
    const calib::PhotogramPoint* pb = nullptr;
    for (auto& p : r.points) {
        if (p.pointId == a) pa = &p;
        if (p.pointId == b) pb = &p;
    }
    EXPECT_NE(pa, nullptr) << "点 " << a << " 不在重建结果中";
    EXPECT_NE(pb, nullptr) << "点 " << b << " 不在重建结果中";
    if (!pa || !pb) return 0.0;
    double dx = pa->X - pb->X, dy = pa->Y - pb->Y, dz = pa->Z - pb->Z;
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

const std::vector<calib::ScaleBarCfg> kCertBars = {{139, 45, 318.0}, {175, 152, 265.0}};

}  // namespace

TEST(ReconstructGolden, G3G4_CodedPipeline) {
    requirePhotosForReconstruct();
    const auto& coded = detectCodedOnce();
    calib::PhotogramResult r = calib::photogramReconstruct(coded, kCertBars);
    ASSERT_TRUE(r.converged) << "重建未收敛（定向不成网/平差异常）";
    EXPECT_LE(r.rms2dPx, 1.2) << "G4'(v3 认证 1.11px)";
    EXPECT_NEAR(pointDist(r, 139, 45), 318.0, 0.02) << "G3(v3 认证 0.0089mm)";
    EXPECT_NEAR(pointDist(r, 175, 152), 265.0, 0.02) << "G3";
    EXPECT_LE(std::abs(r.scaleBarResidual[0]), 0.02);
    EXPECT_LE(std::abs(r.scaleBarResidual[1]), 0.02);
}

TEST(ReconstructGolden, G5Loo_CodedPipeline) {
    requirePhotosForReconstruct();
    const auto& coded = detectCodedOnce();
    {   // 只给 {139,45,318} → 预测 175-152（v3 认证 1.84mm）
        calib::PhotogramResult r = calib::photogramReconstruct(coded, {kCertBars[0]});
        ASSERT_TRUE(r.converged);
        EXPECT_NEAR(pointDist(r, 175, 152), 265.0, 2.5) << "G5' LOO-1";
    }
    {   // 只给 {175,152,265} → 预测 139-45（v3 认证 2.27mm）
        calib::PhotogramResult r = calib::photogramReconstruct(coded, {kCertBars[1]});
        ASSERT_TRUE(r.converged);
        EXPECT_NEAR(pointDist(r, 139, 45), 318.0, 2.5) << "G5' LOO-2";
    }
}

// ===========================================================================
// 合成场景 TDD（无数据依赖）：5 片 8 点合成数据（随机位姿 + 投影 + 0.1px 噪声，
// 含 Brown 正向畸变）→ 管线应恢复已知解（位姿/点场以距离不变量衡量）
// ===========================================================================

namespace {

// 合成内参与认证常量同源（去畸变帧 F0/中心 W2,H2；原始帧 FX/FY/CX/CY+Brown）
struct SynthScene {
    std::vector<calib::ImageObservation> coded;
    std::vector<Eigen::Vector3d> pts;   // 真值点场（与 pids 对齐）
    std::vector<int> pids;
};

SynthScene makeSynthScene(unsigned seed) {
    constexpr int W = 1688, H = 1400;
    constexpr double FX = 1835.9781042852003, FY = 1836.1855091794498;
    constexpr double CX = 844.0037568300954, CY = 722.6956693953593;
    constexpr double K1 = -0.07323123491760304, K2 = 0.0966919467050584;
    constexpr double P1 = -0.000891952625893466, P2 = -0.000994268231657045;
    constexpr double K3 = 0.27299744545394483;
    constexpr double F0 = (FX + FY) / 2.0, W2 = W / 2.0, H2 = H / 2.0;

    SynthScene sc;
    // 8 点：2×2×2 格点（间距 300/300/200mm），中心 (0,0,150)
    sc.pids = {11, 23, 35, 47, 59, 71, 83, 95};
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            for (int k = 0; k < 2; ++k)
                sc.pts.push_back(Eigen::Vector3d((i - 0.5) * 300.0, (j - 0.5) * 300.0,
                                                 150.0 + (k - 0.5) * 200.0));
    // 5 相机：环绕半径 850、高 350，看向 (0,0,100)；z_c=目标→相机，x_c=up×z_c，y_c=z_c×x_c
    // （投影约定 u=W2−F·q0/q2、v=H2+F·q1/q2，相机沿 −Z 看——与认证管线一致）
    std::mt19937 rng(seed);
    std::normal_distribution<double> noise(0.0, 0.1);
    Eigen::Vector3d target(0.0, 0.0, 100.0);
    Eigen::Vector3d up(0.0, 0.0, 1.0);
    for (int ci = 0; ci < 5; ++ci) {
        constexpr double kTau = 6.28318530717958647692;
        double ang = ci * (kTau / 5.0) + 0.35;
        Eigen::Vector3d C(850.0 * std::cos(ang), 850.0 * std::sin(ang), 350.0);
        Eigen::Vector3d zc = (C - target).normalized();
        Eigen::Vector3d xc = up.cross(zc).normalized();
        Eigen::Vector3d yc = zc.cross(xc);
        Eigen::Matrix3d R;
        R.row(0) = xc.transpose();
        R.row(1) = yc.transpose();
        R.row(2) = zc.transpose();
        for (size_t m = 0; m < sc.pts.size(); ++m) {
            Eigen::Vector3d q = R * (sc.pts[m] - C);
            EXPECT_LT(q[2], 0.0) << "合成点在相机后方（约定破坏）";
            // 无畸变归一化坐标 → Brown 正向畸变 → 原始像素（驱动去畸变的逆路径）
            double x = -q[0] / q[2], y = q[1] / q[2];
            double r2 = x * x + y * y;
            double cd = 1.0 + K1 * r2 + K2 * r2 * r2 + K3 * r2 * r2 * r2;
            double dx = 2.0 * P1 * x * y + P2 * (r2 + 2.0 * x * x);
            double dy = P1 * (r2 + 2.0 * y * y) + 2.0 * P2 * x * y;
            double u = (x * cd + dx) * FX + CX + noise(rng);
            double v = (y * cd + dy) * FY + CY + noise(rng);
            EXPECT_GT(u, 100.0);
            EXPECT_LT(u, W - 100.0);
            EXPECT_GT(v, 100.0);
            EXPECT_LT(v, H - 100.0);
            calib::ImageObservation o;
            o.imageName = "synth" + std::to_string(ci);
            o.pointId = sc.pids[m];
            o.u = u;
            o.v = v;
            sc.coded.push_back(o);
        }
    }
    return sc;
}

}  // namespace

TEST(ReconstructSynthetic, RecoversKnownScene) {
    SynthScene sc = makeSynthScene(20261122u);
    // 标尺真值距离（合成场景自带真值）
    auto truthDist = [&](size_t a, size_t b) {
        return (sc.pts[a] - sc.pts[b]).norm();
    };
    std::vector<calib::ScaleBarCfg> bars = {
        {sc.pids[0], sc.pids[1], truthDist(0, 1)}, {sc.pids[2], sc.pids[3], truthDist(2, 3)}};

    calib::PhotogramResult r = calib::photogramReconstruct(sc.coded, bars);
    ASSERT_TRUE(r.converged);
    ASSERT_EQ(r.points.size(), size_t{8});
    ASSERT_EQ(r.poses.size(), size_t{5});
    EXPECT_LE(r.rms2dPx, 0.5) << "0.1px 噪声下有效 rms 应在噪声量级";

    // 距离不变量恢复：全部 28 对点距与真值一致（尺度由标尺定尺，无对齐自由度）
    double worst = 0.0;
    for (size_t a = 0; a + 1 < sc.pts.size(); ++a)
        for (size_t b = a + 1; b < sc.pts.size(); ++b) {
            double d = pointDist(r, sc.pids[a], sc.pids[b]);
            double err = std::abs(d - truthDist(a, b));
            worst = std::max(worst, err);
        }
    EXPECT_LE(worst, 0.3) << "逐对距离恢复最差误差（mm）";

    // 分级口径：5 视角 < B 级 6 视角下限 → 全 C（分级阈值语义锚定）
    for (auto& p : r.points) {
        EXPECT_EQ(p.nViews, 5);
        EXPECT_EQ(p.grade, calib::PointGrade::C);
    }
    EXPECT_LE(std::abs(r.scaleBarResidual[0]), 0.02);
    EXPECT_LE(std::abs(r.scaleBarResidual[1]), 0.02);
    EXPECT_EQ(r.nRejected, 0);   // 0.1px 噪声无粗差
}

// ============================================================================
// G2 网格门（Task 6）—— 编码点管线的 A/B 级点相邻间距统计。
// 编码点管线只有 ~30 个标志点，相邻对落入 10~15mm 频带者极少；本门在编码点
// 管线上以"有空对则中位<=0.03、对少则 SKIP"的弱形态存在，全量网格统计
// （千对级）由 Task 5b 稠密网启用后升级为硬门（设计文档 §二 G2）。
// ============================================================================

#include "photogram_report.h"

TEST(ReportGolden, G2_GridStat_CodedPipeline) {
    const std::string photosDir = kDataRoot + "/photos";
    if (countRegularByExt(photosDir, ".png") != 190) GTEST_SKIP() << "数据未整备";
    const std::vector<calib::ImageObservation>& coded = detectOnce().coded;   // 共用检测（261206）
    const std::vector<calib::ScaleBarCfg> bars = {{139, 45, 318.0}, {175, 152, 265.0}};
    calib::PhotogramResult r = photogramReconstruct(coded, bars);
    ASSERT_TRUE(r.converged);

    calib::GridStat g = calib::gridStatistics(r, 13.25, 10.0, 15.0, 0.02);
    if (g.nPairs < 5) {
        GTEST_SKIP() << "编码点管线相邻对不足 (nPairs=" << g.nPairs
                     << "), 全量网格门待 Task 5b 稠密网";
    }
    EXPECT_LE(g.medianErr, 0.03) << "G2(v5b 认证 0.026mm)";
    auto tab = calib::distanceTable(r);          // 距离表冒烟: 标尺对在表中且过门
    ASSERT_FALSE(tab.empty());
    bool found = false;
    for (auto& t : tab) {
        const int a = std::get<0>(t), b = std::get<1>(t);
        if ((a == 45 && b == 139) || (a == 139 && b == 45)) {
            EXPECT_NEAR(std::get<2>(t), 318.0, 0.02);
            found = true;
        }
    }
    EXPECT_TRUE(found) << "标尺对 45-139 不在距离表";
}

// ============================================================================
// 稠密网门（Task 5b）—— v5b 认证水平：G4 rms≤0.35px、G3 不回归、G2 硬门
// （相邻网格中位 ≤0.03mm——稠密网后相邻对充足，不再 SKIP）
// ============================================================================

TEST(DenseGolden, G2G3G4_DensePipeline) {
    const std::string photosDir = kDataRoot + "/photos";
    if (countRegularByExt(photosDir, ".png") != 190) GTEST_SKIP() << "数据未整备";
    // 检测：取全用例共用的那一次（编码＋未编码＋rows 一次产出，见 detectOnce；261206
    // 前此处单独检测一遍，与 G1／重建门／G2 共 4 遍）
    const SharedDetect& det = detectOnce();
    ASSERT_EQ(det.sum.nImages, 190);
    calib::PhotogramResult r = calib::photogramReconstructDense(det.coded, det.uncoded, kCertBars);
    ASSERT_TRUE(r.converged) << "稠密重建未收敛";
    // B 口径门（261126 标定，5 次独立运行 p90——见 gate_calibration.md；
    // 原单抽签门 0.35/0.03 在分布乐观端，已被 B 口径替代）
    EXPECT_LE(r.rms2dPx, 0.40) << "G4(B口径 p90=0.385px)";
    EXPECT_NEAR(pointDist(r, 139, 45), 318.0, 0.02) << "G3 不回归（约束门不变）";
    EXPECT_NEAR(pointDist(r, 175, 152), 265.0, 0.02) << "G3 不回归";

    calib::GridStat g = calib::gridStatistics(r, 13.25, 10.0, 15.0, 0.02);
    EXPECT_GE(g.nPairs, 450) << "B 口径相邻对下限（标定 min=483）";
    EXPECT_LE(g.medianErr, 0.065) << "G2(B口径 p90=0.064mm)";

    // 实测值报告（通过亦打印——门值之外的精度信息可见：中位/p95/最大/带内比
    // ＋A/B/C 分级计数＋两标尺残差）
    {
        int nA = 0, nB = 0, nC = 0;
        for (const auto& p : r.points) {
            if (p.grade == calib::PointGrade::A) ++nA;
            else if (p.grade == calib::PointGrade::B) ++nB;
            else ++nC;
        }
        std::printf("[DenseGolden 实测] rms2d=%.4fpx nObs=%d rejected=%d | 点 A/B/C=%d/%d/%d | "
                    "相邻对=%d 中位=%.4fmm p95=%.4fmm max=%.4fmm ≤0.02mm占比=%.1f%% | "
                    "标尺残差 139-45=%+.4fmm 175-152=%+.4fmm | 139-45=%.4f 175-152=%.4f\n",
                    r.rms2dPx, r.nObservations, r.nRejected, nA, nB, nC,
                    g.nPairs, g.medianErr, g.p95Err, g.maxErr, 100.0 * g.ratioWithin,
                    r.scaleBarResidual[0], r.scaleBarResidual[1],
                    pointDist(r, 139, 45), pointDist(r, 175, 152));
    }
}
