// test_photogram_golden.cpp — 摄影测量精度门（设计文档 docs/plans/2026-11-22-摄影测量功能-design.md §二）
// G1: 检测输出与沙盘认证 CSV 逐字节一致（190 张全量）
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

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "photogram_detect.h"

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
    std::vector<calib::ImageObservation> coded, uncoded;
    std::vector<calib::DetectRow> rows;
    calib::DetectSummary sum;
    ASSERT_NO_THROW(sum = calib::photogramDetectDirectory(kPhotosDir, p, coded, uncoded, &rows));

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
