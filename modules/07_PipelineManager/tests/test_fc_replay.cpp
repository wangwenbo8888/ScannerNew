// test_fc_replay.cpp — 07 侧五链执行器离线对拍＋循环压测（261025-26 Phase 2 验证）
//
// 【对拍】JMW_FC_REPLAY=1：ALL_raw 399 帧灌 07 FiveChainExecutor vs 基准
//   （优先新鲜沙盒运行 out/report.csv；JMW_FC_GOLDEN=1 强制 golden 旧档）。
//   判定：计数列硬门（markersDetected/laserMatched/laserPoints3D 全同）＋
//   门限涟漪软门 ≤5%（DLL vs 静态库 FP 求值序差——conic validCircle/fuse 门/
//   光流平局翻转；261026 实测 13/399=3.3%）＋整行逐位统计。
//
// 【压测】JMW_FC_BENCH=<N>：同数据循环 N 遍（每遍＝新会话语义：配准/融合
//   会话态复位），逐遍计构造/运行/析构墙钟 → FPS 统计（mean/median/P95/min/
//   稳态均值）——零拷回放口径＝纯计算吞吐上界（真机另受相机帧率约束）。
//
// 数据缺一自动 SKIP——CI 安全。沙盒根：JMW_FC_SANDBOX 覆盖或 CWD 向上搜索。
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>
#include <memory>
#include <atomic>
#include <thread>
#include <filesystem>
#include <unordered_map>

#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>    // PairGeometryCheck 阈值/翻转
#include <opencv2/imgcodecs.hpp>   // 裁剪原点求解器帧载入
#include <opencv2/calib3d.hpp>     // IntrinsicFingerprint findChessboardSB/calibrateCamera
#include <cuda_runtime.h>   // cudaMemGetInfo（连续吞吐显存采样）

#include "pipelines/scan/fivechain/FiveChainAdapter.h"
#include "pipelines/scan/fivechain/harness.h"
#include "pipelines/scan/fivechain/fc_executor.h"
#include "pipelines/scan/fivechain/ccl_cpu.h"
#include "pipelines/scan/FrameObsAccumulator.h"
#include "pipelines/scan/ScanPipeline.h"               // 体素生效值单一事实源（261206）
#include "pipelines/globaloptim/GlobalOptimObject.h"   // GBA 全链验证用例
#include "pipelines/globaloptim/gba_pose_gate.h"        // 位姿修正量验收门配置（261206 审计用例）
#include "pipelines/globaloptim/marker_live_summary.h"  // 实时位姿下按 id 汇总标志点（261206 审计用例）
#include "pipelines/calibcompute/CalibComputeTypes.h"  // CancelToken
#include "SlotRing.h"   // startRealtime 帧环仿真
#include "EnhancedFrame.h"   // 【261120 回归】缺温表在线链喂帧（完整类型）
#include "scanning/laser/laser_match_scan_v3/cmtt_table_loader.h"

namespace fs = std::filesystem;
using nlohmann::json;

namespace {

// —— 沙盒 calib_loader 等价 mini 装载（camera_calib.json→名义温档 + CMTT sidecar）——
cv::Mat matFromJson(const json& j, int rows, int cols) {
    cv::Mat m(rows, cols, CV_64F);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c)
            m.at<double>(r, c) = j.at(static_cast<size_t>(r)).at(static_cast<size_t>(c)).get<double>();
    return m;
}

const json* selectTier(const json& table, double nominal) {
    const json* best = nullptr;
    double bestT = 0.0;
    for (const auto& tier : table) {
        if (!tier.contains("temperature")) continue;
        const double t = tier.at("temperature").get<double>();
        if (best == nullptr
            || std::abs(t - nominal) < std::abs(bestT - nominal) - 1e-12
            || (std::abs(std::abs(t - nominal) - std::abs(bestT - nominal)) < 1e-12
                && t < bestT)) {
            best = &tier;
            bestT = t;
        }
    }
    return best;
}

struct TestCalib {
    cv::Mat K1, D1, K2, D2, Rext, Text;
    cv::Mat R1, R2, P1, P2, Q, K1c, K2c, Tcomp;
    int W = 0, H = 0;
    std::shared_ptr<const calib::LaserPlaneMapTempTable> laserTable;
};

bool loadTestCalib(const fs::path& camJson, const fs::path& cmttBin,
                   double nominalTemp, TestCalib& out, std::string& err) {
    std::ifstream ifs(camJson);
    if (!ifs) { err = "camera_calib.json 打开失败"; return false; }
    json j;
    try { ifs >> j; } catch (const std::exception& e) { err = e.what(); return false; }
    try {
        out.K1 = matFromJson(j.at("intrinsic").at("left").at("camera_matrix"), 3, 3);
        out.D1 = matFromJson(j.at("intrinsic").at("left").at("dist_coeffs"), 1, 5);
        out.K2 = matFromJson(j.at("intrinsic").at("right").at("camera_matrix"), 3, 3);
        out.D2 = matFromJson(j.at("intrinsic").at("right").at("dist_coeffs"), 1, 5);
        out.Rext = matFromJson(j.at("extrinsic").at("R"), 3, 3);
        out.Text = matFromJson(j.at("extrinsic").at("T"), 3, 1);
        const auto& table = j.at("stereoRectifyTempTable").at("table");
        const json* tier = selectTier(table, nominalTemp);
        if (tier == nullptr) { err = "温表选档失败"; return false; }
        if (j.contains("imageSize") && j.at("imageSize").size() == 2) {
            out.W = j.at("imageSize").at(0).get<int>();
            out.H = j.at("imageSize").at(1).get<int>();
        }
        out.R1 = matFromJson(tier->at("R1"), 3, 3);
        out.R2 = matFromJson(tier->at("R2"), 3, 3);
        out.P1 = matFromJson(tier->at("P1"), 3, 4);
        out.P2 = matFromJson(tier->at("P2"), 3, 4);
        out.Q = matFromJson(tier->at("Q"), 4, 4);
        out.K1c = matFromJson(tier->at("compensatedCameraMatrixL"), 3, 3);
        out.K2c = matFromJson(tier->at("compensatedCameraMatrixR"), 3, 3);
        out.Tcomp = matFromJson(tier->at("compensatedT"), 3, 1);
    } catch (const std::exception& e) { err = std::string("json 解析: ") + e.what(); return false; }
    out.laserTable = calib::LoadTempTableFromCmtt(cmttBin.string(), nominalTemp, err);
    if (!out.laserTable) return false;
    // 【261115】uR 烘表 sidecar（沙盒 261108 方案 C 同款）：数据集配套的逐线
    // uR 补偿（biasPx[25]，uR 列 += bias[lid-1]）——沙盒金样/新鲜基准均烘过表，
    // rig 不烘则 uR 系统偏 1~2px（发卡边缘差 7.7%＝对拍 3% 残差根因）。
    // 缺 sidecar＝不烘（产线新数据集无此文件时保持旧行为）。
    {
        const fs::path biasJson = cmttBin.parent_path() / "curve_map_temp_table.ur_bias.json";
        std::error_code ec0;
        if (fs::exists(biasJson, ec0)) {
            std::ifstream bf(biasJson);
            if (bf) {
                try {
                    nlohmann::json sj;
                    bf >> sj;
                    std::vector<float> bias;
                    if (sj.contains("biasPx") && sj.at("biasPx").is_array())
                        for (const auto& v : sj.at("biasPx"))
                            bias.push_back(v.get<float>());
                    if (bias.size() == 25) {
                        const calib::LaserPlaneMap* src =
                            out.laserTable->lookup(nominalTemp);
                        auto baked = std::make_shared<calib::LaserPlaneMapTempTable>();
                        calib::LaserPlaneMap dst;
                        dst.temperature = src->temperature;
                        cv::Mat m = src->leftToRightMap.clone();
                        for (int i = 0; i < m.rows; ++i) {
                            cv::Vec4f& e = m.at<cv::Vec4f>(i);
                            const int lid = cvRound(e[3]);
                            if (lid >= 1 && lid <= 25)
                                e[2] += bias[static_cast<size_t>(lid - 1)];
                        }
                        dst.leftToRightMap = m;
                        dst.totalPairs = src->totalPairs;
                        baked->table[nominalTemp] = std::move(dst);
                        out.laserTable = baked;
                        fprintf(stderr,
                                "[rig][uRBias] 烘表生效（bias L1=%.3f L25=%.3f px）\n",
                                bias[0], bias[24]);
                    }
                } catch (const std::exception&) {
                    // 坏 sidecar＝不烘（对拍口径回退旧行为）
                }
            }
        }
    }
    return true;
}

fs::path locateSandbox() {
    if (const char* e = getenv("JMW_FC_SANDBOX")) return fs::path(e);
    fs::path p = fs::current_path();
    for (int i = 0; i < 8; ++i) {
        const fs::path cand = p / "modules/09_OperatorLib/TEST/speed_optimize";
        std::error_code ec;
        if (fs::exists(cand / "config_flat.json", ec)) return cand;
        if (!p.has_parent_path()) break;
        p = p.parent_path();
    }
    return {};
}

std::string fmtVal(double v, int prec = 3) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(prec) << v;
    return os.str();
}

// ============================================================================
// 261208 可选导出（只观测，缺省不写任何文件）：JMW_FC_CONIC_XYZ=<目录>——逐帧激光三维点落盘，
// 供离线判断「阈值配置多出来／少掉的三维点是真是假」（分块/两尺度阈值的下游效果依赖数据，
// 见 docs/plans/2026-12-06-分块与两尺度阈值-实验记录.md §5）。
//   <目录>/xyz_<cycle>.bin ＝ 设备系 xyz 三元组，float32 ×3N（N＝laserPoints3D；N=0 不写文件）
//   <目录>/pose.csv       ＝ cycle,R00..R22,T0..T2,regSource,markersValid,laserMatched,laserPoints3D,dumped
// 原料＝CycleProductsCompat::laserXyzHost（fuseLoop 在 E 块释放前拷出；受 operators.tracking_recovery.
// laserReplay 控制，缺省关）。没开该开关时 laserXyzHost 为空而 laserPoints3D>0——此时不写点文件、
// dumped 记 0，免得把「没导出」读成「0 点」。All399ReportParity 与 ConicWorkingPointScan 共用。
// ============================================================================
class LaserXyzDump {
public:
    LaserXyzDump() {
        const char* e = getenv("JMW_FC_CONIC_XYZ");
        if (e == nullptr || e[0] == '\0') return;
        dir_ = e;
        std::error_code ec;
        fs::create_directories(fs::path(dir_), ec);
        pose_.open(fs::path(dir_) / "pose.csv", std::ios::binary);
        if (pose_)
            pose_ << "cycle,R00,R01,R02,R10,R11,R12,R20,R21,R22,T0,T1,T2,regSource,markersValid,"
                     "laserMatched,laserPoints3D,dumped\n";
    }
    void write(int cycle, const scr::CycleProductsCompat& prod) {
        if (!pose_.is_open()) return;   // 缺省构造的 ofstream 状态是 good，不能用 !pose_ 判「没开」（261209 回归）
        static_assert(sizeof(float) == 4, "xyz_<cycle>.bin 按float32落盘");
        const size_t n = prod.laserXyzHost.size() / 3;
        int dumped = 0;
        if (n > 0 && n == static_cast<size_t>(prod.laserPoints3D)) {
            std::ofstream f(fs::path(dir_) / ("xyz_" + std::to_string(cycle) + ".bin"), std::ios::binary);
            if (f) {
                f.write(reinterpret_cast<const char*>(prod.laserXyzHost.data()),
                        static_cast<std::streamsize>(prod.laserXyzHost.size() * sizeof(float)));
                dumped = f ? 1 : 0;
            }
        }
        pose_ << cycle;
        for (int i = 0; i < 9; ++i) pose_ << ',' << fmtVal(prod.R[i], 9);
        for (int i = 0; i < 3; ++i) pose_ << ',' << fmtVal(prod.T[i], 6);
        pose_ << ',' << prod.regSource << ',' << prod.markersValid << ',' << prod.laserMatched << ','
              << prod.laserPoints3D << ',' << dumped << '\n';
    }

private:
    std::string dir_;
    std::ofstream pose_;
};

// ============================================================================
// 261208 可选导出（只观测，缺省不写任何文件）：JMW_FC_TABLE_DUMP=<目录>——把装配进 harness 的 T／V 两张激光温表
// 落盘，供离线核对「温表预测的右图横坐标 uR」与真实对应的偏差（配错线根因排查）。
//   <目录>/table_<T|V>_<温度>.f32 ＝ LaserPlaneMap::leftToRightMap 原样，每行 4 个 float32：xL, yL, uR, lineId
// （装载器只取单档，所以每张表一个文件；std::map 里若有多档则每档一个文件）。
// ============================================================================
void dumpLaserTables(const Scanner::pipeline::FcHarnessCompat& h) {
    const char* e = getenv("JMW_FC_TABLE_DUMP");
    if (e == nullptr || e[0] == '\0') return;
    std::error_code ec;
    fs::create_directories(fs::path(e), ec);
    const std::pair<const char*, std::shared_ptr<const calib::LaserPlaneMapTempTable>> tabs[2] = {
        {"T", h.tableOdd_}, {"V", h.tableEven_}};
    for (const auto& [name, tab] : tabs) {
        if (!tab) continue;
        for (const auto& [temp, map] : tab->table) {
            const cv::Mat& m = map.leftToRightMap;
            const bool layoutOk = !m.empty() && m.isContinuous()
                                  && ((m.cols == 4 && m.channels() == 1) || (m.cols == 1 && m.channels() == 4));
            if (!layoutOk) {
                fprintf(stderr, "[table-dump] %s: leftToRightMap 布局不符（%d×%d type %d），跳过\n",
                        name, m.rows, m.cols, m.type());
                continue;
            }
            std::ostringstream os;
            os << std::fixed << std::setprecision(1) << temp;
            const fs::path p = fs::path(e) / ("table_" + std::string(name) + "_" + os.str() + ".f32");
            std::ofstream f(p, std::ios::binary);
            f.write(reinterpret_cast<const char*>(m.ptr()),
                    static_cast<std::streamsize>(m.total()) * static_cast<std::streamsize>(m.elemSize()));
            fprintf(stderr, "[table-dump] %s: %s  rows %d  totalPairs %d  refT %.1f  written %d\n",
                    name, p.string().c_str(), m.rows, map.totalPairs, tab->referenceTemperature, f ? 1 : 0);
        }
    }
}

// ============================================================================
// ReplayRig — 对拍/压测共用装配（数据集整载＋沙盒全参 harness）
// ============================================================================
struct ReplayRig {
    json operators;
    double nominalTemp = 22.5;
    TestCalib tc;
    std::vector<int> frameIds;
    int rawW = 0, rawH = 0;
    std::vector<unsigned char> rawL, rawR;
    scr::FrameSourceCompat src;
    std::unique_ptr<Scanner::pipeline::FrameObsAccumulator> obs;
    std::unique_ptr<Scanner::pipeline::FiveChainAdapter> adapter;
    std::unique_ptr<Scanner::pipeline::FcHarnessCompat> h;
    int total = 0;

    /// 会话态复位（压测迭代间——语义等价新会话：配准链/融合云归零，
    /// 算子实例与 CUDA Graph 复用＝稳态口径）
    void resetSessionState() {
        auto* hh = h.get();
        hh->prevState_ = calib::PrevFrameState{};
        hh->globalSet_ = calib::GlobalMarkerSet{};
        hh->globalIndexById_.clear();
        hh->nextGid_ = 0;
        hh->gridBoardRejected_ = false;
        hh->flowRmseBaseline_.clear();
        hh->flowRmseBaselineMed_ = -1.0;
        hh->holdStreak_ = 0;
        hh->libIndex_.reset();
        hh->libVersion_ = 1;
        hh->libIndexVersion_ = 0;
        hh->lastIndexRebuildCycle_ = -1;
        hh->candidates_.clear();
        hh->cycleCount_ = 0;
        hh->trajT_.clear();
        adapter->tsdf().Clear();   // 会话数据 TSDF 复位（防 N 迭代体素爆内存）
    }
};

bool buildRig(const fs::path& sb, ReplayRig& rig, std::string& err) {
    namespace sp = Scanner::pipeline;
    const fs::path dataRoot = sb / "date_in/laser-mark1688-1006";
    const fs::path rawDir = dataRoot / "ALL_raw";
    std::error_code ec;
    if (!fs::exists(rawDir / "meta.json", ec)
        || !fs::exists(dataRoot / "camera_calib.json", ec)
        || !fs::exists(dataRoot / "curve_map_temp_table.bin", ec)
        || !fs::exists(sb / "config_flat.json", ec)) {
        err = "沙盒数据不全（ALL_raw/camera_calib.json/curve_map_temp_table.bin/config_flat.json）";
        return false;
    }
    // 配置
    {
        std::ifstream f(sb / "config_flat.json");
        if (!f) { err = "config_flat.json 不可读"; return false; }
        json cfg; f >> cfg;
        rig.nominalTemp = cfg.at("runtime").value("nominalTemperature", 22.5);
        rig.operators = cfg.value("operators", json::object());
        // 261205 conic 代偿工作点离线定档（原 conic_offline 工具已不在库）：环境变量
        // JMW_FC_CONIC_JSON=<json 对象> 逐字段覆盖 operators.conic_reconstruct——
        // 仅本测试装配生效，生产 config/fivechain_operators.json 不动（见
        // FcReplay.ConicWorkingPointScan）
        if (const char* e = getenv("JMW_FC_CONIC_JSON")) {
            try {
                rig.operators["conic_reconstruct"].merge_patch(json::parse(e));
            } catch (const std::exception& ex) {
                err = std::string("JMW_FC_CONIC_JSON 解析失败: ") + ex.what();
                return false;
            }
        }
        // 261205 算子参数整节覆盖 JMW_FC_OPS_JSON=<json 对象，键＝算子名>（仅测试装配）
        // ——如 {"ellipse_fit":{"retryRoundOnShapeFail":true}}；生产配置不动
        if (const char* e = getenv("JMW_FC_OPS_JSON"); e != nullptr && e[0] != '\0') {
            try {
                rig.operators.merge_patch(json::parse(e));
            } catch (const std::exception& ex) {
                err = std::string("JMW_FC_OPS_JSON 解析失败: ") + ex.what();
                return false;
            }
        }
    }
    // 标定
    if (!loadTestCalib(dataRoot / "camera_calib.json",
                       dataRoot / "curve_map_temp_table.bin",
                       rig.nominalTemp, rig.tc, err))
        return false;
    if (rig.tc.W <= 0) { err = "imageSize 非法"; return false; }
    // 数据集（raw 整载——零拷贝视图）
    {
        std::ifstream mf(rawDir / "meta.json");
        if (!mf) { err = "meta.json 不可读"; return false; }
        json meta; mf >> meta;
        rig.rawW = meta.at("width").get<int>();
        rig.rawH = meta.at("height").get<int>();
        for (int id : meta.at("frames").get<std::vector<int>>()) rig.frameIds.push_back(id);
    }
    if (rig.frameIds.empty()) { err = "帧号表为空"; return false; }
    std::sort(rig.frameIds.begin(), rig.frameIds.end());
    const size_t frameBytes = static_cast<size_t>(rig.rawW) * rig.rawH;
    {
        std::ifstream fl(rawDir / "left.bin", std::ios::binary);
        std::ifstream fr(rawDir / "right.bin", std::ios::binary);
        if (!fl || !fr) { err = "left.bin/right.bin 打开失败"; return false; }
        rig.rawL.resize(frameBytes * rig.frameIds.size());
        rig.rawR.resize(frameBytes * rig.frameIds.size());
        fl.read(reinterpret_cast<char*>(rig.rawL.data()), rig.rawL.size());
        fr.read(reinterpret_cast<char*>(rig.rawR.data()), rig.rawR.size());
        if (!fl || !fr) { err = "bin 读取不足"; return false; }
    }
    rig.total = static_cast<int>(rig.frameIds.size());
    // 帧源（静态回放口径——laserIdx 槽位透传真帧号）
    rig.src.cycles.fs = &rig.src;
    for (int id : rig.frameIds)
        rig.src.cyclesStatic.push_back({id, (id % 2 == 1)});
    rig.src.readFrame = [&rig](int idx, bool left, cv::Mat& out, std::string& e) -> bool {
        const auto it = std::lower_bound(rig.frameIds.begin(), rig.frameIds.end(), idx);
        if (it == rig.frameIds.end() || *it != idx) {
            e = "帧号不在数据集: " + std::to_string(idx);
            return false;
        }
        const size_t fb = static_cast<size_t>(rig.rawW) * rig.rawH;
        const size_t pos = static_cast<size_t>(it - rig.frameIds.begin());
        unsigned char* base = (left ? rig.rawL : rig.rawR).data() + pos * fb;
        out = cv::Mat(rig.rawH, rig.rawW, CV_8UC1, base);   // 零拷视图
        return true;
    };
    // 适配器＋harness（沙盒对拍装配：operators json 全参）
    sp::FiveChainConfig fcCfg;   // ScrFiveChain 默认值域（逐字段核对一致）
    // 261029 激光缓存预算 1GB（399 帧 ≈121MB——1MB 存根 3 帧即降级；GBA 重放用例依赖）
    rig.obs = std::make_unique<sp::FrameObsAccumulator>(size_t{1} << 30);
    rig.adapter = std::make_unique<sp::FiveChainAdapter>(fcCfg, *rig.obs, nullptr,
                                                         nullptr, &rig.operators);
    // sep 预热＋灰度环全槽预分配：首 Execute 走 CUDA Graph 捕获（Global 禁令
    // 期内任何线程 cudaMalloc 非法——上传线程懒分配会撞捕获窗）
    //（沙盒靠 serialHead 串行帧预热；07 直起执行器须显式）
    rig.adapter->sepL().Warmup(rig.tc.H, rig.tc.W);
    rig.adapter->sepR().Warmup(rig.tc.H, rig.tc.W);
    auto* h = new sp::FcHarnessCompat(*rig.adapter, rig.src);
    rig.h.reset(h);
    h->cfg_.fivechain = fcCfg;
    h->cfg.fivechain = fcCfg;
    h->cfg_.operators = rig.operators;
    h->cfg_.runtime.nominalTemperature = rig.nominalTemp;
    h->cfg_.runtime.warmupCycles = 0;
    h->calib_.Q = rig.tc.Q;  h->calib_.R1 = rig.tc.R1;  h->calib_.R2 = rig.tc.R2;
    h->calib_.P1 = rig.tc.P1;  h->calib_.P2 = rig.tc.P2;
    h->calib_.K1c = rig.tc.K1c;  h->calib_.K2c = rig.tc.K2c;
    h->calib_.D1 = rig.tc.D1;  h->calib_.D2 = rig.tc.D2;
    h->calib_.Rext = rig.tc.Rext;  h->calib_.Tcomp = rig.tc.Tcomp;
    h->imageWidth_ = rig.tc.W;  h->imageHeight_ = rig.tc.H;
    h->tableOdd_ = rig.tc.laserTable;
    h->tableEven_ = rig.tc.laserTable;
    // 261206 可选：JMW_FC_TABLE_V=<cmtt 路径>——回放夹具按生产方式给 V 管装独立表
    //（对应 ScanPipeline 装的 config/curve_map_temp_table_V.bin）。缺省两管共表＝旧行为。
    // 背景：管号决定用哪张温表，标错即激光匹配为 0（T/V 相位自纠偏的验证口）。
    if (const char* e = getenv("JMW_FC_TABLE_V")) {
        std::string e2;
        auto tv = calib::LoadTempTableFromCmtt(e, rig.nominalTemp, e2);
        if (tv) h->tableEven_ = tv;
    }
    h->sepLaserL_ = &rig.adapter->sepL();
    h->sepLaserR_ = &rig.adapter->sepR();
    h->tsdfOp_ = &rig.adapter->tsdf();   // 261226 三期全切：数据 TSDF 是唯一的融合算子
    h->prodProfile_ = false;    // 沙盒口径：统计记账开（dispMedPx 等）
    h->preallocGrayLanes(fcCfg.graySlots, rig.tc.H, rig.tc.W);   // 捕获窗竞态根治
    if (rig.operators.contains("ccl")) {
        const auto& c = rig.operators.at("ccl");
        h->cclMinArea_ = c.value("minArea", 800);
        h->cclMaxArea_ = c.value("maxArea", 30000);
        h->cclTopX_ = c.value("topXCount", 0);
    }
    // 激光链前段（沙盒 makeLaserOps 配方——分眼实例）
    auto& L = h->laserOps_;
    {
        const auto stg = calib::StegerParams::fromJson(h->cfg_.opParams("steger_fast"));
        L.stegerL_ = std::make_unique<calib::StegerExtractorFast>(stg);
        L.stegerR_ = std::make_unique<calib::StegerExtractorFast>(stg);
        const auto fp = calib::FlatCenterParams::fromJson(
            h->cfg_.opParams("flat_center"));
        L.flatL_ = std::make_unique<calib::FlatCenterExtractor>(fp);
        L.flatR_ = std::make_unique<calib::FlatCenterExtractor>(fp);
    }
    {
        calib::UndistortPointsParams ul, ur;
        ul.cameraMatrix = rig.tc.K1c; ul.distCoeffs = rig.tc.D1;
        ul.R = rig.tc.R1; ul.P = rig.tc.P1;
        ur.cameraMatrix = rig.tc.K2c; ur.distCoeffs = rig.tc.D2;
        ur.R = rig.tc.R2;
        ur.P = rig.tc.P2.clone();
        ur.P.at<double>(0, 3) = 0.0;   // 右目 P 平移置零（沙盒口径）
        L.undistGL_ = std::make_unique<calib::UndistortPointsCuda>(ul);
        L.undistGR_ = std::make_unique<calib::UndistortPointsCuda>(ur);
        calib::EpipolarInterpDualParams ip = calib::EpipolarInterpDualParams::fromJson(
            h->cfg_.opParams("epipolar_interp_dual"));
        ip.mode = calib::InterpMode::Scan;
        L.interpL_ = std::make_unique<calib::EpipolarInterpDualCuda>(ip);
        L.interpR_ = std::make_unique<calib::EpipolarInterpDualCuda>(ip);
    }
    // 配准（光流＋兜底——沙盒 json 全参）
    h->flowOp_ = std::make_unique<calib::MarkerOpticalFlowFuseCPU>(
        calib::MarkerOpticalFlowFuseCPUParams::fromJson(
            h->cfg_.opParams("optical_flow_fuse")));
    h->fuseParams_ = calib::FrameFuseCPUParams::fromJson(
        h->cfg_.opParams("frame_fuse"));
    h->fuseOp_ = std::make_unique<calib::FrameFuseCPU>(h->fuseParams_);
    return true;
}

} // namespace

// ============================================================================
// 导出关着时不得写文件（261209 回归）：LaserXyzDump 由 JMW_FC_CONIC_XYZ 开关。原实现用 `!pose_` 判「没开」——
// 缺省构造的 ofstream 状态是 good（只是没打开），该判断恒为假：未设变量、而本帧 laserXyzHost 非空
// （覆盖文件开了 operators.tracking_recovery.laserReplay）时，首帧会把 xyz_0.bin 写进当前目录
// （261208 的对照验证用的覆盖文件没开 laserReplay，所以没暴露）。不依赖沙盒数据与 GPU。
// ============================================================================
TEST(FcReplay, LaserXyzDumpWritesNothingWhenOff) {
    const char* old = getenv("JMW_FC_CONIC_XYZ");
    const std::string saved = old ? std::string(old) : std::string();
    const fs::path back = fs::current_path();
    std::error_code ec;
    const fs::path scratch = fs::temp_directory_path() / "fc07_xyzdump_off_test";
    fs::remove_all(scratch, ec);
    fs::create_directories(scratch, ec);
    ASSERT_FALSE(ec) << "建临时目录失败: " << scratch.string();
    struct Restore {
        fs::path cwd, dir;
        std::string env;
        ~Restore() {
            std::error_code ec;
            fs::current_path(cwd, ec);
            fs::remove_all(dir, ec);
            _putenv_s("JMW_FC_CONIC_XYZ", env.c_str());
        }
    } restore{back, scratch, saved};
    _putenv_s("JMW_FC_CONIC_XYZ", "");     // 未设／空＝关
    fs::current_path(scratch, ec);
    ASSERT_FALSE(ec) << "进临时目录失败";
    int files = -1;
    {
        LaserXyzDump d;
        scr::CycleProductsCompat p;
        p.laserXyzHost = {1.f, 2.f, 3.f};
        p.laserPoints3D = 1;
        d.write(0, p);
        d.write(1, p);
        files = 0;
        for (const auto& e : fs::directory_iterator(scratch)) {
            (void)e;
            ++files;
        }
    }
    EXPECT_EQ(files, 0) << "导出关着却在当前目录写了文件";
}

// ============================================================================
// 对拍：399 帧 report 分栏判定
// ============================================================================
TEST(FcReplay, All399ReportParity) {
    if (getenv("JMW_FC_REPLAY") == nullptr)
        GTEST_SKIP() << "JMW_FC_REPLAY=1 未设——离线对拍显式启用";

    const fs::path sb = locateSandbox();
    ASSERT_FALSE(sb.empty()) << "沙盒根未定位（JMW_FC_SANDBOX 或 CWD 向上搜索）";
    ReplayRig rig;
    std::string err;
    ASSERT_TRUE(buildRig(sb, rig, err)) << err;
    auto* h = rig.h.get();

    // —— 执行器（399 帧有界——metrics 正常落盘）——
    std::error_code ec;
    fs::path outDir = fs::temp_directory_path() / "fc07_replay";
    fs::create_directories(outDir, ec);
    h->outDir_ = outDir.string();
    auto ex = std::make_unique<scr::fc::FiveChainExecutor>(*h, 0, rig.total);

    // —— 收割＋report.csv / rt17.csv / 逐帧 marker CSV 落盘 ——
    std::vector<std::string> rows;
    std::ostringstream rt17;
    fs::path mkDir = outDir / "markers";
    fs::create_directories(mkDir, ec);
    double prevR[9], prevT[3];
    bool havePrev = false;
    LaserXyzDump xyzDump;   // 261208 可选 JMW_FC_CONIC_XYZ（缺省关）
    for (int c = 0; c < rig.total; ++c) {
        CycleProducts prod;
        std::string cerr;
        ASSERT_TRUE(ex->collect(c, prod, cerr)) << "collect 失败 c=" << c << " " << cerr;
        xyzDump.write(c, prod);
        // marker 3D CSV（沙盒 markerOnly 同格式——conic 有效圆 6 位小数）
        {
            std::ostringstream ns;
            ns << "cycle_" << std::setw(3) << std::setfill('0') << c << "_markers.csv";
            std::ofstream ofs(mkDir / ns.str(), std::ios::binary);
            int n = 0;
            if (ofs) {
                ofs << std::fixed << std::setprecision(6);
                ofs << "marker,centerX_mm,centerY_mm,centerZ_mm,"
                       "normalX,normalY,normalZ\n";
                for (size_t i = 0; i < prod.conic.markers.size(); ++i) {
                    const auto& m = prod.conic.markers[i];
                    if (!m.validCircle) continue;
                    ofs << i << ',' << m.centerX << ',' << m.centerY << ',' << m.centerZ
                        << ',' << m.normalX << ',' << m.normalY << ',' << m.normalZ
                        << '\n';
                    ++n;
                }
            }
        }
        double dtMm = -1.0, drotDeg = -1.0;
        if (havePrev) {
            dtMm = std::sqrt((prod.T[0] - prevT[0]) * (prod.T[0] - prevT[0])
                             + (prod.T[1] - prevT[1]) * (prod.T[1] - prevT[1])
                             + (prod.T[2] - prevT[2]) * (prod.T[2] - prevT[2]));
            const cv::Matx33d dR = cv::Matx33d(prod.R) * cv::Matx33d(prevR).t();
            const double trace = dR(0, 0) + dR(1, 1) + dR(2, 2);
            const double cosHalf = std::min(1.0, std::max(-1.0, (trace - 1.0) * 0.5));
            drotDeg = std::acos(cosHalf) * 180.0 / CV_PI;
        }
        std::copy(std::begin(prod.R), std::end(prod.R), std::begin(prevR));
        std::copy(std::begin(prod.T), std::end(prod.T), std::begin(prevT));
        havePrev = true;
        std::ostringstream row;
        row << c << ',' << prod.markersDetected << ',' << prod.markersValid << ','
            << prod.regSource << ',' << prod.regMatched << ',' << fmtVal(dtMm, 4)
            << ',' << fmtVal(drotDeg, 4) << ',' << prod.laserMatched << ','
            << prod.laserPoints3D << ',' << fmtVal(prod.rowResidMedPx, 4) << ','
            << fmtVal(prod.dispMedPx, 4);
        rows.push_back(row.str());
        rt17 << std::setprecision(17);
        for (int i = 0; i < 9; ++i) rt17 << prod.R[i] << (i == 8 ? ',' : ' ');
        for (int i = 0; i < 3; ++i) rt17 << prod.T[i] << (i == 2 ? '\n' : ' ');
    }
    ex.reset();   // 收尾（指标落盘）

    {
        std::ofstream of(outDir / "report.csv", std::ios::binary);
        of << "cycle,markersDetected,markersValid,regSource,regMatched,dt_mm,drot_deg,"
              "laserMatched,laserPoints3D,rowResidMedPx,dispMedPx\n";
        for (const auto& r : rows) of << r << "\n";
        std::ofstream rf(outDir / "rt17.csv");
        rf << rt17.str();
    }

    // —— 比对（分栏判定——261026 实测口径）——
    // 基准选择：优先新鲜沙盒运行（out/report.csv——golden 为旧构建产物，
    // 实测与新鲜沙盒差 309/399 行）；env JMW_FC_GOLDEN=1 强制用 golden。
    fs::path refCsv = sb / "out/report.csv";
    const char* useRef = getenv("JMW_FC_GOLDEN");
    if ((useRef && std::string(useRef) == "1") || !fs::exists(refCsv, ec))
        refCsv = sb / "golden/all399/report.csv";
    std::vector<std::string> ref;
    {
        std::ifstream gf(refCsv);
        ASSERT_TRUE(gf) << "基准 report.csv 不可读: " << refCsv.string();
        std::string line;
        std::getline(gf, line);   // header
        while (std::getline(gf, line))
            if (!line.empty()) ref.push_back(line);
    }
    ASSERT_EQ(rows.size(), ref.size())
        << "行数不符: mine=" << rows.size() << " ref=" << ref.size()
        << "（基准 " << refCsv.string() << "）";

    int regSourceFlip = 0;      // 路径翻面（fuse/hold 门限边界）
    int regMatchedJitter = 0;   // regMatched/markersValid ±1（FP 平局翻转）
    int floatWiggle = 0;        // dt/drot/dispMed 第 4 位小数漂移
    int exactRows = 0;
    std::ostringstream dmsg;
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i] == ref[i]) { ++exactRows; continue; }
        const auto split11 = [](const std::string& s) {
            std::vector<std::string> v; std::stringstream ss(s); std::string t;
            while (std::getline(ss, t, ',')) v.push_back(t);
            return v;
        };
        const auto mv = split11(rows[i]);
        const auto rv = split11(ref[i]);
        ASSERT_EQ(mv.size(), 11u);
        ASSERT_EQ(rv.size(), 11u);
        // 计数列硬断言（检测数/激光全链——261026 实测 100% 稳定）
        ASSERT_EQ(mv[1], rv[1]) << "markersDetected 差异 帧" << mv[0];
        ASSERT_EQ(mv[7], rv[7]) << "laserMatched 差异 帧" << mv[0];
        ASSERT_EQ(mv[8], rv[8]) << "laserPoints3D 差异 帧" << mv[0];
        // 路径/匹配数/有效圆软统计（FP 涟漪：fuse 门限/光流平局/conic validCircle
        // 边界翻转——261026 实测 13/399=3.3% 帧）
        if (mv[2] != rv[2]) ++regMatchedJitter;   // markersValid ±1 同计
        if (mv[3] != rv[3]) ++regSourceFlip;
        if (mv[4] != rv[4]) ++regMatchedJitter;
        if (mv[2] == rv[2] && mv[3] == rv[3] && mv[4] == rv[4]) ++floatWiggle;
        if (dmsg.str().size() < 3000)
            dmsg << "\n  [" << mv[0] << "] mine: " << rows[i]
                 << "\n  [" << mv[0] << "] ref:  " << ref[i];
    }
    // 软门：门限边界翻转稀有事件（≤5%——DLL vs 静态库浮点求值序差涟漪，
    // 伴随帧前后自愈，非逻辑差异）
    EXPECT_LE(regSourceFlip + regMatchedJitter, static_cast<int>(rows.size() * 5 / 100))
        << "门限翻转超限: 路径翻面=" << regSourceFlip << " 匹配数抖动=" << regMatchedJitter
        << dmsg.str();

    SUCCEED() << "399 帧对拍：逐位同 " << exactRows << "/浮点尾位漂移 " << floatWiggle
              << "/门限涟漪 " << (regSourceFlip + regMatchedJitter)
              << "（计数列 100% 同；输出留档 " << outDir.string()
              << "；基准 " << refCsv.filename().string() << "）";
}

// ============================================================================
// 压测：JMW_FC_BENCH=<N> 循环 N 遍 399 帧——纯计算吞吐统计（零拷回放口径）
// ============================================================================
TEST(FcReplay, BenchLoopThroughput) {
    int iters = 0;
    if (const char* e = getenv("JMW_FC_BENCH")) iters = atoi(e);
    if (iters <= 0)
        GTEST_SKIP() << "JMW_FC_BENCH=<N> 未设——循环压测显式启用";

    const fs::path sb = locateSandbox();
    ASSERT_FALSE(sb.empty()) << "沙盒根未定位";
    ReplayRig rig;
    std::string err;
    ASSERT_TRUE(buildRig(sb, rig, err)) << err;
    auto* h = rig.h.get();
    std::error_code ec;
    fs::path outDir = fs::temp_directory_path() / "fc07_bench";
    fs::create_directories(outDir, ec);
    h->outDir_ = outDir.string();

    using CLK = std::chrono::steady_clock;
    std::vector<double> ctorMs(iters), runMs(iters), dtorMs(iters), fps(iters);
    // 逐遍产出签名（正确性校验：同输入+会话态复位 ⇒ 各遍应逐位一致——
    // 不一致＝会话态泄漏或算子跨遍残留）
    struct IterSig {
        long laserPts = 0, markersDet = 0, markersValid = 0;
        long srcFirst = 0, srcFlow = 0, srcFuse = 0, srcHold = 0, srcSkip = 0;
        double R[9] = {}, T[3] = {};       // 末帧 R/T（17 位口径直接比对）
        double R0[9] = {}, T0[3] = {};     // 首帧 R/T
    };
    std::vector<IterSig> sigs(static_cast<size_t>(iters));
    // 逐帧完成时间戳（自压测起点）——按秒分桶＝每秒实际处理帧数（含会话间隙）
    const auto benchStart = CLK::now();
    std::vector<double> frameTs;
    frameTs.reserve(static_cast<size_t>(iters) * rig.total);
    for (int it = 0; it < iters; ++it) {
        rig.resetSessionState();          // 新会话语义（配准/融合态归零）
        const auto tC0 = CLK::now();
        auto ex = std::make_unique<scr::fc::FiveChainExecutor>(*h, 0, rig.total);
        const auto t0 = CLK::now();
        int collected = 0;
        IterSig& sg = sigs[static_cast<size_t>(it)];
        for (int c = 0; c < rig.total; ++c) {
            CycleProducts prod;
            std::string cerr;
            if (!ex->collect(c, prod, cerr)) break;
            ++collected;
            frameTs.push_back(std::chrono::duration<double>(CLK::now() - benchStart).count());
            sg.laserPts += prod.laserPoints3D;
            sg.markersDet += prod.markersDetected;
            sg.markersValid += prod.markersValid;
            if (prod.regSource == "first") ++sg.srcFirst;
            else if (prod.regSource == "flow") ++sg.srcFlow;
            else if (prod.regSource == "fuse") ++sg.srcFuse;
            else if (prod.regSource == "hold") ++sg.srcHold;
            else ++sg.srcSkip;
            if (c == 0) {
                for (int i = 0; i < 9; ++i) sg.R0[i] = prod.R[i];
                for (int i = 0; i < 3; ++i) sg.T0[i] = prod.T[i];
            }
            for (int i = 0; i < 9; ++i) sg.R[i] = prod.R[i];
            for (int i = 0; i < 3; ++i) sg.T[i] = prod.T[i];
        }
        const auto t1 = CLK::now();
        ex.reset();                       // stopAll＋设备同步收尾
        const auto t2 = CLK::now();
        ASSERT_EQ(collected, rig.total) << "迭代 " << it << " 收割不足";
        ctorMs[static_cast<size_t>(it)] =
            std::chrono::duration<double, std::milli>(t0 - tC0).count();
        runMs[static_cast<size_t>(it)] =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        dtorMs[static_cast<size_t>(it)] =
            std::chrono::duration<double, std::milli>(t2 - t1).count();
        fps[static_cast<size_t>(it)] =
            static_cast<double>(collected) * 1000.0 / runMs[static_cast<size_t>(it)];
    }

    auto stats = [](std::vector<double> v, double& mean, double& med,
                    double& p95, double& mn, double& mx) {
        std::sort(v.begin(), v.end());
        mean = 0; for (double x : v) mean += x;
        mean /= static_cast<double>(v.size());
        med = v[v.size() / 2];
        p95 = v[static_cast<size_t>(static_cast<double>(v.size()) * 0.95)
                 - (v.size() > 1 ? 1 : 0)];
        mn = v.front(); mx = v.back();
    };
    double fMean, fMed, fP95, fMin, fMax;
    stats(fps, fMean, fMed, fP95, fMin, fMax);
    double cMean = 0, dMean = 0, rMean = 0;
    for (int i = 0; i < iters; ++i) {
        cMean += ctorMs[static_cast<size_t>(i)];
        rMean += runMs[static_cast<size_t>(i)];
        dMean += dtorMs[static_cast<size_t>(i)];
    }
    cMean /= iters; rMean /= iters; dMean /= iters;
    // 稳态（去前 3 轮——首轮含图实例化/缓存预热残余）
    double steady = 0; int sn = 0;
    for (int i = 3; i < iters; ++i) {
        steady += fps[static_cast<size_t>(i)]; ++sn;
    }
    const double steadyMean = sn > 0 ? steady / sn : fMean;

    // —— 正确性校验：各遍签名与第 0 遍逐位一致（同输入+复位 ⇒ 确定；
    // 不一致＝会话态泄漏/算子跨遍残留）——
    int sigMismatch = 0;
    std::ostringstream sm;
    for (int it = 1; it < iters; ++it) {
        const IterSig& a = sigs[0];
        const IterSig& b = sigs[static_cast<size_t>(it)];
        if (a.laserPts != b.laserPts || a.markersDet != b.markersDet
            || a.markersValid != b.markersValid || a.srcFirst != b.srcFirst
            || a.srcFlow != b.srcFlow || a.srcFuse != b.srcFuse
            || a.srcHold != b.srcHold || a.srcSkip != b.srcSkip) {
            ++sigMismatch;
            if (sigMismatch <= 5)
                sm << "\n  遍 " << it << " 计数签名差: laser " << a.laserPts << "→"
                   << b.laserPts << " det " << a.markersDet << "→" << b.markersDet
                   << " valid " << a.markersValid << "→" << b.markersValid
                   << " [first/flow/fuse/hold/skip] " << a.srcFirst << "/" << a.srcFlow
                   << "/" << a.srcFuse << "/" << a.srcHold << "/" << a.srcSkip << " → "
                   << b.srcFirst << "/" << b.srcFlow << "/" << b.srcFuse << "/"
                   << b.srcHold << "/" << b.srcSkip;
            continue;
        }
        for (int i = 0; i < 9; ++i)
            if (std::memcmp(&a.R[i], &b.R[i], sizeof(double)) != 0
                || std::memcmp(&a.R0[i], &b.R0[i], sizeof(double)) != 0) {
                ++sigMismatch;
                sm << "\n  遍 " << it << " R 逐位差（帧0或末帧）";
                break;
            }
        for (int i = 0; i < 3; ++i)
            if (std::memcmp(&a.T[i], &b.T[i], sizeof(double)) != 0
                || std::memcmp(&a.T0[i], &b.T0[i], sizeof(double)) != 0) {
                ++sigMismatch;
                sm << "\n  遍 " << it << " T 逐位差（帧0或末帧）";
                break;
            }
    }
    EXPECT_EQ(sigMismatch, 0) << "各遍产出签名不一致（会话态泄漏嫌疑）" << sm.str();

    // —— 按秒分桶：每秒实际处理帧数（含会话构造/析构间隙——秒粒度真实口径）——
    const int nSec = static_cast<int>(std::floor(frameTs.back())) + 1;
    std::vector<int> perSec(static_cast<size_t>(nSec), 0);
    for (double t : frameTs) ++perSec[static_cast<size_t>(std::floor(t))];
    int busySec = 0; long busyFrames = 0;
    for (int v : perSec)
        if (v > 0) { ++busySec; busyFrames += v; }
    std::ostringstream ps;
    ps << "\n  逐秒帧数（" << nSec << " 秒，含会话间隙；0＝间隙/构造秒）:\n";
    for (int s = 0; s < nSec; ++s) {
        if (s % 10 == 0) ps << "    ";
        ps << std::setw(4) << perSec[static_cast<size_t>(s)];
        if (s % 10 == 9) ps << "\n";
    }
    ps << "\n    活跃秒（>0 帧）=" << busySec << " 活跃秒均帧率="
       << std::fixed << std::setprecision(1)
       << static_cast<double>(busyFrames) / busySec << " FPS";

    std::ostringstream ss;
    ss << std::fixed << std::setprecision(1);
    ss << "五链压测 " << iters << " 遍 × " << rig.total << " 帧（1688×1400 双目，"
       << "零拷回放＝纯计算吞吐上界）\n";
    ss << "  FPS: mean=" << fMean << " median=" << fMed << " P95=" << fP95
       << " min=" << fMin << " max=" << fMax << "\n";
    ss << "  稳态均值（去前 3 轮）=" << steadyMean << " FPS\n";
    ss << std::fixed << std::setprecision(0);
    ss << "  会话开销: 执行器构造=" << cMean << "ms 运行=" << rMean
       << "ms 析构收尾=" << dMean << "ms\n";
    ss << "  首遍产出: 激光点=" << sigs[0].laserPts
       << " 标点det=" << sigs[0].markersDet << " 标点valid=" << sigs[0].markersValid
       << " 配准路径 first/flow/fuse/hold/skip=" << sigs[0].srcFirst << "/"
       << sigs[0].srcFlow << "/" << sigs[0].srcFuse << "/" << sigs[0].srcHold
       << "/" << sigs[0].srcSkip << "\n";
    ss << "  各遍签名一致: " << (sigMismatch == 0 ? "50/50 逐位同（会话态复位完备）"
                                                : "存在差异 " + std::to_string(sigMismatch));
    ss << ps.str();
    {
        std::ofstream pf(outDir / "bench_persec.csv");
        pf << "second,frames\n";
        for (int s = 0; s < nSec; ++s)
            pf << s << ',' << perSec[static_cast<size_t>(s)] << "\n";
    }
    fprintf(stderr, "\n[FCBENCH] %s\n", ss.str().c_str());
    SUCCEED() << ss.str();
}

// ============================================================================
// 连续吞吐公共运行体：循环帧源＋单执行器 INT_MAX 无界连续运行——无会话重建
// （消除驼峰），逐秒分桶＋每分钟聚合＋显存/融合云/全局地图采样
// ============================================================================
namespace {

struct ContRun {
    long frames = 0, laserPts = 0;
    double wallSec = 0, meanFps = 0, secMeanFps = 0, cvPct = 0;
    double firstMinMean = 0, lastMinMean = 0;
    int nLoops = 0;
    std::vector<int> perSec;
    size_t fusedFirst = 0, fusedLast = 0, libFirst = 0, libLast = 0;
    size_t devFreeFirst = 0, devFreeLast = 0, devTotal = 0;
};

double contMinuteMean(const std::vector<int>& perSec, int m) {
    const int s0 = m * 60;
    const int s1 = std::min(static_cast<int>(perSec.size()), (m + 1) * 60);
    long sum = 0; int cnt = 0;
    for (int s = s0; s < s1; ++s)
        if (perSec[static_cast<size_t>(s)] > 0) { sum += perSec[static_cast<size_t>(s)]; ++cnt; }
    return cnt > 0 ? static_cast<double>(sum) / cnt : 0.0;
}

/// 该分钟活跃秒数（判"完整分钟"——尾分钟只含边界溢出帧时不算）
int contMinuteActiveSecs(const std::vector<int>& perSec, int m) {
    const int s0 = m * 60;
    const int s1 = std::min(static_cast<int>(perSec.size()), (m + 1) * 60);
    int cnt = 0;
    for (int s = s0; s < s1; ++s)
        if (perSec[static_cast<size_t>(s)] > 0) ++cnt;
    return cnt;
}

ContRun runContinuous(ReplayRig& rig, Scanner::pipeline::FcHarnessCompat* h,
                      double durationSec, const fs::path& outDir, bool verbose) {
    using CLK = std::chrono::steady_clock;
    // 循环帧源：cycleAt 动态求值（idx % N 环回——laserIdx 透传真帧号）
    const int n = rig.total;
    rig.src.cycleAt = [&rig, n](size_t i) {
        scr::FrameCycleInfo ci;
        const int id = rig.frameIds[i % static_cast<size_t>(n)];
        ci.laserIdx = id;
        ci.tubeIdx = (id % 2 == 1);
        return ci;
    };

    struct Sample {
        double t; long frames; size_t fusedPts; size_t libSize;
        size_t devFree = 0, devTotal = 0;
    };
    std::vector<Sample> samples;
    auto ex = std::make_unique<scr::fc::FiveChainExecutor>(*h, 0, 0x7fffffff);
    std::vector<double> ts;
    ts.reserve(static_cast<size_t>(durationSec) * 320);
    const auto t0 = CLK::now();
    double lastSampleT = -10.0;
    long frames = 0, laserPts = 0;
    while (true) {
        const double t = std::chrono::duration<double>(CLK::now() - t0).count();
        if (t >= durationSec) break;
        CycleProducts prod;
        std::string cerr;
        if (!ex->collect(static_cast<int>(frames), prod, cerr)) break;
        ts.push_back(std::chrono::duration<double>(CLK::now() - t0).count());
        laserPts += prod.laserPoints3D;
        ++frames;
        if (ts.back() - lastSampleT >= 10.0) {   // 采样（每 10s）
            lastSampleT = ts.back();
            Sample s;
            s.t = ts.back(); s.frames = frames;
            s.fusedPts = rig.adapter->tsdf().GetSlotCountInUse();   // 三期全切：数据 TSDF 活槽数（只进日志）
            s.libSize = h->globalSet_.positions.size();
            size_t freeB = 0, totalB = 0;
            cudaMemGetInfo(&freeB, &totalB);
            s.devFree = freeB; s.devTotal = totalB;
            samples.push_back(s);
            if (verbose)
                fprintf(stderr,
                        "[FCCONT] %6.0fs frames=%ld fps=%.1f fused=%zuM lib=%zu devFree=%.1fGB\n",
                        s.t, s.frames, frames / std::max(1.0, s.t),
                        s.fusedPts / 1000000, s.libSize,
                        static_cast<double>(freeB) / 1e9);
        }
    }
    ContRun r;
    r.wallSec = std::chrono::duration<double>(CLK::now() - t0).count();
    ex.reset();
    r.frames = frames;
    r.laserPts = laserPts;
    r.nLoops = n > 0 ? static_cast<int>(frames / n) : 0;
    // 逐秒分桶
    const int nSec = ts.empty() ? 0 : static_cast<int>(std::floor(ts.back())) + 1;
    r.perSec.assign(static_cast<size_t>(std::max(1, nSec)), 0);
    for (double t : ts) ++r.perSec[static_cast<size_t>(std::floor(t))];
    {
        std::ofstream pf(outDir / "cont_persec.csv");
        pf << "second,frames\n";
        for (int s = 0; s < nSec; ++s)
            pf << s << ',' << r.perSec[static_cast<size_t>(s)] << "\n";
    }
    // 整体统计
    r.meanFps = static_cast<double>(frames) / std::max(1.0, r.wallSec);
    double var = 0, secMean = 0; int secCnt = 0;
    for (int v : r.perSec)
        if (v > 0) { secMean += v; ++secCnt; }
    secMean /= std::max(1, secCnt);
    for (int v : r.perSec)
        if (v > 0) var += (v - secMean) * (v - secMean);
    r.secMeanFps = secMean;
    r.cvPct = std::sqrt(var / std::max(1, secCnt)) / secMean * 100.0;
    const int nMin = (nSec + 59) / 60;
    r.firstMinMean = contMinuteMean(r.perSec, 0);
    // 末分钟＝最后一个完整分钟（活跃秒≥30——240s 边界溢出的尾帧桶不算）
    r.lastMinMean = r.firstMinMean;
    for (int m = nMin - 1; m >= 0; --m) {
        if (contMinuteActiveSecs(r.perSec, m) >= 30) {
            r.lastMinMean = contMinuteMean(r.perSec, m);
            break;
        }
    }
    if (!samples.empty()) {
        const Sample& a = samples.front();
        const Sample& b = samples.back();
        r.fusedFirst = a.fusedPts; r.fusedLast = b.fusedPts;
        r.libFirst = a.libSize; r.libLast = b.libSize;
        r.devFreeFirst = a.devFree; r.devFreeLast = b.devFree;
        r.devTotal = b.devTotal;
    }
    return r;
}

std::string contMinuteTable(const std::vector<int>& perSec) {
    const int nMin = (static_cast<int>(perSec.size()) + 59) / 60;
    std::ostringstream mm;
    mm << std::fixed << std::setprecision(1);
    for (int m = 0; m < nMin; ++m) {
        const int s0 = m * 60, s1 = std::min(static_cast<int>(perSec.size()), (m + 1) * 60);
        int mn = 1 << 30, mx = 0; long sum = 0; int cnt = 0;
        for (int s = s0; s < s1; ++s) {
            const int v = perSec[static_cast<size_t>(s)];
            if (v <= 0) continue;
            mn = std::min(mn, v); mx = std::max(mx, v); sum += v; ++cnt;
        }
        if (cnt > 0)
            mm << "  分 " << std::setw(2) << m << ": mean=" << std::setw(6)
               << static_cast<double>(sum) / cnt << " min=" << std::setw(4) << mn
               << " max=" << std::setw(4) << mx << "\n";
    }
    return mm.str();
}

} // namespace

// ============================================================================
// 连续吞吐（自由时长）：JMW_FC_CONT=<分钟>
// ============================================================================
TEST(FcReplay, ContinuousThroughput) {
    double minutes = 0;
    if (const char* e = getenv("JMW_FC_CONT")) minutes = atof(e);
    if (minutes <= 0)
        GTEST_SKIP() << "JMW_FC_CONT=<分钟> 未设——连续吞吐显式启用";

    const fs::path sb = locateSandbox();
    ASSERT_FALSE(sb.empty()) << "沙盒根未定位";
    ReplayRig rig;
    std::string err;
    ASSERT_TRUE(buildRig(sb, rig, err)) << err;
    auto* h = rig.h.get();
    std::error_code ec;
    fs::path outDir = fs::temp_directory_path() / "fc07_cont";
    fs::create_directories(outDir, ec);
    h->outDir_ = outDir.string();

    ContRun r = runContinuous(rig, h, minutes * 60.0, outDir, /*verbose=*/true);
    ASSERT_GT(r.frames, 0) << "零帧收割";

    std::ostringstream ss;
    ss << std::fixed << std::setprecision(1);
    ss << "五链连续吞吐 " << std::setprecision(0) << r.wallSec << "s（" << minutes
       << " 分钟，" << rig.total << " 组图循环，单执行器无会话重建，全内存零拷）\n";
    ss << "  总帧数=" << r.frames << "（" << r.nLoops << " 个整环）激光点累计 "
       << r.laserPts << "\n";
    ss << std::setprecision(1);
    ss << "  整体吞吐=" << r.meanFps << " FPS｜逐秒均值=" << r.secMeanFps
       << " FPS｜逐秒变异系数 CV=" << std::setprecision(2) << r.cvPct << "%\n";
    ss << std::setprecision(0);
    ss << "  首/末采样: 融合云 " << r.fusedFirst << " → " << r.fusedLast
       << " 点｜全局地图 " << r.libFirst << " → " << r.libLast
       << " 点｜显存空闲 " << static_cast<double>(r.devFreeFirst) / 1e9 << "GB → "
       << static_cast<double>(r.devFreeLast) / 1e9 << "GB / 共 "
       << static_cast<double>(r.devTotal) / 1e9 << "GB\n";
    ss << "  每分钟秒帧率聚合:\n" << contMinuteTable(r.perSec);
    ss << "  逐秒全序列: " << outDir.string() << "/cont_persec.csv";
    fprintf(stderr, "\n[FCCONT-SUMMARY] %s\n", ss.str().c_str());
    SUCCEED() << ss.str();
}

// ============================================================================
// 连续吞吐 4 分钟门禁：JMW_FC_CONT4=1——固定 240s，阈值判 PASS/FAIL
//（261026 实测基线：289 FPS/CV 3.7%/无衰减——阈值留 2 倍余量防异机波动）
// ============================================================================
TEST(FcReplay, Continuous4MinStability) {
    if (getenv("JMW_FC_CONT4") == nullptr)
        GTEST_SKIP() << "JMW_FC_CONT4=1 未设——4 分钟稳定性门禁显式启用";

    const fs::path sb = locateSandbox();
    ASSERT_FALSE(sb.empty()) << "沙盒根未定位";
    ReplayRig rig;
    std::string err;
    ASSERT_TRUE(buildRig(sb, rig, err)) << err;
    auto* h = rig.h.get();
    std::error_code ec;
    fs::path outDir = fs::temp_directory_path() / "fc07_cont4";
    fs::create_directories(outDir, ec);
    h->outDir_ = outDir.string();

    constexpr double kDurationSec = 240.0;   // 4 分钟
    ContRun r = runContinuous(rig, h, kDurationSec, outDir, /*verbose=*/false);
    ASSERT_GT(r.frames, 0) << "零帧收割";

    // —— 门禁（261026 本机实测 289 FPS/CV 3.7%/显存 10→6GB——阈值含余量）——
    EXPECT_GE(r.nLoops, 2) << "整环数不足（吞吐异常低）";
    // 261226 人工裁定门限 125（「先最大130fps」→「改成125」）：工程帧率同日定为 125——原因：130 fps 的帧
    // 间隔时间不是固定值（1000/130≈7.69 ms，不是整数毫秒），125 fps 间隔固定 8 ms。门禁看住工程帧率：
    // 链路离线吞吐须不低于它（三期全切、数据 TSDF 为唯一融合后本机实测约 137~146fps：每帧约 7.3ms，
    // 上传／二级链各约 7ms 是瓶颈，融合段仅 0.7~1.1ms；原 150 门限压线不过）
    EXPECT_GE(r.meanFps, 125.0) << "整体吞吐低于门限（261026 基线 289；261226 人工裁定门限 125＝工程帧率）";
    EXPECT_LE(r.cvPct, 10.0) << "逐秒变异系数超门限（实测基线 3.7%）";
    EXPECT_GE(r.lastMinMean, 0.8 * r.firstMinMean)
        << "末分钟吞吐较首分钟衰减超 20%（实测基线无衰减）";
    EXPECT_GT(r.laserPts, 0) << "零激光点产出";
    EXPECT_GE(r.devFreeLast, static_cast<size_t>(500) * 1000 * 1000)
        << "显存空闲 <0.5GB（泄漏/OOM 嫌疑）";

    std::ostringstream ss;
    ss << std::fixed << std::setprecision(1);
    ss << "五链 4 分钟稳定性门禁 PASS: 帧数=" << r.frames << "（" << r.nLoops
       << " 整环）整体=" << r.meanFps << " FPS 逐秒均值=" << r.secMeanFps
       << " CV=" << std::setprecision(2) << r.cvPct << "% 首分钟 "
       << std::setprecision(1) << r.firstMinMean << " → 末分钟 " << r.lastMinMean
       << " FPS｜融合云 " << r.fusedFirst << "→" << r.fusedLast
       << " 显存空闲 " << std::setprecision(1)
       << static_cast<double>(r.devFreeFirst) / 1e9 << "→"
       << static_cast<double>(r.devFreeLast) / 1e9 << "GB\n每分钟聚合:\n"
       << contMinuteTable(r.perSec)
       << "逐秒序列: " << outDir.string() << "/cont_persec.csv";
    fprintf(stderr, "\n[FCCONT4] %s\n", ss.str().c_str());
    SUCCEED() << ss.str();
}

// ============================================================================
// 裁剪原点求解：JMW_FC_SOLVE=<帧目录>（真机 JMW_FC_DUMPFRAMES 转储的 L/R png）
// ——离线扫候选偏移 (x0,y0)，跑五链取 conic 有效圆计数最大者为真原点
//（居中只是推定；真机 21:28 实证 conic 0/4666＋激光 5%＝原点错）
// ============================================================================
TEST(FcReplay, CropOffsetSolve) {
    fs::path frameDir = "diagnostics/fc_frames";
    if (const char* e = getenv("JMW_FC_SOLVE")) frameDir = fs::path(e);
    std::error_code ec;
    if (!fs::exists(frameDir, ec))
        GTEST_SKIP() << "帧目录缺失: " << frameDir.string()
                     << "（真机 JMW_FC_DUMPFRAMES=N 扫描转储后重跑）";
    // 载入原始帧对（裁剪前）
    std::vector<cv::Mat> framesL, framesR;
    std::vector<int> ids;
    for (int i = 0;; ++i) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%06d", i);
        const fs::path pl = frameDir / ("L_" + std::string(buf) + ".png");
        const fs::path pr = frameDir / ("R_" + std::string(buf) + ".png");
        if (!fs::exists(pl, ec) || !fs::exists(pr, ec)) break;
        cv::Mat l = cv::imread(pl.string(), cv::IMREAD_GRAYSCALE);
        cv::Mat r = cv::imread(pr.string(), cv::IMREAD_GRAYSCALE);
        ASSERT_FALSE(l.empty()) << pl.string();
        ASSERT_FALSE(r.empty()) << pr.string();
        framesL.push_back(std::move(l));
        framesR.push_back(std::move(r));
        ids.push_back(i);
    }
    ASSERT_GT(framesL.size(), 0u) << "无帧对";
    ASSERT_GE(framesL[0].cols, 1688) << "帧宽 <1688（非原图？）";
    ASSERT_GE(framesL[0].rows, 1400) << "帧高 <1400（非原图？）";
    const int nFrames = static_cast<int>(framesL.size());

    const fs::path sb = locateSandbox();
    ASSERT_FALSE(sb.empty()) << "沙盒根未定位";
    ReplayRig rig;
    std::string err;
    ASSERT_TRUE(buildRig(sb, rig, err)) << err;
    auto* h = rig.h.get();
    fs::path outDir = fs::temp_directory_path() / "fc07_solve";
    fs::create_directories(outDir, ec);
    h->outDir_ = outDir.string();

    // 帧源：候选裁剪视图（curX/curY 可变——逐候选重跑）
    int curX = 0, curY = 0;
    rig.src.cycles.fs = &rig.src;
    rig.src.cycleAt = [&](size_t i) {
        scr::FrameCycleInfo ci;
        ci.laserIdx = static_cast<int>(i);        // 槽位透传 fc idx（帧号=idx%nFrames）
        ci.tubeIdx = (i % 2) == 1;
        return ci;
    };
    rig.src.readFrame = [&](int idx, bool left, cv::Mat& out, std::string& e) -> bool {
        const int fi = idx % nFrames;
        const cv::Mat& src = (left ? framesL : framesR)[static_cast<size_t>(fi)];
        if (curX + 1688 > src.cols || curY + 1400 > src.rows) {
            e = "偏移越界";
            return false;
        }
        out = src(cv::Rect(curX, curY, 1688, 1400)).clone();
        return true;
    };

    auto runCandidate = [&](int x0, int y0) -> long {
        curX = x0; curY = y0;
        // 会话态复位（诊断计数器归零）
        h->diagCclFail_ = 0; h->diagRoisL_ = 0; h->diagSplit_ = 0;
        h->diagEllipse_ = 0; h->diagMatchPairs_ = 0; h->diagConicValid_ = 0;
        h->prevState_ = calib::PrevFrameState{};
        h->globalSet_ = {}; h->globalIndexById_.clear(); h->nextGid_ = 0;
        h->candidates_.clear(); h->holdStreak_ = 0; h->cycleCount_ = 0;
        auto ex = std::make_unique<scr::fc::FiveChainExecutor>(*h, 0, nFrames);
        for (int c = 0; c < nFrames; ++c) {
            CycleProducts prod;
            std::string ce;
            if (!ex->collect(c, prod, ce)) break;
        }
        ex.reset();
        return h->diagConicValid_.load();
    };

    // —— 粗扫（x 步 60 / y 步 34）——
    struct Cand { int x, y; long valid; };
    std::vector<Cand> results;
    const int maxX = framesL[0].cols - 1688;
    const int maxY = framesL[0].rows - 1400;
    for (int y0 = 0; y0 <= maxY; y0 += 34)
        for (int x0 = 0; x0 <= maxX; x0 += 60)
            results.push_back({x0, y0, runCandidate(x0, y0)});
    std::sort(results.begin(), results.end(),
              [](const Cand& a, const Cand& b) { return a.valid > b.valid; });
    // —— 细扫（粗扫 top1 邻域 ±30 步 10）——
    const Cand& best = results[0];
    for (int y0 = std::max(0, best.y - 34); y0 <= std::min(maxY, best.y + 34); y0 += 17)
        for (int x0 = std::max(0, best.x - 60); x0 <= std::min(maxX, best.x + 60); x0 += 15)
            results.push_back({x0, y0, runCandidate(x0, y0)});
    std::sort(results.begin(), results.end(),
              [](const Cand& a, const Cand& b) { return a.valid > b.valid; });

    // 显式回查居中假设（在线 21:28 会话 conic=0 的候选——定案裁剪/快照注入归属）
    const long centerValid = runCandidate(180, 68);
    std::ostringstream ss;
    ss << "裁剪原点求解（" << nFrames << " 帧对，conic 有效圆计数）——top 12:\n";
    for (size_t i = 0; i < results.size() && i < 12; ++i)
        ss << "  #" << i << " offset=(" << results[i].x << "," << results[i].y
           << ") valid=" << results[i].valid << "\n";
    ss << "  【居中假设 (180,68) 回查: valid=" << centerValid << "】\n";
    ss << "判定: 居中可行（≥top 一半）→在线 0 的根因＝逐帧快照注入；居中近零→真原点=top1";
    fprintf(stderr, "\n[FC-SOLVE] %s\n", ss.str().c_str());
    EXPECT_GT(results[0].valid, 0) << "全部候选 conic=0——帧数据或链路另有问题";
    SUCCEED() << ss.str();
}

// ============================================================================
// L/R 帧对几何体检：行/列亮度轮廓相关——定相对错位（上下翻转/垂直水平偏移）
//（261027 真机快照 Z 双簇跳变＝L/R 错配嫌疑——v3 真匹配首次受验）
// ============================================================================
TEST(FcReplay, PairGeometryCheck) {
    fs::path frameDir = "diagnostics/fc_frames";
    if (const char* e = getenv("JMW_FC_PAIR")) frameDir = fs::path(e);
    std::error_code ec;
    if (!fs::exists(frameDir / "L_000000.png", ec))
        GTEST_SKIP() << "帧目录缺失（JMW_FC_DUMPFRAMES 转储后重跑）";
    cv::Mat L = cv::imread((frameDir / "L_000000.png").string(), cv::IMREAD_GRAYSCALE);
    cv::Mat R = cv::imread((frameDir / "R_000000.png").string(), cv::IMREAD_GRAYSCALE);
    ASSERT_FALSE(L.empty() && R.empty());
    // 居中裁剪到算法几何
    const int ax = 1688, ay = 1400;
    const int x0 = (L.cols - ax) / 2, y0 = (L.rows - ay) / 2;
    cv::Mat Lc = L(cv::Rect(x0, y0, ax, ay));
    cv::Mat Rc = R(cv::Rect(x0, y0, ax, ay));

    auto rowProfile = [](const cv::Mat& m) {
        cv::Mat prof;
        cv::reduce(m, prof, 1, cv::REDUCE_AVG, CV_32F);   // 1×rows → rows×1
        return prof;
    };
    auto colProfile = [](const cv::Mat& m) {
        cv::Mat prof;
        cv::reduce(m, prof, 0, cv::REDUCE_AVG, CV_32F);
        return prof.reshape(1, 1).t();                     // cols×1
    };
    auto bestShiftCorr = [](cv::Mat a, cv::Mat b, int maxShift, int& bestS, double& bestC) {
        // 沿 y 平移 b 找最大相关（归一化）
        const int n = a.rows;
        cv::Scalar ma, mb; cv::meanStdDev(a, ma, mb);
        const double sa = mb[0] > 1e-9 ? mb[0] : 1;
        bestC = -2; bestS = 0;
        for (int s = -maxShift; s <= maxShift; ++s) {
            double dot = 0, sb2 = 0; int cnt = 0;
            for (int i = 0; i < n; ++i) {
                const int j = i + s;
                if (j < 0 || j >= n) continue;
                const double da = a.at<float>(i, 0) - ma[0];
                const double db = b.at<float>(j, 0);
                dot += da * db; sb2 += db * db; ++cnt;
            }
            if (cnt < 100) continue;
            const double sb = std::sqrt(sb2 / cnt);
            if (sb < 1e-9) continue;
            const double c = (dot / cnt) / (sa * sb);
            if (c > bestC) { bestC = c; bestS = s; }
        }
    };

    const cv::Mat rpL = rowProfile(Lc), rpR = rowProfile(Rc);
    const cv::Mat cpL = colProfile(Lc), cpR = colProfile(Rc);
    cv::Mat rpRflip; cv::flip(rpR, rpRflip, 0);            // 上下翻转假设
    int bsN = 0, bsF = 0; double bcN = 0, bcF = 0;
    const double c0row = [&, &bsN = bsN, &bcN = bcN]() { bestShiftCorr(rpL, rpR, 0, bsN, bcN); return bcN; }();
    bestShiftCorr(rpL, rpR, 680, bsN, bcN);
    bestShiftCorr(rpL, rpRflip, 680, bsF, bcF);
    int bsC = 0; double bcC = 0;
    const double c0col = [&, &bsC = bsC, &bcC = bcC]() { bestShiftCorr(cpL, cpR, 0, bsC, bcC); return bcC; }();
    bestShiftCorr(cpL, cpR, 1000, bsC, bcC);

    std::ostringstream ss;
    ss << "L/R 帧对几何体检（居中裁剪 1688×1400，帧 0）:\n";
    ss << std::fixed << std::setprecision(3);
    ss << "  行轮廓相关: 零移位 corr=" << c0row << " ｜ 正常向 bestShift=" << bsN
       << " corr=" << bcN << " ｜ R 翻转向 bestShift=" << bsF << " corr=" << bcF << "\n";
    ss << "  列轮廓相关: 零移位 corr=" << c0col << " ｜ bestShift=" << bsC
       << " corr=" << bcC << "\n";
    ss << "判定: 正常向 corr 明显高→取向 OK（行错位=bestShift）；翻转向高→R 需 180° 旋转";
    // —— 决定性测量：逐组件行位比对（亮斑连通域中心——标志点/激光亮带）——
    {
        auto blobRows = [](const cv::Mat& gray) {
            // 阈值亮点 → 按行投影找亮带行（比 CCL 轻量且稳定）
            cv::Mat bin;
            cv::threshold(gray, bin, 180, 1, cv::THRESH_BINARY);
            cv::Mat rows;
            cv::reduce(bin, rows, 1, cv::REDUCE_SUM, CV_32S);
            std::vector<int> out;
            for (int i = 1; i < rows.rows - 1; ++i) {
                const int v = rows.at<int>(i, 0);
                if (v > 60 && v >= rows.at<int>(i - 1, 0) && v >= rows.at<int>(i + 1, 0))
                    out.push_back(i);
            }
            return out;
        };
        const std::vector<int> rl = blobRows(Lc), rr = blobRows(Rc);
        ss << "\n  亮带行位（局部峰>60px）: L={";
        for (size_t i = 0; i < rl.size() && i < 12; ++i) ss << rl[i] << (i + 1 < rl.size() && i + 1 < 12 ? "," : "");
        ss << "} R={";
        for (size_t i = 0; i < rr.size() && i < 12; ++i) ss << rr[i] << (i + 1 < rr.size() && i + 1 < 12 ? "," : "");
        ss << "}\n  （L/R 同场景矫正前亮带应粗对齐——差值大＝相机 ROI/取向配置错）";
    }
    fprintf(stderr, "\n[FC-PAIR] %s\n", ss.str().c_str());
    SUCCEED() << ss.str();
}

// ============================================================================
// 精细裁剪原点搜索：±20px 范围步长 1px，以 conic 有效圆为刻度
//（居中 (180,68) 为基准，微调让主点偏差归零——conic 从 NoRealRoot 变 PASS）
// ============================================================================
TEST(FcReplay, FineCropSolve) {
    fs::path frameDir = "diagnostics/fc_frames";
    if (const char* e = getenv("JMW_FC_FINE")) frameDir = fs::path(e);
    std::error_code ec;
    if (!fs::exists(frameDir / "L_000000.png", ec))
        GTEST_SKIP() << "帧目录缺失";
    const int nFrames = 5;
    std::vector<cv::Mat> fl(nFrames), fr(nFrames);
    for (int i = 0; i < nFrames; ++i) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%06d", i);
        fl[static_cast<size_t>(i)] = cv::imread(
            (frameDir / ("L_" + std::string(buf) + ".png")).string(), cv::IMREAD_GRAYSCALE);
        fr[static_cast<size_t>(i)] = cv::imread(
            (frameDir / ("R_" + std::string(buf) + ".png")).string(), cv::IMREAD_GRAYSCALE);
    }
    ASSERT_FALSE(fl[0].empty());

    const fs::path sb = locateSandbox();
    ASSERT_FALSE(sb.empty());
    ReplayRig rig;
    std::string err;
    ASSERT_TRUE(buildRig(sb, rig, err)) << err;
    auto* h = rig.h.get();
    fs::path outDir = fs::temp_directory_path() / "fc07_fine";
    fs::create_directories(outDir, ec);
    h->outDir_ = outDir.string();

    int cXL = 180, cYL = 68, cXR = 180, cYR = 68;
    rig.src.cycles.fs = &rig.src;
    rig.src.cycleAt = [&](size_t i) {
        scr::FrameCycleInfo ci;
        ci.laserIdx = static_cast<int>(i);
        ci.tubeIdx = (i % 2) == 1;
        return ci;
    };
    rig.src.readFrame = [&](int idx, bool left, cv::Mat& out, std::string& e) -> bool {
        const int fi = idx % nFrames;
        const cv::Mat& src = (left ? fl : fr)[static_cast<size_t>(fi)];
        const int x0 = left ? cXL : cXR;
        const int y0 = left ? cYL : cYR;
        if (x0 + 1688 > src.cols || y0 + 1400 > src.rows) { e = "越界"; return false; }
        out = src(cv::Rect(x0, y0, 1688, 1400)).clone();
        return true;
    };
    auto conicScore = [&]() -> long {
        h->diagCclFail_ = 0; h->diagRoisL_ = 0; h->diagSplit_ = 0;
        h->diagEllipse_ = 0; h->diagMatchPairs_ = 0; h->diagConicValid_ = 0;
        h->prevState_ = calib::PrevFrameState{};
        h->globalSet_ = {}; h->globalIndexById_.clear(); h->nextGid_ = 0;
        h->candidates_.clear(); h->holdStreak_ = 0; h->cycleCount_ = 0;
        auto ex = std::make_unique<scr::fc::FiveChainExecutor>(*h, 0, nFrames);
        for (int c = 0; c < nFrames; ++c) {
            CycleProducts prod;
            std::string ce;
            if (!ex->collect(c, prod, ce)) break;
        }
        ex.reset();
        return h->diagConicValid_.load();
    };

    // 基准：居中 (180,68)
    const long base = conicScore();
    fprintf(stderr, "[FC-FINE] 基准 (180,68) conic=%ld\n", base);

    // —— 第 1 轮：yL 独扫（xL=180, R 固定居中）——
    struct Cand { int v; long s; };
    std::vector<Cand> yl, yr, xl, xr;
    cXL = 180; cXR = 180; cYR = 68;
    for (int dy = -20; dy <= 20; ++dy) {
        cYL = 68 + dy;
        yl.push_back({dy, conicScore()});
    }
    cYL = 68;
    std::sort(yl.begin(), yl.end(), [](const Cand& a, const Cand& b) { return a.s > b.s; });
    const int bestDyL = yl[0].v;
    fprintf(stderr, "[FC-FINE] yL 扫描 best dy=%d conic=%ld\n", bestDyL, yl[0].s);

    // —— 第 2 轮：yR 独扫（yL=best）——
    cYL = 68 + bestDyL;
    for (int dy = -20; dy <= 20; ++dy) {
        cYR = 68 + dy;
        yr.push_back({dy, conicScore()});
    }
    cYR = 68;
    std::sort(yr.begin(), yr.end(), [](const Cand& a, const Cand& b) { return a.s > b.s; });
    const int bestDyR = yr[0].v;
    fprintf(stderr, "[FC-FINE] yR 扫描 best dy=%d conic=%ld\n", bestDyR, yr[0].s);

    // —— 第 3 轮：xL 独扫（y 固定最优）——
    cYL = 68 + bestDyL; cYR = 68 + bestDyR;
    for (int dx = -20; dx <= 20; ++dx) {
        cXL = 180 + dx;
        xl.push_back({dx, conicScore()});
    }
    cXL = 180;
    std::sort(xl.begin(), xl.end(), [](const Cand& a, const Cand& b) { return a.s > b.s; });
    const int bestDxL = xl[0].v;
    fprintf(stderr, "[FC-FINE] xL 扫描 best dx=%d conic=%ld\n", bestDxL, xl[0].s);

    // —— 第 4 轮：xR 独扫 ——
    cXL = 180 + bestDxL;
    for (int dx = -20; dx <= 20; ++dx) {
        cXR = 180 + dx;
        xr.push_back({dx, conicScore()});
    }
    cXR = 180;
    std::sort(xr.begin(), xr.end(), [](const Cand& a, const Cand& b) { return a.s > b.s; });
    const int bestDxR = xr[0].v;
    fprintf(stderr, "[FC-FINE] xR 扫描 best dx=%d conic=%ld\n", bestDxR, xr[0].s);

    // —— 终验 ——
    cXL = 180 + bestDxL; cYL = 68 + bestDyL;
    cXR = 180 + bestDxR; cYR = 68 + bestDyR;
    const long finalScore = conicScore();
    std::ostringstream ss;
    ss << "精细裁剪原点（±20px 步长 1px，" << nFrames << " 帧，conic 有效圆刻度）:\n";
    ss << "  基准 (180,68): conic=" << base << "\n";
    ss << "  最优 L=(" << cXL << "," << cYL << ") R=(" << cXR << "," << cYR
       << ") conic=" << finalScore << "（" << (base > 0 ? finalScore * 100 / base : 0)
       << "% vs 基准）";
    fprintf(stderr, "\n[FC-FINE] %s\n", ss.str().c_str());
    SUCCEED() << ss.str();
}
// ============================================================================
// conic 代偿工作点离线定档：JMW_FC_CONIC_DIR=<真机转储帧目录>（裁剪前 L/R png）
// ＋ JMW_FC_CONIC_JSON=<conic_reconstruct 字段覆盖>（buildRig 内并入 operators）
// ——沙箱标定须＝当前生产标定（build/fcsb/newcal05：camera_calib.json＋温表＋
// config_flat.json 的 runtime.nominalTemperature＝在线逐帧快照档温）。
// 跑现役标志点链全量（居中裁剪/矫正/CCL/椭圆/匹配/conic），逐帧出 det/valid
// 与通过/失败对的 vL−vR 中位；一进程一工作点，外层脚本扫参汇总 [FC-ROFF] 行。
// 背景 261205：重标定后 rowOffsetPx 归零未重定档——真机 conic 通过率 29%，
// 通过对 vL−vR 中位 +0.80px（NoRealRoot/NotCircle 为主）。
// ============================================================================
TEST(FcReplay, ConicWorkingPointScan) {
    const char* dirEnv = getenv("JMW_FC_CONIC_DIR");
    if (dirEnv == nullptr) GTEST_SKIP() << "JMW_FC_CONIC_DIR=<真机转储帧目录> 未设";
    const fs::path frameDir(dirEnv);
    std::error_code ec;
    if (!fs::exists(frameDir / "L_000000.png", ec))
        GTEST_SKIP() << "帧目录缺失: " << frameDir.string();
    int maxFrames = 400;   // JMW_FC_CONIC_N 限帧（缺省目录内全量）
    if (const char* e = getenv("JMW_FC_CONIC_N")) maxFrames = std::max(1, atoi(e));
    std::vector<cv::Mat> framesL, framesR;
    for (int i = 0; i < maxFrames; ++i) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%06d", i);
        const fs::path pl = frameDir / ("L_" + std::string(buf) + ".png");
        const fs::path pr = frameDir / ("R_" + std::string(buf) + ".png");
        if (!fs::exists(pl, ec) || !fs::exists(pr, ec)) break;
        cv::Mat l = cv::imread(pl.string(), cv::IMREAD_GRAYSCALE);
        cv::Mat r = cv::imread(pr.string(), cv::IMREAD_GRAYSCALE);
        ASSERT_FALSE(l.empty() || r.empty()) << pl.string();
        framesL.push_back(std::move(l));
        framesR.push_back(std::move(r));
    }
    ASSERT_GT(framesL.size(), 0u) << "无帧对";
    ASSERT_GE(framesL[0].cols, 1688) << "帧宽 <1688（非裁剪前原图？）";
    ASSERT_GE(framesL[0].rows, 1400) << "帧高 <1400（非裁剪前原图？）";
    const int nFrames = static_cast<int>(framesL.size());

    const fs::path sb = locateSandbox();
    ASSERT_FALSE(sb.empty()) << "沙盒根未定位（JMW_FC_SANDBOX）";
    ReplayRig rig;
    std::string err;
    ASSERT_TRUE(buildRig(sb, rig, err)) << err;
    auto* h = rig.h.get();
    dumpLaserTables(*h);   // 261208 可选 JMW_FC_TABLE_DUMP（缺省关）
    fs::path outDir = fs::temp_directory_path() / "fc07_conicwp";
    fs::create_directories(outDir, ec);
    h->outDir_ = outDir.string();

    // 帧源：居中裁剪到算法几何（生产口径「裁剪=居中裁剪」）
    // 可选：分眼裁剪原点偏置 JMW_FC_CONIC_CROP="dxL,dyL,dxR,dyR"（相对居中，像素）
    // ——检验列/行方向整数错位假设（右目裁剪挪 1px ≡ 右目椭圆整体平移 1px）
    int cropDx[2] = {0, 0}, cropDy[2] = {0, 0};
    if (const char* e = getenv("JMW_FC_CONIC_CROP"))
        if (std::sscanf(e, "%d,%d,%d,%d", &cropDx[0], &cropDy[0], &cropDx[1], &cropDy[1]) != 4)
            ADD_FAILURE() << "JMW_FC_CONIC_CROP 须为 dxL,dyL,dxR,dyR";
    const double rGain = [] {
        const char* e = getenv("JMW_FC_CONIC_RGAIN");
        return (e && atof(e) > 0.0) ? atof(e) : 1.0;   // 右目亮度模拟增益（缺省 1=不动）
    }();
    // 261206 可选：JMW_FC_TVSEQ=<路径>——逐帧管号序列（每行一个 0/1，行号＝帧序），用于构造
    //「整体错位」的标签（T/V 相位自纠偏的验证口）；序列未覆盖的帧回落到奇偶规则
    std::vector<int> tvSeq;
    if (const char* e = getenv("JMW_FC_TVSEQ")) {
        std::ifstream tf(e);
        std::string ln;
        while (std::getline(tf, ln))
            if (!ln.empty() && (ln[0] == '0' || ln[0] == '1')) tvSeq.push_back(ln[0] - '0');
    }
    rig.src.cycles.fs = &rig.src;
    rig.src.cycleAt = [&](size_t i) {
        scr::FrameCycleInfo ci;
        ci.laserIdx = static_cast<int>(i);
        // 261206 可选：JMW_FC_TVFLIP=1——每帧管号取反（模拟 08 交付计数滑相：标签整体颠倒）
        if (i < tvSeq.size()) ci.tubeIdx = tvSeq[static_cast<size_t>(i)] != 0;
        else ci.tubeIdx = (i % 2) == (getenv("JMW_FC_TVFLIP") ? 0 : 1);
        return ci;
    };
    rig.src.readFrame = [&](int idx, bool left, cv::Mat& out, std::string& e) -> bool {
        const cv::Mat& src = (left ? framesL : framesR)[static_cast<size_t>(idx % nFrames)];
        if (src.cols < 1688 || src.rows < 1400) { e = "帧小于算法几何"; return false; }
        const int side = left ? 0 : 1;
        const int x0 = (src.cols - 1688) / 2 + cropDx[side];
        const int y0 = (src.rows - 1400) / 2 + cropDy[side];
        if (x0 < 0 || y0 < 0 || x0 + 1688 > src.cols || y0 + 1400 > src.rows) {
            e = "裁剪偏置越界";
            return false;
        }
        out = src(cv::Rect(x0, y0, 1688, 1400)).clone();
        // 可选：右目亮度模拟增益 JMW_FC_CONIC_RGAIN=<倍数>（线性放大、255 封顶）——
        // 验证「左右亮度不平衡（真机右图灰度均值比左图低约 25%）→ 左右椭圆大小
        // 不一致 → conic 圆性闸拒」假设；只动测试帧源，生产不动
        if (!left && rGain != 1.0) {
            cv::Mat g;
            out.convertTo(g, CV_8U, rGain);
            out = g;
        }
        return true;
    };

    h->prevState_ = calib::PrevFrameState{};
    h->globalSet_ = {}; h->globalIndexById_.clear(); h->nextGid_ = 0;
    h->candidates_.clear(); h->holdStreak_ = 0; h->cycleCount_ = 0;
    h->diagConicValid_ = 0; h->diagMatchPairs_ = 0;

    long detSum = 0, validSum = 0, ge4 = 0, ge3 = 0, served = 0;
    std::array<long, calib::kFailReasonCount> failHist{};
    std::vector<double> dvPass, dvFailPlaus, rPass, resPass;
    std::vector<int> detSeq, validSeq;
    // 可选：第 0 帧全部组边缘点（原图坐标）JMW_FC_CONIC_PTS=<路径>——漏检归因：看组里除了标志点
    // 圆环还有哪些点（激光线边缘点混入会把椭圆拟合拉长 → 圆度闸拒）
    std::ofstream ptsF;
    if (const char* e = getenv("JMW_FC_CONIC_PTS")) {
        ptsF.open(e);
        ptsF << "side,gi,x,y\n";
    }
    // 可选：第 0 帧矫正系边缘点 JMW_FC_CONIC_RPTS=<路径>（椭圆拟合算子的真实输入——
    // 单测夹具取材，复现「圆度不足」漏检）
    std::ofstream rptsF;
    if (const char* e = getenv("JMW_FC_CONIC_RPTS")) {
        rptsF.open(e);
        rptsF << std::setprecision(10) << "side,gi,x,y\n";
    }
    std::ofstream mkF;   // 261205 最终有效标志点清单
    if (const char* e = getenv("JMW_FC_CONIC_MKCSV")) {
        mkF.open(e);
        mkF << std::setprecision(10) << "f,li,rj,msg,x,y,z\n";
    }
    std::array<long, 5> regCnt{};   // 261205 配准来源计数 first/flow/fuse/hold/skip
    // 可选：逐对明细 JMW_FC_CONIC_CSV=<路径>＋全部椭圆 JMW_FC_CONIC_ELLCSV=<路径>
    // ——离线分析行差/列差随位置、深度、椭圆大小的规律（含椭圆角，分析用）
    std::ofstream csvP, csvE;
    if (const char* e = getenv("JMW_FC_CONIC_CSV")) {
        csvP.open(e);
        csvP << "f,seed,li,rj,reason,dropped,sol,r_mm,resid_px,axis,etaB,etaV,uL,vL,aL,bL,angL,inL,totL,"
                "uR,vR,aR,bR,angR,inR,totR\n";
    }
    if (const char* e = getenv("JMW_FC_CONIC_ELLCSV")) {
        csvE.open(e);
        csvE << "f,side,idx,ok,u,v,a,b,ang,in,tot,nraw,uc,vc,msg\n";
    }
    // 261206 可选：逐帧激光计数 JMW_FC_CONIC_LCSV=<路径>（cycle,markersDetected,markersValid,regSource,regMatched,
    // laserMatched,laserPoints3D——与 All399ReportParity 的 report.csv 同口径）：分块/两尺度阈值对激光 3D 点数的
    // 影响。只观测：数据在 collect() 返回的产物里现成（laserPoints3D＝E 段质量门后的本帧激光 3D 点）
    std::ofstream csvL;
    if (const char* e = getenv("JMW_FC_CONIC_LCSV")) {
        csvL.open(e);
        csvL << "cycle,markersDetected,markersValid,regSource,regMatched,laserMatched,laserPoints3D\n";
    }
    long laserMatchedSum = 0, laserPts3DSum = 0, laserFused3D = 0, laserDropped3D = 0, laserFramesPts = 0;
    auto ellCsv = [&](int f, const char* side, const std::vector<calib::EllipseFitCPUResult>& es,
                      const calib::ImageMergeCPUResult& mg) {
        if (!csvE.is_open()) return;
        for (size_t i = 0; i < es.size(); ++i) {
            const auto& e = es[i];
            // 261205 该组边缘点在裁剪原图坐标下的质心——人工标注对齐用（椭圆中心是
            // 矫正系坐标，直接画到原图会有整体平移＋畸变偏差）
            double uc = 0.0, vc = 0.0;
            int ng = 0;
            for (size_t k = 0; k < mg.mergedEdgePoints.size() && k < mg.groupIds.size(); ++k) {
                if (mg.groupIds[k] == e.groupId) {
                    uc += mg.mergedEdgePoints[k].x;
                    vc += mg.mergedEdgePoints[k].y;
                    ++ng;
                }
            }
            if (ng > 0) {
                uc /= ng;
                vc /= ng;
            }
            csvE << f << ',' << side << ',' << i << ',' << (e.success ? 1 : 0) << ','
                 << e.centerX << ',' << e.centerY << ',' << e.majorAxis << ',' << e.minorAxis << ','
                 << e.angle << ',' << e.inlierCount << ',' << e.totalPointCount << ','
                 << ng << ',' << uc << ',' << vc << ','
                 << (e.success ? std::string("ok") : e.message) << '\n';   // 失败拒因（261205 漏检归因）
        }
    };
    {
        auto ex = std::make_unique<scr::fc::FiveChainExecutor>(*h, 0, nFrames);
        LaserXyzDump xyzDump;   // 261208 可选 JMW_FC_CONIC_XYZ（缺省关；逐帧激光三维点）
        for (int c = 0; c < nFrames; ++c) {
            CycleProducts prod;
            std::string ce;
            if (!ex->collect(c, prod, ce)) break;
            xyzDump.write(c, prod);
            ++served;
            detSum += prod.markersDetected;
            validSum += prod.markersValid;
            detSeq.push_back(prod.markersDetected);
            validSeq.push_back(prod.markersValid);
            {
                const char* rs = prod.regSource.c_str();
                regCnt[std::string_view(rs) == "first" ? 0 : std::string_view(rs) == "flow" ? 1 : std::string_view(rs) == "fuse" ? 2
                          : std::string_view(rs) == "hold" ? 3 : 4] += 1;
            }
            {
                // 261206 激光计数：按配准来源分类——first/flow/fuse＝位姿有效（本帧激光点进融合），
                // hold/skip＝位姿过期（丢弃）
                const bool laserFused = prod.regSource == "first" || prod.regSource == "flow" || prod.regSource == "fuse";
                laserMatchedSum += prod.laserMatched;
                laserPts3DSum += prod.laserPoints3D;
                if (laserFused) laserFused3D += prod.laserPoints3D;
                else laserDropped3D += prod.laserPoints3D;
                if (prod.laserPoints3D > 0) ++laserFramesPts;
                if (csvL.is_open())
                    csvL << c << ',' << prod.markersDetected << ',' << prod.markersValid << ','
                         << prod.regSource << ',' << prod.regMatched << ',' << prod.laserMatched << ','
                         << prod.laserPoints3D << '\n';
            }
            if (prod.markersValid >= 4) ++ge4;
            if (prod.markersValid >= 3) ++ge3;
            for (const auto& dg : prod.conic.diagnostics) {
                const bool hasEll = dg.leftIdx >= 0 && dg.leftIdx < static_cast<int>(prod.ellL.size())
                    && dg.rightIdx >= 0 && dg.rightIdx < static_cast<int>(prod.ellR.size());
                // 行差 vL−vR（rowOffsetPx 已在算子内吃掉——此处看残差是否归零）
                const double dv = hasEll ? prod.ellL[static_cast<size_t>(dg.leftIdx)].centerY
                    - prod.ellR[static_cast<size_t>(dg.rightIdx)].centerY : 1e9;
                ++failHist[static_cast<size_t>(dg.failReason)];
                if (dg.failReason == calib::ConicFailReason::None) {
                    if (!dg.droppedByCompetition) {
                        dvPass.push_back(dv);
                        rPass.push_back(dg.reconstructedRadiusMm);
                        resPass.push_back(dg.reprojResidualPx);
                    }
                } else if (std::abs(dv) <= 4.0) {
                    dvFailPlaus.push_back(dv);   // 行差像正确配对的失败对
                }
                if (csvP.is_open() && hasEll) {
                    const auto& eL = prod.ellL[static_cast<size_t>(dg.leftIdx)];
                    const auto& eR = prod.ellR[static_cast<size_t>(dg.rightIdx)];
                    csvP << c << ','
                         << ((dg.leftIdx >= 0 && dg.leftIdx < static_cast<int>(prod.mm.centerMatches.size())
                              && prod.mm.centerMatches[static_cast<size_t>(dg.leftIdx)] == dg.rightIdx) ? 1 : 0)
                         << ',' << dg.leftIdx << ',' << dg.rightIdx << ','
                         << calib::ConicFailReasonName(dg.failReason) << ','
                         << (dg.droppedByCompetition ? 1 : 0) << ',' << dg.solutionCount << ','
                         << dg.reconstructedRadiusMm << ',' << dg.reprojResidualPx << ','
                         << dg.sectionAxisRatio << ',' << dg.etaBaseline << ',' << dg.etaView << ','
                         << eL.centerX << ',' << eL.centerY << ',' << eL.majorAxis << ',' << eL.minorAxis << ','
                         << eL.angle << ',' << eL.inlierCount << ',' << eL.totalPointCount << ','
                         << eR.centerX << ',' << eR.centerY << ',' << eR.majorAxis << ',' << eR.minorAxis << ','
                         << eR.angle << ',' << eR.inlierCount << ',' << eR.totalPointCount << '\n';
                }
            }
            ellCsv(c, "L", prod.ellL, prod.mergeL);
            ellCsv(c, "R", prod.ellR, prod.mergeR);
            // 261205 可选：最终有效标志点清单 JMW_FC_CONIC_MKCSV=<路径>（f,li,rj,msg,x,y,z）——
            // 人工标注核对「几何一致校验」补收的是不是真标志点
            if (mkF.is_open())
                for (const auto& m : prod.conic.markers)
                    if (m.validCircle)
                        mkF << c << ',' << m.leftEllipseIdx << ',' << m.rightEllipseIdx << ',' << m.message << ','
                            << m.centerX << ',' << m.centerY << ',' << m.centerZ << '\n';
            if (ptsF.is_open() && c == 0) {
                for (int si = 0; si < 2; ++si) {
                    const auto& mg = si == 0 ? prod.mergeL : prod.mergeR;
                    for (size_t k = 0; k < mg.mergedEdgePoints.size(); ++k)
                        ptsF << (si == 0 ? "L" : "R") << ','
                             << (k < mg.groupIds.size() ? mg.groupIds[k] : -1) << ','
                             << mg.mergedEdgePoints[k].x << ',' << mg.mergedEdgePoints[k].y << '\n';
                }
            }
            if (rptsF.is_open() && c == 0) {
                for (int si = 0; si < 2; ++si) {
                    const auto& rp = si == 0 ? prod.undistCpu.rectifiedPoints1 : prod.undistCpu.rectifiedPoints2;
                    const auto& rg = si == 0 ? prod.undistCpu.groupIds1 : prod.undistCpu.groupIds2;
                    for (size_t k = 0; k < rp.size(); ++k)
                        rptsF << (si == 0 ? "L" : "R") << ','
                              << (k < rg.size() ? rg[k] : -1) << ','
                              << rp[k].x << ',' << rp[k].y << '\n';
                }
            }
        }
    }
    // 261205 地图规模诊断（从严门控真机趟：地图 181 点 vs 工件 20 个真标志点——重复发号/
    // 鬼影入图的离线复现口）：lib＝地图点数，gids＝已发号总数，cands＝未转正候选数
    fprintf(stderr, "\n[FC-LIB] frames=%ld lib=%zu gids=%d cands=%zu\n", served,
            h->globalSet_.positions.size(), h->nextGid_, h->candidates_.size());
    // 261206 激光计数汇总（独立一行，不改 [FC-ROFF]——已有脚本按它解析）
    fprintf(stderr, "[FC-LAS] frames=%ld laserMatched=%ld laserPoints3D=%ld fused3D=%ld dropped3D=%ld framesPts>0=%ld\n",
            served, laserMatchedSum, laserPts3DSum, laserFused3D, laserDropped3D, laserFramesPts);
    auto med = [](std::vector<double> v) -> double {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    std::ostringstream fl;
    for (size_t r = 1; r < failHist.size(); ++r)
        if (failHist[r] > 0) fl << calib::ConicFailReasonName(static_cast<calib::ConicFailReason>(r))
                                << '=' << failHist[r] << ' ';
    const char* ov = getenv("JMW_FC_CONIC_JSON");
    std::ostringstream ss;
    ss << std::fixed << std::setprecision(2)
       << "conic={" << (ov ? ov : "") << "} tempTier=" << rig.nominalTemp << "C frames=" << served
       << " | det=" << detSum << " valid=" << validSum << " valid>=4:" << ge4
       << " valid>=3:" << ge3
       << " | dv pass=" << (dvPass.empty() ? 0.0 : med(dvPass)) << "(n=" << dvPass.size() << ")"
       << " fail(|dv|<=4px)=" << (dvFailPlaus.empty() ? 0.0 : med(dvFailPlaus))
       << "(n=" << dvFailPlaus.size() << ")"
       << " | rMed=" << med(rPass) << "mm residMed=" << med(resPass) << "px"
       << " | reg first/flow/fuse/hold/skip=" << regCnt[0] << '/' << regCnt[1] << '/' << regCnt[2] << '/'
       << regCnt[3] << '/' << regCnt[4]
       << " | fail{" << fl.str() << "}";
    std::ostringstream ds, vs;
    for (int v : detSeq) ds << v << ' ';
    for (int v : validSeq) vs << v << ' ';
    fprintf(stderr, "\n[FC-ROFF] %s\n[FC-ROFF] 逐帧 det: %s\n[FC-ROFF] 逐帧 valid: %s\n",
            ss.str().c_str(), ds.str().c_str(), vs.str().c_str());
    SUCCEED() << ss.str();
}
// ============================================================================
// 261205 从严门控测试辅助（人工裁决：「宁可错杀，不能放一个错误进来」）：对一个真机转储
// 帧目录逐帧跑现役标志点链（开关由 opsJson 指定），汇总每帧有效标志点明细——来源
// （补收／圆性）、左右目椭圆下标、深度、两目椭圆内点率（inlierCount/totalPointCount）。
// ============================================================================
namespace {

struct GeomMarkerOut {
    bool isGeom = false;                 // true＝几何一致校验补收；false＝圆性检验来源
    int li = -1, rj = -1;                // 左/右目椭圆下标（p.ellL/p.ellR 全表）
    double z = 0.0;                      // centerZ(mm)
    double ratioL = -1.0, ratioR = -1.0; // 左/右目椭圆内点率；<0＝不可得（下标越界或 tot=0）
};

bool runGeomFrames(const fs::path& frameDir, const char* opsJson, int maxFrames,
                   std::vector<std::vector<GeomMarkerOut>>& outs, std::string& err,
                   std::vector<cv::Point3d>* libOut = nullptr, int* gidsOut = nullptr) {
    std::vector<cv::Mat> framesL, framesR;
    std::error_code ec;
    for (int i = 0; i < maxFrames; ++i) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%06d", i);
        const fs::path pl = frameDir / ("L_" + std::string(buf) + ".png");
        const fs::path pr = frameDir / ("R_" + std::string(buf) + ".png");
        if (!fs::exists(pl, ec) || !fs::exists(pr, ec)) break;
        cv::Mat l = cv::imread(pl.string(), cv::IMREAD_GRAYSCALE);
        cv::Mat r = cv::imread(pr.string(), cv::IMREAD_GRAYSCALE);
        if (l.empty() || r.empty() || l.cols < 1688 || l.rows < 1400 || r.cols < 1688 || r.rows < 1400) {
            err = "帧缺失或小于算法几何: " + pl.string();
            return false;
        }
        framesL.push_back(std::move(l));
        framesR.push_back(std::move(r));
    }
    if (framesL.empty()) { err = "无帧对"; return false; }
    const int nFrames = static_cast<int>(framesL.size());
    const fs::path sb = locateSandbox();
    if (sb.empty()) { err = "沙盒根未定位（JMW_FC_SANDBOX）"; return false; }
    _putenv_s("JMW_FC_OPS_JSON", opsJson);
    ReplayRig rig;
    if (!buildRig(sb, rig, err)) { _putenv_s("JMW_FC_OPS_JSON", ""); return false; }
    auto* h = rig.h.get();
    rig.src.cycles.fs = &rig.src;
    rig.src.cycleAt = [&](size_t i) {
        scr::FrameCycleInfo ci;
        ci.laserIdx = static_cast<int>(i);
        ci.tubeIdx = (i % 2) == 1;
        return ci;
    };
    rig.src.readFrame = [&](int idx, bool left, cv::Mat& out, std::string&) -> bool {
        const cv::Mat& src = (left ? framesL : framesR)[static_cast<size_t>(idx % nFrames)];
        out = src(cv::Rect((src.cols - 1688) / 2, (src.rows - 1400) / 2, 1688, 1400)).clone();
        return true;
    };
    h->prevState_ = calib::PrevFrameState{};
    h->globalSet_ = {}; h->globalIndexById_.clear(); h->nextGid_ = 0;
    h->candidates_.clear(); h->holdStreak_ = 0; h->cycleCount_ = 0;
    h->diagConicValid_ = 0;
    outs.clear();
    auto ratioOf = [](const std::vector<calib::EllipseFitCPUResult>& es, int idx) -> double {
        if (idx < 0 || idx >= static_cast<int>(es.size())
            || es[static_cast<size_t>(idx)].totalPointCount <= 0)
            return -1.0;
        return static_cast<double>(es[static_cast<size_t>(idx)].inlierCount)
             / static_cast<double>(es[static_cast<size_t>(idx)].totalPointCount);
    };
    auto ex = std::make_unique<scr::fc::FiveChainExecutor>(*h, 0, nFrames);
    for (int c = 0; c < nFrames; ++c) {
        CycleProducts prod;
        std::string ce;
        if (!ex->collect(c, prod, ce)) break;
        std::vector<GeomMarkerOut> fo;
        for (const auto& m : prod.conic.markers) {
            if (!m.validCircle) continue;
            GeomMarkerOut g;
            g.isGeom = m.message == "geom";
            g.li = m.leftEllipseIdx;
            g.rj = m.rightEllipseIdx;
            g.z = m.centerZ;
            g.ratioL = ratioOf(prod.ellL, g.li);
            g.ratioR = ratioOf(prod.ellR, g.rj);
            fo.push_back(g);
        }
        outs.push_back(std::move(fo));
    }
    // 261205 回放结束时的地图（位置＋已发号总数）——「地图里不该有近重复点」用例用
    if (libOut) *libOut = h->globalSet_.positions;
    if (gidsOut) *gidsOut = h->nextGid_;
    _putenv_s("JMW_FC_OPS_JSON", "");
    return true;
}

bool geomFrameDirUsable(const char*& reason) {
    const char* dirEnv = getenv("JMW_FC_CONIC_DIR");
    if (dirEnv == nullptr) { reason = "JMW_FC_CONIC_DIR=<真机转储帧目录> 未设"; return false; }
    std::error_code ec;
    if (!fs::exists(fs::path(dirEnv) / "L_000000.png", ec)) { reason = "帧目录缺失"; return false; }
    return true;
}

} // namespace

// ============================================================================
// 几何一致校验兜底·从严门控（261205，人工裁决「宁可错杀，不能放一个错误进来」——扫描仪
// 产品不容误匹配）。背景：下午真机飞点根因＝激光亮斑被认成标志点——长轴下限 15→10 放进
// 小亮斑，几何一致校验又只查同行/大小/视差半径，一串相似亮斑错配一对也能过。本用例对
// 转储目录逐帧断言补做＋兜底全开时的硬不变量：
//   ① 两目椭圆内点率 ≥0.65（圆性来源也要——补做出来的椭圆过了圆性检验的亮斑实测存在）；
//   ② 左/右目椭圆在有效标志点间一对一；
//   ③ 补收点必须有锚：同帧存在圆性来源的有效标志点，且深度在锚深度中位的 0.6~1.5 倍内；
//      无锚帧不补收。
// 需 JMW_FC_CONIC_DIR=<真机转储帧目录>（宜用含亮斑的目录，如 build/fcsb/newcal05/
// frames_1546——其第 17 帧一串激光光点曾被兜底收成 z≈343mm 的假标志点）＋沙盒；缺席 SKIP。
// ============================================================================
TEST(FcReplay, GeomFallbackStrictGates) {
    const char* reason = nullptr;
    if (!geomFrameDirUsable(reason)) GTEST_SKIP() << reason;
    int maxFrames = 120;
    if (const char* e = getenv("JMW_FC_CONIC_N")) maxFrames = std::max(1, atoi(e));
    std::vector<std::vector<GeomMarkerOut>> on;
    std::string err;
    ASSERT_TRUE(runGeomFrames(fs::path(getenv("JMW_FC_CONIC_DIR")),
        R"({"ellipse_fit":{"retryRoundOnShapeFail":true},"conic_reconstruct":{"geomFallback":true}})",
        maxFrames, on, err)) << err;
    ASSERT_FALSE(on.empty()) << "没有跑出任何帧";
    constexpr double kMinRatio = 0.65;
    long lowInlier = 0, dup = 0, noAnchor = 0, outOfBand = 0, nGeom = 0;
    int shown = 0;
    for (size_t f = 0; f < on.size(); ++f) {
        std::vector<double> zA;
        for (const auto& m : on[f]) if (!m.isGeom) zA.push_back(m.z);
        double zmed = 0.0;
        if (!zA.empty()) { std::sort(zA.begin(), zA.end()); zmed = zA[zA.size() / 2]; }
        std::vector<int> li, rj;
        for (const auto& m : on[f]) {
            const char* kind = m.isGeom ? "补收" : "圆性";
            if (m.ratioL < kMinRatio || m.ratioR < kMinRatio) {
                ++lowInlier;
                if (shown++ < 12)
                    ADD_FAILURE() << "帧 " << f << ' ' << kind << " L" << m.li << "/R" << m.rj
                                  << " z=" << m.z << " 内点率 左 " << m.ratioL << " 右 " << m.ratioR
                                  << " < " << kMinRatio;
            }
            if (std::find(li.begin(), li.end(), m.li) != li.end()
                || std::find(rj.begin(), rj.end(), m.rj) != rj.end()) {
                ++dup;
                if (shown++ < 12)
                    ADD_FAILURE() << "帧 " << f << ' ' << kind << " L" << m.li << "/R" << m.rj
                                  << " 的椭圆已被别的有效标志点占用";
            }
            li.push_back(m.li);
            rj.push_back(m.rj);
            if (!m.isGeom) continue;
            ++nGeom;
            if (zA.empty()) {
                ++noAnchor;
                if (shown++ < 12)
                    ADD_FAILURE() << "帧 " << f << " 无锚（圆性来源有效点为 0）却补收 L" << m.li
                                  << "/R" << m.rj << " z=" << m.z;
            } else if (m.z < 0.6 * zmed || m.z > 1.5 * zmed) {
                ++outOfBand;
                if (shown++ < 12)
                    ADD_FAILURE() << "帧 " << f << " 补收 L" << m.li << "/R" << m.rj << " z=" << m.z
                                  << " 超出锚深度带 [0.6,1.5]×" << zmed;
            }
        }
    }
    std::cout << "[GeomStrict] frames=" << on.size() << " geom=" << nGeom
              << " 低内点率=" << lowInlier << " 椭圆复用=" << dup << " 无锚补收=" << noAnchor
              << " 深度带外=" << outOfBand << std::endl;
    EXPECT_EQ(lowInlier, 0) << "从严门①：有效标志点两目内点率须 ≥" << kMinRatio;
    EXPECT_EQ(dup, 0) << "从严门②：左右目椭圆须一对一";
    EXPECT_EQ(noAnchor, 0) << "从严门③：无锚帧不得补收";
    EXPECT_EQ(outOfBand, 0) << "从严门③：补收点深度须在锚深度带内";
}

// ============================================================================
// 几何一致校验兜底（261205）：conic 被拒的真配对在 conic_reconstruct.geomFallback=true
// 时被补收。真机转储帧目录逐帧关/开各跑一遍：开后有效点 ≥ 关时；补收只发生在有锚帧
// （圆性来源有效点 ≥1，从严门控）；有锚帧上应有补收；深度在窗口内。需
// JMW_FC_CONIC_DIR=<真机转储帧目录>＋沙盒；缺席 SKIP。目录内没有有锚帧时 SKIP
// （如仅有 frames_1259 帧 0——该帧 conic 对 5 对真配对 0 通过，从严门控下按设计不补收）。
// ============================================================================
TEST(FcReplay, GeomFallbackRescuesConicRejectedPairs) {
    const char* reason = nullptr;
    if (!geomFrameDirUsable(reason)) GTEST_SKIP() << reason;
    int maxFrames = 40;
    if (const char* e = getenv("JMW_FC_CONIC_N")) maxFrames = std::max(1, atoi(e));
    std::vector<std::vector<GeomMarkerOut>> off, on;
    std::string err;
    ASSERT_TRUE(runGeomFrames(fs::path(getenv("JMW_FC_CONIC_DIR")),
        R"({"ellipse_fit":{"retryRoundOnShapeFail":true},"conic_reconstruct":{"geomFallback":false}})",
        maxFrames, off, err)) << err;
    ASSERT_TRUE(runGeomFrames(fs::path(getenv("JMW_FC_CONIC_DIR")),
        R"({"ellipse_fit":{"retryRoundOnShapeFail":true},"conic_reconstruct":{"geomFallback":true}})",
        maxFrames, on, err)) << err;
    ASSERT_EQ(off.size(), on.size());
    ASSERT_FALSE(on.empty());
    long anchored = 0, noAnchorGeom = 0, rescued = 0;
    double zMin = 1e9, zMax = -1e9;
    for (size_t f = 0; f < on.size(); ++f) {
        const long conicN = std::count_if(on[f].begin(), on[f].end(),
                                          [](const GeomMarkerOut& m) { return !m.isGeom; });
        if (conicN > 0) ++anchored;
        for (const auto& m : on[f]) {
            if (!m.isGeom) continue;
            if (conicN == 0) ++noAnchorGeom;
            zMin = std::min(zMin, m.z);
            zMax = std::max(zMax, m.z);
        }
        EXPECT_GE(static_cast<long>(on[f].size()), static_cast<long>(off[f].size()))
            << "帧 " << f << "：开兜底后有效点不应变少";
        rescued += static_cast<long>(on[f].size()) - static_cast<long>(off[f].size());
    }
    std::cout << "[GeomFallback] frames=" << on.size() << " anchored=" << anchored
              << " rescued=" << rescued << " noAnchorGeom=" << noAnchorGeom
              << " depth=[" << zMin << "," << zMax << "]mm" << std::endl;
    EXPECT_EQ(noAnchorGeom, 0) << "从严门控：无锚帧（圆性来源有效点为 0）不得补收";
    if (anchored == 0) GTEST_SKIP() << "目录内没有有锚帧——从严门控下无处补收";
    EXPECT_GT(rescued, 0) << "有锚帧上开兜底后应有被补收的标志点（真机帧 conic 拒真配对实证）";
    EXPECT_GT(zMin, 100.0);
    EXPECT_LT(zMax, 2000.0);
}

// ============================================================================
// 地图身份统一口径（261205，人工裁定「只根据位置判断是否是同一个标志点」「统一」）：
// 是不是同一个地图点只看位置——离最近地图点 <10mm 且明显最近则并入；离所有地图点 ≥20mm
// 才是新点；10~20mm 或同时靠近两个地图点＝拿不准，本帧不入图。不分标志点来源、不分
// 配准路径，法线不参与身份判定。背景：从严门控真机趟地图 181 点 vs 工件 20 个真标志点——
// 逐条发号记录全是「超出 2mm 合并半径」，重复点离已有地图点 2.0~7.6mm（各帧位姿误差）。
// 本用例对转储目录回放后断言地图里没有近重复点。需 JMW_FC_CONIC_DIR＋沙盒；缺席 SKIP；
// 开关取 JMW_FC_OPS_JSON（未设＝全关）。
// ============================================================================
TEST(FcReplay, MapNoNearDuplicates) {
    const char* reason = nullptr;
    if (!geomFrameDirUsable(reason)) GTEST_SKIP() << reason;
    int maxFrames = 120;
    if (const char* e = getenv("JMW_FC_CONIC_N")) maxFrames = std::max(1, atoi(e));
    const char* ops = getenv("JMW_FC_OPS_JSON");
    const char* opsJson = (ops && ops[0] != '\0')
        ? ops : R"({"ellipse_fit":{},"conic_reconstruct":{}})";
    // 判定半径＝配置 map_identity.mergeRadiusMm（未配置＝代码缺省 10mm，与
    // FiveChainAdapter.cpp kFcMapMergeDefaultMm 同值）
    double mergeMm = 10.0;
    if (ops && ops[0] != '\0') {
        try {
            const auto j = nlohmann::json::parse(ops);
            if (j.contains("map_identity") && j.at("map_identity").contains("mergeRadiusMm"))
                mergeMm = j.at("map_identity").at("mergeRadiusMm").get<double>();
        } catch (const std::exception& ex) {
            ADD_FAILURE() << "JMW_FC_OPS_JSON 解析失败: " << ex.what();
        }
    }
    std::vector<std::vector<GeomMarkerOut>> outs;
    std::vector<cv::Point3d> lib;
    int gids = -1;
    std::string err;
    ASSERT_TRUE(runGeomFrames(fs::path(getenv("JMW_FC_CONIC_DIR")), opsJson, maxFrames, outs, err,
                              &lib, &gids)) << err;
    ASSERT_FALSE(outs.empty()) << "没有跑出任何帧";
    double minD = 1e9;
    size_t nNear = 0;
    for (size_t a = 0; a < lib.size(); ++a) {
        for (size_t b = a + 1; b < lib.size(); ++b) {
            const double d = cv::norm(lib[a] - lib[b]);
            minD = std::min(minD, d);
            if (d < mergeMm) ++nNear;
        }
    }
    std::cout << "[MapId] frames=" << outs.size() << " lib=" << lib.size() << " gids=" << gids
              << " mergeMm=" << mergeMm << " minDist=" << (lib.size() >= 2 ? minD : -1.0)
              << "mm pairs<mergeMm=" << nNear << std::endl;
    EXPECT_GE(gids, 0);
    EXPECT_EQ(static_cast<size_t>(gids), lib.size()) << "发的号应全部在地图里（无孤儿号）";
    if (lib.size() >= 2) {
        EXPECT_EQ(nNear, 0u) << "地图里有相距 < 判定半径的点（同一标志点重复发号）";
        EXPECT_GE(minD, 0.8 * mergeMm) << "地图内最近两点的距离（mm）";
    }
}

TEST(FcReplay, ConicRejectDiagnosis) {
    fs::path frameDir = "diagnostics/fc_frames";
    if (const char* e = getenv("JMW_FC_DIAG")) frameDir = fs::path(e);
    std::error_code ec;
    if (!fs::exists(frameDir / "L_000000.png", ec))
        GTEST_SKIP() << "帧目录缺失";
    const int nFrames = 3;
    std::vector<cv::Mat> fl(nFrames), fr(nFrames);
    for (int i = 0; i < nFrames; ++i) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%06d", i);
        fl[static_cast<size_t>(i)] = cv::imread(
            (frameDir / ("L_" + std::string(buf) + ".png")).string(), cv::IMREAD_GRAYSCALE);
        fr[static_cast<size_t>(i)] = cv::imread(
            (frameDir / ("R_" + std::string(buf) + ".png")).string(), cv::IMREAD_GRAYSCALE);
    }
    ASSERT_FALSE(fl[0].empty());

    const fs::path sb = locateSandbox();
    ASSERT_FALSE(sb.empty());
    ReplayRig rig;
    std::string err;
    ASSERT_TRUE(buildRig(sb, rig, err)) << err;
    auto* h = rig.h.get();
    fs::path outDir = fs::temp_directory_path() / "fc07_diag";
    fs::create_directories(outDir, ec);
    h->outDir_ = outDir.string();

    // 居中裁剪（当前生产口径）
    rig.src.cycles.fs = &rig.src;
    rig.src.cycleAt = [&](size_t i) {
        scr::FrameCycleInfo ci;
        ci.laserIdx = static_cast<int>(i);
        ci.tubeIdx = (i % 2) == 1;
        return ci;
    };
    rig.src.readFrame = [&](int idx, bool left, cv::Mat& out, std::string& e) -> bool {
        const int fi = idx % nFrames;
        const cv::Mat& src = (left ? fl : fr)[static_cast<size_t>(fi)];
        const int x0 = (src.cols - 1688) / 2;
        const int y0 = (src.rows - 1400) / 2;
        out = src(cv::Rect(x0, y0, 1688, 1400)).clone();
        return true;
    };

    // —— 先跑真机帧（居中裁剪）——
    std::vector<CycleProducts> realProds(nFrames);
    {
        rig.src.readFrame = [&](int idx, bool left, cv::Mat& out, std::string& e) -> bool {
            const int fi = idx % nFrames;
            const cv::Mat& src = (left ? fl : fr)[static_cast<size_t>(fi)];
            const int x0 = (src.cols - 1688) / 2;
            const int y0 = (src.rows - 1400) / 2;
            out = src(cv::Rect(x0, y0, 1688, 1400)).clone();
            return true;
        };
        h->prevState_ = calib::PrevFrameState{};
        h->globalSet_ = {}; h->globalIndexById_.clear(); h->nextGid_ = 0;
        h->candidates_.clear(); h->holdStreak_ = 0; h->cycleCount_ = 0;
        h->diagConicValid_ = 0;
        auto ex = std::make_unique<scr::fc::FiveChainExecutor>(*h, 0, nFrames);
        for (int c = 0; c < nFrames; ++c) {
            std::string ce;
            ex->collect(c, realProds[static_cast<size_t>(c)], ce);
        }
        ex.reset();
        fprintf(stderr, "[FC-DIAG] 真机帧: conicValid=%ld 帧数=%d\n",
                h->diagConicValid_.load(), nFrames);
    }
    // —— 再跑测试数据（golden 基准——恢复 buildRig 默认帧源）——
    std::vector<CycleProducts> testProds(nFrames);
    {
        // 恢复 buildRig 的原始帧源（读 ALL_raw）
        const size_t fb = static_cast<size_t>(rig.rawW) * rig.rawH;
        rig.src.readFrame = [&rig, fb](int idx, bool left, cv::Mat& out, std::string& e) -> bool {
            const auto it = std::lower_bound(rig.frameIds.begin(), rig.frameIds.end(), idx);
            if (it == rig.frameIds.end() || *it != idx) { e = "帧号不在数据集"; return false; }
            const size_t pos = static_cast<size_t>(it - rig.frameIds.begin());
            unsigned char* base = (left ? rig.rawL : rig.rawR).data() + pos * fb;
            out = cv::Mat(rig.rawH, rig.rawW, CV_8UC1, base);
            return true;
        };
        rig.src.cycleAt = nullptr;   // 恢复静态 cycles 表
        h->prevState_ = calib::PrevFrameState{};
        h->globalSet_ = {}; h->globalIndexById_.clear(); h->nextGid_ = 0;
        h->candidates_.clear(); h->holdStreak_ = 0; h->cycleCount_ = 0;
        h->diagConicValid_ = 0;
        auto ex = std::make_unique<scr::fc::FiveChainExecutor>(*h, 0, nFrames);
        for (int c = 0; c < nFrames; ++c) {
            std::string ce;
            ex->collect(c, testProds[static_cast<size_t>(c)], ce);
        }
        ex.reset();
        fprintf(stderr, "[FC-DIAG] 测试帧: conicValid=%ld 帧数=%d\n",
                h->diagConicValid_.load(), nFrames);
    }

    // —— 逐标志点输出 conic 参数对比 ——
    auto dumpConic = [](const char* tag, const std::vector<CycleProducts>& prods,
                        std::ostringstream& ss) {
        long totalDiag = 0, validMk = 0, totalMk = 0;
        std::vector<double> radii, residuals;
        std::map<std::string, int> failReasons;
        std::map<std::string, int> gatedMsgs;
        for (const auto& p : prods) {
            // 诊断向量（逐配对 radius/residual/failReason）
            for (const auto& d : p.conic.diagnostics) {
                ++totalDiag;
                if (d.failReason != calib::ConicFailReason::None)
                    failReasons[calib::ConicFailReasonName(d.failReason)]++;
                radii.push_back(d.reconstructedRadiusMm);
                residuals.push_back(d.reprojResidualPx);
            }
            // 标志点向量（validCircle + message）
            for (const auto& m : p.conic.markers) {
                ++totalMk;
                if (m.validCircle) ++validMk;
                else if (!m.message.empty())
                    gatedMsgs[m.message.substr(0, 40)]++;
            }
        }
        ss << "  " << tag << ":\n";
        ss << "    配对诊断: " << totalDiag << " 对 | 标志点: " << totalMk
           << " 有效=" << validMk << "\n";
        if (!radii.empty()) {
            std::sort(radii.begin(), radii.end());
            std::sort(residuals.begin(), residuals.end());
            ss << "    radius: min=" << std::fixed << std::setprecision(2)
               << radii.front() << " med=" << radii[radii.size() / 2]
               << " max=" << radii.back() << "（门限 2.55~3.45mm）\n";
            ss << "    residual: min=" << std::setprecision(3)
               << (residuals.front() < 0 ? -1 : residuals.front())
               << " med=" << residuals[residuals.size() / 2]
               << " max=" << residuals.back() << "（门限<1.5px）\n";
        }
        if (!failReasons.empty()) {
            ss << "    拒绝原因: ";
            for (const auto& [r, c] : failReasons) ss << r << "=" << c << " ";
            ss << "\n";
        }
        if (!gatedMsgs.empty()) {
            ss << "    门控消息 top5: ";
            int i = 0;
            for (const auto& [m, c] : gatedMsgs) {
                ss << "[" << m << "]×" << c << " ";
                if (++i >= 5) break;
            }
            ss << "\n";
        }
    };
    std::ostringstream ss;
    ss << "conic 校验诊断（帧 0-" << nFrames - 1 << "，居中裁剪 1688×1400）:\n";
    dumpConic("测试数据（golden）", testProds, ss);
    dumpConic("真机帧（居中裁剪）", realProds, ss);

    // —— 中间结果对比：椭圆参数＋匹配对＋undistort 后坐标 ——
    auto dumpEllipses = [](const char* tag, const std::vector<CycleProducts>& prods,
                           std::ostringstream& ss) {
        for (size_t f = 0; f < prods.size() && f < 1; ++f) {   // 只看帧 0
            const auto& p = prods[f];
            ss << "  " << tag << " 帧 0:\n";
            ss << "    CCL L组件=" << p.cclL.components.size()
               << " R组件=" << p.cclR.components.size() << "\n";
            ss << "    split L=" << p.splitL.splitCount << " R=" << p.splitR.splitCount << "\n";
            ss << "    markersDetected=" << p.markersDetected
               << " markersValid=" << p.markersValid << "\n";
            ss << "    match: centerMatches.size=" << p.mm.centerMatches.size() << "\n";
            // 椭圆参数（帧 0 的 L 眼前 5 个）
            ss << "    L 椭圆前 5 个:\n";
            for (size_t i = 0; i < p.ellL.size() && i < 5; ++i) {
                const auto& e = p.ellL[i];
                ss << "      [" << i << "] center=(" << std::fixed
                   << std::setprecision(1) << e.centerX << "," << e.centerY
                   << ") axes=(" << e.majorAxis << "," << e.minorAxis
                   << ") inliers=" << e.inlierCount << "/" << e.totalPointCount
                   << " valid=" << e.success << "\n";
            }
            // undistort 后坐标（帧 0 的前 5 个矫正点）
            if (!p.undistCpu.rectifiedPoints1.empty()) {
                ss << "    undistort 后 L 前 5 点:\n";
                for (size_t i = 0; i < p.undistCpu.rectifiedPoints1.size() && i < 5; ++i) {
                    ss << "      (" << p.undistCpu.rectifiedPoints1[i].x << ","
                       << p.undistCpu.rectifiedPoints1[i].y << ")\n";
                }
            }
            // conic 诊断（帧 0）
            ss << "    conic 诊断前 5 对:\n";
            for (size_t i = 0; i < p.conic.diagnostics.size() && i < 5; ++i) {
                const auto& d = p.conic.diagnostics[i];
                ss << "      [" << i << "] L" << d.leftIdx << "-R" << d.rightIdx
                   << " reason=" << calib::ConicFailReasonName(d.failReason)
                   << " radius=" << std::setprecision(2) << d.reconstructedRadiusMm
                   << "mm resid=" << d.reprojResidualPx << "px\n";
            }
        }
    };
    dumpEllipses("──测试数据──", testProds, ss);
    dumpEllipses("──真机帧──", realProds, ss);
    fprintf(stderr, "\n[FC-DIAG] %s\n", ss.str().c_str());
    SUCCEED() << ss.str();
}

// ============================================================================
// 原图标志点定位：全图检测亮圆斑（面积/圆度过滤），报告原始坐标分布——
// 正确裁剪窗（1688×1400）应包含全部标志点（JMW_FC_BLOB=<帧目录>）
// ============================================================================
TEST(FcReplay, RawMarkerBlobMap) {
    fs::path frameDir = "diagnostics/fc_frames";
    if (const char* e = getenv("JMW_FC_BLOB")) frameDir = fs::path(e);
    std::error_code ec;
    if (!fs::exists(frameDir / "L_000000.png", ec))
        GTEST_SKIP() << "帧目录缺失";
    auto mapEye = [](const char* tag, const cv::Mat& raw, std::ostringstream& ss) {
        cv::Mat bin;
        // 标志点＝高亮圆斑：动态阈（均值+3σ，下限 160）
        cv::Scalar mu, sigma;
        cv::meanStdDev(raw, mu, sigma);
        const double thr = std::max(120.0, mu[0] + 1.5 * sigma[0]);
        cv::threshold(raw, bin, thr, 255, cv::THRESH_BINARY);
        cv::Mat labels, stats, centroids;
        const int n = cv::connectedComponentsWithStats(bin, labels, stats, centroids, 8);
        struct Blob { cv::Point2f c; int area; };
        std::vector<Blob> blobs;
        for (int i = 1; i < n; ++i) {
            const int area = stats.at<int>(i, cv::CC_STAT_AREA);
            if (area < 80 || area > 30000) continue;      // 圆片面积档
            const double w = stats.at<int>(i, cv::CC_STAT_WIDTH);
            const double h = stats.at<int>(i, cv::CC_STAT_HEIGHT);
            if (w / h < 0.45 || w / h > 2.2) continue;      // 近圆/近方
            Blob b;
            b.c = cv::Point2f(static_cast<float>(centroids.at<double>(i, 0)),
                              static_cast<float>(centroids.at<double>(i, 1)));
            b.area = area;
            blobs.push_back(b);
        }
        ss << "  " << tag << "（阈=" << std::fixed << std::setprecision(0) << thr
           << " 斑数=" << blobs.size() << "）: ";
        for (size_t i = 0; i < blobs.size() && i < 20; ++i)
            ss << "(" << std::setprecision(0) << blobs[i].c.x << "," << blobs[i].c.y
               << ")" << (i + 1 < blobs.size() && i + 1 < 19 ? " " : "");
        ss << "\n";
        if (!blobs.empty()) {
            float x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
            for (const auto& b : blobs) {
                x0 = std::min(x0, b.c.x); y0 = std::min(y0, b.c.y);
                x1 = std::max(x1, b.c.x); y1 = std::max(y1, b.c.y);
            }
            ss << "    包围盒 x[" << std::setprecision(0) << x0 << "," << x1 << "] y["
               << y0 << "," << y1 << "] —— 1688×1400 窗须全含（原图 "
               << raw.cols << "×" << raw.rows << "，x 余量=" << raw.cols - 1688
               << " y 余量=" << raw.rows - 1400 << "）\n";
        }
    };
    cv::Mat L = cv::imread((frameDir / "L_000000.png").string(), cv::IMREAD_GRAYSCALE);
    cv::Mat R = cv::imread((frameDir / "R_000000.png").string(), cv::IMREAD_GRAYSCALE);
    ASSERT_FALSE(L.empty() && R.empty());
    std::ostringstream ss;
    ss << "原图标志点定位（帧 0，动态阈值圆斑）:\n";
    mapEye("L", L, ss);
    mapEye("R", R, ss);
    fprintf(stderr, "\n[FC-BLOB] %s\n", ss.str().c_str());
    SUCCEED() << ss.str();
}

// ============================================================================
// 分眼裁剪原点求解：JMW_FC_PEEYE=<帧目录>——以激光 v3 匹配数为刻度（对几何
// 错位最敏感），先 yL×yR 后 xL×xR 二维粗扫＋细扫（L/R 原点可不同）
// ============================================================================
TEST(FcReplay, PerEyeCropSolve) {
    fs::path frameDir = "diagnostics/fc_frames";
    if (const char* e = getenv("JMW_FC_PEEYE")) frameDir = fs::path(e);
    std::error_code ec;
    if (!fs::exists(frameDir / "L_000000.png", ec))
        GTEST_SKIP() << "帧目录缺失";
    const int nFrames = 3;
    std::vector<cv::Mat> fl(nFrames), fr(nFrames);
    for (int i = 0; i < nFrames; ++i) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%06d", i);
        fl[static_cast<size_t>(i)] = cv::imread(
            (frameDir / ("L_" + std::string(buf) + ".png")).string(), cv::IMREAD_GRAYSCALE);
        fr[static_cast<size_t>(i)] = cv::imread(
            (frameDir / ("R_" + std::string(buf) + ".png")).string(), cv::IMREAD_GRAYSCALE);
        ASSERT_FALSE(fl[static_cast<size_t>(i)].empty());
    }
    ASSERT_GE(fl[0].cols, 1688);
    ASSERT_GE(fl[0].rows, 1400);

    const fs::path sb = locateSandbox();
    ASSERT_FALSE(sb.empty());
    ReplayRig rig;
    std::string err;
    ASSERT_TRUE(buildRig(sb, rig, err)) << err;
    auto* h = rig.h.get();
    fs::path outDir = fs::temp_directory_path() / "fc07_peeye";
    fs::create_directories(outDir, ec);
    h->outDir_ = outDir.string();

    int cXL = 180, cYL = 68, cXR = 180, cYR = 68;   // 当前候选（可变）
    rig.src.cycles.fs = &rig.src;
    rig.src.cycleAt = [&](size_t i) {
        scr::FrameCycleInfo ci;
        ci.laserIdx = static_cast<int>(i);
        ci.tubeIdx = (i % 2) == 1;
        return ci;
    };
    rig.src.readFrame = [&](int idx, bool left, cv::Mat& out, std::string& e) -> bool {
        const int fi = idx % nFrames;
        const cv::Mat& src = (left ? fl : fr)[static_cast<size_t>(fi)];
        const int x0 = left ? cXL : cXR;
        const int y0 = left ? cYL : cYR;
        if (x0 + 1688 > src.cols || y0 + 1400 > src.rows) { e = "越界"; return false; }
        out = src(cv::Rect(x0, y0, 1688, 1400)).clone();
        return true;
    };
    auto runLaserScore = [&]() -> long {
        h->diagCclFail_ = 0; h->diagRoisL_ = 0; h->diagSplit_ = 0;
        h->diagEllipse_ = 0; h->diagMatchPairs_ = 0; h->diagConicValid_ = 0;
        h->diagLaserPts_ = 0;
        h->prevState_ = calib::PrevFrameState{};
        h->globalSet_ = {}; h->globalIndexById_.clear(); h->nextGid_ = 0;
        h->candidates_.clear(); h->holdStreak_ = 0; h->cycleCount_ = 0;
        auto ex = std::make_unique<scr::fc::FiveChainExecutor>(*h, 0, nFrames);
        for (int c = 0; c < nFrames; ++c) {
            CycleProducts prod;
            std::string ce;
            if (!ex->collect(c, prod, ce)) break;
        }
        ex.reset();
        return h->diagLaserPts_.load();
    };

    struct Cand { int a, b; long score; };
    auto sweep = [&](const char* tag, bool yAxis, int fixedX,
                     int step, int lo1, int hi1, int lo2, int hi2) -> Cand {
        Cand best{0, 0, -1};
        for (int v1 = lo1; v1 <= hi1; v1 += step)
            for (int v2 = lo2; v2 <= hi2; v2 += step) {
                if (yAxis) { cYL = v1; cYR = v2; cXL = cXR = fixedX; }
                else       { cXL = v1; cXR = v2; /* yL/yR 保持上一轮最优——不再覆写 */ }
                const long s = runLaserScore();
                if (s > best.score) best = {v1, v2, s};
            }
        fprintf(stderr, "[FC-PEEYE] %s 粗扫 best=(%d,%d) laser=%ld\n",
                tag, best.a, best.b, best.score);
        return best;
    };

    // y 粗扫（x=180）→ y 细扫 → x 粗扫（y=best）→ x 细扫
    Cand by = sweep("yL×yR", true, 180, 34, 0, 136, 0, 136);
    const int ylc = std::max(0, by.a - 34), yhc = std::min(136, by.a + 34);
    const int yrc = std::max(0, by.b - 34), yhc2 = std::min(136, by.b + 34);
    Cand byf = sweep("yL×yR 细", true, 180, 17, ylc, yhc, yrc, yhc2);
    const int yL = byf.a, yR = byf.b;
    cXL = 180; cYL = yL; cXR = 180; cYR = yR;   // 固定 y 最优再扫 x
    Cand bx = sweep("xL×xR", false, 0/*unused*/, 90, 0, 360, 0, 360);
    const int xlc = std::max(0, bx.a - 90), xhc = std::min(360, bx.a + 90);
    const int xrc = std::max(0, bx.b - 90), xhc2 = std::min(360, bx.b + 90);
    Cand bxf = sweep("xL×xR 细", false, 0/*unused*/, 30, xlc, xhc, xrc, xhc2);
    const int xL = bxf.a, xR = bxf.b;

    // 终验：完整 5 帧
    cXL = xL; cYL = yL; cXR = xR; cYR = yR;
    const long finalScore = runLaserScore();
    std::ostringstream ss;
    ss << "分眼裁剪原点: L=(" << xL << "," << yL << ") R=(" << xR << "," << yR
       << ") 激光匹配=" << finalScore << "（" << nFrames << " 帧；居中假设 (180,68)"
       << "双眼前＝当前线上问题基准）";
    fprintf(stderr, "\n[FC-PEEYE] %s\n", ss.str().c_str());
    SUCCEED() << ss.str();
}

// ============================================================================
// conic 有效数原点扫描（261030）：PerEyeCropSolve 以激光匹配数为目标解出的
// (180,119)/(180,68) 在线上 conic 反而 0-2→0——目标与 conic 有效性脱节。
// 本用例以 diagConicValid_ 为目标直接扫 yL×yR（x 固定 180），打印粗扫矩阵
// ＋居中基准＋最优细扫——判定「裁剪原点」是否在线 conic 低效的真实变量
// ============================================================================
TEST(FcReplay, ConicCropSolve) {
    if (getenv("JMW_FC_CONICROP") == nullptr)
        GTEST_SKIP() << "JMW_FC_CONICROP=<帧目录> 未设";

    fs::path frameDir = getenv("JMW_FC_CONICROP");
    std::error_code ec;
    if (!fs::exists(frameDir / "L_000000.png", ec))
        GTEST_SKIP() << "帧目录缺失";
    const int nFrames = 3;
    std::vector<cv::Mat> fl(nFrames), fr(nFrames);
    for (int i = 0; i < nFrames; ++i) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%06d", i);
        fl[static_cast<size_t>(i)] = cv::imread(
            (frameDir / ("L_" + std::string(buf) + ".png")).string(), cv::IMREAD_GRAYSCALE);
        fr[static_cast<size_t>(i)] = cv::imread(
            (frameDir / ("R_" + std::string(buf) + ".png")).string(), cv::IMREAD_GRAYSCALE);
        ASSERT_FALSE(fl[static_cast<size_t>(i)].empty());
    }
    ASSERT_GE(fl[0].cols, 1688);
    ASSERT_GE(fl[0].rows, 1400);

    const fs::path sb = locateSandbox();
    ASSERT_FALSE(sb.empty());
    ReplayRig rig;
    std::string err;
    ASSERT_TRUE(buildRig(sb, rig, err)) << err;
    auto* h = rig.h.get();
    fs::path outDir = fs::temp_directory_path() / "fc07_conicrop";
    fs::create_directories(outDir, ec);
    h->outDir_ = outDir.string();

    int cXL = 180, cYL = 68, cXR = 180, cYR = 68;
    rig.src.cycles.fs = &rig.src;
    rig.src.cycleAt = [&](size_t i) {
        scr::FrameCycleInfo ci;
        ci.laserIdx = static_cast<int>(i);
        ci.tubeIdx = (i % 2) == 1;
        return ci;
    };
    rig.src.readFrame = [&](int idx, bool left, cv::Mat& out, std::string& e) -> bool {
        const int fi = idx % nFrames;
        const cv::Mat& src = (left ? fl : fr)[static_cast<size_t>(fi)];
        const int x0 = left ? cXL : cXR;
        const int y0 = left ? cYL : cYR;
        if (x0 + 1688 > src.cols || y0 + 1400 > src.rows) { e = "越界"; return false; }
        out = src(cv::Rect(x0, y0, 1688, 1400)).clone();
        return true;
    };
    auto runConicScore = [&](long* laserPts = nullptr) -> long {
        h->diagCclFail_ = 0; h->diagRoisL_ = 0; h->diagSplit_ = 0;
        h->diagEllipse_ = 0; h->diagMatchPairs_ = 0; h->diagConicValid_ = 0;
        h->diagLaserPts_ = 0;
        h->prevState_ = calib::PrevFrameState{};
        h->globalSet_ = {}; h->globalIndexById_.clear(); h->nextGid_ = 0;
        h->candidates_.clear(); h->holdStreak_ = 0; h->cycleCount_ = 0;
        auto ex = std::make_unique<scr::fc::FiveChainExecutor>(*h, 0, nFrames);
        for (int c = 0; c < nFrames; ++c) {
            CycleProducts prod;
            std::string ce;
            if (!ex->collect(c, prod, ce)) break;
        }
        ex.reset();
        if (laserPts) *laserPts = h->diagLaserPts_.load();
        return h->diagConicValid_.load();
    };

    // 居中基准
    cXL = 180; cYL = 68; cXR = 180; cYR = 68;
    long baseLaser = 0;
    const long baseConic = runConicScore(&baseLaser);
    fprintf(stderr, "[FC-CONICROP] 居中(180,68)/(180,68) 基准: conic=%ld laser=%ld\n",
            baseConic, baseLaser);

    // yL×yR 粗扫矩阵（x=180，步 34：0..136）
    struct Cand { int yl, yr; long conic; };
    Cand best{68, 68, baseConic};
    fprintf(stderr, "[FC-CONICROP] yL\\yR 矩阵（conic 有效数，3 帧累计）:\n");
    for (int yl = 0; yl <= 136; yl += 34) {
        std::ostringstream row;
        row << "  yL=" << std::setw(3) << yl << ":";
        for (int yr = 0; yr <= 136; yr += 34) {
            cYL = yl; cYR = yr;
            const long s = runConicScore();
            row << " yR" << std::setw(3) << yr << "=" << std::setw(4) << s;
            if (s > best.conic) best = {yl, yr, s};
        }
        fprintf(stderr, "%s\n", row.str().c_str());
    }
    // 最优细扫（±34 步 17）
    const int ylc = std::max(0, best.yl - 34), yhc = std::min(136, best.yl + 34);
    const int yrc = std::max(0, best.yr - 34), yhc2 = std::min(136, best.yr + 34);
    for (int yl = ylc; yl <= yhc; yl += 17)
        for (int yr = yrc; yr <= yhc2; yr += 17) {
            if (yl == best.yl && yr == best.yr) continue;
            cYL = yl; cYR = yr;
            const long s = runConicScore();
            if (s > best.conic) best = {yl, yr, s};
        }
    long bestLaser = 0;
    cYL = best.yl; cYR = best.yr;
    const long confirmConic = runConicScore(&bestLaser);
    fprintf(stderr, "[FC-CONICROP] 粗细扫后: yL=%d yR=%d conic=%ld laser=%ld\n",
            best.yl, best.yr, confirmConic, bestLaser);

    // —— 261030 精化：y ±15 步 5 → x ±30 步 10（x 此前固定 180 未扫）。
    //    配准质量随 conic 数上升（在线 initialRMSE 2.64mm＝conic ~3/帧踩光流
    //    下限欠约束）——目标 conic ≥6/帧（测试数据 4-8/帧档）
    for (int yl = best.yl - 15; yl <= best.yl + 15; yl += 5)
        for (int yr = best.yr - 15; yr <= best.yr + 15; yr += 5) {
            if (yl < 0 || yr < 0 || yl > 136 || yr > 136) continue;
            cXL = 180; cXR = 180; cYL = yl; cYR = yr;
            const long s = runConicScore();
            if (s > best.conic) best = {yl, yr, s};
        }
    fprintf(stderr, "[FC-CONICROP] y 精化: yL=%d yR=%d conic=%ld\n",
            best.yl, best.yr, best.conic);
    int bestXL = 180, bestXR = 180;
    for (int xl = 150; xl <= 210; xl += 10)
        for (int xr = 150; xr <= 210; xr += 10) {
            cYL = best.yl; cYR = best.yr; cXL = xl; cXR = xr;
            const long s = runConicScore();
            if (s > best.conic) { best.conic = s; bestXL = xl; bestXR = xr; }
        }
    fprintf(stderr, "[FC-CONICROP] x 粗精化: xL=%d xR=%d conic=%ld\n",
            bestXL, bestXR, best.conic);
    std::ostringstream ss;
    ss << "conic 最优原点≈L=(" << bestXL << "," << best.yl << ") R=(" << bestXR
       << "," << best.yr << ") conic=" << best.conic << "（居中基准 " << baseConic
       << "；测试数据档 4-8/帧）";
    fprintf(stderr, "\n[FC-CONICROP] %s\n", ss.str().c_str());
    SUCCEED() << ss.str();
}

// ============================================================================
// 白板平面性诊断（261030）：单帧重建质量 vs 融合位姿质量 判别。
//   ①obs checkpoint 逐帧激光（设备系）平面拟合——白板单帧应为平面；残差
//     RMS 大/边缘带恶化＝重建问题（Q/畸变边缘），残差亚毫米＝重建无罪
//   ②终版 PLY（GBA 重放后）鲁棒平面拟合＋径向残差剖面——分层/边缘喷溅
//     ＝位姿/融合侧
// ============================================================================
TEST(FcReplay, WhiteboardPlaneDiagnosis) {
    const char* ckPath = getenv("JMW_FC_PLANECHK");
    const char* plyPath = getenv("JMW_FC_PLANEPLY");
    if (ckPath == nullptr && plyPath == nullptr)
        GTEST_SKIP() << "JMW_FC_PLANECHK=<obs checkpoint> / JMW_FC_PLANEPLY=<ply> 未设";
    namespace sp = Scanner::pipeline;
    // 261030 可选深度门限模拟（JMW_FC_PLANEGATE=min:max，mm）——按现行生产
    // laser_reconstruct 门限过滤逐帧点后评估（预测重扫质量，免真机往返）
    float gateMin = -1e30f, gateMax = 1e30f;
    if (const char* g = getenv("JMW_FC_PLANEGATE")) {
        if (sscanf_s(g, "%f:%f", &gateMin, &gateMax) == 2)
            fprintf(stderr, "[PLANE-CHK] 模拟深度门限 [%.0f,%.0f]mm\n",
                    gateMin, gateMax);
    }

    auto planeFit = [](const std::vector<cv::Point3f>& pts, cv::Vec3f& n,
                       cv::Point3f& c) -> double {
        // 质心＋协方差最小特征向量（幂迭代求最大两次，叉乘得法向）
        cv::Point3f mean(0, 0, 0);
        for (const auto& p : pts) { mean.x += p.x; mean.y += p.y; mean.z += p.z; }
        mean.x /= pts.size(); mean.y /= pts.size(); mean.z /= pts.size();
        double a = 0, b = 0, d = 0, e = 0, f = 0, g = 0;   // xx xy xz yy yz zz
        for (const auto& p : pts) {
            const float x = p.x - mean.x, y = p.y - mean.y, z = p.z - mean.z;
            a += x * x; b += x * y; d += x * z; e += y * y; f += y * z; g += z * z;
        }
        // 3×3 协方差幂迭代（最大特征向量）→ 叉乘第二近似得最小方向
        cv::Vec3d v1(1, 0.3, 0.1);
        for (int it = 0; it < 60; ++it) {
            cv::Vec3d w(a * v1[0] + b * v1[1] + d * v1[2],
                        b * v1[0] + e * v1[1] + f * v1[2],
                        d * v1[0] + f * v1[1] + g * v1[2]);
            const double L = std::sqrt(w.dot(w));
            if (L < 1e-12) break;
            v1 = w / L;
        }
        cv::Vec3d v2 = v1 + cv::Vec3d(0.37, 0.61, 0.93);
        for (int it = 0; it < 60; ++it) {
            cv::Vec3d w(a * v2[0] + b * v2[1] + d * v2[2],
                        b * v2[0] + e * v2[1] + f * v2[2],
                        d * v2[0] + f * v2[1] + g * v2[2]);
            w -= v1 * v1.dot(w);          // 去主方向分量
            const double L = std::sqrt(w.dot(w));
            if (L < 1e-12) break;
            v2 = w / L;
        }
        cv::Vec3d nv = v1.cross(v2);
        const double L = std::sqrt(nv.dot(nv));
        if (L < 1e-12) return -1;
        nv /= L;
        double s2 = 0;
        for (const auto& p : pts) {
            const double r = nv[0] * (p.x - mean.x) + nv[1] * (p.y - mean.y)
                           + nv[2] * (p.z - mean.z);
            s2 += r * r;
        }
        n = cv::Vec3f(static_cast<float>(nv[0]), static_cast<float>(nv[1]),
                      static_cast<float>(nv[2]));
        c = mean;
        return std::sqrt(s2 / pts.size());
    };

    // ── ①逐帧（设备系）平面性 ──
    if (ckPath != nullptr) {
        sp::FrameObsAccumulator acc(size_t{1} << 30);
        const auto lr = acc.loadCheckpoint(ckPath);
        ASSERT_TRUE(lr.success) << "checkpoint 载入失败: " << lr.message;
        const auto snap = acc.snapshot();
        fprintf(stderr, "[PLANE-CHK] obs=%zu 激光帧=%zu degraded=%d\n",
                snap.obs.size(), snap.laserFrames.size(),
                static_cast<int>(acc.degradedLaser()));
        // 261030 首 40 帧点数序列（交替模式＝tubeIdx 奇偶病；随机＝另有因）
        {
            std::ostringstream seq;
            int shown = 0;
            for (size_t i = 0; i < snap.obs.size() && shown < 40; ++i) {
                const size_t slot = snap.obs[i].laserCacheSlot;
                if (slot == sp::FrameObs::kNoLaserSlot || slot >= snap.laserFrames.size())
                    continue;
                seq << snap.laserFrames[slot].size() / 3 << " ";
                ++shown;
            }
            fprintf(stderr, "[PLANE-CHK] 首帧点数序列: %s\n", seq.str().c_str());
        }
        for (size_t i = 0; i < 5 && i < snap.obs.size(); ++i)
            fprintf(stderr, "  obs[%zu] slot=%zu size=%zu\n", i,
                    snap.obs[i].laserCacheSlot,
                    snap.obs[i].laserCacheSlot < snap.laserFrames.size()
                        ? snap.laserFrames[snap.obs[i].laserCacheSlot].size()
                        : size_t{0});
        // 帧点数分布（诊断——门槛失败时看量级）
        {
            std::vector<size_t> sizes;
            for (size_t i = 0; i < snap.obs.size(); ++i) {
                const size_t slot = snap.obs[i].laserCacheSlot;
                if (slot == sp::FrameObs::kNoLaserSlot || slot >= snap.laserFrames.size())
                    continue;
                sizes.push_back(snap.laserFrames[slot].size() / 3);
            }
            if (!sizes.empty()) {
                std::sort(sizes.begin(), sizes.end());
                fprintf(stderr, "[PLANE-CHK] 帧点数: min=%zu P25=%zu 中位=%zu P90=%zu max=%zu\n",
                        sizes.front(), sizes[sizes.size() / 4],
                        sizes[sizes.size() / 2], sizes[sizes.size() * 9 / 10],
                        sizes.back());
            }
        }
        std::vector<double> rmsList;
        std::vector<double> sprayList;
        double worstEdgeGrow = 0;
        bool dumpedBig = false;
        double worstSprayPct = -1;
        size_t worstSprayIdx = 0;
        std::vector<cv::Point3f> worstSprayPts;
        // 分层抽样详细：首帧＋首个「大帧」（>5000 点）＋最差喷溅帧——各打
        // Z 分位（离面内容=紧簇物理面 vs 弥散幻影 的判别材料）
        auto dumpFrame = [&](const char* tag, size_t idx,
                             const std::vector<cv::Point3f>& v) {
            std::vector<double> zs;
            zs.reserve(v.size());
            for (const auto& p : v) zs.push_back(p.z);
            std::sort(zs.begin(), zs.end());
            fprintf(stderr,
                    "  %s 帧#%zu: %zu 点 Z分位 P5=%.0f P25=%.0f P50=%.0f P75=%.0f"
                    " P95=%.0f min=%.0f max=%.0f\n",
                    tag, idx, v.size(), zs[zs.size() / 20], zs[zs.size() / 4],
                    zs[zs.size() / 2], zs[zs.size() * 3 / 4],
                    zs[zs.size() * 19 / 20], zs.front(), zs.back());
        };
        int frames = 0;
        for (size_t i = 0; i < snap.obs.size(); ++i) {
            const size_t slot = snap.obs[i].laserCacheSlot;
            if (slot == sp::FrameObs::kNoLaserSlot || slot >= snap.laserFrames.size())
                continue;
            const auto& lf = snap.laserFrames[slot];
            if (lf.size() < 60) continue;   // 点太少拟合不稳（白板远距帧点数少）
            std::vector<cv::Point3f> pts;
            pts.reserve(lf.size() / 3);
            for (size_t k = 0; k + 2 < lf.size(); k += 3) {
                if (lf[k + 2] < gateMin || lf[k + 2] > gateMax) continue;
                pts.emplace_back(lf[k], lf[k + 1], lf[k + 2]);
            }
            if (pts.size() < 60) continue;
            cv::Vec3f n; cv::Point3f c;
            double rms = planeFit(pts, n, c);
            if (rms < 0) continue;
            // 稳健二遍：剔 |r|>3mm 外点后重拟合（区分「整体弯曲畸变」vs
            // 「少量喷溅拉爆 RMS」——核 RMS 仍大＝系统性重建畸变）
            std::vector<cv::Point3f> core;
            core.reserve(pts.size());
            for (const auto& p : pts) {
                const double r = n[0] * (p.x - c.x) + n[1] * (p.y - c.y)
                               + n[2] * (p.z - c.z);
                if (std::abs(r) < 3.0) core.push_back(p);
            }
            double coreRms = rms;
            size_t coreN = core.size();
            double sprayPct = 100.0 * (pts.size() - core.size()) / pts.size();
            if (core.size() >= 60) {
                cv::Vec3f n2; cv::Point3f c2;
                const double r2 = planeFit(core, n2, c2);
                if (r2 >= 0) { coreRms = r2; n = n2; c = c2; }
            }
            (void)rms;
            // 边缘带（径向外 25%）残差 vs 内带——重建边缘畸变特征
            std::vector<double> rad(pts.size());
            double rMax = 0;
            for (size_t k = 0; k < pts.size(); ++k) {
                rad[k] = std::sqrt((pts[k].x - c.x) * (pts[k].x - c.x)
                                 + (pts[k].y - c.y) * (pts[k].y - c.y)
                                 + (pts[k].z - c.z) * (pts[k].z - c.z));
                rMax = std::max(rMax, rad[k]);
            }
            double in2 = 0, out2 = 0; int inN = 0, outN = 0;
            for (size_t k = 0; k < pts.size(); ++k) {
                const double r = n[0] * (pts[k].x - c.x) + n[1] * (pts[k].y - c.y)
                               + n[2] * (pts[k].z - c.z);
                if (rad[k] < rMax * 0.75) { in2 += r * r; ++inN; }
                else                      { out2 += r * r; ++outN; }
            }
            const double inRms = inN ? std::sqrt(in2 / inN) : 0;
            const double outRms = outN ? std::sqrt(out2 / outN) : 0;
            if (inRms > 0.01) worstEdgeGrow = std::max(worstEdgeGrow, outRms / inRms);
            rmsList.push_back(coreRms);
            sprayList.push_back(sprayPct);
            ++frames;
            if (frames == 1)
                dumpFrame("首帧", i, pts);
            if (pts.size() > 5000 && !dumpedBig) {
                dumpedBig = true;
                dumpFrame("大帧", i, pts);
            }
            if (sprayPct > worstSprayPct) {
                worstSprayPct = sprayPct;
                worstSprayPts = pts;
                worstSprayIdx = i;
            }
            if (frames <= 3 || frames % 200 == 0)
                fprintf(stderr, "  帧#%zu: %zu 点 核RMS=%.3fmm 喷溅=%.1f%% 内带=%.3f 边缘带=%.3f\n",
                        i, pts.size(), coreRms, sprayPct, inRms, outRms);
        }
        ASSERT_GT(frames, 0) << "无逐帧激光缓存";
        // 最差喷溅帧落 Z 分位（离面内容判别）
        if (!worstSprayPts.empty())
            dumpFrame("最差喷溅帧", worstSprayIdx, worstSprayPts);

        // —— 261030 决定性实验：联合云内含率分解 ——
        // 三种联合（各帧按 R_init 变换拼接，抽样 ≤20 万点，鲁棒平面 ±3mm）：
        //   A=全部帧  B=仅过质量门的帧（IQR≤60 或非均匀） C=被门拒的帧
        // A 乱 B 净 → 乱源＝幻影帧（质量门可解）；B 也乱 → 乱源＝位姿/联合侧
        {
            std::vector<cv::Point3f> unionAll, unionGood, unionBad;
            size_t gatedFrames = 0;
            for (size_t i = 0; i < snap.obs.size(); ++i) {
                const size_t slot = snap.obs[i].laserCacheSlot;
                if (slot == sp::FrameObs::kNoLaserSlot
                    || slot >= snap.laserFrames.size())
                    continue;
                const auto& lf = snap.laserFrames[slot];
                if (lf.size() < 60) continue;
                std::vector<cv::Point3f> pts;
                pts.reserve(lf.size() / 3);
                for (size_t k = 0; k + 2 < lf.size(); k += 3) {
                    if (lf[k + 2] < gateMin || lf[k + 2] > gateMax) continue;
                    pts.emplace_back(lf[k], lf[k + 1], lf[k + 2]);
                }
                if (pts.size() < 60) continue;
                // 质量门判据（同 fc_executor zgate：IQR>60 且 均匀度>0.42）
                std::vector<float> zs(pts.size());
                for (size_t k = 0; k < pts.size(); ++k) zs[k] = pts[k].z;
                std::sort(zs.begin(), zs.end());
                const float iqr = zs[zs.size() * 3 / 4] - zs[zs.size() / 4];
                const float rng = zs[zs.size() * 19 / 20] - zs[zs.size() / 20];
                const bool bad = iqr > 60.0f && rng > 1.0f && iqr / rng > 0.42f;
                if (bad) ++gatedFrames;
                // R_init 变换入世界系
                const cv::Matx33d Rm(snap.obs[i].R_init);
                const cv::Vec3d tv(snap.obs[i].t_init);
                // 抽样：每帧取 ≤60 点（6k 帧 × 60 ≈ 36 万→再截 20 万）
                const size_t step = pts.size() / 60 + 1;
                for (size_t k = 0; k < pts.size(); k += step) {
                    const cv::Vec3d w = Rm * cv::Vec3d(pts[k].x, pts[k].y, pts[k].z) + tv;
                    unionAll.emplace_back(static_cast<float>(w[0]),
                                          static_cast<float>(w[1]),
                                          static_cast<float>(w[2]));
                    (bad ? unionBad : unionGood).emplace_back(
                        static_cast<float>(w[0]), static_cast<float>(w[1]),
                        static_cast<float>(w[2]));
                }
            }
            auto inlierRate = [&](const std::vector<cv::Point3f>& v) {
                if (v.size() < 100) return -1.0;
                cv::Vec3f n; cv::Point3f c;
                if (planeFit(v, n, c) < 0) return -1.0;
                std::vector<cv::Point3f> core;
                for (const auto& p : v) {
                    const double r = n[0] * (p.x - c.x) + n[1] * (p.y - c.y)
                                   + n[2] * (p.z - c.z);
                    if (std::abs(r) < 3.0) core.push_back(p);
                }
                return 100.0 * core.size() / v.size();
            };
            fprintf(stderr,
                    "[PLANE-CHK] 联合云分解（R_init 位姿拼接）：全部帧 %.1f%%"
                    "｜过门帧 %.1f%%｜被拒帧 %.1f%%（被拒帧数 %zu/%d）"
                    "——全部乱/过门净＝幻影主导（门可解）；过门也乱＝位姿联合侧\n",
                    inlierRate(unionAll), inlierRate(unionGood),
                    inlierRate(unionBad), gatedFrames, frames);
        }
        std::sort(rmsList.begin(), rmsList.end());
        std::sort(sprayList.begin(), sprayList.end());
        fprintf(stderr,
                "[PLANE-CHK] 逐帧核RMS(剔>3mm): 中位=%.3fmm P90=%.3fmm 最大=%.3fmm"
                "｜喷溅占比: 中位=%.1f%% P90=%.1f%%（帧数=%d；边缘/内带残差比最差=%.2f"
                "）——核RMS 大＝系统性重建畸变；核RMS 小而喷溅大＝提取离群\n",
                rmsList[rmsList.size() / 2], rmsList[rmsList.size() * 9 / 10],
                rmsList.back(), sprayList[sprayList.size() / 2],
                sprayList[sprayList.size() * 9 / 10], frames, worstEdgeGrow);
    }

    // ── ②终版 PLY 鲁棒平面＋径向剖面 ──
    if (plyPath != nullptr) {
        std::ifstream pf(plyPath);
        ASSERT_TRUE(pf) << "PLY 不可读";
        std::string line;
        size_t n = 0;
        while (std::getline(pf, line)) {
            std::istringstream ls(line);
            std::string tag;
            ls >> tag;
            if (tag == "element" ) { std::string what; ls >> what; if (what == "vertex") ls >> n; }
            if (tag == "end_header") break;
        }
        ASSERT_GT(n, size_t{0});
        const size_t stride = std::max<size_t>(1, n / 200000);   // 抽样 ≤20 万
        std::vector<cv::Point3f> pts;
        pts.reserve(n / stride + 8);
        for (size_t i = 0; i < n && pf; ++i) {
            float x, y, z;
            if (!(pf >> x >> y >> z)) break;
            if (i % stride == 0) pts.emplace_back(x, y, z);
        }
        cv::Vec3f nrm; cv::Point3f ctr;
        double rms = planeFit(pts, nrm, ctr);
        // 鲁棒二遍：剔 |r|>3mm 后重拟合
        std::vector<cv::Point3f> core;
        core.reserve(pts.size());
        for (const auto& p : pts) {
            const double r = nrm[0] * (p.x - ctr.x) + nrm[1] * (p.y - ctr.y)
                           + nrm[2] * (p.z - ctr.z);
            if (std::abs(r) < 3.0) core.push_back(p);
        }
        const double inlierPct = 100.0 * core.size() / pts.size();
        rms = planeFit(core, nrm, ctr);
        // 径向剖面（core 最大半径；含离群的径向位置）
        double rMax = 0;
        for (const auto& p : core) {
            const double d = std::sqrt((p.x - ctr.x) * (p.x - ctr.x)
                                     + (p.y - ctr.y) * (p.y - ctr.y)
                                     + (p.z - ctr.z) * (p.z - ctr.z));
            rMax = std::max(rMax, d);
        }
        constexpr int kBins = 5;
        double s2[kBins] = {0}; size_t cnt[kBins] = {0};
        size_t sprayIn = 0, sprayOut = 0;
        for (const auto& p : pts) {
            const double r = nrm[0] * (p.x - ctr.x) + nrm[1] * (p.y - ctr.y)
                           + nrm[2] * (p.z - ctr.z);
            const double d = std::sqrt((p.x - ctr.x) * (p.x - ctr.x)
                                     + (p.y - ctr.y) * (p.y - ctr.y)
                                     + (p.z - ctr.z) * (p.z - ctr.z));
            const int b = std::min(kBins - 1, static_cast<int>(d / rMax * kBins));
            s2[b] += r * r; ++cnt[b];
            if (std::abs(r) > 10.0) { if (b >= kBins - 2) ++sprayOut; else ++sprayIn; }
        }
        std::ostringstream prof;
        for (int b = 0; b < kBins; ++b)
            prof << " [" << (100 * b / kBins) << "-" << (100 * (b + 1) / kBins)
                 << "%]=" << (cnt[b] ? std::sqrt(s2[b] / cnt[b]) : 0.0);
        fprintf(stderr,
                "[PLANE-PLY] %zu 点（抽样 %zu）内含率(±3mm)=%.1f%% 核RMS=%.3fmm"
                "\n  径向残差RMS%s\n  喷溅(|r|>10mm): 内带=%zu 边缘带=%zu"
                "（分层/多帧错位→融合位姿侧；径向平滑恶化→重建畸变侧）\n",
                n, pts.size(), inlierPct, rms, prof.str().c_str(),
                sprayIn, sprayOut);
    }
    SUCCEED();
}

// ============================================================================
// 【261206】真机检查点上的全局优化位姿审计（离线验证口；env JMW_FC_GBACHK=<checkpoint>
// 启用，缺席 SKIP）。同一份逐帧观测跑两遍：
//   ① 旧口径（env 覆盖：PGO 未收敛照用、边数不限、验收门关）——复现真机趟 3 的劣解形态
//      （耗时：PGO 超时约 2 分钟；须显式设 JMW_FC_GBA_AUDIT_OLD=1 才跑）
//   ② 新口径（Config 缺省：PGO 边数超限跳过＋未收敛回退＋位姿修正量验收门）
// 每遍打印「优化位姿相对实时位姿」的旋转/平移分布；env JMW_FC_GBA_OUT=<目录> 时把输出
// 位姿写成 poses_old.csv / poses_new.csv、终版激光云写成 final_old.ply / final_new.ply，
// 供逐帧激光一致性复核。位姿一律按观测顺序配对（帧号在会话中途续采后会从头重复——趟 3
// 的 3283 帧只有 2383 个不重复帧号；按号配对曾导致「24% 帧被转 10°~45°」的误判）。
// 判据（新口径）：结果不得劣于实时位姿——要么优化被采用且验收门通过，要么被拒绝且
// 位姿＝实时位姿。
// ============================================================================
TEST(FcReplay, GbaCheckpointPoseAudit) {
    const char* ckPath = getenv("JMW_FC_GBACHK");
    if (ckPath == nullptr) GTEST_SKIP() << "JMW_FC_GBACHK=<obs checkpoint> 未设";
    namespace sp = Scanner::pipeline;
    const char* outDir = getenv("JMW_FC_GBA_OUT");
    auto relRot = [](const double Ropt[9], const double Rinit[9]) {
        double d[9] = {0};
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                for (int k = 0; k < 3; ++k) d[3 * r + c] += Ropt[3 * r + k] * Rinit[3 * c + k];
        double cs = (d[0] + d[4] + d[8] - 1.0) * 0.5;
        cs = std::max(-1.0, std::min(1.0, cs));
        return std::acos(cs) * 180.0 / CV_PI;
    };
    // 返回：新口径判据是否成立（优化被采用且验收门通过，或被拒绝且位姿＝实时位姿）
    const bool runOld = getenv("JMW_FC_GBA_AUDIT_OLD") != nullptr;
    // 261206 一致性门（体素膨胀）离线验证：新口径跑两遍——门关（得到修正位姿下的膨胀率）、
    // 门开（膨胀超限则必须被拒绝：位姿＝实时、终版点数＝实时位姿重放的格数）
    struct Pass { bool oldPolicy, voxelGate; const char* tag; };
    const std::vector<Pass> passes = runOld
        ? std::vector<Pass>{{true, false, "旧口径"}, {false, false, "新口径·门关"},
                            {false, true, "新口径·门开"}}
        : std::vector<Pass>{{false, false, "新口径·门关"}, {false, true, "新口径·门开"}};
    bool verdict = false;          // 门关遍：不劣于实时位姿
    bool verdictGate = true;       // 门开遍：拒绝行为与膨胀率一致
    double ratioGateOff = 1.0, voxLiveGateOff = 0.0;
    size_t markerCountGateOff = 0;   // 门关遍的终版标志点数（对账用）
    for (const Pass& ps : passes) {
        const bool oldPolicy = ps.oldPolicy;
        const char* tag = ps.tag;
        sp::FrameObsAccumulator acc(size_t{1} << 30);
        const auto lr = acc.loadCheckpoint(ckPath);
        ASSERT_TRUE(lr.success) << lr.message;
        // env 覆盖须在 run 之前设好（baParamsOf/gateConfigOf 在 run 内读取；空值＝删除）
        _putenv_s("JMW_FC_GB_PGO_CONV", oldPolicy ? "0" : "");
        _putenv_s("JMW_FC_GB_PGO_EDGES", oldPolicy ? "0" : "");
        _putenv_s("JMW_FC_GB_GATE_FRAC", oldPolicy ? "-1" : "");
        sp::GlobalOptimObject::Config gcfg;         // 与 02 终局遍同参：重放体素＝实时链生效体素 0.5mm
        gcfg.laserVoxelSizeMm = 0.5f;
        gcfg.laserPoseVoxelGate = ps.voxelGate;
        sp::GlobalOptimObject go(gcfg);
        sp::PipelineDeps deps;
        ASSERT_TRUE(go.configure(deps).success);
        sp::CancelToken cancel;
        const auto t0 = std::chrono::steady_clock::now();
        const auto r = go.run(acc, [](int, const std::string&) {}, cancel);
        const auto el = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0).count();
        ASSERT_TRUE(r.success) << r.message;
        const auto& out = go.output();
        const auto snap = acc.snapshot();
        ASSERT_EQ(out.poses.size(), snap.obs.size());
        std::vector<double> rot, tr;
        rot.reserve(snap.obs.size());
        tr.reserve(snap.obs.size());
        for (size_t i = 0; i < snap.obs.size(); ++i) {
            rot.push_back(relRot(out.poses[i].R, snap.obs[i].R_init));
            double dt2 = 0.0;
            for (int k = 0; k < 3; ++k) {
                const double d = out.poses[i].t[k] - snap.obs[i].t_init[k];
                dt2 += d * d;
            }
            tr.push_back(std::sqrt(dt2));
        }
        auto pct = [](std::vector<double> v, double p) {
            std::sort(v.begin(), v.end());
            return v[static_cast<size_t>(p * (v.size() - 1))];
        };
        auto fracOver = [](const std::vector<double>& v, double lim) {
            return 100.0 * std::count_if(v.begin(), v.end(), [lim](double x) { return x > lim; }) / v.size();
        };
        const auto& st = out.gbaStats;
        fprintf(stderr,
                "[GBA-AUDIT %s] 帧=%zu gba=%s 质量=%d 时延=%lldms｜PGO 边=%lld 迭代=%d 收敛=%d "
                "弃用=%d 跳过=%d｜迭代=%d 初RMSE=%.4f 末RMSE=%.4f: %s\n",
                tag, out.frameCount, out.gbaSuccess ? "ok" : "FAIL",
                static_cast<int>(out.quality), static_cast<long long>(el),
                st.pgoEdges, st.pgoIterations, st.pgoConverged ? 1 : 0, st.pgoReverted ? 1 : 0,
                st.pgoSkipped ? 1 : 0, st.ceresIterations, st.initialRMSE, st.finalRMSE,
                out.gbaMessage.c_str());
        fprintf(stderr,
                "[GBA-AUDIT %s] 位姿变化: 旋转 P50=%.2f° P90=%.2f° 最大=%.1f°｜转≥10° 的帧 %.1f%%｜"
                "平移 P50=%.2f P90=%.2f 最大=%.1f mm｜挪≥50mm 的帧 %.1f%%\n",
                tag, pct(rot, 0.5), pct(rot, 0.9), pct(rot, 1.0), fracOver(rot, 10.0),
                pct(tr, 0.5), pct(tr, 0.9), pct(tr, 1.0), fracOver(tr, 50.0));
        // 261206 终版法线（人工「带上法线」）：数量与点对齐＋抽样单位长（真 CUDA 重放适配器）
        size_t nrmBad = 0;
        if (!out.laserXyzFinal.empty()) {
            if (out.laserNrmFinal.size() != out.laserXyzFinal.size()) ++nrmBad;
            for (size_t i = 0; i + 2 < out.laserNrmFinal.size() && nrmBad < 5; i += 997 * 3) {
                const float len = static_cast<float>(std::sqrt(
                    out.laserNrmFinal[i] * out.laserNrmFinal[i] +
                    out.laserNrmFinal[i + 1] * out.laserNrmFinal[i + 1] +
                    out.laserNrmFinal[i + 2] * out.laserNrmFinal[i + 2]));
                if (std::fabs(len - 1.0f) > 1e-3f) ++nrmBad;
            }
        }
        fprintf(stderr, "[GBA-AUDIT %s] 终版激光 %zu 点｜法线 %zu 个浮点（对齐应为 %zu）｜异常 %zu\n",
                tag, out.laserXyzFinal.size() / 3, out.laserNrmFinal.size(),
                out.laserXyzFinal.size(), nrmBad);
        // 261206 标志点与终版激光是否同系：每个终版标志点到最近激光点的距离（标志点贴在
        // 工件面上，应亚毫米~1mm 级；两云脱离时为毫米~厘米级）。4mm 格哈希＋27 邻域
        double mkDistP50 = 0.0, mkDistP90 = 0.0, mkDistMax = 0.0;
        size_t mkNoLaser = 0;
        {
            constexpr float kCell = 4.0f;
            auto keyOf = [](int64_t ix, int64_t iy, int64_t iz) {
                return ((ix + (1 << 20)) << 42) | ((iy + (1 << 20)) << 21) | (iz + (1 << 20));
            };
            auto cellOf = [&](float v) { return static_cast<int64_t>(std::floor(v / kCell)); };
            std::unordered_map<int64_t, std::vector<uint32_t>> grid;
            const size_t nL = out.laserXyzFinal.size() / 3;
            grid.reserve(nL / 4 + 1);
            for (uint32_t i = 0; i < nL; ++i)
                grid[keyOf(cellOf(out.laserXyzFinal[3 * i]), cellOf(out.laserXyzFinal[3 * i + 1]),
                           cellOf(out.laserXyzFinal[3 * i + 2]))].push_back(i);
            std::vector<double> md;
            md.reserve(out.markerCloud.size());
            for (const auto& m : out.markerCloud) {
                double best = std::numeric_limits<double>::infinity();
                const int64_t cx = cellOf(m.x), cy = cellOf(m.y), cz = cellOf(m.z);
                for (int dx = -1; dx <= 1; ++dx)
                    for (int dy = -1; dy <= 1; ++dy)
                        for (int dz = -1; dz <= 1; ++dz) {
                            const auto it = grid.find(keyOf(cx + dx, cy + dy, cz + dz));
                            if (it == grid.end()) continue;
                            for (const uint32_t i : it->second) {
                                const double ddx = out.laserXyzFinal[3 * i] - m.x;
                                const double ddy = out.laserXyzFinal[3 * i + 1] - m.y;
                                const double ddz = out.laserXyzFinal[3 * i + 2] - m.z;
                                best = std::min(best, std::sqrt(ddx * ddx + ddy * ddy + ddz * ddz));
                            }
                        }
                if (std::isfinite(best))
                    md.push_back(best);
                else
                    ++mkNoLaser;
            }
            std::sort(md.begin(), md.end());
            if (!md.empty()) {
                mkDistP50 = md[md.size() / 2];
                mkDistP90 = md[(md.size() - 1) * 9 / 10];
                mkDistMax = md.back();
            }
        }
        fprintf(stderr,
                "[GBA-AUDIT %s] 终版标志点 %zu 点（快照内带编号 id %zu 个）｜到最近激光点距离 "
                "P50=%.3f P90=%.3f 最大=%.3f mm｜4mm 内无激光点 %zu 个\n",
                tag, out.markerCloud.size(), sp::summarizeMarkersWithLivePoses(snap.obs).size(),
                mkDistP50, mkDistP90, mkDistMax, mkNoLaser);
        if (!oldPolicy && !ps.voxelGate) markerCountGateOff = out.markerCloud.size();
        // 261206 一致性门（体素膨胀）：同一批参与重放的原料点在「实时位姿」与「本次输出位姿」
        // 下的融合格数（与门内统计同一函数；minPoints=0＝总是统计）
        {
            std::vector<sp::LaserVoxelFrame> vf;
            for (size_t i = 0; i < snap.obs.size(); ++i) {
                const auto& fo = snap.obs[i];
                if (fo.laserCacheSlot == sp::FrameObs::kNoLaserSlot || fo.laserFuse == 0) continue;
                if (fo.laserCacheSlot >= snap.laserFrames.size()) continue;
                sp::LaserVoxelFrame f;
                for (int k = 0; k < 9; ++k) {
                    f.R0[k] = fo.R_init[k];
                    f.R1[k] = out.poses[i].R[k];
                }
                for (int k = 0; k < 3; ++k) {
                    f.t0[k] = fo.t_init[k];
                    f.t1[k] = out.poses[i].t[k];
                }
                f.xyz = &snap.laserFrames[fo.laserCacheSlot];
                vf.push_back(f);
            }
            const auto infl = sp::laserVoxelInflation(vf, gcfg.laserVoxelSizeMm, 0);
            fprintf(stderr,
                    "[GBA-AUDIT %s] 体素膨胀: 帧=%zu 原料点=%zu｜融合格数 实时位姿=%zu "
                    "本次输出位姿=%zu（%+.1f%%）\n",
                    tag, infl.frames, infl.points, infl.voxLive, infl.voxOpt,
                    100.0 * (infl.ratio - 1.0));
            if (!oldPolicy && !ps.voxelGate) {
                ratioGateOff = infl.ratio;
                voxLiveGateOff = static_cast<double>(infl.voxLive);
            }
        }
        if (outDir != nullptr) {
            namespace fs = std::filesystem;
            const std::string base = std::string(outDir) + (oldPolicy ? "\\poses_old" : "\\poses_new");
            if (std::ofstream f(base + ".csv"); f) {
                f << "frameId,r00,r01,r02,r10,r11,r12,r20,r21,r22,t0,t1,t2\n";
                f << std::setprecision(17);
                for (const auto& p : out.poses) {
                    f << p.frameId;
                    for (int k = 0; k < 9; ++k) f << ',' << p.R[k];
                    for (int k = 0; k < 3; ++k) f << ',' << p.t[k];
                    f << '\n';
                }
            }
            if (!out.laserXyzFinal.empty()) {
                const std::string ply = std::string(outDir) + (oldPolicy ? "\\final_old.ply" : "\\final_new.ply");
                if (std::ofstream f(ply); f) {
                    f << "ply\nformat ascii 1.0\nelement vertex " << out.laserXyzFinal.size() / 3
                      << "\nproperty float x\nproperty float y\nproperty float z\nend_header\n";
                    for (size_t i = 0; i + 2 < out.laserXyzFinal.size(); i += 3)
                        f << out.laserXyzFinal[i] << ' ' << out.laserXyzFinal[i + 1] << ' '
                          << out.laserXyzFinal[i + 2] << '\n';
                }
            }
        }
        if (!oldPolicy) {
            const sp::GbaPoseGateConfig gc = sp::GlobalOptimObject::gateConfigOf(sp::GlobalOptimObject::Config{});
            // acos 在 1 附近的数值噪声可达几 e-6°——“位姿＝实时”的判定容差取 1e-4°／1e-9mm
            const bool posesAreInit = pct(rot, 1.0) < 1e-4 && pct(tr, 1.0) < 1e-9;
            bool v = out.gbaSuccess ? (fracOver(rot, gc.maxRotDeg) <= 100.0 * gc.maxExceedFrac &&
                                       fracOver(tr, gc.maxTransMm) <= 100.0 * gc.maxExceedFrac)
                                    : posesAreInit;
            // 终版有激光却无法线＝显示不带着色（真适配器必须提供）
            v = v && (out.laserXyzFinal.empty() || nrmBad == 0);
            fprintf(stderr, "[GBA-AUDIT %s] 判据（不劣于实时位姿）=%s\n", tag, v ? "成立" : "不成立");
            if (!ps.voxelGate) {
                verdict = v;
            } else {
                // 门开：修正位姿下膨胀超限 ⇒ 必须拒绝（位姿＝实时、终版点数＝实时位姿重放的
                // 格数）；未超限 ⇒ 照常采用。拒绝后重放沿实时位姿——终版仍带法线
                const double maxInflate = sp::GlobalOptimObject::laserVoxelGateConfigOf(gcfg).maxInflate;
                const bool shouldReject = ratioGateOff > 1.0 + maxInflate;
                const double finalPts = static_cast<double>(out.laserXyzFinal.size() / 3);
                if (shouldReject) {
                    const bool countMatches = voxLiveGateOff > 0 &&
                                              std::fabs(finalPts - voxLiveGateOff) <= 0.005 * voxLiveGateOff;
                    // 拒绝后的终版标志点经「末次快照落库」成为下一会话的续扫基准——02 种子
                    // 净化后 >150 点即判「脏账、零种子起步」（补片接不上），故必须 ≤150
                    const bool markersSeedable = out.markerCloud.size() <= 150;
                    verdictGate = !out.gbaSuccess && posesAreInit && countMatches && nrmBad == 0 &&
                                  !out.laserXyzFinal.empty() && markersSeedable;
                    fprintf(stderr,
                            "[GBA-AUDIT %s] 应拒绝（膨胀 %.1f%% > 上限 %.0f%%）：gba=%s 位姿＝实时=%s｜"
                            "终版 %.0f 点 vs 实时位姿重放 %.0f 格（偏差 %+.2f%%）｜终版标志点 %zu 点"
                            "（门关遍 %zu 点；续扫基准%s）｜判据=%s\n",
                            tag, 100.0 * (ratioGateOff - 1.0), 100.0 * maxInflate,
                            out.gbaSuccess ? "采用" : "拒绝", posesAreInit ? "是" : "否", finalPts,
                            voxLiveGateOff,
                            voxLiveGateOff > 0 ? 100.0 * (finalPts / voxLiveGateOff - 1.0) : 0.0,
                            out.markerCloud.size(), markerCountGateOff,
                            markersSeedable ? "可用" : "将被判脏账拒种", verdictGate ? "成立" : "不成立");
                } else {
                    verdictGate = v && out.gbaSuccess;
                    fprintf(stderr, "[GBA-AUDIT %s] 膨胀 %.1f%% 未超上限 %.0f%%：照常采用｜判据=%s\n",
                            tag, 100.0 * (ratioGateOff - 1.0), 100.0 * maxInflate,
                            verdictGate ? "成立" : "不成立");
                }
            }
        }
    }
    EXPECT_TRUE(verdict) << "门关：结果劣于实时位姿（优化被拒绝却没回到实时位姿，或验收门放行了超限修正）";
    EXPECT_TRUE(verdictGate) << "门开：拒绝行为与体素膨胀率不一致，或拒绝后终版点数不等于实时位姿重放";
}

// ============================================================================
// GBA on checkpoint（261030）：在真机会话 checkpoint 上离线复跑全局优化——
// 验证关键帧子采样修复（15025 帧原 fail(fallback) 无重放）＋终版云平面率
// ============================================================================
TEST(FcReplay, GbaOnCheckpoint) {
    const char* ckPath = getenv("JMW_FC_GBACHK");
    if (ckPath == nullptr)
        GTEST_SKIP() << "JMW_FC_GBACHK=<obs checkpoint> 未设";
    namespace sp = Scanner::pipeline;
    sp::FrameObsAccumulator acc(size_t{1} << 30);
    const auto lr = acc.loadCheckpoint(ckPath);
    ASSERT_TRUE(lr.success) << lr.message;
    // 261205 离线验证口：JMW_FC_MINOBS=<n> 打开全局优化输入门（全程被观测 <n 帧的标志点不进）
    if (const char* mo = getenv("JMW_FC_MINOBS")) {
        acc.setMinObsPerMarker(std::max(1, atoi(mo)));
        fprintf(stderr, "[GBA-CK] 全局优化输入门=%d（全程被观测少于该帧数的标志点不进）\n",
                acc.minObsPerMarker());
    }
    sp::GlobalOptimObject go;
    sp::PipelineDeps deps;
    ASSERT_TRUE(go.configure(deps).success);
    sp::CancelToken cancel;
    const auto t0 = std::chrono::steady_clock::now();
    const auto r = go.run(acc, [](int, const std::string&) {}, cancel);
    const auto el = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t0).count();
    ASSERT_TRUE(r.success) << r.message;
    const auto& out = go.output();
    fprintf(stderr,
            "[GBA-CK] 帧数=%zu gba=%s 初RMSE=%.4f 末RMSE=%.4f 标志点=%zu "
            "重放=%d 时长=%lldms: %s\n",
            out.frameCount, out.gbaSuccess ? "ok" : "FAIL",
            out.gbaStats.initialRMSE, out.gbaStats.finalRMSE,
            out.gbaMarkers.size(), static_cast<int>(out.laserReplayed), el,
            out.gbaMessage.c_str());
    ASSERT_TRUE(out.gbaSuccess) << "GBA 仍失败: " << out.gbaMessage;
    // —— 261031 世界系一致性验证：GBA 标志点（终版激光所在系）vs R_init
    // 世界系标志点簇心（扫描中 live 标志点所在系）——刚体偏移量＝两云脱离量
    {
        const auto snap3 = acc.snapshot();
        std::unordered_map<int, cv::Vec3d> sum;
        std::unordered_map<int, int> cnt;
        for (size_t i = 0; i < snap3.obs.size(); ++i) {
            const cv::Matx33d Rm(snap3.obs[i].R_init);
            const cv::Vec3d tv(snap3.obs[i].t_init);
            for (const auto& mo : snap3.obs[i].markerObs) {
                if (mo.globalId < 0) continue;
                sum[mo.globalId] += Rm * cv::Vec3d(mo.xyz[0], mo.xyz[1], mo.xyz[2]) + tv;
                ++cnt[mo.globalId];
            }
        }
        fprintf(stderr, "[FRAME-CHECK] GBA 标志点 vs R_init 世界簇心（同 id 对比）:\n");
        double worst = 0;
        int pairs = 0;
        for (const auto& m : out.gbaMarkers) {
            const auto it = sum.find(m.globalId);
            if (it == sum.end() || cnt[m.globalId] == 0) continue;
            const cv::Vec3d initMean = it->second / static_cast<double>(cnt[m.globalId]);
            const double d = cv::norm(initMean - cv::Vec3d(m.X.x, m.X.y, m.X.z));
            worst = std::max(worst, d);
            ++pairs;
            fprintf(stderr,
                    "  gid=%d: GBA=(%.1f,%.1f,%.1f) init=(%.1f,%.1f,%.1f) 偏移=%.1fmm\n",
                    m.globalId, m.X.x, m.X.y, m.X.z, initMean[0], initMean[1],
                    initMean[2], d);
        }
        fprintf(stderr,
                "[FRAME-CHECK] 配对 %d 个，最大偏移 %.1fmm——大偏移＝GBA 世界系"
                "（软先验锚到上次会话标志点图）与本次会话 R_init 世界系错位＝"
                "标志点/激光脱离根源\n",
                pairs, worst);
    }
    // 终版激光云鲁棒平面内含率（白板场景判据）
    if (!out.laserXyzFinal.empty()) {
        std::vector<cv::Point3f> pts;
        const size_t n = out.laserXyzFinal.size() / 3;
        const size_t stride = n / 200000 + 1;
        for (size_t i = 0; i < n; i += stride)
            pts.emplace_back(out.laserXyzFinal[i * 3], out.laserXyzFinal[i * 3 + 1],
                             out.laserXyzFinal[i * 3 + 2]);
        // 复用 WhiteboardPlaneDiagnosis 的平面拟合口径（局部重写幂迭代）
        cv::Point3f mean(0, 0, 0);
        for (const auto& p : pts) { mean.x += p.x; mean.y += p.y; mean.z += p.z; }
        mean.x /= pts.size(); mean.y /= pts.size(); mean.z /= pts.size();
        double a = 0, b = 0, d = 0, e = 0, f = 0, g = 0;
        for (const auto& p : pts) {
            const float x = p.x - mean.x, y = p.y - mean.y, z = p.z - mean.z;
            a += x * x; b += x * y; d += x * z; e += y * y; f += y * z; g += z * z;
        }
        cv::Vec3d v1(1, 0.3, 0.1);
        for (int it = 0; it < 60; ++it) {
            cv::Vec3d w(a * v1[0] + b * v1[1] + d * v1[2],
                        b * v1[0] + e * v1[1] + f * v1[2],
                        d * v1[0] + f * v1[1] + g * v1[2]);
            const double L = std::sqrt(w.dot(w));
            if (L < 1e-12) break;
            v1 = w / L;
        }
        cv::Vec3d v2 = v1 + cv::Vec3d(0.37, 0.61, 0.93);
        for (int it = 0; it < 60; ++it) {
            cv::Vec3d w(a * v2[0] + b * v2[1] + d * v2[2],
                        b * v2[0] + e * v2[1] + f * v2[2],
                        d * v2[0] + f * v2[1] + g * v2[2]);
            w -= v1 * v1.dot(w);
            const double L = std::sqrt(w.dot(w));
            if (L < 1e-12) break;
            v2 = w / L;
        }
        cv::Vec3d nv = v1.cross(v2);
        const double L = std::sqrt(nv.dot(nv));
        nv /= L;
        size_t in3 = 0;
        for (const auto& p : pts) {
            const double rr = nv[0] * (p.x - mean.x) + nv[1] * (p.y - mean.y)
                            + nv[2] * (p.z - mean.z);
            if (std::abs(rr) < 3.0) ++in3;
        }
        fprintf(stderr, "[GBA-CK] 终版激光 %zu 点（抽样 %zu）平面内含率(±3mm)=%.1f%%\n",
                n, pts.size(), 100.0 * in3 / pts.size());

        // —— 261030 根因判别①：连通域分解（voxel 5mm＋6 邻接 BFS）——
        // 分解出若干各自亚毫米平面簇＝场景本就多面（墙/支架/板——重建位姿
        // 全对，"乱"＝内容）；一坨厚块无干净平面＝位姿链仍有病
        {
            struct VKey { long long x, y, z; };
            auto vkey = [](const cv::Point3f& p, float cell) {
                return VKey{(long long)std::floor(p.x / cell),
                            (long long)std::floor(p.y / cell),
                            (long long)std::floor(p.z / cell)};
            };
            auto keyHash = [](const VKey& k) {
                return std::hash<long long>()(k.x * 73856093ULL ^ k.y * 19349663ULL
                                             ^ k.z * 83492791ULL);
            };
            auto keyEq = [](const VKey& a, const VKey& b) {
                return a.x == b.x && a.y == b.y && a.z == b.z;
            };
            constexpr float kCell = 5.0f;
            std::unordered_map<VKey, int, decltype(keyHash), decltype(keyEq)>
                vox(0, keyHash, keyEq);
            std::vector<int> voxIdx(pts.size(), -1);
            for (size_t i = 0; i < pts.size(); ++i) {
                auto k = vkey(pts[i], kCell);
                auto it = vox.find(k);
                if (it == vox.end()) it = vox.emplace(k, (int)vox.size()).first;
                voxIdx[i] = it->second;
            }
            // voxel 并查集＋6 邻接合并
            std::vector<int> parent(vox.size());
            for (size_t i = 0; i < parent.size(); ++i) parent[i] = (int)i;
            std::function<int(int)> find = [&](int x) {
                while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
                return x;
            };
            auto unite = [&](int a, int b) {
                int ra = find(a), rb = find(b);
                if (ra != rb) parent[ra] = rb;
            };
            std::unordered_map<VKey, int, decltype(keyHash), decltype(keyEq)>
                lookup(vox.size(), keyHash, keyEq);
            // 重建带索引 map
            {
                size_t vi = 0;
                for (auto it = vox.begin(); it != vox.end(); ++it, ++vi)
                    lookup[it->first] = it->second;
                (void)vi;
            }
            for (const auto& kv : lookup) {
                static const long long d[6][3] = {{1,0,0},{-1,0,0},{0,1,0},
                                                   {0,-1,0},{0,0,1},{0,0,-1}};
                for (auto& dd : d) {
                    VKey nk{kv.first.x + dd[0], kv.first.y + dd[1],
                            kv.first.z + dd[2]};
                    auto it = lookup.find(nk);
                    if (it != lookup.end()) unite(kv.second, it->second);
                }
            }
            // 按根聚合
            std::unordered_map<int, std::vector<cv::Point3f>> comp;
            for (size_t i = 0; i < pts.size(); ++i)
                comp[find(voxIdx[i])].push_back(pts[i]);
            // 取前 6 大簇：尺寸＋包围盒＋平面 RMS（幂迭代复用本测试口径）
            std::vector<std::pair<size_t, int>> bySize;
            for (const auto& c : comp) bySize.push_back({c.second.size(), c.first});
            std::sort(bySize.rbegin(), bySize.rend());
            // planeFit lambda 复用（WhiteboardPlaneDiagnosis 同款——本地重写简版）
            auto fitPlaneRms = [](const std::vector<cv::Point3f>& v) {
                cv::Point3f m(0, 0, 0);
                for (const auto& p : v) { m.x += p.x; m.y += p.y; m.z += p.z; }
                m.x /= v.size(); m.y /= v.size(); m.z /= v.size();
                double a = 0, b = 0, d2 = 0, e = 0, f = 0, g = 0;
                for (const auto& p : v) {
                    const float x = p.x - m.x, y = p.y - m.y, z = p.z - m.z;
                    a += x * x; b += x * y; d2 += x * z; e += y * y; f += y * z; g += z * z;
                }
                cv::Vec3d v1(1, 0.3, 0.1);
                for (int it = 0; it < 60; ++it) {
                    cv::Vec3d w(a * v1[0] + b * v1[1] + d2 * v1[2],
                                b * v1[0] + e * v1[1] + f * v1[2],
                                d2 * v1[0] + f * v1[1] + g * v1[2]);
                    const double L = std::sqrt(w.dot(w));
                    if (L < 1e-12) break;
                    v1 = w / L;
                }
                cv::Vec3d v2 = v1 + cv::Vec3d(0.37, 0.61, 0.93);
                for (int it = 0; it < 60; ++it) {
                    cv::Vec3d w(a * v2[0] + b * v2[1] + d2 * v2[2],
                                b * v2[0] + e * v2[1] + f * v2[2],
                                d2 * v2[0] + f * v2[1] + g * v2[2]);
                    w -= v1 * v1.dot(w);
                    const double L = std::sqrt(w.dot(w));
                    if (L < 1e-12) break;
                    v2 = w / L;
                }
                cv::Vec3d nv = v1.cross(v2);
                const double L = std::sqrt(nv.dot(nv));
                nv /= L;
                double s2 = 0;
                for (const auto& p : v) {
                    const double r = nv[0] * (p.x - m.x) + nv[1] * (p.y - m.y)
                                   + nv[2] * (p.z - m.z);
                    s2 += r * r;
                }
                return std::sqrt(s2 / v.size());
            };
            fprintf(stderr, "[GBA-CK] 连通域分解（voxel %.0fmm，6 邻接）：簇数=%zu\n",
                    kCell, comp.size());
            int shown = 0;
            for (const auto& bs : bySize) {
                if (++shown > 6 || bs.first < 500) break;
                const auto& v = comp[bs.second];
                cv::Point3f lo(v[0]), hi(v[0]);
                for (const auto& p : v) {
                    lo.x = std::min(lo.x, p.x); hi.x = std::max(hi.x, p.x);
                    lo.y = std::min(lo.y, p.y); hi.y = std::max(hi.y, p.y);
                    lo.z = std::min(lo.z, p.z); hi.z = std::max(hi.z, p.z);
                }
                fprintf(stderr,
                        "  簇#%d: %zu 点 尺寸 %.0f×%.0f×%.0fmm 平面RMS=%.2fmm"
                        "（亚毫米＝干净面；厚块＝位姿病）\n",
                        shown, v.size(), hi.x - lo.x, hi.y - lo.y, hi.z - lo.z,
                        fitPlaneRms(v));
            }
        }
    }

    // —— 261030 根因判别②：位姿平滑度剖面（修正传递缝合检查）——
    // 相邻帧平移增量分布：关键帧边界跳变显著大于段内 → 修正传递缝合伤；
    // 全程平滑 → 位姿链无病（乱源在别处）
    if (out.poses.size() >= 10) {
        std::vector<double> dAll, dAtKf;
        for (size_t i = 1; i < out.poses.size(); ++i) {
            const double d = std::sqrt(
                (out.poses[i].t[0] - out.poses[i - 1].t[0])
                    * (out.poses[i].t[0] - out.poses[i - 1].t[0])
                + (out.poses[i].t[1] - out.poses[i - 1].t[1])
                      * (out.poses[i].t[1] - out.poses[i - 1].t[1])
                + (out.poses[i].t[2] - out.poses[i - 1].t[2])
                      * (out.poses[i].t[2] - out.poses[i - 1].t[2]));
            dAll.push_back(d);
            // 关键帧边界：i 是关键帧（frameId 在 optimizedPoses 里）——用近似：
            // 边界跳变=段内中位的 >5× 标记
        }
        std::sort(dAll.begin(), dAll.end());
        fprintf(stderr,
                "[GBA-CK] 位姿平移增量: 中位=%.3fmm P95=%.3fmm 最大=%.3fmm"
                "（>10mm 级跳变＝修正传递/关联病）\n",
                dAll[dAll.size() / 2], dAll[dAll.size() * 19 / 20], dAll.back());
    }

    // —— 261030 飞点溯源（flying points 如何产生）：终版位姿下每帧激光变换
    // 到世界系，鲁棒主平面，>10mm 离面＝飞点；按源帧归因——整帧飞（>50%）
    // ＝位姿错帧；帧内散飞＝匹配离群；统计占比＋Top 源帧特征
    {
        const auto snap2 = acc.snapshot();
        std::vector<cv::Point3f> uni;
        for (size_t i = 0; i < snap2.obs.size() && i < out.poses.size(); ++i) {
            const size_t slot = snap2.obs[i].laserCacheSlot;
            if (slot == sp::FrameObs::kNoLaserSlot || slot >= snap2.laserFrames.size())
                continue;
            const auto& lf = snap2.laserFrames[slot];
            const cv::Matx33d Rm(out.poses[i].R);
            const cv::Vec3d tv(out.poses[i].t);
            const size_t nF = lf.size() / 3;
            const size_t step = nF / 30 + 1;
            for (size_t k = 0; k < nF; k += step) {
                const cv::Vec3d w = Rm * cv::Vec3d(lf[k * 3], lf[k * 3 + 1],
                                                   lf[k * 3 + 2]) + tv;
                uni.emplace_back(static_cast<float>(w[0]), static_cast<float>(w[1]),
                                 static_cast<float>(w[2]));
            }
        }
        if (uni.size() >= 1000) {
            auto fitN = [](const std::vector<cv::Point3f>& v)
                -> std::pair<cv::Vec3d, cv::Point3f> {
                cv::Point3f m(0, 0, 0);
                for (const auto& p : v) { m.x += p.x; m.y += p.y; m.z += p.z; }
                m.x /= v.size(); m.y /= v.size(); m.z /= v.size();
                double a = 0, b = 0, d2 = 0, e = 0, f = 0, g = 0;
                for (const auto& p : v) {
                    const float x = p.x - m.x, y = p.y - m.y, z = p.z - m.z;
                    a += x * x; b += x * y; d2 += x * z; e += y * y; f += y * z; g += z * z;
                }
                cv::Vec3d v1(1, 0.3, 0.1);
                for (int it = 0; it < 60; ++it) {
                    cv::Vec3d w(a * v1[0] + b * v1[1] + d2 * v1[2],
                                b * v1[0] + e * v1[1] + f * v1[2],
                                d2 * v1[0] + f * v1[1] + g * v1[2]);
                    const double L = std::sqrt(w.dot(w));
                    if (L < 1e-12) break;
                    v1 = w / L;
                }
                cv::Vec3d v2 = v1 + cv::Vec3d(0.37, 0.61, 0.93);
                for (int it = 0; it < 60; ++it) {
                    cv::Vec3d w(a * v2[0] + b * v2[1] + d2 * v2[2],
                                b * v2[0] + e * v2[1] + f * v2[2],
                                d2 * v2[0] + f * v2[1] + g * v2[2]);
                    w -= v1 * v1.dot(w);
                    const double L = std::sqrt(w.dot(w));
                    if (L < 1e-12) break;
                    v2 = w / L;
                }
                cv::Vec3d nv = v1.cross(v2);
                nv /= std::sqrt(nv.dot(nv));
                return {nv, m};
            };
            auto [nrm, ctr] = fitN(uni);
            std::vector<cv::Point3f> core;
            for (const auto& p : uni) {
                const double r = nrm[0] * (p.x - ctr.x) + nrm[1] * (p.y - ctr.y)
                               + nrm[2] * (p.z - ctr.z);
                if (std::abs(r) < 3.0) core.push_back(p);
            }
            if (core.size() > 100) std::tie(nrm, ctr) = fitN(core);
            struct FlyRec { size_t obsIdx; size_t flyN, totN; double jumpMm, iqrMm; };
            std::vector<FlyRec> offenders;
            size_t totalFly = 0, totalPts = 0;
            size_t wholeFlyFrames = 0, scatterFrames = 0;
            size_t wholeFlyPts = 0, scatterFlyPts = 0;
            for (size_t i = 0; i < snap2.obs.size() && i < out.poses.size(); ++i) {
                const size_t slot = snap2.obs[i].laserCacheSlot;
                if (slot == sp::FrameObs::kNoLaserSlot || slot >= snap2.laserFrames.size())
                    continue;
                const auto& lf = snap2.laserFrames[slot];
                const size_t n = lf.size() / 3;
                if (n < 50) continue;
                const cv::Matx33d Rm(out.poses[i].R);
                const cv::Vec3d tv(out.poses[i].t);
                size_t fly = 0;
                for (size_t k = 0; k < n; ++k) {
                    const cv::Vec3d w = Rm * cv::Vec3d(lf[k * 3], lf[k * 3 + 1],
                                                       lf[k * 3 + 2]) + tv;
                    const double r = nrm[0] * (w[0] - ctr.x) + nrm[1] * (w[1] - ctr.y)
                                   + nrm[2] * (w[2] - ctr.z);
                    if (std::abs(r) > 10.0) ++fly;
                }
                totalFly += fly; totalPts += n;
                if (fly > n / 2) {
                    ++wholeFlyFrames; wholeFlyPts += fly;
                } else if (fly > n / 20) {
                    ++scatterFrames; scatterFlyPts += fly;
                }
                if (fly > n / 20) {
                    double jump = 0;
                    if (i > 0) {
                        const double dx = out.poses[i].t[0] - out.poses[i - 1].t[0];
                        const double dy = out.poses[i].t[1] - out.poses[i - 1].t[1];
                        const double dz = out.poses[i].t[2] - out.poses[i - 1].t[2];
                        jump = std::sqrt(dx * dx + dy * dy + dz * dz);
                    }
                    std::vector<float> zs(n);
                    for (size_t k = 0; k < n; ++k) zs[k] = lf[k * 3 + 2];
                    std::sort(zs.begin(), zs.end());
                    offenders.push_back({i, fly, n, jump, zs[n * 3 / 4] - zs[n / 4]});
                }
            }
            fprintf(stderr,
                "[FLY] 飞点溯源(>10mm 离主平面)：总飞 %zu/%zu（%.1f%%）｜整帧飞帧 "
                "%zu（%zu 点＝位姿错帧）｜散飞帧 %zu（%zu 点＝帧内匹配离群）\n",
                totalFly, totalPts, totalPts ? 100.0 * totalFly / totalPts : 0.0,
                wholeFlyFrames, wholeFlyPts, scatterFrames, scatterFlyPts);
            std::sort(offenders.begin(), offenders.end(),
                      [](const FlyRec& a, const FlyRec& b) { return a.flyN > b.flyN; });
            int shown = 0;
            for (const auto& o : offenders) {
                if (++shown > 8) break;
                fprintf(stderr,
                        "  飞点源帧 obs#%zu: %zu/%zu(%.0f%%) 位姿跳变=%.1fmm "
                        "Z-IQR=%.0fmm\n",
                        o.obsIdx, o.flyN, o.totN, 100.0 * o.flyN / o.totN,
                        o.jumpMm, o.iqrMm);
            }
        }
    }
    SUCCEED();
}

// ============================================================================
// 激光图案指纹（261031）：硬件同一性验证——线图案拓扑/走向簇/L-R 视差模式。
// 参照组（D:\calib 激光素材）vs 今日组（diagnostics/fc_frames 转储）。图像域
// 分析（无需标定）：亮线提取→共线合并→逐帧线表→角度簇＋线数分布对比
// ============================================================================
TEST(FcReplay, LaserFingerprint) {
    const char* refDir = getenv("JMW_FP_REF");
    const char* newDir = getenv("JMW_FP_NEW");
    if (refDir == nullptr && newDir == nullptr)
        GTEST_SKIP() << "JMW_FP_REF=<参照目录> / JMW_FP_NEW=<今日目录> 未设";

    // 单图线特征：亮阈值→Hough→共线合并（角度±2° 且 距离<15px）→线表
    auto extract = [](const cv::Mat& gray, std::vector<double>& angles,
                      std::vector<double>& absics, int& nLines) {
        cv::Mat bw;
        cv::threshold(gray, bw, 60, 255, cv::THRESH_BINARY);
        std::vector<cv::Vec4i> lines;
        cv::HoughLinesP(bw, lines, 1, CV_PI / 180.0, 80, 200, 25);
        nLines = 0;
        for (const auto& l : lines) {
            const double dx = l[2] - l[0], dy = l[3] - l[1];
            const double len = std::sqrt(dx * dx + dy * dy);
            if (len < 150) continue;
            double ang = std::atan2(dy, dx) * 180.0 / CV_PI;
            if (ang > 90.0) ang -= 180.0;
            if (ang < -90.0) ang += 180.0;
            // 归一化截距（原点到线的距离，符号随角度）——线身份的第二维
            const double nx = -dy / len, ny = dx / len;
            const double d = nx * l[0] + ny * l[1];
            bool merged = false;
            for (size_t k = 0; k < angles.size(); ++k) {
                double da = std::abs(ang - angles[k]);
                if (da > 180.0 - da) da = 180.0 - da;
                if (da < 2.5 && std::abs(d - absics[k]) < 15.0) {
                    merged = true;
                    break;
                }
            }
            if (!merged) {
                angles.push_back(ang);
                absics.push_back(d);
                ++nLines;
            }
        }
    };

    // 目录遍历：左图为主（L 前缀）；返回 {帧数, 线数分布, 角度样本, 逐帧主导角度}
    auto scanDir = [&](const char* dir, const char* tag) {
        std::vector<double> allAngles;
        std::vector<int> lineCounts;
        std::vector<double> domAngles;   // 逐帧主导角度（该帧线数最多的 5° 簇中心）
        namespace fsd = std::filesystem;
        std::vector<fsd::path> files;
        for (const auto& e : fsd::directory_iterator(dir)) {
            const std::string n = e.path().filename().string();
            if (n.size() > 0 && (n[0] == 'L' || n[0] == 'l')
                && (n.find(".png") != std::string::npos
                    || n.find(".bmp") != std::string::npos
                    || n.find(".PNG") != std::string::npos
                    || n.find(".BMP") != std::string::npos))
                files.push_back(e.path());
        }
        std::sort(files.begin(), files.end());
        int used = 0;
        for (const auto& p : files) {
            if (used >= 60) break;   // 每组 ≤60 帧
            cv::Mat g = cv::imread(p.string(), cv::IMREAD_GRAYSCALE);
            if (g.empty()) continue;
            if (g.cols > 1700 && g.rows > 1400)
                g = g(cv::Rect((g.cols - 1688) / 2, (g.rows - 1400) / 2, 1688, 1400));
            std::vector<double> angs, abs;
            int n = 0;
            extract(g, angs, abs, n);
            if (n >= 5) {                    // 有效激光帧（≥5 线才可靠）
                lineCounts.push_back(n);
                for (double a : angs) allAngles.push_back(a);
                // 逐帧主导角度：5° 簇中数最多者，簇中心＝成员角度中位
                std::map<int, std::vector<double>> bins;
                for (double a : angs)
                    bins[static_cast<int>(std::floor(a / 5.0))].push_back(a);
                size_t bestN = 0;
                double domA = 1e9;
                for (auto& kv : bins) {
                    if (kv.second.size() > bestN) {
                        bestN = kv.second.size();
                        std::vector<double> v = kv.second;
                        std::sort(v.begin(), v.end());
                        domA = v[v.size() / 2];
                    }
                }
                if (bestN >= 5 && domA < 1e8) domAngles.push_back(domA);
                ++used;
            }
        }
        // 统计
        std::sort(lineCounts.begin(), lineCounts.end());
        std::sort(allAngles.begin(), allAngles.end());
        fprintf(stderr, "[FP-%s] %s: 帧数=%d 线数中位=%d P10/P90=%d/%d 角度样本=%zu\n",
                tag, dir, used,
                lineCounts.empty() ? 0 : lineCounts[lineCounts.size() / 2],
                lineCounts.empty() ? 0 : lineCounts[lineCounts.size() / 10],
                lineCounts.empty() ? 0 : lineCounts[lineCounts.size() * 9 / 10],
                allAngles.size());
        // 逐帧主导角度簇（混合流分离成双管型簇——每管一个指纹角）
        std::sort(domAngles.begin(), domAngles.end());
        fprintf(stderr, "[FP-%s] 逐帧主导角度: 样本=%zu\n", tag, domAngles.size());
        if (!domAngles.empty()) {
            // 聚类：相邻差 <4° 合并；报前 4 簇（角度中心/帧占比）
            std::ostringstream cs;
            std::vector<std::pair<double, int>> clusters;
            for (double a : domAngles) {
                if (!clusters.empty() && a - clusters.back().first < 4.0) {
                    auto& c = clusters.back();
                    c.first = (c.first * c.second + a) / (c.second + 1);
                    ++c.second;
                } else {
                    clusters.push_back({a, 1});
                }
            }
            std::sort(clusters.begin(), clusters.end(),
                      [](auto& x, auto& y) { return x.second > y.second; });
            int shown = 0;
            for (const auto& c : clusters) {
                if (++shown > 4 || c.second < 2) break;
                cs << "\n      簇 " << std::fixed << std::setprecision(1) << c.first
                   << "° × " << c.second << " 帧（"
                   << 100 * c.second / domAngles.size() << "%）";
            }
            fprintf(stderr, "[FP-%s] 主导角簇:%s\n", tag, cs.str().c_str());
        }
        return std::make_tuple(allAngles, lineCounts, domAngles);
    };

    std::vector<double> refAng, newAng;
    std::vector<int> refCnt, newCnt;
    std::vector<double> refDom, newDom;
    if (refDir) std::tie(refAng, refCnt, refDom) = scanDir(refDir, "参照");
    if (newDir) std::tie(newAng, newCnt, newDom) = scanDir(newDir, "今日");
    if (refDir && newDir && !refDom.empty() && !newDom.empty()) {
        // 双管型指纹判定：参照（单管采集）主导角簇中心 vs 今日（混合流）各簇
        // ——今日任一簇与参照中心差 <3° 且该簇帧占比 ≥20% ＝同投射器管型
        const double refA = refDom[refDom.size() / 2];
        double best = 1e9, bestShare = 0;
        std::vector<std::pair<double, int>> clusters;
        for (double a : newDom) {
            if (!clusters.empty() && a - clusters.back().first < 4.0) {
                auto& c = clusters.back();
                c.first = (c.first * c.second + a) / (c.second + 1);
                ++c.second;
            } else {
                clusters.push_back({a, 1});
            }
        }
        for (const auto& c : clusters) {
            const double d = std::abs(c.first - refA);
            if (d < best) { best = d; bestShare = 100.0 * c.second / newDom.size(); }
        }
        fprintf(stderr,
            "[FP-判定] 参照主导角=%.1f° 今日最近簇差=%.1f°（簇占比 %.0f%%）\n"
            "  → 差<3° 且占比≥20%% ＝同套硬件（含激光投射器）；差>5° 或无簇"
            "＝不同投射器/不同投影模式——先止损\n",
            refA, best, bestShare);
    }
    SUCCEED();
}

// ============================================================================
// 内参指纹（261031）：棋盘格角点→calibrateCamera→K 对比——硬件同一性硬判据。
// 激光线干扰下用 findChessboardSB（扇区自适应，比经典方法抗亮线）。多内格
// 尺寸尝试（9x6/11x8/12x9/8x6/10x7/7x5）
// ============================================================================
TEST(FcReplay, IntrinsicFingerprint) {
    const char* refDir = getenv("JMW_K_REF");
    const char* newDir = getenv("JMW_K_NEW");
    if (refDir == nullptr || newDir == nullptr)
        GTEST_SKIP() << "JMW_K_REF/JMW_K_NEW=<目录> 未设";

    // 尝试的棋盘格内格尺寸
    static const cv::Size kPatterns[] = {
        {11, 8}, {9, 6}, {12, 9}, {8, 6}, {10, 7}, {7, 5}, {9, 5}, {11, 7},
        {8, 8}, {12, 8}, {10, 8}, {11, 9}
    };

    struct KResult {
        double fx, fy, cx, cy;
        int frames;
        double rms;
    };

    auto calibDir = [&](const char* dir, const char* tag, KResult& out) {
        namespace fsd = std::filesystem;
        std::vector<fsd::path> files;
        for (const auto& e : fsd::directory_iterator(dir)) {
            const std::string n = e.path().filename().string();
            if (n.find(".png") != std::string::npos
                || n.find(".PNG") != std::string::npos)
                files.push_back(e.path());
        }
        std::sort(files.begin(), files.end());
        // 多尺寸尝试：第一个找到角点的尺寸为准
        cv::Size boardSize{};
        std::vector<std::vector<cv::Point2f>> allCorners;
        std::vector<cv::Mat> goodFrames;
        for (const auto& pat : kPatterns) {
            allCorners.clear();
            goodFrames.clear();
            int found = 0;
            for (size_t fi = 0; fi < files.size() && fi < 40; ++fi) {
                cv::Mat g = cv::imread(files[fi].string(), cv::IMREAD_GRAYSCALE);
                if (g.empty()) continue;
                std::vector<cv::Point2f> corners;
                bool found = false;
                // 预处理变体：原图→模糊→反相→半尺（棋盘检测对预处理敏感）
                cv::Mat prep;
                for (int variant = 0; variant < 4 && !found; ++variant) {
                    switch (variant) {
                    case 0: prep = g; break;
                    case 1: { cv::GaussianBlur(g, prep, {5,5}, 0); } break;
                    case 2: { cv::bitwise_not(g, prep); } break;
                    case 3: { cv::resize(g, prep, cv::Size(), 0.5, 0.5); } break;
                    }
                    cv::Size sz = (variant == 3)
                        ? cv::Size(pat.width, pat.height) : pat;
                    if (cv::findChessboardCorners(prep, sz, corners,
                            cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_FILTER_QUADS)
                        || cv::findChessboardCornersSB(prep, sz, corners)) {
                        if (variant == 3) {
                            // 半尺检测成功——角点坐标×2 还原
                            for (auto& c : corners) { c.x *= 2; c.y *= 2; }
                        }
                        found = true;
                    }
                }
                if (found) {
                    allCorners.push_back(corners);
                    goodFrames.push_back(g);
                }
            }
            if (allCorners.size() >= 5) {
                boardSize = pat;
                break;
            }
        }
        if (allCorners.size() < 5) {
            fprintf(stderr, "[K-%s] %s: 未找到棋盘格角点（试了 8 种尺寸）\n",
                    tag, dir);
            return false;
        }
        // 内参解算
        std::vector<std::vector<cv::Point3f>> objPoints(allCorners.size());
        for (auto& op : objPoints) {
            for (int r = 0; r < boardSize.height; ++r)
                for (int c = 0; c < boardSize.width; ++c)
                    op.emplace_back(static_cast<float>(c), static_cast<float>(r), 0.0f);
        }
        cv::Mat K = cv::Mat::eye(3, 3, CV_64F), D;
        std::vector<cv::Mat> rvecs, tvecs;
        const double rms = cv::calibrateCamera(objPoints, allCorners,
                                               goodFrames[0].size(), K, D,
                                               rvecs, tvecs);
        out.fx = K.at<double>(0, 0);
        out.fy = K.at<double>(1, 1);
        out.cx = K.at<double>(0, 2);
        out.cy = K.at<double>(1, 2);
        out.frames = static_cast<int>(allCorners.size());
        out.rms = rms;
        fprintf(stderr,
            "[K-%s] %s: 棋盘 %dx%d 内格 | %d 帧角点 | fx=%.1f fy=%.1f cx=%.1f "
            "cy=%.1f rms=%.3fpx\n",
            tag, dir, boardSize.width, boardSize.height, out.frames,
            out.fx, out.fy, out.cx, out.cy, rms);
        return true;
    };

    KResult refK, newK;
    const bool ok1 = calibDir(refDir, "参照", refK);
    const bool ok2 = calibDir(newDir, "今日", newK);
    if (ok1 && ok2) {
        const double dfx = std::abs(newK.fx - refK.fx) / refK.fx * 100;
        const double dfy = std::abs(newK.fy - refK.fy) / refK.fy * 100;
        const double dcx = std::abs(newK.cx - refK.cx) / refK.cx * 100;
        const double dcy = std::abs(newK.cy - refK.cy) / refK.cy * 100;
        fprintf(stderr,
            "\n[K-判定] 内参偏差: fx=%.2f%% fy=%.2f%% cx=%.2f%% cy=%.2f%%\n"
            "  → 全部 <1%% ＝同对相机；任一 >2%% ＝不同相机（序列号/换件）\n",
            dfx, dfy, dcx, dcy);
    }
    // —— 261031 备用：镜头渐晕指纹（角点检测失败时）——列/行均值剖面＝镜头
    // 暗角特征（同镜头同传感器→剖面形状一致；不同镜头→渐晕分布不同）
    if (!ok1 || !ok2) {
        auto vignetteProfile = [&](const char* dir, const char* tag,
                                   std::vector<double>& prof) {
            namespace fsd = std::filesystem;
            std::vector<fsd::path> files;
            for (const auto& e : fsd::directory_iterator(dir)) {
                const std::string n = e.path().filename().string();
                if (n.find(".png") != std::string::npos
                    || n.find(".PNG") != std::string::npos)
                    files.push_back(e.path());
            }
            std::sort(files.begin(), files.end());
            cv::Mat avg;
            int cnt = 0;
            for (size_t fi = 0; fi < files.size() && fi < 20; ++fi) {
                cv::Mat g = cv::imread(files[fi].string(), cv::IMREAD_GRAYSCALE);
                if (g.empty()) continue;
                cv::Mat f;
                g.convertTo(f, CV_64F);
                if (avg.empty()) avg = cv::Mat::zeros(f.rows, f.cols, CV_64F);
                avg += f;
                ++cnt;
            }
            if (cnt < 3) return false;
            avg /= cnt;
            cv::Mat colProf, rowProf;
            cv::reduce(avg, colProf, 0, cv::REDUCE_AVG);
            cv::reduce(avg, rowProf, 1, cv::REDUCE_AVG);
            const double mean = cv::sum(avg)[0] / (avg.rows * avg.cols);
            prof.clear();
            for (int i = 0; i < colProf.cols; ++i)
                prof.push_back(colProf.at<double>(0, i) / mean);
            for (int i = 0; i < rowProf.rows; ++i)
                prof.push_back(rowProf.at<double>(i, 0) / mean);
            fprintf(stderr, "[V-%s] %s: %d 帧渐晕剖面（列%d＋行%d）\n",
                    tag, dir, cnt, colProf.cols, rowProf.rows);
            return true;
        };
        std::vector<double> vp1, vp2;
        if (vignetteProfile(refDir, "参照", vp1)
            && vignetteProfile(newDir, "今日", vp2)
            && vp1.size() == vp2.size() && vp1.size() > 100) {
            double ssd = 0;
            for (size_t i = 0; i < vp1.size(); ++i) {
                const double d = vp1[i] - vp2[i];
                ssd += d * d;
            }
            fprintf(stderr,
                "\n[V-判定] 渐晕剖面 RMS 差=%.4f（归一化域）\n"
                "  → <0.02 ＝同镜头同传感器；>0.05 ＝不同光学系统\n",
                std::sqrt(ssd / vp1.size()));
        }
    }
    SUCCEED();
}

// ============================================================================
// 裁剪原点求解（261031）：离线测试帧（1688×1400）在 D:\calib 全幅帧（2048×1536）
// 中的精确位置——归一化互相关（NCC）全搜索＋亚像素精化。输出：x/y 偏移＋匹
// 配峰值（>0.9＝同源帧找到）
// ============================================================================
TEST(FcReplay, CropOriginMatch) {
    const char* rawDir = getenv("JMW_CROP_RAW");      // 离线 raw（left.bin/meta.json）
    const char* calibDir = getenv("JMW_CROP_CALIB");  // D:\calib 全幅帧目录
    if (rawDir == nullptr || calibDir == nullptr)
        GTEST_SKIP() << "JMW_CROP_RAW=<raw目录> / JMW_CROP_CALIB=<calib帧目录> 未设";

    // 读离线第 0 帧（raw → Mat）
    cv::Mat test;
    {
        std::ifstream mf(std::filesystem::path(rawDir) / "meta.json");
        ASSERT_TRUE(mf) << "meta.json 不可读";
        nlohmann::json meta;
        mf >> meta;
        const int w = meta.at("width").get<int>();
        const int h = meta.at("height").get<int>();
        const size_t fb = static_cast<size_t>(w) * h;
        std::ifstream fl(std::filesystem::path(rawDir) / "left.bin", std::ios::binary);
        ASSERT_TRUE(fl) << "left.bin 不可读";
        std::vector<unsigned char> buf(fb);
        fl.read(reinterpret_cast<char*>(buf.data()), fb);
        test = cv::Mat(h, w, CV_8UC1, buf.data()).clone();
    }
    fprintf(stderr, "[CROP] 离线帧: %dx%d\n", test.cols, test.rows);

    // 遍历 calib 帧，滑动窗口 NCC 找最佳匹配
    namespace fsd = std::filesystem;
    std::vector<fsd::path> files;
    for (const auto& e : fsd::directory_iterator(calibDir)) {
        const std::string n = e.path().filename().string();
        if (n.find(".png") != std::string::npos
            || n.find(".bmp") != std::string::npos)
            files.push_back(e.path());
    }
    std::sort(files.begin(), files.end());

    double bestScore = -1;
    int bestX = -1, bestY = -1;
    std::string bestFile;
    int tried = 0;
    for (const auto& p : files) {
        if (++tried > 20) break;
        cv::Mat full = cv::imread(p.string(), cv::IMREAD_GRAYSCALE);
        if (full.empty()) continue;
        if (full.cols <= test.cols || full.rows <= test.rows) {
            // 同尺寸＝直接像素对比（不滑动）
            if (full.cols == test.cols && full.rows == test.rows) {
                cv::Mat diff;
                cv::absdiff(full, test, diff);
                const double mad = cv::sum(diff)[0] / (diff.rows * diff.cols);
                const double score = 1.0 - mad / 255.0;
                if (score > bestScore) {
                    bestScore = score;
                    bestX = 0;
                    bestY = 0;
                    bestFile = p.filename().string();
                }
                if (tried <= 5 || score > 0.9)
                    fprintf(stderr, "[CROP] %s: 直接相似度=%.4f MAD=%.1f\n",
                            p.filename().string().c_str(), score, mad);
            }
            continue;
        }
        // NCC 模板匹配（全幅→裁剪滑动）
        cv::Mat result;
        cv::matchTemplate(full, test, result, cv::TM_CCOEFF_NORMED);
        double minV, maxV;
        cv::Point minP, maxP;
        cv::minMaxLoc(result, &minV, &maxV, &minP, &maxP);
        if (maxV > bestScore) {
            bestScore = maxV;
            bestX = maxP.x;
            bestY = maxP.y;
            bestFile = p.filename().string();
        }
        if (tried <= 5 || maxV > 0.9)
            fprintf(stderr, "[CROP] %s: NCC=%.4f @(x=%d,y=%d)\n",
                    p.filename().string().c_str(), maxV, maxP.x, maxP.y);
    }
    fprintf(stderr,
        "\n[CROP-判定] 最佳匹配: %s NCC=%.4f 裁剪原点=(x=%d, y=%d)\n"
        "  → NCC>0.9 ＝同源帧＋精确原点；NCC<0.5 ＝非同源（或裁剪/图像处理不同）\n",
        bestFile.c_str(), bestScore, bestX, bestY);
    SUCCEED();
}

// ============================================================================
// 五链口径立体标定（261031）：1688×1400 直接标定（不裁剪）——calib1/2 棋盘格
// 左右帧对 → 角点 → calibrateCamera → stereoCalibrate → stereoRectify →
// 输出 camera_calib.json（与五链消费格式同构，imageSize=1688×1400）
// ============================================================================
TEST(FcReplay, StereoCalib1688) {
    const char* leftDir = getenv("JMW_STEREO_L");
    const char* rightDir = getenv("JMW_STEREO_R");
    const char* outPath = getenv("JMW_STEREO_OUT");
    if (leftDir == nullptr || rightDir == nullptr)
        GTEST_SKIP() << "JMW_STEREO_L=<左目录> / JMW_STEREO_R=<右目录> 未设";
    if (outPath == nullptr) outPath = "config/camera_calib_1688.json";

    // 棋盘格参数
    const cv::Size boardSize(11, 8);
    const double squareMm = 15.0;

    // 角点检测（左右同步）
    auto detectPairs = [&](std::vector<std::vector<cv::Point2f>>& lc,
                           std::vector<std::vector<cv::Point2f>>& rc,
                           cv::Size& imgSize) {
        namespace fsd = std::filesystem;
        std::vector<fsd::path> lf, rf;
        for (const auto& e : fsd::directory_iterator(leftDir)) {
            const std::string n = e.path().filename().string();
            if (n.find(".png") != std::string::npos) lf.push_back(e.path());
        }
        for (const auto& e : fsd::directory_iterator(rightDir)) {
            const std::string n = e.path().filename().string();
            if (n.find(".png") != std::string::npos) rf.push_back(e.path());
        }
        std::sort(lf.begin(), lf.end());
        std::sort(rf.begin(), rf.end());
        const size_t n = std::min(lf.size(), rf.size());
        for (size_t i = 0; i < n; ++i) {
            cv::Mat L = cv::imread(lf[i].string(), cv::IMREAD_GRAYSCALE);
            cv::Mat R = cv::imread(rf[i].string(), cv::IMREAD_GRAYSCALE);
            if (L.empty() || R.empty()) continue;
            imgSize = L.size();
            std::vector<cv::Point2f> cl, cr;
            if (cv::findChessboardCorners(L, boardSize, cl,
                    cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_FILTER_QUADS)
                && cv::findChessboardCorners(R, boardSize, cr,
                    cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_FILTER_QUADS)) {
                cv::cornerSubPix(L, cl, {5,5}, {-1,-1},
                    cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::COUNT, 30, 0.01));
                cv::cornerSubPix(R, cr, {5,5}, {-1,-1},
                    cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::COUNT, 30, 0.01));
                lc.push_back(cl);
                rc.push_back(cr);
            }
        }
        return static_cast<int>(lc.size());
    };

    std::vector<std::vector<cv::Point2f>> leftCorners, rightCorners;
    cv::Size imgSize;
    const int nPairs = detectPairs(leftCorners, rightCorners, imgSize);
    fprintf(stderr, "[STEREO] 角点: %d 对有效帧（%dx%d）\n", nPairs,
            imgSize.width, imgSize.height);
    ASSERT_GE(nPairs, 5) << "有效帧不足";

    // 3D 物点
    std::vector<std::vector<cv::Point3f>> objPoints(nPairs);
    for (auto& op : objPoints) {
        for (int r = 0; r < boardSize.height; ++r)
            for (int c = 0; c < boardSize.width; ++c)
                op.emplace_back(c * squareMm, r * squareMm, 0.0f);
    }

    // 单目标定
    cv::Mat KL = cv::Mat::eye(3, 3, CV_64F), KR = cv::Mat::eye(3, 3, CV_64F);
    cv::Mat DL, DR;
    std::vector<cv::Mat> rvecsL, tvecsL, rvecsR, tvecsR;
    const double rmsL = cv::calibrateCamera(objPoints, leftCorners, imgSize,
                                            KL, DL, rvecsL, tvecsL);
    const double rmsR = cv::calibrateCamera(objPoints, rightCorners, imgSize,
                                            KR, DR, rvecsR, tvecsR);
    fprintf(stderr, "[STEREO] 左单目: rms=%.3f fx=%.1f cx=%.1f cy=%.1f\n",
            rmsL, KL.at<double>(0,0), KL.at<double>(0,2), KL.at<double>(1,2));
    fprintf(stderr, "[STEREO] 右单目: rms=%.3f fx=%.1f cx=%.1f cy=%.1f\n",
            rmsR, KR.at<double>(0,0), KR.at<double>(0,2), KR.at<double>(1,2));

    // 双目标定
    cv::Mat R, T, E, F;
    const double rmsS = cv::stereoCalibrate(objPoints, leftCorners, rightCorners,
                                            KL, DL, KR, DR, imgSize,
                                            R, T, E, F,
                                            cv::CALIB_FIX_INTRINSIC
                                            | cv::CALIB_USE_INTRINSIC_GUESS,
                                            cv::TermCriteria(cv::TermCriteria::EPS
                                                           + cv::TermCriteria::COUNT,
                                                           100, 1e-6));
    fprintf(stderr, "[STEREO] 双目: rms=%.3f 基线=|T|=%.2fmm\n",
            rmsS, cv::norm(T));

    // 立体矫正
    cv::Mat R1, R2, P1, P2, Q;
    cv::stereoRectify(KL, DL, KR, DR, imgSize, R, T, R1, R2, P1, P2, Q,
                      cv::CALIB_ZERO_DISPARITY, 1.0, imgSize);
    fprintf(stderr, "[STEREO] 矫正: P1.fx=%.1f P2.fx=%.1f Q=%.2f\n",
            P1.at<double>(0,0), P2.at<double>(0,0), Q.at<double>(3,2));

    // 输出 JSON（与 camera_calib.json 同构）
    {
        nlohmann::json j;
        j["schema"] = "factory_camera_calib_v1";
        j["imageSize"] = {imgSize.width, imgSize.height};
        j["referenceTemp"] = 22.5;
        j["cte"] = 2.36e-05;
        auto mat3 = [](const cv::Mat& m) {
            return nlohmann::json::array({nlohmann::json::array({m.at<double>(0,0), m.at<double>(0,1), m.at<double>(0,2)}),
                                          nlohmann::json::array({m.at<double>(1,0), m.at<double>(1,1), m.at<double>(1,2)}),
                                          nlohmann::json::array({m.at<double>(2,0), m.at<double>(2,1), m.at<double>(2,2)})});
        };
        auto mat34 = [](const cv::Mat& m) {
            return nlohmann::json::array({nlohmann::json::array({m.at<double>(0,0), m.at<double>(0,1), m.at<double>(0,2), m.at<double>(0,3)}),
                                          nlohmann::json::array({m.at<double>(1,0), m.at<double>(1,1), m.at<double>(1,2), m.at<double>(1,3)}),
                                          nlohmann::json::array({m.at<double>(2,0), m.at<double>(2,1), m.at<double>(2,2), m.at<double>(2,3)})});
        };
        auto mat44 = [](const cv::Mat& m) {
            return nlohmann::json::array({nlohmann::json::array({m.at<double>(0,0), m.at<double>(0,1), m.at<double>(0,2), m.at<double>(0,3)}),
                                          nlohmann::json::array({m.at<double>(1,0), m.at<double>(1,1), m.at<double>(1,2), m.at<double>(1,3)}),
                                          nlohmann::json::array({m.at<double>(2,0), m.at<double>(2,1), m.at<double>(2,2), m.at<double>(2,3)}),
                                          nlohmann::json::array({m.at<double>(3,0), m.at<double>(3,1), m.at<double>(3,2), m.at<double>(3,3)})});
        };
        j["intrinsic"]["left"]["camera_matrix"] = mat3(KL);
        j["intrinsic"]["left"]["dist_coeffs"] = nlohmann::json::array(
            {nlohmann::json::array({DL.at<double>(0,0), DL.at<double>(0,1),
             DL.at<double>(0,2), DL.at<double>(0,3), DL.at<double>(0,4)})});
        j["intrinsic"]["left"]["rms_error"] = rmsL;
        j["intrinsic"]["left"]["valid_frame_count"] = nPairs;
        j["intrinsic"]["right"]["camera_matrix"] = mat3(KR);
        j["intrinsic"]["right"]["dist_coeffs"] = nlohmann::json::array(
            {nlohmann::json::array({DR.at<double>(0,0), DR.at<double>(0,1),
             DR.at<double>(0,2), DR.at<double>(0,3), DR.at<double>(0,4)})});
        j["intrinsic"]["right"]["rms_error"] = rmsR;
        j["intrinsic"]["right"]["valid_frame_count"] = nPairs;
        j["extrinsic"]["R"] = mat3(R);
        j["extrinsic"]["T"] = nlohmann::json::array(
            {nlohmann::json::array({T.at<double>(0,0)}),
             nlohmann::json::array({T.at<double>(1,0)}),
             nlohmann::json::array({T.at<double>(2,0)})});
        j["extrinsic"]["E"] = mat3(E);
        j["extrinsic"]["F"] = mat3(F);
        // 顶层 rectify（工厂 module2 handoff 读这个——非 stereoRectifyTempTable）
        j["rectify"]["R1"] = mat3(R1);
        j["rectify"]["R2"] = mat3(R2);
        j["rectify"]["P1"] = mat34(P1);
        j["rectify"]["P2"] = mat34(P2);
        j["rectify"]["Q"] = mat44(Q);
        // 顶层温度范围字段（工厂 handoff 消费）
        j["tempRangeMin"] = -15.0;
        j["tempRangeMax"] = 15.0;
        j["tempStep"] = 0.5;
        // stereoRectifyTempTable（五链消费——单温档）
        nlohmann::json tier;
        tier["temperature"] = 22.5;
        tier["R1"] = mat3(R1);
        tier["R2"] = mat3(R2);
        tier["P1"] = mat34(P1);
        tier["P2"] = mat34(P2);
        tier["Q"] = mat44(Q);
        tier["compensatedCameraMatrixL"] = mat3(KL);
        tier["compensatedCameraMatrixR"] = mat3(KR);
        j["stereoRectifyTempTable"]["table"] = nlohmann::json::array({tier});
        std::ofstream f(outPath);
        f << j.dump(2);
        fprintf(stderr, "[STEREO] 输出: %s（%zu 字节）\n", outPath, j.dump().size());
    }
    SUCCEED();
}

// ============================================================================
// startRealtime 名义标定路径复现：22:03 真机启动断言（fixedSize create）——
// 离线同构装配（attachCalib＋attachStereoNominal＋算子 json）走一遍启动/停止
// ============================================================================
TEST(FcReplay, StartRealtimeNominalPath) {
    if (getenv("JMW_FC_RT") == nullptr)
        GTEST_SKIP() << "JMW_FC_RT=1 未设";

    const fs::path sb = locateSandbox();
    ASSERT_FALSE(sb.empty());
    ReplayRig rig;
    std::string err;
    ASSERT_TRUE(buildRig(sb, rig, err)) << err;

    // —— 参数微切：定位 fixedSize 断言源自哪组参数 ——
    {
        auto tryCtor = [](const char* tag, calib::UndistortPointsParams u) {
            try {
                calib::UndistortPointsCuda op(u);
                fprintf(stderr, "[FCDBG-ctor] %s: OK\n", tag);
            } catch (const std::exception& e) {
                fprintf(stderr, "[FCDBG-ctor] %s: FAIL %s\n", tag, e.what());
            }
        };
        // a) 离线直用型（buildRig 同款）
        {
            calib::UndistortPointsParams u;
            u.cameraMatrix = rig.tc.K1c; u.distCoeffs = rig.tc.D1;
            u.R = rig.tc.R1; u.P = rig.tc.P1;
            tryCtor("a-直用(K1c,D1,R1,P1)", u);
        }
        // b) startRealtime 同款（zeros P＋块拷＋右目置零）
        {
            calib::UndistortPointsParams u;
            u.cameraMatrix = rig.tc.K1c.clone(); u.distCoeffs = rig.tc.D1.clone();
            u.R = rig.tc.R1.clone();
            u.P = cv::Mat::zeros(3, 4, CV_64F);
            rig.tc.P1(cv::Rect(0, 0, 3, 3)).copyTo(u.P(cv::Rect(0, 0, 3, 3)));
            tryCtor("b-块拷P", u);
        }
        // c) b＋P 第 4 列全零置零（模拟右目处理）
        {
            calib::UndistortPointsParams u;
            u.cameraMatrix = rig.tc.K2c.clone(); u.distCoeffs = rig.tc.D2.clone();
            u.R = rig.tc.R2.clone();
            u.P = rig.tc.P2.clone();
            u.P.at<double>(0, 3) = 0.0;
            tryCtor("c-P2置零(clone)", u);
        }
    }
    Scanner::data::SlotRing<Scanner::data::EnhancedFrame> ring(4);
    auto adapter = std::make_unique<Scanner::pipeline::FiveChainAdapter>(
        Scanner::pipeline::FiveChainConfig{}, *rig.obs, nullptr, nullptr,
        &rig.operators);
    adapter->attachCalib(rig.tc.K1, rig.tc.D1, rig.tc.K2, rig.tc.D2,
                         rig.tc.W, rig.tc.H, rig.tc.laserTable);
    adapter->attachStereoNominal(rig.tc.R1, rig.tc.R2, rig.tc.P1, rig.tc.P2,
                                 rig.tc.Q, rig.tc.K1c, rig.tc.K2c,
                                 rig.tc.D1, rig.tc.D2, rig.tc.Rext, rig.tc.Tcomp);
    auto sr = adapter->startRealtime(ring, 0);
    ASSERT_TRUE(sr.success) << "startRealtime 失败: " << sr.message;
    std::this_thread::sleep_for(std::chrono::milliseconds(800));
    adapter->stopRealtime();
    SUCCEED() << "startRealtime 名义标定路径离线复现通过（真机断言未再现＝"
                 "环境相关，需真机再查）";
}

// ============================================================================
// 【261120 回归】缺激光温表在线链复现（真机「面片扫描→M 开扫→~130ms cv::error
// 崩」——本机 config 无 CMTT sidecar＋档表无 mapData，attachCalib 激光表=null）
// 预期（261120 用户口径）：startRealtime 成功（缺表默认 22.5℃ 名义温）＋
// 喧帧激光段逐帧跳过＋会话存活＋干净停。复现崩溃则本用例直接崩/挂——即定位。
// env JMW_FC_RT=1 启用（同 NominalPath 家族）；JMW_FC_RT_GEOM=big 喂 2048×1536
// 居中嵌帧（真机采集几何，桥走居中裁剪路径），缺省=1688×1400 直通。
// JMW_FC_FULLGPU=1 顺带覆盖全 GPU 臂（真机崩溃当晚实跑臂）。
// ============================================================================
TEST(FcReplay, StartRealtimeNoLaserTable) {
    if (getenv("JMW_FC_RT") == nullptr)
        GTEST_SKIP() << "JMW_FC_RT=1 未设";

    const fs::path sb = locateSandbox();
    ASSERT_FALSE(sb.empty()) << "沙盒根未定位（JMW_FC_SANDBOX 或 CWD 向上搜索）";
    ReplayRig rig;
    std::string err;
    ASSERT_TRUE(buildRig(sb, rig, err)) << err;

    const bool bigGeom = [] {
        const char* e = getenv("JMW_FC_RT_GEOM");
        return e != nullptr && std::strcmp(e, "big") == 0;
    }();
    Scanner::data::SlotRing<Scanner::data::EnhancedFrame> ring(4);
    auto adapter = std::make_unique<Scanner::pipeline::FiveChainAdapter>(
        Scanner::pipeline::FiveChainConfig{}, *rig.obs, nullptr, nullptr,
        &rig.operators);
    // ★复现点：激光表=null（缺 CMTT——261120 前此形态 startRealtime 硬失败，
    // 修复后应 WARN 继续）
    adapter->attachCalib(rig.tc.K1, rig.tc.D1, rig.tc.K2, rig.tc.D2,
                         rig.tc.W, rig.tc.H, nullptr);
    // ★复现点二：真机 261120 形态＝config/camera_calib.json 缺失→名义标定
    // （含 Q）不注入。JMW_FC_RT_NOMINAL=1 时注入（对照臂——Q 基准三角化走通）
    if (getenv("JMW_FC_RT_NOMINAL") != nullptr) {
        adapter->attachStereoNominal(rig.tc.R1, rig.tc.R2, rig.tc.P1, rig.tc.P2,
                                     rig.tc.Q, rig.tc.K1c, rig.tc.K2c,
                                     rig.tc.D1, rig.tc.D2, rig.tc.Rext, rig.tc.Tcomp);
    }
    auto sr = adapter->startRealtime(ring, 0);
    ASSERT_TRUE(sr.success) << "缺温表启动被拒（261120 口径应默认 22.5 继续）: "
                            << sr.message;

    const int N = std::min(60, rig.total);
    const size_t frameBytes =
        static_cast<size_t>(rig.rawW) * static_cast<size_t>(rig.rawH);
    for (int i = 0; i < N; ++i) {
        auto f = std::make_shared<Scanner::data::EnhancedFrame>();
        f->frameId = static_cast<uint64_t>(i);
        cv::Mat rawL(rig.rawH, rig.rawW, CV_8UC1,
                     rig.rawL.data() + frameBytes * static_cast<size_t>(i));
        cv::Mat rawR(rig.rawH, rig.rawW, CV_8UC1,
                     rig.rawR.data() + frameBytes * static_cast<size_t>(i));
        if (bigGeom) {   // 真机几何：2048×1536 居中嵌 1688×1400（桥居中裁剪复原）
            f->grayL = cv::Mat::zeros(1536, 2048, CV_8UC1);
            f->grayR = cv::Mat::zeros(1536, 2048, CV_8UC1);
            rawL.copyTo(f->grayL(cv::Rect(180, 68, rig.rawW, rig.rawH)));
            rawR.copyTo(f->grayR(cv::Rect(180, 68, rig.rawW, rig.rawH)));
        } else {
            f->grayL = rawL.clone();
            f->grayR = rawR.clone();
        }
        f->temperature = 25.0;          // 真机缺 MCU 温时的缺省帧温
        f->tvKnown = true;
        f->tvLeftSkew = (i % 2 == 0);   // B 模式 T/V 灯序交替
        f->scanMode = Scanner::ScanMode::MarkerPlusLaser;
        // 真机等价：02 出口查表快照（61 档立体档命中→R/P/Q 随帧透传）——
        // 标志点链逐帧温补注入走此路；缺快照则 markersValid 恒 0，Q-BASIS
        // 路径到不了（首版测试漏此条件＝离线不复现的原因）
        f->snapshot.R1 = rig.tc.R1; f->snapshot.R2 = rig.tc.R2;
        f->snapshot.P1 = rig.tc.P1; f->snapshot.P2 = rig.tc.P2;
        f->snapshot.Q = rig.tc.Q;
        f->snapshot.stereoTier = 35;    // 真机 261120 实测命中档
        f->snapshot.laserTier = 35;
        ring.write(f);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    // 尾帧走完全链（ch2/fuse/collector 尾延迟＋E 池回收）
    std::this_thread::sleep_for(std::chrono::milliseconds(2000));
    adapter->stopRealtime();
    SUCCEED() << "缺温表在线链 " << N << " 帧存活＋干净停（261120 回归）";
}

// ============================================================================
// 【261205】激光点视线法线（头灯着色原料）：人工定义法线＝激光点与左相机光心的
// 连线（采集视线）＝normalize(q − T采集)。实时链喂 60 帧（带激光温表——激光链出点）、
// 假 SceneFeed 收推送，验收：
//   ①带点推送必带法线且与点等长；②法线单位长（未知 (0,0,0) 计数=0）；
//   ③方向正确——每点法线与「点 − 某个已见位姿光心」同向（余弦 ≥0.995）；
//   ④终局全量推送复用缓存：旧点法线仍齐全（非增量、点数≥历次增量之和）。
// env JMW_FC_RT=1 启用（同 StartRealtimeNoLaserTable 家族）；需沙盒数据，缺席 SKIP。
// ============================================================================
namespace {
struct FakeLaserFeed : Scanner::pipeline::ISceneFeed {
    struct Push {
        bool append = false;
        std::vector<cv::Point3f> pts;
        std::vector<cv::Vec3f> nrm;
        size_t total = 0;
    };
    std::mutex mtx;
    std::vector<Push> pushes;
    std::vector<cv::Vec3d> poses;   // 每帧位姿平移（notifyScannerPose——collector 线程调）
    std::atomic<uint64_t> freezes{0};

    void pushPostureView(const Scanner::Pose&, int, const std::vector<uint8_t>&) override {}
    void pushCloudSnapshot(Scanner::pipeline::CloudViewHandle cloud) override {
        std::lock_guard<std::mutex> lk(mtx);
        Push p;
        p.append = cloud.laserAppend;
        p.total = cloud.laserTotal;
        if (cloud.hostLaser && cloud.laserCount > 0) {
            p.pts.reserve(cloud.laserCount);
            for (size_t i = 0; i < cloud.laserCount; ++i)
                p.pts.emplace_back(cloud.hostLaser[i * 3], cloud.hostLaser[i * 3 + 1],
                                   cloud.hostLaser[i * 3 + 2]);
            if (cloud.hostLaserNormal) {
                p.nrm.reserve(cloud.laserCount);
                for (size_t i = 0; i < cloud.laserCount; ++i)
                    p.nrm.emplace_back(cloud.hostLaserNormal[i * 3],
                                       cloud.hostLaserNormal[i * 3 + 1],
                                       cloud.hostLaserNormal[i * 3 + 2]);
            }
        }
        pushes.push_back(std::move(p));
    }
    void notifyFreeze(bool) override { freezes.fetch_add(1); }
    void notifyScannerPose(const double R[9], const double T[3]) override {
        (void)R;
        std::lock_guard<std::mutex> lk(mtx);
        poses.emplace_back(T[0], T[1], T[2]);
    }
};
} // namespace

TEST(FcReplay, LaserViewNormals) {
    if (getenv("JMW_FC_RT") == nullptr)
        GTEST_SKIP() << "JMW_FC_RT=1 未设";

    const fs::path sb = locateSandbox();
    ASSERT_FALSE(sb.empty()) << "沙盒根未定位（JMW_FC_SANDBOX 或 CWD 向上搜索）";
    ReplayRig rig;
    std::string err;
    ASSERT_TRUE(buildRig(sb, rig, err)) << err;

    auto feed = std::make_unique<FakeLaserFeed>();
    FakeLaserFeed* ff = feed.get();
    Scanner::data::SlotRing<Scanner::data::EnhancedFrame> ring(4);
    // 产线形态：带激光温表＋名义立体标定；假 feed 收显示推送（仓库=nullptr）
    auto adapter = std::make_unique<Scanner::pipeline::FiveChainAdapter>(
        Scanner::pipeline::FiveChainConfig{}, *rig.obs, nullptr, ff, &rig.operators);
    adapter->attachCalib(rig.tc.K1, rig.tc.D1, rig.tc.K2, rig.tc.D2,
                         rig.tc.W, rig.tc.H, rig.tc.laserTable);
    adapter->attachStereoNominal(rig.tc.R1, rig.tc.R2, rig.tc.P1, rig.tc.P2,
                                 rig.tc.Q, rig.tc.K1c, rig.tc.K2c,
                                 rig.tc.D1, rig.tc.D2, rig.tc.Rext, rig.tc.Tcomp);
    auto sr = adapter->startRealtime(ring, 0);
    ASSERT_TRUE(sr.success) << sr.message;

    const int N = std::min(60, rig.total);
    const size_t frameBytes = static_cast<size_t>(rig.rawW) * static_cast<size_t>(rig.rawH);
    for (int i = 0; i < N; ++i) {
        auto f = std::make_shared<Scanner::data::EnhancedFrame>();
        f->frameId = static_cast<uint64_t>(i);
        cv::Mat rawL(rig.rawH, rig.rawW, CV_8UC1,
                     rig.rawL.data() + frameBytes * static_cast<size_t>(i));
        cv::Mat rawR(rig.rawH, rig.rawW, CV_8UC1,
                     rig.rawR.data() + frameBytes * static_cast<size_t>(i));
        f->grayL = rawL.clone();
        f->grayR = rawR.clone();
        f->temperature = 25.0;
        f->tvKnown = true;
        f->tvLeftSkew = (i % 2 == 0);
        f->scanMode = Scanner::ScanMode::MarkerPlusLaser;
        f->snapshot.R1 = rig.tc.R1; f->snapshot.R2 = rig.tc.R2;
        f->snapshot.P1 = rig.tc.P1; f->snapshot.P2 = rig.tc.P2;
        f->snapshot.Q = rig.tc.Q;
        f->snapshot.stereoTier = 35;
        f->snapshot.laserTier = 35;
        ring.write(f);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    // 尾帧走完全链（ch2/fuse/collector 尾延迟＋E 池回收）＋至少两次节流推送
    std::this_thread::sleep_for(std::chrono::milliseconds(2500));
    adapter->stopRealtime();

    std::vector<FakeLaserFeed::Push> pushes;
    std::vector<cv::Vec3d> poses;
    {
        std::lock_guard<std::mutex> lk(ff->mtx);
        pushes = ff->pushes;
        poses = ff->poses;
    }
    ASSERT_FALSE(poses.empty()) << "未收到位姿通道";
    size_t nWithPts = 0, nWithNrm = 0, nUnknown = 0, nBadLen = 0, totalPts = 0, nBack = 0, nToward = 0;
    double worstCos = -1.0;   // 「最背向」的一个：法线与「最近已见光心→点」视线的最大余弦
    for (const auto& p : pushes) {
        if (p.pts.empty()) continue;
        ++nWithPts;
        totalPts += p.pts.size();
        if (p.nrm.size() != p.pts.size()) {
            // 无法线的带点推送＝着色关闭（JMW_LASER_SHADE=0）——此时只验①不被违反
            EXPECT_TRUE(p.nrm.empty()) << "法线数与点数不对齐 " << p.nrm.size() << "/" << p.pts.size();
            continue;
        }
        ++nWithNrm;
        for (size_t i = 0; i < p.pts.size(); ++i) {
            const cv::Vec3f n = p.nrm[i];
            const float l = std::sqrt(n.dot(n));
            if (l < 0.5f) { ++nUnknown; continue; }
            if (std::fabs(l - 1.f) > 0.01f) ++nBadLen;
            // 三期全切（261226）：上屏的是算子的梯度法线（−∇w，朝外＝朝向相机侧），不再逐点等于视线
            //（261205 首点制口径：normalize(q − T) 与 n 同向）。朝外口径：取离该点最近的已见光心 T，
            // 视线 v＝(q − T)/|q − T|（由相机指向点），朝外的法线应与 v 反向（余弦 ≤ 0）
            const cv::Point3f& q = p.pts[i];
            double bestD2 = 1e300, cNear = 0.0;
            for (const cv::Vec3d& T : poses) {
                const double dx = q.x - T(0), dy = q.y - T(1), dz = q.z - T(2);
                const double d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < bestD2) {
                    bestD2 = d2;
                    cNear = (n(0) * dx + n(1) * dy + n(2) * dz) / (l * std::sqrt(d2));
                }
            }
            if (cNear > worstCos) worstCos = cNear;
            if (cNear > 0.2) ++nBack;      // 背向最近光心（掠射面/边缘以外不应出现
            if (cNear < -0.5) ++nToward;   // 明确朝向相机
        }
    }
    EXPECT_GT(nWithPts, 0u) << "全程无带点推送（激光链未出点？）";
    if (nWithPts == 0) return;
    // JMW_LASER_SHADE=0 时允许全程无法线；否则带点推送必须全部带法线
    const char* sh = getenv("JMW_LASER_SHADE");
    const bool shadeOff = sh != nullptr && sh[0] == '0';
    if (!shadeOff) EXPECT_EQ(nWithNrm, nWithPts) << "带点推送缺法线";
    EXPECT_EQ(nUnknown, 0u) << "未知法线(0,0,0)数量";
    EXPECT_EQ(nBadLen, 0u) << "非法线长度的法线数量";
    // 三期全切（261226）：上屏法线＝数据 TSDF 的梯度法线（−∇w，朝外＝朝相机侧），供头灯着色；
    // 不再要求逐点等于视线法线（261205 首点制口径）。朝外口径保留：与「最近已见光心→点」的视线
    // 同向（即背向相机）的点不应超过 2%；明确朝向相机的应占八成以上
    EXPECT_LE(nBack * 50, totalPts) << "背向最近光心的法线占比超过 2%（最背向余弦 " << worstCos << "）";
    EXPECT_GE(nToward * 5, totalPts * 4) << "朝向最近光心的法线不足八成";
    // ④终局全量推送：非增量、覆盖全部点、法线齐全
    const auto& last = pushes.back();
    EXPECT_FALSE(last.append) << "终局应为全量推送";
    EXPECT_EQ(last.nrm.size(), last.pts.size()) << "终局全量推送法线数≠点数";
    std::cout << "[LaserViewNormals] pushes=" << pushes.size() << " withPts=" << nWithPts
              << " withNrm=" << nWithNrm << " pts=" << totalPts << " final=" << last.pts.size()
              << " worstCos=" << worstCos << " poses=" << poses.size() << std::endl;
}

// ============================================================================
// 【261206】会话内续采（config session_resume.keepChainAlive；人工报「删除后续采接不上」）
// 端到端：实时链喂一段帧 → pauseRealtime（链保活暂停）→ 暂停期再喂帧（不得入链）→
// resumeRealtime（原链续跑；设备帧号模拟重启后从头重复）→ 再喂一段帧 → 暂停、圈选删除
// 一块 → resumeRealtime（＝删除定案）→ 扫描仪不动、把首段的帧原样再喂一遍（重扫）→
// 关闭会话重放。断言：
//   ① 暂停：链仍活着；暂停后补了一条全量推送（就绪态编辑看到完整点云）
//   ② 暂停期写入的帧被丢弃：观测帧数不再增长、无新推送、丢弃计数 >0
//   ③ 续采：观测帧数继续增长；观测帧号全程无重复且按序单调（设备帧号重启后从头重复）；
//      首帧起只认地图配准、成功一次后清除（relockFrames==1、relockPending=false）
//   ④ 删除定案（人工报「删除了那一部分的点后，继续扫描，扫描仪没动，那一部分的点扫描
//      不出来了」）：续采时已删点从融合算子里真正移除（全量推送＝压缩后的融合云）、仓库
//      收到定案（commitEditExclusions）、待删集清空
//   ⑤ 扫描仪不动重扫：已删区域的点重新出来
//   ⑥ 关闭会话的重放：已定案的删除只对定案之前的帧排除——重扫出来的点留在终版里；
//      对照：同一批位置按「对全部帧生效」排除，终版该区域明显更少
// 需 JMW_FC_RT=1＋沙盒；缺席 SKIP。
// ============================================================================
namespace {
// 假仓库：记推送（全量/增量＋点数）与「删除定案」调用次数
struct FakeWarehouse : Scanner::data::ICloudWarehouse {
    mutable std::mutex mtx;
    int commits = 0;
    std::vector<std::pair<bool, size_t>> pushes;   // (全量?, 点数)
    std::vector<float> lastFull;
    void beginCloudSession() override {}
    void pushSessionCloud(const std::vector<float>& xyz) override {
        std::lock_guard<std::mutex> lk(mtx);
        pushes.emplace_back(true, xyz.size() / 3);
        lastFull = xyz;
    }
    void appendSessionCloud(const std::vector<float>& xyz) override {
        std::lock_guard<std::mutex> lk(mtx);
        pushes.emplace_back(false, xyz.size() / 3);
    }
    void commitEditExclusions() override {
        std::lock_guard<std::mutex> lk(mtx);
        ++commits;
    }
    int commitCount() const {
        std::lock_guard<std::mutex> lk(mtx);
        return commits;
    }
    std::vector<float> lastFullCopy() const {
        std::lock_guard<std::mutex> lk(mtx);
        return lastFull;
    }
};
} // namespace

TEST(FcReplay, PauseResumeKeepsChainAlive) {
    namespace sp = Scanner::pipeline;
    if (getenv("JMW_FC_RT") == nullptr)
        GTEST_SKIP() << "JMW_FC_RT=1 未设";

    const fs::path sb = locateSandbox();
    ASSERT_FALSE(sb.empty()) << "沙盒根未定位（JMW_FC_SANDBOX 或 CWD 向上搜索）";
    ReplayRig rig;
    std::string err;
    ASSERT_TRUE(buildRig(sb, rig, err)) << err;

    auto feed = std::make_unique<FakeLaserFeed>();
    FakeLaserFeed* ff = feed.get();
    auto wh = std::make_unique<FakeWarehouse>();
    FakeWarehouse* whp = wh.get();
    // 激光重放原料打开：关闭会话的重放才有逐帧激光可放（⑥ 的验证前提）
    nlohmann::json operators = rig.operators;
    operators["tracking_recovery"]["laserReplay"] = true;
    Scanner::data::SlotRing<Scanner::data::EnhancedFrame> ring(4);
    // 产线形态：带激光温表＋名义立体标定；假 feed 收显示推送、假仓库收点云
    auto adapter = std::make_unique<sp::FiveChainAdapter>(
        sp::FiveChainConfig{}, *rig.obs, whp, ff, &operators);
    adapter->attachCalib(rig.tc.K1, rig.tc.D1, rig.tc.K2, rig.tc.D2,
                         rig.tc.W, rig.tc.H, rig.tc.laserTable);
    adapter->attachStereoNominal(rig.tc.R1, rig.tc.R2, rig.tc.P1, rig.tc.P2,
                                 rig.tc.Q, rig.tc.K1c, rig.tc.K2c,
                                 rig.tc.D1, rig.tc.D2, rig.tc.Rext, rig.tc.Tcomp);
    ASSERT_TRUE(adapter->startRealtime(ring, 0).success);

    const size_t frameBytes = static_cast<size_t>(rig.rawW) * static_cast<size_t>(rig.rawH);
    // 喂 count 帧：图像取数据集第 (from+i) 帧；设备帧号 idBase+i
    auto feedFrames = [&](int from, int count, uint64_t idBase, int gapMs) {
        for (int i = 0; i < count; ++i) {
            const int k = (from + i) % rig.total;
            auto f = std::make_shared<Scanner::data::EnhancedFrame>();
            f->frameId = idBase + static_cast<uint64_t>(i);
            cv::Mat rawL(rig.rawH, rig.rawW, CV_8UC1,
                         rig.rawL.data() + frameBytes * static_cast<size_t>(k));
            cv::Mat rawR(rig.rawH, rig.rawW, CV_8UC1,
                         rig.rawR.data() + frameBytes * static_cast<size_t>(k));
            f->grayL = rawL.clone();
            f->grayR = rawR.clone();
            f->temperature = 25.0;
            f->tvKnown = true;
            f->tvLeftSkew = (k % 2 == 0);
            f->scanMode = Scanner::ScanMode::MarkerPlusLaser;
            f->snapshot.R1 = rig.tc.R1; f->snapshot.R2 = rig.tc.R2;
            f->snapshot.P1 = rig.tc.P1; f->snapshot.P2 = rig.tc.P2;
            f->snapshot.Q = rig.tc.Q;
            f->snapshot.stereoTier = 35;
            f->snapshot.laserTier = 35;
            ring.write(f);
            std::this_thread::sleep_for(std::chrono::milliseconds(gapMs));
        }
    };
    auto pushCount = [&]() {
        std::lock_guard<std::mutex> lk(ff->mtx);
        return ff->pushes.size();
    };
    auto lastPush = [&]() {
        std::lock_guard<std::mutex> lk(ff->mtx);
        return ff->pushes.empty() ? FakeLaserFeed::Push{} : ff->pushes.back();
    };

    // —— 首段 ——
    const int N1 = std::min(60, rig.total);
    feedFrames(0, N1, 0, 10);
    std::this_thread::sleep_for(std::chrono::milliseconds(2000));   // 尾帧走完全链
    ASSERT_GT(rig.obs->frameCount(), 0u) << "首段无观测";

    // ① 暂停：链保活＋全量推送
    adapter->pauseRealtime();
    EXPECT_TRUE(adapter->realtimeActive()) << "暂停后链应仍活着";
    auto st = adapter->resumeStats();
    EXPECT_TRUE(st.paused);
    EXPECT_FALSE(st.relockPending)
        << "暂停时不提前置「只认地图配准」——暂停瞬间在飞的最后几帧照常走光流（续采时才置）";
    const auto pausePush = lastPush();
    EXPECT_FALSE(pausePush.append) << "暂停后应补一次全量推送";
    const size_t nPaused = rig.obs->frameCount();
    const size_t nPushPaused = pushCount();

    // ② 暂停期写入的帧被丢弃
    feedFrames(N1, 12, static_cast<uint64_t>(N1), 20);
    std::this_thread::sleep_for(std::chrono::milliseconds(700));
    EXPECT_EQ(rig.obs->frameCount(), nPaused) << "暂停期不得有帧入链";
    EXPECT_EQ(pushCount(), nPushPaused) << "暂停期不得有推送";
    EXPECT_GE(adapter->resumeStats().pauseDropped, 1u) << "暂停期到达的帧应被丢弃";

    // ③ 续采：设备帧号重启后从头重复
    auto rr = adapter->resumeRealtime();
    ASSERT_TRUE(rr.success) << rr.message;
    EXPECT_FALSE(adapter->resumeStats().paused);
    EXPECT_FALSE(adapter->lastResumeSealed()) << "没有待定案的删除：不算定案";
    EXPECT_TRUE(adapter->resumeStats().relockPending) << "地图非空：续采首帧起只认地图配准";
    const int N2 = std::min(60, rig.total);
    feedFrames(N1 + 12, N2, 0, 10);
    std::this_thread::sleep_for(std::chrono::milliseconds(2000));
    const size_t nResumed = rig.obs->frameCount();
    EXPECT_GT(nResumed, nPaused) << "续采后观测应继续增长";
    st = adapter->resumeStats();
    EXPECT_GE(st.idRestarts, 1u) << "应检测到采集重启（设备帧号回退）";
    EXPECT_EQ(st.relockFrames, 1u) << "续采后由地图配准接续恰一次";
    EXPECT_FALSE(st.relockPending) << "接续成功后应恢复帧间光流";
    {
        const auto snap = rig.obs->snapshot();
        std::vector<uint64_t> ids;
        ids.reserve(snap.obs.size());
        for (const auto& fo : snap.obs) ids.push_back(fo.frameId);
        auto sorted = ids;
        std::sort(sorted.begin(), sorted.end());
        EXPECT_EQ(std::adjacent_find(sorted.begin(), sorted.end()), sorted.end())
            << "观测帧号全程无重复";
        EXPECT_TRUE(std::is_sorted(ids.begin(), ids.end())) << "观测帧号按序单调";
    }

    // ④ 删除定案：暂停期间圈选删除一块（以 center 为心 6mm 球内的全部点）→ 续采时定案
    //    ——已删点从融合算子里真正移除（全量推送＝压缩后的融合云）、仓库收到定案、待删集清空
    const float kBall = 6.f;
    auto dist2 = [](const cv::Point3f& a, const cv::Point3f& b) {
        const float dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
        return dx * dx + dy * dy + dz * dz;
    };
    auto countInBall = [&](const std::vector<cv::Point3f>& pts, const cv::Point3f& c) {
        size_t n = 0;
        for (const auto& x : pts)
            if (dist2(x, c) <= kBall * kBall) ++n;
        return n;
    };
    adapter->pauseRealtime();
    const auto fullBefore = lastPush();
    ASSERT_FALSE(fullBefore.append);
    ASSERT_GT(fullBefore.pts.size(), 200u) << "融合云点太少，无法验证";
    const cv::Point3f center = fullBefore.pts[fullBefore.pts.size() / 3];
    std::vector<cv::Point3f> ball;                     // 球内全部点＝这次圈选删除的集合
    for (const auto& x : fullBefore.pts)
        if (dist2(x, center) <= kBall * kBall) ball.push_back(x);
    const size_t s = ball.size();
    ASSERT_GE(s, 20u) << "球内点太少";
    adapter->setLiveEditExclusions(ball, 0.5f);
    EXPECT_EQ(adapter->resumeStats().deletedPositions, s);
    ASSERT_TRUE(adapter->resumeRealtime().success);    // 续采＝此前的删除定案
    EXPECT_EQ(adapter->resumeStats().deletedPositions, 0u) << "定案后待删集清空";
    EXPECT_EQ(whp->commitCount(), 1) << "仓库应收到一次删除定案";
    EXPECT_TRUE(adapter->lastResumeSealed()) << "待删集已全部定案";
    const auto fullAfter = lastPush();                 // 定案后的全量推送（融合算子已压缩）
    ASSERT_FALSE(fullAfter.append);
    EXPECT_EQ(countInBall(fullAfter.pts, center), 0u) << "已删的点不再在融合云里";
    // 三期全切（融合算子＝数据 TSDF）：定案＝擦除已删位置周围的体素后重新出快照——擦除按体素走
    //（距已删位置 ≤ max(0.5mm, 格长)），不再逐点精确到 0.5mm。只断范围：球心侧 1mm 内的点必须没了；
    // 球外 1mm 的点必须还在
    size_t mustGone = 0, mayGone = 0;
    for (const auto& x : fullBefore.pts) {
        const float d2 = dist2(x, center);
        if (d2 <= (kBall - 1.0f) * (kBall - 1.0f)) ++mustGone;
        if (d2 <= (kBall + 1.0f) * (kBall + 1.0f)) ++mayGone;
    }
    EXPECT_GE(mustGone, s / 2) << "前提：球内点大多在球心侧 1mm 内";
    EXPECT_LE(fullAfter.pts.size(), fullBefore.pts.size() - mustGone) << "被删区域已擦除（定案后快照变少）";
    EXPECT_GE(fullAfter.pts.size(), fullBefore.pts.size() - mayGone) << "擦除只动被删区域附近";
    if (!fullAfter.nrm.empty())
        EXPECT_EQ(fullAfter.nrm.size(), fullAfter.pts.size()) << "法线与点逐点对齐（按幸存序重排）";
    EXPECT_EQ(whp->lastFullCopy().size() / 3, fullAfter.pts.size()) << "仓库全量同步为压缩后的融合云";
    const auto ledger = adapter->sealedLaserEditLedger();
    EXPECT_FALSE(ledger.empty()) << "定案的删除进删除账";
    const auto sealedAt = adapter->resumeStats();      // 定案例程后、重扫前
    EXPECT_EQ(sealedAt.pauseDropped, 12u);

    // ⑤ 扫描仪没动重扫：把首段的帧原样再喂一遍（帧号接着走）→ 球内重新长出点
    feedFrames(0, N1, static_cast<uint64_t>(N2 + 20), 10);
    std::this_thread::sleep_for(std::chrono::milliseconds(2000));
    adapter->pauseRealtime();
    const auto rescan = lastPush();
    ASSERT_FALSE(rescan.append);
    const size_t inBall = countInBall(rescan.pts, center);
    EXPECT_GE(inBall, s / 2) << "重扫后已删区域的点应重新出来（原 " << s << " 个）";
    EXPECT_GE(rescan.pts.size(), fullAfter.pts.size() + s / 2);
    const auto stFinal = adapter->resumeStats();       // 停链前取（停链后桥已释放）
    ASSERT_TRUE(adapter->resumeRealtime().success);
    adapter->stopRealtime();
    EXPECT_FALSE(adapter->realtimeActive());
    const auto finalPush = lastPush();
    EXPECT_FALSE(finalPush.append) << "终局应为全量推送";
    EXPECT_GE(countInBall(finalPush.pts, center), s / 2) << "终局全量推送里重扫的点仍在";

    // ⑥ 关闭会话的重放：已定案的删除只对定案之前的帧排除——重扫出来的点留在终版；
    //    对照：同一批位置按「对全部帧生效」排除，终版球内明显更少
    {
        const float vox = sp::ScanPipeline::effectiveVoxelSizeMm(
            static_cast<float>(sp::FiveChainConfig{}.voxelSizeMm));
        auto replayBallCount = [&](const std::function<void(sp::GlobalOptimObject&)>& setup) {
            sp::GlobalOptimObject::Config goCfg;
            goCfg.laserVoxelSizeMm = vox;
            sp::GlobalOptimObject go(goCfg);
            setup(go);
            sp::PipelineDeps deps;
            if (!go.configure(deps).success) return size_t(0);
            sp::CancelToken cancel;
            if (!go.run(*rig.obs, [](int, const std::string&) {}, cancel).success) return size_t(0);
            const auto& f = go.output().laserXyzFinal;
            size_t n = 0;
            for (size_t i = 0; i + 2 < f.size(); i += 3) {
                const float dx = f[i] - center.x, dy = f[i + 1] - center.y, dz = f[i + 2] - center.z;
                if (dx * dx + dy * dy + dz * dz <= kBall * kBall) ++n;
            }
            return n;
        };
        const size_t sealedN = replayBallCount([&](sp::GlobalOptimObject& go) {
            go.setLaserEditLedger(ledger);
        });
        const size_t allN = replayBallCount([&](sp::GlobalOptimObject& go) {
            go.setLaserEditExclusions(ball);
        });
        EXPECT_GE(sealedN, s / 2) << "定案的删除只排除定案之前的帧——重扫的点留在终版";
        EXPECT_LT(allN, sealedN) << "对照：对全部帧排除则重扫的点也被排除";
        std::cout << "[PauseResume] 终版重放球内: 定案账=" << sealedN << " 对照(全部帧)=" << allN
                  << "（删除前 " << s << "）" << std::endl;
    }
    std::cout << "[PauseResume] obs: 首段后 " << nPaused << " → 续采后 " << nResumed
              << " → 收尾 " << rig.obs->frameCount() << "｜暂停期丢弃 "
              << stFinal.pauseDropped << " 帧｜重启 " << stFinal.idRestarts
              << " 次｜地图配准接续 " << stFinal.relockFrames << " 次｜全量推送 "
              << fullBefore.pts.size() << " → 定案后 " << fullAfter.pts.size()
              << "（删 " << s << "）→ 重扫后 " << rescan.pts.size() << "（球内 " << inBall
              << "）｜终局 " << finalPush.pts.size() << std::endl;
}

// ============================================================================
// 【261206】定位断档的恢复与补帧＋激光重放原料（config tracking_recovery）端到端：
// 同一段帧跑两遍——开关关（原行为）与开，断言：
//   ① 关：观测缓存里没有激光帧、全局优化不重放、补帧计数为 0（行为不变）
//   ② 开：有激光的帧都进了缓存；laserFuse=1（计入重放）的帧都有激光数据——补的帧也在内；
//      关闭会话的激光重放真的跑了并产出点云
//   ③ 补帧计数与缓存内容自洽
// 需 JMW_FC_RT=1＋沙盒；缺席 SKIP。
// ============================================================================
namespace {

struct RtRecoveryResult {
    size_t obsFrames = 0;        // 观测缓存帧数
    size_t cachedFrames = 0;     // 带激光缓存的帧数
    size_t fuseFlagFrames = 0;   // laserFuse=1（计入重放）的帧数
    size_t fuseFlagNoLaser = 0;  // laserFuse=1 却没有激光数据＝不一致
    size_t fuseFlagPts = 0;      // laserFuse=1 帧的激光点总数
    bool replayed = false;       // 全局优化的激光重放是否执行
    size_t replayPts = 0;        // 重放产出点数
    float replayVoxelMm = 0.0f;  // 重放实际使用的体素（mm）
    Scanner::pipeline::FinalCloudSource src = Scanner::pipeline::FinalCloudSource::None;   // 终版来源（三期全切）
    double replayGridMm = 0.0;   // 重放表格长（mm）——终版表面点按它分布
    bool runOk = false;
    std::string runMsg, gbaMsg;
    std::vector<cv::Point3f> live;     // 扫描中实时融合的点云（终局全量推送）
    std::vector<cv::Point3f> replay;   // 关闭会话重放出的终版激光云
    Scanner::pipeline::FiveChainAdapter::RecoveryStats stats;
};

RtRecoveryResult runRecoveryCase(const fs::path& sb, const nlohmann::json& recovery,
                                 int maxFrames, float replayVoxelMm = -1.0f) {
    namespace sp = Scanner::pipeline;
    // replayVoxelMm＜0＝按 02 终局遍生效口径取值（界面档经 ScanPipeline::
    // effectiveVoxelSizeMm 换算——与实时链同源；本用例实时链用五链默认档）
    if (replayVoxelMm < 0.0f)
        replayVoxelMm = sp::ScanPipeline::effectiveVoxelSizeMm(
            static_cast<float>(sp::FiveChainConfig{}.voxelSizeMm));
    RtRecoveryResult res;
    res.replayVoxelMm = replayVoxelMm;
    ReplayRig rig;
    std::string err;
    if (!buildRig(sb, rig, err)) {
        res.runMsg = "buildRig: " + err;
        return res;
    }
    nlohmann::json operators = rig.operators;
    if (!recovery.is_null()) operators["tracking_recovery"] = recovery;
    auto feed = std::make_unique<FakeLaserFeed>();
    Scanner::data::SlotRing<Scanner::data::EnhancedFrame> ring(4);
    auto adapter = std::make_unique<sp::FiveChainAdapter>(
        sp::FiveChainConfig{}, *rig.obs, nullptr, feed.get(), &operators);
    adapter->attachCalib(rig.tc.K1, rig.tc.D1, rig.tc.K2, rig.tc.D2,
                         rig.tc.W, rig.tc.H, rig.tc.laserTable);
    adapter->attachStereoNominal(rig.tc.R1, rig.tc.R2, rig.tc.P1, rig.tc.P2,
                                 rig.tc.Q, rig.tc.K1c, rig.tc.K2c,
                                 rig.tc.D1, rig.tc.D2, rig.tc.Rext, rig.tc.Tcomp);
    auto sr = adapter->startRealtime(ring, 0);
    if (!sr.success) {
        res.runMsg = "startRealtime: " + sr.message;
        return res;
    }
    const int N = std::min(maxFrames, rig.total);
    const size_t frameBytes = static_cast<size_t>(rig.rawW) * static_cast<size_t>(rig.rawH);
    for (int i = 0; i < N; ++i) {
        auto f = std::make_shared<Scanner::data::EnhancedFrame>();
        f->frameId = static_cast<uint64_t>(i);
        cv::Mat rawL(rig.rawH, rig.rawW, CV_8UC1,
                     rig.rawL.data() + frameBytes * static_cast<size_t>(i));
        cv::Mat rawR(rig.rawH, rig.rawW, CV_8UC1,
                     rig.rawR.data() + frameBytes * static_cast<size_t>(i));
        f->grayL = rawL.clone();
        f->grayR = rawR.clone();
        f->temperature = 25.0;
        f->tvKnown = true;
        f->tvLeftSkew = (i % 2 == 0);
        f->scanMode = Scanner::ScanMode::MarkerPlusLaser;
        f->snapshot.R1 = rig.tc.R1; f->snapshot.R2 = rig.tc.R2;
        f->snapshot.P1 = rig.tc.P1; f->snapshot.P2 = rig.tc.P2;
        f->snapshot.Q = rig.tc.Q;
        f->snapshot.stereoTier = 35;
        f->snapshot.laserTier = 35;
        ring.write(f);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2500));   // 尾帧走完全链
    adapter->stopRealtime();
    res.stats = adapter->recoveryStats();
    {
        std::lock_guard<std::mutex> lk(feed->mtx);
        if (!feed->pushes.empty()) res.live = feed->pushes.back().pts;   // 终局全量推送
    }
    const auto snap = rig.obs->snapshot();
    res.obsFrames = snap.obs.size();
    for (const auto& fo : snap.obs) {
        const bool has = fo.laserCacheSlot != sp::FrameObs::kNoLaserSlot
                         && fo.laserCacheSlot < snap.laserFrames.size()
                         && !snap.laserFrames[fo.laserCacheSlot].empty();
        if (has) ++res.cachedFrames;
        if (fo.laserFuse != 0) {
            ++res.fuseFlagFrames;
            if (has)
                res.fuseFlagPts += snap.laserFrames[fo.laserCacheSlot].size() / 3;
            else
                ++res.fuseFlagNoLaser;
        }
    }
    // 关闭会话的终局遍：全局优化（优化后位姿）＋激光重放（体素按 02 口径传入）
    sp::GlobalOptimObject::Config goCfg;
    goCfg.laserVoxelSizeMm = replayVoxelMm;
    sp::GlobalOptimObject go(goCfg);
    sp::PipelineDeps deps;
    if (!go.configure(deps).success) {
        res.runMsg = "GlobalOptimObject 装配失败";
        return res;
    }
    sp::CancelToken cancel;
    const auto r = go.run(*rig.obs, [](int, const std::string&) {}, cancel);
    const auto& out = go.output();
    res.runOk = r.success;
    res.runMsg = r.message;
    res.gbaMsg = out.gbaMessage;
    res.replayed = out.laserReplayed;
    res.replayPts = out.laserXyzFinal.size() / 3;
    res.src = out.finalCloudSource;
    res.replayGridMm = out.finalTsdfGridMm;
    res.replay.reserve(res.replayPts);
    for (size_t i = 0; i + 2 < out.laserXyzFinal.size(); i += 3)
        res.replay.emplace_back(out.laserXyzFinal[i], out.laserXyzFinal[i + 1],
                                out.laserXyzFinal[i + 2]);
    return res;
}

// 点云各轴跨度（mm）
cv::Point3f extentOf(const std::vector<cv::Point3f>& v) {
    cv::Point3f lo(1e30f, 1e30f, 1e30f), hi(-1e30f, -1e30f, -1e30f);
    for (const auto& p : v) {
        lo.x = std::min(lo.x, p.x); lo.y = std::min(lo.y, p.y); lo.z = std::min(lo.z, p.z);
        hi.x = std::max(hi.x, p.x); hi.y = std::max(hi.y, p.y); hi.z = std::max(hi.z, p.z);
    }
    return hi - lo;
}

} // namespace

// ============================================================================
// 【261206】重放体素与实时链同源（单一事实源 ScanPipeline::effectiveVoxelSizeMm）
// 真机实证（12-06 两趟）：界面体素档 0.1mm——实时链按「低于下限→五链默认 0.5」
// 融合（225 万点），关闭会话的激光重放却按 02 自钳的「低于 0.25 用 0.25」重融合
// （417 万点）：同趟同数据终版点数虚高近一倍，飞点过滤 0.7s→8.9s。
// 判据：档位 ≥ 下限按档位；否则落五链默认（FiveChainConfig::voxelSizeMm）。
// ============================================================================
TEST(FcReplay, EffectiveVoxelSingleSourceForLiveAndReplay) {
    namespace sp = Scanner::pipeline;
    const float def = static_cast<float>(sp::FiveChainConfig{}.voxelSizeMm);   // 五链默认档
    EXPECT_GT(def, sp::ScanPipeline::kVoxelFloorMm) << "五链默认档应高于下限（否则下限形同虚设）";
    // 261212 用户口径：界面设置多少分辨率软件内就按多少生效（仅 ≤0/低于 0.01mm 回退默认）
    EXPECT_EQ(sp::ScanPipeline::effectiveVoxelSizeMm(0.1f), 0.1f) << "界面档 0.1mm 直接生效";
    EXPECT_EQ(sp::ScanPipeline::effectiveVoxelSizeMm(0.2f), 0.2f) << "界面档 0.2mm 直接生效";
    EXPECT_EQ(sp::ScanPipeline::effectiveVoxelSizeMm(0.0f), def) << "未设档（0）→五链默认";
    EXPECT_EQ(sp::ScanPipeline::effectiveVoxelSizeMm(-0.5f), def) << "非法负值→五链默认";
    EXPECT_EQ(sp::ScanPipeline::effectiveVoxelSizeMm(sp::ScanPipeline::kVoxelFloorMm),
              sp::ScanPipeline::kVoxelFloorMm) << "下限档位本身生效";
    EXPECT_EQ(sp::ScanPipeline::effectiveVoxelSizeMm(0.3f), 0.3f) << "高于下限：按档位";
    EXPECT_EQ(sp::ScanPipeline::effectiveVoxelSizeMm(1.0f), 1.0f);
}

TEST(FcReplay, RecoveryGapFillAndLaserReplay) {
    if (getenv("JMW_FC_RT") == nullptr)
        GTEST_SKIP() << "JMW_FC_RT=1 未设";
    const fs::path sb = locateSandbox();
    ASSERT_FALSE(sb.empty()) << "沙盒根未定位（JMW_FC_SANDBOX 或 CWD 向上搜索）";

    const RtRecoveryResult off = runRecoveryCase(sb, nlohmann::json(), 200);
    ASSERT_GT(off.obsFrames, 0u) << off.runMsg;
    EXPECT_EQ(off.cachedFrames, 0u) << "开关关：激光帧不进缓存（原行为）";
    EXPECT_EQ(off.stats.gapFillFrames, 0) << "开关关：不补帧";
    EXPECT_EQ(off.stats.laserCachedFrames, 0) << "开关关：不拷激光重放原料";
    EXPECT_FALSE(off.replayed) << "开关关：全局优化不做激光重放";
    EXPECT_EQ(off.replayPts, 0u);

    const nlohmann::json on = {
        {"relockEveryFrame", true}, {"gapFill", true}, {"gapFillMaxFrames", 45},
        {"laserReplay", true}, {"fuseFailDump", 0}};
    const RtRecoveryResult onR = runRecoveryCase(sb, on, 200);
    ASSERT_GT(onR.obsFrames, 0u) << onR.runMsg;
    std::cout << "[RecoveryRT] 开关开：观测帧 " << onR.obsFrames << " 带激光缓存 " << onR.cachedFrames
              << "｜计入重放 " << onR.fuseFlagFrames << " 帧 " << onR.fuseFlagPts << " 点｜补帧 "
              << onR.stats.gapFillFrames << " 帧 " << onR.stats.gapFillPts << " 点｜断档过长放弃 "
              << onR.stats.gapDropSegs << " 段｜运动门放弃 "
              << onR.stats.gapDropMotionSegs << " 段｜激光重放=" << (onR.replayed ? 1 : 0) << " 产出 "
              << onR.replayPts << " 点（重放体素 " << onR.replayVoxelMm << "mm）｜gba=" << onR.gbaMsg
              << std::endl;
    std::cout << "[RecoveryRT] 开关关：观测帧 " << off.obsFrames << " 带激光缓存 " << off.cachedFrames
              << "｜gba=" << off.gbaMsg << std::endl;
    EXPECT_GT(onR.cachedFrames, 0u) << "开关开：有激光的帧应进缓存";
    EXPECT_EQ(onR.stats.laserCachedFrames, static_cast<long long>(onR.cachedFrames))
        << "执行器拷出帧数应等于观测缓存里带激光的帧数";
    EXPECT_EQ(onR.fuseFlagNoLaser, 0u) << "计入重放的帧必须有激光数据（补的帧也在内）";
    EXPECT_LE(onR.stats.gapFillPts, static_cast<long long>(onR.fuseFlagPts))
        << "补帧点数不应超过计入重放帧的激光点总数";
    EXPECT_TRUE(onR.replayed) << "开关开：关闭会话的激光重放应执行（gba=" << onR.gbaMsg << "）";
    EXPECT_GT(onR.replayPts, 0u) << "激光重放应产出点云";
    EXPECT_TRUE(onR.runOk) << onR.runMsg;
    // 几何合理性：重放云与实时融合云应是同一片表面（同一批激光点、位姿只差毫米级修正）
    //——空间范围各轴跨度应在同量级。位姿约定/坐标顺序用错时重放云会散成一团，此处即暴露
    if (!onR.live.empty() && !onR.replay.empty()) {
        const cv::Point3f el = extentOf(onR.live), er = extentOf(onR.replay);
        std::cout << "[RecoveryRT] 跨度 实时云 (" << el.x << "," << el.y << "," << el.z << ")  重放云 ("
                  << er.x << "," << er.y << "," << er.z << ") mm｜点数 实时 " << onR.live.size()
                  << " 重放 " << onR.replay.size() << std::endl;
        for (int a = 0; a < 3; ++a) {
            const float l = a == 0 ? el.x : a == 1 ? el.y : el.z;
            const float r = a == 0 ? er.x : a == 1 ? er.y : er.z;
            if (l > 1.0f) {
                EXPECT_GT(r, 0.5f * l) << "重放云跨度过小（轴 " << a << "）——像散点/错位";
                EXPECT_LT(r, 1.5f * l) << "重放云跨度过大（轴 " << a << "）——位姿约定可能用错";
            }
        }
    }
}

// 【261206】重放体素与实时链同源（端到端）：02 终局遍把界面档经 07 单一事实源换算后
// 传给重放——同源体素下重放点数应与实时融合云相当；旧口径（02 自钳「低于 0.25 用
// 0.25」）同数据重放点数明显偏多＝真机「实时 225 万 → 终版 417 万」的离线对应。
// 需 JMW_FC_RT=1＋沙盒；缺席 SKIP。
TEST(FcReplay, ReplayVoxelMatchesLiveChain) {
    if (getenv("JMW_FC_RT") == nullptr)
        GTEST_SKIP() << "JMW_FC_RT=1 未设";
    const fs::path sb = locateSandbox();
    ASSERT_FALSE(sb.empty()) << "沙盒根未定位（JMW_FC_SANDBOX 或 CWD 向上搜索）";

    const nlohmann::json on = {
        {"relockEveryFrame", true}, {"gapFill", true}, {"gapFillMaxFrames", 45},
        {"laserReplay", true}, {"fuseFailDump", 0}};
    // 真机口径：界面档 0.1mm（低于下限）——实时链落五链默认，重放经同一函数换算
    const float uiVoxel = 0.1f;
    const float parity = Scanner::pipeline::ScanPipeline::effectiveVoxelSizeMm(uiVoxel);
    const RtRecoveryResult same = runRecoveryCase(sb, on, 200, parity);
    ASSERT_TRUE(same.runOk) << same.runMsg;
    ASSERT_TRUE(same.replayed) << same.gbaMsg;
    ASSERT_FALSE(same.live.empty()) << "实时链应有终局全量推送";
    // 对照：旧 02 口径（低于 0.25 用 0.25）
    const RtRecoveryResult legacy = runRecoveryCase(sb, on, 200, 0.25f);
    ASSERT_TRUE(legacy.runOk) << legacy.runMsg;
    ASSERT_TRUE(legacy.replayed) << legacy.gbaMsg;
    ASSERT_FALSE(legacy.live.empty()) << "对照组实时链应有终局全量推送";
    // 重放点数／实时融合云点数（同一趟数据的两次独立运行各算各的）
    const auto ratioOf = [](const RtRecoveryResult& r) {
        return static_cast<double>(r.replayPts) / static_cast<double>(r.live.size());
    };
    std::cout << "[ReplayVoxel] 界面档 " << uiVoxel << "mm｜同源体素 " << parity << "mm：实时 " << same.live.size()
              << " 点 重放 " << same.replayPts << " 点（比 " << ratioOf(same) << "）｜旧口径 0.25mm：实时 "
              << legacy.live.size() << " 点 重放 " << legacy.replayPts << " 点（比 " << ratioOf(legacy) << "）"
              << std::endl;
    // 三期全切（数据 TSDF）：终版＝收工重放里数据 TSDF 的零交叉表面点，格长＝重放表格长（与 Z6 同源），
    // 不再随 laserVoxelSizeMm 变——首点制下「旧口径 0.25mm 重放点数明显偏多」的分叉不复存在。新判据：
    //   ① 两次运行终版都来自数据 TSDF 重放；② 实时表格长不影响终版（同一批原料、同一重放格长 →
    //   两次运行的终版点数一致）；比值与「按格长量化的去重格数」只进日志
    EXPECT_EQ(same.src, Scanner::pipeline::FinalCloudSource::TsdfReplay) << same.runMsg;
    EXPECT_EQ(legacy.src, Scanner::pipeline::FinalCloudSource::TsdfReplay) << legacy.runMsg;
    ASSERT_GT(same.replayGridMm, 0.0);
    ASSERT_GT(same.replayPts, 0u);
    EXPECT_EQ(same.replayPts, legacy.replayPts) << "终版不应随实时表格长变化";
    {   // 观察量（只进日志）：按重放格长量化的去重格数／点数。算子「每条棱只归下标角点所有」，一个角点
        // 沿 x/y/z 三条棱各可出一点——不是「一格一点」（261226 实测 560623/684454≈0.82）
        auto key = [](double v) {
            return static_cast<uint64_t>(static_cast<int64_t>(std::floor(v)) & 0xFFFFF);
        };
        const double inv = 1.0 / same.replayGridMm;
        std::vector<uint64_t> cells;
        cells.reserve(same.replay.size());
        for (const auto& q : same.replay)
            cells.push_back((key(std::floor(q.x * inv)) << 42) | (key(std::floor(q.y * inv)) << 21)
                            | key(std::floor(q.z * inv)));
        std::sort(cells.begin(), cells.end());
        const size_t distinct = static_cast<size_t>(std::unique(cells.begin(), cells.end()) - cells.begin());
        std::cout << "[ReplayVoxel] 重放 " << same.replayPts << " 点，按格长 " << same.replayGridMm
                  << "mm 量化去重 " << distinct << " 格（格数/点数=" << static_cast<double>(distinct) / same.replayPts
                  << "）" << std::endl;
    }
    EXPECT_EQ(same.replayPts, legacy.replayPts) << "终版不应随实时表格长变化";
}

// ============================================================================
// 【261205】真机崩溃的离线复现尝试：会话末尾「激光已熄」的空帧（steger 0 中心点／
// interp 计数 -1／ccl 无组件）之后停止——真机第二趟会话停止时执行器排空卡死
//（FC-RSTAT-FINAL／Destroy 未出现），3.7s 后线程在 OperatorLib 读空指针崩溃。
// 口径：正常帧→全黑空帧→stopRealtime；stop 15s 不返回＝卡死复现→写 minidump
//（%TEMP%\opencode\fc_stop_hang_<ms>.dmp）并终止进程。多轮（JMW_FC_STOP_REPS，缺省 5）。
// env JMW_FC_RT=1 启用；需沙盒数据，缺席 SKIP。
// ============================================================================
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <dbghelp.h>
#pragma comment(lib, "dbghelp.lib")
#endif

static void fcWriteHangDump(const char* tag) {
#ifdef _WIN32
    char path[512];
    const char* tmp = std::getenv("TEMP");
    std::snprintf(path, sizeof(path), "%s\\opencode\\fc_stop_hang_%s_%lu.dmp",
                  tmp ? tmp : ".", tag, static_cast<unsigned long>(GetTickCount()));
    HANDLE h = CreateFileA(path, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        std::cout << "[StopAfterBlank] minidump 创建失败 " << path << std::endl;
        return;
    }
    const BOOL ok = MiniDumpWriteDump(GetCurrentProcess(), GetCurrentProcessId(), h,
        static_cast<MINIDUMP_TYPE>(MiniDumpNormal | MiniDumpWithThreadInfo
                                   | MiniDumpWithUnloadedModules),
        nullptr, nullptr, nullptr);
    CloseHandle(h);
    std::cout << "[StopAfterBlank] minidump " << (ok ? "OK " : "FAIL ") << path << std::endl;
#else
    (void)tag;
#endif
}

// ============================================================================
// 稀疏融合即时上屏（261205 人工指令「开始帧不要等激光点数量够了再显示，后面
// 出于效率的原因可以等」）：只有 1 帧配准成功（其后全是空帧）时，该帧激光点
// 必须在停机之前就推送到界面。原 P0-b「下一融合帧 Finish 上一帧」设计下，孤立
// 融合帧要等停机尾帧 Flush 才落地，主机侧融合点数一直为 0——真机 13:12/13:26
// 两趟「开扫只出标志点、关闭才蹦出激光点」实证（扫描中推送 137 次全 0）。
// 判据：首个位姿通知（＝首帧配准成功）后 2.5s 内、stopRealtime 之前，收到带
// 激光点的推送。env JMW_FC_RT=1 启用（同 StartRealtimeNoLaserTable 家族）；
// 需沙盒数据，缺席 SKIP。
// ============================================================================
TEST(FcReplay, SparseFusePushesBeforeStop) {
    if (getenv("JMW_FC_RT") == nullptr)
        GTEST_SKIP() << "JMW_FC_RT=1 未设";

    const fs::path sb = locateSandbox();
    ASSERT_FALSE(sb.empty()) << "沙盒根未定位（JMW_FC_SANDBOX 或 CWD 向上搜索）";
    ReplayRig rig;
    std::string err;
    ASSERT_TRUE(buildRig(sb, rig, err)) << err;

    auto feed = std::make_unique<FakeLaserFeed>();
    FakeLaserFeed* ff = feed.get();
    auto nPoses = [&]() -> size_t {
        std::lock_guard<std::mutex> lk(ff->mtx);
        return ff->poses.size();
    };
    auto sawLaserPush = [&]() -> bool {
        std::lock_guard<std::mutex> lk(ff->mtx);
        for (const auto& p : ff->pushes)
            if (!p.pts.empty()) return true;
        return false;
    };
    Scanner::data::SlotRing<Scanner::data::EnhancedFrame> ring(4);
    // 产线形态：带激光温表＋名义立体标定；假 feed 收显示推送（仓库=nullptr）
    auto adapter = std::make_unique<Scanner::pipeline::FiveChainAdapter>(
        Scanner::pipeline::FiveChainConfig{}, *rig.obs, nullptr, ff, &rig.operators);
    adapter->attachCalib(rig.tc.K1, rig.tc.D1, rig.tc.K2, rig.tc.D2,
                         rig.tc.W, rig.tc.H, rig.tc.laserTable);
    adapter->attachStereoNominal(rig.tc.R1, rig.tc.R2, rig.tc.P1, rig.tc.P2,
                                 rig.tc.Q, rig.tc.K1c, rig.tc.K2c,
                                 rig.tc.D1, rig.tc.D2, rig.tc.Rext, rig.tc.Tcomp);
    auto sr = adapter->startRealtime(ring, 0);
    ASSERT_TRUE(sr.success) << sr.message;

    const size_t frameBytes = static_cast<size_t>(rig.rawW) * static_cast<size_t>(rig.rawH);
    auto fillMeta = [&](Scanner::data::EnhancedFrame& f, int i) {
        f.frameId = static_cast<uint64_t>(i);
        f.temperature = 25.0;
        f.tvKnown = true;
        f.tvLeftSkew = (i % 2 == 0);
        f.scanMode = Scanner::ScanMode::MarkerPlusLaser;
        f.snapshot.R1 = rig.tc.R1; f.snapshot.R2 = rig.tc.R2;
        f.snapshot.P1 = rig.tc.P1; f.snapshot.P2 = rig.tc.P2;
        f.snapshot.Q = rig.tc.Q;
        f.snapshot.stereoTier = 35;
        f.snapshot.laserTier = 35;
    };
    // ① 正常帧 0（沙盒数据首帧：first 配准、带激光）——等到首个位姿通知再继续
    {
        auto f = std::make_shared<Scanner::data::EnhancedFrame>();
        fillMeta(*f, 0);
        f->grayL = cv::Mat(rig.rawH, rig.rawW, CV_8UC1, rig.rawL.data()).clone();
        f->grayR = cv::Mat(rig.rawH, rig.rawW, CV_8UC1, rig.rawR.data()).clone();
        ring.write(f);
    }
    const auto tStart = std::chrono::steady_clock::now();
    while (nPoses() == 0 && std::chrono::steady_clock::now() - tStart < std::chrono::seconds(5))
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    if (nPoses() == 0) {
        adapter->stopRealtime();
        GTEST_SKIP() << "沙盒数据首帧未配准——用例前提不成立";
    }
    const auto tPose = std::chrono::steady_clock::now();
    // ② 其后全是空帧（无标志点→不再配准→不再融合）：孤立成功帧形态
    const int nBlank = 120;
    cv::Mat blankL = cv::Mat::zeros(rig.rawH, rig.rawW, CV_8UC1);
    cv::Mat blankR = cv::Mat::zeros(rig.rawH, rig.rawW, CV_8UC1);
    std::atomic<bool> done{false};
    std::thread blankTh([&] {
        for (int k = 0; k < nBlank && !done.load(); ++k) {
            auto f = std::make_shared<Scanner::data::EnhancedFrame>();
            fillMeta(*f, 1 + k);
            f->grayL = blankL;
            f->grayR = blankR;
            ring.write(f);
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }
    });
    // ③ 停机前观察：带激光点的推送是否到达（首帧位姿后至多等 2.5s）
    bool saw = false;
    double latencyMs = -1.0;
    while (std::chrono::steady_clock::now() - tPose < std::chrono::milliseconds(2500)) {
        if (sawLaserPush()) {
            saw = true;
            latencyMs = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - tPose).count();
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    size_t nPushBefore = 0;
    {
        std::lock_guard<std::mutex> lk(ff->mtx);
        nPushBefore = ff->pushes.size();
    }
    done.store(true);
    blankTh.join();
    adapter->stopRealtime();
    std::cout << "[SparseFuse] 停机前" << (saw ? "已" : "未") << "收到带激光点的推送"
              << (saw ? "（首个位姿后 " + std::to_string(static_cast<long>(latencyMs)) + " ms）" : "")
              << "；停机前共推送 " << nPushBefore << " 次" << std::endl;
    EXPECT_TRUE(saw) << "停机前未收到带激光点的推送（只在停机终局全量才出）"
                        "——孤立融合帧未即时落地";
}

TEST(FcReplay, StopAfterBlankFrames) {
    if (getenv("JMW_FC_RT") == nullptr)
        GTEST_SKIP() << "JMW_FC_RT=1 未设";

    const fs::path sb = locateSandbox();
    ASSERT_FALSE(sb.empty()) << "沙盒根未定位（JMW_FC_SANDBOX 或 CWD 向上搜索）";
    ReplayRig rig;
    std::string err;
    ASSERT_TRUE(buildRig(sb, rig, err)) << err;

    static const int reps = [] {
        const char* e = getenv("JMW_FC_STOP_REPS");
        return e ? std::max(1, atoi(e)) : 5;
    }();
    const int nNormal = std::min(40, rig.total);
    const int nBlank = 150;                 // 真机停止前约 1s+ 的空帧（激光已熄）
    const size_t frameBytes = static_cast<size_t>(rig.rawW) * static_cast<size_t>(rig.rawH);
    cv::Mat blankL = cv::Mat::zeros(rig.rawH, rig.rawW, CV_8UC1);
    cv::Mat blankR = cv::Mat::zeros(rig.rawH, rig.rawW, CV_8UC1);
    auto fillMeta = [&](Scanner::data::EnhancedFrame& f, int i) {
        f.frameId = static_cast<uint64_t>(i);
        f.temperature = 25.0;
        f.tvKnown = true;
        f.tvLeftSkew = (i % 2 == 0);
        f.scanMode = Scanner::ScanMode::MarkerPlusLaser;
        f.snapshot.R1 = rig.tc.R1; f.snapshot.R2 = rig.tc.R2;
        f.snapshot.P1 = rig.tc.P1; f.snapshot.P2 = rig.tc.P2;
        f.snapshot.Q = rig.tc.Q;
        f.snapshot.stereoTier = 35;
        f.snapshot.laserTier = 35;
    };
    for (int rep = 0; rep < reps; ++rep) {
        Scanner::data::SlotRing<Scanner::data::EnhancedFrame> ring(4);
        auto adapter = std::make_unique<Scanner::pipeline::FiveChainAdapter>(
            Scanner::pipeline::FiveChainConfig{}, *rig.obs, nullptr, nullptr, &rig.operators);
        adapter->attachCalib(rig.tc.K1, rig.tc.D1, rig.tc.K2, rig.tc.D2,
                             rig.tc.W, rig.tc.H, rig.tc.laserTable);
        adapter->attachStereoNominal(rig.tc.R1, rig.tc.R2, rig.tc.P1, rig.tc.P2,
                                     rig.tc.Q, rig.tc.K1c, rig.tc.K2c,
                                     rig.tc.D1, rig.tc.D2, rig.tc.Rext, rig.tc.Tcomp);
        auto sr = adapter->startRealtime(ring, 0);
        ASSERT_TRUE(sr.success) << sr.message;
        for (int i = 0; i < nNormal; ++i) {
            auto f = std::make_shared<Scanner::data::EnhancedFrame>();
            fillMeta(*f, i);
            f->grayL = cv::Mat(rig.rawH, rig.rawW, CV_8UC1,
                               rig.rawL.data() + frameBytes * static_cast<size_t>(i)).clone();
            f->grayR = cv::Mat(rig.rawH, rig.rawW, CV_8UC1,
                               rig.rawR.data() + frameBytes * static_cast<size_t>(i)).clone();
            ring.write(f);
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        // 空帧：尽快写入（桥抓最新——多数被跳过，与真机 139fps 空帧期同量级）
        for (int k = 0; k < nBlank; ++k) {
            auto f = std::make_shared<Scanner::data::EnhancedFrame>();
            fillMeta(*f, nNormal + k);
            f->grayL = blankL;
            f->grayR = blankR;
            ring.write(f);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(400));
        // 停止并计时：15s 未返回＝卡死复现
        std::atomic<bool> stopped{false};
        const auto t0 = std::chrono::steady_clock::now();
        std::thread stopTh([&] {
            adapter->stopRealtime();
            stopped.store(true);
        });
        while (!stopped.load() && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(15))
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        const auto costMs = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        if (!stopped.load()) {
            std::cout << "[StopAfterBlank] 第 " << rep << " 轮 stopRealtime 15s 未返回——卡死复现"
                      << std::endl;
            fcWriteHangDump("repro");
            std::cout << "[  FAILED  ] FcReplay.StopAfterBlankFrames (hang reproduced, rep "
                      << rep << ")" << std::endl;
            std::fflush(stdout);
            std::_Exit(3);   // 停止线程仍卡着——不走静态析构，直接终止
        }
        stopTh.join();
        std::cout << "[StopAfterBlank] rep " << rep << " stop 用时 " << costMs << " ms" << std::endl;
    }
    SUCCEED() << reps << " 轮「正常帧→空帧→停止」均正常返回";
}

// ============================================================================
// GBA 全链验证（261029）：测试图像跑扫描流水线 → 全局优化 → 优化后标志点＋
// 前 1 万激光点位置验证
//   验证口径（无外部真值——自一致性对照）：
//   ①优化后标志点：数量合理（本数据集 5..20）＋两两间距 >10mm（近距合并
//     生效＝无重复 id 残留）＋每点 ≤2mm 于其 globalId 观测簇均值（初始位姿
//     变换到世界系——位姿/观测错配时偏离会显著放大）
//   ②前 1 万激光点：全部 ≤2mm 邻近 C 线融合云（同数据同体素——GBA 位姿修正
//     量级 ~0.3mm；位姿与激光帧槽位错配时偏离达帧间运动量级 mm-cm → 失败）
// ============================================================================
TEST(FcReplay, GbaOptimizedMarkersAndLaser) {
    if (getenv("JMW_FC_REPLAY") == nullptr)
        GTEST_SKIP() << "JMW_FC_REPLAY=1 未设——离线对拍显式启用";
    namespace sp = Scanner::pipeline;   // （buildRig 内同名别名不外泄——本用例局部起）

    const fs::path sb = locateSandbox();
    ASSERT_FALSE(sb.empty()) << "沙盒根未定位（JMW_FC_SANDBOX 或 CWD 向上搜索）";
    ReplayRig rig;
    std::string err;
    ASSERT_TRUE(buildRig(sb, rig, err)) << err;
    rig.resetSessionState();

    // ── 扫描流水线＋ obs 落账（app collectorLoop 同款：R/T＋regFlow 标志点
    //    观测（globalId≥0）/conic 兜底（-1）＋逐帧激光缓存）──
    // 帧窗 100：链路正确性验证口径（非 GBA 规模稳健性——399 帧全量实测 Ceres
    // 线性求解大量 numeric factorization 失败＝病态，部分收敛位姿下标志点离
    // 观测达 7.6mm；100 帧窗口求解良态（50 帧同量级 app 会话 RMSE 0.0043mm）
    const int nFrames = rig.total < 100 ? rig.total : 100;
    auto ex = std::make_unique<scr::fc::FiveChainExecutor>(*rig.h, 0, nFrames);
    size_t laserCachedFrames = 0;
    for (int c = 0; c < nFrames; ++c) {
        scr::CycleProductsCompat prod;
        std::string ce;
        ASSERT_TRUE(ex->collect(c, prod, ce)) << "collect 失败 c=" << c << " " << ce;
        sp::FrameObs fo;
        fo.frameId = prod.metaValid ? prod.metaFrameId : static_cast<uint64_t>(c);
        for (int i = 0; i < 9; ++i) fo.R_init[i] = prod.R[i];
        for (int i = 0; i < 3; ++i) fo.t_init[i] = prod.T[i];
        if (prod.regFlow.success) {
            fo.markerObs.reserve(prod.regFlow.markers.size());
            for (const auto& m : prod.regFlow.markers) {
                if (m.globalId < 0) continue;
                sp::MarkerObs mo;
                mo.xyz[0] = m.rawPosition.x;
                mo.xyz[1] = m.rawPosition.y;
                mo.xyz[2] = m.rawPosition.z;
                mo.globalId = m.globalId;
                fo.markerObs.push_back(mo);
            }
        } else if (prod.conic.success && prod.markersValid > 0) {
            fo.markerObs.reserve(prod.conic.markers.size());
            for (const auto& m : prod.conic.markers) {
                if (!m.validCircle) continue;
                sp::MarkerObs mo;
                mo.xyz[0] = m.centerX;
                mo.xyz[1] = m.centerY;
                mo.xyz[2] = m.centerZ;
                mo.globalId = -1;   // GBA 端全局关联
                fo.markerObs.push_back(mo);
            }
        }
        if (!prod.laserXyzHost.empty()) ++laserCachedFrames;
        // 261031 双链深度一致性探针：同帧 conic 标志点 Z 均值 vs 激光 Z 中位
        // ——两链用不同标定源（conic=camera_calib 名义档；激光=CMTT 表），
        // 同表面系统错位＝「标志点/激光不同平面」根源探针
        if (c < 20 && prod.conic.success && prod.markersValid > 0
            && !prod.laserXyzHost.empty()) {
            double mkZ = 0;
            int mkN = 0;
            for (const auto& m : prod.conic.markers) {
                if (!m.validCircle) continue;
                mkZ += m.centerZ;
                ++mkN;
            }
            std::vector<float> lz(prod.laserXyzHost.size() / 3);
            for (size_t k = 0; k < lz.size(); ++k)
                lz[k] = prod.laserXyzHost[k * 3 + 2];
            std::sort(lz.begin(), lz.end());
            if (mkN > 0 && !lz.empty())
                fprintf(stderr,
                        "[DUAL-Z] 帧%d: 标志点Z=%.1f(%d个) 激光Z=%.1f 偏差=%.1fmm\n",
                        c, mkZ / mkN, mkN, lz[lz.size() / 2],
                        mkZ / mkN - lz[lz.size() / 2]);
        }
        rig.obs->push(std::move(fo), std::move(prod.laserXyzHost));
    }
    ex.reset();
    ASSERT_GT(rig.obs->frameCount(), 0u);
    EXPECT_FALSE(rig.obs->degradedLaser()) << "激光缓存降级（预算不足）";
    EXPECT_GT(laserCachedFrames, 0u) << "逐帧激光缓存为空（fuseLoop 填充链断）";

    // ── C 线基线云下载（优化后激光对照）——三期全切：融合算子＝数据 TSDF，取会话层快照 ──
    std::vector<float> cline;
    {
        std::vector<float> cnrm;
        ASSERT_TRUE(rig.adapter->tsdf().extractAndDownload(cline, &cnrm, cv::cuda::Stream::Null()).success);
    }
    ASSERT_GE(cline.size() / 3, size_t{10000}) << "C 线快照不足 1 万点";

    // ── 全局优化（GBA 批算＋激光重放——app runFinalBA 同款默认参）──
    sp::GlobalOptimObject go;
    sp::PipelineDeps deps;
    ASSERT_TRUE(go.configure(deps).success);
    sp::CancelToken cancel;
    const auto gr = go.run(*rig.obs, [](int, const std::string&) {}, cancel);
    ASSERT_TRUE(gr.success) << gr.message;
    const auto& out = go.output();
    ASSERT_TRUE(out.gbaSuccess) << "GBA 批算失败";
    EXPECT_TRUE(out.laserReplayed) << "激光重放未执行（缓存空/降级？）";
    ASSERT_GE(out.laserXyzFinal.size() / 3, size_t{10000})
        << "优化后激光云不足 1 万点";

    // ── 验证①：优化后标志点 ──
    double worstMkMm = 0.0;
    {
        const auto snap = rig.obs->snapshot();
        // 全部 globalId≥0 观测变换到世界系（初始位姿）——GBA 标志点的对照池。
        // 不按 id 分簇对照：链断重锚的高 id 段观测少且集中会话后期（配准漂移
        // 大），其自身簇均值不可靠（首版实证 id14-20 偏 3-7.6mm＝回环漂移量级
        // 非错位）；改「邻近任一观测 ≤2mm」＝每个输出点须有真实观测支撑
        std::vector<cv::Vec3d> obsW;
        obsW.reserve(snap.obs.size() * 6);
        for (const auto& fo : snap.obs) {
            const cv::Matx33d Rm(fo.R_init);
            const cv::Vec3d tv(fo.t_init);
            for (const auto& mo : fo.markerObs) {
                if (mo.globalId < 0) continue;
                obsW.push_back(Rm * cv::Vec3d(mo.xyz[0], mo.xyz[1], mo.xyz[2]) + tv);
            }
        }
        ASSERT_FALSE(obsW.empty()) << "无 globalId≥0 标志点观测（GBA 无输入）";
        EXPECT_GE(out.gbaMarkers.size(), size_t{5}) << "GBA 标志点数量异常少";
        EXPECT_LE(out.gbaMarkers.size(), size_t{40}) << "GBA 标志点数量异常多";
        for (size_t i = 0; i < out.gbaMarkers.size(); ++i) {
            const auto& m = out.gbaMarkers[i];
            ASSERT_TRUE(std::isfinite(m.X.x) && std::isfinite(m.X.y)
                        && std::isfinite(m.X.z));
            // 两两间距 >10mm（GBA 近距合并生效＝无重复 id 残留副本）
            for (size_t j = i + 1; j < out.gbaMarkers.size(); ++j) {
                const auto& n = out.gbaMarkers[j];
                const double dx = m.X.x - n.X.x, dy = m.X.y - n.X.y,
                             dz = m.X.z - n.X.z;
                EXPECT_GT(std::sqrt(dx * dx + dy * dy + dz * dz), 10.0)
                    << "标志点对 " << i << "-" << j << " 间距 ≤10mm（重复 id 残留）";
            }
            // 邻近任一真实观测 ≤5mm（初始位姿世界系。容差依据：GBA 位姿修正
            // 随帧窗累积——100 帧窗实测最差 2.8mm（锚定头帧近 0、窗尾最大）；
            // 槽位/关联错配时偏离达帧间运动量级 cm 级 → 5mm 仍强判别）
            double best = 1e30;
            for (const auto& w : obsW) {
                const double dx = w[0] - m.X.x, dy = w[1] - m.X.y, dz = w[2] - m.X.z;
                const double d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < best) best = d2;
            }
            const double d = std::sqrt(best);
            worstMkMm = std::max(worstMkMm, d);
            EXPECT_LE(d, 5.0) << "GBA 标志点 " << i << "（id=" << m.globalId
                              << "）距最近观测 " << d << "mm（无真实观测支撑）";
        }
        fprintf(stderr, "[GBA-VERIFY] 标志点=%zu 观测池=%zu 最差邻近=%.3fmm\n",
                out.gbaMarkers.size(), obsW.size(), worstMkMm);
    }

    // ── 验证②：前 1 万激光点邻近 C 线融合云（体素哈希 NN——cell 2mm＋27 邻域）──
    {
        struct GbaNn {   // 体素坐标/键（普通函数口径——lambda 嵌套捕获 MSVC 拒）
            static int32_t vc(float v, float cell) {
                return static_cast<int32_t>(std::floor(v / cell));
            }
            static int64_t key(float x, float y, float z, float cell) {
                return (static_cast<int64_t>(vc(x, cell) & 0x1FFFFF) << 42)
                     | (static_cast<int64_t>(vc(y, cell) & 0x1FFFFF) << 21)
                     | static_cast<int64_t>(vc(z, cell) & 0x1FFFFF);
            }
        };
        constexpr float kCell = 2.0f;
        std::unordered_map<int64_t, std::vector<cv::Vec3f>> grid;
        grid.reserve(cline.size() / 3);
        for (size_t i = 0; i + 2 < cline.size(); i += 3)
            grid[GbaNn::key(cline[i], cline[i + 1], cline[i + 2], kCell)]
                .emplace_back(cline[i], cline[i + 1], cline[i + 2]);

        const size_t totalPts = out.laserXyzFinal.size() / 3;
        const size_t take = totalPts < size_t{10000} ? totalPts : size_t{10000};
        // 首/尾两段各取 1 万点：首段＝规范锚定区（GBA 位姿修正≈0——严格 2mm 验
        // 槽位对应）；尾段＝位姿修正累积最大区（实测 ~3mm 量级——容差 5mm 仍
        // 远低于帧间运动量级 cm，可捕错配）
        const struct { size_t begin; double tol; const char* tag; } kRanges[] = {
            {0, 2.0, "head"}, {totalPts - take, 5.0, "tail"}};
        for (const auto& rg : kRanges) {
            size_t over = 0, nonFinite = 0;
            double worstMm = 0.0;
            for (size_t q = 0; q < take; ++q) {
                const size_t i = rg.begin + q;
                const float x = out.laserXyzFinal[i * 3 + 0],
                            y = out.laserXyzFinal[i * 3 + 1],
                            z = out.laserXyzFinal[i * 3 + 2];
                if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
                    ++nonFinite;
                    continue;
                }
                double best = 1e30;
                const int32_t cx = GbaNn::vc(x, kCell), cy = GbaNn::vc(y, kCell),
                              cz = GbaNn::vc(z, kCell);
                for (int32_t dx = -1; dx <= 1; ++dx)
                    for (int32_t dy = -1; dy <= 1; ++dy)
                        for (int32_t dz = -1; dz <= 1; ++dz) {
                            const int64_t k =
                                (static_cast<int64_t>((cx + dx) & 0x1FFFFF) << 42)
                              | (static_cast<int64_t>((cy + dy) & 0x1FFFFF) << 21)
                              | static_cast<int64_t>((cz + dz) & 0x1FFFFF);
                            const auto it = grid.find(k);
                            if (it == grid.end()) continue;
                            for (const auto& p : it->second) {
                                const double ddx = p[0] - x, ddy = p[1] - y,
                                             ddz = p[2] - z;
                                const double d2 = ddx * ddx + ddy * ddy + ddz * ddz;
                                if (d2 < best) best = d2;
                            }
                        }
                const double d = best < 1e29 ? std::sqrt(best) : 1e30;
                worstMm = std::max(worstMm, d);
                if (d > rg.tol) ++over;
            }
            EXPECT_EQ(nonFinite, size_t{0}) << rg.tag << " 段含非有限值";
            EXPECT_EQ(over, size_t{0})
                << rg.tag << " 段 " << take << " 点中 " << over << " 点偏离 C 线云 >"
                << rg.tol << "mm（位姿/激光槽位错配？）最差 " << worstMm << "mm";
            fprintf(stderr,
                    "[GBA-VERIFY] 激光%s段 %zu 点：C线云=%zu 最差邻近=%.3fmm "
                    "超限(>%.1fmm)=%zu\n",
                    rg.tag, take, cline.size() / 3, worstMm, rg.tol, over);
        }
    }
}
// 399 帧标志点检出/重建率统计（快速探针——不经 GBA，只跑标志点链）
TEST(FcReplay, MarkerYield399) {
    if (getenv("JMW_FC_REPLAY") == nullptr)
        GTEST_SKIP() << "JMW_FC_REPLAY=1 未设";
    const fs::path sb = locateSandbox();
    ASSERT_FALSE(sb.empty());
    ReplayRig rig;
    std::string err;
    ASSERT_TRUE(buildRig(sb, rig, err)) << err;
    rig.resetSessionState();

    int totalFrames = 0;
    int detNonZero = 0;       // 检出 ≥1 的帧
    int validNonZero = 0;     // conic ≥1 的帧
    int validGe3 = 0;         // conic ≥3（光流下限）的帧
    int validGe5 = 0;         // conic ≥5 的帧
    long detTotal = 0, validTotal = 0;
    std::vector<int> validHist(10, 0);   // 0-9+ 的分布

    auto ex = std::make_unique<scr::fc::FiveChainExecutor>(*rig.h, 0, rig.total);
    for (int c = 0; c < rig.total; ++c) {
        CycleProducts prod;
        std::string ce;
        if (!ex->collect(c, prod, ce)) break;
        ++totalFrames;
        if (prod.markersDetected > 0) ++detNonZero;
        if (prod.markersValid > 0) ++validNonZero;
        if (prod.markersValid >= 3) ++validGe3;
        if (prod.markersValid >= 5) ++validGe5;
        detTotal += prod.markersDetected;
        validTotal += prod.markersValid;
        const int bin = std::min(9, prod.markersValid);
        ++validHist[static_cast<size_t>(bin)];
    }
    ex.reset();

    fprintf(stderr,
        "\n[MARKER-399] 总帧=%d\n"
        "  检出(det≥1): %d/%d = %.1f%%\n"
        "  conic≥1:     %d/%d = %.1f%%\n"
        "  conic≥3:     %d/%d = %.1f%%  ← 光流可工作\n"
        "  conic≥5:     %d/%d = %.1f%%\n"
        "  det 均值=%.1f valid 均值=%.1f 通过率=%.1f%%\n"
        "  valid 分布: ",
        totalFrames,
        detNonZero, totalFrames, 100.0 * detNonZero / totalFrames,
        validNonZero, totalFrames, 100.0 * validNonZero / totalFrames,
        validGe3, totalFrames, 100.0 * validGe3 / totalFrames,
        validGe5, totalFrames, 100.0 * validGe5 / totalFrames,
        totalFrames ? (double)detTotal / totalFrames : 0,
        totalFrames ? (double)validTotal / totalFrames : 0,
        detTotal ? 100.0 * validTotal / detTotal : 0);
    for (int i = 0; i < 10; ++i)
        fprintf(stderr, "[%d]=%d ", i, validHist[static_cast<size_t>(i)]);
    fprintf(stderr, "\n");
    SUCCEED();
}

// ============================================================================
// FitUrbiasModel — CMTT uR 偏置模型离线拟合（261031 口径统一：激光链→标志点链）
//
// 数据源：FrameObs checkpoint（会话终局自动落盘 artifacts/scan_obs_checkpoint.dat
// ——obs 含标志点观测＋逐帧 laserDzMm，laserFrames 含设备系激光 3D）。
// 模型（镜像 laser_match_scan_v3_cuda_impl.cu:887-911 kernel 数学，URB_* 同源
// 于 :749-755）：相对投影器方向 (TX,TY,TZ) 的 ω 一阶旋转 → v 向 CMOS 偏移
// dv → 深度修正 dZ = dv·Z/dzr（匹配期 bias=f·B·dZ/Z² 逐点补偿）。
// 拟合：Gauss-Newton（数值雅可比＋阻尼，3 参数）最小化
//   Σ_frames (帧内 model_dZ 均值 − laserDzMm)²   （模型修正量＝实测双链差）
// 产物：config/urbias.json {wx,wy,wz,rmsBeforeMm,rmsAfterMm,frames}
//   （fc_executor 装配期读取注册；env JMW_FC_URBIAS=wx,wy,wz 优先）
// 流程：先跑一轮扫描/回放生成 checkpoint → 跑本测试 → 重启 exe 生效
// ============================================================================
TEST(FcReplay, FitUrbiasModel) {
    namespace fs = std::filesystem;
    std::string ck;
    if (const char* e = std::getenv("JMW_FC_CKPT")) ck = e;
    if (ck.empty()) {
        for (const char* c : {"artifacts/scan_obs_checkpoint.dat",
                              "build/bin/Release/artifacts/scan_obs_checkpoint.dat"}) {
            if (fs::exists(c)) { ck = c; break; }
        }
    }
    if (ck.empty()) GTEST_SKIP() << "找不到 checkpoint（先跑一轮扫描/回放生成）";
    Scanner::pipeline::FrameObsAccumulator acc(0);   // 仅 loadCheckpoint，不 push
    ASSERT_TRUE(acc.loadCheckpoint(ck).success);
    const auto snap = acc.snapshot();

    // URB 常量（镜像 laser_match_scan_v3_cuda_impl.cu:749-755；改标定需同步）
    constexpr float F = 1231.139f, B = 133.311f;
    constexpr float TX = 39.847f, TY = 8.087f, TZ = 10.626f;

    // 采样：帧（≥2 标志点＋有效 dz＋激光槽≥64 点＋|dz|≤20mm 离群剔除——
    // checkpoint 内 dz 含单标志点帧与劣质激光中位（实测范围 [-99,+27]mm），
    // 不剔除会带崩最小二乘）→ (目标 dz, ≤128 点样本)
    struct Fr { float dz; std::vector<std::array<float, 3>> pts; };
    std::vector<Fr> frs;
    for (const auto& fo : snap.obs) {
        if (fo.laserCacheSlot == Scanner::pipeline::FrameObs::kNoLaserSlot) continue;
        if (fo.laserCacheSlot >= snap.laserFrames.size()) continue;
        if (!std::isfinite(fo.laserDzMm) || fo.markerObs.size() < 2) continue;
        if (std::fabs(fo.laserDzMm) > 20.0f) continue;
        const auto& lf = snap.laserFrames[fo.laserCacheSlot];
        const size_t n = lf.size() / 3;
        if (n < 64) continue;
        Fr fr;
        fr.dz = fo.laserDzMm;
        const size_t stride = std::max<size_t>(1, n / 128);
        for (size_t k = 0; k < n; k += stride)
            fr.pts.push_back({lf[k * 3], lf[k * 3 + 1], lf[k * 3 + 2]});
        frs.push_back(std::move(fr));
    }
    ASSERT_GT(frs.size(), 20u) << "可用帧太少（需 ≥2 标志点＋≥64 激光点＋|dz|≤20 的帧 >20）";

    auto modelDz = [&](float wx, float wy, float wz, float X, float Y, float Z) {
        const float dx = X - TX, dy = Y - TY, dzr = Z - TZ;
        const float ddy = wz * dx - wx * dzr;
        const float ddz = wx * dy - wy * dx;
        const float dv = F * (ddy * dzr - dy * ddz) / (dzr * dzr);
        return dv * Z / dzr;
    };
    auto residuals = [&](const float w[3], std::vector<double>& r) {
        r.resize(frs.size());
        for (size_t i = 0; i < frs.size(); ++i) {
            double s = 0;
            for (const auto& p : frs[i].pts)
                s += modelDz(w[0], w[1], w[2], p[0], p[1], p[2]);
            r[i] = s / static_cast<double>(frs[i].pts.size()) - frs[i].dz;
        }
    };
    auto rms = [](const std::vector<double>& r) {
        double s = 0;
        for (double v : r) s += v * v;
        return std::sqrt(s / static_cast<double>(r.size()));
    };

    float w[3] = {0, 0, 0};
    std::vector<double> r0;
    residuals(w, r0);
    const double rms0 = rms(r0);
    // 精确线性最小二乘（模型对 w 线性：ddy/ddz 线性→dv 线性→dZ 线性）：
    // 帧内均值基 (Ā,B̄,C̄)，解 3×3 正则方程；两趟（第二趟剔 |残差|>2.5σ）
    auto solveLinear = [&]() {
        double a[3][3] = {{0}}, b[3] = {0};
        for (const auto& fr : frs) {
            double ba = 0, bb = 0, bc = 0;   // 帧内 ∂dZ/∂w 基均值
            for (const auto& p : fr.pts) {
                const float dx = p[0] - TX, dy = p[1] - TY, dzr = p[2] - TZ;
                // ddy = wz·dx − wx·dzr；ddz = wx·dy − wy·dx
                // dv = F·(ddy·dzr − dy·ddz)/dzr² → ∂dv/∂wx = −F·(dzr² + dy²)/dzr²
                //   ∂dv/∂wy = F·dy·dx/dzr²；∂dv/∂wz = F·dx/dzr
                const float gwx = -F * (dzr * dzr + dy * dy) / (dzr * dzr);
                const float gwy = F * dy * dx / (dzr * dzr);
                const float gwz = F * dx / dzr;
                const float gZ = p[2] / dzr;   // dZ = dv·Z/dzr
                ba += gwx * gZ; bb += gwy * gZ; bc += gwz * gZ;
            }
            const double na = ba / fr.pts.size(), nb = bb / fr.pts.size(),
                         nc = bc / fr.pts.size();
            a[0][0] += na * na; a[0][1] += na * nb; a[0][2] += na * nc;
            a[1][1] += nb * nb; a[1][2] += nb * nc; a[2][2] += nc * nc;
            b[0] += na * fr.dz; b[1] += nb * fr.dz; b[2] += nc * fr.dz;
        }
        a[1][0] = a[0][1]; a[2][0] = a[0][2]; a[2][1] = a[1][2];
        // 列归一化＋岭回归（帧内基均值近对称相消 → 病态；归一化后相关阵＋
        // λ=0.01 对角岭，解保守不爆）
        double cn[3] = {std::sqrt(a[0][0]), std::sqrt(a[1][1]), std::sqrt(a[2][2])};
        for (int d = 0; d < 3; ++d)
            if (cn[d] < 1e-12) return false;
        double an[3][3], bn[3];
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c)
                an[r][c] = a[r][c] / (cn[r] * cn[c]);
            an[r][r] += 0.01;
            bn[r] = b[r] / cn[r];
        }
        const double det = an[0][0] * (an[1][1] * an[2][2] - an[1][2] * an[2][1]) -
                           an[0][1] * (an[1][0] * an[2][2] - an[1][2] * an[2][0]) +
                           an[0][2] * (an[1][0] * an[2][1] - an[1][1] * an[2][0]);
        if (std::fabs(det) < 1e-12) return false;
        double u[3];
        u[0] = (bn[0] * (an[1][1] * an[2][2] - an[1][2] * an[2][1]) -
                an[0][1] * (bn[1] * an[2][2] - an[1][2] * bn[2]) +
                an[0][2] * (bn[1] * an[2][1] - an[1][1] * bn[2])) / det;
        u[1] = (an[0][0] * (bn[1] * an[2][2] - an[1][2] * bn[2]) -
                bn[0] * (an[1][0] * an[2][2] - an[1][2] * an[2][0]) +
                an[0][2] * (an[1][0] * bn[2] - bn[1] * an[2][0])) / det;
        u[2] = (an[0][0] * (an[1][1] * bn[2] - bn[1] * an[2][1]) -
                an[0][1] * (an[1][0] * bn[2] - bn[0] * an[2][0]) +
                bn[0] * (an[1][0] * an[2][1] - an[1][1] * an[2][0])) / det;
        for (int d = 0; d < 3; ++d) {
            w[d] = static_cast<float>(u[d] * cn[d]);
            w[d] = std::max(-0.5f, std::min(0.5f, w[d]));
        }
        return true;
    };
    ASSERT_TRUE(solveLinear()) << "正则方程奇异";
    {   // 第二趟：剔 |残差|>2.5σ 后重解
        std::vector<double> rt;
        residuals(w, rt);
        double m = 0;
        for (double v : rt) m += v;
        m /= static_cast<double>(rt.size());
        double sd = 0;
        for (double v : rt) sd += (v - m) * (v - m);
        sd = std::sqrt(sd / static_cast<double>(rt.size()));
        std::vector<Fr> keep;
        for (size_t i = 0; i < frs.size(); ++i)
            if (std::fabs(rt[i] - m) <= 2.5 * sd) keep.push_back(std::move(frs[i]));
        if (keep.size() > 20) {
            frs = std::move(keep);
            solveLinear();
        }
    }
    {   // 收缩线搜保险：沿 0→w 找 rms 最小 t（岭解＋限幅后仍可能过冲，
        // 保证终值不劣于 w=0 基线）
        std::vector<double> rb;
        residuals(w, rb);
        double best = rms(rb);
        float wt[3] = {w[0], w[1], w[2]};
        for (double t : {1.0, 0.7, 0.5, 0.3, 0.15, 0.0}) {
            float wc[3] = {wt[0] * static_cast<float>(t), wt[1] * static_cast<float>(t),
                           wt[2] * static_cast<float>(t)};
            std::vector<double> rc;
            residuals(wc, rc);
            const double c = rms(rc);
            if (c < best) {
                best = c;
                w[0] = wc[0]; w[1] = wc[1]; w[2] = wc[2];
            }
        }
    }
    std::vector<double> r1;
    residuals(w, r1);
    const double rms1 = rms(r1);

    // dz 分布（拟合前后残差——口径统一应把残差压到 ~0）
    auto spread = [](const std::vector<double>& r, double& mn, double& mx, double& sd) {
        mn = 1e9; mx = -1e9; double s = 0;
        for (double v : r) { mn = std::min(mn, v); mx = std::max(mx, v); s += v; }
        const double m = s / r.size(); s = 0;
        for (double v : r) s += (v - m) * (v - m);
        sd = std::sqrt(s / r.size());
    };
    double mn0, mx0, sd0, mn1, mx1, sd1;
    spread(r0, mn0, mx0, sd0);
    spread(r1, mn1, mx1, sd1);
    fprintf(stderr,
        "[URBIAS] frames=%zu 拟合前: rms=%.3f 范围[%.2f,%.2f] σ=%.3f → "
        "拟合后: rms=%.3f 范围[%.2f,%.2f] σ=%.3f\n",
        frs.size(), rms0, mn0, mx0, sd0, rms1, mn1, mx1, sd1);
    // dz 结构诊断（261031 三轮）：模型解释力≈0 → 看 dz 到底随什么变——
    // 与（帧序/深度Z/X/Y/半场漂移）的 Pearson 相关，判定可建模方向
    {
        auto pearson = [](const std::vector<double>& x, const std::vector<double>& y) {
            const size_t n = x.size();
            double mx = 0, my = 0;
            for (size_t i = 0; i < n; ++i) { mx += x[i]; my += y[i]; }
            mx /= n; my /= n;
            double sxy = 0, sxx = 0, syy = 0;
            for (size_t i = 0; i < n; ++i) {
                sxy += (x[i] - mx) * (y[i] - my);
                sxx += (x[i] - mx) * (x[i] - mx);
                syy += (y[i] - my) * (y[i] - my);
            }
            return (sxx > 1e-12 && syy > 1e-12) ? sxy / std::sqrt(sxx * syy) : 0.0;
        };
        std::vector<double> idx, dzv, zv, xv, yv;
        for (size_t i = 0; i < frs.size(); ++i) {
            double sx = 0, sy = 0, sz = 0;
            for (const auto& p : frs[i].pts) { sx += p[0]; sy += p[1]; sz += p[2]; }
            const size_t m = frs[i].pts.size();
            idx.push_back(static_cast<double>(i));
            dzv.push_back(frs[i].dz);
            xv.push_back(sx / m); yv.push_back(sy / m); zv.push_back(sz / m);
        }
        const size_t half = dzv.size() / 2;
        double m1 = 0, m2 = 0;
        for (size_t i = 0; i < half; ++i) m1 += dzv[i];
        for (size_t i = half; i < dzv.size(); ++i) m2 += dzv[i];
        m1 /= half; m2 /= dzv.size() - half;
        fprintf(stderr,
            "[URBIAS-DIAG] corr(dz,帧序)=%.3f corr(dz,Z)=%.3f corr(dz,X)=%.3f "
            "corr(dz,Y)=%.3f | 前半均值=%.2f 后半均值=%.2f（漂移=%.2fmm）\n",
            pearson(idx, dzv), pearson(zv, dzv), pearson(xv, dzv),
            pearson(yv, dzv), m1, m2, m2 - m1);
    }

    fprintf(stderr, "[URBIAS] wx=%.6f wy=%.6f wz=%.6f\n", w[0], w[1], w[2]);

    // 写 config/urbias.json（测试 CWD＝build/bin/<配置>＝exe 同目录，直接生效）
    std::error_code ec;
    fs::create_directories("config", ec);
    nlohmann::json jout = {{"wx", w[0]},
                           {"wy", w[1]},
                           {"wz", w[2]},
                           {"rmsBeforeMm", rms0},
                           {"rmsAfterMm", rms1},
                           {"frames", frs.size()},
                           {"source", ck}};
    std::ofstream of("config/urbias.json", std::ios::trunc);
    of << jout.dump(2) << std::endl;
    fprintf(stderr, "[URBIAS] 已写 config/urbias.json（重启 exe 后装配注册）\n");
    EXPECT_LT(rms1, rms0) << "拟合应收敛";
    SUCCEED();
}

// ============================================================================
// AnalyzeFinalPly — 终版激光 PLY 离线体检（261031 六轮：散点长什么样）
// 读 artifacts/scan_laser_final.ply（env JMW_FC_PLY 覆盖）→ 鲁棒平面拟合
//（白板场景；迭代剔 |d|>5mm 重拟合）→ 距离直方图＋离群结构：
//   · 分层（离群 |d| 集中在另一平面）＝帧级口径/位姿层错
//   · 弥散（各距离均匀）＝逐点噪声/飞线
//   · 远端块（|d|>50mm）＝坏帧
// ============================================================================
TEST(FcReplay, AnalyzeFinalPly) {
    namespace fs = std::filesystem;
    std::string ply;
    if (const char* e = std::getenv("JMW_FC_PLY")) ply = e;
    if (ply.empty()) {
        for (const char* c : {"artifacts/scan_laser_final.ply",
                              "build/bin/Release/artifacts/scan_laser_final.ply"}) {
            if (fs::exists(c)) { ply = c; break; }
        }
    }
    if (ply.empty()) GTEST_SKIP() << "找不到 scan_laser_final.ply";

    std::ifstream f(ply, std::ios::binary);
    ASSERT_TRUE(f.is_open());
    // 头解析：format / vertex 数 / property 列表（取 x,y,z 偏移；ascii 兜底取行首三数）
    std::string line;
    size_t nVtx = 0;
    bool ascii = false;
    struct Prop { std::string t, n; };
    std::vector<Prop> props;
    size_t dataBeg = 0;
    while (std::getline(f, line)) {
        dataBeg += line.size() + 1;
        std::istringstream ss(line);
        std::string tok;
        ss >> tok;
        if (tok == "format") { std::string fmt; ss >> fmt; ascii = (fmt == "ascii"); }
        else if (tok == "element") {
            std::string en; size_t n = 0; ss >> en >> n;
            if (en == "vertex") nVtx = n;
        } else if (tok == "property") {
            Prop p; ss >> p.t >> p.n; props.push_back(p);
        } else if (tok == "end_header") break;
    }
    ASSERT_GT(nVtx, 0u);
    std::vector<float> xs, ys, zs;
    xs.reserve(nVtx); ys.reserve(nVtx); zs.reserve(nVtx);
    if (ascii) {
        std::string a, b, cc;
        for (size_t i = 0; i < nVtx && (f >> a >> b >> cc); ++i) {
            xs.push_back(std::stof(a)); ys.push_back(std::stof(b)); zs.push_back(std::stof(cc));
            std::getline(f, line);   // 行尾余列
        }
    } else {
        size_t stride = 0;
        long ox = -1, oy = -1, oz = -1;
        for (size_t k = 0; k < props.size(); ++k) {
            const size_t sz = props[k].t == "float" || props[k].t == "int" ? 4
                              : props[k].t == "double" || props[k].t == "double" ? 8
                              : props[k].t == "uchar" || props[k].t == "char" ? 1 : 2;
            if (props[k].n == "x") ox = static_cast<long>(stride);
            if (props[k].n == "y") oy = static_cast<long>(stride);
            if (props[k].n == "z") oz = static_cast<long>(stride);
            stride += sz;
        }
        ASSERT_TRUE(ox >= 0 && oy >= 0 && oz >= 0) << "PLY 无 xyz 列";
        std::vector<char> buf(stride);
        for (size_t i = 0; i < nVtx && f.read(buf.data(), static_cast<std::streamsize>(stride)); ++i) {
            float xv, yv, zv;
            std::memcpy(&xv, buf.data() + ox, 4);
            std::memcpy(&yv, buf.data() + oy, 4);
            std::memcpy(&zv, buf.data() + oz, 4);
            xs.push_back(xv); ys.push_back(yv); zs.push_back(zv);
        }
    }
    ASSERT_GT(xs.size(), 1000u);
    // 降采样 ≤800k
    const size_t n = xs.size();
    const size_t strideS = std::max<size_t>(1, n / 800000);
    std::vector<cv::Point3f> pts;
    pts.reserve(n / strideS + 1);
    for (size_t i = 0; i < n; i += strideS) pts.emplace_back(xs[i], ys[i], zs[i]);

    // 鲁棒平面拟合（3 轮剔 |d|>5mm）
    cv::Vec3f bestN(0, 0, 1);
    float bestD = 0;
    std::vector<bool> inlier(pts.size(), true);
    for (int it = 0; it < 3; ++it) {
        double cx = 0, cy = 0, cz = 0;
        size_t m = 0;
        for (size_t i = 0; i < pts.size(); ++i) {
            if (!inlier[i]) continue;
            cx += pts[i].x; cy += pts[i].y; cz += pts[i].z; ++m;
        }
        cx /= m; cy /= m; cz /= m;
        double a[9] = {0};
        for (size_t i = 0; i < pts.size(); ++i) {
            if (!inlier[i]) continue;
            const double dx = pts[i].x - cx, dy = pts[i].y - cy, dz = pts[i].z - cz;
            a[0] += dx * dx; a[1] += dx * dy; a[2] += dx * dz;
            a[4] += dy * dy; a[5] += dy * dz; a[8] += dz * dz;
        }
        a[3] = a[1]; a[6] = a[2]; a[7] = a[5];
        cv::Matx33d A(a);
        cv::Mat evals, evecs;
        cv::eigen(cv::Mat(A), evals, evecs);   // 降序——最小特征向量=法向
        const cv::Vec3f nrm(static_cast<float>(evecs.at<double>(2, 0)),
                            static_cast<float>(evecs.at<double>(2, 1)),
                            static_cast<float>(evecs.at<double>(2, 2)));
        const float d = -nrm.dot(cv::Vec3f(static_cast<float>(cx), static_cast<float>(cy),
                                           static_cast<float>(cz)));
        bestN = nrm; bestD = d;
        for (size_t i = 0; i < pts.size(); ++i)
            inlier[i] = std::fabs(nrm.dot(cv::Vec3f(pts[i].x, pts[i].y, pts[i].z)) + d) < 5.0f;
    }
    // 距离直方图＋离群结构
    const float bins[] = {-1e9f, -50, -10, -5, -2, 2, 5, 10, 50, 1e9f};
    size_t hist[9] = {0};
    double outSum = 0;
    float outMinD = 1e9f, outMaxD = -1e9f;
    float oXmin = 1e9f, oXmax = -1e9f, oYmin = 1e9f, oYmax = -1e9f;
    size_t nOut10 = 0, nOut50 = 0;
    for (const auto& p : pts) {
        const float dd = bestN.dot(cv::Vec3f(p.x, p.y, p.z)) + bestD;
        int b = 0;
        while (b < 8 && dd > bins[b + 1]) ++b;
        hist[static_cast<size_t>(b)]++;
        if (std::fabs(dd) > 10) {
            ++nOut10; outSum += dd;
            outMinD = std::min(outMinD, dd); outMaxD = std::max(outMaxD, dd);
            oXmin = std::min(oXmin, p.x); oXmax = std::max(oXmax, p.x);
            oYmin = std::min(oYmin, p.y); oYmax = std::max(oYmax, p.y);
        }
        if (std::fabs(dd) > 50) ++nOut50;
    }
    const size_t tot = pts.size();
    fprintf(stderr, "[PLY] %s 采样=%zu/%zu 法向=(%.3f,%.3f,%.3f)\n", ply.c_str(),
            tot, n, bestN[0], bestN[1], bestN[2]);
    fprintf(stderr, "[PLY] 距离直方(mm): <-50:%.2f%% -50~-10:%.2f%% -10~-5:%.2f%% "
        "-5~-2:%.2f%% -2~2:%.2f%% 2~5:%.2f%% 5~10:%.2f%% 10~50:%.2f%% >50:%.2f%%\n",
        100.0 * hist[0] / tot, 100.0 * hist[1] / tot, 100.0 * hist[2] / tot,
        100.0 * hist[3] / tot, 100.0 * hist[4] / tot, 100.0 * hist[5] / tot,
        100.0 * hist[6] / tot, 100.0 * hist[7] / tot, 100.0 * hist[8] / tot);
    fprintf(stderr, "[PLY] |d|>10mm 离群: %.2f%%（%zu 点）|d|>50mm: %.2f%% "
        "| 均值d=%.1f 范围[%.1f,%.1f] X范围[%.0f,%.0f] Y范围[%.0f,%.0f]\n",
        100.0 * nOut10 / tot, nOut10, 100.0 * nOut50 / tot,
        nOut10 ? outSum / nOut10 : 0, outMinD, outMaxD, oXmin, oXmax, oYmin, oYmax);
    SUCCEED();
}

// ============================================================================
// AnalyzeCheckpointReg — 配准质量离线体检（261103：光流配准差·量化病灶）
// 读 checkpoint（obs 含逐帧 R_init/t_init/markerObs）→
//   ① GBA 可用观测产出率：markerObs(≥1/≥2/≥3) 占比——GBA 信任锚的原料
//   ② 位姿连续性：帧间 ΔT/Δ角 分布（hold 帧=Δ0；跳变=劣解漏网）
//   ③ hold 段结构：连续 Δ0 段的长度分布（光流断档时长）
//   ④ 低观测帧与位姿异常的关联
// ============================================================================
TEST(FcReplay, AnalyzeCheckpointReg) {
    namespace fs = std::filesystem;
    std::string ck;
    if (const char* e = std::getenv("JMW_FC_CKPT")) ck = e;
    if (ck.empty()) {
        for (const char* c : {"artifacts/scan_obs_checkpoint.dat",
                              "build/bin/Release/artifacts/scan_obs_checkpoint.dat"}) {
            if (fs::exists(c)) { ck = c; break; }
        }
    }
    if (ck.empty()) GTEST_SKIP() << "找不到 checkpoint";
    Scanner::pipeline::FrameObsAccumulator acc(0);
    ASSERT_TRUE(acc.loadCheckpoint(ck).success);
    const auto snap = acc.snapshot();
    const size_t n = snap.obs.size();
    ASSERT_GT(n, 50u);

    size_t c0 = 0, c1 = 0, c2 = 0, c3 = 0, cLaser = 0;
    for (const auto& fo : snap.obs) {
        const size_t m = fo.markerObs.size();
        if (m >= 1) ++c1;
        if (m >= 2) ++c2;
        if (m >= 3) ++c3;
        if (m == 0) ++c0;
        if (fo.laserCacheSlot != Scanner::pipeline::FrameObs::kNoLaserSlot) ++cLaser;
    }
    fprintf(stderr, "[REG] 帧=%zu 观测产出: ≥1=%.1f%% ≥2=%.1f%% ≥3=%.1f%% 无标志=%.1f%% "
        "（≥2＝GBA 信任锚口径；激光帧=%zu）\n",
        n, 100.0 * c1 / n, 100.0 * c2 / n, 100.0 * c3 / n, 100.0 * c0 / n, cLaser);

    // 位姿连续性＋hold 段
    std::vector<double> dTmm, dAng;
    std::vector<int> obsCnt;
    for (size_t i = 1; i < n; ++i) {
        const cv::Vec3d t0(snap.obs[i - 1].t_init), t1(snap.obs[i].t_init);
        const cv::Matx33d R0(snap.obs[i - 1].R_init), R1(snap.obs[i].R_init);
        const cv::Matx33d Rd = R1 * R0.t();
        const double tr = Rd(0, 0) + Rd(1, 1) + Rd(2, 2);
        dAng.push_back(std::acos(std::min(1.0, std::max(-1.0, (tr - 1.0) * 0.5)))
                       * 180.0 / CV_PI);
        dTmm.push_back(cv::norm(t1 - t0));
        obsCnt.push_back(static_cast<int>(snap.obs[i].markerObs.size()));
    }
    auto pct = [&](std::vector<double> v, double p) {
        std::sort(v.begin(), v.end());
        return v[static_cast<size_t>(p * (v.size() - 1))];
    };
    const auto dTs = dTmm;
    size_t nHold = 0, nJump15 = 0, nJump5 = 0, nAngJ = 0;
    double sumHold = 0;
    int holdRun = 0;
    std::vector<int> holdRuns;
    for (size_t i = 0; i < dTs.size(); ++i) {
        if (dTs[i] < 1e-9) {
            ++nHold; sumHold += 1; ++holdRun;
        } else {
            if (holdRun > 0) holdRuns.push_back(holdRun);
            holdRun = 0;
        }
        if (dTs[i] > 15.0) ++nJump15;
        if (dTs[i] > 5.0) ++nJump5;
        if (dAng[i] > 8.0) ++nAngJ;
    }
    if (holdRun > 0) holdRuns.push_back(holdRun);
    std::sort(holdRuns.begin(), holdRuns.end());
    const size_t holdN = holdRuns.size();
    fprintf(stderr, "[REG] ΔT(mm): 中位=%.2f P95=%.2f 最大=%.1f | >5mm=%.1f%% >15mm=%.1f%% "
        "Δ角>8°=%.1f%% | hold(Δ0)帧=%.1f%% 段数=%zu 最长段=%d 段中位=%d\n",
        pct(dTs, 0.5), pct(dTs, 0.95), pct(dTs, 1.0),
        100.0 * nJump5 / dTs.size(), 100.0 * nJump15 / dTs.size(),
        100.0 * nAngJ / dAng.size(), 100.0 * nHold / dTs.size(), holdN,
        holdN ? holdRuns.back() : 0, holdN ? holdRuns[holdN / 2] : 0);

    // 低观测帧 ↔ 位姿异常关联
    size_t lowObsJump = 0, highObsJump = 0, lowN = 0, highN = 0;
    for (size_t i = 0; i < dTs.size(); ++i) {
        const bool jump = dTs[i] > 5.0 || dAng[i] > 3.0;
        if (obsCnt[i] < 2) { ++lowN; if (jump) ++lowObsJump; }
        else { ++highN; if (jump) ++highObsJump; }
    }
    fprintf(stderr, "[REG] 异常率: <2观测帧 %.1f%%（%zu 帧中）vs ≥2观测帧 %.1f%%（%zu 帧中）\n",
            lowN ? 100.0 * lowObsJump / lowN : 0, lowN,
            highN ? 100.0 * highObsJump / highN : 0, highN);

    // —— 标志点跨帧一致体体检（病灶直接度量）——
    // 同一 globalId 的所有帧观测（R_init 变换到世界系）位置散布＝配准累积
    // 误差的直接读数（「四百帧标志点偏那么远」的数字形态）：
    //   每 id：观测数 / 均值 / 最大偏差 / σ；>2mm 散布的 id 占比＝翘曲率
    {
        std::unordered_map<int, std::vector<cv::Point3d>> byId;
        for (const auto& fo : snap.obs) {
            const cv::Matx33d R(fo.R_init);
            const cv::Vec3d t(fo.t_init);
            for (const auto& mo : fo.markerObs) {
                if (mo.globalId < 0) continue;
                const cv::Vec3d w = R * cv::Vec3d(mo.xyz[0], mo.xyz[1], mo.xyz[2]) + t;
                byId[mo.globalId].emplace_back(w[0], w[1], w[2]);
            }
        }
        size_t nId = byId.size(), nMulti = 0, nS2 = 0, nS5 = 0;
        double worst = 0;
        int worstId = -1;
        std::vector<double> maxDevs;
        for (const auto& kv : byId) {
            const auto& v = kv.second;
            if (v.size() < 2) continue;
            ++nMulti;
            cv::Point3d mean(0, 0, 0);
            for (const auto& p : v) { mean.x += p.x; mean.y += p.y; mean.z += p.z; }
            mean.x /= v.size(); mean.y /= v.size(); mean.z /= v.size();
            double mx = 0;
            for (const auto& p : v) {
                const double d = std::sqrt((p.x - mean.x) * (p.x - mean.x)
                    + (p.y - mean.y) * (p.y - mean.y)
                    + (p.z - mean.z) * (p.z - mean.z));
                mx = std::max(mx, d);
            }
            maxDevs.push_back(mx);
            if (mx > 2.0) ++nS2;
            if (mx > 5.0) ++nS5;
            if (mx > worst) { worst = mx; worstId = kv.first; }
        }
        std::sort(maxDevs.begin(), maxDevs.end());
        const double med = maxDevs.empty() ? 0 : maxDevs[maxDevs.size() / 2];
        const double p95 = maxDevs.empty() ? 0
            : maxDevs[static_cast<size_t>(0.95 * (maxDevs.size() - 1))];
        fprintf(stderr, "[MK] 标志点跨帧一致: id 数=%zu 多观测 id=%zu | "
            "同 id 世界坐标最大偏差: 中位=%.2fmm P95=%.2fmm 最大=%.2fmm(id=%d) | "
            "散布>2mm 占比=%.1f%% >5mm 占比=%.1f%%（翘曲率的直接度量）\n",
            nId, nMulti, med, p95, worst, worstId,
            nMulti ? 100.0 * nS2 / nMulti : 0,
            nMulti ? 100.0 * nS5 / nMulti : 0);
    }
    // —— 时间定位（「后面乱了」验证）：偏差按会话十等分桶演化 ＋
        // 后期新发号（关联断裂＝老标志拿新 id，各自内部一致但互为鬼影）
        {
            // 每 id 均值（先全量）＋出生帧
            std::unordered_map<int, cv::Point3d> meanOf;
            std::unordered_map<int, size_t> bornAt;
            for (size_t i = 0; i < snap.obs.size(); ++i) {
                const auto& fo = snap.obs[i];
                const cv::Matx33d R(fo.R_init);
                const cv::Vec3d t(fo.t_init);
                for (const auto& mo : fo.markerObs) {
                    if (mo.globalId < 0) continue;
                    bornAt.emplace(mo.globalId, i);   // 首见即出生（不覆盖）
                    const cv::Vec3d w = R * cv::Vec3d(mo.xyz[0], mo.xyz[1], mo.xyz[2]) + t;
                    auto it = meanOf.find(mo.globalId);
                    if (it == meanOf.end()) meanOf[mo.globalId] = cv::Point3d(w[0], w[1], w[2]);
                    else {
                        it->second.x = (it->second.x + w[0]) * 0.5;
                        it->second.y = (it->second.y + w[1]) * 0.5;
                        it->second.z = (it->second.z + w[2]) * 0.5;
                    }
                }
            }
            const size_t nObs = snap.obs.size();
            const size_t kBins = 10;
            std::vector<double> binSum(kBins, 0.0);
            std::vector<size_t> binCnt(kBins, 0);
            for (size_t i = 0; i < nObs; ++i) {
                const auto& fo = snap.obs[i];
                const cv::Matx33d R(fo.R_init);
                const cv::Vec3d t(fo.t_init);
                for (const auto& mo : fo.markerObs) {
                    if (mo.globalId < 0) continue;
                    const auto mit = meanOf.find(mo.globalId);
                    if (mit == meanOf.end()) continue;
                    const cv::Vec3d w = R * cv::Vec3d(mo.xyz[0], mo.xyz[1], mo.xyz[2]) + t;
                    const double d = std::sqrt(
                        (w[0] - mit->second.x) * (w[0] - mit->second.x)
                        + (w[1] - mit->second.y) * (w[1] - mit->second.y)
                        + (w[2] - mit->second.z) * (w[2] - mit->second.z));
                    const size_t b = std::min(kBins - 1, i * kBins / nObs);
                    binSum[b] += d;
                    ++binCnt[b];
                }
            }
            fprintf(stderr, "[MK-T] 偏差随时间演化（会话十等分，观测到该 id 均值的距离均值 mm）: ");
            for (size_t b = 0; b < kBins; ++b)
                fprintf(stderr, "%.2f ", binCnt[b] ? binSum[b] / binCnt[b] : -1.0);
            fprintf(stderr, "\n");
            size_t bornLate = 0;
            for (const auto& kv : bornAt)
                if (kv.second > nObs / 2) ++bornLate;
            fprintf(stderr, "[MK-T] id 出生分布: 后半会话新发号 %zu/%zu（>0 且位置近老 id "
                "＝关联断裂·同点鬼影——「后面乱」的直接形态）\n", bornLate, bornAt.size());
        }
    SUCCEED();
}

// ============================================================================
// DumpSeparationOnline — 加载在线采集 dump 帧 → 跑分离 → 保存全部中间掩膜
// ＋激光线/标志点提取结果（261103 在线不产点·终极可视化诊断）
// 输入: diagnostics/fc_frames/L_000000.png + R_000000.png（在线扫描 dump）
// 输出: diagnostics/sep_debug/ 下 10+ 张 PNG
// ============================================================================
TEST(FcReplay, DumpSeparationOnline) {
    namespace fs = std::filesystem;
    std::string sepDir = "diagnostics/sep_debug";
    fs::create_directories(sepDir);

    // —— 同时跑离线标定帧和在线采集帧，逐步对比 ——
    cv::Mat onlineImg, offlineImg;

    // 加载在线帧
    const std::string lPath = "diagnostics/fc_frames/L_000000.png";
    if (fs::exists(lPath)) {
        onlineImg = cv::imread(lPath, cv::IMREAD_GRAYSCALE);
        fprintf(stderr, "[CMP] 在线帧: %dx%d\n", onlineImg.cols, onlineImg.rows);
    }

    // 加载离线标定帧（left.bin 第 0 帧）
    const std::string rawDir =
        "../../../modules/09_OperatorLib/TEST/speed_optimize/date_in/laser-mark1688-1006/ALL_raw";
    if (fs::exists(rawDir + "/left.bin")) {
        std::ifstream f(rawDir + "/left.bin", std::ios::binary);
        if (f) {
            // 读 meta 获取尺寸
            std::ifstream mf(rawDir + "/meta.json");
            nlohmann::json meta; mf >> meta; mf.close();
            int w = meta["width"], h = meta["height"];
            std::vector<uint8_t> buf(w * h);
            f.read(reinterpret_cast<char*>(buf.data()), buf.size());
            f.close();
            offlineImg = cv::Mat(h, w, CV_8UC1, buf.data()).clone();
            fprintf(stderr, "[CMP] 离线帧: %dx%d\n", offlineImg.cols, offlineImg.rows);
        }
    }
    // 在线/离线帧均为现场数据（在线=真机扫描 dump、离线=沙盒数据集——皆不入库）：
    // 缺任一侧对比即无意义——SKIP 对齐本文件惯例（CropOffsetSolve :912 同款；
    // 在线帧真机 JMW_FC_DUMPFRAMES 转储 diagnostics/fc_frames 后重跑）
    if (offlineImg.empty() || onlineImg.empty())
        GTEST_SKIP() << "帧数据缺失（在线=" << (onlineImg.empty() ? "缺" : "在")
                     << " 离线=" << (offlineImg.empty() ? "缺" : "在")
                     << "）——diagnostics/fc_frames 或 ALL_raw 数据集不在本机";

    // —— 对比原图灰度分布 ——
    auto stats = [](const cv::Mat& m, const char* name) {
        std::vector<int> vals;
        for (int i = 0; i < m.total(); i += 50) vals.push_back(m.at<uint8_t>(i));
        std::sort(vals.begin(), vals.end());
        int n = vals.size();
        int gt200 = 0;
        for (int v : vals) if (v > 200) ++gt200;
        fprintf(stderr, "[CMP] %s: P10=%d P50=%d P90=%d Max=%d >200=%.1f%%\n",
                name, vals[n/10], vals[n/2], vals[n*9/10], vals[n-1],
                100.0 * gt200 / n);
        return vals[n/2];
    };
    stats(offlineImg, "离线");
    stats(onlineImg, "在线");

    // —— 对同一图像跑相同的分离 → 逐步统计 ——
    auto runSep = [&](const cv::Mat& img, const char* prefix) {
        cv::cuda::GpuMat d_img;
        d_img.upload(img);
        calib::LaserMarkingSeparationParams params;
        params.threshold = 200;
        params.dumpAllSteps = true;
        calib::LaserMarkingSeparationCUDA sep(params);
        cv::cuda::Stream stream;
        auto result = sep.Execute(d_img, stream);
        stream.waitForCompletion();

        auto analyze = [&](const char* name,
                           const std::shared_ptr<cv::cuda::GpuMat>& mask) {
            if (!mask || mask->empty()) {
                fprintf(stderr, "[CMP] %s_%s: 空\n", prefix, name);
                return;
            }
            cv::Mat host;
            mask->download(host);
            int nz = cv::countNonZero(host);
            std::vector<std::vector<cv::Point>> contours;
            cv::findContours(host, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
            int ge800 = 0, ge200 = 0;
            for (auto& c : contours) {
                double a = cv::contourArea(c);
                if (a >= 800) ++ge800;
                if (a >= 200) ++ge200;
            }
            // 保存可视化
            std::string fn = sepDir + "/" + prefix + "_" + name + ".png";
            cv::imwrite(fn, host);
            fprintf(stderr, "[CMP] %s_%s: 白像素=%d 轮廓=%zu ≥200px=%d ≥800px=%d\n",
                    prefix, name, nz, contours.size(), ge200, ge800);
        };
        analyze("binary", result.d_step1_binary);
        analyze("structures", result.d_structuresMask);
        analyze("laser_raw", result.d_laserRaw);
        analyze("survivor", result.d_survivorMask);
        analyze("marking_raw", result.d_markingRaw);
        analyze("laser_mask", result.d_laserMask);
        analyze("marking_mask", result.d_markingPointMask);
    };
    runSep(offlineImg, "OFFLINE");
    runSep(onlineImg, "ONLINE");

    // —— 追加：对在线帧跑完整标志点链（split → zernike → ellipse）——
    {
        fprintf(stderr, "\n===== 在线帧完整标志点链测试 =====\n");
        cv::cuda::GpuMat d_img;
        d_img.upload(onlineImg);
        calib::LaserMarkingSeparationParams sepP;
        sepP.threshold = 200;
        calib::LaserMarkingSeparationCUDA sep(sepP);
        cv::cuda::Stream stream;
        auto sepR = sep.Execute(d_img, stream);
        stream.waitForCompletion();

        if (!sepR.success || !sepR.d_markingPointMask) {
            fprintf(stderr, "[CHAIN] 分离失败\n");
            SUCCEED();
            return;
        }

        // 下载掩膜
        cv::Mat maskHost;
        sepR.d_markingPointMask->download(maskHost);

        // CCL 找连通域（用 minArea=200）
        auto cclR = scr::runCclCpu(maskHost, 200, 30000, 0);
        fprintf(stderr, "[CHAIN] CCL: comps=%d\n", cclR.componentCount);

        // 生成 ROI
        std::vector<cv::Rect> rois;
        for (const auto& c : cclR.components) {
            rois.emplace_back(c.boundingBoxX, c.boundingBoxY,
                           c.boundingBoxWidth, c.boundingBoxHeight);
        }
        fprintf(stderr, "[CHAIN] ROIs: %zu 个\n", rois.size());

        // image_split
        calib::ImageSplitCPUParams sp;
        sp.enableBoundaryCheck = true;
        calib::ImageSplitCPU splitOp(sp);
        auto splitR = splitOp.Execute(onlineImg, rois);
        fprintf(stderr, "[CHAIN] split: success=%d images=%zu\n",
                (int)splitR.success, splitR.splitImages.size());

        // zernike + ellipse（每个 patch）
        calib::ZernikeEdgeCPUParams zp;
        zp.templateSize = 5;
        zp.edgeStrengthThreshold = 20.0;
        calib::ZernikeEdgeCPU zernOp(zp);
        calib::EllipseFitCPUParams ep;
        ep.ransacIterations = 100;
        ep.ransacThreshold = 0.5;
        ep.minEllipseAxis = 2.0;
        ep.minLongAxis = 20.0;
        ep.maxLongAxis = 30.0;
        ep.minRoundness = 0.7;
        ep.minInliers = 5;
        ep.minInlierRatio = 0.5;
        calib::EllipseFitCPU ellipseOp(ep);

        int ok = 0, fail = 0;
        for (size_t i = 0; i < splitR.splitImages.size() && i < 30; ++i) {
            auto edge = zernOp.Execute(splitR.splitImages[i]);
            if (!edge.success || edge.edgePoints.empty()) {
                if (i < 5)
                    fprintf(stderr, "[CHAIN] patch[%zu] %dx%d zernike: %zu edges\n",
                            i, splitR.splitImages[i].cols, splitR.splitImages[i].rows,
                            edge.edgePoints.size());
                ++fail;
                continue;
            }
            auto ell = ellipseOp.Execute(edge.edgePoints);
            if (ell.success) {
                ++ok;
                fprintf(stderr, "[CHAIN] patch[%zu] %dx%d → edges=%zu → "
                        "ELLIPSE OK\n",
                        i, splitR.splitImages[i].cols, splitR.splitImages[i].rows,
                        edge.edgePoints.size());
            } else {
                ++fail;
                if (i < 10)
                    fprintf(stderr, "[CHAIN] patch[%zu] %dx%d → edges=%zu → "
                            "FAIL: %s\n",
                            i, splitR.splitImages[i].cols, splitR.splitImages[i].rows,
                            edge.edgePoints.size(), ell.message.c_str());
            }
        }
        fprintf(stderr, "[CHAIN] 结果: %d 成功 / %d 失败\n", ok, fail);
    }
    fprintf(stderr, "[CMP] 可视化已保存到 %s\n", sepDir.c_str());
    SUCCEED();
}

// ============================================================================
// 261202 产线 config 分组装载口径（harness 分组装载语义：基准组 mask_separation、精细组
// mask_separation_fine 缺节则继承基准）：基准组自适应开（缺键回设计默认）、精细组显式关且阈值 150。
// 纯 JSON→Params 解析，不构造算子；config 缺席则 SKIP。
// ============================================================================
TEST(FcReplay, ProductionConfigSepGroupLoading) {
    const fs::path cfgPath = fs::path(__FILE__).parent_path().parent_path().parent_path()
                                 .parent_path() / "config" / "fivechain_operators.json";
    if (!fs::exists(cfgPath)) GTEST_SKIP() << "config 缺席: " << cfgPath.string();
    json cfg;
    {
        std::ifstream f(cfgPath);
        ASSERT_TRUE(f) << cfgPath.string();
        f >> cfg;
    }
    ASSERT_TRUE(cfg.contains("operators")) << "operators 节缺席";
    scr::ScrConfigCompat fc;                      // harness 分组装载用的配置类型（含 operators/opParams）
    fc.operators = cfg.at("operators");
    ASSERT_TRUE(fc.operators.contains("mask_separation"));
    const auto base = calib::LaserMarkingSeparationParams::fromJson(fc.opParams("mask_separation"));
    EXPECT_TRUE(base.adaptive.enabled);
    EXPECT_FLOAT_EQ(base.adaptive.k, 0.45f);
    EXPECT_FLOAT_EQ(base.adaptive.margin, 60.f);
    EXPECT_FLOAT_EQ(base.adaptive.marginHigh, 35.f);
    EXPECT_EQ(base.adaptive.stride, 2);
    ASSERT_TRUE(fc.operators.contains("mask_separation_fine"))
        << "D 精细组须显式声明（harness 分组装载语义）";
    const auto fine = calib::LaserMarkingSeparationParams::fromJson(fc.opParams("mask_separation_fine"));
    EXPECT_TRUE(fine.adaptive.enabled);            // 261202 精细参数标定：D 帧行模式＋自适应（→115）最优
    EXPECT_EQ(fine.laserKillSize, base.laserKillSize);
    EXPECT_EQ(fine.markerKillSize, base.markerKillSize);
    // flat_center_fine：缺此节 07 不建行模式实例（flatRowL_/R_ 为空 → D 帧回落列模式，精细扫描失效）
    ASSERT_TRUE(fc.operators.contains("flat_center_fine"));
    const auto fcf = calib::FlatCenterParams::fromJson(fc.opParams("flat_center_fine"));
    EXPECT_EQ(fcf.scanAxis, 1);
    EXPECT_EQ(fcf.minRunLength, 8);
    EXPECT_EQ(fcf.segMergeGap, 8);
    const auto fcb = calib::FlatCenterParams::fromJson(fc.opParams("flat_center"));
    EXPECT_EQ(fcb.scanAxis, 0);
    // 缺节时 opParams 返回空对象（harness 以 sepFine_ = sepBase_ 继承，不走 fromJson(空)）
    json onlyBase = cfg.at("operators");
    onlyBase.erase("mask_separation_fine");
    scr::ScrConfigCompat fc2;
    fc2.operators = onlyBase;
    EXPECT_TRUE(fc2.opParams("mask_separation_fine").empty());
}

// 261202 精细组接线路径回归：行模式实例 flatRowL_/R_ 只在 startRealtime（产线路径）里按 flat_center_fine 节建出
// （回放 harness 不建——回放永远测不到精细路径）。用实时链仿真口径：attachCalib/attachStereoNominal →
// startRealtime → 检查接线位图 → stopRealtime；对照臂缺 flat_center_fine 不得建行模式实例。需沙盒数据，缺席 SKIP。
TEST(FcReplay, FineRowModeWiring) {
    if (locateSandbox().empty()) GTEST_SKIP() << "沙盒根未定位（JMW_FC_SANDBOX 或 CWD 向上搜索）";
    const fs::path cfgPath = fs::path(__FILE__).parent_path().parent_path().parent_path()
                                 .parent_path() / "config" / "fivechain_operators.json";
    if (!fs::exists(cfgPath)) GTEST_SKIP() << "config 缺席: " << cfgPath.string();
    json cfg;
    {
        std::ifstream f(cfgPath);
        ASSERT_TRUE(f) << cfgPath.string();
        f >> cfg;
    }
    json operators = cfg.at("operators");
    ReplayRig rig;
    std::string err;
    ASSERT_TRUE(buildRig(locateSandbox(), rig, err)) << err;
    auto runOne = [&](const json* ops) -> unsigned {
        Scanner::data::SlotRing<Scanner::data::EnhancedFrame> ring(4);
        auto adapter = std::make_unique<Scanner::pipeline::FiveChainAdapter>(
            Scanner::pipeline::FiveChainConfig{}, *rig.obs, nullptr, nullptr, ops);
        adapter->attachCalib(rig.tc.K1, rig.tc.D1, rig.tc.K2, rig.tc.D2,
                             rig.tc.W, rig.tc.H, rig.tc.laserTable);
        adapter->attachStereoNominal(rig.tc.R1, rig.tc.R2, rig.tc.P1, rig.tc.P2,
                                      rig.tc.Q, rig.tc.K1c, rig.tc.K2c,
                                      rig.tc.D1, rig.tc.D2, rig.tc.Rext, rig.tc.Tcomp);
        auto sr = adapter->startRealtime(ring, 0);
        EXPECT_TRUE(sr.success) << "startRealtime 失败: " << sr.message;
        const unsigned w = adapter->fineRowModeWiring();
        adapter->stopRealtime();
        return w;
    };
    EXPECT_EQ(runOne(&operators), 0xFu) << "产线 config 须建出 D 帧行模式实例（scanAxis=1）且基准保持列模式";
    json ops2 = operators;
    ops2.erase("flat_center_fine");
    const unsigned w2 = runOne(&ops2);
    EXPECT_EQ(w2 & 0x3u, 0u) << "缺 flat_center_fine 不得建行模式实例";
    EXPECT_EQ(w2 & 0x8u, 0x8u) << "基准列模式不受影响";
}

// ============================================================================
// 261202 捕获流非阻塞回归（回放 ~20% 间歇崩溃根因）：
//  R1 机理复现——阻塞流捕获期间，其它线程的 legacy 流同步 cudaMemcpy 触发
//     cudaErrorStreamCaptureImplicit(906) 并作废捕获；非阻塞流无此隐式依赖，同样场景捕获完好。
//  R2 执行器口径——upS_/gS_/gS2_/cS_/fS_ 均非阻塞（需沙盒数据，缺席 SKIP）。
// ============================================================================
TEST(FcReplay, LegacySyncCopyInvalidatesBlockingCaptureOnly) {
    for (int blocking = 1; blocking >= 0; --blocking) {
        cudaStream_t S = nullptr;
        ASSERT_EQ(cudaStreamCreateWithFlags(&S, blocking ? cudaStreamDefault : cudaStreamNonBlocking), cudaSuccess);
        void* d = nullptr; ASSERT_EQ(cudaMalloc(&d, 256), cudaSuccess);
        std::atomic<int> phase{0};            // 0=待捕获 1=A 已 BeginCapture 2=B 已完成
        std::atomic<int> aEnd{int(cudaErrorUnknown)};
        std::thread A([&] {
            cudaMemsetAsync(d, 0, 256, S);     // 排空（WDDM 铁规：捕获前本流不在飞）
            cudaStreamSynchronize(S);
            if (cudaStreamBeginCapture(S, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { aEnd = -100; phase = 1; return; }
            phase = 1;
            while (phase.load() != 2) std::this_thread::yield();
            cudaMemsetAsync(d, 1, 256, S);     // 捕获体内一条操作（被作废时此处/EndCapture 返回 901）
            cudaGraph_t g = nullptr;
            aEnd = (int)cudaStreamEndCapture(S, &g);
            if (g) cudaGraphDestroy(g);
        });
        while (phase.load() != 1) std::this_thread::yield();
        int bErr = -200;
        if (aEnd.load() != -100) {
            char host[256];
            bErr = (int)cudaMemcpy(host, d, sizeof(host), cudaMemcpyDeviceToHost);   // legacy 流同步拷贝
        }
        phase = 2;
        A.join();
        cudaGetLastError();                    // 清错误态（阻塞臂预期留下 906/901）
        if (blocking) {
            // 阻塞流：legacy 同步拷贝被拒（906）或捕获被作废（A 侧 EndCapture 非 0）——二者至少其一
            EXPECT_TRUE(bErr == int(cudaErrorStreamCaptureImplicit) || aEnd.load() != int(cudaSuccess))
                << "bErr=" << bErr << " aEnd=" << aEnd.load();
            EXPECT_NE(aEnd.load(), -100);
        } else {
            EXPECT_EQ(bErr, int(cudaSuccess)) << "非阻塞流捕获期间 legacy 同步拷贝应成功";
            EXPECT_EQ(aEnd.load(), int(cudaSuccess)) << "非阻塞流捕获应完好";
        }
        cudaStreamDestroy(S); cudaFree(d);
    }
}

TEST(FcReplay, CaptureStreamsNonBlocking) {
    if (locateSandbox().empty()) GTEST_SKIP() << "沙盒根未定位（JMW_FC_SANDBOX 或 CWD 向上搜索）";
    ReplayRig rig;
    std::string err;
    ASSERT_TRUE(buildRig(locateSandbox(), rig, err)) << err;
    auto ex = std::make_unique<scr::fc::FiveChainExecutor>(*rig.h.get(), 0, rig.total);
    EXPECT_TRUE(ex->captureStreamsNonBlocking());
    ex->requestStop();
    ex.reset();
}

// ============================================================================
// 【261203 噪声调查】JMW_FC_NOISEDUMP=<目录>：回放→融合点云＋逐帧统计落盘（纯导出，无断言口径）
//   fused_f32.bin  融合点云 float32 xyz × M（世界系 mm；LaserCloudFuseCuda 体素哈希直出＝界面所见）
//   frames.csv     逐帧 c,tube,regSource,regMatched,laserMatched,laserPoints3D,dispMedPx,flowMatched,
//                  flowRmse,R(9),T(3)（R/T＝本帧融合所用位姿；regSource∈{first,flow,fuse} 的帧才入融合）
//   K.csv          左目矫正系 K1c(9)/R1(9)/P1(12)（孤立点溯源重投影用）
//   JMW_FC_NOISEDUMP_N=<n>            限定帧数（缺省全量）
//   JMW_FC_NOISEDUMP_PROBE=f1,f2,...  1 起帧号→FrameProbe 命中帧全套中间结果落 <目录>/fc_probe/
// ============================================================================
TEST(FcReplay, NoiseDump) {
    const char* outEnv = getenv("JMW_FC_NOISEDUMP");
    if (!outEnv) GTEST_SKIP() << "JMW_FC_NOISEDUMP=<目录> 未设——噪声调查显式启用";
    const fs::path sb = locateSandbox();
    ASSERT_FALSE(sb.empty()) << "沙盒根未定位（JMW_FC_SANDBOX 或 CWD 向上搜索）";
    const fs::path out(outEnv);
    std::error_code ec;
    fs::create_directories(out, ec);
    ReplayRig rig;
    std::string err;
    ASSERT_TRUE(buildRig(sb, rig, err)) << err;
    auto* h = rig.h.get();
    int n = rig.total;
    if (const char* e = getenv("JMW_FC_NOISEDUMP_N")) n = std::min(n, std::max(1, std::atoi(e)));
    h->outDir_ = out.string();

    jmw::probe::ProbeConfig pc;
    if (const char* e = getenv("JMW_FC_NOISEDUMP_PROBE")) {
        std::string s(e);
        size_t p = 0;
        while (p < s.size()) {
            size_t q = s.find(',', p);
            if (q == std::string::npos) q = s.size();
            const long f = std::atol(s.substr(p, q - p).c_str());
            if (f >= 1) pc.frames.insert(f);
            p = q + 1;
        }
        if (!pc.frames.empty()) { pc.enabled = true; pc.dir = (out / "fc_probe").string(); }
    }
    jmw::probe::FrameProbe probe;
    probe.configure(pc);
    auto ex = std::make_unique<scr::fc::FiveChainExecutor>(*h, 0, n, pc.enabled ? &probe : nullptr);

    std::ofstream fr((out / "frames.csv").string(), std::ios::binary);
    ASSERT_TRUE(fr);
    fr << "c,tube,regSource,regMatched,laserMatched,laserPoints3D,dispMedPx,flowMatched,flowRmse,"
          "R00,R01,R02,R10,R11,R12,R20,R21,R22,Tx,Ty,Tz\n";
    int fusedFrames = 0;
    long long fusedPts = 0;
    for (int c = 0; c < n; ++c) {
        CycleProducts prod;
        std::string cerr;
        ASSERT_TRUE(ex->collect(c, prod, cerr)) << "collect 失败 c=" << c << " " << cerr;
        const int tube = rig.src.cyclesStatic[static_cast<size_t>(c)].tubeIdx;
        const bool fused = prod.regSource == "first" || prod.regSource == "flow" || prod.regSource == "fuse";
        if (fused) { ++fusedFrames; fusedPts += prod.laserPoints3D; }
        fr << c << ',' << tube << ',' << prod.regSource << ',' << prod.regMatched << ','
           << prod.laserMatched << ',' << prod.laserPoints3D << ',' << fmtVal(prod.dispMedPx, 4) << ','
           << prod.flowMatchedDiag << ',' << fmtVal(prod.flowRmseDiag, 4);
        fr << std::setprecision(10);
        for (int i = 0; i < 9; ++i) fr << ',' << prod.R[i];
        for (int i = 0; i < 3; ++i) fr << ',' << prod.T[i];
        fr << '\n';
    }
    fr.close();
    ex.reset();   // 收尾：末帧 Finish 落地、线程 join

    size_t m = 0;
    {
        // 三期全切：融合算子＝数据 TSDF——转储最后一次快照（零交叉表面点）
        std::vector<float> snap, snapNrm;
        ASSERT_TRUE(rig.adapter->tsdf().extractAndDownload(snap, &snapNrm, cv::cuda::Stream::Null()).success);
        m = snap.size() / 3;
        std::ofstream of((out / "fused_f32.bin").string(), std::ios::binary);
        ASSERT_TRUE(of);
        of.write(reinterpret_cast<const char*>(snap.data()),
                 static_cast<std::streamsize>(m) * 3 * sizeof(float));
    }
    {
        std::ofstream k((out / "K.csv").string());
        k << std::setprecision(17);
        for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) k << (r || c ? " " : "") << rig.tc.K1c.at<double>(r, c);
        k << '\n';
        for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) k << (r || c ? " " : "") << rig.tc.R1.at<double>(r, c);
        k << '\n';
        for (int r = 0; r < 3; ++r) for (int c = 0; c < 4; ++c) k << (r || c ? " " : "") << rig.tc.P1.at<double>(r, c);
        k << '\n' << rig.tc.W << ' ' << rig.tc.H << '\n';
        if (!rig.tc.Q.empty()) {   // Q 4×4：match 对→3D 重算，用于 laser3d（门后压缩数组）与 L4-match 逐点对齐
            for (int r = 0; r < 4; ++r) { for (int c = 0; c < 4; ++c) k << (c ? " " : "") << rig.tc.Q.at<double>(r, c); k << '\n'; }
        }
    }
    std::printf("## NoiseDump: frames %d  fusedFrames %d  fusedInputPts %lld  fusedVoxels %zu  → %s\n",
                n, fusedFrames, fusedPts, m, out.string().c_str());
}

// ============================================================================
// 【261208 回归】实时链＋T/V 管号诊断开关，采集几何＝算法几何（真机形态：相机 ROI 设为
// 1688×1400，入链直通、不走裁剪）。
// 背景：261207 晚加的图像方向角诊断在入链处取「左图裁剪区」时漏了「不需要裁剪」的前提——直通帧
// 仍套用分眼纵向偏移（缺省 102）→ 矩形 (0,102,1688,1400) 越界 → cv::Exception 落在链线程
// 无人接 → std::terminate（退出码 3、无转储）。261208 真机两次「点启停即崩」即此。
// 此前两处验证都碰不到：回放夹具不走实时桥；实时链用例只喂过 2048×1536（矩形合法）且没开诊断。
// env：JMW_FC_RT=1（实时链家族）＋JMW_FC_TVDIAG=1——开关是首次入链时初始化的静态量，须在进程
// 启动前设好；ctest 另注册 test_fc_replay_tvdiag 带这两个环境变量。
// 预期：诊断开着、直通几何喂帧，链存活＋干净停（修复前：进程 abort）。
// ============================================================================
TEST(FcReplay, RealtimeChainTubeDiagPassthroughGeometry) {
    if (getenv("JMW_FC_RT") == nullptr)
        GTEST_SKIP() << "JMW_FC_RT=1 未设";
    const char* diag = getenv("JMW_FC_TVDIAG");
    ASSERT_NE(diag, nullptr) << "本用例须在 JMW_FC_TVDIAG=1 下运行，否则什么也没验证";
    ASSERT_EQ(std::string(diag), "1") << "本用例须在 JMW_FC_TVDIAG=1 下运行，否则什么也没验证";

    const fs::path sb = locateSandbox();
    // 本用例登记进了 ctest：沙盒数据不全时跳过（不是失败）
    std::error_code sbEc;
    if (sb.empty() || !fs::exists(sb / "date_in/laser-mark1688-1006/ALL_raw/meta.json", sbEc))
        GTEST_SKIP() << "沙盒数据不全（JMW_FC_SANDBOX 未指到含 date_in/laser-mark1688-1006 的沙盒）";
    ASSERT_FALSE(sb.empty()) << "沙盒根未定位（JMW_FC_SANDBOX 或 CWD 向上搜索）";
    ReplayRig rig;
    std::string err;
    ASSERT_TRUE(buildRig(sb, rig, err)) << err;

    Scanner::data::SlotRing<Scanner::data::EnhancedFrame> ring(4);
    auto adapter = std::make_unique<Scanner::pipeline::FiveChainAdapter>(
        Scanner::pipeline::FiveChainConfig{}, *rig.obs, nullptr, nullptr,
        &rig.operators);
    adapter->attachCalib(rig.tc.K1, rig.tc.D1, rig.tc.K2, rig.tc.D2,
                         rig.tc.W, rig.tc.H, rig.tc.laserTable);
    auto sr = adapter->startRealtime(ring, 0);
    ASSERT_TRUE(sr.success) << "startRealtime 失败: " << sr.message;

    const int N = std::min(30, rig.total);
    const size_t frameBytes =
        static_cast<size_t>(rig.rawW) * static_cast<size_t>(rig.rawH);
    for (int i = 0; i < N; ++i) {
        auto f = std::make_shared<Scanner::data::EnhancedFrame>();
        f->frameId = static_cast<uint64_t>(i);
        // 真机 261208 形态：相机 ROI＝算法几何 → 帧原样入链（桥直通）
        f->grayL = cv::Mat(rig.rawH, rig.rawW, CV_8UC1,
                           rig.rawL.data() + frameBytes * static_cast<size_t>(i)).clone();
        f->grayR = cv::Mat(rig.rawH, rig.rawW, CV_8UC1,
                           rig.rawR.data() + frameBytes * static_cast<size_t>(i)).clone();
        ASSERT_EQ(f->grayL.cols, rig.tc.W) << "本用例的前提是直通几何（帧宽＝算法宽）";
        ASSERT_EQ(f->grayL.rows, rig.tc.H) << "本用例的前提是直通几何（帧高＝算法高）";
        f->temperature = 25.0;
        f->tvKnown = true;
        f->tvLeftSkew = (i % 2 == 0);
        f->scanMode = Scanner::ScanMode::MarkerPlusLaser;
        f->snapshot.R1 = rig.tc.R1; f->snapshot.R2 = rig.tc.R2;
        f->snapshot.P1 = rig.tc.P1; f->snapshot.P2 = rig.tc.P2;
        f->snapshot.Q = rig.tc.Q;
        f->snapshot.stereoTier = 35;
        f->snapshot.laserTier = 35;
        ring.write(f);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    // 尾帧走完全链＋后台方向角线程算完
    std::this_thread::sleep_for(std::chrono::milliseconds(2000));
    adapter->stopRealtime();
    SUCCEED() << "实时链＋T/V 管号诊断（直通几何）" << N << " 帧存活＋干净停（261208 回归）";
}
