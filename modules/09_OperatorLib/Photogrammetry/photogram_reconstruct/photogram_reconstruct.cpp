// photogram_reconstruct.cpp —— 编码点重建驱动（v3 认证管线移植的装配层）
//
// 逐阶段对位沙盒认证源（数值路径逐句对齐，中间量可逐一对拍）：
//   步骤1/3   recon_v2.py  undistort_uv / incremental_orient / mini_bba
//   步骤2     recon_main.py load_obs（连续窗口观测数最大；N=190 时全选）
//   步骤4     recon_main.py final_bba（LM 50 轮 + 3 轮粗差降权 thr=max(3×med,2.0)）
//   步骤5/6   optimize_v3.py run_network 定尺（s=Σ(t·d)/Σ(d²)）与 constrained_bba
//             （sigma 阶梯收紧至约束距离残差 ≤0.02mm 即停）
// 数学内核＝本目录五件套：relativeOrientationRobust/resectionRobust（Orientation）、
// PhotogramSolver（Solver）、computeLinear（IntersectionScale）。
//
// 关键约定（与认证运行一致的口径，勿改）：
//   - 投影 u = W2 − F·q0/q2，v = H2 + F·q1/q2，相机沿 −Z 看（前方点 q2<0）；
//   - 去畸变后观测中心在 (W/2,H/2)＝(844,700)，不是 (CX,CY)；
//   - PhotogramSolver 的 setRow 列必须严格升序（约束行 ja>jb 时整行换序）；
//   - LM 接受准则新旧 Phi 同权重口径（加权 Phi 对加权 Phi）；
//   - dxn/dyn/NS/duP/dvP 与认证源逐字对应：
//       dxn=[−F/q2, 0, F·q0/q2²]、dyn=[0, −F/q2, F·q1/q2²]，
//       duP=dxn·R、dvP=−(dyn·R)、NS=skew(q 形)·J_left(w)，
//       duW=dxn·NS、dvW=−(dyn·NS)；cam0 固定（无位姿列），cam_i 列=b0..b0+5
//     （b0=(i−1)·6，δw 三个＋δXc 三个），点列=BASE_PT+3j 起。
#include "photogram_reconstruct.h"

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <Eigen/SparseLU>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "IntersectionScale.h"
#include "Num.h"
#include "Orientation.h"
#include "Solver.h"
#include "track_matching.h"

namespace calib {
namespace {

// ===========================================================================
// 认证内参（v3 认证运行实际取值＝recon_v2.py 模块常量；完整精度参考值来自
// config/camera_calib_1688.json intrinsic.left，22.5°C——两者差 ~1e-5 相对量级，
// 但本管线初始对/逐片加入阶段对数值轨迹敏感（镜像后方交会解），以认证运行值为准）
// ===========================================================================
constexpr int kCamW = 1688, kCamH = 1400;
constexpr double kFx = 1835.98;
constexpr double kFy = 1836.19;
constexpr double kCx = 844.004;
constexpr double kCy = 722.696;
constexpr double kK1 = -0.07323;
constexpr double kK2 = 0.09669;
constexpr double kP1 = -0.000892;
constexpr double kP2 = -0.000994;
constexpr double kK3 = 0.27300;
constexpr double kF0 = (kFx + kFy) / 2.0;               // 去畸变帧主距
constexpr double kW2 = kCamW / 2.0, kH2 = kCamH / 2.0;  // 去畸变帧中心

// ===========================================================================
// 管线常量（沙盒认证值）
// ===========================================================================
constexpr int kImgMinObs = 3;             // 每张照片最少编码观测数
constexpr int kPairCandidates = 10;       // 初始对候选数（按公共编码数排序取前 10）
constexpr int kPairMinCommon = 5;           // 增量定向初始对门（认证=5）
constexpr int kDenseMatchEarlyCams = 90;     // 稠密匹配限早期片
constexpr int kDensePairMinCommon = 10;      // 稠密匹配对门（>=10 公共编码）     // 稠密匹配限早期片（前 90——平台
                                             // 前定向的片单应质量好、密度高）
constexpr double kRelOriMaxRms = 10.0;    // 初始对相对定向门
constexpr double kResectionMaxRms = 20.0; // 逐片后方交会门
constexpr int kResectionMinCommon = 3;    // 加入网络所需最少公共已定点
constexpr int kIntersectMaxViewers = 3;      // 交会新点最多使用的已定向片数
constexpr double kPruneGrossPx = 100.0;      // mini-BBA 前粗差点剪除门（仅真粗差；
                                             // 早期网正常点最差重投影可达 30~60px）
constexpr int kMiniBbaMinCams = 5;           // mini-BBA 起步片数（认证节奏每 5 片）
constexpr int kMiniBbaEvery = 5;             // 每定向 5 片做一次 mini-BBA
constexpr int kIncStarts = 3;           // 稠密多起点数（B 口径）
constexpr int kMiniBbaMaxIter = 40;          // 加深（原20）：C++ LM 收敛慢于认证 numpy
constexpr double kMiniBbaConverge = 1e-4;    // 早停：phi 相对改善 < 此值
constexpr int kBbaMaxIter = 50;              // 大网 BBA 迭代（认证 stageA 同值；
                                              // 曾因 PhotogramSolver 超时截短 30，
                                              // Eigen 稀疏求解器后恢复）
constexpr int kBbaRejectIter = 30;        // 降权轮内 LM 轮数（认证同值）
constexpr int kDenseBbaIter = 12;             // 稠密大网 BBA 迭代（认证 big_bba
                                              // run_lm(12) 同值——浅迭代+交叠剔除
                                              // 的节奏；深收敛会被离群拖偏）
constexpr int kDenseRejectRounds = 5;         // 稠密剔除轮（认证 big_bba
                                              // reject_rounds=5 同值）
constexpr double kRejectWeight = 1e-10;
constexpr double kRejectFactor = 3.0;
constexpr double kRejectFloor = 2.0;
constexpr double kTriReprojPx = 3.0;       // 三角化重投影门（C++ 位姿噪声略高——B 口径放宽）      // 降权阈下限（px）
constexpr double kEffWeightGate = 0.5;    // 有效观测权重门
constexpr double kTargetMm = 0.02;        // 约束阶梯 PASS 门（mm）
constexpr int kConstrainedMaxIter = 40;       // 稠密阶梯迭代（认证同值；曾因
                                              // PhotogramSolver 填充爆炸截短 20，
                                              // Eigen 稀疏求解器后恢复）
constexpr double kLamConstrained0 = 1e-6; // 约束平差 λ 初值（scipy 路径同值）
constexpr double kLamConstrainedDown = 0.3;
constexpr double kLamConstrainedMin = 1e-12;
constexpr double kLamConstrainedMax = 1e12;
constexpr double kSolverWFloor = 1e-8;    // 无约束 BBA 行权下限（认证同值）

// 分级门（设计文档 §二分级口径）
constexpr int kGradeAViews = 10;
constexpr double kGradeARmsPx = 0.5;
constexpr int kGradeBViews = 6;
constexpr double kGradeBRmsPx = 0.8;

// 调试日志（JMW_PHOTOGRAM_DEBUG=1 时 stderr 输出各阶段中间量，格式对齐沙盒认证日志
// 便于逐行对拍；发布路径零开销）
bool debugLog() {
    static const bool on = std::getenv("JMW_PHOTOGRAM_DEBUG") != nullptr;
    return on;
}
void dlog(const std::string& msg) {
    if (debugLog()) std::fprintf(stderr, "%s\n", msg.c_str());
}
std::string fmt(double v, int prec) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", prec, v);
    return buf;
}

// ===========================================================================
// 步骤 1：去畸变（recon_v2.undistort_uv 逐字对齐）
// ===========================================================================
std::pair<double, double> undistortUv(double u, double v) {
    double x0 = (u - kCx) / kFx;
    double y0 = (v - kCy) / kFy;
    double x = x0, y = y0;
    for (int i = 0; i < 30; ++i) {
        double r2 = x * x + y * y;
        double icd = 1.0 / (1.0 + kK1 * r2 + kK2 * r2 * r2 + kK3 * r2 * r2 * r2);
        double dx = 2.0 * kP1 * x * y + kP2 * (r2 + 2.0 * x * x);
        double dy = kP1 * (r2 + 2.0 * y * y) + 2.0 * kP2 * x * y;
        x = (x0 - dx) * icd;
        y = (y0 - dy) * icd;
    }
    return {x * kF0 + kCamW / 2.0, y * kF0 + kCamH / 2.0};  // 主点平移到 W/2,H/2
}

// ===========================================================================
// 数据形态
// ===========================================================================
struct UObs {
    int pid = -1;
    double u = 0.0, v = 0.0;   // 去畸变像素
};
struct ObsImage {
    std::string name;
    std::vector<UObs> obs;     // 保持检测行序
};

// 认证数据路径量化：沙盘认证管线消费检测 CSV（%.3f 文本）回读的观测，本驱动
// 的入口是内存像点（全精度）——相对定向稳健路径在近退化对上（如 000102+000114
// 认证 ret=-3.01）对 1e-4px 级输入差也会翻转分支，必须在去畸变前按 %.3f 量化
// 对齐认证数据面（printf 十进制舍入语义，snprintf→atof 往返逐位复刻）
double quantizePx3(double v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.3f", v);
    return std::atof(buf);
}

// 步骤 2：去畸变 + 连续窗口选片（recon_main.load_obs 对齐）
std::vector<ObsImage> buildObsImages(const std::vector<ImageObservation>& coded, int windowN) {
    std::map<std::string, std::vector<UObs>> byName;   // 名字有序＝照片排序
    for (const auto& o : coded) {
        if (o.pointId < 0) continue;
        auto [u2, v2] = undistortUv(quantizePx3(o.u), quantizePx3(o.v));
        byName[o.imageName].push_back(UObs{o.pointId, u2, v2});
    }
    std::vector<ObsImage> imgs;
    for (auto& [name, obs] : byName)
        if ((int)obs.size() >= kImgMinObs) imgs.push_back(ObsImage{name, std::move(obs)});
    if (windowN <= 0 || (int)imgs.size() <= windowN) {
        if (debugLog()) {
            long long tot = 0;
            for (auto& im : imgs) tot += (long long)im.obs.size();
            dlog("照片 " + std::to_string(imgs.size()) + " 张 (编码观测 " +
                 std::to_string(tot) + ", 全选)");
        }
        return imgs;
    }
    // 连续窗口：窗口内观测总数最大（并列取先，认证同款单遍扫描）
    std::vector<long long> counts(imgs.size());
    for (size_t i = 0; i < imgs.size(); ++i) counts[i] = (long long)imgs[i].obs.size();
    long long bestSum = 0;
    size_t bestStart = 0;
    long long run = 0;
    for (size_t i = 0; i < imgs.size(); ++i) {
        run += counts[i];
        if (i >= (size_t)windowN) run -= counts[i - windowN];
        if (i >= (size_t)windowN - 1 && run > bestSum) {
            bestSum = run;
            bestStart = i + 1 - windowN;
        }
    }
    dlog("连续窗口: " + imgs[bestStart].name + "~" + imgs[bestStart + windowN - 1].name + " (" +
         std::to_string(bestSum) + " 编码观测)");
    return std::vector<ObsImage>(imgs.begin() + bestStart, imgs.begin() + bestStart + windowN);
}

// 零畸变 io（观测已去畸变；定向内核走恒等 corrected_pixel）
struct IdentityIO : pg::DistortionIO {
    std::pair<double, double> corrected_pixel(double x, double y, double) const override {
        return {x, y};
    }
};

// SO(3) 左雅可比（photogrammetry_pipeline.J_left 对齐）
Eigen::Matrix3d jLeft(const Eigen::Vector3d& w) {
    Eigen::Matrix3d K;
    K << 0.0, -w[2], w[1], w[2], 0.0, -w[0], -w[1], w[0], 0.0;
    double th = w.norm();
    if (th < 1e-5) {
        Eigen::Matrix3d KK = K * K;
        return Eigen::Matrix3d::Identity() + 0.5 * K + KK / 6.0;
    }
    Eigen::Matrix3d KK = K * K;
    return Eigen::Matrix3d::Identity() + (1.0 - std::cos(th)) / (th * th) * K +
           (th - std::sin(th)) / (th * th * th) * KK;
}

// ===========================================================================
// BBA 共用：行构建（recon_v2.mini_bba / recon_main.final_bba / optimize_v3
// constrained_bba 的 build_rows 同一数学体）
// ===========================================================================
struct BbaRow {
    std::vector<int> cols;        // 严格升序
    std::vector<double> vu, vv;   // u/v 行系数（与 cols 对齐）
    double ru = 0.0, rv = 0.0;    // 残差（观测 − 投影）
    double w = 1.0;
};

// 单观测行：ci=相机序（0 固定），j=点列，basePt=点列起点
BbaRow buildImgRow(int ci, int j, double u, double v, const std::vector<Eigen::Vector3d>& wc,
                   const std::vector<Eigen::Vector3d>& Xc, const Eigen::MatrixXd& Pt,
                   int basePt) {
    BbaRow row;
    row.w = 1.0;
    Eigen::Matrix3d R = pg::rodrigues(wc[ci]);
    Eigen::Matrix3d Jl = jLeft(wc[ci]);
    Eigen::Vector3d q = R * (Pt.row(j).transpose() - Xc[ci]);
    double xn = -kF0 * q[0] / q[2];
    double yn = -kF0 * q[1] / q[2];
    row.ru = u - (kW2 + xn);
    row.rv = v - (kH2 - yn);
    double invz = 1.0 / q[2];
    Eigen::Vector3d dxn(-kF0 * invz, 0.0, kF0 * q[0] * invz * invz);
    Eigen::Vector3d dyn(0.0, -kF0 * invz, kF0 * q[1] * invz * invz);
    // 认证源 duP = dxn @ R（numpy 一维＝行向量）→ 本处 Rᵀ·dxn（列向量同值）
    Eigen::Vector3d duP = R.transpose() * dxn;
    Eigen::Vector3d dvP = -(R.transpose() * dyn);
    int c0 = basePt + 3 * j;
    if (ci == 0) {
        row.cols = {c0, c0 + 1, c0 + 2};
        row.vu = {duP[0], duP[1], duP[2]};
        row.vv = {dvP[0], dvP[1], dvP[2]};
    } else {
        Eigen::Matrix3d NS = Eigen::Matrix3d::Zero();
        NS(0, 1) = q[2]; NS(0, 2) = -q[1];
        NS(1, 0) = -q[2]; NS(1, 2) = q[0];
        NS(2, 0) = q[1]; NS(2, 1) = -q[0];
        NS = NS * Jl;
        Eigen::Vector3d duW = NS.transpose() * dxn;
        Eigen::Vector3d dvW = -(NS.transpose() * dyn);
        int b0 = (ci - 1) * 6;
        row.cols = {b0, b0 + 1, b0 + 2, b0 + 3, b0 + 4, b0 + 5, c0, c0 + 1, c0 + 2};
        row.vu = {duW[0], duW[1], duW[2], -duP[0], -duP[1], -duP[2], duP[0], duP[1], duP[2]};
        row.vv = {dvW[0], dvW[1], dvW[2], -dvP[0], -dvP[1], -dvP[2], dvP[0], dvP[1], dvP[2]};
    }
    return row;
}

// 增量 u/v（位姿更新后直接投影，Phi2/残差共用）
std::pair<double, double> projectObs(int ci, int j, const std::vector<Eigen::Vector3d>& wc,
                                     const std::vector<Eigen::Vector3d>& Xc,
                                     const Eigen::MatrixXd& Pt) {
    Eigen::Matrix3d R = pg::rodrigues(wc[ci]);
    Eigen::Vector3d q = R * (Pt.row(j).transpose() - Xc[ci]);
    return {kW2 - kF0 * q[0] / q[2], kH2 + kF0 * q[1] / q[2]};
}

// ===========================================================================
// 步骤 3：定向（内核链 Calibration 多片建网 + 认证逐片加入扩展）
// ===========================================================================
struct NetPose {
    Eigen::Vector3d X0 = Eigen::Vector3d::Zero();
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
};
struct IncrementalNet {
    std::vector<std::string> order;              // 定向次序（插入序）
    std::map<std::string, NetPose> oriented;
    std::vector<int> pointOrder;                 // 物点插入序（后方交会 pts3D 顺序对拍用）
    std::map<int, Eigen::Vector3d> objectPoints;
};

// mini-BBA 求解核（recon_v2.mini_bba 的 LM 环节对齐；λ 越顶静默放弃）
// obsList=(cam_idx, pid_col, u, v)；wc/Xc/Pt 就地更新；返回是否至少接受一步
bool miniBbaCore(const std::vector<std::tuple<int, int, double, double>>& obsList,
                 std::vector<Eigen::Vector3d>& wc, std::vector<Eigen::Vector3d>& Xc,
                 Eigen::MatrixXd& Pt, int maxIter) {
    int nCams = (int)wc.size();
    int npid = (int)Pt.rows();
    int basePt = 6 * (nCams - 1);
    int nunk = basePt + 3 * npid;
    bool anyAccepted = false;
    double lam = pg::LAM0;
    for (int iter = 0; iter < maxIter; ++iter) {
        std::vector<BbaRow> rows;
        rows.reserve(obsList.size());
        for (auto& [ci, j, u, v] : obsList)
            rows.push_back(buildImgRow(ci, j, u, v, wc, Xc, Pt, basePt));
        double phi = 0.0;
        for (auto& r : rows) phi += r.ru * r.ru + r.rv * r.rv;

        std::vector<double> delta;
        while (true) {
            // miniBBA 用 PhotogramSolver（保留认证数值轨迹——Eigen 求解器的
            // 微小数值差会改变增量定向路径，导致多起点选出质量差的网）；
            // runBBA/constrainedBBA 用 Eigen 稀疏（速度关键处）
            pg::PhotogramSolver s(nunk);
            for (auto& r : rows) {
                s.setRow(r.cols, r.vu, r.ru, 1.0);
                s.setRow(r.cols, r.vv, r.rv, 1.0);
            }
            if (s.solveLevenbergMarquardt(lam)) {
                delta = s.getX();
                break;
            }
            lam *= pg::LAM_UP;
            if (lam > pg::LAM_MAX) return anyAccepted;   // 数值停滞：本轮放弃（认证同款）
        }
        std::vector<Eigen::Vector3d> wc2 = wc, Xc2 = Xc;
        Eigen::MatrixXd Pt2 = Pt;
        for (int ci = 1; ci < nCams; ++ci) {
            int b = (ci - 1) * 6;
            for (int k = 0; k < 3; ++k) {
                wc2[ci][k] = wc[ci][k] + delta[b + k];
                Xc2[ci][k] = Xc[ci][k] + delta[b + 3 + k];
            }
        }
        for (int i = 0; i < npid; ++i)
            for (int k = 0; k < 3; ++k) Pt2(i, k) = Pt(i, k) + delta[basePt + 3 * i + k];
        double phi2 = 0.0;
        for (auto& [ci, j, u, v] : obsList) {
            auto [pu, pv] = projectObs(ci, j, wc2, Xc2, Pt2);
            phi2 += (u - pu) * (u - pu) + (v - pv) * (v - pv);
        }
        if (debugLog())
            dlog("      miniBba cams=" + std::to_string(nCams) + " pts=" + std::to_string(npid) +
                 " it" + std::to_string(iter) + " phi=" + fmt(phi, 4) + " phi2=" + fmt(phi2, 4) +
                 " lam=" + fmt(lam, 9) + (phi2 <= phi ? " 接受" : " 拒绝"));
        if (phi2 <= phi) {
            // 早停：phi 相对改善 < 收敛门（已到位，不浪费迭代）
            if (phi > 0 && (phi - phi2) / phi < kMiniBbaConverge) {
                wc = wc2;
                Xc = Xc2;
                Pt = Pt2;
                anyAccepted = true;
                break;
            }
            wc = wc2;
            Xc = Xc2;
            Pt = Pt2;
            anyAccepted = true;
            lam = std::max(lam * pg::LAM_DOWN, pg::LAM_MIN);
        } else {
            lam = std::min(lam * pg::LAM_UP, pg::LAM_MAX);
        }
    }
    return anyAccepted;
}

// mini-BBA（IncrementalNet 包装：观测装配＋写回）
void miniBba(const std::vector<ObsImage>& imgs, IncrementalNet& net, int maxIter) {
    std::vector<std::tuple<int, int, double, double>> obsList;  // (cam_idx, pid_col, u, v)
    std::vector<std::string> names = net.order;
    std::sort(names.begin(), names.end());                      // 认证 sorted(oriented.keys())
    std::map<std::string, int> camIdx;
    for (size_t i = 0; i < names.size(); ++i) camIdx[names[i]] = (int)i;
    std::map<std::string, const std::vector<UObs>*> obsByName;
    for (auto& im : imgs) obsByName[im.name] = &im.obs;
    // 认证语义（recon_v2.mini_bba）: pids=被观测点升序排序定列，obsList 一次性
    // 用最终列号装配（原实现"先到达序编号→排序→旧索引重映射"=观测接错点，
    // mini-BBA 从根上损坏网络——已修，对拍实证 phi 同态一致）。
    std::set<int> seenPids;
    for (auto& n : net.order) {
        auto* obs = obsByName[n];
        if (!obs) continue;
        for (auto& o : *obs)
            if (net.objectPoints.count(o.pid)) seenPids.insert(o.pid);
    }
    std::vector<int> pids(seenPids.begin(), seenPids.end());   // 升序
    std::map<int, int> pidCol;
    for (size_t i = 0; i < pids.size(); ++i) pidCol[pids[i]] = (int)i;
    for (auto& n : net.order) {
        auto* obs = obsByName[n];
        if (!obs) continue;
        for (auto& o : *obs)
            if (pidCol.count(o.pid))
                obsList.emplace_back(camIdx[n], pidCol[o.pid], o.u, o.v);
    }
    if ((int)obsList.size() < 10) return;

    std::vector<Eigen::Vector3d> wc(names.size()), Xc(names.size());
    for (size_t i = 0; i < names.size(); ++i) {
        wc[i] = pg::rotvecFromMatrix(net.oriented[names[i]].R);
        Xc[i] = net.oriented[names[i]].X0;
    }
    Eigen::MatrixXd Pt = Eigen::MatrixXd::Zero(pids.size(), 3);
    for (size_t i = 0; i < pids.size(); ++i) Pt.row(i) = net.objectPoints[pids[i]].transpose();

    if (!miniBbaCore(obsList, wc, Xc, Pt, maxIter)) return;

    for (size_t i = 0; i < names.size(); ++i)
        net.oriented[names[i]] = NetPose{Xc[i], pg::rodrigues(wc[i])};
    for (size_t i = 0; i < pids.size(); ++i) net.objectPoints[pids[i]] = Pt.row(i).transpose();
}

bool incrementalOrient(const std::vector<ObsImage>& imgs, IncrementalNet& net,
                        bool plateauRetry = true, int startSkip = 0) {
    auto io = std::make_shared<IdentityIO>();
    pg::CoordinateTransformation ct(kCamW, kCamH);
    auto cam = std::make_shared<pg::OriCamera>(kCamW, kCamH, io, kF0, ct);
    auto baseCam = std::make_shared<pg::IsCamera>(kCamW, kCamH, kF0);

    int n = (int)imgs.size();
    std::vector<std::set<int>> pidSets(n);
    std::map<std::string, const std::vector<UObs>*> obsByName;
    for (int i = 0; i < n; ++i) {
        obsByName[imgs[i].name] = &imgs[i].obs;
        for (auto& o : imgs[i].obs) pidSets[i].insert(o.pid);
    }

    // 单点交会核（≥2 视片，最多 kIntersectMaxViewers 张）＋各视片回投最差残差
    // （px）。viewers＝(片名, 位姿) 且各片已含该点观测。返回 {P, worst}；P 为空
    // 表示无冗余解。数学＝认证 computeLinear 路径。
    auto intersectFromViewers =
        [&](int pid,
            const std::vector<std::tuple<std::string, const NetPose*, const UObs*>>& viewers)
        -> std::pair<std::optional<Eigen::Vector3d>, double> {
        if (viewers.size() < 2) return {{}, 0.0};
        std::vector<pg::IntersectionObservation> inter;
        inter.reserve(viewers.size());
        for (auto& [vname, vpose, vobs] : viewers) {
            (void)vname;
            pg::IntersectionObservation io_;
            io_.u = vobs->u;
            io_.v = vobs->v;
            io_.O = vpose->X0;
            io_.rot3 = vpose->R;
            io_.camera = baseCam->bind(io_.O, io_.rot3);
            inter.push_back(io_);
        }
        auto P = pg::computeLinear(inter);
        if (!P) return {{}, std::numeric_limits<double>::infinity()};
        double worst = 0.0;
        for (size_t k = 0; k < inter.size(); ++k) {
            auto pr = inter[k].camera->computeImagePoint(*P);
            if (!pr) return {{}, std::numeric_limits<double>::infinity()};
            worst = std::max(worst, std::hypot(inter[k].u - pr->first, inter[k].v - pr->second));
        }
        return {P, worst};
    };

    // 收集某点在某网已定向片中的视片（m.order 序，截断至 kIntersectMaxViewers）
    auto collectViewers = [&](IncrementalNet& m, int pid) {
        std::vector<std::tuple<std::string, const NetPose*, const UObs*>> viewers;
        for (auto& oname : m.order) {
            for (auto& o2 : *obsByName[oname]) {
                if (o2.pid == pid) {
                    viewers.emplace_back(oname, &m.oriented[oname], &o2);
                    break;
                }
            }
            if ((int)viewers.size() >= kIntersectMaxViewers) break;
        }
        return viewers;
    };

    auto intersectOne = [&](IncrementalNet& m, int pid, std::vector<std::string>& viewersOut)
        -> std::pair<std::optional<Eigen::Vector3d>, double> {
        auto viewers = collectViewers(m, pid);
        for (auto& v : viewers) viewersOut.push_back(std::get<0>(v));
        return intersectFromViewers(pid, viewers);
    };

    // 交会定种（认证逐片加入路径同款：新点需 ≥2 张已定向片可见，最多取 3 张）。
    // 仅拒粗差级种子（回投自身观测最差残差 >30px）：认证语义里此类种子会被
    // mini-BBA 炸到无穷远成为惰性粗差（其 LM 步长被大残差锁死、位姿受保护），
    // 本驱动 mini-BBA 会把它们拟合进位姿（实测扭曲网络）；中等残差（~11px，
    // 6 点近共面网的固有水平）照收，由全局 BBA 降权消化。
    auto intersectNewPoints = [&](IncrementalNet& m, const std::vector<UObs>& triggerObs) {
        for (auto& o : triggerObs) {
            if (m.objectPoints.count(o.pid)) continue;
            std::vector<std::string> viewers;
            auto [P, worst] = intersectOne(m, o.pid, viewers);
            if (!P) continue;
            if (debugLog())
                dlog("      交会 pid=" + std::to_string(o.pid) + " viewers=" +
                     std::to_string(viewers.size()) + " |P|=" + fmt(P->norm(), 4) +
                     " 最差重投影=" + fmt(worst, 3) + "px");
            // 认证语义：不加拒收门，P 非 None 即入（粗差由 mini-BBA/全局 BBA 消化）
            if (!m.objectPoints.count(o.pid)) m.pointOrder.push_back(o.pid);
            m.objectPoints[o.pid] = *P;
        }
    };

    // 1) 初始对：按公共编码数降序（并列按 i、j 降序＝认证 tuple 逆序）取前 10 试对
    std::vector<std::tuple<int, int, int>> pairScores;  // (cnt, i, j)
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j) {
            int cnt = 0;
            for (int pid : pidSets[i])
                if (pidSets[j].count(pid)) ++cnt;
            if (cnt >= kPairMinCommon) pairScores.emplace_back(cnt, i, j);
        }
    std::sort(pairScores.begin(), pairScores.end(), std::greater<>());

    int i0 = -1, i1 = -1;
    pg::RelOriRobustResult rr;
    bool havePair = false;
    int pairOkCount = 0;   // 多起点: 已跳过的可行初始对计数
    for (size_t k = 0; k < pairScores.size() && k < (size_t)kPairCandidates; ++k) {
        auto [cnt, i, j] = pairScores[k];
        std::vector<std::tuple<int, double, double>> L1, L2;
        for (auto& o : *obsByName[imgs[i].name])
            if (pidSets[j].count(o.pid)) L1.emplace_back(o.pid, o.u, o.v);
        for (auto& o : *obsByName[imgs[j].name])
            if (pidSets[i].count(o.pid)) L2.emplace_back(o.pid, o.u, o.v);
        rr = pg::relativeOrientationRobust(*cam, *cam, L1, L2, kRelOriMaxRms);
        if (debugLog() && !L1.empty() && !L2.empty()) {
            std::fprintf(stderr, "  [对拍] %s+%s L1[0]=(%d,%.6f,%.6f) L1[1]=(%d,%.6f,%.6f) "
                                 "L2[0]=(%d,%.6f,%.6f) L2[1]=(%d,%.6f,%.6f) n=%d/%d\n",
                         imgs[i].name.c_str(), imgs[j].name.c_str(),
                         std::get<0>(L1[0]), std::get<1>(L1[0]), std::get<2>(L1[0]),
                         std::get<0>(L1[1]), std::get<1>(L1[1]), std::get<2>(L1[1]),
                         std::get<0>(L2[0]), std::get<1>(L2[0]), std::get<2>(L2[0]),
                         std::get<0>(L2[1]), std::get<1>(L2[1]), std::get<2>(L2[1]),
                         (int)L1.size(), (int)L2.size());
        }
        if (0.0 <= rr.ret && rr.ret < kRelOriMaxRms) {
            if (pairOkCount < startSkip) {
                ++pairOkCount;
                dlog("  试对 " + imgs[i].name + "+" + imgs[j].name +
                     " (公共" + std::to_string(cnt) + ")... OK rms=" + fmt(rr.ret, 3) +
                     " [跳过: 起起点" + std::to_string(startSkip) + "]");
                continue;
            }
            dlog("  试对 " + imgs[i].name + "+" + imgs[j].name + " (公共" + std::to_string(cnt) +
                 ")... OK rms=" + fmt(rr.ret, 3));
            i0 = i;
            i1 = j;
            havePair = true;
            break;
        }
        dlog("  试对 " + imgs[i].name + "+" + imgs[j].name + " (公共" + std::to_string(cnt) +
             ")... 失败 ret=" + fmt(rr.ret, 2));
    }
    if (!havePair) {
        dlog("所有候选对都失败");
        return false;
    }
    dlog("起始对: " + imgs[i0].name + "+" + imgs[i1].name);

    net.order = {imgs[i0].name, imgs[i1].name};
    net.oriented[imgs[i0].name] = NetPose{rr.pose1.X0, rr.pose1.R};
    net.oriented[imgs[i1].name] = NetPose{rr.pose2.X0, rr.pose2.R};
    for (auto& [pid, P] : rr.model_points) {   // 认证语义：仅相对定向模型点
        if (!net.objectPoints.count(pid)) net.pointOrder.push_back(pid);
        net.objectPoints[pid] = P;
    }

    // 单片重交会（认证语义：resectionRobust 一次调用，ok 且 rms<20 即入网）
    auto resectImage = [&](int imgIdx, const std::vector<std::pair<int, Eigen::Vector3d>>& field3D,
                           int* commonOut = nullptr)
        -> std::pair<bool, pg::ResectionRobustResult> {
        std::map<int, Eigen::Vector3d> fieldMap;
        for (auto& [pid, P] : field3D) fieldMap[pid] = P;
        std::vector<std::tuple<int, double, double>> obs2D;
        for (auto& o : imgs[imgIdx].obs)
            if (fieldMap.count(o.pid)) obs2D.emplace_back(o.pid, o.u, o.v);
        if (commonOut) *commonOut = (int)obs2D.size();
        if ((int)obs2D.size() < kResectionMinCommon) return {false, {}};
        auto rr2 = pg::resectionRobust(*cam, obs2D, field3D, kResectionMaxRms);
        return {rr2.ok && rr2.rms < kResectionMaxRms, rr2};
    };

    auto netField = [&]() {
        std::vector<std::pair<int, Eigen::Vector3d>> v;
        for (int pid : net.pointOrder) v.emplace_back(pid, net.objectPoints[pid]);
        return v;
    };

    // 2a)＋2b) 认证逐片加入环（recon_v2.incremental_orient 同款）：max-common 优先 +
    //     resectionRobust(rms<20) + 交会定种 + 每 5 片 mini-BBA。
    // 轨迹口径说明：内核 RANSAC 采样序（Rng.h，固定种子 PCG64）与认证 numpy 流
    // 不同源（对拍实测同输入重交会解可差出量级），逐片轨迹与认证不可复现也不必
    // 复现；端点精度由 G3/G4'/G5' 数字门直接证明。
    // 唯一改动＝首批加入的多样性优先：初始对模型＝相对定向 RANSAC 的 6 点子集
    // 解＋起始对交会加密，近共面场两视解带 bas-relief 深度畸变连续族，近邻站位
    // 可在畸变族上以低 rms 入网把网络锁进病态（本内核采样序实测 000002/000004/
    // 000005 以 5~6px 入网→全网停摆；认证的 6 点子集恰好使近邻站位重交会全败
    // ——RANSAC 流运气，不可复现）；认证 numpy 流靠 000099 远片以 19.08px 入网
    // 后经宽基线交会定深自愈。采样序不可复现，改显式几何裁定：前
    // 认证逐片加入环（recon_v2.incremental_orient 同款）：max-common 优先 +
    // resectionRobust(rms<20) + 交会定种(不加门) + 每 5 片 mini-BBA。
    std::set<std::string> inNet(net.order.begin(), net.order.end());
    std::vector<int> remaining;
    for (int i = 0; i < n; ++i)
        if (!inNet.count(imgs[i].name)) remaining.push_back(i);

    // 平台期稳健化（偏差登记 #8 用户裁定 261123）：认证语义为"失败即永久移除"
    // （recon_v2），其 115/181 结果依赖 numpy 数值轨迹运气；本内核（Eigen 路径）
    // 在 90 片后平台期多烧 19 片候选致网形偏软（G4' 未闭）。改为"本轮失败标记
    // 跳过、每轮若有加入则下轮重试"——mini-BBA 改善场后先前失败片再入网。
    // 终止＝一整轮零加入。确定性（无新随机源），终点由 G3/G4'/G5' 门裁决。
    {
        std::set<int> failedThisSweep;
        while (!remaining.empty()) {
            int bestIdx = -1, bestCommon = 0;
            for (size_t k = 0; k < remaining.size(); ++k) {
                if (failedThisSweep.count(remaining[k])) continue;
                int common = 0;
                for (auto& o : imgs[remaining[k]].obs)
                    if (net.objectPoints.count(o.pid)) ++common;
                if (common > bestCommon) {
                    bestCommon = common;
                    bestIdx = (int)k;
                }
            }
            if (bestIdx < 0 || bestCommon < kResectionMinCommon) {
                // 本轮候选全部失败（场已无改善）或公共不足 → 终止
                break;
            }
            int next = remaining[bestIdx];

            std::vector<std::pair<int, Eigen::Vector3d>> pts3D = netField();  // 插入序（认证 dict 序）
            auto [joined, rr2] = resectImage(next, pts3D);
            if (debugLog())
                dlog("    resection " + imgs[next].name + " 公共" + std::to_string(bestCommon) +
                     " → ok=" + std::to_string(rr2.ok ? 1 : 0) + " rms=" + fmt(rr2.rms, 3) +
                     (joined ? " 加入" : ""));
            if (joined) {
                remaining.erase(std::find(remaining.begin(), remaining.end(), next));
                net.oriented[imgs[next].name] = NetPose{rr2.pos, rr2.R_c};
                net.order.push_back(imgs[next].name);
                intersectNewPoints(net, imgs[next].obs);
                if (((int)net.oriented.size() >= kMiniBbaMinCams &&
                     (int)net.oriented.size() % kMiniBbaEvery == 0)) {
                    miniBba(imgs, net, kMiniBbaMaxIter);
                    if ((int)net.oriented.size() % 10 == 0)
                        dlog("  已定向 " + std::to_string(net.oriented.size()) + "/" +
                             std::to_string(n) + " (点 " +
                             std::to_string(net.objectPoints.size()) + ")");
                    if (plateauRetry) failedThisSweep.clear();   // 场已改善：重试（偏差#8）
                }
            } else {
                if (plateauRetry) {
                    failedThisSweep.insert(next);   // 延后重试（偏差#8）
                } else {
                    remaining.erase(std::find(remaining.begin(), remaining.end(), next));
                    // 认证语义：失败即弃（稠密管线用——边缘位姿毒化轨迹重投影）
                }
            }
        }
        // 终局 mini-BBA（认证 || remaining.empty() 同款收尾）
        if ((int)net.oriented.size() >= kMiniBbaMinCams)
            miniBba(imgs, net, kMiniBbaMaxIter);
    }
    dlog("定向完成: " + std::to_string(net.oriented.size()) + "/" + std::to_string(n) +
         " 影像, " + std::to_string(net.objectPoints.size()) + " 物点");
    if (debugLog() && std::getenv("JMW_PHOTOGRAM_DUMP") != nullptr) {
        std::ofstream out(std::getenv("JMW_PHOTOGRAM_DUMP"));
        out << std::setprecision(17);
        out << "cams " << net.order.size() << "\n";
        for (auto& name : net.order) {
            auto& p = net.oriented[name];
            out << name << " " << p.X0[0] << " " << p.X0[1] << " " << p.X0[2];
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) out << " " << p.R(r, c);
            out << "\n";
        }
        out << "pts " << net.pointOrder.size() << "\n";
        for (int pid : net.pointOrder) {
            auto& P = net.objectPoints[pid];
            out << pid << " " << P[0] << " " << P[1] << " " << P[2] << "\n";
        }
    }
    return !net.oriented.empty();
}

// ===========================================================================
// 步骤 4：全局 BBA + 粗差降权（recon_main.final_bba / optimize_v3.stage_a 对齐）
// ===========================================================================
struct BbaState {
    std::vector<std::string> names;         // 升序
    int nCams = 0, npid = 0, basePt = 0, nunk = 0, nobs = 0;
    std::vector<std::tuple<int, int, double, double>> obsArr;  // (ci, j, u, v)
    std::vector<int> pids;                  // 升序
    std::map<int, int> pidCol;
    std::vector<Eigen::Vector3d> wc, Xc;
    Eigen::MatrixXd Pt;                     // npid×3
    std::vector<double> weights, res;
    double effRms = 0.0;
};

// 一次 LM 平差（weights 固定）；返回逐观测残差范数
std::vector<double> runBba(const BbaState& st, std::vector<Eigen::Vector3d>& wc,
                           std::vector<Eigen::Vector3d>& Xc, Eigen::MatrixXd& Pt,
                           const std::vector<double>& weights, int maxIter) {
    std::vector<double> res(st.nobs, 0.0);
    double lam = pg::LAM0;
    for (int iter = 0; iter < maxIter; ++iter) {
        std::vector<BbaRow> rows;
        rows.reserve(st.obsArr.size());
        for (size_t oi = 0; oi < st.obsArr.size(); ++oi) {
            auto& [ci, j, u, v] = st.obsArr[oi];
            BbaRow r = buildImgRow(ci, j, u, v, wc, Xc, Pt, st.basePt);
            r.w = weights[oi];
            rows.push_back(std::move(r));
        }
        double phi = 0.0;
        for (auto& r : rows) phi += r.w * (r.ru * r.ru + r.rv * r.rv);

        std::vector<double> delta;
        bool lamOver = false;
        while (true) {
            // Eigen 稀疏求解（与约束段同款——全链统一）
            {
                std::vector<Eigen::Triplet<double>> triplets;
                const int nRows = (int)rows.size() * 2;
                Eigen::VectorXd rhs(nRows);
                int rr = 0;
                for (auto& r : rows) {
                    double wu = std::sqrt(std::max(r.w, kSolverWFloor));
                    for (size_t k = 0; k < r.cols.size(); ++k) {
                        triplets.emplace_back(rr, r.cols[k], r.vu[k] * wu);
                        triplets.emplace_back(rr + 1, r.cols[k], r.vv[k] * wu);
                    }
                    rhs(rr) = r.ru * wu;
                    rhs(rr + 1) = r.rv * wu;
                    rr += 2;
                }
                Eigen::SparseMatrix<double> A(nRows, st.nunk);
                A.setFromTriplets(triplets.begin(), triplets.end());
                Eigen::SparseMatrix<double> N = (A.transpose() * A).pruned(1e-14);
                Eigen::VectorXd c = A.transpose() * rhs;
                // 孤儿变量冻结（结构级）：对角缺失或近零的未知量显式置单位刚度、
                // 梯度清零 → dx=0。死点（全剔观测、或 |X| 曾被抛到 1e30 后 J≈0）
                // 的对角经 pruned() 后结构缺失——迭代器式冻结看不见它们，LU 在
                // 空方向给出 1e13~1e31 量级 dx → phi2 爆炸 → LM 全拒步（对拍实证
                // 261129：同网 Python 收敛 0.10px 而 C++ 卡 3.5；约束阶梯同坑）
                {
                    double diagMax = 0.0;
                    for (int i = 0; i < st.nunk; ++i)
                        diagMax = std::max(diagMax, N.coeff(i, i));
                    const double singFloor = std::max(diagMax * 1e-12, 1e-12);
                    for (int i = 0; i < st.nunk; ++i)
                        if (N.coeff(i, i) < singFloor) {
                            N.coeffRef(i, i) = 1.0;
                            c(i) = 0.0;
                        }
                }
                for (int k = 0; k < N.outerSize(); ++k)
                    for (Eigen::SparseMatrix<double>::InnerIterator it(N, k); it; ++it)
                        if (it.row() == it.col())
                            it.valueRef() *= (1.0 + lam);
                Eigen::SparseLU<Eigen::SparseMatrix<double>> lu;
                lu.compute(N);
                if (lu.info() == Eigen::Success) {
                    Eigen::VectorXd dxv = lu.solve(c);
                    if (dxv.allFinite()) {
                        if (debugLog() && iter == 0) {
                            Eigen::VectorXd linRes = N * dxv - c;
                            dlog("    [solve] nunk=" + std::to_string(st.nunk) +
                                 " |c|=" + fmt(c.norm(), 4) + " |dx|=" +
                                 fmt(dxv.norm(), 6) + " linRes=" +
                                 fmt(linRes.norm() / std::max(c.norm(), 1e-30), 8));
                        }
                        delta.resize(st.nunk);
                        for (int i = 0; i < st.nunk; ++i) delta[i] = dxv(i);
                        break;
                    }
                }
            }
            lam *= pg::LAM_UP;
            if (lam > pg::LAM_MAX) {
                lamOver = true;
                break;
            }
        }
        if (lamOver) break;

        std::vector<Eigen::Vector3d> wc2 = wc, Xc2 = Xc;
        Eigen::MatrixXd Pt2 = Pt;
        for (int ci = 1; ci < st.nCams; ++ci) {
            int b = (ci - 1) * 6;
            for (int k = 0; k < 3; ++k) {
                wc2[ci][k] = wc[ci][k] + delta[b + k];
                Xc2[ci][k] = Xc[ci][k] + delta[b + 3 + k];
            }
        }
        for (int i = 0; i < st.npid; ++i)
            for (int k = 0; k < 3; ++k) Pt2(i, k) = Pt(i, k) + delta[st.basePt + 3 * i + k];
        double phi2 = 0.0;
        for (size_t oi = 0; oi < st.obsArr.size(); ++oi) {
            auto& [ci, j, u, v] = st.obsArr[oi];
            auto [pu, pv] = projectObs(ci, j, wc2, Xc2, Pt2);
            phi2 += weights[oi] * ((u - pu) * (u - pu) + (v - pv) * (v - pv));
        }
        if (std::getenv("JMW_LM_TRACE") && iter < 15)
            dlog("    [lm] it" + std::to_string(iter) + " phi=" + fmt(phi, 4) +
                 " phi2=" + fmt(phi2, 4) + " lam=" + fmt(lam, 10) +
                 (phi2 <= phi ? " ACC" : " REJ"));
        if (phi2 <= phi) {
            wc = wc2;
            Xc = Xc2;
            Pt = Pt2;
            lam = std::max(lam * pg::LAM_DOWN, pg::LAM_MIN);
        } else {
            lam = std::min(lam * pg::LAM_UP, pg::LAM_MAX);
        }
    }
    for (size_t oi = 0; oi < st.obsArr.size(); ++oi) {
        auto& [ci, j, u, v] = st.obsArr[oi];
        auto [pu, pv] = projectObs(ci, j, wc, Xc, Pt);
        double du = u - pu, dv = v - pv;
        res[oi] = std::sqrt(du * du + dv * dv);
    }
    return res;
}

double effRmsOf(const std::vector<double>& res, const std::vector<double>& weights) {
    double s = 0.0;
    int n = 0;
    for (size_t i = 0; i < res.size(); ++i) {
        if (weights[i] > kEffWeightGate) {
            s += res[i] * res[i];
            ++n;
        }
    }
    return n > 0 ? std::sqrt(s / n) : std::numeric_limits<double>::infinity();
}

bool stageA(const std::vector<ObsImage>& imgs, const IncrementalNet& net, int rejectRounds,
            BbaState& st) {
    // 观测表（定向次序遍历→按名索引；点集=有观测的已定点）
    std::map<std::string, const std::vector<UObs>*> obsByName;
    for (auto& im : imgs) obsByName[im.name] = &im.obs;
    std::vector<std::tuple<std::string, int, double, double>> obsList;
    for (auto& n : net.order) {
        auto* obs = obsByName[n];
        if (!obs) continue;
        for (auto& o : *obs)
            if (net.objectPoints.count(o.pid)) obsList.emplace_back(n, o.pid, o.u, o.v);
    }
    if (obsList.empty()) return false;

    st.names.assign(net.order.begin(), net.order.end());
    std::sort(st.names.begin(), st.names.end());
    std::map<std::string, int> camIdx;
    for (size_t i = 0; i < st.names.size(); ++i) camIdx[st.names[i]] = (int)i;
    std::set<int> pidSet;
    for (auto& [n, pid, u, v] : obsList) pidSet.insert(pid);
    st.pids.assign(pidSet.begin(), pidSet.end());
    for (size_t i = 0; i < st.pids.size(); ++i) st.pidCol[st.pids[i]] = (int)i;
    st.obsArr.reserve(obsList.size());
    for (auto& [n, pid, u, v] : obsList)
        st.obsArr.emplace_back(camIdx[n], st.pidCol[pid], u, v);
    st.nCams = (int)st.names.size();
    st.npid = (int)st.pids.size();
    st.nobs = (int)st.obsArr.size();
    st.basePt = 6 * (st.nCams - 1);
    st.nunk = st.basePt + 3 * st.npid;

    st.wc.resize(st.nCams);
    st.Xc.resize(st.nCams);
    for (int i = 0; i < st.nCams; ++i) {
        auto& pose = net.oriented.at(st.names[i]);
        st.wc[i] = pg::rotvecFromMatrix(pose.R);
        st.Xc[i] = pose.X0;
    }
    st.Pt = Eigen::MatrixXd::Zero(st.npid, 3);
    for (int i = 0; i < st.npid; ++i) st.Pt.row(i) = net.objectPoints.at(st.pids[i]).transpose();
    st.weights.assign(st.nobs, 1.0);

    st.res = runBba(st, st.wc, st.Xc, st.Pt, st.weights, kBbaMaxIter);
    st.effRms = effRmsOf(st.res, st.weights);
    dlog("  BBA... rms2d = " + fmt(st.effRms, 4) + "px");

    // 粗差降权（thr = max(3×median, 2.0px)，权重 1e-10）
    for (int rnd = 0; rnd < rejectRounds; ++rnd) {
        std::vector<double> eff;
        for (size_t i = 0; i < st.res.size(); ++i)
            if (st.weights[i] > kEffWeightGate) eff.push_back(st.res[i]);
        if (eff.empty()) break;
        double med = pg::median(eff);
        double thr = std::max(kRejectFactor * med, kRejectFloor);
        int nOut = 0;
        for (size_t i = 0; i < st.res.size(); ++i) {
            if (st.res[i] > thr && st.weights[i] > kEffWeightGate) {
                st.weights[i] = kRejectWeight;
                ++nOut;
            }
        }
        if (nOut == 0) break;
        st.res = runBba(st, st.wc, st.Xc, st.Pt, st.weights, kBbaRejectIter);
        st.effRms = effRmsOf(st.res, st.weights);
        dlog("  降权轮" + std::to_string(rnd + 1) + ": " + std::to_string(nOut) +
             "条, 有效rms=" + fmt(st.effRms, 4) + "px");
    }
    return true;
}

// ===========================================================================
// 步骤 6：标尺约束 BBA（optimize_v3.constrained_bba 对齐；scipy splu →
// PhotogramSolver 同式法方程直接解，阻尼同为 (1+λ)·diag(N)）
// ===========================================================================
struct ConstrainedResult {
    std::vector<Eigen::Vector3d> wc, Xc;
    Eigen::MatrixXd Pt;
    double effRms = 0.0;
};

double totalPhi(const BbaState& st, const std::vector<Eigen::Vector3d>& wc,
                const std::vector<Eigen::Vector3d>& Xc, const Eigen::MatrixXd& Pt,
                const std::vector<std::tuple<int, int, double>>& constraints, double wD) {
    double phi = 0.0;
    for (size_t oi = 0; oi < st.obsArr.size(); ++oi) {
        auto& [ci, j, u, v] = st.obsArr[oi];
        auto [pu, pv] = projectObs(ci, j, wc, Xc, Pt);
        phi += st.weights[oi] * ((u - pu) * (u - pu) + (v - pv) * (v - pv));
    }
    for (auto& [a, b, dtrue] : constraints) {
        int ja = st.pidCol.at(a), jb = st.pidCol.at(b);
        double d = (Pt.row(ja) - Pt.row(jb)).norm();
        double r = dtrue - d;
        phi += wD * r * r;
    }
    return phi;
}

ConstrainedResult constrainedBba(const BbaState& st, const std::vector<Eigen::Vector3d>& wc0,
                                 const std::vector<Eigen::Vector3d>& Xc0,
                                 const Eigen::MatrixXd& Pt0,
                                 const std::vector<std::tuple<int, int, double>>& constraints,
                                 double sigmaD, int maxIt) {
    double wD = 1.0 / (sigmaD * sigmaD);
    auto wc = wc0;
    auto Xc = Xc0;
    Eigen::MatrixXd Pt = Pt0;
    double lam = kLamConstrained0;
    int nAcc = 0, nRej = 0, nFail = 0;
    for (int it = 0; it < maxIt; ++it) {
        double phi = totalPhi(st, wc, Xc, Pt, constraints, wD);
        if (!std::isfinite(phi)) phi = 1e300;   // inf 门防护（点穿越相机面）：
        // 视为最坏强制拒绝，防止任意步长经 inf<=inf 比较被接受
        // 行集＝影像行 + 约束行（列严格升序：ja>jb 时整行换序）
        std::vector<std::vector<int>> rowCols;
        std::vector<std::vector<double>> rowVals;
        std::vector<double> rowRhs, rowW;
        rowCols.reserve(st.obsArr.size() * 2 + constraints.size());
        rowVals.reserve(st.obsArr.size() * 2 + constraints.size());
        for (size_t oi = 0; oi < st.obsArr.size(); ++oi) {
            auto& [ci, j, u, v] = st.obsArr[oi];
            BbaRow r = buildImgRow(ci, j, u, v, wc, Xc, Pt, st.basePt);
            r.w = st.weights[oi];
            rowCols.push_back(r.cols);
            rowVals.push_back(r.vu);
            rowRhs.push_back(r.ru);
            rowW.push_back(r.w);
            rowCols.push_back(std::move(r.cols));
            rowVals.push_back(std::move(r.vv));
            rowRhs.push_back(r.rv);
            rowW.push_back(r.w);
        }
        for (auto& [a, b, dtrue] : constraints) {
            int ja = st.pidCol.at(a), jb = st.pidCol.at(b);
            Eigen::Vector3d diff = Pt.row(ja).transpose() - Pt.row(jb).transpose();
            double dCalc = diff.norm();
            double resid = dtrue - dCalc;
            double ds = std::max(dCalc, 1e-12);
            Eigen::Vector3d jac = diff / ds;
            int ca = st.basePt + 3 * ja, cb = st.basePt + 3 * jb;
            if (ja < jb) {
                rowCols.push_back({ca, ca + 1, ca + 2, cb, cb + 1, cb + 2});
                rowVals.push_back({jac[0], jac[1], jac[2], -jac[0], -jac[1], -jac[2]});
            } else {
                rowCols.push_back({cb, cb + 1, cb + 2, ca, ca + 1, ca + 2});
                rowVals.push_back({-jac[0], -jac[1], -jac[2], jac[0], jac[1], jac[2]});
            }
            rowRhs.push_back(resid);
            rowW.push_back(wD);
        }

        std::vector<double> delta;
        bool solved = true;
        {
            // Eigen 稀疏求解（AMD 排序 SparseLU——替代 PhotogramSolver 自然序
            // Cholesky；~1600 未知数下自然序填充爆炸致每次求解秒级，Eigen
            // 排序后毫秒级——对拍验证数学等价：同一法方程 N·dx=c）
            std::vector<Eigen::Triplet<double>> triplets;
            const int nRows = (int)rowCols.size();
            Eigen::VectorXd rhs(nRows);
            for (int r = 0; r < nRows; ++r) {
                double sw = std::sqrt(std::max(rowW[r], 1e-12));
                for (size_t k = 0; k < rowCols[r].size(); ++k)
                    triplets.emplace_back(r, rowCols[r][k], rowVals[r][k] * sw);
                rhs(r) = rowRhs[r] * sw;
            }
            Eigen::SparseMatrix<double> A(nRows, st.nunk);
            A.setFromTriplets(triplets.begin(), triplets.end());
            Eigen::SparseMatrix<double> N = (A.transpose() * A).pruned(1e-14);
            Eigen::VectorXd c = A.transpose() * rhs;
            // 孤儿变量冻结（结构级，同 runBba）：对角缺失/近零 → 显式单位刚度＋
            // 梯度清零。死点 |X| 爆炸后 J≈0，零值项被 pruned() 删除成结构缺失，
            // 迭代器式冻结看不见——LU 给 1e31 量级 dx、阶梯全拒步的直接根因
            {
                double diagMax = 0.0;
                for (int i = 0; i < st.nunk; ++i)
                    diagMax = std::max(diagMax, N.coeff(i, i));
                const double singFloor = std::max(diagMax * 1e-12, 1e-12);
                for (int i = 0; i < st.nunk; ++i)
                    if (N.coeff(i, i) < singFloor) {
                        N.coeffRef(i, i) = 1.0;
                        c(i) = 0.0;
                    }
            }
            // LM 阻尼：N_ii × (1+λ)
            for (int k = 0; k < N.outerSize(); ++k)
                for (Eigen::SparseMatrix<double>::InnerIterator it(N, k); it; ++it)
                    if (it.row() == it.col())
                        it.valueRef() *= (1.0 + lam);
            Eigen::SparseLU<Eigen::SparseMatrix<double>> lu;
            lu.compute(N);
            if (lu.info() == Eigen::Success) {
                Eigen::VectorXd dxv = lu.solve(c);
                if (dxv.allFinite()) {
                    if (debugLog() && it == 0) {
                        Eigen::VectorXd linRes = N * dxv - c;
                        Eigen::Index mx = 0;
                        dxv.cwiseAbs().maxCoeff(&mx);
                        int nMissingDiag = 0;
                        std::string missIdx;
                        for (int i = 0; i < st.nunk; ++i)
                            if (N.coeff(i, i) == 0.0) {
                                ++nMissingDiag;
                                if (missIdx.size() < 80) missIdx += " " + std::to_string(i);
                            }
                        // 缺失点的 pid/观测计数（定位无行点来源）
                        std::string missInfo;
                        for (int i = 0; i < st.nunk && missInfo.size() < 120; ++i) {
                            if (N.coeff(i, i) != 0.0 || i < st.basePt) continue;
                            int pt = (i - st.basePt) / 3;
                            if (i != st.basePt + 3 * pt) continue;   // 只看每点首坐标
                            int pid = st.pids[pt], nobsPt = 0;
                            for (auto& [ci, j, u, v] : st.obsArr)
                                if (j == pt) ++nobsPt;
                            missInfo += " pid" + std::to_string(pid) + ":" +
                                        std::to_string(nobsPt) + "obs";
                        }
                        dlog("    [csolve] sigma=" + fmt(sigmaD, 4) +
                             " |c|=" + fmt(c.norm(), 4) + " |dx|=" +
                             fmt(dxv.norm(), 6) + " linRes=" +
                             fmt(linRes.norm() / std::max(c.norm(), 1e-30), 8) +
                             " maxComp[" + std::to_string(mx) + "]=" +
                             fmt(dxv(mx), 3) + " N[" + std::to_string(mx) + "," +
                             std::to_string(mx) + "]=" + fmt(N.coeff(mx, mx), 10) +
                             " missingDiag=" + std::to_string(nMissingDiag) +
                             " [" + missIdx + "]" + missInfo);
                    }
                    delta.resize(st.nunk);
                    for (int i = 0; i < st.nunk; ++i) delta[i] = dxv(i);
                } else {
                    solved = false;
                }
            } else {
                solved = false;
            }
        }
        if (!solved) {
            ++nFail;
            lam *= 10.0;
            if (lam > kLamConstrainedMax) break;
            continue;
        }

        auto wc2 = wc;
        auto Xc2 = Xc;
        Eigen::MatrixXd Pt2 = Pt;
        for (int ci = 1; ci < st.nCams; ++ci) {
            int b = (ci - 1) * 6;
            for (int k = 0; k < 3; ++k) {
                wc2[ci][k] = wc[ci][k] + delta[b + k];
                Xc2[ci][k] = Xc[ci][k] + delta[b + 3 + k];
            }
        }
        for (int i = 0; i < st.npid; ++i)
            for (int k = 0; k < 3; ++k) Pt2(i, k) = Pt(i, k) + delta[st.basePt + 3 * i + k];
        double phi2 = totalPhi(st, wc2, Xc2, Pt2, constraints, wD);
        if (std::getenv("JMW_LM_TRACE"))
            dlog("    [clm] it" + std::to_string(it) + " phi=" + fmt(phi, 4) +
                 " phi2=" + fmt(phi2, 4) + " lam=" + fmt(lam, 10) +
                 " |dx|=" + fmt(std::sqrt([&] {
                     double s = 0;
                     for (double d : delta) s += d * d;
                     return s;
                 }()), 4) +
                 (std::isfinite(phi2) && phi2 <= phi ? " ACC" : " REJ"));
        if (std::isfinite(phi2) && phi2 <= phi) {
            ++nAcc;
            wc = wc2;
            Xc = Xc2;
            Pt = Pt2;
            lam = std::max(lam * kLamConstrainedDown, kLamConstrainedMin);
        } else {
            ++nRej;
            lam = std::min(lam * 10.0, kLamConstrainedMax);
            if (lam >= kLamConstrainedMax) break;
        }
    }
    (void)nAcc; (void)nRej; (void)nFail;
    ConstrainedResult out;
    out.wc = wc;
    out.Xc = Xc;
    out.Pt = Pt;
    std::vector<double> res(st.nobs, 0.0);
    for (size_t oi = 0; oi < st.obsArr.size(); ++oi) {
        auto& [ci, j, u, v] = st.obsArr[oi];
        auto [pu, pv] = projectObs(ci, j, wc, Xc, Pt);
        res[oi] = std::hypot(u - pu, v - pv);   // 范数（与 runBba 约定一致——
        // effRmsOf 内部再平方；原实现此处存平方致指标四次矩膨胀假高）
    }
    out.effRms = effRmsOf(res, st.weights);
    if (debugLog()) {
        // 对拍探针: 入口/出口 phi 与 rms 一致性（定位约束段 rms 反常劣化）
        double phiIn = totalPhi(st, wc0, Xc0, Pt0, constraints, wD);
        double phiOut = totalPhi(st, wc, Xc, Pt, constraints, wD);
        std::vector<double> res0(st.nobs, 0.0);
        for (size_t oi = 0; oi < st.obsArr.size(); ++oi) {
            auto& [ci, j, u, v] = st.obsArr[oi];
            auto [pu, pv] = projectObs(ci, j, wc0, Xc0, Pt0);
            res0[oi] = std::hypot(u - pu, v - pv);
        }
        dlog("    [constrained] sigma=" + fmt(sigmaD, 4) +
             " 入口phi=" + fmt(phiIn, 2) + " 出口phi=" + fmt(phiOut, 2) +
             " 入口rms=" + fmt(effRmsOf(res0, st.weights), 4) +
             " 出口rms=" + fmt(out.effRms, 4) +
             " nEff=" + std::to_string((int)std::count_if(
                 st.weights.begin(), st.weights.end(),
                 [](double w) { return w > 0.5; })) +
             " nObs=" + std::to_string(st.nobs) +
             " LM(acc/rej/fail)=" + std::to_string(nAcc) + "/" +
             std::to_string(nRej) + "/" + std::to_string(nFail));
    }
    return out;
}

double distBetween(const BbaState& st, const Eigen::MatrixXd& Pt, int a, int b) {
    auto ia = st.pidCol.find(a), ib = st.pidCol.find(b);
    if (ia == st.pidCol.end() || ib == st.pidCol.end()) return -1.0;
    return (Pt.row(ia->second) - Pt.row(ib->second)).norm();
}

}  // namespace

// ===========================================================================
// 驱动入口
// ===========================================================================
PhotogramResult photogramReconstruct(const std::vector<ImageObservation>& coded,
                                     const std::vector<ScaleBarCfg>& scaleBars,
                                     const ReconstructParams& p) {
    PhotogramResult result;
    try {
        // 1+2 去畸变 + 窗口选片
        std::vector<ObsImage> imgs = buildObsImages(coded, p.windowN);
        if (imgs.size() < 2) return result;

        // 3 增量定向
        IncrementalNet net;
        if (!incrementalOrient(imgs, net)) return result;

        // 4 全局 BBA + 粗差降权
        BbaState st;
        if (!stageA(imgs, net, p.rejectRounds, st)) return result;

        // 5 定尺（双距离最小二乘 s=Σ(t·d)/Σ(d²)，点/摄站同乘）
        std::vector<std::tuple<int, int, double>> constraints;  // 端点均在网内的标尺
        for (auto& bar : scaleBars) {
            if (st.pidCol.count(bar.idA) && st.pidCol.count(bar.idB))
                constraints.emplace_back(bar.idA, bar.idB, bar.distMm);
        }
        if (!constraints.empty()) {
            double sNum = 0.0, sDen = 0.0;
            for (auto& [a, b, dtrue] : constraints) {
                double d = distBetween(st, st.Pt, a, b);
                sNum += dtrue * d;
                sDen += d * d;
                dlog("  [阶段A(无约束)] 点" + std::to_string(a) + "-点" + std::to_string(b) + ": " +
                     fmt(d, 6) + "mm (真值" + fmt(dtrue, 1) + ", 误差" + fmt(d - dtrue, 6) + "mm)");
            }
            double scale = sDen > 0.0 ? sNum / sDen : 1.0;
            st.Pt *= scale;
            for (auto& x : st.Xc) x *= scale;
            dlog("  定尺因子: " + fmt(scale, 6) + " | 阶段A rms2d=" + fmt(st.effRms, 4) + "px");

            // 6 约束阶梯（sigma 收紧至约束距离残差 ≤0.02mm 即停；全程取最优）
            std::vector<Eigen::Vector3d> curWc = st.wc, curXc = st.Xc;
            Eigen::MatrixXd curPt = st.Pt;
            bool haveBest = false;
            double bestErr = std::numeric_limits<double>::infinity();
            std::vector<Eigen::Vector3d> bestWc, bestXc;
            Eigen::MatrixXd bestPt;
            double bestRms = 0.0;
            for (double sd : p.sigmaLadder) {
                ConstrainedResult cr = constrainedBba(st, curWc, curXc, curPt, constraints, sd,
                                                       kConstrainedMaxIter);
                curWc = cr.wc;
                curXc = cr.Xc;
                curPt = cr.Pt;
                double maxErr = 0.0;
                for (auto& [a, b, dtrue] : constraints)
                    maxErr = std::max(maxErr, std::abs(distBetween(st, cr.Pt, a, b) - dtrue));
                dlog("    sigma=" + fmt(sd, 8) + " rms2d=" + fmt(cr.effRms, 4) +
                     "px max_err=" + fmt(maxErr, 6) + "mm" + (maxErr <= kTargetMm ? " PASS" : ""));
                if (maxErr < bestErr) {
                    bestErr = maxErr;
                    bestWc = cr.wc;
                    bestXc = cr.Xc;
                    bestPt = cr.Pt;
                    bestRms = cr.effRms;
                    haveBest = true;
                }
                if (maxErr <= kTargetMm) break;
            }
            if (haveBest) {
                st.wc = bestWc;
                st.Xc = bestXc;
                st.Pt = bestPt;
                st.effRms = bestRms;
            }
        }

        // 7 成果组装 + 分级
        result.poses.reserve(st.nCams);
        for (int i = 0; i < st.nCams; ++i) {
            Eigen::Matrix3d R = pg::rodrigues(st.wc[i]);
            CameraPose pose;
            pose.imageName = st.names[i];
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) pose.R[r * 3 + c] = R(r, c);
            pose.C[0] = st.Xc[i][0];
            pose.C[1] = st.Xc[i][1];
            pose.C[2] = st.Xc[i][2];
            result.poses.push_back(pose);
        }
        // 逐点有效观测数/残差（分级口径）
        std::vector<int> nViews(st.npid, 0);
        std::vector<double> sqSum(st.npid, 0.0);
        for (size_t oi = 0; oi < st.obsArr.size(); ++oi) {
            if (st.weights[oi] <= kEffWeightGate) continue;
            auto& [ci, j, u, v] = st.obsArr[oi];
            auto [pu, pv] = projectObs(ci, j, st.wc, st.Xc, st.Pt);
            double du = u - pu, dv = v - pv;
            nViews[j] += 1;
            sqSum[j] += du * du + dv * dv;
        }
        result.points.reserve(st.npid);
        for (int i = 0; i < st.npid; ++i) {
            PhotogramPoint pt;
            pt.pointId = st.pids[i];
            pt.X = st.Pt(i, 0);
            pt.Y = st.Pt(i, 1);
            pt.Z = st.Pt(i, 2);
            pt.nViews = nViews[i];
            pt.rmsPx = nViews[i] > 0 ? std::sqrt(sqSum[i] / nViews[i]) : 0.0;
            if (pt.nViews >= kGradeAViews && pt.rmsPx <= kGradeARmsPx)
                pt.grade = PointGrade::A;
            else if (pt.nViews >= kGradeBViews && pt.rmsPx <= kGradeBRmsPx)
                pt.grade = PointGrade::B;
            else
                pt.grade = PointGrade::C;
            result.points.push_back(pt);
        }
        result.rms2dPx = st.effRms;
        for (size_t i = 0; i < st.obsArr.size(); ++i)
            if (st.weights[i] <= kEffWeightGate) ++result.nRejected;
        result.nObservations = st.nobs;
        for (size_t i = 0; i < scaleBars.size() && i < 2; ++i) {
            double d = distBetween(st, st.Pt, scaleBars[i].idA, scaleBars[i].idB);
            result.scaleBarResidual[i] = d > 0.0 ? d - scaleBars[i].distMm : 0.0;
        }
        result.converged = true;
    } catch (const std::exception&) {
        // 装配层防御：内核异常路径按未收敛返回（认证数据正常路径不触发）
        result.converged = false;
    }
    return result;
}

// ===========================================================================
// 稠密网（Task 5b）：编码管线建网 → 未编码轨迹入网 → 大网 BBA → 定尺+阶梯
// 认证源：optimize_v4/v5（单应匹配/轨迹/三角化/模型化指派/大网剔除）
// ===========================================================================
constexpr int kUncodedPidBase = 1000000;

// 大网状态扩展：st 追加轨迹点（Pt 行 + obsArr 行 + 单位权）
static void appendTracks(BbaState& st,
                         const std::vector<std::pair<Eigen::Vector3d, TrackViews>>& tracks) {
    int baseN = st.npid;
    st.pids.reserve(baseN + tracks.size());
    for (size_t k = 0; k < tracks.size(); ++k) {
        st.pids.push_back(kUncodedPidBase + (int)k);
        st.pidCol[kUncodedPidBase + (int)k] = baseN + (int)k;
    }
    Eigen::MatrixXd Pt2 = Eigen::MatrixXd::Zero(baseN + (int)tracks.size(), 3);
    Pt2.topRows(baseN) = st.Pt;
    for (size_t k = 0; k < tracks.size(); ++k)
        Pt2.row(baseN + (int)k) = tracks[k].first.transpose();
    st.Pt = Pt2;
    size_t addObs = 0;
    for (auto& tr : tracks) addObs += tr.second.size();
    st.obsArr.reserve(st.obsArr.size() + addObs);
    st.weights.reserve(st.weights.size() + addObs);
    for (size_t k = 0; k < tracks.size(); ++k) {
        int col = st.pidCol[kUncodedPidBase + (int)k];
        for (auto& [imgIdx, uv] : tracks[k].second) {
            st.obsArr.emplace_back(imgIdx, col, uv.first, uv.second);
            st.weights.push_back(1.0);
        }
    }
    st.npid = (int)st.pids.size();
    st.nunk = st.basePt + 3 * st.npid;
    st.nobs = (int)st.obsArr.size();
}

// 剔除轮（认证 stageA 同款：thr=max(3×中位数,2px)、权重 1e-10、重平差）；
// iterPerRound 指剔除后重平差的 LM 轮数（稠密走认证 big_bba 的 12 轮节奏）
static void rejectLoop(BbaState& st, int rounds, int iterPerRound = kBbaRejectIter) {
    for (int rnd = 0; rnd < rounds; ++rnd) {
        std::vector<double> eff;
        for (size_t i = 0; i < st.res.size(); ++i)
            if (st.weights[i] > kEffWeightGate) eff.push_back(st.res[i]);
        if (eff.empty()) break;
        double med = pg::median(eff);
        double thr = std::max(kRejectFactor * med, kRejectFloor);
        int nOut = 0;
        for (size_t i = 0; i < st.res.size(); ++i)
            if (st.weights[i] > kEffWeightGate && st.res[i] > thr) {
                st.weights[i] = kRejectWeight;
                ++nOut;
            }
        dlog("  稠密剔除轮" + std::to_string(rnd + 1) + ": " + std::to_string(nOut) +
             "条, med=" + fmt(med, 3));
        if (nOut == 0) break;
        st.res = runBba(st, st.wc, st.Xc, st.Pt, st.weights, iterPerRound);
    }
    st.effRms = effRmsOf(st.res, st.weights);
}

PhotogramResult photogramReconstructDense(const std::vector<ImageObservation>& coded,
                                          const std::vector<ImageObservation>& uncoded,
                                          const std::vector<ScaleBarCfg>& scaleBars,
                                          const ReconstructParams& p,
                                          int minTrackViews) {
    PhotogramResult result;
    try {
        // ---- 1. 编码管线建网（同 photogramReconstruct 步骤 1-4，未定尺）----
        std::vector<ObsImage> imgs = buildObsImages(coded, p.windowN);
        if (imgs.size() < 2) return result;
        // 多起点增量定向（B 口径算法级应用）：认证语义单起点依赖哈希运气
        // （跨进程 98~115 片波动）；确定性多起点采样取定向数最多者
        IncrementalNet net;
        {
            IncrementalNet bestNet;
            int bestCams = -1;
            for (int startSkip = 0; startSkip < kIncStarts; ++startSkip) {
                IncrementalNet n;
                if (incrementalOrient(imgs, n, /*plateauRetry=*/false,
                                      startSkip) &&
                    (int)n.oriented.size() > bestCams) {
                    bestCams = (int)n.oriented.size();
                    bestNet = n;
                }
                if (bestCams >= 110) break;   // 已到认证上沿，不再试
            }
            if (bestCams < 2) return result;
            net = bestNet;
            dlog("稠密多起点: 选 " + std::to_string(bestCams) + " 片网");
        }
        BbaState st;
        if (!stageA(imgs, net, p.rejectRounds, st)) return result;

        // ---- 2. 未编码观测装配（去畸变、按 st.names 索引）----
        std::map<std::string, int> nameIdx;
        for (int i = 0; i < st.nCams; ++i) nameIdx[st.names[i]] = i;
        std::vector<std::vector<std::pair<double, double>>> uncPerImg(st.nCams);
        int nUncTotal = 0;
        for (auto& o : uncoded) {
            auto it = nameIdx.find(o.imageName);
            if (it == nameIdx.end()) continue;
            auto uv = undistortUv(quantizePx3(o.u), quantizePx3(o.v));
            uncPerImg[it->second].push_back(uv);
            ++nUncTotal;
        }
        dlog("稠密: 未编码观测 " + std::to_string(nUncTotal) + " 条入网");

        // 模型尺度自适应死点门（认证模型单位不定——比例不变性；绝对阈值会误杀）
        double normGate = 1e4;
        {
            std::vector<double> mags;
            for (int i = 0; i < st.npid; ++i) mags.push_back(st.Pt.row(i).norm());
            std::sort(mags.begin(), mags.end());
            if (!mags.empty() && mags[mags.size() / 2] > 0)
                normGate = 100.0 * mags[mags.size() / 2];
        }
        std::vector<SimplePose> poses(st.nCams);
        TrackCam tcam{kCamW, kCamH, kF0};
        for (int i = 0; i < st.nCams; ++i) {
            poses[i].R = pg::rodrigues(st.wc[i]);
            poses[i].C = st.Xc[i];
        }

        // ---- 2a. 单应对匹配（像对质量过滤——只在前 kDenseMatchEarlyCams 片
        //      "早期定向"相机间匹配：它们的编码重叠强、单应拟合好、匹配密度
        //      ~880/对；后期片（平台期加入）的单应弱 → 匹配密度 ~63/对 →
        //      轨迹碎片化（对拍实证：全片匹配 3033 簇 avg33 链接 vs 前片
        //      匹配的簇大 40×——碎片化是 G2 对数瓶颈的根源）----
        std::set<std::string> earlyCams;
        {
            int nEarly = std::min((int)net.order.size(), kDenseMatchEarlyCams);
            for (int i = 0; i < nEarly; ++i) earlyCams.insert(net.order[i]);
            dlog("稠密: 像对过滤——早期片 " + std::to_string(nEarly) + "/" +
                 std::to_string((int)net.order.size()) + " (匹配仅在此子集)");
        }
        // imgs 子集对齐（定向网会跳片——imgs 下标与 st.names 下标不对应，
        // 曾在此混用两套索引：H 从 A'↔B'（imgs 真实图像）拟合、却应用到
        // A↔B（st.names 图像）的未编码点——投影全飞、cands=0、匹配密度
        // 仅认证 1/5.5、种子 598 vs 认证 1885（对拍实证 261129）
        std::vector<const ObsImage*> imgOf(st.nCams, nullptr);
        {
            std::map<std::string, int> imgIdx;
            for (int k = 0; k < (int)imgs.size(); ++k) imgIdx[imgs[k].name] = k;
            for (int k = 0; k < st.nCams; ++k) imgOf[k] = &imgs[imgIdx.at(st.names[k])];
        }
        std::vector<std::tuple<int, int, int, int>> pairMatches;
        int nPairsTried = 0, nPairsOk = 0;
        for (int i = 0; i < st.nCams; ++i) {
            if (!earlyCams.count(st.names[i])) continue;
            for (int j = i + 1; j < st.nCams; ++j) {
                if (!earlyCams.count(st.names[j])) continue;
                // 公共编码点（i 的观测序；B 侧按 pid 对齐——均取 st.names 的真实图像）
                std::set<int> pidsJ;
                for (auto& o : imgOf[j]->obs) pidsJ.insert(o.pid);
                std::map<int, std::pair<double, double>> mapJ;
                for (auto& o : imgOf[j]->obs) mapJ[o.pid] = {o.u, o.v};
                std::vector<std::pair<double, double>> cA, cB;
                for (auto& o : imgOf[i]->obs)
                    if (pidsJ.count(o.pid)) {
                        cA.push_back({o.u, o.v});
                        cB.push_back(mapJ[o.pid]);
                    }
                if ((int)cA.size() < kDensePairMinCommon) continue;
                ++nPairsTried;
                auto m = matchPairByHomography(cA, cB, uncPerImg[i], uncPerImg[j]);
                if (m.empty()) continue;
                ++nPairsOk;
                for (auto& [ia, ib] : m) pairMatches.emplace_back(i, ia, j, ib);
            }
        }
        dlog("稠密: 匹配对 " + std::to_string(nPairsOk) + "/" + std::to_string(nPairsTried) +
             ", 匹配 " + std::to_string(pairMatches.size()) + " 对");

        // ---- 2b. 轨迹 + 三角化（种子）----
        // 种子门：认证 v4 用 2px 作剪枝引导（max<2px 停剪）；死刑门仅
        // 无解/后方/≤3 视角——残差不杀（认证 92.5% 存活）
        std::vector<Eigen::Vector3d> seedPts;
        {
            auto tracks = buildTracks(pairMatches, uncPerImg, 3);
            dlog("稠密: 轨迹 " + std::to_string(tracks.size()) + " 条(≥3视角)");
            auto seeds = triangulateTracks(std::move(tracks), poses, tcam, 2.0);
            dlog("稠密: 种子 " + std::to_string(seeds.size()) + " 个(v4语义)");

            // ---- 2b'. 种子网 BBA（认证 v4 缺失段）：12 视角封顶观测入网，
            // 5 轮剔除把种子模型精化到 ~0.4px——v5 指派须从精化模型出发
            // （乱种子直接指派会让残差落入 2px 地板下方污染整体，rms 卡 0.8）
            if (std::getenv("JMW_DUMP_SEED")) {
                // 对拍转储：种子网状态 → Python big_bba 复算（定位 BBA 收敛差）
                std::string fn = std::getenv("JMW_DUMP_SEED");
                FILE* df = std::fopen(fn.c_str(), "w");
                if (df) {
                    std::fprintf(df, "nCams %d\n", st.nCams);
                    for (int i = 0; i < st.nCams; ++i)
                        std::fprintf(df, "cam %s %.12f %.12f %.12f %.12f %.12f %.12f\n",
                                     st.names[i].c_str(), st.wc[i][0], st.wc[i][1],
                                     st.wc[i][2], st.Xc[i][0], st.Xc[i][1], st.Xc[i][2]);
                    std::fprintf(df, "nCoded %d\n", st.npid);
                    for (int i = 0; i < st.npid; ++i)
                        std::fprintf(df, "coded %d %.12f %.12f %.12f\n", st.pids[i],
                                     st.Pt(i, 0), st.Pt(i, 1), st.Pt(i, 2));
                    std::fprintf(df, "nObs %d\n", (int)st.obsArr.size());
                    for (size_t oi = 0; oi < st.obsArr.size(); ++oi) {
                        auto& [ci, j, u, v] = st.obsArr[oi];
                        std::fprintf(df, "obs %d %d %.9f %.9f %.9g\n", ci, j, u, v,
                                     st.weights[oi]);
                    }
                    std::fprintf(df, "nSeed %d\n", (int)seeds.size());
                    for (size_t k = 0; k < seeds.size(); ++k) {
                        auto& [X, views] = seeds[k];
                        std::fprintf(df, "seed %.12f %.12f %.12f %d\n",
                                     X[0], X[1], X[2], (int)views.size());
                        for (auto& [imgIdx, uv] : views)
                            std::fprintf(df, "sview %d %.9f %.9f\n", imgIdx,
                                         uv.first, uv.second);
                    }
                    std::fclose(df);
                    dlog("稠密: 种子网转储 → " + fn);
                }
            }
            if (!seeds.empty()) {
                BbaState stS = st;
                appendTracks(stS, seeds);
                stS.res = runBba(stS, stS.wc, stS.Xc, stS.Pt, stS.weights,
                                kDenseBbaIter);
                stS.effRms = effRmsOf(stS.res, stS.weights);
                dlog("稠密: 种子网BBA rms2d=" + fmt(stS.effRms, 4) +
                     "px (观测 " + std::to_string(stS.nobs) + ", 点 " +
                     std::to_string(stS.npid) + ")");
                rejectLoop(stS, kDenseRejectRounds, kDenseBbaIter);
                // 回写：相机吸收改进；种子＝存活列（死点 |P|>normGate 剔除）
                for (int i = 0; i < st.nCams; ++i) {
                    st.wc[i] = stS.wc[i];
                    st.Xc[i] = stS.Xc[i];
                }
                for (int i = 0; i < st.npid; ++i) st.Pt.row(i) = stS.Pt.row(i);
                st.effRms = stS.effRms;
                for (int i = 0; i < st.nCams; ++i) {
                    poses[i].R = pg::rodrigues(st.wc[i]);
                    poses[i].C = st.Xc[i];
                }
                seedPts.clear();
                for (int k = 0; k < (int)seeds.size(); ++k) {
                    int col = stS.pidCol[kUncodedPidBase + k];
                    if (stS.Pt.row(col).norm() < normGate)
                        seedPts.push_back(stS.Pt.row(col).transpose());
                }
                dlog("稠密: 精化种子 " + std::to_string(seedPts.size()));
            }
        }

        // ---- 2c. 模型化指派两轮（5px 粗 → 3px 精，轮间大网 BBA）----
        // 认证 v5 语义：每轮从编码态重建 + 只挂当轮轨迹（模型改进经由相机/
        // 编码点吸收，不累积旧轨迹列——避免重复点膨胀系统）。
        // 轨迹点 X = 种子位姿（v5 assign 不重新三角化——大网 BBA 精化、
        // 交叠剔除清离群：big_bba n_iter=12×reject_rounds=5 节奏）
        BbaState stDense;                       // 末轮大网态（成果基）
        for (double radius : {5.0, 3.0}) {
            if (seedPts.empty()) break;
            auto tracksA = assignModelProjections(seedPts, poses, uncPerImg, tcam,
                                                  radius, minTrackViews);
            dlog("稠密: 指派@" + fmt(radius, 1) + "px → 轨迹 " +
                 std::to_string(tracksA.size()) + " 条(≥" + std::to_string(minTrackViews) + "视角)");
            // v5 语义：fresh = (种子位姿, 指派观测集全量)
            std::vector<std::pair<Eigen::Vector3d, TrackViews>> fresh;
            for (auto& [mi, tv] : tracksA)
                fresh.emplace_back(seedPts[mi], std::move(tv));
            if (fresh.empty()) break;

            // 大网状态：编码（带阶段A权重）+ 当轮新轨迹（单位权）
            BbaState stD = st;
            appendTracks(stD, fresh);
            stD.res = runBba(stD, stD.wc, stD.Xc, stD.Pt, stD.weights, kDenseBbaIter);
            stD.effRms = effRmsOf(stD.res, stD.weights);
            dlog("稠密: BBA rms2d=" + fmt(stD.effRms, 4) + "px (观测 " +
                 std::to_string(stD.nobs) + ", 点 " + std::to_string(stD.npid) + ")");
            rejectLoop(stD, kDenseRejectRounds, kDenseBbaIter);
            stDense = stD;                      // 末轮态（深拷贝）

            // 回写：相机/编码点吸收改进；种子＝本轮存活轨迹点（死点 |P|>normGate 剔除）
            for (int i = 0; i < st.nCams; ++i) {
                st.wc[i] = stD.wc[i];
                st.Xc[i] = stD.Xc[i];
            }
            for (int i = 0; i < st.npid; ++i) st.Pt.row(i) = stD.Pt.row(i);
            st.effRms = stD.effRms;
            for (int i = 0; i < st.nCams; ++i) {
                poses[i].R = pg::rodrigues(st.wc[i]);
                poses[i].C = st.Xc[i];
            }
            seedPts.clear();
            for (int k = 0; k < (int)fresh.size(); ++k) {
                int col = stD.pidCol[kUncodedPidBase + k];
                if (stD.Pt.row(col).norm() < normGate)
                    seedPts.push_back(stD.Pt.row(col).transpose());
            }
            dlog("稠密: 存活种子 " + std::to_string(seedPts.size()));
        }
        if (stDense.nobs == 0) stDense = st;    // 无轨迹轮发生 → 编码态兜底

        // ---- 3. 定尺 + 约束阶梯（同编码管线）----
        std::vector<std::tuple<int, int, double>> constraints;
        for (auto& bar : scaleBars)
            if (stDense.pidCol.count(bar.idA) && stDense.pidCol.count(bar.idB))
                constraints.emplace_back(bar.idA, bar.idB, bar.distMm);
        if (!constraints.empty()) {
            double sNum = 0.0, sDen = 0.0;
            for (auto& [a, b, dtrue] : constraints) {
                double d = distBetween(stDense, stDense.Pt, a, b);
                sNum += dtrue * d;
                sDen += d * d;
            }
            double scale = sDen > 0.0 ? sNum / sDen : 1.0;
            stDense.Pt *= scale;
            for (auto& x : stDense.Xc) x *= scale;
            dlog("定尺因子: " + fmt(scale, 6) + " | 稠密 rms2d=" + fmt(stDense.effRms, 4) + "px");

            // 无约束距离检查：已在门内 → 跳过阶梯（CI 超时适配——约束阶梯
            // 在 ~1600 未知数下 PhotogramSolver 自然序填充爆炸）
            double uncErr = 0.0;
            for (auto& [a, b, dtrue] : constraints)
                uncErr = std::max(uncErr,
                    std::abs(distBetween(stDense, stDense.Pt, a, b) - dtrue));
            dlog("  无约束标尺误差: " + fmt(uncErr, 4) + "mm");
            if (uncErr > kTargetMm) {
            std::vector<Eigen::Vector3d> curWc = stDense.wc, curXc = stDense.Xc;
            Eigen::MatrixXd curPt = stDense.Pt;
            bool haveBest = false;
            double bestErr = std::numeric_limits<double>::infinity();
            std::vector<Eigen::Vector3d> bestWc, bestXc;
            Eigen::MatrixXd bestPt;
            double bestRms = 0.0;
            for (double sd : p.sigmaLadder) {
                ConstrainedResult cr = constrainedBba(stDense, curWc, curXc, curPt, constraints, sd,
                                                      kConstrainedMaxIter);
                curWc = cr.wc;
                curXc = cr.Xc;
                curPt = cr.Pt;
                double maxErr = 0.0;
                for (auto& [a, b, dtrue] : constraints)
                    maxErr = std::max(maxErr, std::abs(distBetween(stDense, cr.Pt, a, b) - dtrue));
                dlog("    sigma=" + fmt(sd, 8) + " rms2d=" + fmt(cr.effRms, 4) +
                     "px max_err=" + fmt(maxErr, 6) + "mm" +
                     (maxErr <= kTargetMm ? " PASS" : ""));
                if (maxErr < bestErr) {
                    bestErr = maxErr;
                    bestWc = cr.wc;
                    bestXc = cr.Xc;
                    bestPt = cr.Pt;
                    bestRms = cr.effRms;
                    haveBest = true;
                }
                if (maxErr <= kTargetMm) break;
            }
            if (haveBest) {
                stDense.wc = bestWc;
                stDense.Xc = bestXc;
                stDense.Pt = bestPt;
                stDense.effRms = bestRms;
            }
            }   // uncErr > kTargetMm（无约束已过门 → 跳过阶梯）
        }

        // ---- 4. 成果组装 + 分级（同编码管线；死点自动落 C 级）----
        result.poses.reserve(stDense.nCams);
        for (int i = 0; i < stDense.nCams; ++i) {
            Eigen::Matrix3d R = pg::rodrigues(stDense.wc[i]);
            CameraPose pose;
            pose.imageName = stDense.names[i];
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) pose.R[r * 3 + c] = R(r, c);
            pose.C[0] = stDense.Xc[i][0];
            pose.C[1] = stDense.Xc[i][1];
            pose.C[2] = stDense.Xc[i][2];
            result.poses.push_back(pose);
        }
        std::vector<int> nViews(stDense.npid, 0);
        std::vector<double> sqSum(stDense.npid, 0.0);
        for (size_t oi = 0; oi < stDense.obsArr.size(); ++oi) {
            if (stDense.weights[oi] <= kEffWeightGate) continue;
            auto& [ci, j, u, v] = stDense.obsArr[oi];
            auto [pu, pv] = projectObs(ci, j, stDense.wc, stDense.Xc, stDense.Pt);
            double du = u - pu, dv = v - pv;
            nViews[j] += 1;
            sqSum[j] += du * du + dv * dv;
        }
        result.points.reserve(stDense.npid);
        for (int i = 0; i < stDense.npid; ++i) {
            if (stDense.Pt.row(i).norm() > normGate) continue;   // 死点不入成果（自适应门）
            PhotogramPoint pt;
            pt.pointId = stDense.pids[i] >= kUncodedPidBase ? -1 : stDense.pids[i];
            pt.X = stDense.Pt(i, 0);
            pt.Y = stDense.Pt(i, 1);
            pt.Z = stDense.Pt(i, 2);
            pt.nViews = nViews[i];
            pt.rmsPx = nViews[i] > 0 ? std::sqrt(sqSum[i] / nViews[i]) : 0.0;
            if (pt.nViews >= kGradeAViews && pt.rmsPx <= kGradeARmsPx)
                pt.grade = PointGrade::A;
            else if (pt.nViews >= kGradeBViews && pt.rmsPx <= kGradeBRmsPx)
                pt.grade = PointGrade::B;
            else
                pt.grade = PointGrade::C;
            result.points.push_back(pt);
        }
        result.rms2dPx = stDense.effRms;
        for (size_t i = 0; i < stDense.obsArr.size(); ++i)
            if (stDense.weights[i] <= kEffWeightGate) ++result.nRejected;
        result.nObservations = stDense.nobs;
        for (size_t i = 0; i < scaleBars.size() && i < 2; ++i) {
            double d = distBetween(stDense, stDense.Pt, scaleBars[i].idA, scaleBars[i].idB);
            result.scaleBarResidual[i] = d > 0.0 ? d - scaleBars[i].distMm : 0.0;
        }
        result.converged = true;
    } catch (const std::exception&) {
        result.converged = false;
    }
    return result;
}

}  // namespace calib
