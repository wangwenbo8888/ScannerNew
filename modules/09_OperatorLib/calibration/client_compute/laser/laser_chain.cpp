// 261128 并入自沙盒 sandbox/sandbox_client_calib/src/laser/laser_chain.cpp（客户端标定计算链并入主仓 09：
// 算法与沙盒一致，仅 include 路径/命名空间适配。此后以主仓为准——沙盒 C++ 计算链冻结）
// =============================================================================
// laser_chain.cpp -- L0 前段（4-1..4-4）＋ L2 后段（4-5..4-8）编排实现
//
// 编排要点（R4A §2.3 L0/L2）：
//   · 左右各持独立算子实例（06L/06R 先例），全链共享一条 cv::cuda::Stream
//   · 4-7 视差窗运行时换算（A-02）：min_disparity=0、
//     max_disparity=fx(P1)·baseline/depthMin（baseline=|P2(0,3)|/fx(P1)）——
//     配置只给深度窗 [100,1000]mm，不给视差窗
//   · 4-8 深度过滤窗参数化；W=Q[14]d+Q[15]≤0 由算子剔除
//   · 跳管不 fail：空掩膜/空插值/零匹配均返回空 PosePointSet＋账目
//   · 上传前按 y 排序（4-6 epipolar_interp 相邻对假设：|Δx|<1px、|Δy|<2px——
//     steger 稳定排序仅按 label，帧内顺序为 atomicAdd 非确定序）
// =============================================================================
#include "laser_chain.h"

#include "epipolar_interp_dual_cuda.h"  // R6批3: factory v3 主链 4-6（Labeled）
#include "laser_label_cuda.h"
#include "laser_markingpoint_mask_separation_cuda.h"  // 261129 扫描链同款前端口径（宽度域分离）
#include "laser_match_cuda.h"
#include "laser_reconstruct_cuda.h"
#include "mask_extract_cuda.h"
#include "region_analyze_cuda.h"
#include "steger_extract_cuda.h"        // R6批3: factory retired 版（Old 回退臂）
#include "steger_fast.h"                // R6批3: factory v3 主链 4-4（默认）
#include "undistort_points_cuda.h"

#include <opencv2/core/cuda.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <set>

namespace calib {
namespace laser {

// R6批3: LaserChainConfig 嵌套引擎枚举的本文件别名（免全程限定）
using StegerEngine = LaserChainConfig::StegerEngine;
using Frontend = LaserChainConfig::Frontend;

// 261129 扫描链算子配置接入：operators.mask_separation / operators.steger_fast 节可读则覆盖快照值
// （标定提取与扫描提取须同一口径；文件缺省/异常沿用 LaserChainConfig 内的现役快照）
void applyScanOperatorJson(LaserChainConfig& cfg) {
    if (cfg.scanOperatorsJson.empty() || !cfg.scanParamsFromJson) return;
    std::ifstream f(cfg.scanOperatorsJson);
    if (!f) return;
    try {
        nlohmann::json j;
        f >> j;
        const auto it = j.find("operators");
        if (it == j.end()) return;
        if (it->contains("mask_separation")) {
            const auto p = LaserMarkingSeparationParams::fromJson(it->at("mask_separation"));
            cfg.sepThreshold = p.threshold; cfg.sepNoiseErodeSize = p.noiseErodeSize;
            cfg.sepLaserKillSize = p.laserKillSize; cfg.sepMarkerKillSize = p.markerKillSize;
            cfg.sepLaserEdgeDilateSize = p.laserEdgeDilateSize;
            cfg.sepMarkingEdgeDilateSize = p.markingEdgeDilateSize; cfg.sepKernelShape = p.kernelShape;
            // 261201 自适应阈值参数与扫描链同源（adaptive* 键缺省＝设计初值）；开关由标定链自己的
            // sepAdaptive 决定（默认开，不跟随扫描链的 adaptiveThreshold——扫描链生产 config 开启须人工批准）；
            // 标定链恒 α=1 无状态
            cfg.sepAdaptiveParams = p.adaptive;
            cfg.sepAdaptiveParams.enabled = cfg.sepAdaptive;
            cfg.sepAdaptiveParams.emaAlpha = 1.f;
        }
        if (it->contains("steger_fast")) {
            const auto s = StegerParams::fromJson(it->at("steger_fast"));
            cfg.stegerSigmaScan = s.sigma; cfg.stegerLowThresholdScan = s.lowThreshold;
            cfg.stegerMaxLineWidth = s.maxLineWidth; cfg.stegerDedupMode = s.dedupMode;
        }
        if (const char* e = std::getenv("CALIB_SEP_THRESHOLD_SIDE"); e && *e) {   // 261129 诊断：按侧阈值临时覆盖
            int tl = -1, tr = -1;
            if (std::sscanf(e, "%d,%d", &tl, &tr) == 2) {
                cfg.sepThresholdSide[0] = tl; cfg.sepThresholdSide[1] = tr;
                std::printf("[laser] 按侧阈值临时覆盖 CALIB_SEP_THRESHOLD_SIDE：左 %d 右 %d（缺省共用 %d）\n", tl, tr, cfg.sepThreshold);
            }
        }
        std::printf("[laser] 扫描链算子配置 %s：分离 阈%s 腐蚀%d/%d/%d 膨胀%d/%d 核%d；Steger σ%.2f 低%.2f 线宽上限%.1f 去重%d\n",
                    cfg.scanOperatorsJson.c_str(),
                    cfg.sepAdaptive ? "自适应" : std::to_string(cfg.sepThreshold).c_str(), cfg.sepNoiseErodeSize, cfg.sepLaserKillSize,
                    cfg.sepMarkerKillSize, cfg.sepLaserEdgeDilateSize, cfg.sepMarkingEdgeDilateSize, cfg.sepKernelShape,
                    cfg.stegerSigmaScan, cfg.stegerLowThresholdScan, cfg.stegerMaxLineWidth, cfg.stegerDedupMode);
        if (cfg.sepAdaptive)
            std::printf("[laser] 自适应阈值（标定链 CPU 孪生，与扫描链 GPU 例程同源）：k=%.2f 背景余量=%.0f 上沿余量(P85)=%.0f 上限=%.0f 下限=%.0f 子采样=%d α=1（无状态）；分块 网格=%dx%d cref=%.0f（1x1/0＝整帧一个阈值）；定值对照臂 --sep-adaptive 0\n",
                        cfg.sepAdaptiveParams.k, cfg.sepAdaptiveParams.margin, cfg.sepAdaptiveParams.marginHigh, cfg.sepAdaptiveParams.cap,
                        cfg.sepAdaptiveParams.tMin, cfg.sepAdaptiveParams.stride,
                        cfg.sepAdaptiveParams.gridX, cfg.sepAdaptiveParams.gridY, cfg.sepAdaptiveParams.marginCref);
    } catch (const std::exception&) {
        std::printf("[laser] 扫描链算子配置 %s 解析异常，沿用链内快照值\n", cfg.scanOperatorsJson.c_str());
    }
}

// ===========================================================================
// 4-4 本地等价实现（拷贝算子 #12 steger 缺陷代位，同数学双精度版）
//
// 算子原数学（steger_extract_cuda_impl.cu:525-579 分离卷积布局）：
//   Ix=(g'⊗_row g)I、Iy=(g⊗_row g')I、Ixx=(g''⊗_row g)I、Iyy=(g⊗_row g'')I、
//   Ixy=(g'⊗_row g')I；Hessian 特征值 |λ|≥low_thresh，法向 (λ−Iyy, Ixy)，
//   Taylor 位移 t=−(Ix·nx+Iy·ny)/(Ixx·nx²+2Ixy·nx·ny+Iyy·ny²)，|t|<0.5。
//   核构造同 buildGaussianKernels()：g 归一化、g'=−x/σ²·g、g''=(x²/σ²−1)/σ²·g
//   ——唯一差异：不除权重和（算子的 sum/w_sum 对 g'/g'' 核即除零缺陷本体）。
// ===========================================================================
namespace {

struct StegerKernels {
    cv::Mat g, gx, gxx;      // 1×K CV_32FC1（行核——沿 x）
    cv::Mat gT, gxT, gxxT;   // K×1 CV_32FC1（列核——沿 y；sepFilter2D 要求列向量）
    int half = 0;
};

StegerKernels buildStegerKernels(float sigma) {
    const int ksize = std::max(3, (int)std::ceil(sigma * 3.5) | 1);
    const int half = ksize / 2;
    const float s2 = sigma * sigma;
    cv::Mat g(1, ksize, CV_32FC1), gx(1, ksize, CV_32FC1), gxx(1, ksize, CV_32FC1);
    float gsum = 0.f;
    for (int i = 0; i < ksize; ++i) {
        const float x = float(i - half);
        g.at<float>(i) = std::exp(-x * x / (2.f * s2));
        gsum += g.at<float>(i);
    }
    for (int i = 0; i < ksize; ++i) {
        const float x = float(i - half);
        g.at<float>(i) /= gsum;
        // 注意符号：sepFilter2D 做【相关】——g'=+x/σ²·g 相关结果＝真导数
        // （−x/σ²·g 会得 −∂I/∂x，Taylor 位移 t=−(Ix·n)/I'' 随之反号，亚像素
        //  修正变成 x−δ——整数脊 Ix=0 时不可见、分数脊 2δ≤1px 偏差，实测 0.87px）
        gx.at<float>(i) = x / s2 * g.at<float>(i);
        gxx.at<float>(i) = (x * x / s2 - 1.f) / s2 * g.at<float>(i);
    }
    // 截断核权重和清零：g'/g'' 截断残和（~1e-2/σ² 量级）会以「常数×平滑亮度」
    // 泄入二阶导——伪造沿线特征值（|λ|≈4>lowTh 且 t≈0），侧翼像素误收。
    // （这也是拷贝算子 w_sum 除法缺陷的同一数学根源：÷残和≈放大 1e3~1e7。）
    float sx = 0.f, sxx = 0.f;
    for (int i = 0; i < ksize; ++i) {
        sx += gx.at<float>(i);
        sxx += gxx.at<float>(i);
    }
    for (int i = 0; i < ksize; ++i) {
        gx.at<float>(i) -= sx / (float)ksize;
        gxx.at<float>(i) -= sxx / (float)ksize;
    }
    StegerKernels k;
    k.g = g;
    k.gx = gx;
    k.gxx = gxx;
    k.gT = g.t();
    k.gxT = gx.t();
    k.gxxT = gxx.t();
    k.half = half;
    return k;
}

// 在（已下载的）标签掩膜 ROI 上提取亚像素中心；rois 为连通域包围盒（外扩核半径）
LaserFramePoints stegerLocal(const cv::Mat& gray, const cv::Mat& labelMask,
                             const std::vector<cv::Rect>& rois,
                             const LaserChainConfig& cfg) {
    LaserFramePoints out;
    out.ok = true;
    if (gray.size() != labelMask.size()) {
        out.ok = false;
        out.message = "stegerLocal: gray/labelMask size mismatch";
        return out;
    }
    const StegerKernels K = buildStegerKernels(cfg.stegerSigma);
    const float lowTh = cfg.stegerLowThreshold;

    for (const auto& r : rois) {
        cv::Rect roi = r & cv::Rect(0, 0, gray.cols, gray.rows);
        if (roi.width <= 2 * K.half || roi.height <= 2 * K.half) continue;
        cv::Mat patch;
        gray(roi).convertTo(patch, CV_32F);

        // 布局对齐算子（steger_extract_cuda_impl.cu:525-579）：
        // Ix=(g'⊗x g⊗y)、Iy=(g⊗x g'⊗y)、Ixx=(g''⊗x g⊗y)、Iyy=(g⊗x g''⊗y)、Ixy=(g'⊗x g'⊗y)
        cv::Mat ix, iy, ixx, iyy, ixy;
        cv::sepFilter2D(patch, ix, CV_32F, K.gx, K.gT);
        cv::sepFilter2D(patch, iy, CV_32F, K.g, K.gxT);
        cv::sepFilter2D(patch, ixx, CV_32F, K.gxx, K.gT);
        cv::sepFilter2D(patch, iyy, CV_32F, K.g, K.gxxT);
        cv::sepFilter2D(patch, ixy, CV_32F, K.gx, K.gxT);

        for (int y = K.half; y < roi.height - K.half; ++y) {
            const int* labRow = labelMask.ptr<int>(roi.y + y);
            for (int x = K.half; x < roi.width - K.half; ++x) {
                const int label = labRow[roi.x + x];
                if (label <= 0) continue;

                const double xx = ixx.at<float>(y, x), yy = iyy.at<float>(y, x);
                const double xy = ixy.at<float>(y, x);
                const double gxv = ix.at<float>(y, x), gyv = iy.at<float>(y, x);

                const double tr = xx + yy;
                const double det = xx * yy - xy * xy;
                const double disc = tr * tr - 4.0 * det;
                if (disc < 0) continue;
                const double sq = std::sqrt(disc);
                const double l1 = 0.5 * (tr + sq), l2 = 0.5 * (tr - sq);
                const double lambda = std::fabs(l1) >= std::fabs(l2) ? l1 : l2;
                if (std::fabs(lambda) < lowTh) continue;

                double nx, ny;
                if (std::fabs(xy) < 1e-12) {
                    // 对角 Hessian：主特征值对应大 |对角元| 的轴（λ大者＝|XX|/|YY| 大者）
                    if (std::fabs(xx) >= std::fabs(yy)) {
                        nx = 1.0; ny = 0.0;
                    } else {
                        nx = 0.0; ny = 1.0;
                    }
                } else {
                    nx = lambda - yy;
                    ny = xy;
                }
                const double nrm = std::sqrt(nx * nx + ny * ny);
                if (nrm < 1e-12) continue;
                nx /= nrm;
                ny /= nrm;

                const double den = xx * nx * nx + 2.0 * xy * nx * ny + yy * ny * ny;
                if (std::fabs(den) < 1e-12) continue;
                const double t = -(gxv * nx + gyv * ny) / den;
                if (std::fabs(t) >= 0.5) continue;

                const double px = roi.x + x + t * nx;
                const double py = roi.y + y + t * ny;
                if (px < 0 || px >= gray.cols || py < 0 || py >= gray.rows) continue;
                out.points.emplace_back((float)px, (float)py);
                out.labels.push_back(label);
            }
        }
    }
    return out;
}

}  // namespace


// ===========================================================================
// A-02 视差窗运行时换算 + PJC 派生（纯函数）
// ===========================================================================
double baselineMmFromP(const cv::Mat& P1, const cv::Mat& P2) {
    const double fx = P1.at<double>(0, 0);
    return std::abs(P2.at<double>(0, 3)) / fx;
}

double maxDisparityFromDepth(const cv::Mat& P1, const cv::Mat& P2, double depthMin) {
    const double fx = P1.at<double>(0, 0);
    return fx * baselineMmFromP(P1, P2) / depthMin;
}

double pjcFocalFromP1(const cv::Mat& P1, double* fyOut) {
    const double fx = P1.at<double>(0, 0);
    const double fy = P1.at<double>(1, 1);
    if (fyOut) *fyOut = fy;
    return fx;
}

cv::Point2d pjcPrincipalFromP1(const cv::Mat& P1) {
    return {P1.at<double>(0, 2), P1.at<double>(1, 2)};
}

// ===========================================================================
// L0 前段：4-1 mask_extract → 4-2 ccl → 4-3 laser_label → 4-4 steger
// ===========================================================================
struct LaserFrontend::Impl {
    LaserChainConfig cfg;
    cv::Size warmed[2]{cv::Size(), cv::Size()};
    int lastLabelOffset[2]{0, 0};

    std::unique_ptr<MaskExtractCUDA> mask[2];
    std::unique_ptr<RegionAnalyzerCUDA> ccl[2];
    std::unique_ptr<LaserLabelerCUDA> lab[2];
    // R6批3: 4-4 引擎三臂（Fast 默认 / Old 回退 / Local 无算子走 stegerLocal）
    std::unique_ptr<StegerExtractorFast> stgFast[2];
    std::unique_ptr<StegerExtractorCUDA> stgOld[2];
    // 261129 ScanChain 前端：分离算子＋扫描口径 Steger（与 Legacy 实例并存，按 cfg.frontend 选用）
    std::unique_ptr<LaserMarkingSeparationCUDA> sep[2];
    std::unique_ptr<StegerExtractorFast> stgScan[2];
    cv::cuda::Stream stream;
    const bool atLog_ = std::getenv("CALIB_SEP_ADAPTIVE_LOG") != nullptr;   // 261201 诊断：逐帧打印自适应阈值

    explicit Impl(const LaserChainConfig& c) : cfg(c) {
        MaskExtractParams mp;
        mp.threshold = cfg.maskThreshold;
        mp.erodeSize = cfg.maskErodeSize;
        mp.laserDilateSize = cfg.maskDilateSize;
        // R6批1: factory HEAD MaskExtractParams 已删 minArea/maxArea(小域过滤移至 ccl 侧)
        RegionAnalyzerParams rp;
        rp.minArea = cfg.minArea;
        rp.maxArea = cfg.maxArea;
        LaserLabelParams lp;
        lp.maxLabels = cfg.maxLabels;
        StegerParams sp;
        sp.sigma = cfg.stegerSigma;
        sp.lowThreshold = cfg.stegerLowThreshold;
        sp.maxLabels = cfg.maxLabels;
        for (int s = 0; s < 2; ++s) {
            mask[s] = std::make_unique<MaskExtractCUDA>(mp);
            ccl[s] = std::make_unique<RegionAnalyzerCUDA>(rp);
            lab[s] = std::make_unique<LaserLabelerCUDA>(lp);
            if (cfg.stegerEngine == StegerEngine::Fast)
                stgFast[s] = std::make_unique<StegerExtractorFast>(sp);
            else if (cfg.stegerEngine == StegerEngine::Old)
                stgOld[s] = std::make_unique<StegerExtractorCUDA>(sp);
            // Local: 无算子实例（stegerLocal CPU 路径）
        }
        if (cfg.frontend == Frontend::ScanChain || cfg.frontend == Frontend::ScanThreshold) {
            applyScanOperatorJson(cfg);
            LaserMarkingSeparationParams lp;
            lp.threshold = cfg.sepThreshold; lp.noiseErodeSize = cfg.sepNoiseErodeSize;
            lp.laserKillSize = cfg.sepLaserKillSize; lp.markerKillSize = cfg.sepMarkerKillSize;
            lp.laserEdgeDilateSize = cfg.sepLaserEdgeDilateSize;
            lp.markingEdgeDilateSize = cfg.sepMarkingEdgeDilateSize; lp.kernelShape = cfg.sepKernelShape;
            // 261201 自适应：对照臂的分离算子与 ScanThreshold 前端同一开关、同一参数（α 恒 1）
            lp.adaptive = cfg.sepAdaptiveParams; lp.adaptive.enabled = cfg.sepAdaptive; lp.adaptive.emaAlpha = 1.f;
            StegerParams ss;
            ss.sigma = cfg.stegerSigmaScan; ss.lowThreshold = cfg.stegerLowThresholdScan;
            ss.maxLineWidth = cfg.stegerMaxLineWidth; ss.dedupMode = cfg.stegerDedupMode;
            ss.maxLabels = cfg.maxLabels;
            for (int s = 0; s < 2; ++s) {
                if (cfg.sepLaserKillSizeSide[s] > 0) lp.laserKillSize = cfg.sepLaserKillSizeSide[s];
                if (cfg.frontend == Frontend::ScanChain)               // 分离算子仅对照口径需要
                    sep[s] = std::make_unique<LaserMarkingSeparationCUDA>(lp);
                stgScan[s] = std::make_unique<StegerExtractorFast>(ss);
            }
        }
    }

    // 261129 ScanChain 前端：① 宽度域分离（扫描链口径，标志点按粗细剔除）→ ② 激光掩膜连通域标签
    // （不做 laser_label 扫描列过滤——标定帧斜向扇形须全量出段）→ ③ Steger（扫描口径，按标签分组）
    LaserFramePoints extractScan(const cv::Mat& gray, int side, const cv::Mat& exclude) {
        LaserFramePoints out;
        const cv::Size sz(gray.cols, gray.rows);
        if (warmed[side] != sz) {
            if (sep[side]) sep[side]->Warmup(gray.rows, gray.cols);
            stgScan[side]->Warmup(gray.rows, gray.cols);
            warmed[side] = sz;
        }
        out.ok = true;
        // ① 激光掩膜：ScanThreshold＝阈值取条纹核心（透明）｜ScanChain＝分离算子（扫描链现役，对照）
        cv::Mat hMask;
        if (cfg.frontend == Frontend::ScanChain) {
            auto sp = sep[side]->Execute(gray, stream);
            if (!sp.success || !sp.d_laserMask) { out.message = "sep: " + sp.message; return out; }
            sp.d_laserMask->download(hMask, stream);
            stream.waitForCompletion();
        } else {
            cv::Mat thr8u;   // 261206 分块：逐像素阈值（CV_8U 整数级）；空＝整帧一个 T
            int thr = 0;
            if (cfg.sepAdaptive) {
                // 261201 自适应：CPU 孪生（common/adaptive_threshold.h，与扫描链 GPU 例程同源，同帧 T 逐位同）——
                // 每帧每侧各算各的；α 恒 1 无状态（不随 sepAdaptiveParams.emaAlpha）
                AdaptiveThresholdParams pa = cfg.sepAdaptiveParams; pa.emaAlpha = 1.f;
                AdaptiveThresholdState st;
                // 261206 实验·两尺度：大块 1×1 时也走阈值场（与扫描链同源同参——扫描链在两尺度下同样读小块场）
                if (atIsTiled(pa) || atIsTwoScale(pa)) {
                    // 261206 分块局部阈值：与扫描链分块二值化核同一取值函数（逐位同）
                    std::vector<int> field((size_t)gray.rows * gray.cols);
                    const auto t = computeAdaptiveThresholdFieldHost(gray.ptr<uint8_t>(), gray.cols, gray.rows, (int)gray.step,
                                                                     pa, st, field.data());
                    thr8u.create(gray.rows, gray.cols, CV_8U);
                    for (size_t i = 0; i < field.size(); ++i) thr8u.data[i] = (uint8_t)(field[i] > 255 ? 255 : field[i]);
                    if (atLog_) {
                        const bool two = atIsTwoScale(pa);
                        const std::vector<int>& tq = two ? t.cq : t.Tq;
                        int tLo = 0, tHi = 0, nUse = 0;
                        for (size_t i = 0; i < tq.size(); ++i) {
                            if (i == 0 || tq[i] < tLo) tLo = tq[i];
                            if (i == 0 || tq[i] > tHi) tHi = tq[i];
                        }
                        for (unsigned char u : t.cuse) nUse += u;
                        if (two)
                            std::printf("[laser] 两尺度自适应阈值 side=%d 小块 %dx%d（%dx%d 样本/块，P%.1f 显著%d 阴影%d）网格 %dx%d cref=%.0f 降阈值小块 %d/%zu T=%d..%d（定值对照 L%d/R%d）\n",
                                        side, t.cNX, t.cNY, pa.peakCell, pa.peakCell, pa.peakPermille / 10.f, pa.peakProminence, pa.peakShadow,
                                        t.nX, t.nY, pa.marginCref, nUse, tq.size(), (tLo + 8) >> 4, (tHi + 8) >> 4,
                                        cfg.sepThresholdSide[0], cfg.sepThresholdSide[1]);
                        else
                            std::printf("[laser] 分块自适应阈值 side=%d 网格 %dx%d cref=%.0f T=%d..%d（定值对照 L%d/R%d）\n",
                                        side, t.nX, t.nY, pa.marginCref, (tLo + 8) >> 4, (tHi + 8) >> 4,
                                        cfg.sepThresholdSide[0], cfg.sepThresholdSide[1]);
                    }
                } else {
                    const auto s = computeAdaptiveThresholdHost(gray.ptr<uint8_t>(), gray.cols, gray.rows, (int)gray.step, pa, st);
                    thr = s.threshold;
                    if (atLog_) std::printf("[laser] 自适应阈值 side=%d P50=%d P99.9=%d T=%d（定值对照 L%d/R%d）\n",
                                            side, s.p50, s.p999, s.threshold, cfg.sepThresholdSide[0], cfg.sepThresholdSide[1]);
                }
            } else {
                thr = cfg.sepThresholdSide[side] > 0 ? cfg.sepThresholdSide[side] : cfg.sepThreshold;
            }
            // CV_8U 0/255（按侧定值：右图偏暗，见 LaserChainConfig 注；自适应时按帧；分块时逐像素）
            hMask = thr8u.empty() ? (gray >= thr) : (gray >= thr8u);
        }
        if (!exclude.empty() && exclude.size() == hMask.size()) hMask.setTo(0, exclude > 0);   // ② 圆点盘扣除
        cv::cuda::GpuMat dGray, dMask;
        dGray.upload(gray, stream);
        dMask.upload(hMask, stream);
        // ③ Steger Flat（与扫描链逐字同口径：无号；CCL 原始标签非紧凑编号，不能直接喂 ByLabel）
        auto st = stgScan[side]->Execute(dGray, dMask, stream, GroupMode::Flat);
        if (!st.success) { out.ok = false; out.message = "steger(scan): " + st.message; return out; }
        if (!st.d_centerPoints || st.d_centerPoints->empty() || st.totalPointCount == 0) {
            out.message = "no ridge points"; return out;
        }
        cv::Mat hpts;
        st.d_centerPoints->download(hpts, stream);
        stream.waitForCompletion();
        if (const char* feDir = std::getenv("CALIB_FE_DUMP"); feDir && *feDir && hMask.empty() == false) {
            static int frameNo = 0;                                   // 诊断：逐帧掩膜（序号＝Extract 调用序）
            std::filesystem::create_directories(feDir);
            cv::imwrite(std::string(feDir) + "/mask_" + std::to_string(frameNo++) + "_" + std::to_string(side) + ".png", hMask * 255);
        }
        if (hpts.empty()) { out.message = "no downloaded points"; return out; }
        // ④ 段号＝激光掩膜连通域（host CCL；面积门限同 ccl 配置 minArea/maxArea）——配对按段进行
        cv::Mat labels, stats, cent;
        const int ncomp = cv::connectedComponentsWithStats(hMask, labels, stats, cent, 8, CV_32S);
        std::vector<char> keep(static_cast<size_t>(ncomp), 0);
        for (int c = 1; c < ncomp; ++c) {
            const int a = stats.at<int>(c, cv::CC_STAT_AREA);
            keep[(size_t)c] = (a >= cfg.minArea && a <= cfg.maxArea) ? 1 : 0;
        }
        out.componentCount = ncomp - 1;
        const auto* pts = hpts.ptr<cv::Point2f>();
        const int npts = static_cast<int>(hpts.total());
        out.points.reserve(static_cast<size_t>(npts));
        out.labels.reserve(static_cast<size_t>(npts));
        for (int i = 0; i < npts; ++i) {
            const int x = static_cast<int>(std::lround(pts[i].x)), y = static_cast<int>(std::lround(pts[i].y));
            if (x < 0 || y < 0 || x >= gray.cols || y >= gray.rows) continue;
            const int lab = labels.at<int>(y, x);
            if (lab <= 0 || !keep[(size_t)lab]) continue;
            out.points.push_back(pts[i]);
            out.labels.push_back(lab);
        }
        return out;
    }

    void destroy() {
        for (int s = 0; s < 2; ++s) {
            if (stgFast[s]) { stgFast[s]->Destroy(); stgFast[s].reset(); }
            if (stgOld[s]) { stgOld[s]->Destroy(); stgOld[s].reset(); }
            if (stgScan[s]) { stgScan[s]->Destroy(); stgScan[s].reset(); }
            if (sep[s]) { sep[s]->Destroy(); sep[s].reset(); }
            if (lab[s]) { lab[s]->Destroy(); lab[s].reset(); }
            if (ccl[s]) { ccl[s]->Destroy(); ccl[s].reset(); }
            if (mask[s]) { mask[s]->Destroy(); mask[s].reset(); }
        }
    }

    ~Impl() { destroy(); }
};

LaserFrontend::LaserFrontend(const LaserChainConfig& cfg) : pImpl_(new Impl(cfg)) {}
LaserFrontend::~LaserFrontend() = default;

void LaserFrontend::Destroy() { pImpl_->destroy(); }

LaserFramePoints LaserFrontend::Extract(const cv::Mat& gray, int side, const cv::Mat& exclude) {
    LaserFramePoints out;
    if (side != 0 && side != 1) {
        out.message = "side must be 0(left) or 1(right)";
        return out;
    }
    if (gray.empty() || gray.type() != CV_8UC1) {
        out.message = "gray must be non-empty CV_8UC1";
        return out;
    }
    Impl& im = *pImpl_;
    if (im.cfg.frontend == Frontend::ScanChain || im.cfg.frontend == Frontend::ScanThreshold)
        return im.extractScan(gray, side, exclude);
    const cv::Size sz(gray.cols, gray.rows);
    if (im.warmed[side] != sz) {  // 首帧/尺寸变更预热（避免 Execute 内分配）
        im.mask[side]->Warmup(gray.rows, gray.cols);
        im.ccl[side]->Warmup(gray.rows, gray.cols);
        im.lab[side]->Warmup(gray.rows, gray.cols);
        if (im.stgFast[side]) im.stgFast[side]->Warmup(gray.rows, gray.cols);
        if (im.stgOld[side]) im.stgOld[side]->Warmup(gray.rows, gray.cols);
        im.warmed[side] = sz;
    }

    // 4-1 掩膜（host→device 上传在内）
    auto m = im.mask[side]->Execute(gray, im.stream);
    if (!m.success) {
        out.message = std::string("4-1 mask_extract: ") + m.message;
        return out;
    }
    // 4-2 连通域
    auto cc = im.ccl[side]->Execute(m.d_cleanedMask, im.stream);
    if (!cc.success) {
        out.message = std::string("4-2 ccl: ") + cc.message;
        return out;
    }
    out.componentCount = cc.componentCount;
    out.ok = true;
    if (cc.componentCount == 0) {
        out.message = "empty mask (tube skipped)";
        return out;  // 跳管不 fail
    }

    // 4-3 扫描列定向（单管帧编排口径）：laser_label 语义＝只保留过扫描列
    // （cols/2+centerColOffset）的连通域并按该列最小 Y 重编号——多管扇面各线
    // 落列不同，逐管帧须把扫描列指向本帧最大连通域中心（该参数即为此设计）。
    {
        const ComponentStats* best = &cc.components.front();
        for (const auto& cs : cc.components)
            if (cs.boundingBoxWidth * cs.boundingBoxHeight >
                best->boundingBoxWidth * best->boundingBoxHeight)
                best = &cs;
        int aim = best->boundingBoxX + best->boundingBoxWidth / 2;
        int off = std::max(-500, std::min(500, aim - gray.cols / 2));
        if (off != im.lastLabelOffset[side]) {
            LaserLabelParams lp = im.lab[side]->GetParams();
            lp.centerColOffset = off;
            im.lab[side]->SetParams(lp);
            im.lastLabelOffset[side] = off;
        }
    }

    // 4-3 线号重编（1-indexed）
    auto lb = im.lab[side]->Execute(*cc.d_labeledMask, im.stream);
    if (!lb.success) {
        out.ok = false;
        out.message = std::string("4-3 laser_label: ") + lb.message;
        return out;
    }

    // 4-4 steger 亚像素中心（ByLabel；灰度图＋标签图）
    // R6批3: Fast（默认，factory v3 主链）/Old（retired 修复版）两臂 Result 契约
    // 同构（类型统一来自 common/steger_types.h），Local 臂走下方 CPU 等效路径。
    if (im.cfg.stegerEngine != StegerEngine::Local) {
        auto st = (im.cfg.stegerEngine == StegerEngine::Fast)
                      ? im.stgFast[side]->Execute(*m.d_grayImage, *lb.d_labeledMask,
                                                  im.stream)
                      : im.stgOld[side]->Execute(*m.d_grayImage, *lb.d_labeledMask,
                                                 im.stream);
        if (!st.success) {
            out.ok = false;
            out.message = std::string("4-4 steger: ") + st.message;
            return out;
        }
        if (!st.d_centerPoints || st.d_centerPoints->empty() ||
            st.totalPointCount == 0) {
            out.message = "no ridge points (tube skipped)";
            return out;
        }
        cv::Mat hpts, hids;
        st.d_centerPoints->download(hpts, im.stream);
        st.d_line_ids->download(hids, im.stream);
        im.stream.waitForCompletion();
        if (hpts.empty()) {
            out.message = "no downloaded points (tube skipped)";
            return out;
        }
        out.points.assign(hpts.begin<cv::Point2f>(), hpts.end<cv::Point2f>());
        out.labels.assign(hids.begin<int>(), hids.end<int>());
        return out;
    }

    // 本地等价实现（R6批3 起为 Local 参照臂：CPU 双精度、不依赖 GPU 算子）：
    // 标签掩膜下载到 host，在连通域包围盒（外扩核半径）上做同数学提取。
    cv::Mat hLabel;
    lb.d_labeledMask->download(hLabel, im.stream);
    im.stream.waitForCompletion();
    if (hLabel.empty()) {
        out.message = "no downloaded label mask (tube skipped)";
        return out;
    }
    const int pad = std::max(3, (int)std::ceil(im.cfg.stegerSigma * 3.5f)) + 1;
    std::vector<cv::Rect> rois;
    rois.reserve(cc.components.size());
    for (const auto& cs : cc.components) {
        cv::Rect r(cs.boundingBoxX - pad, cs.boundingBoxY - pad,
                   cs.boundingBoxWidth + 2 * pad, cs.boundingBoxHeight + 2 * pad);
        rois.push_back(r & cv::Rect(0, 0, gray.cols, gray.rows));
    }
    LaserFramePoints local = stegerLocal(gray, hLabel, rois, im.cfg);
    if (!local.ok) {
        out.ok = false;
        out.message = std::string("4-4 stegerLocal: ") + local.message;
        return out;
    }
    out.points = std::move(local.points);
    out.labels = std::move(local.labels);
    if (out.points.empty()) out.message = "no ridge points (tube skipped)";
    return out;
}

// ===========================================================================
// L2 后段：4-5 undistort → 4-6 epipolar_interp → 4-7 laser_match → 4-8 reconstruct
// ===========================================================================
struct LaserBackend::Impl {
    LaserStereoParams sp;
    LaserChainConfig cfg;
    double baseline = 0.0;
    double maxDisp = 0.0;

    std::unique_ptr<UndistortPointsCuda> und[2];
    // R6批3: 4-6 引擎双臂（Dual 默认=factory v3 主链 Labeled；Old=retired 逐对版）
    std::unique_ptr<EpipolarInterpDualCuda> epiDual[2];
    std::unique_ptr<LaserMatchCuda> match;
    std::unique_ptr<LaserReconstructCuda> recon;
    cv::cuda::Stream stream;
    bool warmed = false;

    Impl(const LaserStereoParams& s, const LaserChainConfig& c) : sp(s), cfg(c) {
        sp.validate();
        baseline = baselineMmFromP(sp.P1, sp.P2);
        maxDisp = maxDisparityFromDepth(sp.P1, sp.P2, cfg.depthMin);

        // 4-5：undistort 左右独立实例（K/D/R/P 各自）
        // 注：拷贝算子把 P(0,3) 当像素平移加进输出（u=fx·xr+cx+P03）——P 第 4 列
        // 属视差参数化（CALIB_ZERO_DISPARITY 基线项），方向映射中不得作像素平移
        // （P2 档实拍 uR≈237369px、视差 −235927px→全拒配；缺陷#2，见 M4 报告）。
        // 正确口径：传 P 时置零 (0,3)——矫正像素=P3×3·(R·x̂n)，视差 d=uL−uR 由
        // 双目射线几何自然产生（d=fx·B/Z），不依赖 P2(0,3)。
        cv::Mat P1u = sp.P1.clone();
        P1u.at<double>(0, 3) = 0.0;
        cv::Mat P2u = sp.P2.clone();
        P2u.at<double>(0, 3) = 0.0;
        UndistortPointsParams upL;
        upL.cameraMatrix = sp.K_L;
        upL.distCoeffs = sp.D_L;
        upL.R = sp.R1;
        upL.P = P1u;
        UndistortPointsParams upR;
        upR.cameraMatrix = sp.K_R;
        upR.distCoeffs = sp.D_R;
        upR.R = sp.R2;
        upR.P = P2u;
        und[0] = std::make_unique<UndistortPointsCuda>(upL);
        und[1] = std::make_unique<UndistortPointsCuda>(upR);

        // 4-6（R6批3）：Dual 默认（factory v3 主链 Labeled 模式；row_step 显式
        // 0.5 勿用 dual 默认 0.7）。window_offset 台架适配：kernel 要求 y_k 上下窗
        // （半径=window）都有点才插值——factory 产线点距<step 窗=step(-1 自动)够用；
        // 沙盒渲染线点距≈1.0px（偶跳 2.1），窗=0.5 时 ~90% 栅格行单侧空被拒
        // （engine-parity 实证 interp 617→82）——扩窗 1.5 覆盖最大点距 2.1/2。
        // max_x_diff=1.0 仍守门（x 跳变配对拒绝），线近直时插值精度不受影响。
        {
            EpipolarInterpDualParams ep;
            ep.epipolar_row_step = cfg.epipolarRowStep;
            ep.window_offset = 1.5f;  // 台架点距适配（产线 -1 自动口径见注）
            ep.mode = InterpMode::Labeled;  // 标定口径（同线插值＋线号透传）
            epiDual[0] = std::make_unique<EpipolarInterpDualCuda>(ep);
            epiDual[1] = std::make_unique<EpipolarInterpDualCuda>(ep);
        }

        // 4-7：视差窗运行时换算（A-02）——config 只给深度窗，不给视差窗
        LaserMatchParams mp;
        mp.epipolar_row_step = cfg.epipolarRowStep;
        mp.min_disparity = 0.0f;
        mp.max_disparity = static_cast<float>(maxDisp);
        match = std::make_unique<LaserMatchCuda>(mp);

        // 4-8：深度过滤窗 [depthMin,depthMax]（参数化，默认 [100,1000]mm）
        LaserReconstructParams rp;
        rp.minDepth = cfg.depthMin;
        rp.maxDepth = cfg.depthMax;
        recon = std::make_unique<LaserReconstructCuda>(rp);
    }

    void destroy() {
        if (recon) { recon->Destroy(); recon.reset(); }
        if (match) { match->Destroy(); match.reset(); }
        for (int s = 0; s < 2; ++s) {
            if (epiDual[s]) { epiDual[s]->Destroy(); epiDual[s].reset(); }
            if (und[s]) { und[s]->Destroy(); und[s].reset(); }
        }
    }
    ~Impl() { destroy(); }

    void lazyWarmup(int n) {
        if (warmed) return;
        n = std::max(n, 1024);
        und[0]->Warmup(n);
        und[1]->Warmup(n);
        if (epiDual[0]) { epiDual[0]->Warmup(n); epiDual[1]->Warmup(n); }
        match->Warmup(n, n);
        recon->Warmup(n);
        warmed = true;
    }
};

LaserBackend::LaserBackend(const LaserStereoParams& sp, const LaserChainConfig& cfg)
    : pImpl_(new Impl(sp, cfg)) {}
LaserBackend::~LaserBackend() = default;

void LaserBackend::Destroy() { pImpl_->destroy(); }
double LaserBackend::maxDisparity() const { return pImpl_->maxDisp; }
double LaserBackend::baselineMm() const { return pImpl_->baseline; }

PosePointSet LaserBackend::Reconstruct(const std::vector<cv::Point2f>& ptsL,
                                       const std::vector<cv::Point2f>& ptsR, int tubeId,
                                       TubeRebuildStats* stats) {
    PosePointSet out;
    Impl& im = *pImpl_;
    const bool dbg = stats && stats->dbg;  // 排障开关（清零前读取）
    if (stats) *stats = TubeRebuildStats{};
    if (stats) {
        stats->stegerL = static_cast<int>(ptsL.size());
        stats->stegerR = static_cast<int>(ptsR.size());
        stats->maxDisparityUsed = static_cast<float>(im.maxDisp);
    }
    if (ptsL.size() < 2 || ptsR.size() < 2) return out;  // 跳管（点不足）

    // 按 y 排序（近竖直线沿线序；4-6 相邻对假设）
    auto sorted = [](std::vector<cv::Point2f> v) {
        std::sort(v.begin(), v.end(), [](const cv::Point2f& a, const cv::Point2f& b) {
            return a.y < b.y;
        });
        return v;
    };
    const std::vector<cv::Point2f> L = sorted(ptsL), R = sorted(ptsR);

    cv::Mat hL(1, static_cast<int>(L.size()), CV_32FC2, const_cast<cv::Point2f*>(L.data()));
    cv::Mat hR(1, static_cast<int>(R.size()), CV_32FC2, const_cast<cv::Point2f*>(R.data()));
    cv::Mat idL(1, static_cast<int>(L.size()), CV_32SC1, cv::Scalar(tubeId));
    cv::Mat idR(1, static_cast<int>(R.size()), CV_32SC1, cv::Scalar(tubeId));

    cv::cuda::GpuMat dL, dR, dIdL, dIdR;
    dL.upload(hL, im.stream);
    dR.upload(hR, im.stream);
    dIdL.upload(idL, im.stream);
    dIdR.upload(idR, im.stream);
    im.stream.waitForCompletion();
    im.lazyWarmup(static_cast<int>(std::max(L.size(), R.size())));

    // 4-5 去畸变＋矫正（输出矫正系像素坐标，顺序/线号保持）
    auto uL = im.und[0]->Execute(dL, dIdL, im.stream);
    auto uR = im.und[1]->Execute(dR, dIdR, im.stream);
    if (!uL.success || !uR.success || !uL.d_rectifiedPoints || !uR.d_rectifiedPoints) {
        if (stats) stats->interpL = stats->interpR = -1;
        return out;
    }

    // 4-6 极线插值（R6批3 双臂：Dual Labeled 栅格 / Old 逐对；两臂 Result 同型）
    auto eL = im.epiDual[0]->Execute(*uL.d_rectifiedPoints, *uL.d_line_ids, im.stream);
    auto eR = im.epiDual[1]->Execute(*uR.d_rectifiedPoints, *uR.d_line_ids, im.stream);
    if (stats) {
        stats->interpL = eL.interpCount;
        stats->interpR = eR.interpCount;
    }
    if (!eL.success || !eR.success || eL.interpCount < 1 || eR.interpCount < 1)
        return out;  // 空插值→跳管

    // 4-7 匹配（hash join：row=round(y/0.5)＋线号；视差窗运行时换算已注入）
    auto m = im.match->Execute(*eL.d_interpPoints, *eL.d_interp_line_ids,
                               *eR.d_interpPoints, *eR.d_interp_line_ids, im.stream);
    if (!m.success) return out;
    if (stats) stats->matched = m.matchCount;
    if (m.matchCount == 0) {
        if (stats) {  // 诊断：双侧插值行栅格交集（H-C22 排障口径）
            cv::Mat hl, hr, hlid, hrid;
            eL.d_interpPoints->download(hl, im.stream);
            eR.d_interpPoints->download(hr, im.stream);
            eL.d_interp_line_ids->download(hlid, im.stream);
            eR.d_interp_line_ids->download(hrid, im.stream);
            im.stream.waitForCompletion();
            std::set<long long> rows;
            for (int i = 0; i < hl.cols; ++i)
                rows.insert(std::llround(hl.at<cv::Vec2f>(0, i)[1] * 2.0));
            int both = 0;
            for (int i = 0; i < hr.cols; ++i)
                if (rows.count(std::llround(hr.at<cv::Vec2f>(0, i)[1] * 2.0))) ++both;
            stats->rowOverlap = both;
            stats->interpL = hl.cols;
            stats->interpR = hr.cols;
            if (dbg) {
                for (int i = 0; i < 4; ++i) {
                    int j = std::min(i, hl.cols - 1), k = std::min(i, hr.cols - 1);
                    std::printf("   [backdbg] L(y=%.3f,x=%.1f,fid=%d) R(y=%.3f,x=%.1f,"
                                "fid=%d)\n",
                                hl.at<cv::Vec2f>(0, j)[1], hl.at<cv::Vec2f>(0, j)[0],
                                hlid.at<int>(0, j), hr.at<cv::Vec2f>(0, k)[1],
                                hr.at<cv::Vec2f>(0, k)[0], hrid.at<int>(0, k));
                }
            }
        }
        return out;  // 零匹配→跳管
    }

    // 视差账目（H-C22 点数守恒/旧窗对照口径；仅 stats 请求时下载）
    if (stats) {
        cv::Mat hmL, hmR;
        m.d_matched_left->download(hmL, im.stream);
        m.d_matched_right->download(hmR, im.stream);
        im.stream.waitForCompletion();
        float dmin = 1e30f, dmax = -1e30f;
        int legacy = 0;
        for (int i = 0; i < hmL.cols; ++i) {
            const float d = hmL.at<cv::Vec2f>(0, i)[0] - hmR.at<cv::Vec2f>(0, i)[0];
            dmin = std::min(dmin, d);
            dmax = std::max(dmax, d);
            if (d > 500.0f) ++legacy;  // 旧固定窗 [0,500]（laser_match_cuda.h 默认）
        }
        stats->disparityMin = dmin;
        stats->disparityMax = dmax;
        stats->legacyWindowDrop = legacy;
    }

    // 4-8 Q 三角化＋深度过滤窗（W≤0 由算子剔除）
    auto r = im.recon->Execute(*m.d_matched_left, *m.d_matched_right,
                               *m.d_matched_line_ids, im.sp.Q, im.stream);
    if (!r.success) {
        if (dbg) std::printf("   [backdbg] recon fail: %s\n", r.message.c_str());
        return out;
    }
    if (stats) stats->valid3d = r.validCount;
    if (r.validCount == 0) {
        if (dbg) {
            cv::Mat hmL, hmR;
            m.d_matched_left->download(hmL, im.stream);
            m.d_matched_right->download(hmR, im.stream);
            im.stream.waitForCompletion();
            float d0 = hmL.cols ? hmL.at<cv::Vec2f>(0, 0)[0] - hmR.at<cv::Vec2f>(0, 0)[0]
                                : 0.f;
            std::printf("   [backdbg] recon valid0 (input=%d): %s | d0=%.2f "
                        "Q11=%.1f Q14=%.6f Q15=%.3f → W=%.3f Z=%.1f minD=%.0f "
                        "maxD=%.0f\n",
                        r.totalInput, r.message.c_str(), d0, im.sp.Q.at<double>(2, 3),
                        im.sp.Q.at<double>(3, 2), im.sp.Q.at<double>(3, 3),
                        im.sp.Q.at<double>(3, 2) * d0 + im.sp.Q.at<double>(3, 3),
                        im.sp.Q.at<double>(2, 3) /
                            (im.sp.Q.at<double>(3, 2) * d0 + im.sp.Q.at<double>(3, 3)),
                        im.recon->GetParams().minDepth,
                        im.recon->GetParams().maxDepth);
        }
        return out;
    }

    cv::Mat h3, hid;
    r.d_points3d->download(h3, im.stream);
    r.d_valid_line_ids->download(hid, im.stream);
    im.stream.waitForCompletion();
    out.points3d.assign(h3.begin<cv::Vec3f>(), h3.end<cv::Vec3f>());
    out.lineIds.assign(hid.begin<int>(), hid.end<int>());
    return out;
}

}  // namespace laser
}  // namespace calib
