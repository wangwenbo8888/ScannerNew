/**
 * @file laser_extract_zg.cpp
 * @brief ZG 语义激光提取备选算子（laser_extract_zg）— 契约适配实现
 *
 * 结构（BUILD_CUDA=1）：五内核 CUDA 管线（laser_extract_zg_impl.cu，照
 * ZG 原版 LaserExtractGPU 结构：SearchCandidate→AdjustCounter→ConnectNbr→
 * GetLineHead→FitSubCenter）＋宿主 DecodeChains（与 CPU 路径同一份链解码/
 * 断线重连代码）→ 按 finishFlat（flat_center_impl.cu:521）语义填
 * StegerResult。CUDA 不可用/发射失败/JMW_ZGGPU=0 → 回退 CPU 五阶段串行
 * 核心（GpuMat D2H 下载→CPU 核心→H2D 上传）。
 *
 * 同步纪律：GPU 路径两次流同步（stats D2H 后——定 count/headCount；载荷
 * D2H 后——宿主随即解码）；上传后【不】再同步——StegerResult 视图别名
 * 本算子成员缓冲 dPts_/dIds_，下游内核与上传在同一 stream 上 FIFO 保序
 * （同 flat/steger 族"同实例二次 Execute 使首次结果视图失效"契约）。
 *
 * 输出缓冲：容量宽（kOutCap_＝maxCapacity，默认 250000＝原版 kOutCap）持久
 * 驻留（Warmup 或首次 Execute 惰性分配，Destroy 释放）——陈旧视图＝旧数据被
 * 覆写（族语义），绝不悬垂；逐帧只写/传 [0,N) 区段，hIds_ 全零只灌一次
 * （id 恒 0）。
 */

#include "laser_extract_zg.h"
#include "core/laser/laser_extract_zg/zg_extract_core.h"
#include "common/calib_logging.h"

#include <opencv2/core/cuda.hpp>
#if BUILD_CUDA
#include <opencv2/cudaarithm.hpp>  // cv::cuda::countNonZero（GPU 路径零点分叉判据）
#include "laser_extract_zg_pimpl.h"
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <utility>

namespace calib {

#if !BUILD_CUDA
// BUILD_CUDA=0：空壳 Impl（pImpl_ 仅保类形/unique_ptr 实例化完整，全路径走 CPU 核心）
struct ZgLaserExtractor::Impl {};
#endif

StegerResult ZgMakeResultShell(int n, int lineCount, int total, int cap,
                               const zgex::ZgDropStats& drops, bool maskEmpty) {
    const auto dropsMsg = [&drops] {
        return " pos:" + std::to_string(drops.pos)
             + " bright:" + std::to_string(drops.bright)
             + " dominance:" + std::to_string(drops.dominance)
             + " plateau:" + std::to_string(drops.plateau)
             + " shoulder:" + std::to_string(drops.shoulder)
             + " mask:" + std::to_string(drops.mask);
    };
    StegerResult r;
    r.success = true;
    r.totalPointCount = n;
    r.lineCount = n > 0 ? lineCount : 0;
    r.mergedCount = 0;   // 本算子无去重步骤
    if (n == 0) {
        // 零点分叉（finishFlat 口径）：Warning＝"掩膜空、无事可做"；
        // Degraded＝"有候选但被质量门弃光"。判据说明：drops 记账不可直接当
        // 判据——背景格（灰度 0）先落 bright 门、根本走不到 A1 掩膜门，
        // 全零掩膜下 drops = bright(背景) + mask(线格) 混账。故直接查掩膜
        // 本体（仅零点早退路径用到；显卡解码路径由掩膜非零计数内核给出）。
        // 视图保持空（d_centerPoints／d_line_ids 为空指针）。
        if (drops.total() == 0 || maskEmpty) {
            r.qualityFlag = QualityFlag::Warning;
            r.message = "No laser points (mask all zero?)";
        } else {
            r.qualityFlag = QualityFlag::Degraded;
            r.message = "laser_extract_zg: all candidates dropped —"
                        + dropsMsg();
        }
        CALIB_LOG_DEBUG("{}", r.message);
        return r;
    }
    if (drops.total() > 0) {
        r.qualityFlag = QualityFlag::Degraded;
        r.message = "laser_extract_zg: dropped "
                    + std::to_string(drops.total()) + " candidates —"
                    + dropsMsg();
    } else {
        r.qualityFlag = QualityFlag::Normal;
        r.message = "Subpixel extraction successful";
    }
    if (total > cap)
        r.message += " (candidates " + std::to_string(total)
                     + " exceeded output cap " + std::to_string(cap)
                     + " — truncated)";
    CALIB_LOG_DEBUG("{}", r.message);
    return r;
}

// ============================================================================
// ZgLaserParams
// ============================================================================

void ZgLaserParams::validate() const {
    if (deviceId < 0)
        throw std::invalid_argument("ZgLaserParams::deviceId must be >= 0");
    // 【A6】可数同亮邻居上限＝±5 窗 → 10；出界拒载（core 侧另有 [1,10] 夹取
    // 兜底，这里硬拒是配置层口径——deviceId 同款）
    if (plateauMaxEq < 1 || plateauMaxEq > 10)
        throw std::invalid_argument(
            "ZgLaserParams::plateauMaxEq must be in [1,10] (equal-neighbour "
            "count over the +-5 window tops out at 10)");
    // ratio 不设硬界：ScanMargin 兜底夹取 [0,1]（NaN→margin 10），语义同核心
    // ——【A8·261122】16 键值域（plan Task 12 表；core 侧不夹取——配置层硬拒）
    if (lowThreshold < 0)
        throw std::invalid_argument("ZgLaserParams::lowThreshold must be >= 0");
    if (!(blurWidth == 0 || (blurWidth >= 3 && blurWidth <= 30)))
        throw std::invalid_argument(
            "ZgLaserParams::blurWidth must be 0 (auto ladder by image width) "
            "or in [3,30]");
    if (marginFloor < 1)
        throw std::invalid_argument("ZgLaserParams::marginFloor must be >= 1");
    if (satPlateauCap < 3 || satPlateauCap > 24)
        throw std::invalid_argument("ZgLaserParams::satPlateauCap must be in [3,24]");
    if (satShoulderDist < 1 || satShoulderDist > 8)
        throw std::invalid_argument("ZgLaserParams::satShoulderDist must be in [1,8]");
    if (satShoulderGate < 1 || satShoulderGate > 60)
        throw std::invalid_argument("ZgLaserParams::satShoulderGate must be in [1,60]");
    if (satDedupDx < 0 || satDedupDx > 10)
        throw std::invalid_argument(
            "ZgLaserParams::satDedupDx must be in [0,10] (0 = no dedup)");
    if (reconnectWindow < 1 || reconnectWindow > 20)
        throw std::invalid_argument("ZgLaserParams::reconnectWindow must be in [1,20]");
    for (int v : reconnectGapLadder)
        if (v < 1 || v > 50)
            throw std::invalid_argument(
                "ZgLaserParams::reconnectGapLadder entries must be in [1,50]");
    if (!(reconnectCosGate > 0.0 && reconnectCosGate <= 1.0))
        throw std::invalid_argument("ZgLaserParams::reconnectCosGate must be in (0,1]");
    if (linkDx < 1 || linkDx > 20)
        throw std::invalid_argument("ZgLaserParams::linkDx must be in [1,20]");
    if (minChainPoints < 2 || minChainPoints > 8)
        throw std::invalid_argument("ZgLaserParams::minChainPoints must be in [2,8]");
    if (satScanLimit < 0 || satScanLimit > 8)
        throw std::invalid_argument("ZgLaserParams::satScanLimit must be in [0,8]");
    if (fitWindow < 4 || fitWindow > 6)
        throw std::invalid_argument(
            "ZgLaserParams::fitWindow must be in [4,6] (>4 has no behavioural "
            "difference: the 15-tap fit grid only consumes taps up to +-4)");
    if (!(decayFactor > 0.0 && decayFactor <= 1.0))
        throw std::invalid_argument("ZgLaserParams::decayFactor must be in (0,1]");
    if (maxCapacity < 10000 || maxCapacity > 1000000)
        throw std::invalid_argument(
            "ZgLaserParams::maxCapacity must be in [10000,1000000] "
            "(ZgPointRec child field is 20 bits)");
}

nlohmann::json ZgLaserParams::toJson() const {
    return {
        {"ratio", ratio},
        {"useMask", useMask},
        {"plateauMaxEq", plateauMaxEq},
        {"wideSaturation", wideSaturation},
        {"deviceId", deviceId},
        {"lowThreshold", lowThreshold},
        {"blurWidth", blurWidth},
        {"marginFloor", marginFloor},
        {"satPlateauCap", satPlateauCap},
        {"satShoulderDist", satShoulderDist},
        {"satShoulderGate", satShoulderGate},
        {"satDedupDx", satDedupDx},
        {"reconnectWindow", reconnectWindow},
        {"reconnectGapLadder", reconnectGapLadder},
        {"reconnectCosGate", reconnectCosGate},
        {"linkDx", linkDx},
        {"minChainPoints", minChainPoints},
        {"satScanLimit", satScanLimit},
        {"fitWindow", fitWindow},
        {"decayFactor", decayFactor},
        {"maxCapacity", maxCapacity}
    };
}

ZgLaserParams ZgLaserParams::fromJson(const nlohmann::json& j) {
    ZgLaserParams p;
    if (j.contains("ratio")) p.ratio = j.at("ratio").get<double>();
    if (j.contains("useMask")) p.useMask = j.at("useMask").get<bool>();
    if (j.contains("plateauMaxEq")) p.plateauMaxEq = j.at("plateauMaxEq").get<int>();
    if (j.contains("wideSaturation")) p.wideSaturation = j.at("wideSaturation").get<bool>();
    if (j.contains("deviceId")) p.deviceId = j.at("deviceId").get<int>();
    // 【A8】16 键（缺键=默认）
    if (j.contains("lowThreshold")) p.lowThreshold = j.at("lowThreshold").get<int>();
    if (j.contains("blurWidth")) p.blurWidth = j.at("blurWidth").get<int>();
    if (j.contains("marginFloor")) p.marginFloor = j.at("marginFloor").get<int>();
    if (j.contains("satPlateauCap")) p.satPlateauCap = j.at("satPlateauCap").get<int>();
    if (j.contains("satShoulderDist")) p.satShoulderDist = j.at("satShoulderDist").get<int>();
    if (j.contains("satShoulderGate")) p.satShoulderGate = j.at("satShoulderGate").get<int>();
    if (j.contains("satDedupDx")) p.satDedupDx = j.at("satDedupDx").get<int>();
    if (j.contains("reconnectWindow")) p.reconnectWindow = j.at("reconnectWindow").get<int>();
    if (j.contains("reconnectGapLadder")) {
        const auto& lad = j.at("reconnectGapLadder");
        if (!lad.is_array() || lad.size() != 6)
            throw std::invalid_argument(
                "ZgLaserParams::reconnectGapLadder must be an array of 6 ints");
        for (int i = 0; i < 6; ++i)
            p.reconnectGapLadder[size_t(i)] = lad[size_t(i)].get<int>();
    }
    if (j.contains("reconnectCosGate")) p.reconnectCosGate = j.at("reconnectCosGate").get<double>();
    if (j.contains("linkDx")) p.linkDx = j.at("linkDx").get<int>();
    if (j.contains("minChainPoints")) p.minChainPoints = j.at("minChainPoints").get<int>();
    if (j.contains("satScanLimit")) p.satScanLimit = j.at("satScanLimit").get<int>();
    if (j.contains("fitWindow")) p.fitWindow = j.at("fitWindow").get<int>();
    if (j.contains("decayFactor")) p.decayFactor = j.at("decayFactor").get<double>();
    if (j.contains("maxCapacity")) p.maxCapacity = j.at("maxCapacity").get<int>();
    p.validate();
    return p;
}

// —— 适配器→核心参数映射（命名赋值逐字段，与两结构体声明顺序解耦；GPU/CPU
//    两路径共用同一映射）——
static zgex::ZgCoreParams mapCoreParams(const ZgLaserParams& params) {
    zgex::ZgCoreParams zp;
    // 既有 5 键
    zp.ratio = params.ratio;
    zp.useMask = params.useMask;
    zp.deviceId = params.deviceId;
    zp.plateauMaxEq = params.plateauMaxEq;
    zp.wideSaturation = params.wideSaturation;
    // 粗找（阶段二）
    zp.lowThreshold = params.lowThreshold;
    zp.blurWidth = params.blurWidth;
    zp.marginFloor = params.marginFloor;
    // 宽饱和分支（阶段二·A7）
    zp.satPlateauCap = params.satPlateauCap;
    zp.satShoulderDist = params.satShoulderDist;
    zp.satShoulderGate = params.satShoulderGate;
    zp.satDedupDx = params.satDedupDx;
    // 连链/线头（阶段三/四）
    zp.linkDx = params.linkDx;
    zp.minChainPoints = params.minChainPoints;
    // 亚像素（阶段五）
    zp.satScanLimit = params.satScanLimit;
    zp.fitWindow = params.fitWindow;
    zp.decayFactor = params.decayFactor;
    // 解码/重连（阶段六/七）＋容量
    zp.reconnectWindow = params.reconnectWindow;
    zp.reconnectGapLadder = params.reconnectGapLadder;
    zp.reconnectCosGate = params.reconnectCosGate;
    zp.maxCapacity = params.maxCapacity;
    return zp;
}

// ============================================================================
// ZgLaserExtractor
// ============================================================================

ZgLaserExtractor::ZgLaserExtractor(const ZgLaserParams& params)
    : params_(params), kOutCap_(params.maxCapacity)
#if BUILD_CUDA
    , pImpl_(std::make_unique<Impl>(params))
#endif
{
    params_.validate();
    // 【A8·261122 审查】全 21 键进日志（toJson dump）——调试可见性即 A8 主旨
    CALIB_LOG_INFO("ZgLaserExtractor initialized; params: {} (kOutCap={})",
                   params_.toJson().dump(), kOutCap_);
}

ZgLaserExtractor::~ZgLaserExtractor() = default;

StegerResult ZgLaserExtractor::Execute(const cv::cuda::GpuMat& d_grayImage,
                                       const cv::cuda::GpuMat& d_mask,
                                       cv::cuda::Stream& stream) {
    return Execute(d_grayImage, d_mask, stream, GroupMode::Flat);
}

StegerResult ZgLaserExtractor::Execute(const cv::cuda::GpuMat& d_grayImage,
                                       const cv::cuda::GpuMat& d_mask,
                                       cv::cuda::Stream& stream,
                                       GroupMode groupMode) {
    CALIB_LOG_DEBUG("Execute(groupMode={}) called: gray={}x{} type={}, mask={}x{} type={}",
                    static_cast<int>(groupMode), d_grayImage.cols, d_grayImage.rows,
                    d_grayImage.type(), d_mask.cols, d_mask.rows, d_mask.type());
    StegerResult result;
    if (groupMode != GroupMode::Flat) {
        result.success = false;
        result.message = "ZgLaserExtractor: ByLabel unsupported";
        return result;
    }
    if (d_grayImage.empty() || d_grayImage.type() != CV_8UC1) {
        result.success = false;
        result.message = "Gray image must be CV_8UC1";
        return result;
    }
    // 【12 位打包防线】ZgPointRec y/x 各占低 12 位——宽/高 ≥4096 越界（核心
    // 的 assert 仅 Debug 生效，Release 下静默错包——装载前硬拒）
    if (d_grayImage.cols >= 4096 || d_grayImage.rows >= 4096) {
        result.success = false;
        result.message =
            "Image too large: ZgPointRec 12-bit packing requires cols/rows < 4096";
        return result;
    }
    const bool useMask = params_.useMask;
    if (useMask) {
        if (d_mask.empty() || d_mask.type() != CV_8UC1) {
            result.success = false;
            result.message = "Mask must be CV_8UC1";
            return result;
        }
        // 掩膜与灰度同尺寸（核心按灰度坐标读掩膜——尺寸不符＝越界读，硬拒）
        if (d_mask.cols != d_grayImage.cols || d_mask.rows != d_grayImage.rows) {
            result.success = false;
            result.message = "Gray image and mask size mismatch";
            return result;
        }
    }

    // —— 平铺收尾（GPU/CPU 两路径共用）：lines → 容量截断 → 持久缓冲上传
    //    → StegerResult（finishFlat 语义）——
    const auto finishLines = [&](const ZgLineList& lines,
                                 const zgex::ZgDropStats& drops,
                                 bool maskEmpty) -> StegerResult {
        // —— 平铺（x=subX 亚像素, y=整数行；超 kOutCap_ 截断）——
        size_t totalPts = 0;
        for (const auto& L : lines) totalPts += L.size();
        const int N = static_cast<int>(std::min<size_t>(totalPts,
                                                        static_cast<size_t>(kOutCap_)));
        // 结果壳（点数／线数／质量标志／消息）——与显卡解码收尾共用同一函数
        StegerResult r = ZgMakeResultShell(N, static_cast<int>(lines.size()),
                                           static_cast<int>(totalPts), kOutCap_, drops,
                                           maskEmpty);
        if (N == 0) return r;   // 壳已置空视图并定 Warning／Degraded（规则见 ZgMakeResultShell）

        // —— 容量宽持久输出缓冲（flat/steger 族口径）：一次分配（Warmup 或
        //    首次 Execute 惰性建），逐帧只写/传 [0,N)。陈旧视图＝旧数据被覆写
        //    （族语义）而非悬垂；hIds_ 全零只灌一次（id 恒 0——Flat 单标签）。
        if (dPts_.cols != kOutCap_) {
            hPts_.create(1, kOutCap_, CV_32FC2);
            hIds_.create(1, kOutCap_, CV_32SC1);
            hIds_.setTo(cv::Scalar(0));
            dPts_.create(1, kOutCap_, CV_32FC2);
            dIds_.create(1, kOutCap_, CV_32SC1);
        }
        // —— 平铺（规则见 zgex::FlattenLines——与显卡解码对拍参照同一份代码；
        //    N 已按容量截断，此处不会再截断）——
        std::vector<zgex::ZgOutPoint> flat;
        (void)zgex::FlattenLines(lines, static_cast<size_t>(N), flat);
        auto* outPt = hPts_.ptr<cv::Point2f>();
        for (size_t k = 0; k < flat.size(); ++k)
            outPt[k] = cv::Point2f(flat[k].x, flat[k].y);

        // —— H2D 上传【仅用过区段】（stream 亲和，不再同步：下游同流 FIFO 消费
        //    视图）。colRange 视图共享底层缓冲；upload 对同尺寸视图内部 create
        //    直通（按 src.step 走 memcpy2D），写入的是持久缓冲 [0,N) 段 ——
        dPts_.colRange(0, N).upload(hPts_.colRange(0, N), stream);
        dIds_.colRange(0, N).upload(hIds_.colRange(0, N), stream);

        r.d_centerPoints = std::make_shared<cv::cuda::GpuMat>(
            dPts_, cv::Rect(0, 0, N, 1));
        r.d_line_ids = std::make_shared<cv::cuda::GpuMat>(
            dIds_, cv::Rect(0, 0, N, 1));

        CALIB_LOG_DEBUG("{}", r.message);

        if (collectHost_) r.centerPoints[0].assign(outPt, outPt + N);
        return r;
    };

#if BUILD_CUDA
    // —— CUDA 五内核路径（默认；JMW_ZGGPU=0 或 CUDA 故障 → 下方 CPU 回退）——
    // 【诊断】JMW_ZGTRACE=1：路由确认＋Extract/finishLines 分段壁钟
    static const bool zgTrace_ = (getenv("JMW_ZGTRACE") != nullptr);
    const auto zgMs = [](std::chrono::steady_clock::duration d) {
        return std::chrono::duration<double, std::milli>(d).count();
    };
    // 【261126】显卡解码路径（默认；JMW_ZGDECODE 非 host）：K1~K5＋链解码 D1~D5
    // 一次提交，等一次流同步后收尾——提取步内部不再有「统计回传／载荷回传」两次
    // 同步与处理器解码。
    bool tryHostDecode = pImpl_ && pImpl_->hostDecode();
    if (pImpl_ && pImpl_->enabled() && !tryHostDecode) {
        const auto zgT0 = std::chrono::steady_clock::now();
        if (zgTrace_)
            std::printf("[ZGTRACE] Execute: GPU path entered, chain decode on device (gray %dx%d)\n",
                        d_grayImage.cols, d_grayImage.rows);
        StegerResult r = pImpl_->Submit(d_grayImage, d_mask, useMask, stream,
                                        mapCoreParams(params_));
        const auto zgTS = std::chrono::steady_clock::now();
        if (r.success) {
            deferredPending_ = true;
            stream.waitForCompletion();
            const auto zgTW = std::chrono::steady_clock::now();
            FinishDeferred(r);
            if (zgTrace_) {
                const auto zgT1 = std::chrono::steady_clock::now();
                std::printf("[ZGTRACE] submit=%.3f wait=%.3f finish=%.3f total=%.3f ms"
                            " lines=%d pts=%d\n",
                            zgMs(zgTS - zgT0), zgMs(zgTW - zgTS), zgMs(zgT1 - zgTW),
                            zgMs(zgT1 - zgT0), r.lineCount, r.totalPointCount);
            }
            return r;
        }
        deferredPending_ = false;
        tryHostDecode = true;
        CALIB_LOG_WARN("laser_extract_zg GPU chain-decode submit failed; falling back to host decode");
    }
    // 【原路径】宿主解码：K1~K5 → 统计回传＋同步 → 载荷回传＋同步 → 处理器
    // DecodeChains → 平铺上传（JMW_ZGDECODE=host，或上面提交失败的退路）
    if (pImpl_ && pImpl_->enabled() && tryHostDecode) {
        const auto zgT0 = std::chrono::steady_clock::now();
        if (zgTrace_)
            std::printf("[ZGTRACE] Execute: host-decode path entered (gray %dx%d)\n",
                        d_grayImage.cols, d_grayImage.rows);
        const zgex::ZgCoreParams zp = mapCoreParams(params_);
        zgex::ZgDropStats drops;
        auto lines = pImpl_->Extract(d_grayImage, d_mask, useMask, stream, zp, drops);
        const auto zgT1 = std::chrono::steady_clock::now();
        if (lines) {
            // 261212 同 FinishDeferred 根治：避免无流 cv::cuda::countNonZero 冲撞 CUDA Graph 捕获
            const bool maskEmpty =
                (lines->empty() && useMask && !d_mask.empty()
                 && drops.dominance == 0 && drops.plateau == 0 && drops.shoulder == 0);
            StegerResult r = finishLines(*lines, drops, maskEmpty);
            if (zgTrace_) {
                const auto zgT2 = std::chrono::steady_clock::now();
                const auto ms = [](auto d) {
                    return std::chrono::duration<double, std::milli>(d).count();
                };
                std::printf("[ZGTRACE] extract=%.3f finish=%.3f total=%.3f ms"
                            " lines=%zu pts=%d\n",
                            ms(zgT1 - zgT0), ms(zgT2 - zgT1), ms(zgT2 - zgT0),
                            lines->size(), r.totalPointCount);
            }
            return r;
        }
        CALIB_LOG_WARN("laser_extract_zg CUDA path failed; falling back to CPU core");
    }
#endif

    // —— CPU 核心：五阶段（SearchCandidate→ConnectNbr→GetLineHeads→
    //    FitSubCenter→DecodeChains）。【A8】适配器→核心参数透传见
    //    mapCoreParams（GPU/CPU 共用同一映射）。
#if BUILD_CUDA
    if (zgTrace_)
        std::printf("[ZGTRACE] Execute: CPU fallback path taken\n");
#endif
    const zgex::ZgCoreParams zp = mapCoreParams(params_);
    d_grayImage.download(hGray_, stream);
    if (useMask) d_mask.download(hMask_, stream);
    stream.waitForCompletion();

    const uint8_t* maskPtr = useMask ? hMask_.data : nullptr;
    const size_t maskStride = useMask ? hMask_.step : 0;
    zgex::ZgDropStats drops;
    const auto lines = zgex::ExtractLaserCore(hGray_.data, hGray_.cols, hGray_.rows,
                                              hGray_.step, maskPtr, maskStride, zp,
                                              drops);

    bool maskEmpty = false;
    if (lines.empty() && useMask)
        maskEmpty = cv::countNonZero(hMask_) == 0;
    return finishLines(lines, drops, maskEmpty);
}

void ZgLaserExtractor::Destroy() {
    CALIB_LOG_INFO("Destroy() called");
#if BUILD_CUDA
    if (pImpl_) pImpl_->Destroy();
#endif
    hGray_.release();
    hMask_.release();
    hPts_.release();
    hIds_.release();
    dPts_.release();
    dIds_.release();
}

void ZgLaserExtractor::Warmup(int rows, int cols) {
    CALIB_LOG_INFO("Warmup() called: rows={}, cols={}", rows, cols);
    hGray_.create(rows, cols, CV_8UC1);
    hMask_.create(rows, cols, CV_8UC1);
    // 容量宽持久输出缓冲（跨帧复用、跨 Execute 驻留，Destroy 才释放）；
    // hIds_ 全零只灌一次（id 恒 0，后续仅上传不重灌）。容量＝kOutCap_
    //（构造/SetParams 取 maxCapacity，A8）
    hPts_.create(1, kOutCap_, CV_32FC2);
    hIds_.create(1, kOutCap_, CV_32SC1);
    hIds_.setTo(cv::Scalar(0));
    dPts_.create(1, kOutCap_, CV_32FC2);
    dIds_.create(1, kOutCap_, CV_32SC1);
#if BUILD_CUDA
    if (pImpl_) pImpl_->Warmup(rows, cols);
#endif
    CALIB_LOG_INFO("Warmup() completed");
}

void ZgLaserExtractor::SetParams(const ZgLaserParams& params) {
    // 【A8·261122 审查】全 21 键进日志（toJson dump）
    CALIB_LOG_INFO("SetParams(); params: {}", params.toJson().dump());
    params.validate();
    params_ = params;
#if BUILD_CUDA
    if (pImpl_) pImpl_->SetParams(params);
#endif
    // 【A8】容量随 maxCapacity 更新（值不变＝零变化）。容量变更后首次
    // Execute/Warmup 重建持久缓冲，旧 StegerResult 视图随之失效（族契约
    // 本就以"下次 Execute 失效"为准；重建路径同步语义故无 UAF）。
    kOutCap_ = params.maxCapacity;
}

const ZgLaserParams& ZgLaserExtractor::GetParams() const {
    return params_;
}

void ZgLaserExtractor::SetCollectHostPoints(bool collect) {
    collectHost_ = collect;
}

// ============================================================================
// 【261126】提交后不等（与 flat_center 同名同义）
// ============================================================================

bool ZgLaserExtractor::DeferredAvailable() const {
#if BUILD_CUDA
    return pImpl_ && pImpl_->enabled() && !pImpl_->hostDecode();
#else
    return false;
#endif
}

StegerResult ZgLaserExtractor::ExecuteDeferred(const cv::cuda::GpuMat& d_grayImage,
                                               const cv::cuda::GpuMat& d_mask,
                                               cv::cuda::Stream& stream) {
    deferredPending_ = false;
#if BUILD_CUDA
    static const bool zgTrace = (getenv("JMW_ZGTRACE") != nullptr);
    if (pImpl_ && pImpl_->enabled() && !pImpl_->hostDecode()) {
        const auto t0 = std::chrono::steady_clock::now();
        StegerResult r = pImpl_->Submit(d_grayImage, d_mask, params_.useMask, stream,
                                        mapCoreParams(params_));
        if (r.success) {
            deferredPending_ = true;
            if (zgTrace)
                std::printf("[ZGTRACE] deferred submit=%.3f ms (no wait)\n",
                            std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t0).count());
            return r;
        }
        CALIB_LOG_WARN("laser_extract_zg GPU chain-decode submit failed; "
                       "ExecuteDeferred falls back to synchronous path");
    }
#endif
    // 不能不等：同步路径——结果已完成，随后的 FinishDeferred 空转
    return Execute(d_grayImage, d_mask, stream, GroupMode::Flat);
}

void ZgLaserExtractor::FinishDeferred(StegerResult& result) {
    if (!deferredPending_) return;   // 同步路径产出的结果（或已收尾）：空转
    deferredPending_ = false;
#if BUILD_CUDA
    static const bool zgTrace = (getenv("JMW_ZGTRACE") != nullptr);
    const auto t0 = std::chrono::steady_clock::now();
    if (pImpl_) pImpl_->Finish(result, collectHost_);
    if (zgTrace)
        std::printf("[ZGTRACE] deferred finish=%.3f ms lines=%d pts=%d\n",
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count(),
                    result.lineCount, result.totalPointCount);
#else
    (void)result;
#endif
}

const int* ZgLaserExtractor::GetDeviceCountPtr() const {
#if BUILD_CUDA
    return pImpl_ ? pImpl_->deviceCountPtr() : nullptr;
#else
    return nullptr;
#endif
}

OperatorInfo getZgLaserInfo() {
    // 五内核 CUDA 管线＋宿主链解码 → Hybrid（宿主解码段不可忽略；纯 CPU 回
    // 退路径同源）——语义与既有登记保持一致（OperatorType::Hybrid）
    return OperatorInfo{"ZgLaserExtractor", SCANNER_VERSION_MAJOR,
                        SCANNER_VERSION_MINOR, OperatorType::Hybrid};
}

}  // namespace calib
