/**
 * @file laser_markingpoint_mask_separation_cuda.h
 * @brief 激光线与标记点掩膜分离算子 - 公开头文件（纯 C++，不暴露 CUDA 类型）
 * 功能：同帧掩膜分离——激光线（细，真实宽 4-7px）与标记点（宽，真实 ~35px）
 * 按宽度域分离，两路二值掩膜输出。
 *
 * 算法流程（细激光形态 v2，2026-10-04 重设计）：
 * 1. 5x5 高斯＋二值化（threshold；261201 起可按帧自适应——params.adaptive，见 adaptive_threshold.h）
 * 2. 腐蚀(noiseErodeSize)：去小噪点，得全量结构图 X（各结构 -1px/边）
 * 3. 腐蚀(laserKillSize) → 融合[膨胀(kill+2)+减法]：
 *    laserRaw = X − 还原幸存者（激光线死透落入）；survivor = 标记点+中/大噪点
 *    （还原核=kill+2 恰好补平第 2 步的 -2px，第 4 步阈值语义 = 真实宽度）
 * 4. 腐蚀(markerKillSize) → 融合[膨胀(kill+2)+减法]：
 *    markingRaw = survivor − 还原幸存者（标记点死透落入）；大噪点幸存 → 丢弃
 * 5. 边缘保留膨胀：laser = dilate(laserEdgeDilateSize)、
 *    marking = dilate(markingEdgeDilateSize)（供下游亚像素边缘提取）
 *
 * 减法 = top-hat（掩膜 − 膨胀(腐蚀(掩膜))）：还原膨胀是必要组成，
 * 纯腐蚀相减会残留幸存者边缘环污染输出。
 */

#pragma once


#include <opencv2/core.hpp>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>
#include <memory>
#include "common/calib_types.h"
#include "common/scanner_api.h"
#include "common/version.h"
#include "common/adaptive_threshold.h"   // 261201 自适应阈值（主机/设备共用定义）

namespace cv { namespace cuda { class GpuMat; class Stream; } }

namespace calib {


struct WarmupConfig;

/**
 * @brief 激光线与标记点掩膜分离参数
 */
struct LaserMarkingSeparationParams {
    int threshold = 80;              ///< 二值化阈值 [0,255]（高斯平滑后灰度标度）

    int noiseErodeSize = 3;          ///< 去小噪点腐蚀核（杀真宽 < 本值）
    int laserKillSize = 9;           ///< 杀激光线腐蚀核（激光真实 4-7px）
    int markerKillSize = 37;         ///< 杀标记点腐蚀核（标记点真实 ~35px，余量 2px；
                                     ///<  >=37px 结构视为大噪点丢弃）

    int laserEdgeDilateSize = 9;     ///< 激光掩膜边缘保留膨胀（净外扩 ~3px/边）
    int markingEdgeDilateSize = 7;   ///< 标记点掩膜边缘保留膨胀（净外扩 ~3px/边）

    int kernelShape = 1;             ///< 0=方形核 1=圆形磁盘核（默认圆形——圆斑宽度
                                     ///<  语义精确：杀/留判定＝结构宽 vs 核宽；方形核对
                                     ///<  圆斑实际杀宽＝核宽×√2，分档语义畸变）

    /// 调试开关：结果额外携带分步中间掩膜（GPU 克隆；生产保持 false）
    bool dumpAllSteps = false;

    /// 261201 自适应阈值（设计 docs/plans/2026-12-01-激光分离阈值自适应-design.md；261202 人工决定默认开）：
    /// enabled=true（默认）＝每帧在设备端按「定点高斯子采样直方图 → P50/P85/P99.9 → 公式 → 平滑」算 T
    /// （2×2 子采样，全 GPU 无主机回读，+2 个图节点），二值化核读设备端 T；fixed threshold 此时仅作回退。
    /// enabled=false ＝第①步用固定 threshold，行为与改前逐位一致、零额外开销。
    /// 亮背景不再因降阈丢线、暗线不再被固定值切掉；标定链 CPU 孪生同源（逐位同 T）。
    AdaptiveThresholdParams adaptive;

    void validate() const {
        if (threshold < 0 || threshold > 255)
            throw std::invalid_argument(
                "LaserMarkingSeparationParams::threshold must be [0, 255], got "
                + std::to_string(threshold));
        adaptive.validate();
        constexpr int kMaxKernel = 63;   // CUDA kernel 模板上限 KHALF=31
        auto checkKernel = [&](int v, const char* name) {
            if (v < 1 || v % 2 == 0 || v > kMaxKernel)
                throw std::invalid_argument(
                    std::string("LaserMarkingSeparationParams::") + name
                    + " must be positive odd <= 63, got " + std::to_string(v));
        };
        checkKernel(noiseErodeSize, "noiseErodeSize");
        // laserKill/markerKill 内部还原核 = +2，不得超模板上限 → 上限 61
        auto checkKill = [&](int v, const char* name) {
            if (v < 1 || v % 2 == 0 || v > 61)
                throw std::invalid_argument(
                    std::string("LaserMarkingSeparationParams::") + name
                    + " must be positive odd <= 61 (restore kernel = +2 vs "
                      "template limit 63), got " + std::to_string(v));
        };
        checkKill(laserKillSize, "laserKillSize");
        checkKill(markerKillSize, "markerKillSize");
        checkKernel(laserEdgeDilateSize, "laserEdgeDilateSize");
        checkKernel(markingEdgeDilateSize, "markingEdgeDilateSize");
        if (kernelShape != 0 && kernelShape != 1)
            throw std::invalid_argument(
                "LaserMarkingSeparationParams::kernelShape must be 0 or 1, got "
                + std::to_string(kernelShape));
        // 注：laserKill 允许 <= noiseErode（laserKill 作用在 ② 压过的域上，
        // 原始宽度激光带 = [noiseErode, laserKill + noiseErode - 1)——下限抬升式
        // 编码合法，如 ②=7/③=5 ＝ 原始带宽 [7,11)）
        if (markerKillSize <= laserKillSize)
            throw std::invalid_argument(
                "LaserMarkingSeparationParams::markerKillSize must be > "
                "laserKillSize");
    }

    nlohmann::json toJson() const {
        nlohmann::json j = {
            {"threshold", threshold},
            {"noiseErodeSize", noiseErodeSize},
            {"laserKillSize", laserKillSize},
            {"markerKillSize", markerKillSize},
            {"laserEdgeDilateSize", laserEdgeDilateSize},
            {"markingEdgeDilateSize", markingEdgeDilateSize},
            {"kernelShape", kernelShape},
            {"dumpAllSteps", dumpAllSteps}
        };
        // 自适应阈值键与本节点平铺（adaptiveThreshold/adaptiveK/…），与 fivechain_operators.json 风格一致
        const nlohmann::json a = adaptive.toJson();
        for (auto it = a.begin(); it != a.end(); ++it) j[it.key()] = it.value();
        return j;
    }

    static LaserMarkingSeparationParams fromJson(const nlohmann::json& j) {
        LaserMarkingSeparationParams p;
        if (j.contains("threshold"))              p.threshold              = j.at("threshold").get<int>();
        if (j.contains("noiseErodeSize"))         p.noiseErodeSize         = j.at("noiseErodeSize").get<int>();
        if (j.contains("laserKillSize"))          p.laserKillSize          = j.at("laserKillSize").get<int>();
        if (j.contains("markerKillSize"))         p.markerKillSize         = j.at("markerKillSize").get<int>();
        if (j.contains("laserEdgeDilateSize"))    p.laserEdgeDilateSize    = j.at("laserEdgeDilateSize").get<int>();
        if (j.contains("markingEdgeDilateSize"))  p.markingEdgeDilateSize  = j.at("markingEdgeDilateSize").get<int>();
        if (j.contains("kernelShape"))            p.kernelShape            = j.at("kernelShape").get<int>();
        if (j.contains("dumpAllSteps"))           p.dumpAllSteps           = j.at("dumpAllSteps").get<bool>();
        p.adaptive = AdaptiveThresholdParams::fromJson(j);   // 缺键＝默认（261202 起 enabled=true；261206 勘误：原注「enabled=false」是 261201 初版口径）
        p.validate();
        return p;
    }
};

/**
 * @brief 激光线与标记点掩膜分离结果
 */
struct MaskSeparationTimings {
    double step1_gaussian_threshold_ms = 0.0;
    double step2_noise_erode_ms = 0.0;
    double step3_laser_extract_ms = 0.0;    // 腐蚀 kill + 融合膨胀还原+减法
    double step4_marking_extract_ms = 0.0;  // 同上（标记点级）
    double step5_edge_dilate_ms = 0.0;      // 双掩膜边缘保留膨胀
    double total_pipeline_ms = 0.0;
    double upload_ms = 0.0;
};

struct LaserMarkingSeparationResult {
    bool success = false;
    std::string message;
    QualityFlag qualityFlag = QualityFlag::Normal;

    std::shared_ptr<cv::cuda::GpuMat> d_laserMask;       ///< 激光线掩膜
    std::shared_ptr<cv::cuda::GpuMat> d_markingPointMask; ///< 标记点掩膜
    std::shared_ptr<cv::cuda::GpuMat> d_combinedMask;     ///< 全量结构图（步骤②输出 X，去小噪点后全部结构）
    // —— 分步中间掩膜：d_step1_binary 常驻（harness 产物消费）；其余 4 张仅
    //    params.dumpAllSteps=true 时填充（GPU 克隆；生产保持 false）——
    std::shared_ptr<cv::cuda::GpuMat> d_step1_binary;    ///< ① 高斯+阈值二值图（未分割）
    std::shared_ptr<cv::cuda::GpuMat> d_structuresMask;  ///< ② 全量结构图 X（=d_combinedMask 同源）
    std::shared_ptr<cv::cuda::GpuMat> d_laserRaw;        ///< ③ 激光原始掩膜（膨胀前）
    std::shared_ptr<cv::cuda::GpuMat> d_survivorMask;    ///< ③ 幸存支（标记点+中/大噪点）
    std::shared_ptr<cv::cuda::GpuMat> d_markingRaw;      ///< ④ 标记点原始掩膜（膨胀前）
    MaskSeparationTimings timings;

    LaserMarkingSeparationResult() = default;
    ~LaserMarkingSeparationResult() = default;

    LaserMarkingSeparationResult(LaserMarkingSeparationResult&&) = default;
    LaserMarkingSeparationResult& operator=(LaserMarkingSeparationResult&&) = default;

    LaserMarkingSeparationResult(const LaserMarkingSeparationResult&) = delete;
    LaserMarkingSeparationResult& operator=(const LaserMarkingSeparationResult&) = delete;
};

/**
 * @brief 激光线与标记点掩膜分离算子（CUDA 实现）
 * 使用 pImpl 模式隔离 CUDA 类型
 * 线程安全约束同 MaskExtractCUDA：非线程安全，不得并发调用
 */
// ===== 算子规范 §4 状态模型 =====
// 状态类别: 无状态（固定阈值路径）／实例内有界状态（仅 adaptive.enabled=true 时：设备端整帧 1 个 float EMA；
//           分块/两尺度时另有各块、各小块 EMA（按块数上限一次分配，地址固定），按流内顺序演进，
//           L/R、细线/宽带各一实例互不干扰）
// 说明: Impl 仅持有每调用重置的 GPU 暂存缓冲；SetParams 缓存形态学核大小/阈值等只读配置，无跨调用累积。
//       例外：自适应阈值的 EMA 状态与直方图（整帧 256bin；分块/两尺度另有各块、各小块 256bin）在配置路径一次分配
//       （地址固定，图可捕获），直方图由对应的 T 核读后自清零。
// 重置接口: Warmup()/SetParams() 把 EMA 状态置回首帧（warmup 用全零图跑管线后必须重置，否则首帧被污染）；
//       图像尺寸变化时同样回首帧（261206：块/小块网格随图变，同一下标盖的是别的区域）
// 并发策略: 每实例非线程安全（§1.4），多实例并行各自独占
// ==============================
class SCANNER_API LaserMarkingSeparationCUDA {
public:
    static constexpr const char* kLogTag = "LaserMarkingSeparationCUDA";

    explicit LaserMarkingSeparationCUDA(const LaserMarkingSeparationParams& params = {});
    ~LaserMarkingSeparationCUDA();

    LaserMarkingSeparationCUDA(const LaserMarkingSeparationCUDA&) = delete;
    LaserMarkingSeparationCUDA& operator=(const LaserMarkingSeparationCUDA&) = delete;

    /**
    * @brief 分离激光线和标记点掩膜（主接口）
    * @param grayImage Host 端灰度图像（CV_8UC1）
    * @param stream CUDA 流
    * @return LaserMarkingSeparationResult
     */
    LaserMarkingSeparationResult Execute(const cv::Mat& grayImage,
                                          cv::cuda::Stream& stream);

    LaserMarkingSeparationResult Execute(const cv::Mat& grayImage);

    /// 【速度优化】GpuMat 直输：输入帧已在显存（与 steger 同源）——免每帧二次
    /// H2D 上传；逐内核序列与 Host 版一致 → 结果逐位一致
    LaserMarkingSeparationResult Execute(const cv::cuda::GpuMat& d_grayImage,
                                         cv::cuda::Stream& stream);

    /// 【N-6·1a 三合一大图】裸发射口（executor 捕获窗专用——D2D 入驻＋
    /// executePipeline 纯核序列，与 separateDev 图体同源）；结果壳（视图＋
    /// success）；参数/缓冲代际（大图签名）；关键缓冲指针（签名锚）
    void EmitPipelineBody(const cv::cuda::GpuMat& d_grayImage, cv::cuda::Stream& stream);
    LaserMarkingSeparationResult MakeShell() const;
    uint64_t GetParamsEpoch() const;
    const void* InputBufferPtr() const;
    const void* LaserMaskPtr() const;
    const void* MarkingMaskPtr() const;

    void Destroy();

    void Warmup(int rows, int cols);
    void Warmup(const WarmupConfig& config);

    void SetParams(const LaserMarkingSeparationParams& params);
    const LaserMarkingSeparationParams& GetParams() const;

    /// 【261201 诊断】最近一帧的自适应阈值统计（P50/P99.9/样本数/公式值/平滑值/生效阈值）。
    /// 阻塞 D2H——仅测试/诊断用，勿在扫描热路径调用；调用前须保证该帧所在流已完成。
    /// 返回 false＝adaptive 未开启，或处于分块／两尺度模式（此时 out 不变；这两种模式整帧统计量不再计算，分别用下面两个诊断口）。
    bool ReadAdaptiveThresholdDiag(AdaptiveThresholdStats& out) const;

    /// 【261206 诊断】分块模式（adaptiveGridX·adaptiveGridY > 1）下最近一帧各块的阈值（整数级，行主序 nX×nY；
    /// nX/nY＝实际块数，可少于请求值）。阻塞 D2H——仅测试/诊断用，勿在扫描热路径调用；调用前须保证该帧所在流已完成。
    /// 返回 false＝非分块模式（此时参数不变）。分块模式下 ReadAdaptiveThresholdDiag 返回 false。
    bool ReadAdaptiveTileThresholds(std::vector<int>& tileT, int& nX, int& nY) const;

    /// 【261206 实验·诊断】两尺度模式（adaptive.peakCell > 0）下最近一帧各小块的阈值（整数级，行主序 nX×nY；nX/nY＝小块数）。
    /// 阻塞 D2H——仅测试/诊断用，勿在扫描热路径调用；调用前须保证该帧所在流已完成。
    /// 返回 false＝非两尺度模式（此时参数不变）。两尺度模式（含大块 1×1）下 ReadAdaptiveThresholdDiag 返回 false。
    bool ReadAdaptiveCellThresholds(std::vector<int>& cellT, int& nX, int& nY) const;

private:
    struct Impl;
    std::unique_ptr<Impl> pImpl_;
};

OperatorInfo getLaserMarkingSeparationCUDAInfo();

} // namespace calib