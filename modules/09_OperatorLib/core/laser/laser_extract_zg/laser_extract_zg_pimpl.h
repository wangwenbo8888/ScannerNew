/**
 * @file laser_extract_zg_pimpl.h
 * @brief ZG 语义激光提取算子（laser_extract_zg）— CUDA 管线内部桥接头
 *
 * 声明 struct ZgLaserExtractor::Impl 完整结构；仅供 laser_extract_zg.cpp /
 * laser_extract_zg_impl.cu / laser_extract_zg_decode.cu 使用（照 flat_center_pimpl.h 惯例）。
 *
 * 管线（照 ZG 原版 LaserExtractGPU 五实跑内核结构）：
 *   K1 SearchCandidate（线程/3 列格×行，六门＋A1 掩膜＋A7 宽饱和分支）
 *   K1b SatDedup（仅 wideSaturation：每行饱和锚点序去重——CPU 逐行串行
 *       语义的并行等价实现，副作用点标 DEAD＋登记格重指）
 *   K2 AdjustCounter（单线程容量钳制）
 *   K3 ConnectNbr（逐点下行接班人认领，atomicOr 竞争）
 *   K4 GetLineHead（逐点三代链检查＋线头收集）
 *   K5 FitSubCenter（逐点 log 域抛物线亚像素，双精度同 CPU 核心）
 * 【261126】两条收尾路：
 *   · 显卡解码（默认）：D1~D5「解码成线＋断线重连＋平铺」全在显卡上
 *     （laser_extract_zg_decode.cu），回传块一次异步回传——Submit 提交后不等。
 *   · 宿主解码（JMW_ZGDECODE=host）：pts/subX/heads 两次回传＋同步 → 宿主
 *     zgex::DecodeChainsRaw → 平铺上传（原路径，留作退路与对照）。
 */

#pragma once

#include <opencv2/core/cuda.hpp>
#include <cuda_runtime.h>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "laser_extract_zg.h"
#include "core/laser/laser_extract_zg/zg_decode_launch.h"
#include "core/laser/laser_extract_zg/zg_extract_core.h"

namespace calib {

/// 解码后的线组（= zgex::DecodeChains 返回类型；宿主解码路径用）
using ZgLineList = std::vector<std::vector<std::pair<int, double>>>;

/// 由计数填结果壳（不建视图）：点数、线数、质量标志、消息。处理器平铺收尾与
/// 显卡解码收尾共用——两路的消息与标志逐字相同。定义在 laser_extract_zg.cpp。
StegerResult ZgMakeResultShell(int n, int lineCount, int total, int cap,
                               const zgex::ZgDropStats& drops, bool maskEmpty);

struct ZgLaserExtractor::Impl {
    ZgLaserParams params_;

    // —— 设备缓冲（ensureBuffers grow-only 分配）——
    uint2* d_pts_ = nullptr;       // 候选点表 {w0=y|child<<12, w1=x|flags}（8B/点）
    uint32_t* d_maskIdx_ = nullptr; // [row*cw+cell] = idx+1（0=空格）
    double* d_subX_ = nullptr;     // K5 亚像素结果（双精度，同 CPU 核心）
    int* d_headIdx_ = nullptr;     // K4 线头索引表
    int* d_stats_ = nullptr;       // [0]=count [1..6]=六门 drops [7]=headCount
    int2* d_satRec_ = nullptr;     // A7 sidecar [row*cap+k]={ax, idx}
    int* d_satCount_ = nullptr;    // A7 sidecar 每行计数
    int ptsCap_ = 0;               // 已分配点表条目数（≥ maxCapacity）
    size_t maskCap_ = 0;           // 已分配 maskIdx 条目数（≥ cw*h）
    int headAlloc_ = 0;
    int satRows_ = 0;

    // —— 宿主 pinned 镜像（宿主解码路径的回传落点）——
    int* h_stats_ = nullptr;
    int* h_headIdx_ = nullptr;
    uint2* h_pts_ = nullptr;
    double* h_subX_ = nullptr;

    // —— 【261126】显卡解码：暂存区／输出缓冲／回传块（ensureDecodeBuffers 分配）——
    void* d_decScratch_ = nullptr;  // ZgDecodeScratchBytes(线头上限, 容量) 字节
    size_t decScratchBytes_ = 0;
    int decH_ = 0;                  // 暂存区按此图高分配
    int decCap_ = 0;                // 输出缓冲容量（＝params_.maxCapacity）
    unsigned decEpoch_ = 0;         // 解码帧号（逐帧递增、低 21 位；暂存区重建后归零）
    float2* d_out_ = nullptr;       // 最终点 float2[cap]（D5 直写；尾区为陈旧数据）
    int* d_ids_ = nullptr;          // 线号 int[cap]，恒 0（Flat 单标签）
    zgex::ZgDecodeHdr* d_hdr_ = nullptr;   // 回传块（设备）
    zgex::ZgDecodeHdr* h_hdr_ = nullptr;   // 回传块（锁页宿主镜像）
    /// 最近一次提交所用的掩膜（零点帧收尾时判「掩膜是否全零」——仅同帧内有效）
    const cv::cuda::GpuMat* lastMask_ = nullptr;

    // —— bench（JMW_ZGTIME=1 时记录；仅宿主解码路径填）——
    cudaEvent_t ev_start_ = nullptr, ev_search_ = nullptr, ev_chain_ = nullptr;
    bool events_ready_ = false;
    bool bench_ = false;
    float bench_ms_[4] = {0.f, 0.f, 0.f, 0.f};   // 0=GPU总 1=K1搜索 2=K2..K5 3=host段

    bool disabled_ = false;   // CUDA 不可用/分配失败 → 永久回退 CPU 核心

    explicit Impl(const ZgLaserParams& params);
    ~Impl();

    /// 总开关：设备在＋未禁用（JMW_ZGGPU=0 显式关，逐帧现读便于 A/B 对拍）
    bool enabled() const;

    /// 【261126】宿主解码模式：JMW_ZGDECODE=host → K1~K5 后回传＋处理器解码（原路径）
    bool hostDecode() const;

    /// 宿主解码路径：五内核＋两次回传＋宿主解码。失败返回 nullopt → 上层回退
    /// CPU 核心；成功返回线组（可为空＝零点）。
    std::optional<ZgLineList> Extract(const cv::cuda::GpuMat& d_gray,
                                      const cv::cuda::GpuMat& d_mask,
                                      bool useMask,
                                      cv::cuda::Stream& stream,
                                      const zgex::ZgCoreParams& p,
                                      zgex::ZgDropStats& drops);

    /// 【261126】提交段（显卡解码路径）：K1~K5 → D1~D5 → 掩膜非零计数 → 回传块
    /// 异步回传入队，**不同步**。成功返回提交级壳（success=true、点数 −1、容量宽
    /// 视图）；发射失败返回 success=false（上层走宿主解码路径）。
    StegerResult Submit(const cv::cuda::GpuMat& d_gray,
                        const cv::cuda::GpuMat& d_mask,
                        bool useMask,
                        cv::cuda::Stream& stream,
                        const zgex::ZgCoreParams& p);

    /// 收尾段（调用方已同步流）：读回传块 → 建精确 [0,N) 视图、填点数／线数／
    /// 质量标志与消息；collectHost 时回传宿主点。
    void Finish(StegerResult& r, bool collectHost);

    /// 回传块里「最终点数」的设备地址（未分配时为 nullptr）
    const int* deviceCountPtr() const { return d_hdr_ ? zgex::ZgDecodeDeviceCountPtr(d_hdr_) : nullptr; }

    void Destroy();
    void Warmup(int rows, int cols);
    void SetParams(const ZgLaserParams& params);

private:
    /// K1~K5 发射段（两条收尾路共用）：缓冲保障、每帧清零、五个内核。
    /// 失败（分配失败／发射失败）返回 false。
    bool launchK1toK5(const cv::cuda::GpuMat& d_gray, const cv::cuda::GpuMat& d_mask,
                      bool useMask, cv::cuda::Stream& stream, const zgex::ZgCoreParams& p);
    bool ensureBuffers(int w, int h, int maxCapacity);
    bool ensureDecodeBuffers(int h, int cap, int headCap);
    void freeAll();
    void freeDecode();   // 只释放显卡解码这一组缓冲
    void createEvents();
};

}  // namespace calib
