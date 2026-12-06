#pragma once

#include <opencv2/core/cuda.hpp>
#include <opencv2/core/cuda_stream_accessor.hpp>
#include <cuda_runtime.h>
#include <memory>
#include <atomic>
#include <cassert>
#include <vector>

#include "laser_markingpoint_mask_separation_cuda.h"

namespace calib {

struct LaserMarkingSeparationCUDA::Impl {
    LaserMarkingSeparationParams params_;

    cv::cuda::GpuMat d_inputBuffer;
    cv::cuda::GpuMat d_binary;       // ① 二值图
    cv::cuda::GpuMat d_structures;   // ② 全量结构图 X（去小噪点）
    cv::cuda::GpuMat d_temp;         // 腐蚀暂存（③④ 复用）
    cv::cuda::GpuMat d_survivor;     // ③ 幸存支（膨胀还原后）
    cv::cuda::GpuMat d_laserRaw;     // ③ 激光原始掩膜（减法输出）
    cv::cuda::GpuMat d_markingRaw;   // ④ 标记点原始掩膜（减法输出）
    cv::cuda::GpuMat d_discard;      // ④ 大噪点还原结果（丢弃）
    cv::cuda::GpuMat d_laserFinal;   // ⑤ 激光掩膜（边缘膨胀后）
    cv::cuda::GpuMat d_markingFinal; // ⑤ 标记点掩膜（边缘膨胀后）
    cv::cuda::GpuMat d_prevzero;     // 【速度优化】大核腐蚀 prevZero 行扫描中转（w*h uint16）
    cv::cuda::GpuMat d_prevone;      // 【速度优化】大核膨胀 prevOne 行扫描中转（w*h uint16）

    cudaEvent_t event_start_;
    cudaEvent_t event_upload_done_;
    cudaEvent_t event_step1_done_;
    cudaEvent_t event_step2_done_;
    cudaEvent_t event_step3_done_;
    cudaEvent_t event_step4_done_;
    cudaEvent_t event_step5_done_;
    cudaEvent_t ev_dbgA_ = nullptr, ev_dbgB_ = nullptr;   // 【诊断】s3/s4 内部拆分
    bool events_created_ = false;

    bool warmed_up_ = false;
    int warmup_rows_ = 0;
    int warmup_cols_ = 0;

    // 【速度优化·二轮】pinned 灰度暂存（pageable 上传有驱动侧同步与staging 开销）
    uint8_t* h_grayPin_ = nullptr;
    size_t grayPinCap_ = 0;

#ifndef NDEBUG
    std::atomic<bool> inProcess_{false};
#endif

    explicit Impl(const LaserMarkingSeparationParams& params);
    ~Impl();

    void createEvents();
    void destroyEvents();

    // 【速度优化·二轮】CUDA Graph 整管线一次提交（18 个内核/帧 → 1 次 graphLaunch，
    // 消除逐核驱动提交开销）。JMW_SEPTIME 诊断模式走原路径（事件不可捕获）。
    cudaGraph_t graph_ = nullptr;
    cudaGraphExec_t graphExec_ = nullptr;
    // 【速度优化】设备输入路径专用图（无 H2D 上传节点——输入已在显存，
    // 免除每帧重复上传；D2D 入 d_inputBuffer 在图外发射，源指针可变）
    cudaGraph_t graphDev_ = nullptr;
    cudaGraphExec_t graphExecDev_ = nullptr;

    // 【261201 自适应阈值】设备端状态——构造时一次分配（地址固定 → 图可捕获；飞行中零分配）：
    //   d_hist_ 256bin 直方图（T 核读后自清零，免 memset 节点）  d_ema_ 平滑状态（<0＝首帧）
    //   d_T_ 本帧生效阈值（二值化核读）  d_diag_ [0]=P50 [1]=P99.9 [2]=P85（诊断回读）
    unsigned int* d_hist_ = nullptr;
    float* d_ema_ = nullptr;
    int* d_T_ = nullptr;
    int* d_diag_ = nullptr;
    void allocAdaptive();                        // 分配＋初始化（构造；失败抛 runtime_error）
    void freeAdaptive();
    void resetAdaptiveState(cudaStream_t st);    // 直方图清零＋EMA 置首帧（流内发射；配置期/warmup 后调用）
    bool readAdaptiveDiag(AdaptiveThresholdStats& out) const;   // 阻塞 D2H（诊断）

    // 【261206 分块局部阈值】设备端状态——构造时一次分配（按块数上限 kAtMaxTiles，地址固定 → 图可捕获）：
    //   d_histT_ 各块 256bin 直方图（T 核读后自清零）  d_emaT_ 各块平滑状态（<0＝首帧）
    //   d_Tq_ 各块阈值（1/16 级整数，二值化核读）      d_diagT_ 各块分位（诊断）
    unsigned int* d_histT_ = nullptr;
    float* d_emaT_ = nullptr;
    int* d_Tq_ = nullptr;
    int* d_diagT_ = nullptr;
    int* d_p50T_ = nullptr;      // 各块 P50（紧凑行主序；两尺度的小块 T 核插值用）
    int* d_p85T_ = nullptr;      // 各块 P85（同上）
    bool readAdaptiveTilesDiag(std::vector<int>& tileT, int& nX, int& nY) const;

    // 【261206 实验·两尺度】小块状态——按当前图像尺寸所需的小块数分配（容量只增不减）；尺寸/步长/小块边长变了 →
    //   小块状态回首帧。只在配置路径分配或重置（warmup / 首帧与尺寸变化时按需分配，SetParams 只重置不分配——都在图捕获之前），
    //   飞行中零分配零回读：
    //   d_histC_ 各小块 256bin 直方图（小块峰值核读后自清零）  d_pk_ 各小块峰值  d_useC_ 各小块是否降阈值（诊断）
    //   d_emaC_ 各小块平滑状态（<0＝首帧）  d_Tqc_ 各小块阈值（1/16 级整数，二值化核读）
    unsigned int* d_histC_ = nullptr;
    int* d_pk_ = nullptr;
    int* d_useC_ = nullptr;
    float* d_emaC_ = nullptr;
    int* d_Tqc_ = nullptr;
    int   cellCap_ = 0;                        // 已分配的小块数容量
    int   cellCfg_[4] = {0, 0, 0, 0};          // 小块状态对应的（行数、列数、步长、小块边长）；全 0＝未就绪
    void ensureAdaptiveCells(int rows, int cols, cudaStream_t st);   // 未就绪/配置变了 → 分配（如需）＋状态回首帧（流内发射）
    void freeAdaptiveCells();
    void resetAdaptiveCells(cudaStream_t st);          // 直方图清零＋各小块 EMA 置首帧（流内发射）
    bool cellsReady(int rows, int cols) const;         // 小块状态与当前尺寸/参数一致（executePipeline 每帧检查，纯主机比较）
    bool readAdaptiveCellsDiag(std::vector<int>& cellT, int& nX, int& nY) const;

    LaserMarkingSeparationResult separate(const cv::Mat& grayImage,
                                          cv::cuda::Stream& stream);

    // 【速度优化】GpuMat 直输（生产：帧已上传供 steger 消费——免二次 H2D）
    LaserMarkingSeparationResult separateDev(const cv::cuda::GpuMat& d_grayImage,
                                             cv::cuda::Stream& stream);

    void setParams(const LaserMarkingSeparationParams& params);
    void warmup(int rows, int cols);

    void executePipeline(cv::cuda::Stream& stream, MaskSeparationTimings& timings,
                         bool recordEvents = true);

    // 【N-6·1a 三合一大图】裸发射口（executor 捕获窗专用——与 separateDev 图体
    // 同源：D2D 入驻＋executePipeline 纯核序列，零事件）＋结果壳＋epoch
    void emitPipelineBody(const cv::cuda::GpuMat& d_grayImage, cv::cuda::Stream& stream);
    LaserMarkingSeparationResult makeShell() const;
    uint64_t paramsEpoch_ = 0;   // 【N-6】setParams/尺寸重建/缓冲重建递增（大图签名）
    const void* inputBufferPtr() const { return d_inputBuffer.ptr(); }
    const void* laserMaskPtr() const { return d_laserFinal.ptr(); }
    const void* markingMaskPtr() const { return d_markingFinal.ptr(); }

    const LaserMarkingSeparationParams& getParams() const { return params_; }
};

} // namespace calib
