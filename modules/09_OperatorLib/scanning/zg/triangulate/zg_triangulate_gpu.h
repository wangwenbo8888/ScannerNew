#pragma once
// ============================================================================
// zg_triangulate_gpu.h — Z1 三维化 GPU 备用算子
// ============================================================================
// 设计：docs/plans/2026-11-25-zg-triangulate-gpu-design.md
// 语义金标准＝zg::triangulateZg（CPU 版一行不改）：两臂**逐字节一致**
// （每点 28B＋六计数）；输出顺序＝输入顺序（下游 TSDF 融合对累加序敏感）。
// 输入＝显存匹配点对（上游 matchV3 产物，免 CPU 版的三次 D2H）；输出＝过门
// 点集（host）＋统计——与 CPU 版同格式，下游 Z3/Z4/帧库零改动。
// 错误纪律：CUDA 失败/输入非法＝粘性（healthy()=false）＋log，后续 run 拒载
// 返回 false；**不静默回退 CPU**（对齐 vfg::GpuEngine）。调用方（ZgChain）在
// 构造期决定建不建本算子（engine=cpu 或无 CUDA 设备→走 CPU 版）。
// 线程语义：单线程使用（在线主线程逐帧调用）；NULL 流，返回时设备工作已完成。
#include <memory>
#include <vector>

#include <opencv2/core/cuda.hpp>

#include "common/scanner_api.h"
#include "zg/triangulate/zg_triangulate.h"   // ZgTriangulateParams/Stats
#include "zg/zg_types.h"                     // ZgFramePoint（28B）

namespace zg {

class SCANNER_API ZgTriangulateGpu {
public:
    explicit ZgTriangulateGpu(const ZgTriangulateParams& p);
    ~ZgTriangulateGpu();
    ZgTriangulateGpu(const ZgTriangulateGpu&) = delete;
    ZgTriangulateGpu& operator=(const ZgTriangulateGpu&) = delete;

    /// 单帧三维化（语义同 triangulateZg）。
    /// dLeft/dRight：count 个 CV_32FC2 元素（任意布局：1xN 或 Nx1 均可）；
    /// dLineIds：可空；非空时 count 个 CV_32SC1 元素。
    /// 成功＝true（out＝过门点、st＝统计）；失败＝false（out 清空、st 复位且
    /// n_input=count；此后恒 false——粘性）。count<=0 ＝ 空帧成功。
    bool run(const cv::cuda::GpuMat& dLeft, const cv::cuda::GpuMat& dRight,
             const cv::cuda::GpuMat* dLineIds, int count,
             std::vector<ZgFramePoint>& out, ZgTriangulateStats& st);

    /// 引擎健康（粘性错误门）
    bool healthy() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace zg
