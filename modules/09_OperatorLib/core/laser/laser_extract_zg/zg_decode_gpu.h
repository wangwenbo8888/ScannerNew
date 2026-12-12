#pragma once
// ============================================================================
// zg_decode_gpu.h — ZG 链解码的显卡实现：宿主可见的约定（不含 CUDA 类型）
//
// 261126「连成线」搬上显卡（设计：docs/plans/2026-11-26-zg-gpu-chain-decode-design.md）。
// 处理器 zgex::DecodeChainsRaw 的「解码成线＋断线重连」与 FlattenLines 的平铺，在
// 显卡上由五个内核完成（laser_extract_zg_decode.cu）；对同一份输入逐点逐位相同。
// 本头文件：回传块、解码参数、暂存区大小、宿主对拍入口。发射约定见
// zg_decode_launch.h（仅显卡编译单元包含）。
// ============================================================================
#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/laser/laser_extract_zg/zg_extract_core.h"

namespace calib {
namespace zgex {

/// 回传块：解码结果的计数（D4 内核写；异步回传到宿主，收尾时读）
struct ZgDecodeHdr {
    int n;            // 最终点数（按容量截断后）
    int lineCount;    // 最终线数（点数为 0 时为 0）
    int total;        // 截断前的总点数
    int truncated;    // 1＝超容量截断
    int drops[6];     // 六门丢弃计数（取自 K1 统计 [1..6]）
};

/// 解码参数（由 ZgCoreParams 展开——内核只读用得到的键）
struct ZgDecodeParams {
    int h;
    int minChainPoints;
    int reconnectWindow;
    int gapLadder[6];
    double cosGate;
    int walkGuard;   // 链行走保险丝步数＝max(300000, maxCapacity+50000)
    int outCap;      // 输出容量（＝算子输出缓冲容量）
    unsigned epoch;  // 帧号（逐帧递增、低 21 位；暂存区里 pos／重叠标记靠它判新旧）
};

ZgDecodeParams MakeDecodeParams(const ZgCoreParams& p, int h, int outCap);

/// 线头上限——与 K4（GetLineHead）及处理器 GetLineHeads 相同：min(100000, maxCapacity)
int DecodeHeadCap(const ZgCoreParams& p);

/// 解码暂存区字节数（按线头上限与点表容量）
size_t ZgDecodeScratchBytes(int headCap, int ptsCap);

/// 宿主对拍入口：上传 → 发射 D1~D5 → 同步 → 下载。
/// 语义＝线头按（行, 列, 下标）排序 → DecodeChainsRaw → FlattenLines(cap=outCap)。
/// 无显卡设备或发射失败返回 false（出参保持清空）。
bool DecodeChainsGpu(const ZgPointRec* pts, int nPts, const int* heads, int nHeads,
                     int h, const double* subX, const ZgCoreParams& p, int outCap,
                     std::vector<ZgOutPoint>& out, int& lineCount, bool& truncated);

} }  // namespace calib::zgex
