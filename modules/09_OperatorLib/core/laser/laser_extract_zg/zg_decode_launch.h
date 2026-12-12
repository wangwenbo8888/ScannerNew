#pragma once
// ============================================================================
// zg_decode_launch.h — ZG 链解码 D1~D4 的发射约定（仅显卡编译单元包含）
//
// 输入均为设备指针，是 laser_extract_zg_impl.cu 里 K1~K5 的既有产物：
//   d_pts     点表 uint2{x=w0, y=w1}（与 ZgPointRec 同 8 字节布局）
//   d_subX    每点亚像素（双精度）
//   d_headIdx 线头下标表
//   d_stats   [0]=点数 [1..6]=六门丢弃 [7]=线头数
// 点数与线头数只在设备侧读（宿主不知道——发射按容量宽定网格，线程自行早退）。
// ============================================================================
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "core/laser/laser_extract_zg/zg_decode_gpu.h"
#include "core/laser/laser_extract_zg/zg_extract_core.h"

namespace calib {
namespace zgex {

/// D1 量线记录（每线头一条）
struct ZgHeadRec {
    int hi;                       // 线头在点表里的下标
    int slot;                     // 线头在线头表里的槽位
    int len;                      // 线长（沿链走到的点数）
    int tail;                     // 尾点下标
    int pA;                       // 方向参考点：线长<10 取线头，否则第「线长−10」点
    int pB;                       // 方向参考点：线长<10 取尾点，否则第 9 点
    unsigned long long key;       // 排序键＝(线头行, 线头列, 线头下标)
};

/// 暂存区（256 字节对齐分段）：headRec | lineRec | nLines | next | taken | prev | root |
/// startIn | finalOff | lineOfSlot | overlap | pos
struct ZgDecodeScratch {
    ZgHeadRec* headRec;
    ZgHeadRec* lineRec;
    int* nLines;        // 保留下来的线数（D2 原子累加）
    int* next;          // 接线者 → 被接走的线
    int* taken;         // 被接走
    int* prev;          // 被接走的线 → 接线者
    int* root;          // 所在拼接链的存活首线
    int* startIn;       // 本线在根线最终输出里的起始偏移
    int* finalOff;      // 存活线在最终输出里的起始偏移
    int* lineOfSlot;    // 线头表槽位 → 线号（−1＝该线头不足最短点数）
    unsigned* overlap;  // 链重叠标记：值＝出现重叠那一帧的帧号
    int* slotOfPoint;   // 线头点下标 → 线头表槽位（读时校验 headIdx[槽位] 仍是该点）
    int* indeg;         // 每点上家数（D1 每帧清零）
    unsigned long long* pos;   // 每点一条：帧号｜线头表槽位｜线内名次
};

/// 暂存区字节数：headCap＝线头上限；ptsCap＝点表容量
size_t ZgDecodeScratchBytes(int headCap, int ptsCap);

/// 由 ZgDecodeScratchBytes(headCap, ptsCap) 分配的暂存区切出各段指针
ZgDecodeScratch ZgDecodeCarve(void* scratch, int headCap, int ptsCap);

/// 发射 D1~D4（同一条流，不同步）。暂存区新建后须整体清零一次；prm.epoch 为逐帧
/// 递增的帧号（1 起；回绕时调用方先清零 pos 与 overlap 两段）。返回 false＝发射即失败。
bool ZgLaunchDecode(cudaStream_t stream, const uint2* d_pts, const double* d_subX,
                     const int* d_headIdx, const int* d_stats, int headCap, int ptsCap,
                     const ZgDecodeParams& prm, void* scratch, float2* d_out,
                     ZgDecodeHdr* d_hdr);

/// 回传块里「最终点数」的设备地址——供下游延迟提交作有效点数界
const int* ZgDecodeDeviceCountPtr(const ZgDecodeHdr* d_hdr);

} }  // namespace calib::zgex
