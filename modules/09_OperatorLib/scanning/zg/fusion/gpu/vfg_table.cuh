#pragma once
// ============================================================================
// vfg_table.cuh — 【M1 Task 6】设备侧探测/键打包函数（K0-K5 kernel 消费）
// ============================================================================
// 宿主容器实现在 vfg_table.cu；本头只放可被后续融合内核直接内联的设备原语：
//   · vfgPackKey/vfgUnpackKey —— 与 CPU vf_core.cpp:24-39 逐位同（K0 变换消费；
//     键位级对拍义务在 Task 7 的 bit-exact 映射表单测中锁定）
//   · vfgProbeFind/vfgProbeClaim —— 线性回绕探测，上限 kMaxProbes=128
//     （Task 11 Phase A 裁定，常量在宿主合同头 vfg_table.h），
//     超限＝置 sticky 设备错误旗标＋返回 kProbeOverflow（可观测硬错，绝不静默）
// ⚠ PackKey(0,0,0)＝0 与空槽哨兵冲突 → 原点格不支持（vfg_table.h 头注释登记）。
// 消费纪律：K5 占槽用 vfgProbeClaim（CAS），只读遍历用 vfgProbeFind；
// 错误旗标由本层置位，宿主侧 tablePollState 聚合成 sticky error。
// ============================================================================
#include <cstddef>
#include <cstdint>

// 包含关系约定：本头**自包含**——设备原语引用的 sticky 错误位（kErrProbeOverflow
// 等）定义在宿主契约头 vfg_table.h（纯 C++ 无 CUDA 依赖，nvcc TU 可安全包含）。
// K0-K5 内核消费者只须 #include 本 .cuh，无须先含 .h。
#include "vfg_table.h"

namespace vfg {

// —— 探测上限（Task 11 Phase A 裁定：64；常量落宿主合同头 vfg_table.h——
// host 侧仿真/测试与设备侧单一事实源）——
// （kMaxProbes 见 vfg_table.h）

// —— 探测返回标记（与合法槽位 0..cap-1 区分开）——
constexpr uint64_t kProbeMiss     = ~uint64_t(0);   // 遇空槽未命中（键不存在，非错误）
constexpr uint64_t kProbeOverflow = ~uint64_t(1);   // kMaxProbes 探测超限（硬错，d_error 已置位）

/// 键混合（与同族 LaserCloudFuseCuda hash64Device 逐位同——先混合再取余）。
/// 为什么必须混合：纯 key % cap 是 (xs,ys,zs) 的线性映射——相邻体素键
/// （PackKey 相邻坐标）哈希到相邻槽，实测 1000 个结构化键在 1531 槽上
/// 产生 61 长簇、10 键破 32 探测上限；真实体素数据（空间连续游程键）同病。
/// 纯函数无状态——布局确定性合同不受影响。设计 §4.1 的「key%cap」按
/// 同族先例理解为取余寻址（非 2 的幂容量）＋先混合。
__host__ __device__ __forceinline__ uint64_t vfgHash64(uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

/// PackKey：每轴 20bit 补码掩码拼 u60（与 CPU vf_core.cpp:24-29 逐位同）
__host__ __device__ __forceinline__ uint64_t vfgPackKey(int x, int y, int z) {
    return (uint64_t(uint32_t(x) & 0xFFFFFu))
         | (uint64_t(uint32_t(y) & 0xFFFFFu) << 20)
         | (uint64_t(uint32_t(z) & 0xFFFFFu) << 40);
}

/// UnpackKey：0x80000 位符号扩展（与 CPU vf_core.cpp:31-39 逐位同）
__host__ __device__ __forceinline__ void vfgUnpackKey(uint64_t key, int& x, int& y,
                                                      int& z) {
    const auto s = [](uint32_t v) -> int {
        return (v & 0x80000u) ? static_cast<int>(v | 0xFFF00000u)
                              : static_cast<int>(v);
    };
    x = s(uint32_t(key & 0xFFFFFu));
    y = s(uint32_t((key >> 20) & 0xFFFFFu));
    z = s(uint32_t((key >> 40) & 0xFFFFFu));
}

/// 只读探测：混合后取余线性回绕，上限 kMaxProbes（vfg_table.h）。返回槽位 /
/// kProbeMiss / kProbeOverflow（超限时 d_error 已 atomicOr 置 kErrProbeOverflow
/// ——调用方无须转发）。
__device__ __forceinline__ uint64_t vfgProbeFind(const uint64_t* __restrict__ keys,
                                                 size_t cap, uint64_t key,
                                                 uint32_t* d_error) {
    uint64_t idx = vfgHash64(key) % uint64_t(cap);
#pragma unroll
    for (uint32_t p = 0; p < kMaxProbes; ++p) {
        const uint64_t k = keys[idx];
        if (k == key) return idx;
        if (k == 0) return kProbeMiss;
        if (++idx >= uint64_t(cap)) idx = 0;   // 线性回绕（同 laser_cloud_fuse 先例）
    }
    atomicOr(d_error, kErrProbeOverflow);      // 可观测硬错，绝不静默
    return kProbeOverflow;
}

/// CAS 占槽探测：空槽→CAS 抢占（d_count 原子＋1）；键已存在→直返该槽。
/// 返回槽位 / kProbeOverflow（超限时 d_error 已置位）。
/// newly（可空）＝1 表示本调用新占槽（K5 区分首写/递推用）。
/// 单写纪律：值写入由调用方完成（占槽成功者获得唯一写权——同键并发＝
/// 调用方契约违规，值未定义）。
__device__ __forceinline__ uint64_t vfgProbeClaim(uint64_t* __restrict__ keys,
                                                  size_t cap, uint64_t key,
                                                  unsigned long long* d_count,
                                                  uint32_t* d_error, int* newly) {
    uint64_t idx = vfgHash64(key) % uint64_t(cap);
#pragma unroll
    for (uint32_t p = 0; p < kMaxProbes; ++p) {
        const uint64_t prev = atomicCAS(
            reinterpret_cast<unsigned long long*>(&keys[idx]), 0ull, key);
        if (prev == 0ull) {                    // 抢到空槽
            atomicAdd(d_count, 1ull);
            if (newly) *newly = 1;
            return idx;
        }
        if (prev == key) {                     // HIT（键已存在）
            if (newly) *newly = 0;
            return idx;
        }
        if (++idx >= uint64_t(cap)) idx = 0;
    }
    atomicOr(d_error, kErrProbeOverflow);      // 可观测硬错，绝不静默
    if (newly) *newly = 0;
    return kProbeOverflow;
}

}  // namespace vfg
