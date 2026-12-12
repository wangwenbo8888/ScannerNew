// ============================================================================
// vfg_table.cu — 【M1 Task 6】融合域 GPU SoA 体素哈希表容器实现
// ============================================================================
// 契约见 vfg_table.h 头注释；设备原语见 vfg_table.cuh。实现要点：
//   · 分配全检纪律（261103 骨架先例）：cudaMalloc/memcpy/内核发射逐检，
//     失败＝CALIB_LOG_ERROR＋sticky 错误位＋入口拒载（不 throw）。
//   · 多步编排用 DevReaper 清扫设备内存——错误路径零残留。
//   · 扩容/规范序导出共用 compact＋cub radix 升序排序管线（cub 先例，
//     K2 排序直接复用）；扩容重放＝单线程升序逐键重插（布局确定，
//     设计 §4.1「升序重放」；12M 键单次重放耗时＝K2 时代已登记观察项——
//     如需更快：分段 scan 并行确定性重放，升级方向登记于设计 §4.1）。
//   · 全部 host 接口同步语义（默认流＋返回前经 poll 的 D2H 同步）。
//   · 字符串字面量一律 ASCII：nvcc 前端在 DBCS 代码页下会吞掉紧贴多字节
//     字符的闭引号（中文只进注释——仓内 .cu 通例）。
// ============================================================================
#include "vfg_table.h"
#include "vfg_table.cuh"

#include <cuda_runtime.h>
#include <cub/cub.cuh>   // DeviceRadixSort（u64 键升序；CUDA 12.6 自带）

#include <chrono>
#include <cstddef>
#include <vector>

#include "common/calib_logging.h"

CALIB_DEFINE_LOG_TAG(09, VfgTable)

namespace vfg {
namespace {

constexpr int kBlock = 256;

/// 全检助手：失败＝log（调用方置 sticky 位）
bool cudaOk(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        CALIB_LOG_ERROR("{}: {}", what, cudaGetErrorString(e));
        return false;
    }
    return true;
}

unsigned gridOf(size_t n) {   // n≥1 契约（调用方已 early-return n==0）
    return unsigned((n + kBlock - 1) / kBlock);
}

/// 作用域设备内存清道夫：登记的分配在作用域退出时全释放（错误路径零漏 free）
struct DevReaper {
    std::vector<void*> own;
    ~DevReaper() {
        for (void* p : own)
            if (p) cudaFree(p);
    }
    bool malloc(void** p, size_t bytes, const char* what) {
        const cudaError_t e = ::cudaMalloc(p, bytes);
        if (e != cudaSuccess) {
            CALIB_LOG_ERROR("{} alloc failed ({}B): {}", what, bytes,
                            cudaGetErrorString(e));
            return false;
        }
        own.push_back(*p);
        return true;
    }
};

// ============================================================
// 内核
// ============================================================

/// 批量插入/覆盖：每线程一键 CAS 占槽＋单写值（同批重复键＝调用方契约违规）
__global__ void upsertKernel(const uint64_t* __restrict__ inKeys,
                             const float* __restrict__ inTsdf,
                             const float* __restrict__ inWeight, size_t n,
                             uint64_t* __restrict__ keys,
                             float* __restrict__ tsdf,
                             float* __restrict__ weight, size_t cap,
                             unsigned long long* d_count, uint32_t* d_error) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint64_t slot =
        vfgProbeClaim(keys, cap, inKeys[i], d_count, d_error, nullptr);
    if (slot == kProbeOverflow) return;   // 旗标已置（硬错）
    tsdf[slot] = inTsdf[i];               // 占槽者获唯一写权
    weight[slot] = inWeight[i];
}

/// 批量查找：miss≠错误（不置旗标不写输出）；探测超限＝硬错
__global__ void findKernel(const uint64_t* __restrict__ inKeys, size_t n,
                           const uint64_t* __restrict__ keys, size_t cap,
                           const float* __restrict__ tsdf,
                           const float* __restrict__ weight,
                           float* __restrict__ outTsdf,
                           float* __restrict__ outWeight,
                           bool* __restrict__ outFound, uint32_t* d_error) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint64_t slot = vfgProbeFind(keys, cap, inKeys[i], d_error);
    if (slot == kProbeOverflow) return;   // 旗标已置（硬错）
    if (slot == kProbeMiss) {
        outFound[i] = false;
        return;
    }
    outFound[i] = true;
    outTsdf[i] = tsdf[slot];
    outWeight[i] = weight[slot];
}

/// compact：活跃槽→紧凑数组（atomicAdd 抢位，compact 序不确定→排序规范化）
__global__ void compactKernel(const uint64_t* __restrict__ keys,
                              const float* __restrict__ tsdf,
                              const float* __restrict__ weight, size_t cap,
                              uint64_t* __restrict__ outKeys,
                              float* __restrict__ outTsdf,
                              float* __restrict__ outWeight,
                              unsigned long long* d_n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= cap) return;
    const uint64_t k = keys[i];
    if (k == 0) return;                   // 空槽不搬
    const unsigned long long j = atomicAdd(d_n, 1ull);
    outKeys[j] = k;
    outTsdf[j] = tsdf[i];
    outWeight[j] = weight[i];
}

__global__ void iotaKernel(uint32_t* idx, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) idx[i] = uint32_t(i);
}

/// 排序后按 sIdx 对齐 tsdf/weight 到升序键序（值随键走，结果确定）
__global__ void gatherPairKernel(const uint32_t* __restrict__ sIdx, size_t n,
                                 const float* __restrict__ cTsdf,
                                 const float* __restrict__ cW,
                                 float* __restrict__ gTsdf,
                                 float* __restrict__ gW) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    gTsdf[i] = cTsdf[sIdx[i]];
    gW[i] = cW[sIdx[i]];
}

/// 规范序导出记录打包（AoS 16B 紧凑）
__global__ void packRecordsKernel(const uint64_t* __restrict__ sKeys,
                                  const float* __restrict__ sTsdf,
                                  const float* __restrict__ sW, size_t n,
                                  CanonicalRecord* __restrict__ out) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i].key = sKeys[i];
    out[i].tsdf = sTsdf[i];
    out[i].weight = sW[i];
}

/// 升序逐键重插（<<<1,1>>> 单线程顺序语义——扩容后布局＝键集合的确定函数）
__global__ void replayInsertKernel(const uint64_t* __restrict__ sKeys,
                                   const float* __restrict__ sTsdf,
                                   const float* __restrict__ sW, size_t n,
                                   uint64_t* __restrict__ keys,
                                   float* __restrict__ tsdf,
                                   float* __restrict__ weight, size_t cap,
                                   unsigned long long* d_count,
                                   uint32_t* d_error) {
    for (size_t i = 0; i < n; ++i) {
        const uint64_t slot =
            vfgProbeClaim(keys, cap, sKeys[i], d_count, d_error, nullptr);
        if (slot == kProbeOverflow) return;   // 新表负载≪1，超限＝状态已毁
        tsdf[slot] = sTsdf[i];
        weight[slot] = sW[i];
    }
}

// ============================================================
// compact＋升序排序管线（扩容/规范序导出共用）
// ============================================================

struct SortedKeys {   // 所有权归调用方作用域的 DevReaper（不转移）
    uint64_t* keys = nullptr;    // 升序键
    float* tsdf = nullptr;       // 随键对齐
    float* weight = nullptr;
    size_t n = 0;
};

/// compact 活跃槽 → cub radix 按 key 升序 → 值对齐。前置：t.occupied≥1 且无错。
bool compactAndSort(const Table& t, DevReaper& r, SortedKeys& out) {
    const size_t cap = t.capacity, n = t.occupied;
    if (n > size_t(0x7fffffff)) {
        CALIB_LOG_ERROR("compactAndSort: n={} exceeds cub int limit", n);
        return false;
    }
    uint64_t *cK = nullptr, *sK = nullptr;
    float *cT = nullptr, *cW = nullptr, *gT = nullptr, *gW = nullptr;
    uint32_t *iota = nullptr, *sIdx = nullptr;
    unsigned long long* dN = nullptr;
    if (!r.malloc(reinterpret_cast<void**>(&cK), n * sizeof(uint64_t),
                  "compact keys") ||
        !r.malloc(reinterpret_cast<void**>(&cT), n * sizeof(float),
                  "compact tsdf") ||
        !r.malloc(reinterpret_cast<void**>(&cW), n * sizeof(float),
                  "compact weight") ||
        !r.malloc(reinterpret_cast<void**>(&sK), n * sizeof(uint64_t),
                  "sorted keys") ||
        !r.malloc(reinterpret_cast<void**>(&iota), n * sizeof(uint32_t),
                  "sort iota") ||
        !r.malloc(reinterpret_cast<void**>(&sIdx), n * sizeof(uint32_t),
                  "sorted idx") ||
        !r.malloc(reinterpret_cast<void**>(&gT), n * sizeof(float),
                  "gather tsdf") ||
        !r.malloc(reinterpret_cast<void**>(&gW), n * sizeof(float),
                  "gather weight") ||
        !r.malloc(reinterpret_cast<void**>(&dN), sizeof(unsigned long long),
                  "compact count")) {
        return false;
    }
    if (!cudaOk(cudaMemset(dN, 0, sizeof(unsigned long long)), "compact count zero"))
        return false;
    compactKernel<<<gridOf(cap), kBlock>>>(t.keys, t.tsdf, t.weight, cap, cK, cT,
                                           cW, dN);
    if (!cudaOk(cudaGetLastError(), "compactKernel launch")) return false;
    unsigned long long m = 0;
    if (!cudaOk(cudaMemcpy(&m, dN, sizeof(unsigned long long),
                           cudaMemcpyDeviceToHost), "compact count D2H"))
        return false;
    if (size_t(m) != n) {   // 计数漂移＝槽内容与 d_count 脱钩（状态已毁）
        CALIB_LOG_ERROR("compact count drift: {} != occupied {}", size_t(m), n);
        return false;
    }
    iotaKernel<<<gridOf(n), kBlock>>>(iota, n);
    if (!cudaOk(cudaGetLastError(), "iotaKernel launch")) return false;
    size_t tmpBytes = 0;
    if (!cudaOk(cub::DeviceRadixSort::SortPairs(
                    nullptr, tmpBytes, cK, sK, iota, sIdx, int(n)),
                "cub temp size query"))
        return false;
    void* tmp = nullptr;
    if (!r.malloc(&tmp, tmpBytes, "cub temp")) return false;
    if (!cudaOk(cub::DeviceRadixSort::SortPairs(tmp, tmpBytes, cK, sK, iota, sIdx,
                                                int(n)), "cub SortPairs"))
        return false;
    gatherPairKernel<<<gridOf(n), kBlock>>>(sIdx, n, cT, cW, gT, gW);
    if (!cudaOk(cudaGetLastError(), "gatherPairKernel launch")) return false;
    out.keys = sK;
    out.tsdf = gT;
    out.weight = gW;
    out.n = n;
    return true;
}

}  // namespace

// ============================================================
// host API
// ============================================================

bool cudaAvailable() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) return false;
    return cudaSetDevice(0) == cudaSuccess && cudaFree(0) == cudaSuccess;
}

Table tableCreate(size_t cap) {
    Table t;
    if (cap < 1) {
        CALIB_LOG_ERROR("tableCreate: invalid cap={} (must be >=1)", cap);
        t.error = kErrAlloc;
        return t;
    }
    uint64_t* keys = nullptr;
    float* tsdf = nullptr;
    float* weight = nullptr;
    unsigned long long* dCount = nullptr;
    uint32_t* dError = nullptr;
    // 261103【分配全检】链式逐检（allocateHash 先例）：任一失败＝清残＋空表＋err
    const cudaError_t e1 = cudaMalloc(&keys, cap * sizeof(uint64_t));
    const cudaError_t e2 = e1 == cudaSuccess
        ? cudaMalloc(&tsdf, cap * sizeof(float)) : cudaSuccess;
    const cudaError_t e3 = e2 == cudaSuccess
        ? cudaMalloc(&weight, cap * sizeof(float)) : cudaSuccess;
    const cudaError_t e4 = e3 == cudaSuccess
        ? cudaMalloc(&dCount, sizeof(unsigned long long)) : cudaSuccess;
    const cudaError_t e5 = e4 == cudaSuccess
        ? cudaMalloc(&dError, sizeof(uint32_t)) : cudaSuccess;
    if (e1 != cudaSuccess || e2 != cudaSuccess || e3 != cudaSuccess ||
        e4 != cudaSuccess || e5 != cudaSuccess) {
        if (keys) cudaFree(keys);
        if (tsdf) cudaFree(tsdf);
        if (weight) cudaFree(weight);
        if (dCount) cudaFree(dCount);
        if (dError) cudaFree(dError);
        const char* s = e1 != cudaSuccess ? cudaGetErrorString(e1)
                      : e2 != cudaSuccess ? cudaGetErrorString(e2)
                      : e3 != cudaSuccess ? cudaGetErrorString(e3)
                      : e4 != cudaSuccess ? cudaGetErrorString(e4)
                                          : cudaGetErrorString(e5);
        CALIB_LOG_ERROR("tableCreate({} slots) alloc failed: {}", cap, s);
        t.error = kErrAlloc;
        return t;
    }
    if (!cudaOk(cudaMemset(keys, 0, cap * sizeof(uint64_t)), "init keys zero") ||
        !cudaOk(cudaMemset(dCount, 0, sizeof(unsigned long long)),
                "init count zero") ||
        !cudaOk(cudaMemset(dError, 0, sizeof(uint32_t)), "init errflag zero")) {
        cudaFree(keys);
        cudaFree(tsdf);
        cudaFree(weight);
        cudaFree(dCount);
        cudaFree(dError);
        t.error = kErrCuda;
        return t;
    }
    t.keys = keys;
    t.tsdf = tsdf;
    t.weight = weight;
    t.capacity = cap;
    t.d_count = dCount;
    t.d_error = dError;
    return t;
}

void tableDestroy(Table& t) {
    if (t.keys) { cudaFree(t.keys); t.keys = nullptr; }
    if (t.tsdf) { cudaFree(t.tsdf); t.tsdf = nullptr; }
    if (t.weight) { cudaFree(t.weight); t.weight = nullptr; }
    if (t.d_count) { cudaFree(t.d_count); t.d_count = nullptr; }
    if (t.d_error) { cudaFree(t.d_error); t.d_error = nullptr; }
    t.capacity = 0;
    t.occupied = 0;
    t.error = kErrNone;
}

void tableClear(Table& t) {
    if (!t.keys || !t.d_count || !t.d_error) return;   // 空表拒清（死对象纪律）
    if (!cudaOk(cudaMemset(t.keys, 0, t.capacity * sizeof(uint64_t)),
                "clear keys") ||
        !cudaOk(cudaMemset(t.d_count, 0, sizeof(unsigned long long)),
                "clear count") ||
        !cudaOk(cudaMemset(t.d_error, 0, sizeof(uint32_t)), "clear errflag")) {
        t.error |= kErrCuda;   // 清不干净＝sticky（occupied 已不可信）
        return;
    }
    t.occupied = 0;
    t.error = kErrNone;        // 新起始（文档钉子：Clear 复位错误）
}

size_t tablePollState(Table& t) {
    if (!t.d_count || !t.d_error) return t.occupied;   // 空表无设备态
    unsigned long long c = 0;
    uint32_t e = 0;
    const cudaError_t e1 =
        cudaMemcpy(&c, t.d_count, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    const cudaError_t e2 =
        cudaMemcpy(&e, t.d_error, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    if (e1 != cudaSuccess || e2 != cudaSuccess) {
        CALIB_LOG_ERROR("poll D2H failed: {}",
                        cudaGetErrorString(e1 != cudaSuccess ? e1 : e2));
        t.error |= kErrCuda;
        return t.occupied;
    }
    t.occupied = size_t(c);
    t.error |= e;
    return t.occupied;
}

bool tableUpsert(Table& t, const uint64_t* keys, const float* tsdf,
                 const float* weight, size_t n) {
    tablePollState(t);
    if (t.error) return false;   // sticky 拒载
    if (n == 0) return true;
    if (!t.keys || !keys || !tsdf || !weight) {
        CALIB_LOG_ERROR("upsert null ptr: t.keys={} in={}",
                        static_cast<void*>(t.keys),
                        static_cast<const void*>(keys));
        t.error |= kErrCuda;
        return false;
    }
    DevReaper r;
    uint64_t* dK = nullptr;
    float* dT = nullptr;
    float* dW = nullptr;
    if (!r.malloc(reinterpret_cast<void**>(&dK), n * sizeof(uint64_t),
                  "upsert keys stage") ||
        !r.malloc(reinterpret_cast<void**>(&dT), n * sizeof(float),
                  "upsert tsdf stage") ||
        !r.malloc(reinterpret_cast<void**>(&dW), n * sizeof(float),
                  "upsert weight stage")) {
        t.error |= kErrCuda;
        return false;
    }
    if (!cudaOk(cudaMemcpy(dK, keys, n * sizeof(uint64_t), cudaMemcpyHostToDevice),
                "upsert keys H2D") ||
        !cudaOk(cudaMemcpy(dT, tsdf, n * sizeof(float), cudaMemcpyHostToDevice),
                "upsert tsdf H2D") ||
        !cudaOk(cudaMemcpy(dW, weight, n * sizeof(float), cudaMemcpyHostToDevice),
                "upsert weight H2D")) {
        t.error |= kErrCuda;
        return false;
    }
    upsertKernel<<<gridOf(n), kBlock>>>(dK, dT, dW, n, t.keys, t.tsdf, t.weight,
                                        t.capacity, t.d_count, t.d_error);
    if (!cudaOk(cudaGetLastError(), "upsertKernel launch")) {
        t.error |= kErrCuda;
        return false;
    }
    tablePollState(t);           // D2H 同步＋聚合设备错误（含探测超限）
    return t.error == kErrNone;
}

bool tableFind(Table& t, const uint64_t* keys, size_t n, float* tsdfOut,
               float* weightOut, bool* foundOut) {
    tablePollState(t);
    if (t.error) return false;   // sticky 拒载
    if (n == 0) return true;
    if (!t.keys || !keys) {
        CALIB_LOG_ERROR("find null ptr: t.keys={} in={}",
                        static_cast<void*>(t.keys),
                        static_cast<const void*>(keys));
        t.error |= kErrCuda;
        return false;
    }
    DevReaper r;
    uint64_t* dK = nullptr;
    float* dT = nullptr;
    float* dW = nullptr;
    bool* dF = nullptr;
    if (!r.malloc(reinterpret_cast<void**>(&dK), n * sizeof(uint64_t),
                  "find keys stage") ||
        !r.malloc(reinterpret_cast<void**>(&dT), n * sizeof(float),
                  "find tsdf stage") ||
        !r.malloc(reinterpret_cast<void**>(&dW), n * sizeof(float),
                  "find weight stage") ||
        !r.malloc(reinterpret_cast<void**>(&dF), n * sizeof(bool),
                  "find found stage")) {
        t.error |= kErrCuda;
        return false;
    }
    if (!cudaOk(cudaMemcpy(dK, keys, n * sizeof(uint64_t), cudaMemcpyHostToDevice),
                "find keys H2D")) {
        t.error |= kErrCuda;
        return false;
    }
    findKernel<<<gridOf(n), kBlock>>>(dK, n, t.keys, t.capacity, t.tsdf, t.weight,
                                      dT, dW, dF, t.d_error);
    if (!cudaOk(cudaGetLastError(), "findKernel launch")) {
        t.error |= kErrCuda;
        return false;
    }
    tablePollState(t);   // 同步＋先查错（错则输出不可信，不 D2H）
    if (t.error) return false;
    // miss 契约：未命中的输出槽**不写**——先取 found 旗标，再按位散布
    // （整块 D2H 会把内核未写的未初始化暂存灌进用户输出）
    std::vector<unsigned char> fStg(n);
    if (!cudaOk(cudaMemcpy(fStg.data(), dF, n * sizeof(bool),
                           cudaMemcpyDeviceToHost), "find found D2H")) {
        t.error |= kErrCuda;
        return false;
    }
    if (foundOut)
        for (size_t i = 0; i < n; ++i) foundOut[i] = fStg[i] != 0;
    if (tsdfOut) {
        std::vector<float> stg(n);
        if (!cudaOk(cudaMemcpy(stg.data(), dT, n * sizeof(float),
                               cudaMemcpyDeviceToHost), "find tsdf D2H")) {
            t.error |= kErrCuda;
            return false;
        }
        for (size_t i = 0; i < n; ++i)
            if (fStg[i]) tsdfOut[i] = stg[i];
    }
    if (weightOut) {
        std::vector<float> stg(n);
        if (!cudaOk(cudaMemcpy(stg.data(), dW, n * sizeof(float),
                               cudaMemcpyDeviceToHost), "find weight D2H")) {
            t.error |= kErrCuda;
            return false;
        }
        for (size_t i = 0; i < n; ++i)
            if (fStg[i]) weightOut[i] = stg[i];
    }
    return true;
}

bool tableGrowIfNeeded(Table& t) {
    tablePollState(t);
    if (t.error) return false;   // sticky 拒载
    if (!t.keys) return false;
    while (double(t.occupied) >
           kGrowLoadFactor * double(t.capacity)) {   // Task 11 Phase A：0.7→0.5
        if (t.growBy == 0) {     // 增量 0＝无法扩（防死循环）
            CALIB_LOG_ERROR(
                "grow blocked: growBy=0, occupied {} > {}*cap {}", t.occupied,
                kGrowLoadFactor, t.capacity);
            t.error |= kErrCuda;
            return false;
        }
        const auto t0 = std::chrono::steady_clock::now();   // 扩容全程 wall 计时
        const size_t oldCap = t.capacity;
        DevReaper r;
        SortedKeys s;
        if (!compactAndSort(t, r, s)) {
            t.error |= kErrCuda;
            return false;
        }
        const size_t newCap = t.capacity + t.growBy;
        uint64_t* nK = nullptr;
        float* nT = nullptr;
        float* nW = nullptr;
        const cudaError_t e1 = cudaMalloc(&nK, newCap * sizeof(uint64_t));
        const cudaError_t e2 = e1 == cudaSuccess
            ? cudaMalloc(&nT, newCap * sizeof(float)) : cudaSuccess;
        const cudaError_t e3 = e2 == cudaSuccess
            ? cudaMalloc(&nW, newCap * sizeof(float)) : cudaSuccess;
        const auto fail = [&](uint32_t bit) {   // 转移所有权前的失败清残
            if (nK) cudaFree(nK);
            if (nT) cudaFree(nT);
            if (nW) cudaFree(nW);
            t.error |= bit;
            return false;
        };
        if (e1 != cudaSuccess || e2 != cudaSuccess || e3 != cudaSuccess) {
            const char* msg = e1 != cudaSuccess ? cudaGetErrorString(e1)
                            : e2 != cudaSuccess ? cudaGetErrorString(e2)
                                                : cudaGetErrorString(e3);
            CALIB_LOG_ERROR("grow alloc ({} slots) failed: {}", newCap, msg);
            return fail(kErrAlloc);
        }
        if (!cudaOk(cudaMemset(nK, 0, newCap * sizeof(uint64_t)),
                    "grow keys zero"))
            return fail(kErrCuda);
        if (!cudaOk(cudaMemset(t.d_count, 0, sizeof(unsigned long long)),
                    "grow count reset"))
            return fail(kErrCuda);
        replayInsertKernel<<<1, 1>>>(s.keys, s.tsdf, s.weight, s.n, nK, nT, nW,
                                     newCap, t.d_count, t.d_error);
        if (!cudaOk(cudaGetLastError(), "replayInsertKernel launch"))
            return fail(kErrCuda);
        cudaFree(t.keys);   // 旧表退役（转移后失败不回滚——错误态 sticky）
        cudaFree(t.tsdf);
        cudaFree(t.weight);
        t.keys = nK;
        t.tsdf = nT;
        t.weight = nW;
        t.capacity = newCap;
        tablePollState(t);
        if (t.error) return false;
        if (t.occupied != s.n) {   // 重放后计数应复原（漂移＝状态已毁）
            CALIB_LOG_ERROR("grow replay count drift: {} != {}", t.occupied, s.n);
            t.error |= kErrCuda;
            return false;
        }
        // 成功扩容必须留痕（骨架 rehashGrow 先例）：12M 键重放是秒级事件，
        // 在线编排下无日志的多秒停顿不可接受
        CALIB_LOG_INFO("grow: cap {}->{} keys {} took {:.3f}ms", oldCap, t.capacity,
                       s.n, std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t0).count());
    }
    return true;
}

bool canonicalExport(Table& t, std::vector<CanonicalRecord>& out) {
    out.clear();
    tablePollState(t);
    if (t.error) return false;   // sticky 拒载
    if (t.occupied == 0) return true;
    if (!t.keys) {
        t.error |= kErrCuda;
        return false;
    }
    DevReaper r;
    SortedKeys s;
    if (!compactAndSort(t, r, s)) {
        t.error |= kErrCuda;
        return false;
    }
    CanonicalRecord* dRec = nullptr;
    if (!r.malloc(reinterpret_cast<void**>(&dRec), s.n * sizeof(CanonicalRecord),
                  "export records")) {
        t.error |= kErrCuda;
        return false;
    }
    packRecordsKernel<<<gridOf(s.n), kBlock>>>(s.keys, s.tsdf, s.weight, s.n,
                                               dRec);
    if (!cudaOk(cudaGetLastError(), "packRecordsKernel launch")) {
        t.error |= kErrCuda;
        return false;
    }
    out.resize(s.n);
    if (!cudaOk(cudaMemcpy(out.data(), dRec, s.n * sizeof(CanonicalRecord),
                           cudaMemcpyDeviceToHost), "export D2H")) {
        out.clear();
        t.error |= kErrCuda;
        return false;
    }
    return true;
}

const char* errorText(uint32_t bits) {
    if (bits & kErrProbeOverflow) return "probe-overflow";
    if (bits & kErrAlloc) return "alloc";
    if (bits & kErrCuda) return "cuda";
    return bits == kErrNone ? "none" : "unknown";
}

}  // namespace vfg
