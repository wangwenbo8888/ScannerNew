// live_mesh_engine.cu — LiveMeshEngine.dll 实现（GPU 实时构网 + CPU 兜底 + CUDA-GL 互操作）
// ----------------------------------------------------------------------------
// 上游冻结件 im/src/gpu/* 逐字节不改；宿主 im_gpu_host.cu 整体 #include 编入本 TU。
// 相对沙盒 view/gpu_engine.cu 的两处改进：
//   1. 直连顶点流直接从 CollectLiveTrisKernel 的原始下标 + m_.dev.pos 展开
//      （修正沙盒版在 RemapTriKernel 之后仍用 m_.dev.pos 的潜在错位，同时省 2 个核＋1 次同步）；
//   2. 每帧精确累加世界系包围盒 bbox[6] 随更新下发，根治 OSG 视锥裁剪与取景失效。
// ----------------------------------------------------------------------------
#include "live_mesh_api.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <thread>
#include <unordered_map>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <GL/gl.h>
#include <cuda_gl_interop.h>
#include <cuda_runtime.h>

#include "im/im_api.h"
#include "im/im_types.h"
#include "im/src/gpu/im_gpu_host.cu"

namespace jmw::livemesh {
namespace {

using Clock = std::chrono::steady_clock;
inline double msSince(Clock::time_point a) {
    return std::chrono::duration<double, std::milli>(Clock::now() - a).count();
}

static_assert(sizeof(im::PointRecord) == sizeof(imgpu::PointRecord), "PointRecord size");
static_assert(offsetof(im::PointRecord, key) == offsetof(imgpu::PointRecord, key), "key");
static_assert(offsetof(im::PointRecord, w1) == offsetof(imgpu::PointRecord, w1), "w1");
static_assert(offsetof(im::PointRecord, n1) == offsetof(imgpu::PointRecord, n1), "n1");
static_assert(offsetof(im::PointRecord, s) == offsetof(imgpu::PointRecord, s), "s");
static_assert(offsetof(im::PointRecord, w2) == offsetof(imgpu::PointRecord, w2), "w2");
static_assert(offsetof(im::PointRecord, n2) == offsetof(imgpu::PointRecord, n2), "n2");
static_assert(offsetof(im::PointRecord, t) == offsetof(imgpu::PointRecord, t), "t");

constexpr int kMaxCellsPerFrame = 200000;
constexpr uint64_t kEmptyKey = std::numeric_limits<uint64_t>::max();
constexpr float kMaxVoxelWeight = 48.0f;  // 单格累计权重上限：既防换视角单帧打穿旧面，又允许持续重扫平滑修正
// 261213 孤立角点导出门限：单颗孤立点在 2×2×2 窄带里均摊到 8 个角点仅 ~0.145/角；
// 要求累计权重 >= 0.25（约 ≥2 颗邻点支撑或贴近角点）才导出卡片，避免 0.1/0.2mm 稀疏扫描时
// 每颗孤立点凭空裹出 ~4 倍碎三角面，而 0.4/1.0mm 正常曲面和扫密后的 0.1mm 区域零损失。
constexpr float kMinExportWeight = 0.25f;

/// 261212 跨帧加权 TSDF 窄带（2×2×2 格点）累积器：
///   - 每个三维点写入其所在立方体的 8 个角点（表面两侧一正一负，激活上游 InterpSDKernel
///     精确零面插值，根治「斜面/特定象限单遍少一半面」）；
///   - 每格维护跨帧加权平均 (w, n, weight) 与同面夹角门（dot >= 0），根治「换视角稀疏重扫
///     导致 w 翻号、驱逐已成三角面」；
///   - 开放寻址扁平表（32 B/槽，touchGen 复用零逐帧堆分配）兼顾速度与 3000 万点内存预算。
class VoxelTsdfAccumulator {
public:
    VoxelTsdfAccumulator() {
        slots_.resize(kInitCap);
        mask_ = kInitCap - 1;
        touched_.reserve(32768);
        carvedEvict_.reserve(4096);
    }

    /// 261213 配置抗噪参数：minHitFrames＝跨帧最小独立命中帧数（1..16）；
    /// carveSteps＝视线自由空间雕刻步数（0..16，0＝关）
    void setNoiseFilter(int minHitFrames, int carveSteps) {
        minHitFrames_ = static_cast<uint16_t>(std::max(1, std::min(16, minHitFrames)));
        carveSteps_ = std::max(0, std::min(16, carveSteps));
    }

    size_t carvedTotal() const noexcept { return carvedTotal_; }

    int ingestFrame(const float* xyzCam, int nPts,
                    const double R[9], const double T[3],
                    float grid, std::vector<im::PointRecord>& out,
                    bool& bboxValid, double bbox[6]) {
        out.clear();
        if (!xyzCam || nPts <= 0 || grid <= 0.0f) return 0;

        if (++frameGen_ == 0) {
            for (auto& s : slots_) {
                s.touchGen = 0;
                s.carveGen = 0;
            }
            frameGen_ = 1;
        }
        touched_.clear();
        carvedEvict_.clear();

        const double invGrid = 1.0 / static_cast<double>(grid);
        const double r00 = R[0], r01 = R[1], r02 = R[2], t0 = T[0];
        const double r10 = R[3], r11 = R[4], r12 = R[5], t1 = T[1];
        const double r20 = R[6], r21 = R[7], r22 = R[8], t2 = T[2];

        for (int i = 0; i < nPts; ++i) {
            const double px = xyzCam[3 * i + 0];
            const double py = xyzCam[3 * i + 1];
            const double pz = xyzCam[3 * i + 2];
            if (!(std::isfinite(px) && std::isfinite(py) && std::isfinite(pz))) continue;
            const double wx = r00 * px + r01 * py + r02 * pz + t0;
            const double wy = r10 * px + r11 * py + r12 * pz + t1;
            const double wz = r20 * px + r21 * py + r22 * pz + t2;

            if (!bboxValid) {
                bbox[0] = bbox[3] = wx;
                bbox[1] = bbox[4] = wy;
                bbox[2] = bbox[5] = wz;
                bboxValid = true;
            } else {
                if (wx < bbox[0]) bbox[0] = wx; else if (wx > bbox[3]) bbox[3] = wx;
                if (wy < bbox[1]) bbox[1] = wy; else if (wy > bbox[4]) bbox[4] = wy;
                if (wz < bbox[2]) bbox[2] = wz; else if (wz > bbox[5]) bbox[5] = wz;
            }

            double nx = t0 - wx, ny = t1 - wy, nz = t2 - wz;
            const double nl = std::sqrt(nx * nx + ny * ny + nz * nz);
            if (nl < 1e-12) continue;
            const float fnx = static_cast<float>(nx / nl);
            const float fny = static_cast<float>(ny / nl);
            const float fnz = static_cast<float>(nz / nl);

            const double gx = wx * invGrid;
            const double gy = wy * invGrid;
            const double gz = wz * invGrid;
            const int32_t cx = static_cast<int32_t>(std::floor(gx));
            const int32_t cy = static_cast<int32_t>(std::floor(gy));
            const int32_t cz = static_cast<int32_t>(std::floor(gz));
            const float fx = static_cast<float>(gx - static_cast<double>(cx));
            const float fy = static_cast<float>(gy - static_cast<double>(cy));
            const float fz = static_cast<float>(gz - static_cast<double>(cz));

            const float wxArr[2] = {0.05f + 0.95f * (1.0f - fx), 0.05f + 0.95f * fx};
            const float wyArr[2] = {0.05f + 0.95f * (1.0f - fy), 0.05f + 0.95f * fy};
            const float wzArr[2] = {0.05f + 0.95f * (1.0f - fz), 0.05f + 0.95f * fz};

            for (int dz = 0; dz <= 1; ++dz) {
                const float oz = (fz - static_cast<float>(dz)) * grid;
                for (int dy = 0; dy <= 1; ++dy) {
                    const float oy = (fy - static_cast<float>(dy)) * grid;
                    const float wyz = wyArr[dy] * wzArr[dz];
                    for (int dx = 0; dx <= 1; ++dx) {
                        const float ox = (fx - static_cast<float>(dx)) * grid;
                        const uint64_t key = im::PackCube(cx + dx, cy + dy, cz + dz);
                        if (static_cast<int64_t>(key) < 1) continue;
                        const float wVal = ox * fnx + oy * fny + oz * fnz;
                        const float wt = wxArr[dx] * wyz;
                        accumulate_(key, wVal, fnx, fny, fnz, wt);
                    }
                }
            }
        }

        // 261213 视线自由空间雕刻（Free-Space Carving）：
        // 仅允许已达跨帧支撑门的真表面格向相机方向回退 step=2..(2+carveSteps-1) 格只读探测；
        // 命中同朝向（dot>0.3）且本帧未作为表面命中的旧格时累加独立穿透帧数 carveHits；
        // 当穿透帧数 >= max(2, 2*hitFrames) 时判为表面前方浮噪，置空并向 im 发 -2*grid 驱逐卡
        //（find_neighbors FallbackSd 保证 -2*grid 在所有 8 角均 <0，直接清除旧三角面且零假面）
        if (carveSteps_ > 0 && !touched_.empty()) {
            const float evictW = -2.0f * grid;
            for (uint32_t idx : touched_) {
                const Slot& u = slots_[idx];
                if (u.carved || u.weight < kMinExportWeight || u.hitFrames < minHitFrames_) continue;
                const float unl = std::sqrt(u.nx * u.nx + u.ny * u.ny + u.nz * u.nz);
                if (unl < 1e-6f) continue;
                const float unx = u.nx / unl;
                const float uny = u.ny / unl;
                const float unz = u.nz / unl;
                int32_t ux = 0, uy = 0, uz = 0;
                im::UnpackCube(u.key, ux, uy, uz);
                for (int step = 2; step < 2 + carveSteps_; ++step) {
                    const int32_t qx = ux + static_cast<int32_t>(std::lround(unx * static_cast<float>(step)));
                    const int32_t qy = uy + static_cast<int32_t>(std::lround(uny * static_cast<float>(step)));
                    const int32_t qz = uz + static_cast<int32_t>(std::lround(unz * static_cast<float>(step)));
                    const uint64_t qk = im::PackCube(qx, qy, qz);
                    if (static_cast<int64_t>(qk) < 1) continue;
                    size_t pos = hashKey_(qk) & mask_;
                    while (true) {
                        Slot& c = slots_[pos];
                        if (c.key == kEmptyKey) break;
                        if (c.key == qk) {
                            if (!c.carved && c.touchGen != frameGen_) {
                                const float cnl = std::sqrt(c.nx * c.nx + c.ny * c.ny + c.nz * c.nz);
                                const float cdot = (cnl > 1e-6f)
                                    ? (c.nx * unx + c.ny * uny + c.nz * unz) / cnl
                                    : 1.0f;
                                if (cdot > 0.3f && c.carveGen != frameGen_) {
                                    c.carveGen = frameGen_;
                                    if (c.carveHits < 65000u) ++c.carveHits;
                                    const uint32_t need = std::max<uint32_t>(
                                        2u, static_cast<uint32_t>(c.hitFrames) * 2u);
                                    if (static_cast<uint32_t>(c.carveHits) >= need) {
                                        c.carved = 1;
                                        c.weight = 0.0f;
                                        c.w = evictW;
                                        ++carvedTotal_;
                                        if (c.exported) {
                                            c.exported = 0;
                                            carvedEvict_.push_back(static_cast<uint32_t>(pos));
                                        }
                                    }
                                }
                            }
                            break;
                        }
                        pos = (pos + 1) & mask_;
                    }
                }
            }
        }

        out.reserve(touched_.size() + carvedEvict_.size());
        for (uint32_t idx : touched_) {
            Slot& s = slots_[idx];
            if (s.carved || s.weight < kMinExportWeight || s.hitFrames < minHitFrames_) continue;
            const float nl = std::sqrt(s.nx * s.nx + s.ny * s.ny + s.nz * s.nz);
            if (nl < 1e-6f) continue;
            const float invNl = 1.0f / nl;
            im::PointRecord r{};
            r.key = s.key;
            r.w1 = s.w;
            r.n1[0] = s.nx * invNl;
            r.n1[1] = s.ny * invNl;
            r.n1[2] = s.nz * invNl;
            r.s = 0.0f;
            r.w2 = im::kValidBound;
            r.n2[0] = r.n2[1] = r.n2[2] = 0.0f;
            r.t = 0.0f;
            s.exported = 1;
            out.push_back(r);
        }
        for (uint32_t idx : carvedEvict_) {
            if (out.size() >= static_cast<size_t>(kMaxCellsPerFrame)) break;
            const Slot& s = slots_[idx];
            const float nl = std::sqrt(s.nx * s.nx + s.ny * s.ny + s.nz * s.nz);
            const float invNl = (nl > 1e-6f) ? (1.0f / nl) : 0.0f;
            im::PointRecord r{};
            r.key = s.key;
            r.w1 = -2.0f * grid;
            r.n1[0] = (invNl > 0.0f) ? (s.nx * invNl) : 0.0f;
            r.n1[1] = (invNl > 0.0f) ? (s.ny * invNl) : 0.0f;
            r.n1[2] = (invNl > 0.0f) ? (s.nz * invNl) : 1.0f;
            r.s = 0.0f;
            r.w2 = im::kValidBound;
            r.n2[0] = r.n2[1] = r.n2[2] = 0.0f;
            r.t = 0.0f;
            out.push_back(r);
        }
        return static_cast<int>(out.size());
    }

    /// 261212 续采删除定案同步：擦除距离任一已删位置 <= max(tolMm, grid) 的体素槽位，
    /// 并原地重建紧凑哈希表（无墓碑退化）；返回被擦除的体素数。
    size_t eraseNear(const float* worldXyz, size_t nPts, float grid, float tolMm) {
        if (!worldXyz || nPts == 0 || grid <= 0.0f || size_ == 0) return 0;
        const double invGrid = 1.0 / static_cast<double>(grid);
        // 1) 将已删位置量化到体素格键并去重排序（O(N log N)，百万点 ~25ms）
        std::vector<uint64_t> delKeys;
        delKeys.reserve(nPts);
        for (size_t i = 0; i < nPts; ++i) {
            const double px = worldXyz[3 * i + 0];
            const double py = worldXyz[3 * i + 1];
            const double pz = worldXyz[3 * i + 2];
            if (!(std::isfinite(px) && std::isfinite(py) && std::isfinite(pz))) continue;
            const int32_t cx = static_cast<int32_t>(std::llround(px * invGrid));
            const int32_t cy = static_cast<int32_t>(std::llround(py * invGrid));
            const int32_t cz = static_cast<int32_t>(std::llround(pz * invGrid));
            delKeys.push_back(im::PackCube(cx, cy, cz));
        }
        if (delKeys.empty()) return 0;
        std::sort(delKeys.begin(), delKeys.end());
        delKeys.erase(std::unique(delKeys.begin(), delKeys.end()), delKeys.end());

        // 2) 建扁平开放寻址表供 O(1) 邻域反查（体素角点 ±1 邻面覆盖 tolMm + 2x2x2 窄带）
        size_t delCap = 1024;
        while (delCap < delKeys.size() * 2) delCap <<= 1;
        std::vector<uint64_t> delSet(delCap, kEmptyKey);
        const size_t delMask = delCap - 1;
        for (uint64_t k : delKeys) {
            size_t p = hashKey_(k) & delMask;
            while (delSet[p] != kEmptyKey) p = (p + 1) & delMask;
            delSet[p] = k;
        }
        auto hasDel = [&](uint64_t k) -> bool {
            size_t p = hashKey_(k) & delMask;
            while (true) {
                const uint64_t v = delSet[p];
                if (v == k) return true;
                if (v == kEmptyKey) return false;
                p = (p + 1) & delMask;
            }
        };

        const int reach = (tolMm > grid * 1.25f) ? 2 : 1;
        std::vector<Slot> next(slots_.size());
        size_t kept = 0, removed = 0;
        for (const Slot& s : slots_) {
            if (s.key == kEmptyKey) continue;
            int32_t x, y, z;
            im::UnpackCube(s.key, x, y, z);
            bool hit = hasDel(s.key);
            if (!hit) {
                static constexpr int kDirs[6][3] = {
                    {-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}};
                for (int r = 1; r <= reach && !hit; ++r) {
                    for (int d = 0; d < 6; ++d) {
                        if (hasDel(im::PackCube(x + kDirs[d][0] * r,
                                                y + kDirs[d][1] * r,
                                                z + kDirs[d][2] * r))) {
                            hit = true;
                            break;
                        }
                    }
                }
            }
            if (hit) {
                ++removed;
                continue;
            }
            size_t pos = hashKey_(s.key) & mask_;
            while (next[pos].key != kEmptyKey) pos = (pos + 1) & mask_;
            next[pos] = s;
            next[pos].touchGen = 0;
            ++kept;
        }
        slots_.swap(next);
        size_ = kept;
        touched_.clear();
        return removed;
    }

    /// 导出当前全部活体素卡片（按 cx 排序，便于超 18 万张时分批带 1 层重叠无缝重建）
    void exportAllCards(std::vector<im::PointRecord>& out, float grid,
                        bool& bboxValid, double bbox[6]) const {
        out.clear();
        bboxValid = false;
        if (size_ == 0) return;
        out.reserve(size_);
        for (const Slot& s : slots_) {
            if (s.key == kEmptyKey || s.carved || s.weight < kMinExportWeight || s.hitFrames < minHitFrames_) continue;
            const float nl = std::sqrt(s.nx * s.nx + s.ny * s.ny + s.nz * s.nz);
            if (nl < 1e-6f) continue;
            const float invNl = 1.0f / nl;
            im::PointRecord r{};
            r.key = s.key;
            r.w1 = s.w;
            r.n1[0] = s.nx * invNl;
            r.n1[1] = s.ny * invNl;
            r.n1[2] = s.nz * invNl;
            r.s = 0.0f;
            r.w2 = im::kValidBound;
            r.n2[0] = r.n2[1] = r.n2[2] = 0.0f;
            r.t = 0.0f;
            out.push_back(r);

            int32_t x, y, z;
            im::UnpackCube(s.key, x, y, z);
            const double wx = static_cast<double>(x) * grid;
            const double wy = static_cast<double>(y) * grid;
            const double wz = static_cast<double>(z) * grid;
            if (!bboxValid) {
                bbox[0] = bbox[3] = wx;
                bbox[1] = bbox[4] = wy;
                bbox[2] = bbox[5] = wz;
                bboxValid = true;
            } else {
                if (wx < bbox[0]) bbox[0] = wx; else if (wx > bbox[3]) bbox[3] = wx;
                if (wy < bbox[1]) bbox[1] = wy; else if (wy > bbox[4]) bbox[4] = wy;
                if (wz < bbox[2]) bbox[2] = wz; else if (wz > bbox[5]) bbox[5] = wz;
            }
        }
        std::sort(out.begin(), out.end(), [](const im::PointRecord& a, const im::PointRecord& b) {
            int32_t ax, ay, az, bx, by, bz;
            im::UnpackCube(a.key, ax, ay, az);
            im::UnpackCube(b.key, bx, by, bz);
            if (ax != bx) return ax < bx;
            if (ay != by) return ay < by;
            return az < bz;
        });
    }

private:
    static constexpr size_t kInitCap = 1u << 18;   // 262,144 槽（8 MB 起步）
    static constexpr size_t kMaxCap  = 1u << 26;   // 67,108,864 槽（2 GB 上限，匹配 3000 万 GPU 顶点）

    struct Slot {
        uint64_t key = kEmptyKey;
        float w = 0.0f;
        float nx = 0.0f, ny = 0.0f, nz = 0.0f;
        float weight = 0.0f;
        uint32_t touchGen = 0;
        uint32_t carveGen = 0;
        uint16_t hitFrames = 0;    // 独立命中帧数（同帧多点只计 1 帧）
        uint16_t carveHits = 0;    // 独立穿透帧数（后方已确认表面视线穿过次数）
        uint8_t  exported = 0;     // 是否曾导出给 im（雕刻时仅曾导出过的格需发驱逐卡）
        uint8_t  carved = 0;       // 是否已被自由空间雕刻清空
    };

    static inline size_t hashKey_(uint64_t k) noexcept {
        k ^= k >> 33;
        k *= 0xff51afd7ed558ccdULL;
        k ^= k >> 33;
        k *= 0xc4ceb9fe1a85ec53ULL;
        k ^= k >> 33;
        return static_cast<size_t>(k);
    }

    void rehash_() {
        const size_t newCap = slots_.size() * 2;
        if (newCap > kMaxCap) return;
        std::vector<Slot> next(newCap);
        const size_t newMask = newCap - 1;
        touched_.clear();
        for (const Slot& old : slots_) {
            if (old.key == kEmptyKey) continue;
            size_t pos = hashKey_(old.key) & newMask;
            while (next[pos].key != kEmptyKey) pos = (pos + 1) & newMask;
            next[pos] = old;
            if (old.touchGen == frameGen_ && touched_.size() < static_cast<size_t>(kMaxCellsPerFrame)) {
                touched_.push_back(static_cast<uint32_t>(pos));
            }
        }
        slots_.swap(next);
        mask_ = newMask;
    }

    inline void accumulate_(uint64_t key, float wVal,
                            float fnx, float fny, float fnz, float wt) {
        if (size_ * 10 >= slots_.size() * 6 && slots_.size() < kMaxCap) {
            rehash_();
        }
        size_t pos = hashKey_(key) & mask_;
        while (true) {
            Slot& s = slots_[pos];
            if (s.key == key) {
                if (s.carved) {
                    // 曾被自由空间雕刻清空的格若再次被真实扫到，从第 1 帧重新起计
                    //（单帧偶发噪点 hitFrames=1 仍被 minHitFrames 挡住，真表面多帧重扫可恢复）
                    s.carved = 0;
                    s.w = wVal;
                    s.nx = fnx;
                    s.ny = fny;
                    s.nz = fnz;
                    s.weight = wt;
                    s.hitFrames = 1;
                    s.carveHits = 0;
                    s.touchGen = frameGen_;
                    if (touched_.size() < static_cast<size_t>(kMaxCellsPerFrame)) {
                        touched_.push_back(static_cast<uint32_t>(pos));
                    }
                    return;
                }
                // 已有体素：同面门（夹角 <= 90°）防薄壁反面污染，跨帧加权平滑
                const float dot = s.nx * fnx + s.ny * fny + s.nz * fnz;
                if (dot < 0.0f) return;
                const float wOld = s.weight;
                const float wSum = wOld + wt;
                const float alpha = wt / wSum;
                s.w += (wVal - s.w) * alpha;
                s.nx += (fnx - s.nx) * alpha;
                s.ny += (fny - s.ny) * alpha;
                s.nz += (fnz - s.nz) * alpha;
                s.weight = (wSum < kMaxVoxelWeight) ? wSum : kMaxVoxelWeight;
                if (s.touchGen != frameGen_) {
                    s.touchGen = frameGen_;
                    if (s.hitFrames < 65000u) ++s.hitFrames;
                    if (touched_.size() < static_cast<size_t>(kMaxCellsPerFrame)) {
                        touched_.push_back(static_cast<uint32_t>(pos));
                    }
                }
                return;
            }
            if (s.key == kEmptyKey) {
                // 表近满（达最大容量上限 85%）时停止新建，防止退化探查
                if (size_ * 100 >= slots_.size() * 85) return;
                s.key = key;
                s.w = wVal;
                s.nx = fnx;
                s.ny = fny;
                s.nz = fnz;
                s.weight = wt;
                s.touchGen = frameGen_;
                s.carveGen = 0;
                s.hitFrames = 1;
                s.carveHits = 0;
                s.exported = 0;
                s.carved = 0;
                ++size_;
                if (touched_.size() < static_cast<size_t>(kMaxCellsPerFrame)) {
                    touched_.push_back(static_cast<uint32_t>(pos));
                }
                return;
            }
            pos = (pos + 1) & mask_;
        }
    }

    std::vector<Slot> slots_;
    size_t mask_ = 0;
    size_t size_ = 0;
    uint32_t frameGen_ = 0;
    uint16_t minHitFrames_ = 1;
    int carveSteps_ = 0;
    size_t carvedTotal_ = 0;
    std::vector<uint32_t> touched_;
    std::vector<uint32_t> carvedEvict_;
};

// ---- GPU 构网导出内核 ----------------------------------------------------

// 261213 CollectLiveTrisKernel 增加几何合法性守门：任意 Marching Cubes 三角形均产自单个
// grid×grid×grid 立方体，其三条边长理论上严格 <= 4.5*grid；凡越界、非有限或超长拉丝边直接拦截，
// 杜绝任何跨空间超长细线落入渲染流（outCnt[0]=有效面数，outCnt[2]=拦截拉丝面数）
__global__ void CollectLiveTrisKernel(const imgpu::HashEntry* he, int nBuckets,
                                      const int3* tris, const float3* pos,
                                      int vtxCap, float maxEdgeSq,
                                      int* outTri, int* outCnt,
                                      int triCap) {
    const int total = static_cast<int>(gridDim.x * blockDim.x);
    for (int b = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); b < nBuckets;
         b += total) {
        const imgpu::HashEntry* base = he + static_cast<size_t>(b) * 10;
        for (int k = 0; k < 10; ++k) {
            const imgpu::HashEntry& e = base[k];
            if (static_cast<int64_t>(e.key) < 1 || e.m2 == -2) continue;
            int f[6] = {e.m2, e.v[0], e.v[1], e.v[2], e.v[3], e.v[4]};
            for (int s = 0; s < 6; ++s) {
                if (f[s] < 0 || f[s] >= triCap) continue;
                const int3 t = tris[f[s]];
                if (t.x < 0 || t.x >= vtxCap || t.y < 0 || t.y >= vtxCap ||
                    t.z < 0 || t.z >= vtxCap) {
                    atomicAdd(outCnt + 2, 1);
                    continue;
                }
                const float3 p0 = pos[t.x];
                const float3 p1 = pos[t.y];
                const float3 p2 = pos[t.z];
                if (!(isfinite(p0.x) && isfinite(p0.y) && isfinite(p0.z) &&
                      isfinite(p1.x) && isfinite(p1.y) && isfinite(p1.z) &&
                      isfinite(p2.x) && isfinite(p2.y) && isfinite(p2.z))) {
                    atomicAdd(outCnt + 2, 1);
                    continue;
                }
                const float dx01 = p0.x - p1.x, dy01 = p0.y - p1.y, dz01 = p0.z - p1.z;
                const float dx12 = p1.x - p2.x, dy12 = p1.y - p2.y, dz12 = p1.z - p2.z;
                const float dx20 = p2.x - p0.x, dy20 = p2.y - p0.y, dz20 = p2.z - p0.z;
                if (dx01 * dx01 + dy01 * dy01 + dz01 * dz01 > maxEdgeSq ||
                    dx12 * dx12 + dy12 * dy12 + dz12 * dz12 > maxEdgeSq ||
                    dx20 * dx20 + dy20 * dy20 + dz20 * dz20 > maxEdgeSq) {
                    atomicAdd(outCnt + 2, 1);
                    continue;
                }
                const int slot = atomicAdd(outCnt, 1);
                if (slot >= triCap) continue;
                outTri[3 * slot + 0] = t.x;
                outTri[3 * slot + 1] = t.y;
                outTri[3 * slot + 2] = t.z;
            }
        }
    }
}

// 261212 活三角面槽位紧缩核：消除 InsertOccupied 反复重扫同一体素时的 triSlotCursor 泄漏
//（上游仅回收 DeleteEmpty 槽位、未回收更新驱逐槽位；98fps 下 ~1 分钟即撞 800 万上限并开始擦面变疏）。
// 扫描持久占用表 he，把所有存活三角面紧缩拷到 dstTris[0..newCnt) 并原地回写新槽位下标。
__global__ void CompactTriSlotsKernel(imgpu::HashEntry* he, int nBuckets,
                                      const int3* srcTris, int3* dstTris,
                                      int* newCnt, int triCap) {
    const int total = static_cast<int>(gridDim.x * blockDim.x);
    for (int b = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); b < nBuckets;
         b += total) {
        imgpu::HashEntry* base = he + static_cast<size_t>(b) * 10;
        for (int k = 0; k < 10; ++k) {
            imgpu::HashEntry& e = base[k];
            if (static_cast<int64_t>(e.key) < 1 || e.m2 == -2) continue;
            if (e.m2 >= 0 && e.m2 < triCap) {
                const int ns = atomicAdd(newCnt, 1);
                if (ns < triCap) {
                    dstTris[ns] = srcTris[e.m2];
                    e.m2 = ns;
                } else {
                    e.m2 = -3;
                }
            }
            for (int s = 0; s < 5; ++s) {
                const int os = e.v[s];
                if (os >= 0 && os < triCap) {
                    const int ns = atomicAdd(newCnt, 1);
                    if (ns < triCap) {
                        dstTris[ns] = srcTris[os];
                        e.v[s] = ns;
                    } else {
                        e.v[s] = -3;
                    }
                }
            }
        }
    }
}

__global__ void CompactVertsKernel(int* tri, int nIdx, const float3* pos, int* mark,
                                   int* remap, float3* outPos, int* outCnt,
                                   int vtxCap) {
    const int total = static_cast<int>(gridDim.x * blockDim.x);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < nIdx;
         i += total) {
        const int v = tri[i];
        if (v < 0 || v >= vtxCap) {
            tri[i] = -1;
            continue;
        }
        if (atomicExch(&mark[v], 1) == 0) {
            const int nid = atomicAdd(outCnt, 1);
            outPos[nid] = pos[v];
            remap[v] = nid;
        }
    }
}

__global__ void RemapTriKernel(int* tri, int nIdx, const int* remap) {
    const int total = static_cast<int>(gridDim.x * blockDim.x);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < nIdx;
         i += total) {
        const int v = tri[i];
        tri[i] = (v >= 0) ? remap[v] : 0;
    }
}

class GpuMeshWrapper {
public:
    explicit GpuMeshWrapper(float grid) : grid_(grid) {
        m_.quiet = 1;
        const int rc = m_.Initialize(grid);
        if (rc != 0) {
            fail("GpuMesh::Initialize", rc);
            return;
        }
        unsigned int edge[256];
        for (int i = 0; i < 256; ++i) edge[i] = static_cast<unsigned int>(im::kEdgeTable[i]);
        int tri[256][16];
        for (int a = 0; a < 256; ++a)
            for (int b = 0; b < 16; ++b) tri[a][b] = im::kTriTable[a][b];
        imgpu::UploadMCTables(edge, tri);
        triCap_ = m_.dev.triCap;
        // 仅分配一份 dTri_（同步消费，兼作活三角面槽位紧缩暂存；比 3 份省 288MB 显存）
        if (!alloc(reinterpret_cast<void**>(&dTri_), static_cast<size_t>(triCap_) * 3 * sizeof(int), "dTri")) return;
        if (!alloc(reinterpret_cast<void**>(&dCnt_), 3 * sizeof(int), "dCnt")) return;
        // Host 导出专用缓冲（dPos_/dMark_/dRemap_，10M 顶点占 200MB）按需在 extractHost 首次分配，
        // GPU 直连模式零占用
    }

    ~GpuMeshWrapper() {
        cudaFree(dTri_);
        cudaFree(dPos_);
        cudaFree(dMark_);
        cudaFree(dRemap_);
        cudaFree(dCnt_);
        m_.Release();
    }

    bool healthy() const { return ok_; }
    const std::string& lastError() const { return errMsg_; }

    /// 261212 原地重置构网状态（0 次 cudaMalloc/cudaFree），供续采删除定案后重建干净网格。
    bool resetMeshState(std::mutex* devMtx = nullptr) {
        if (!ok_) return false;
        std::unique_lock<std::mutex> dlk;
        if (devMtx) dlk = std::unique_lock<std::mutex>(*devMtx);
        const int rc = m_.ResetStateInPlace();
        if (rc != 0) {
            fail("GpuMesh::ResetStateInPlace", rc);
            return false;
        }
        constructCalls_ = 0;
        lastCompactLive_ = 0;
        return true;
    }

    /// 261212 检查并紧缩 triSlotCursor：消除重复扫描同一体素时的槽位泄漏
    bool maybeCompactTriSlots(bool force = false) {
        if (!ok_) return false;
        int curSlots = 0;
        cudaError_t e = cudaMemcpy(&curSlots, m_.dev.triSlotCursor, sizeof(int), cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) return failCuda("readback triSlotCursor", e);
        const int trigger = (triCap_ * 3) / 4;  // 75%（900 万）触发
        if (!force && (curSlots < trigger || curSlots - lastCompactLive_ < 1000000)) {
            return true;
        }
        e = cudaMemset(dCnt_, 0, sizeof(int));
        if (e != cudaSuccess) return failCuda("memset compact cnt", e);
        CompactTriSlotsKernel<<<256, 256>>>(m_.dev.he, m_.dev.bucketsMain, m_.dev.triScratch,
                                            reinterpret_cast<int3*>(dTri_), dCnt_, triCap_);
        e = cudaGetLastError();
        if (e != cudaSuccess) return failCuda("CompactTriSlots", e);
        int liveTris = 0;
        e = cudaMemcpy(&liveTris, dCnt_, sizeof(int), cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) return failCuda("readback compact liveTris", e);
        if (liveTris > triCap_) liveTris = triCap_;
        if (liveTris > 0) {
            e = cudaMemcpy(m_.dev.triScratch, dTri_,
                           static_cast<size_t>(liveTris) * sizeof(int3),
                           cudaMemcpyDeviceToDevice);
            if (e != cudaSuccess) return failCuda("copy compacted tris", e);
        }
        e = cudaMemcpy(m_.dev.triSlotCursor, &liveTris, sizeof(int), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) return failCuda("reset triSlotCursor", e);
        lastCompactLive_ = liveTris;
        std::fprintf(stderr, "[LiveMesh][GPU] compactTriSlots: %d -> %d (reclaimed %d slots)\n",
                     curSlots, liveTris, std::max(0, curSlots - liveTris));
        return true;
    }

    bool feedAndConstruct(const im::PointRecord* cards, int n, std::mutex* devMtx = nullptr) {
        if (!ok_) return false;
        if (n <= 0 || !cards) return true;
        // 【261212 P16 根修】扫描首几帧其他线程做 CUDA Graph 捕获（~5ms）时，上游
        // GpuMesh 在默认流执行可能短暂撞上 cudaErrorStreamCaptureUnsupported(900) /
        // Invalidated(901)；这是瞬态并发冲突而非显存故障——退让 3ms 重试最多 5 次，
        // 避免误判永久退回 CPU（真机实证：原第 5 帧误退 CPU 后掉帧 1291 帧）。
        for (int attempt = 0; attempt < 5; ++attempt) {
            int rc = 0;
            cudaError_t ce = cudaSuccess;
            {
                // 261213 索引直连下渲染线程直接 D2D 读 m_.dev.pos 与 dTri_，写期间持 devMtx 严格互斥
                std::unique_lock<std::mutex> dlk;
                if (devMtx) dlk = std::unique_lock<std::mutex>(*devMtx);
                (void)cudaGetLastError();
                rc = m_.InsertFramePoints(reinterpret_cast<const imgpu::PointRecord*>(cards), n);
                if (rc == 0) rc = m_.Construct();
                if (rc == 0) {
                    if ((++constructCalls_ & 15) == 0) {
                        if (!maybeCompactTriSlots(false)) return false;
                    }
                    // 确保本帧对 m_.dev.pos 的写入完成后再释放 devMtx
                    if (devMtx) {
                        const cudaError_t se = cudaStreamSynchronize(0);
                        if (se != cudaSuccess) return failCuda("sync feed", se);
                    }
                    return true;
                }
                ce = cudaGetLastError();
            }
            if (ce == cudaErrorStreamCaptureUnsupported ||
                ce == cudaErrorStreamCaptureInvalidated ||
                ce == cudaErrorStreamCaptureImplicit) {
                std::this_thread::sleep_for(std::chrono::milliseconds(3));
                continue;
            }
            fail("InsertOrConstruct", rc);
            return false;
        }
        // 5 次重试仍撞捕获窗：跳过本帧但不杀 GPU 引擎（下一帧继续跑 GPU 直连）
        return true;
    }

    // 261213 模块 A：索引直连导出（glDrawElements：去重顶点 m_.dev.pos + 紧凑索引 dTri_），
    // 彻底移除 3 槽展开顶点汤 dSoup_ 与 ExpandRawSoupKernel，直连显存省 87%（30M 面 5.4GB->0.72GB）
    bool extractDirect(LiveMeshUpdate& out, std::mutex* devMtx = nullptr) {
        if (!ok_) return false;
        std::unique_lock<std::mutex> dlk;
        if (devMtx) dlk = std::unique_lock<std::mutex>(*devMtx);

        int vtxCount = 0;
        cudaError_t e = cudaMemcpy(&vtxCount, m_.dev.vtxCursor, sizeof(int), cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) return failCuda("readback vtxCursor", e);
        if (vtxCount < 0) vtxCount = 0;
        if (vtxCount > m_.dev.vtxCap) vtxCount = m_.dev.vtxCap;

        e = cudaMemset(dCnt_, 0, 3 * sizeof(int));
        if (e != cudaSuccess) return failCuda("memset cnt", e);
        const float maxEdge = 4.5f * grid_;
        if (vtxCount > 0) {
            CollectLiveTrisKernel<<<256, 256>>>(m_.dev.he, m_.dev.bucketsMain, m_.dev.triScratch,
                                                reinterpret_cast<const float3*>(m_.dev.pos),
                                                vtxCount, maxEdge * maxEdge,
                                                dTri_, dCnt_, triCap_);
            e = cudaGetLastError();
            if (e != cudaSuccess) return failCuda("CollectLiveTris", e);
        }
        int cntHost[3] = {0, 0, 0};
        e = cudaMemcpy(cntHost, dCnt_, 3 * sizeof(int), cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) return failCuda("readback nt", e);
        int nt = cntHost[0];
        if (cntHost[2] > 0 && longEdgeLogCount_ < 5) {
            ++longEdgeLogCount_;
            std::fprintf(stderr, "[LiveMesh][GPU] CollectLiveTris guarded %d long/invalid tris (grid=%.3fmm)\n",
                         cntHost[2], grid_);
        }
        if (nt > triCap_) nt = triCap_;
        out.direct = true;
        out.indexed = true;
        out.gen = ++gen_;
        if (nt <= 0 || vtxCount <= 0) {
            out.dVerts = nullptr;
            out.dTris = nullptr;
            out.nv = 0;
            out.nt = 0;
            return true;
        }
        // dCnt_ 同步回读已完成，默认流上的 CollectLiveTrisKernel 已全部落定；直接暴露零拷贝设备指针
        out.dVerts = m_.dev.pos;
        out.dTris = dTri_;
        out.nv = vtxCount;
        out.nt = nt;
        return true;
    }

    bool extractHost(LiveMeshUpdate& out) {
        if (!ok_) return false;
        const int vtxCap = m_.dev.vtxCap;
        if (!dPos_) {
            if (!alloc(reinterpret_cast<void**>(&dPos_), static_cast<size_t>(vtxCap) * sizeof(float3), "dPos")) return false;
            if (!alloc(reinterpret_cast<void**>(&dMark_), static_cast<size_t>(vtxCap) * sizeof(int), "dMark")) return false;
            if (!alloc(reinterpret_cast<void**>(&dRemap_), static_cast<size_t>(vtxCap) * sizeof(int), "dRemap")) return false;
            cudaError_t e0 = cudaMemset(dMark_, 0, static_cast<size_t>(vtxCap) * sizeof(int));
            if (e0 != cudaSuccess) return failCuda("zero dMark", e0);
        }
        cudaError_t e = cudaMemset(dCnt_, 0, 3 * sizeof(int));
        if (e != cudaSuccess) return failCuda("memset cnt", e);
        const float maxEdge = 4.5f * grid_;
        CollectLiveTrisKernel<<<256, 256>>>(m_.dev.he, m_.dev.bucketsMain, m_.dev.triScratch,
                                            reinterpret_cast<const float3*>(m_.dev.pos),
                                            m_.dev.vtxCap, maxEdge * maxEdge,
                                            dTri_, dCnt_, triCap_);
        e = cudaGetLastError();
        if (e != cudaSuccess) return failCuda("CollectLiveTris", e);
        int nt = 0;
        e = cudaMemcpy(&nt, dCnt_, sizeof(int), cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) return failCuda("readback nt", e);
        if (nt > triCap_) nt = triCap_;
        out.direct = false;
        out.indexed = false;
        out.dVerts = nullptr;
        out.dTris = nullptr;
        out.gen = ++gen_;
        if (nt <= 0) {
            out.verts.clear();
            out.tris.clear();
            out.nv = 0;
            out.nt = 0;
            return true;
        }
        CompactVertsKernel<<<256, 256>>>(dTri_, nt * 3, reinterpret_cast<const float3*>(m_.dev.pos),
                                         dMark_, dRemap_, dPos_, dCnt_ + 1, vtxCap);
        RemapTriKernel<<<256, 256>>>(dTri_, nt * 3, dRemap_);
        e = cudaGetLastError();
        if (e != cudaSuccess) return failCuda("Compact/Remap", e);
        int nv = 0;
        e = cudaMemcpy(&nv, dCnt_ + 1, sizeof(int), cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) return failCuda("readback nv", e);
        e = cudaMemset(dMark_, 0, static_cast<size_t>(vtxCap) * sizeof(int));
        if (e != cudaSuccess) return failCuda("reset mark", e);
        if (nv <= 0) {
            out.verts.clear();
            out.tris.clear();
            out.nv = 0;
            out.nt = 0;
            return true;
        }
        out.verts.resize(static_cast<size_t>(nv) * 3);
        out.tris.resize(static_cast<size_t>(nt) * 3);
        e = cudaMemcpy(out.verts.data(), dPos_, static_cast<size_t>(nv) * 3 * sizeof(float),
                       cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) return failCuda("D2H verts", e);
        e = cudaMemcpy(out.tris.data(), dTri_, static_cast<size_t>(nt) * 3 * sizeof(int),
                       cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) return failCuda("D2H tris", e);
        out.nv = nv;
        out.nt = nt;
        return true;
    }

private:
    bool alloc(void** p, size_t bytes, const char* what) {
        cudaError_t e = cudaMalloc(p, bytes);
        if (e != cudaSuccess) return failCuda(what, e);
        return true;
    }
    bool fail(const char* what, int rc) {
        if (ok_) {
            const cudaError_t ce = cudaGetLastError();
            errMsg_ = std::string(what) + " rc=" + std::to_string(rc) +
                      " cuda=" + cudaGetErrorString(ce) + "(" + std::to_string(static_cast<int>(ce)) + ")";
            std::fprintf(stderr, "[LiveMesh][GPU] %s\n", errMsg_.c_str());
        }
        ok_ = false;
        return false;
    }
    bool failCuda(const char* what, cudaError_t e) {
        if (ok_) {
            errMsg_ = std::string(what) + ": " + cudaGetErrorString(e) +
                      " (" + std::to_string(static_cast<int>(e)) + ")";
            std::fprintf(stderr, "[LiveMesh][GPU] %s\n", errMsg_.c_str());
        }
        ok_ = false;
        return false;
    }

    float grid_ = 0.5f;
    imgpu::GpuMesh m_;
    int triCap_ = 0;
    int constructCalls_ = 0;
    int lastCompactLive_ = 0;
    int* dTri_ = nullptr;
    float3* dPos_ = nullptr;
    long long gen_ = 0;
    int longEdgeLogCount_ = 0;
    int* dMark_ = nullptr;
    int* dRemap_ = nullptr;
    int* dCnt_ = nullptr;
    bool ok_ = true;
    std::string errMsg_;
};

struct FramePacket {
    int frameIdx = 0;
    std::vector<float> xyzCam;
    double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    double T[3] = {0, 0, 0};
};

}  // namespace

// ============================================================================
// LiveMeshSession
// ============================================================================
struct LiveMeshSession::Impl {
    LiveMeshParams params;
    LiveMeshUpdateCb cb;

    std::mutex qMtx;
    std::condition_variable qCv;
    std::deque<FramePacket> queue;
    std::atomic<size_t> dropped{0};
    std::atomic<bool> stopReq{false};
    std::atomic<bool> running{false};
    std::atomic<bool> gpuActive{false};
    std::atomic<bool> directActive{false};
    std::atomic<long long> framesFed{0};
    std::atomic<long long> lastTris{0};
    // 261212 构网线程耗时画像（每 ~2s 打一行）：feed＝convert+Insert+Construct+发布提取
    // 的墙钟；cardCv＝仅卡片转换（CPU）；ext＝仅发布提取（GPU 排水）。单位 μs 累计。
    long long lmSumFeedUs = 0, lmMaxFeedUs = 0, lmSumCvUs = 0, lmMaxCvUs = 0;
    long long lmSumExtUs = 0, lmMaxExtUs = 0;
    int lmNFed = 0, lmNExt = 0;
    long long lmQDepthSum = 0;
    Clock::time_point lmWinStart = Clock::now();
    mutable std::mutex errMtx;
    std::string lastGpuErr;
    // 261213 与渲染侧 copyDeviceToVbo 共用的显存互斥锁（setDeviceMutex 注入）
    std::shared_ptr<std::mutex> devMtx;
    // 261212 续采删除定案同步通道（qMtx 保护请求位，eraseCv 通知调用方完成）
    std::condition_variable eraseCv;
    bool erasePending = false;
    bool eraseDone = false;
    const float* eraseXyz = nullptr;
    size_t eraseNPts = 0;
    float eraseTolMm = 0.5f;
    size_t eraseRemoved = 0;
    std::thread worker;

    void setGpuErr(const std::string& s) {
        std::lock_guard<std::mutex> lk(errMtx);
        if (lastGpuErr.empty()) lastGpuErr = s;
    }

    void workerLoop() {
        std::unique_ptr<GpuMeshWrapper> gpu;
        std::unique_ptr<ZGAPI_InstantMesh> cpu;
        bool useGpu = (params.engine == "gpu");
        if (useGpu) {
            gpu = std::make_unique<GpuMeshWrapper>(params.gridMm);
            if (!gpu->healthy()) {
                setGpuErr(gpu->lastError());
                gpu.reset();
                useGpu = false;
                std::fprintf(stderr, "[LiveMesh] GPU init failed -> falling back to CPU\n");
            }
        }
        if (!useGpu) {
            cpu = std::make_unique<ZGAPI_InstantMesh>();
            cpu->Initialize(params.gridMm);
            cpu->SetTriangleMemoryGPU(nullptr, nullptr, 4000000 * 12, nullptr, 4000000 * 12);
        }
        gpuActive.store(useGpu);
        directActive.store(useGpu && params.directGl);

        VoxelTsdfAccumulator tsdf;
        tsdf.setNoiseFilter(params.minHitFrames, params.carveSteps);
        std::vector<im::PointRecord> cards;
        std::vector<int> cpuIdx;
        std::vector<float> cpuVtx;
        bool bboxValid = false;
        double bbox[6] = {0, 0, 0, 0, 0, 0};
        long long cpuGen = 0;
        auto lastPublish = Clock::now() - std::chrono::milliseconds(100);
        constexpr auto kPublishInterval = std::chrono::milliseconds(33);  // 严格 <=30Hz 节流，杜绝空队列时 128Hz 狂刷撕裂轮换槽
        bool pendingPublish = false;

        auto publishCurrent = [&]() {
            std::mutex* dMtxPtr = nullptr;
            {
                std::lock_guard<std::mutex> lk(qMtx);
                dMtxPtr = devMtx.get();
            }
            if (useGpu && gpu) {
                auto upd = std::make_shared<LiveMeshUpdate>();
                const bool wantDirect = directActive.load();
                const bool ok = wantDirect ? gpu->extractDirect(*upd, dMtxPtr)
                                           : gpu->extractHost(*upd);
                if (!ok && !gpu->healthy()) {
                    setGpuErr(gpu->lastError());
                    gpu.reset();
                    useGpu = false;
                    gpuActive.store(false);
                    directActive.store(false);
                    cpu = std::make_unique<ZGAPI_InstantMesh>();
                    cpu->Initialize(params.gridMm);
                    cpu->SetTriangleMemoryGPU(nullptr, nullptr, 4000000 * 12, nullptr, 4000000 * 12);
                } else if (ok) {
                    upd->bboxValid = bboxValid;
                    for (int k = 0; k < 6; ++k) upd->bbox[k] = bbox[k];
                    lastTris.store(upd->nt, std::memory_order_relaxed);
                    lastPublish = Clock::now();
                    pendingPublish = false;
                    if (cb) cb(std::move(upd));
                }
            } else if (!useGpu && cpu) {
                const int nt = cpu->GetRealTriangleNum();
                const int nv = cpu->GetVertexPointNum();
                auto upd = std::make_shared<LiveMeshUpdate>();
                upd->direct = false;
                upd->gen = ++cpuGen;
                upd->bboxValid = bboxValid;
                for (int k = 0; k < 6; ++k) upd->bbox[k] = bbox[k];
                if (nt > 0 && nv > 0) {
                    cpuIdx.assign(static_cast<size_t>(nt) * 3, 0);
                    cpuVtx.assign(static_cast<size_t>(nv) * 3, 0.0f);
                    int nvOut = 0;
                    const int ntOut = cpu->GetTrianglesCPU(cpuIdx.data(), cpuVtx.data(), nvOut);
                    if (ntOut > 0 && nvOut > 0) {
                        upd->nv = nvOut;
                        upd->nt = ntOut;
                        upd->verts.assign(cpuVtx.begin(),
                                          cpuVtx.begin() + static_cast<size_t>(nvOut) * 3);
                        upd->tris.resize(static_cast<size_t>(ntOut) * 3);
                        for (size_t i = 0; i < upd->tris.size(); ++i)
                            upd->tris[i] = static_cast<uint32_t>(cpuIdx[i]);
                    }
                }
                lastTris.store(upd->nt, std::memory_order_relaxed);
                lastPublish = Clock::now();
                pendingPublish = false;
                if (cb) cb(std::move(upd));
            }
        };

        while (true) {
            FramePacket pkt;
            size_t qDepthAfterPop = 0;
            bool doErase = false;
            bool doFlushPublish = false;
            const float* eXyz = nullptr;
            size_t eNPts = 0;
            float eTol = 0.5f;
            {
                std::unique_lock<std::mutex> lk(qMtx);
                if (pendingPublish && queue.empty() && !erasePending && !stopReq.load()) {
                    const auto due = lastPublish + kPublishInterval;
                    qCv.wait_until(lk, due, [&] {
                        return stopReq.load() || erasePending || !queue.empty();
                    });
                    if (!erasePending && queue.empty() && !stopReq.load()) {
                        doFlushPublish = true;
                    }
                } else {
                    qCv.wait(lk, [&] { return stopReq.load() || erasePending || !queue.empty(); });
                }
                if (doFlushPublish) {
                    // 无新帧到达且已满 33ms 节流窗 → 补发最后一遍干净画面
                } else if (erasePending) {
                    doErase = true;
                    eXyz = eraseXyz;
                    eNPts = eraseNPts;
                    eTol = eraseTolMm;
                    queue.clear();  // 丢弃暂停前的残留未构网帧
                } else {
                    if (stopReq.load() && queue.empty()) break;
                    pkt = std::move(queue.front());
                    queue.pop_front();
                    qDepthAfterPop = queue.size();
                }
            }

            if (doFlushPublish) {
                publishCurrent();
                continue;
            }

            if (doErase) {
                const size_t removed = tsdf.eraseNear(eXyz, eNPts, params.gridMm, eTol);
                std::vector<im::PointRecord> allCards;
                tsdf.exportAllCards(allCards, params.gridMm, bboxValid, bbox);

                // 分批喂入（每批 <= 18 万张，相邻批保留 1 层 cx 重叠，保证 0 批次缝）
                constexpr size_t kBatchMax = 180000;
                auto feedBatches = [&](auto&& feedOne) {
                    if (allCards.empty()) return true;
                    if (allCards.size() <= kBatchMax) {
                        return feedOne(allCards.data(), static_cast<int>(allCards.size()));
                    }
                    std::vector<im::PointRecord> chunk;
                    chunk.reserve(kBatchMax);
                    size_t pos = 0;
                    int32_t prevTailX = std::numeric_limits<int32_t>::min();
                    while (pos < allCards.size()) {
                        chunk.clear();
                        // 回带上一批末尾 1 层 cx 作为边界重叠
                        if (pos > 0) {
                            size_t back = pos;
                            while (back > 0) {
                                int32_t x, y, z;
                                im::UnpackCube(allCards[back - 1].key, x, y, z);
                                if (x < prevTailX - 1) break;
                                --back;
                                if (pos - back >= 30000) break;
                            }
                            for (size_t k = back; k < pos; ++k) chunk.push_back(allCards[k]);
                        }
                        const size_t take = std::min(kBatchMax - chunk.size(), allCards.size() - pos);
                        chunk.insert(chunk.end(), allCards.begin() + pos, allCards.begin() + pos + take);
                        pos += take;
                        int32_t tx, ty, tz;
                        im::UnpackCube(allCards[pos - 1].key, tx, ty, tz);
                        prevTailX = tx;
                        if (!feedOne(chunk.data(), static_cast<int>(chunk.size()))) return false;
                    }
                    return true;
                };

                if (useGpu && gpu) {
                    std::mutex* dMtxPtr = nullptr;
                    {
                        std::lock_guard<std::mutex> lk(qMtx);
                        dMtxPtr = devMtx.get();
                    }
                    if (gpu->resetMeshState(dMtxPtr)) {
                        feedBatches([&](const im::PointRecord* c, int n) {
                            return gpu->feedAndConstruct(c, n, dMtxPtr);
                        });
                        publishCurrent();
                    }
                } else if (cpu) {
                    cpu = std::make_unique<ZGAPI_InstantMesh>();
                    cpu->Initialize(params.gridMm);
                    cpu->SetTriangleMemoryGPU(nullptr, nullptr, 4000000 * 12, nullptr, 4000000 * 12);
                    feedBatches([&](const im::PointRecord* c, int n) {
                        cpu->InsertFramePoints(c, n);
                        cpu->ConstructAndUpdateTriangles();
                        return true;
                    });
                    publishCurrent();
                }

                {
                    std::lock_guard<std::mutex> lk(qMtx);
                    eraseRemoved = removed;
                    erasePending = false;
                    eraseDone = true;
                }
                eraseCv.notify_all();
                continue;
            }

            const auto lmTp0 = Clock::now();
            const int nPts = static_cast<int>(pkt.xyzCam.size() / 3);
            const int nc = tsdf.ingestFrame(pkt.xyzCam.data(), nPts, pkt.R, pkt.T,
                                            params.gridMm, cards, bboxValid, bbox);
            const auto lmTp1 = Clock::now();
            lmQDepthSum += static_cast<long long>(qDepthAfterPop);
            if (nc <= 0) continue;
            framesFed.fetch_add(1, std::memory_order_relaxed);
            pendingPublish = true;
            const auto now = Clock::now();
            const bool shouldPublish = (now - lastPublish >= kPublishInterval);

            if (useGpu && gpu) {
                std::mutex* dMtxPtr = nullptr;
                {
                    std::lock_guard<std::mutex> lk(qMtx);
                    dMtxPtr = devMtx.get();
                }
                if (!gpu->feedAndConstruct(cards.data(), nc, dMtxPtr)) {
                    // 中途失败安全退回 CPU
                    setGpuErr(gpu->lastError());
                    gpu.reset();
                    useGpu = false;
                    gpuActive.store(false);
                    directActive.store(false);
                    cpu = std::make_unique<ZGAPI_InstantMesh>();
                    cpu->Initialize(params.gridMm);
                    cpu->SetTriangleMemoryGPU(nullptr, nullptr, 4000000 * 12, nullptr, 4000000 * 12);
                } else if (shouldPublish) {
                    publishCurrent();
                }
            }
            if (!useGpu && cpu) {
                cpu->InsertFramePoints(cards.data(), nc);
                cpu->ConstructAndUpdateTriangles();
                if (shouldPublish) {
                    publishCurrent();
                }
            }
            // 261212 构网线程耗时画像（每 ~2s 一行 [FC-LM]，与五链 [FC-STAGE] 互为佐证）
            {
                const auto lmTp2 = Clock::now();
                const long long cvUs = std::chrono::duration_cast<std::chrono::microseconds>(lmTp1 - lmTp0).count();
                const long long allUs = std::chrono::duration_cast<std::chrono::microseconds>(lmTp2 - lmTp0).count();
                const long long gpuUs = std::chrono::duration_cast<std::chrono::microseconds>(lmTp2 - lmTp1).count();
                lmSumCvUs += cvUs; if (cvUs > lmMaxCvUs) lmMaxCvUs = cvUs;
                lmSumFeedUs += allUs; if (allUs > lmMaxFeedUs) lmMaxFeedUs = allUs;
                ++lmNFed;
                if (shouldPublish) {
                    lmSumExtUs += gpuUs; if (gpuUs > lmMaxExtUs) lmMaxExtUs = gpuUs; ++lmNExt;
                }
                const double el = msSince(lmWinStart);
                if (el >= 2000.0 && lmNFed > 0) {
                    fprintf(stderr,
                        "[FC-LM] %.1fs fed=%d (%.1f/s) qAvg=%.1f | cardCv avg=%.2fms max=%.2fms | "
                        "feedAll avg=%.2fms max=%.2fms | pubFrame(insert+construct+extract) avg=%.2fms max=%.2fms n=%d\n",
                        el / 1000.0, lmNFed, lmNFed * 1000.0 / el,
                        static_cast<double>(lmQDepthSum) / lmNFed,
                        lmSumCvUs / 1000.0 / lmNFed, lmMaxCvUs / 1000.0,
                        lmSumFeedUs / 1000.0 / lmNFed, lmMaxFeedUs / 1000.0,
                        lmNExt ? lmSumExtUs / 1000.0 / lmNExt : 0.0,
                        lmMaxExtUs / 1000.0, lmNExt);
                    lmSumFeedUs = lmMaxFeedUs = lmSumCvUs = lmMaxCvUs = 0;
                    lmSumExtUs = lmMaxExtUs = 0; lmNFed = lmNExt = 0; lmQDepthSum = 0;
                    lmWinStart = Clock::now();
                }
            }
        }
        gpu.reset();
        cpu.reset();
        running.store(false);
    }
};

LiveMeshSession::LiveMeshSession(const LiveMeshParams& params, LiveMeshUpdateCb cb)
    : impl_(new Impl) {
    impl_->params = params;
    impl_->cb = std::move(cb);
}

LiveMeshSession::~LiveMeshSession() {
    stop();
    delete impl_;
}

bool LiveMeshSession::start() {
    if (impl_->running.exchange(true)) return true;
    impl_->stopReq.store(false);
    impl_->worker = std::thread([this] { impl_->workerLoop(); });
    return true;
}

void LiveMeshSession::stop() {
    impl_->stopReq.store(true);
    impl_->qCv.notify_all();
    impl_->eraseCv.notify_all();
    if (impl_->worker.joinable()) impl_->worker.join();
    impl_->running.store(false);
    impl_->eraseCv.notify_all();
}

size_t LiveMeshSession::eraseRegions(const float* worldXyz, size_t nPts, float tolMm) {
    if (!impl_->running.load() || !worldXyz || nPts == 0) return 0;
    std::unique_lock<std::mutex> lk(impl_->qMtx);
    impl_->eraseXyz = worldXyz;
    impl_->eraseNPts = nPts;
    impl_->eraseTolMm = tolMm;
    impl_->eraseRemoved = 0;
    impl_->eraseDone = false;
    impl_->erasePending = true;
    impl_->qCv.notify_one();
    impl_->eraseCv.wait(lk, [&] { return impl_->eraseDone || !impl_->running.load(); });
    return impl_->eraseRemoved;
}

void LiveMeshSession::requestHostFallback() {
    impl_->directActive.store(false);
}

void LiveMeshSession::setDeviceMutex(std::shared_ptr<std::mutex> mtx) {
    std::lock_guard<std::mutex> lk(impl_->qMtx);
    impl_->devMtx = std::move(mtx);
}

void LiveMeshSession::pushFrame(int frameIdx, const float* xyzCam, int nPts,
                                const double R[9], const double T[3]) {
    if (!impl_->running.load() || !xyzCam || nPts <= 0) return;
    FramePacket pkt;
    pkt.frameIdx = frameIdx;
    pkt.xyzCam.assign(xyzCam, xyzCam + static_cast<size_t>(nPts) * 3);
    for (int i = 0; i < 9; ++i) pkt.R[i] = R[i];
    for (int i = 0; i < 3; ++i) pkt.T[i] = T[i];
    {
        std::lock_guard<std::mutex> lk(impl_->qMtx);
        if (static_cast<int>(impl_->queue.size()) >= impl_->params.queueCapacity) {
            impl_->queue.pop_front();  // 满丢最旧，绝不反压扫描链
            impl_->dropped.fetch_add(1, std::memory_order_relaxed);
        }
        impl_->queue.push_back(std::move(pkt));
    }
    impl_->qCv.notify_one();
}

bool LiveMeshSession::isRunning() const { return impl_->running.load(); }
bool LiveMeshSession::isGpuActive() const { return impl_->gpuActive.load(); }
bool LiveMeshSession::isDirectActive() const { return impl_->directActive.load(); }
long long LiveMeshSession::framesFed() const { return impl_->framesFed.load(); }
long long LiveMeshSession::lastTriangles() const { return impl_->lastTris.load(); }
size_t LiveMeshSession::framesDropped() const { return impl_->dropped.load(); }
std::string LiveMeshSession::lastGpuError() const {
    std::lock_guard<std::mutex> lk(impl_->errMtx);
    return impl_->lastGpuErr;
}

// ============================================================================
// LiveGlInterop — CUDA ↔ OpenGL VBO 显卡内部零内存搬运
// ============================================================================
struct LiveGlInterop::Impl {
    unsigned int regVbo = 0;
    size_t regBytes = 0;
    cudaGraphicsResource_t res = nullptr;
    bool failed = false;
    double copyMs = 0.0;
    std::string errMsg;

    void setFail(const char* stage, cudaError_t e) {
        failed = true;
        errMsg = std::string(stage) + ": " + cudaGetErrorString(e) + " (" + std::to_string(static_cast<int>(e)) + ")";
        std::fprintf(stderr, "[LiveMesh][GL] %s\n", errMsg.c_str());
    }

    void unregister() {
        if (res) {
            cudaGraphicsUnregisterResource(res);
            res = nullptr;
        }
        regVbo = 0;
        regBytes = 0;
    }
};

LiveGlInterop::LiveGlInterop() : impl_(new Impl) {}
LiveGlInterop::~LiveGlInterop() {
    release();
    delete impl_;
}

void LiveGlInterop::release() {
    if (impl_) impl_->unregister();
}

bool LiveGlInterop::failed() const { return impl_->failed; }
double LiveGlInterop::lastCopyMs() const { return impl_->copyMs; }
const char* LiveGlInterop::lastError() const { return impl_->errMsg.c_str(); }

bool LiveGlInterop::copyDeviceToVbo(unsigned int vboId, size_t vboBytes,
                                    const void* dSrc, size_t copyBytes) {
    if (impl_->failed || vboId == 0 || !dSrc || copyBytes == 0 || copyBytes > vboBytes)
        return false;
    (void)cudaGetLastError();  // 清本线程无关残留错误
    const auto t0 = Clock::now();
    if (!impl_->res || impl_->regVbo != vboId || impl_->regBytes != vboBytes) {
        impl_->unregister();
        const cudaError_t e = cudaGraphicsGLRegisterBuffer(
            &impl_->res, vboId, cudaGraphicsMapFlagsWriteDiscard);
        if (e != cudaSuccess) {
            impl_->setFail("cudaGraphicsGLRegisterBuffer", e);
            return false;
        }
        impl_->regVbo = vboId;
        impl_->regBytes = vboBytes;
    }
    cudaError_t e = cudaGraphicsMapResources(1, &impl_->res);
    if (e != cudaSuccess) {
        impl_->setFail("cudaGraphicsMapResources", e);
        return false;
    }
    void* dst = nullptr;
    size_t sz = 0;
    e = cudaGraphicsResourceGetMappedPointer(&dst, &sz, impl_->res);
    if (e != cudaSuccess || !dst || sz < copyBytes) {
        cudaGraphicsUnmapResources(1, &impl_->res);
        impl_->setFail("cudaGraphicsResourceGetMappedPointer", e);
        return false;
    }
    e = cudaMemcpy(dst, dSrc, copyBytes, cudaMemcpyDeviceToDevice);
    cudaGraphicsUnmapResources(1, &impl_->res);
    if (e != cudaSuccess) {
        impl_->setFail("cudaMemcpy D2D", e);
        return false;
    }
    impl_->copyMs = msSince(t0);
    return true;
}

// ============================================================================
// 同步单测助手
// ============================================================================
LiveMeshSyncResult runLiveMeshSyncCheck(
    bool useGpu, float gridMm,
    const std::vector<std::vector<float>>& framesCamXyz,
    const std::vector<std::array<double, 12>>& posesRt) {
    LiveMeshSyncResult r;
    if (framesCamXyz.size() != posesRt.size() || framesCamXyz.empty()) return r;
    bool bbValid = false;
    double bb[6] = {};
    VoxelTsdfAccumulator tsdf;
    std::vector<im::PointRecord> cards;
    if (useGpu) {
        GpuMeshWrapper gpu(gridMm);
        if (!gpu.healthy()) return r;
        for (size_t i = 0; i < framesCamXyz.size(); ++i) {
            const double* p = posesRt[i].data();
            const double R[9] = {p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8]};
            const double T[3] = {p[9], p[10], p[11]};
            const int nc = tsdf.ingestFrame(
                framesCamXyz[i].data(), static_cast<int>(framesCamXyz[i].size() / 3),
                R, T, gridMm, cards, bbValid, bb);
            if (nc > 0 && !gpu.feedAndConstruct(cards.data(), nc)) return r;
            if (framesCamXyz.size() >= 10 && i == framesCamXyz.size() / 2) {
                if (!gpu.maybeCompactTriSlots(true)) return r;
            }
        }
        LiveMeshUpdate upd;
        if (!gpu.extractHost(upd)) return r;
        r.ok = true;
        r.nv = upd.nv;
        r.nt = upd.nt;
        r.verts = std::move(upd.verts);
        r.tris = std::move(upd.tris);
        return r;
    } else {
        ZGAPI_InstantMesh cpu;
        cpu.Initialize(gridMm);
        cpu.SetTriangleMemoryGPU(nullptr, nullptr, 4000000 * 12, nullptr, 4000000 * 12);
        for (size_t i = 0; i < framesCamXyz.size(); ++i) {
            const double* p = posesRt[i].data();
            const double R[9] = {p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8]};
            const double T[3] = {p[9], p[10], p[11]};
            const int nc = tsdf.ingestFrame(
                framesCamXyz[i].data(), static_cast<int>(framesCamXyz[i].size() / 3),
                R, T, gridMm, cards, bbValid, bb);
            if (nc > 0) {
                cpu.InsertFramePoints(cards.data(), nc);
                cpu.ConstructAndUpdateTriangles();
            }
        }
        const int nt = cpu.GetRealTriangleNum();
        const int nv = cpu.GetVertexPointNum();
        r.ok = true;
        if (nt > 0 && nv > 0) {
            std::vector<int> idx(static_cast<size_t>(nt) * 3, 0);
            r.verts.assign(static_cast<size_t>(nv) * 3, 0.0f);
            int nvOut = 0;
            const int ntOut = cpu.GetTrianglesCPU(idx.data(), r.verts.data(), nvOut);
            if (ntOut > 0 && nvOut > 0) {
                r.nv = nvOut;
                r.nt = ntOut;
                r.verts.resize(static_cast<size_t>(nvOut) * 3);
                r.tris.resize(static_cast<size_t>(ntOut) * 3);
                for (size_t i = 0; i < r.tris.size(); ++i) r.tris[i] = static_cast<uint32_t>(idx[i]);
            }
        }
        return r;
    }
}

// ============================================================================
// LiveMeshGpuBuilder — 全局优化终局全量帧 GPU 构网器（零抽帧、直接输出 OpenCV 世界系）
// ============================================================================
struct LiveMeshGpuBuilder::Impl {
    float gridMm = 0.5f;
    std::unique_ptr<GpuMeshWrapper> gpu;
    VoxelTsdfAccumulator tsdf;
    std::vector<im::PointRecord> cards;
    bool bboxValid = false;
    double bbox[6] = {};
    long long fed = 0;
};

LiveMeshGpuBuilder::LiveMeshGpuBuilder(float gridMm, int minHitFrames, int carveSteps) : impl_(new Impl) {
    impl_->gridMm = (gridMm >= 0.01f && gridMm <= 20.0f) ? gridMm : 0.5f;
    impl_->tsdf.setNoiseFilter(minHitFrames, carveSteps);
    impl_->gpu = std::make_unique<GpuMeshWrapper>(impl_->gridMm);
}

LiveMeshGpuBuilder::~LiveMeshGpuBuilder() {
    delete impl_;
}

bool LiveMeshGpuBuilder::healthy() const {
    return impl_ && impl_->gpu && impl_->gpu->healthy();
}

std::string LiveMeshGpuBuilder::lastError() const {
    return (impl_ && impl_->gpu) ? impl_->gpu->lastError() : std::string("uninitialized");
}

bool LiveMeshGpuBuilder::feedFrame(const float* xyzCam, int nPts,
                                   const double R[9], const double T[3]) {
    if (!healthy() || !xyzCam || nPts <= 0) return false;
    const int nc = impl_->tsdf.ingestFrame(xyzCam, nPts, R, T, impl_->gridMm,
                                           impl_->cards, impl_->bboxValid, impl_->bbox);
    if (nc <= 0) return true;
    if (!impl_->gpu->feedAndConstruct(impl_->cards.data(), nc)) return false;
    ++impl_->fed;
    return true;
}

bool LiveMeshGpuBuilder::finish(std::vector<float>& outVerts, std::vector<uint32_t>& outTris) {
    outVerts.clear();
    outTris.clear();
    if (!healthy()) return false;
    LiveMeshUpdate upd;
    if (!impl_->gpu->extractHost(upd)) return false;
    outVerts = std::move(upd.verts);
    outTris = std::move(upd.tris);
    return !outVerts.empty() && !outTris.empty();
}

long long LiveMeshGpuBuilder::framesFed() const {
    return impl_ ? impl_->fed : 0;
}

}  // namespace jmw::livemesh
