// im_gpu_host.cpp -- host-side wiring for the clean-room GPU rebuild of
// the InstantMesh realtime-meshing operator (261207).
//
// Launch order / parameters: docs/gpu_launch_order.md (fd0 call sites,
// PTX-verified). Device layouts: im_gpu_types.h. Kernels: src/gpu/*.cu.
//
// Frame path (InsertFramePoints export):
//   1. ResetRemoveDumpHashBucket  2. InsertCubeKeys  3. ClearDumpCubes
//   4. ResetTriCubes
// Construct path (ConstructAndUpdateTriangles export), all with n =
// this-frame card count (+0x150 semantics):
//   5. Blur   6. InsertFramePoints
//   7. FindNeighborsExtendZ (srcOff 0, anchor 4)   ->  8. MCExt (0,0,-1, cvOff 4, ct +1n)
//   9. FindNeighborsExtendX (srcOff 4, anchor 3)   -> 10. MCExt (-1,0,0, cvOff 3, ct +2n)
//  11. FindNeighborsExtendY (srcOff 3, anchor 1)   -> 12. MCExt (0,-1,0, cvOff 1, ct +3n)
//  13. FindNeighbors       (srcOff 1, anchor 0)   -> 14. MC base        (ct +0n)
//  15. InsertTriCubes (region0) 16. InsertTriCubesExtend (regions 1..3)
//  17. InsertOccupied (4n)  18. DeleteEmpty2 (4n)  19. CorrectCounter
//  20. ReSetInvalidTriangles  21. ClearInvalidCubeTrianglePtrs
#include "im_gpu_kernels.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <windows.h>
#include "../im_core.h"

namespace imgpu {

#define CUDART(x)                                                        \
    do {                                                                 \
        cudaError_t e_ = (x);                                            \
        if (e_ != cudaSuccess) {                                         \
            std::fprintf(stderr, "CUDA %s: %s\n", #x,                    \
                         cudaGetErrorString(e_));                        \
            return -1000;                                                \
        }                                                                \
    } while (0)

// Device buffer set (mirrors the original impl's pointer block).
struct DeviceBuffers {
    PointRecord* card = nullptr;    // 48B x cardCap
    CubeVertex* cv = nullptr;       // 20B x 16 x cardCap (4 FN stages share)
    float* pos = nullptr;           // 12B x vtxCap
    float* nrm = nullptr;           // 12B x vtxCap
    VertexEntry* ve = nullptr;      // 16B x veBuckets x 20
    int* veCnt = nullptr;           // i32 x veBuckets
    CubeTriangles* ct = nullptr;    // 80B x 4 x cardCap (4 regions)
    TriEntry* te = nullptr;         // 16B x 100000 x 40
    int* teCnt = nullptr;           // i32 x 100000
    HashEntry* he = nullptr;        // 40B x bucketsMain x 10
    KeyBucket* kb = nullptr;        // 128B x 100000 (frame key hash)
    KeyBucket20* kb20 = nullptr;    // 240B x 10000 overflow pool
    int* kbOvfCnt = nullptr;        // i32 (pool cursor)
    int* vtxCursor = nullptr;       // i32 (mesh vertex allocator, +0x150 family)
    int* triSlotCursor = nullptr;   // i32 (occupancy allocator)
    int* counters = nullptr;        // i32 x 8 scratch (p0-type counters)
    float* sd = nullptr;            // f32 x 2 x cardCap (interp scratch)
    int* mark = nullptr;            // i32 x vtxCap (vertex kill marks)
    int* idxScratch = nullptr;      // i32 x 4n (slot collections)
    int3* triScratch = nullptr;     // int3 x 4n
    float3* vtxScratch = nullptr;   // float3 x 3x4n
    int* evictScratch = nullptr;    // i32 x 32n (InsertOccupied evictions)
    int* ovfScratch = nullptr;      // i32 x 4n (capacity overflow ids)

    int cardCap = 0;
    int vtxCap = 0;
    int triCap = 0;
    int bucketsMain = 0;
    int veBuckets = 0;

    void UploadParams() const {
        HashParams hp{};
        hp.bucketsMain = bucketsMain;
        hp.bucketsMutex = bucketsMain;
        hp.veBuckets = veBuckets;
        hp.capB = vtxCap;
        UploadHashParams(hp);
    }
};

static void FreeAll(DeviceBuffers& b) {
    cudaFree(b.card); cudaFree(b.cv); cudaFree(b.pos); cudaFree(b.nrm);
    cudaFree(b.ve); cudaFree(b.veCnt); cudaFree(b.ct); cudaFree(b.te);
    cudaFree(b.teCnt); cudaFree(b.he); cudaFree(b.kb); cudaFree(b.kb20);
    cudaFree(b.kbOvfCnt); cudaFree(b.vtxCursor); cudaFree(b.triSlotCursor);
    cudaFree(b.counters);
    cudaFree(b.sd); cudaFree(b.mark); cudaFree(b.idxScratch);
    cudaFree(b.triScratch); cudaFree(b.vtxScratch);
    cudaFree(b.evictScratch); cudaFree(b.ovfScratch);
    b = {};
}

// Allocate for (cardCap per-frame cards, vtxCap persistent vertices, triCap triangle slots,
// bucketsMain hash buckets). Separating cardCap from triCap saves ~1.5 GB VRAM so vtxCap=10M
// fits comfortably inside 12 GB GPUs alongside FiveChain + VoxelFuse.
static int AllocAll(DeviceBuffers& b, int cardCap, int vtxCap,
                    int triCap, int bucketsMain) {
    b.cardCap = cardCap;
    b.vtxCap = vtxCap;
    b.triCap = triCap;
    b.bucketsMain = bucketsMain;
    b.veBuckets = bucketsMain;  // FN family reads c_hashParams+0x1C
    CUDART(cudaMalloc(&b.card, (size_t)cardCap * 48));
    CUDART(cudaMalloc(&b.cv, (size_t)cardCap * 16 * 20));
    CUDART(cudaMalloc(&b.pos, (size_t)vtxCap * 12));
    CUDART(cudaMalloc(&b.nrm, (size_t)vtxCap * 12));
    CUDART(cudaMalloc(&b.ve, (size_t)bucketsMain * 20 * 16));
    CUDART(cudaMalloc(&b.veCnt, (size_t)bucketsMain * 4));
    CUDART(cudaMalloc(&b.ct, (size_t)cardCap * 4 * 80));
    CUDART(cudaMalloc(&b.te, (size_t)100000 * 40 * 16));
    CUDART(cudaMalloc(&b.teCnt, (size_t)100000 * 4));
    CUDART(cudaMalloc(&b.he, (size_t)bucketsMain * 10 * 40));
    CUDART(cudaMalloc(&b.kb, (size_t)100000 * 128));
    CUDART(cudaMalloc(&b.kb20, (size_t)10000 * 240));
    CUDART(cudaMalloc(&b.kbOvfCnt, 4));
    CUDART(cudaMalloc(&b.vtxCursor, 4));
    CUDART(cudaMalloc(&b.triSlotCursor, 4));
    CUDART(cudaMalloc(&b.counters, 8 * 4));
    CUDART(cudaMalloc(&b.sd, (size_t)cardCap * 2 * 4));
    CUDART(cudaMalloc(&b.mark, (size_t)vtxCap * 4));
    CUDART(cudaMalloc(&b.idxScratch, (size_t)triCap * 4));
    CUDART(cudaMalloc(&b.triScratch, (size_t)triCap * 12));
    CUDART(cudaMalloc(&b.vtxScratch, (size_t)cardCap * 12 * 12));
    CUDART(cudaMalloc(&b.evictScratch, (size_t)cardCap * 24 * 4));
    CUDART(cudaMalloc(&b.ovfScratch, (size_t)cardCap * 24 * 4));
    b.UploadParams();

    // one-time clears (veCnt/he/teCnt semantics: Reset* kernels own the
    // per-frame resets; these cover first-use garbage)
    CUDART(cudaMemset(b.veCnt, 0, (size_t)bucketsMain * 4));
    CUDART(cudaMemset(b.teCnt, 0, (size_t)100000 * 4));
    CUDART(cudaMemset(b.kbOvfCnt, 0, 4));
    CUDART(cudaMemset(b.vtxCursor, 0, 4));
    CUDART(cudaMemset(b.triSlotCursor, 0, 4));
    return 0;
}


__global__ void ScanTeKernel(const TriEntry* te, int total, int* out) {
    const int stride = (int)(gridDim.x * blockDim.x);
    for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); i < total;
         i += stride) {
        const TriEntry& e = te[i];
        if ((int64_t)e.key >= 1) atomicAdd(&out[0], 1);
    }
}

__global__ void CensusCtKernel(const CubeTriangles* ct, int total, int* out) {
    const int stride = (int)(gridDim.x * blockDim.x);
    for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); i < total;
         i += stride) {
        const CubeTriangles& r = ct[i];
        if ((int64_t)r.key >= 1) {
            atomicAdd(&out[0], 1);
            if (r.tri[0][0] >= 0) atomicAdd(&out[1], 1);
            if (r.tri[3][0] >= 0) atomicAdd(&out[2], 1);
        }
    }
}


struct GpuMesh {
    DeviceBuffers dev;
    float grid = 1.0f;
    int frameCount = 0;  // +0x150 semantics
    int quiet = 0;       // suppress per-frame diagnostics (fuzz sessions)

    int Initialize(float grid_, int vtxCap_ = 0) {
        grid = grid_;
        const int cardCap = 250000;   // 单帧卡片上限（> kMaxCellsPerFrame=200k；省 1.5GB 显存）
        // 261213 基于 cudaMemGetInfo 的物理显存自适应选档（WDDM 下超物理显存会静默换页慢 50 倍）：
        //   >=10.2GB（16/24GB 卡，或 12GB 卡停机后终局构网五链已释放）→ 50M/60M/3M 桶（5.56GB）
        //   >= 7.5GB（12GB 卡实时扫描期，五链融合表已占 ~1.5~2GB）     → 35M/45M/2.5M 桶（4.10GB，留 4GB+ 给融合扩容不换页）
        //   >= 5.5GB                                                  → 25M/30M/2M 桶（2.95GB）
        //   兜底                                                      → 12M/15M/1M 桶（1.55GB）
        struct Tier { int vtx; int tri; int buckets; size_t minFreeMiB; };
        const Tier tiers[] = {
            {50000000, 60000000, 3000000, 10200},
            {35000000, 45000000, 2500000, 7500},
            {25000000, 30000000, 2000000, 5500},
            {12000000, 15000000, 1000000, 0},
        };
        size_t freeB = 0, totalB = 0;
        const bool gotInfo = (cudaMemGetInfo(&freeB, &totalB) == cudaSuccess);
        const size_t freeMiB = gotInfo ? (freeB / (1024ull * 1024ull)) : 6500;
        int rc = -1;
        for (const Tier& t : tiers) {
            if (gotInfo && freeMiB < t.minFreeMiB && t.minFreeMiB > 0) continue;
            const int vtx = (vtxCap_ > 0 && vtxCap_ < t.vtx) ? vtxCap_ : t.vtx;
            rc = AllocAll(dev, cardCap, vtx, t.tri, t.buckets);
            if (rc == 0) {
                std::fprintf(stderr,
                    "[LiveMesh][GPU] Initialize ok: vtxCap=%dM triCap=%dM buckets=%.1fM (freeVRAM=%zuMiB)\n",
                    vtx / 1000000, t.tri / 1000000, t.buckets / 1000000.0, freeMiB);
                break;
            }
            FreeAll(dev);
            (void)cudaGetLastError();
        }
        if (rc) return rc;
        // one-time he reset (per-frame staging does NOT reset he; the
        // occupancy store accumulates across frames)
        ResetTriHashEntryKernel<<<128, 64>>>(dev.he);
        CUDART(cudaDeviceSynchronize());
        return 0;
    }

    /// 原地清空持久化哈希与游标（0 次 cudaMalloc/cudaFree，供续采删除定案快速重建）
    int ResetStateInPlace() {
        if (!dev.he || !dev.veCnt) return -1;
        CUDART(cudaMemset(dev.veCnt, 0, (size_t)dev.veBuckets * 4));
        CUDART(cudaMemset(dev.teCnt, 0, (size_t)100000 * 4));
        CUDART(cudaMemset(dev.kbOvfCnt, 0, 4));
        CUDART(cudaMemset(dev.vtxCursor, 0, 4));
        CUDART(cudaMemset(dev.triSlotCursor, 0, 4));
        ResetTriHashEntryKernel<<<128, 64>>>(dev.he);
        CUDART(cudaDeviceSynchronize());
        frameCount = 0;
        return 0;
    }

    // ---- frame staging (host path 0x18076a790): returns card count
    int InsertFramePoints(const PointRecord* h_card, int n) {
        frameCount = (n > 0) ? n : 0;  // [+0x150] semantics
        if (n < 1) return -1;          // 0x18076a8b1: only count cleared
        CUDART(cudaMemcpy(dev.card, h_card, (size_t)n * 48,
                          cudaMemcpyHostToDevice));

        // 1. ResetRemoveDumpHashBucket: kb = {cnt=0, head20=-1} x100000
        //    + pool counter = 0 (e00 kernel writes the first 8 bytes of
        //    each 128B bucket = exactly the KeyBucket head)
        ResetRemoveDumpHashBucketKernel<<<128, 256>>>(
            (HashBucket*)dev.kb, dev.kbOvfCnt, 100000);
        // 1b. ResetBucketMutex + ResetTriHashEntry + per-frame resets run
        // inside the same staging body (a790 wrapper); grid values from
        // the wrapper dumps (performance-only for grid-stride kernels).
        ResetTriCubesKernel<<<128, 64>>>(dev.teCnt);
        // 2. InsertCubeKeys (all n cards register keys)
        InsertCubeKeysKernel<<<128, 64>>>(dev.kb, dev.kb20, dev.kbOvfCnt,
                                          dev.card, n);
        // 3. ClearDumpCubes (invalidate later duplicates)
        ClearDumpCubesKernel<<<128, 64>>>(dev.kb, dev.kb20, dev.card);
        return 0;  // export contract: 0 = success (orig ins returns 0)
    }

    // ---- Construct path (fd0): full 17-launch sequence
    int Construct() {
        if (frameCount < 1) return -1211;  // fd0 step-13 chain (N<=0)
        const int n = frameCount;
        const float g = grid;
        // scratch cursors must start at 0 every frame (garbage cursors
        // caused OOB scribbles -> cross-run nondeterminism, 261207 e2e)
        CUDART(cudaMemset(dev.counters, 0, 8 * 4));
        CUDART(cudaMemset(dev.idxScratch, 0, (size_t)dev.triCap * 4));
        // 5. Blur (fd0 first call ca10; reads persistent ve hash)
        BlurVoxelPointsKernel<<<128, 48>>>(dev.ve, dev.veCnt, dev.pos,
                                           dev.nrm, dev.card, n, g);
        // 5a. InterpSD + ResetSD (fd0 second call a3b0->ab80 pair):
        //     refine w fields via the frame key hash, then copy back
        InterpSDKernel<<<128, 48>>>(dev.card, dev.kb, dev.kb20, dev.sd, n,
                                    g);
        ResetSDKernel<<<128, 48>>>(dev.card, dev.sd, n);
        // 5b. vertex allocator PERSISTS across frames (original evidence:
        //     per-frame staging resets only kb/tri-cube counters, fd0 has
        //     no counter reset; the e02 zeroing kernel belongs to the
        //     DELETE path's flags array, not the meshing frame)
        // 6. InsertFramePoints (device: merge + pool alloc + cv anchors)
        InsertFramePointsKernel<<<128, 64>>>(dev.ve, dev.veCnt, dev.pos,
                                             dev.nrm,
                                             (VertexEntry*)dev.vtxCursor,
                                             dev.vtxCap, dev.card, dev.cv,
                                             n, g);
        // 7/8. Z pair
        FindNeighborsExtendZKernel<<<128, 48>>>(
            dev.ve, dev.veCnt, (float3*)dev.pos, (float3*)dev.nrm, dev.card,
            dev.cv, nullptr, n, g, 0);
        MarchingCubesShortVExtendKernel<<<128, 64>>>(
            nullptr, dev.cv, dev.card, dev.ct + (size_t)n, n, 0.f, 0, 0, -1,
            4);
        // 9/10. X pair
        FindNeighborsExtendXKernel<<<128, 48>>>(
            dev.ve, dev.veCnt, (float3*)dev.pos, (float3*)dev.nrm, dev.card,
            dev.cv, nullptr, n, g, 4, 3);
        MarchingCubesShortVExtendKernel<<<128, 64>>>(
            nullptr, dev.cv, dev.card, dev.ct + (size_t)2 * n, n, 0.f, -1, 0,
            0, 3);
        // 11/12. Y pair
        FindNeighborsExtendYKernel<<<128, 48>>>(
            dev.ve, dev.veCnt, (float3*)dev.pos, (float3*)dev.nrm, dev.card,
            dev.cv, nullptr, n, g, 3, 1);
        MarchingCubesShortVExtendKernel<<<128, 64>>>(
            nullptr, dev.cv, dev.card, dev.ct + (size_t)3 * n, n, 0.f, 0, -1,
            0, 1);
        // 13/14. base pair
        FindNeighborsKernel<<<128, 48>>>(
            dev.ve, dev.veCnt, (float3*)dev.pos, (float3*)dev.nrm, dev.card,
            dev.cv, nullptr, n, g, 1);
        MarchingCubesShortVKernel<<<128, 64>>>(nullptr, dev.cv, dev.card,
                                               dev.ct, n, 0.f);
        // 15/16. registry: base (region0) + Extend merge (regions 1..3)
        InsertTriCubesKernel<<<128, 64>>>(dev.ct, dev.te, dev.teCnt, n);
        for (int r = 1; r < 4; ++r)
            InsertTriCubesExtendKernel<<<128, 64>>>(
                dev.ct, dev.te, dev.teCnt, r * n, n);
        // RECON: per-key reconciliation of the Extend merge misses. For
        // every surviving region-1..3 record, host-compute its te bucket,
        // pull that bucket's 40 entries and classify why the kernel lookup
        // missed: found-inside-window / found-outside-window / absent, and
        // whether the base region holds the same key (registration drop).
        if (getenv("RECON")) {
            setvbuf(stdout, nullptr, _IONBF, 0);
            std::printf("recon: begin n=%d\n", n);
            CUDART(cudaDeviceSynchronize());
            std::printf("recon: synced\n");
            std::vector<CubeTriangles> hct(size_t(4) * n);
            CUDART(cudaMemcpy(hct.data(), dev.ct, hct.size() * 80,
                              cudaMemcpyDeviceToHost));
            std::printf("recon: hct copied\n");
            std::vector<int> hcnt(100000);
            CUDART(cudaMemcpy(hcnt.data(), dev.teCnt, 400000,
                              cudaMemcpyDeviceToHost));
            std::printf("recon: hcnt copied\n");
            auto hbucket = [](uint64_t key) {
                auto fld = [](uint64_t v) -> int32_t {
                    const uint32_t f = (uint32_t)(v & 0xFFFFFu);
                    return (f & 0x80000u) ? -(int32_t)(f & 0x7FFFFu)
                                          : (int32_t)f;
                };
                const int32_t x = fld(key >> 40), y = fld(key >> 20),
                             z = fld(key);
                int32_t h = (x * 73856093) ^ (y * 19349669) ^ (z * 83492791);
                int64_t b = (int64_t)(h % 100000) + 100000;
                return (int)(b % 100000);
            };
            int surv = 0, inWin = 0, outWin = 0, nowhere = 0, dupBase = 0;
            int shown = 0;
            for (int idx = n; idx < 4 * n; ++idx) {
                if (idx == n)
                    std::fprintf(stderr, "recon: loop entered idx=%d\n", idx);
                const uint64_t key = hct[idx].key;
                if ((int64_t)key < 1) continue;
                ++surv;
                const int b = hbucket(key);
                if (b < 0 || b >= 100000) {
                    std::printf("recon: BAD BUCKET b=%d key=%llu\n", b,
                                (unsigned long long)key);
                    continue;
                }
                if ((surv & 127) == 0) std::printf("recon: at surv=%d\n", surv);
                const int lim = hcnt[b] < 40 ? hcnt[b] : 40;
                TriEntry hb[40];
                CUDART(cudaMemcpy(hb, dev.te + (size_t)b * 40,
                                  40 * sizeof(TriEntry),
                                  cudaMemcpyDeviceToHost));
                int slot = -1;
                for (int k = 0; k < 40; ++k)
                    if (hb[k].key == key) { slot = k; break; }
                if (slot >= 0 && slot < lim) {
                    ++inWin;
                    continue;
                }
                if (slot >= 0) {
                    ++outWin;
                    if (shown < 4) {
                        ++shown;
                        std::printf(
                            "recon OUTWIN idx=%d key=%llu b=%d slot=%d "
                            "cnt=%d\n",
                            idx, (unsigned long long)key, b, slot, hcnt[b]);
                    }
                    continue;
                }
                ++nowhere;
                bool inBase = false;
                for (int j = 0; j < n; ++j)
                    if (hct[j].key == key) { inBase = true; break; }
                if (inBase) ++dupBase;
                if (shown < 6) {
                    ++shown;
                    std::printf(
                        "recon NOWHERE idx=%d key=%llu b=%d cnt=%d "
                        "inBase=%d heads=%d,%d,%d,%d,%d,%d\n",
                        idx, (unsigned long long)key, b, hcnt[b], (int)inBase,
                        hct[idx].tri[0][0], hct[idx].tri[1][0],
                        hct[idx].tri[2][0], hct[idx].tri[3][0],
                        hct[idx].tri[4][0], hct[idx].tri[5][0]);
                    for (int k = 0; k < 6; ++k)
                        std::printf("  te[%d] key=%llu idx=%d\n", k,
                                    (unsigned long long)hb[k].key,
                                    hb[k].triIdx);
                }
            }
            long long regNow = 0;
            for (int b = 0; b < 100000; ++b) regNow += hcnt[b] < 40 ? hcnt[b] : 40;
            std::printf("recon: survivors=%d inWin=%d outWin=%d nowhere=%d "
                        "dupBase=%d registeredNow=%lld\n",
                        surv, inWin, outWin, nowhere, dupBase, regNow);
            return 0;
        }
        // 17. occupancy store over all 4n. he and the triangle-slot
        //     cursor PERSIST across frames (multi-frame semantics: the
        //     per-frame staging resets only kb/te counters; he is reset
        //     once at Initialize).
        CUDART(cudaMemset(dev.counters + 3, 0, 8));  // evict/ovf cursors
        if (!quiet) {
            CUDART(cudaMemset(dev.counters, 0, 16));
            CensusCtKernel<<<256, 256>>>(dev.ct, 4 * n, dev.counters);
            ScanTeKernel<<<256, 256>>>(dev.te, 100000 * 40,
                                       dev.counters + 3);
            int c3[4] = {-1, -1, -1, -1};
            cudaMemcpy(c3, dev.counters, 16, cudaMemcpyDeviceToHost);
            std::printf(
                "ct census @occ-entry: aliveKeys=%d liveA=%d liveB=%d "
                "teAlive=%d\n",
                c3[0], c3[1], c3[2], c3[3]);
        }
        // re-clear evict/ovf cursors: the census block aliased counters+3
        // (ScanTeKernel wrote teAlive there), which would pre-seed the
        // eviction cursor and corrupt the occ diag readback.
        CUDART(cudaMemset(dev.counters + 3, 0, 8));
        // OCC_SERIAL=1 -> single-thread launch (race bisection: if the
        // serial run matches the CPU authority, the divergence is a
        // data race inside the parallel launch).
        const int triCap = dev.triCap;  // global slot capacity
        if (getenv("OCC_SERIAL"))
            InsertOccupiedCubeTrianglesKernel<<<1, 1>>>(
                dev.ct, 4 * n, dev.he, dev.triScratch, dev.triSlotCursor,
                dev.evictScratch, dev.counters + 3, dev.ovfScratch,
                dev.counters + 4, triCap);
        else
            InsertOccupiedCubeTrianglesKernel<<<128, 64>>>(
                dev.ct, 4 * n, dev.he, dev.triScratch, dev.triSlotCursor,
                dev.evictScratch, dev.counters + 3, dev.ovfScratch,
                dev.counters + 4, triCap);
        if (getenv("SKIP_TAIL")) {
            CUDART(cudaDeviceSynchronize());
            // dump: first 4 ct keys + the bucket for ct[0].key
            std::vector<CubeTriangles> hct0(8);
            cudaMemcpy(hct0.data(), dev.ct, 8 * 80, cudaMemcpyDeviceToHost);
            std::vector<PointRecord> hc0(4);
            cudaMemcpy(hc0.data(), dev.card, 4 * 48, cudaMemcpyDeviceToHost);
            for (int k = 0; k < 4; ++k)
                std::printf("diag ct[%d].key=%llu (card=%llu) tri0=%d\n", k,
                            (unsigned long long)hct0[k].key,
                            (unsigned long long)hc0[k].key, hct0[k].tri[0][0]);
            auto hx = (int32_t)((hct0[0].key >> 40) & 0xFFFFF);
            auto hy = (int32_t)((hct0[0].key >> 20) & 0xFFFFF);
            auto hz = (int32_t)(hct0[0].key & 0xFFFFF);
            if (hx > 0x80000) hx = -((int32_t)(hct0[0].key >> 40) & 0x7FFFF);
            if (hy > 0x80000) hy = -((int32_t)(hct0[0].key >> 20) & 0x7FFFF);
            if (hz > 0x80000) hz = -((int32_t)(hct0[0].key & 0x7FFFF));
            int32_t hh = (hx * 73856093) ^ (hy * 19349669) ^ (hz * 83492791);
            int32_t b0 = hh % 1000000;
            if (b0 < 0) b0 += 1000000;
            std::vector<HashEntry> hhe0(10);
            cudaMemcpy(hhe0.data(), dev.he + (size_t)b0 * 10, 400,
                       cudaMemcpyDeviceToHost);
            for (int k = 0; k < 10; ++k)
                std::printf("diag he[b0][%d] key=%llu m2=%d v0=%d\n", k,
                            (unsigned long long)hhe0[k].key, hhe0[k].m2,
                            hhe0[k].v[0]);
            CUDART(cudaMemset(dev.counters, 0, 12));
            CensusCtKernel<<<256, 256>>>(dev.ct, 4 * n, dev.counters);
            int c4[3] = {-1, -1, -1};
            cudaMemcpy(c4, dev.counters, 12, cudaMemcpyDeviceToHost);
            std::printf("ct census @exit: aliveKeys=%d liveA=%d liveB=%d\n",
                        c4[0], c4[1], c4[2]);
            // host-side full audit of he (ground truth without ScanHe):
            // pull all bucketsMain*10 entries, count key>=1 / m2 histogram /
            // unique keys, and cross-check slotless entries against ct.
            {
                std::vector<CubeTriangles> hctAll(size_t(4) * n);
                CUDART(cudaMemcpy(hctAll.data(), dev.ct,
                                  hctAll.size() * 80,
                                  cudaMemcpyDeviceToHost));
                const long long nHe =
                    (long long)dev.bucketsMain * 10;
                std::vector<HashEntry> hhe(
                    (size_t)dev.bucketsMain * 10);
                CUDART(cudaMemcpy(hhe.data(), dev.he,
                                  (size_t)dev.bucketsMain * 10 * 40,
                                  cudaMemcpyDeviceToHost));
                long long alive = 0, mA = 0, m3 = 0, m2other = 0, slots = 0;
                std::vector<uint64_t> keysSeen;
                keysSeen.reserve(2000);
                long long shownSlotless = 0;
                for (long long i = 0; i < nHe; ++i) {
                    const HashEntry& e = hhe[i];
                    if ((int64_t)e.key < 1) continue;
                    ++alive;
                    keysSeen.push_back(e.key);
                    if (e.m2 >= 0) ++mA; else if (e.m2 == -3) ++m3;
                    else ++m2other;
                    for (int j = 0; j < 5; ++j)
                        if (e.v[j] >= 0) ++slots;
                    if (e.m2 == -3 && shownSlotless < 5) {
                        ++shownSlotless;
                        // find the ct records holding this key
                        int hits = 0;
                        for (int idx2 = 0; idx2 < 4 * n && hits < 3;
                             ++idx2) {
                            if (hctAll[idx2].key != e.key) continue;
                            ++hits;
                            std::printf(
                                "audit SLOTLESS key=%llu v=[%d %d %d %d %d] "
                                "ct[%d] heads=%d,%d,%d,%d,%d,%d\n",
                                (unsigned long long)e.key, e.v[0], e.v[1],
                                e.v[2], e.v[3], e.v[4], idx2,
                                hctAll[idx2].tri[0][0],
                                hctAll[idx2].tri[1][0],
                                hctAll[idx2].tri[2][0],
                                hctAll[idx2].tri[3][0],
                                hctAll[idx2].tri[4][0],
                                hctAll[idx2].tri[5][0]);
                        }
                        if (!hits)
                            std::printf(
                                "audit SLOTLESS key=%llu v=[%d %d %d %d %d] "
                                "NO CT RECORD\n",
                                (unsigned long long)e.key, e.v[0], e.v[1],
                                e.v[2], e.v[3], e.v[4]);
                    }
                }
                std::sort(keysSeen.begin(), keysSeen.end());
                long long uniq = 0;
                for (size_t i2 = 0; i2 < keysSeen.size(); ++i2)
                    if (i2 == 0 || keysSeen[i2] != keysSeen[i2 - 1]) ++uniq;
                // bucket-collision histogram for the live-A keys (explains
                // claim CAS losses: concurrent same-bucket claims race on
                // the same first-free entry and the loser drops its record)
                {
                    std::vector<int> buckets;
                    buckets.reserve(2000);
                    for (int idx2 = 0; idx2 < 4 * n; ++idx2) {
                        if (hctAll[idx2].tri[0][0] < 0) continue;
                        if ((int64_t)hctAll[idx2].key < 1) continue;
                        int32_t x2, y2, z2;
                        // unpack
                        auto fld = [](uint64_t v) -> int32_t {
                            const uint32_t f = (uint32_t)(v & 0xFFFFFu);
                            return (f & 0x80000u)
                                       ? -(int32_t)(f & 0x7FFFFu)
                                       : (int32_t)f;
                        };
                        x2 = fld(hctAll[idx2].key >> 40);
                        y2 = fld(hctAll[idx2].key >> 20);
                        z2 = fld(hctAll[idx2].key);
                        int32_t h2 = (x2 * 73856093) ^ (y2 * 19349669) ^
                                     (z2 * 83492791);
                        int64_t b2 = (int64_t)(h2 % dev.bucketsMain) +
                                     dev.bucketsMain;
                        buckets.push_back((int)(b2 % dev.bucketsMain));
                    }
                    std::sort(buckets.begin(), buckets.end());
                    int maxRun = 0, curRun = 0, pairs = 0;
                    for (size_t i3 = 0; i3 < buckets.size(); ++i3) {
                        if (i3 && buckets[i3] == buckets[i3 - 1]) {
                            ++curRun;
                            pairs += curRun;
                        } else {
                            curRun = 0;
                        }
                        if (curRun + 1 > maxRun) maxRun = curRun + 1;
                    }
                    std::printf(
                        "audit buckets: liveA=%zu maxCollide=%d "
                        "collidePairs=%d bucketsMain=%d\n",
                        buckets.size(), maxRun, pairs, dev.bucketsMain);
                }
                std::printf(
                    "audit he: alive=%lld uniqKeys=%lld m2ge0=%lld m2=-3=%lld "
                    "m2other=%lld vSlots=%lld triCursor=?\n",
                    alive, uniq, mA, m3, m2other, slots);
                int tcur = -1;
                cudaMemcpy(&tcur, dev.triSlotCursor, 4,
                           cudaMemcpyDeviceToHost);
                std::printf("audit triSlotCursor=%d\n", tcur);
            }
            return 0;
        }  // diag
        // 18. drop cubes whose both groups died
        DeleteEmptyCubeTrianglesKernel2<<<128, 64>>>(
            dev.ct, 4 * n, dev.he, dev.idxScratch, dev.counters + 1, nullptr,
            nullptr);
        // 19. clamp counter
        CorrectTriangleCounterKernel<<<1, 32>>>(dev.counters + 1);
        // 20. mark dead triangles {0,0,0}
        // 21. tail-compaction
        ClearInvalidCubeTrianglePtrsKernel<<<128, 64>>>(
            dev.he, dev.counters + 1, dev.counters + 2, dev.triScratch,
            dev.triSlotCursor, dev.idxScratch, nullptr);
        CUDART(cudaDeviceSynchronize());
        return 0;
    }

    void Release() { FreeAll(dev); }
};

}  // namespace imgpu

// ---- stage-hash diagnostic: run the pipeline once, emitting an FNV1a
// fingerprint of the device state after each stage. Diffing the columns
// across runs locates the first diverging kernel (261207 race hunt).
namespace imgpu {
static unsigned long long Fnv(const void* p, size_t bytes) {
    const unsigned char* d = (const unsigned char*)p;
    unsigned long long h = 1469598103934665603ull;
    for (size_t i = 0; i < bytes; ++i) {
        h ^= d[i];
        h *= 1099511628211ull;
    }
    return h;
}
static unsigned long long HashDev(const void* dev, size_t bytes) {
    static std::vector<unsigned char> tmp;
    tmp.resize(bytes);
    cudaMemcpy(tmp.data(), dev, bytes, cudaMemcpyDeviceToHost);
    return Fnv(tmp.data(), bytes);
}
}  // namespace imgpu

void GpuProbeStageHashes(float grid, const imgpu::PointRecord* cards, int n,
                         unsigned long long out[10]) {
    using namespace imgpu;
    GpuMesh m;
    if (m.Initialize(grid)) return;
    m.frameCount = n;
    cudaMemcpy(m.dev.card, cards, (size_t)n * 48, cudaMemcpyHostToDevice);
    ResetRemoveDumpHashBucketKernel<<<128, 256>>>(
        (HashBucket*)m.dev.kb, m.dev.kbOvfCnt, 100000);
    ResetTriCubesKernel<<<128, 64>>>(m.dev.teCnt);
    InsertCubeKeysKernel<<<128, 64>>>(m.dev.kb, m.dev.kb20, m.dev.kbOvfCnt,
                                      m.dev.card, n);
    ClearDumpCubesKernel<<<128, 64>>>(m.dev.kb, m.dev.kb20, m.dev.card);
    cudaDeviceSynchronize();
    const int n4 = n * 4;
    out[0] = HashDev(m.dev.card, (size_t)n * 48);          // staged cards
    BlurVoxelPointsKernel<<<128, 48>>>(m.dev.ve, m.dev.veCnt, m.dev.pos,
                                       m.dev.nrm, m.dev.card, n, grid);
    InterpSDKernel<<<128, 48>>>(m.dev.card, m.dev.kb, m.dev.kb20, m.dev.sd,
                                n, grid);
    ResetSDKernel<<<128, 48>>>(m.dev.card, m.dev.sd, n);
    cudaMemset(m.dev.vtxCursor, 0, 4);
    InsertFramePointsKernel<<<128, 64>>>(
        m.dev.ve, m.dev.veCnt, m.dev.pos, m.dev.nrm,
        (VertexEntry*)m.dev.vtxCursor, m.dev.vtxCap, m.dev.card, m.dev.cv,
        n, grid);
    cudaDeviceSynchronize();
    out[1] = HashDev(m.dev.cv, (size_t)n * 16 * 20);       // after IFP
    out[2] = HashDev(m.dev.pos, (size_t)m.dev.vtxCap * 12);
    out[3] = HashDev(m.dev.ve, (size_t)m.dev.veBuckets * 20 * 16);
    FindNeighborsExtendZKernel<<<128, 48>>>(
        m.dev.ve, m.dev.veCnt, (float3*)m.dev.pos, (float3*)m.dev.nrm,
        m.dev.card, m.dev.cv, nullptr, n, grid, 0);
    cudaDeviceSynchronize();
    out[4] = HashDev(m.dev.cv, (size_t)n * 16 * 20);       // after FN-Z
    MarchingCubesShortVExtendKernel<<<128, 64>>>(
        nullptr, m.dev.cv, m.dev.card, m.dev.ct + n, n, 0.f, 0, 0, -1, 4);
    cudaDeviceSynchronize();
    out[5] = HashDev(m.dev.ct + n, (size_t)n * 80);        // region Z
    FindNeighborsExtendXKernel<<<128, 48>>>(
        m.dev.ve, m.dev.veCnt, (float3*)m.dev.pos, (float3*)m.dev.nrm,
        m.dev.card, m.dev.cv, nullptr, n, grid, 4, 3);
    cudaDeviceSynchronize();
    out[6] = HashDev(m.dev.cv, (size_t)n * 16 * 20);       // after FN-X
    MarchingCubesShortVExtendKernel<<<128, 64>>>(
        nullptr, m.dev.cv, m.dev.card, m.dev.ct + (size_t)2 * n, n, 0.f, -1,
        0, 0, 3);
    cudaDeviceSynchronize();
    out[7] = HashDev(m.dev.ct + (size_t)2 * n, (size_t)n * 80);  // region X
    FindNeighborsExtendYKernel<<<128, 48>>>(
        m.dev.ve, m.dev.veCnt, (float3*)m.dev.pos, (float3*)m.dev.nrm,
        m.dev.card, m.dev.cv, nullptr, n, grid, 3, 1);
    cudaDeviceSynchronize();
    out[8] = HashDev(m.dev.cv, (size_t)n * 16 * 20);       // after FN-Y+base
    FindNeighborsKernel<<<128, 48>>>(
        m.dev.ve, m.dev.veCnt, (float3*)m.dev.pos, (float3*)m.dev.nrm,
        m.dev.card, m.dev.cv, nullptr, n, grid, 1);
    MarchingCubesShortVKernel<<<128, 64>>>(nullptr, m.dev.cv, m.dev.card,
                                           m.dev.ct, n, 0.f);
    cudaDeviceSynchronize();
    out[8] = HashDev(m.dev.cv, (size_t)n * 16 * 20);       // after FN-base
    out[9] = HashDev(m.dev.ct, (size_t)n4 * 80);           // all ct
    m.Release();
}

namespace imgpu {
__global__ void ScanHeKernel(const HashEntry* he, int total, int* out) {
    const int stride = (int)(gridDim.x * blockDim.x);
    for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); i < total;
         i += stride) {
        const HashEntry& e = he[i];
        if ((int64_t)e.key >= 1) {
            atomicAdd(&out[0], 1);
            if (e.m2 != -3) atomicAdd(&out[1], 1);
        }
    }
}
}  // namespace imgpu

// ---- single-card cv dump: run staging+FN-base for the full scene and
// return card `cardIdx`'s 16-slot block after FN-base (step-5 diff vs CPU
// BuildRecordCornersShifted).
void GpuProbeDumpCorners(float grid, const imgpu::PointRecord* cards, int n,
                         int cardIdx, imgpu::CubeVertex out[16]) {
    using namespace imgpu;
    GpuMesh m;
    if (m.Initialize(grid)) return;
    m.frameCount = n;
    cudaMemcpy(m.dev.card, cards, (size_t)n * 48, cudaMemcpyHostToDevice);
    ResetRemoveDumpHashBucketKernel<<<128, 256>>>(
        (HashBucket*)m.dev.kb, m.dev.kbOvfCnt, 100000);
    ResetTriCubesKernel<<<128, 64>>>(m.dev.teCnt);
    InsertCubeKeysKernel<<<128, 64>>>(m.dev.kb, m.dev.kb20, m.dev.kbOvfCnt,
                                      m.dev.card, n);
    ClearDumpCubesKernel<<<128, 64>>>(m.dev.kb, m.dev.kb20, m.dev.card);
    BlurVoxelPointsKernel<<<128, 48>>>(m.dev.ve, m.dev.veCnt, m.dev.pos,
                                       m.dev.nrm, m.dev.card, n, grid);
    InterpSDKernel<<<128, 48>>>(m.dev.card, m.dev.kb, m.dev.kb20, m.dev.sd,
                                n, grid);
    ResetSDKernel<<<128, 48>>>(m.dev.card, m.dev.sd, n);
    cudaMemset(m.dev.vtxCursor, 0, 4);
    InsertFramePointsKernel<<<128, 64>>>(
        m.dev.ve, m.dev.veCnt, m.dev.pos, m.dev.nrm,
        (VertexEntry*)m.dev.vtxCursor, m.dev.vtxCap, m.dev.card, m.dev.cv,
        n, grid);
    FindNeighborsKernel<<<128, 48>>>(
        m.dev.ve, m.dev.veCnt, (float3*)m.dev.pos, (float3*)m.dev.nrm,
        m.dev.card, m.dev.cv, nullptr, n, grid, 1);
    cudaDeviceSynchronize();
    cudaMemcpy(out, m.dev.cv + (size_t)cardIdx * 16, 16 * sizeof(CubeVertex),
               cudaMemcpyDeviceToHost);
    m.Release();
}

// ---- step-5 probe entry: run the pipeline on a host card set and
// report (valid triangle count, vertex count). Valid triangle = a
// CubeTriangles record with any live group head (>= 0).
int GpuProbeRun(float grid, const imgpu::PointRecord* cards, int n,
                int* pntri, int* pnvtx) {
    using namespace imgpu;
    // MC tables MUST be uploaded before any MC launch (261207: the e2e
    // probe skipped this -> all-zero tables -> zero triangles; the
    // "4266 live slots" were unwritten VRAM heads)
    {
        unsigned int he[256];
        int ht[256][16];
        for (int k = 0; k < 256; ++k) he[k] = im::kEdgeTable[k];
        for (int a = 0; a < 256; ++a)
            for (int b = 0; b < 16; ++b) ht[a][b] = im::kTriTable[a][b];
        UploadMCTables(he, ht);
    }
    GpuMesh m;
    if (m.Initialize(grid)) return -1;
    if (m.InsertFramePoints(cards, n) < 0) return -2;
    const int rc = m.Construct();
    if (rc) return rc;
    // vertex count = mesh vertex cursor
    int vtx = -1;
    cudaMemcpy(&vtx, m.dev.vtxCursor, 4, cudaMemcpyDeviceToHost);
    // triangle count: scan the 4n CubeTriangles records
    std::vector<CubeTriangles> hct((size_t)n * 4);
    cudaMemcpy(hct.data(), m.dev.ct, (size_t)n * 4 * 80,
               cudaMemcpyDeviceToHost);
    long long tris = 0;
    long long perRegion[4] = {0, 0, 0, 0};
    int firstHit = -1;
    for (int i = 0; i < n * 4; ++i) {
        const auto& r = hct[i];
        if ((int64_t)r.key < 1) continue;
        for (int s = 0; s < 6; ++s)
            if (r.tri[s][0] >= 0) {
                ++tris;
                ++perRegion[i / n];
                if (firstHit < 0) firstHit = i;
            }
    }
    if (firstHit >= 0) {
        std::printf("firstHit rec %d: key=%llu heads:", firstHit,
                    (unsigned long long)hct[firstHit].key);
        for (int s = 0; s < 6; ++s)
            std::printf(" %d", hct[firstHit].tri[s][0]);
        std::printf("\n");
    }
    std::printf("mine per-region tris: base=%lld Z=%lld X=%lld Y=%lld\n",
                perRegion[0], perRegion[1], perRegion[2], perRegion[3]);
    // he direct dump: first 10000 entries + alive-key scan of a slice
    {
        std::vector<HashEntry> hhe(10000);
        cudaMemcpy(hhe.data(), m.dev.he, 10000 * 40, cudaMemcpyDeviceToHost);
        int alive = 0, withSlots = 0;
        for (int k = 0; k < 10000; ++k) {
            if ((int64_t)hhe[k].key >= 1) {
                ++alive;
                if (hhe[k].m2 != -3) ++withSlots;
            }
        }
        std::printf("he slice: alive=%d withSlots=%d e0={k=%llu,c=%d,m=%d}\n",
                    alive, withSlots, (unsigned long long)hhe[0].key,
                    hhe[0].cnt, hhe[0].m2);
    }
    // also count via the occupancy registry (the original's GetRealTriangleNum
    // metric: he live slots) for a same-stage comparison
    CUDART(cudaMemset(m.dev.counters + 5, 0, 4));
    CountTraingleNumInHashKernel<<<128, 64>>>(m.dev.he, m.dev.counters + 5);
    int heCount = -1;
    cudaMemcpy(&heCount, m.dev.counters + 5, 4, cudaMemcpyDeviceToHost);
    std::printf("mine he-count: %d\n", heCount);
    {
        int db[2] = {-1, -1};
        cudaMemcpy(db, m.dev.counters + 3, 8, cudaMemcpyDeviceToHost);
        std::printf("occ diag: evictions=%d liveA_seen=%d\n", db[0], db[1]);
    }
    {
        CUDART(cudaMemset(m.dev.counters + 6, 0, 8));
        imgpu::ScanHeKernel<<<256, 256>>>(m.dev.he, m.dev.bucketsMain * 10,
                                          m.dev.counters + 6);
        int sc[2] = {-1, -1};
        cudaMemcpy(sc, m.dev.counters + 6, 8, cudaMemcpyDeviceToHost);
        std::printf("he scan: aliveEntries=%d entriesWithSlot=%d\n", sc[0],
                    sc[1]);
    }
    // final triangle count = the occupancy registry's live-slot count
    // (the original's GetRealTriangleNum metric). The ct-slot census
    // above (variable tris, 6515) counts MC production including
    // preserved phantom-zero slot heads -- NOT the final count.
    *pntri = heCount;
    *pnvtx = vtx;
    m.Release();
    return 0;
}

// ---- multi-frame session: ONE persistent GpuMesh across frames
// (he/ve/vertices persist across frames; the staging inside
// InsertFramePoints resets kb / te counters per frame -- the original
// per-frame contract). Per frame: ntri = he live-slot count (the
// original's GetRealTriangleNum metric), nvtx = vertex pool cursor.
int GpuProbeSessionMulti(float grid, const imgpu::PointRecord* const* frames,
                         const int* counts, int nframes, int* ntriOut,
                         int* nvtxOut) {
    using namespace imgpu;
    {
        unsigned int he[256];
        int ht[256][16];
        for (int k = 0; k < 256; ++k) he[k] = im::kEdgeTable[k];
        for (int a = 0; a < 256; ++a)
            for (int b = 0; b < 16; ++b) ht[a][b] = im::kTriTable[a][b];
        UploadMCTables(he, ht);
    }
    GpuMesh m;
    m.quiet = 1;
    if (m.Initialize(grid)) return -1;
    for (int f = 0; f < nframes; ++f) {
        const int n = counts[f];
        if (n < 1 || m.InsertFramePoints(frames[f], n) < 0) {
            ntriOut[f] = -1;
            nvtxOut[f] = -1;
            continue;
        }
        const int rc = m.Construct();
        if (rc) {
            ntriOut[f] = -2;
            nvtxOut[f] = -2;
            continue;
        }
        int heCount = -1;
        CUDART(cudaMemset(m.dev.counters + 5, 0, 4));
        CountTraingleNumInHashKernel<<<128, 64>>>(m.dev.he,
                                                  m.dev.counters + 5);
        cudaMemcpy(&heCount, m.dev.counters + 5, 4,
                   cudaMemcpyDeviceToHost);
        int vtx = -1;
        cudaMemcpy(&vtx, m.dev.vtxCursor, 4, cudaMemcpyDeviceToHost);
        ntriOut[f] = heCount;
        nvtxOut[f] = vtx;
    }
    m.Release();
    return 0;
}

// ---- per-frame timing (step 6b): same session shape as
// GpuProbeSessionMulti but measures each frame's InsertFramePoints +
// Construct wall time (Construct ends with a device synchronize, so the
// host clock covers the GPU completion). msOut[f] = frame ms.
int GpuProbePerf(float grid, const imgpu::PointRecord* const* frames,
                 const int* counts, int nframes, double* msOut) {
    using namespace imgpu;
    {
        unsigned int he[256];
        int ht[256][16];
        for (int k = 0; k < 256; ++k) he[k] = im::kEdgeTable[k];
        for (int a = 0; a < 256; ++a)
            for (int b = 0; b < 16; ++b) ht[a][b] = im::kTriTable[a][b];
        UploadMCTables(he, ht);
    }
    GpuMesh m;
    m.quiet = 1;
    if (m.Initialize(grid)) return -1;
    LARGE_INTEGER freq, t0, t1;
    QueryPerformanceFrequency(&freq);
    for (int f = 0; f < nframes; ++f) {
        const int n = counts[f];
        if (n < 1) { msOut[f] = -1.0; continue; }
        QueryPerformanceCounter(&t0);
        m.InsertFramePoints(frames[f], n);
        m.Construct();
        QueryPerformanceCounter(&t1);
        msOut[f] = (double)(t1.QuadPart - t0.QuadPart) * 1000.0 /
                   (double)freq.QuadPart;
    }
    m.Release();
    return 0;
}

// ---- nullframe return-code parity (acceptance): codes[0..4] =
// {fresh-Construct, ins(nullptr,0), Construct-after-empty, ins(valid,1),
// Construct-after-valid}. Expected on BOTH sides: {-1211, -1, -1211,
// 0, 0} (fd0 step-13 chain: a8d0 reads [+0x150] frame count, N<=0 ->
// -1 -> -10 -> -1200 -> -1211).
int GpuProbeNullCodes(float grid, int* codes) {
    using namespace imgpu;
    {
        unsigned int he[256];
        int ht[256][16];
        for (int k = 0; k < 256; ++k) he[k] = im::kEdgeTable[k];
        for (int a = 0; a < 256; ++a)
            for (int b = 0; b < 16; ++b) ht[a][b] = im::kTriTable[a][b];
        UploadMCTables(he, ht);
    }
    GpuMesh m;
    m.quiet = 1;
    if (m.Initialize(grid)) return -1;
    codes[0] = m.Construct();                    // fresh -> -1211
    codes[1] = m.InsertFramePoints(nullptr, 0);  // -> -1
    codes[2] = m.Construct();                    // empty staged -> -1211
    imgpu::PointRecord c{};
    c.key = PackCubeHost(9, 8, 7);
    c.w1 = -0.5f;
    c.w2 = 1000000.f;
    c.s = 1.f;
    codes[3] = m.InsertFramePoints(&c, 1);       // -> 0
    codes[4] = m.Construct();                    // -> 0
    m.Release();
    return 0;
}


