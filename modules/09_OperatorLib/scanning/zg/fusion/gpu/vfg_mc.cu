// ============================================================================
// vfg_mc.cu — 【M3 Task 16＋Task 17】M3 域：M1 活跃立方体枚举核＋M2 发射核
//             ＋host API
// ============================================================================
// 合同见 vfg_mc.h 头注释。实现要点：
//   · 两核同 TU——kMcCornerOff/kMcEdgeCorners/设备 MC 表共用（单一事实源，
//     勿复制表——Task 16 质量审查 M-2 裁定）。
//   · mcEmit 数学一律经 vfg_math.h M3 法典段（vfgMc*/VFG_* 宏）；
//     -fmad=false per-TU 经 CMake GLOB 自动生效。
//   · 字符串字面量一律 ASCII（nvcc DBCS 坑——中文只进注释，Task 6 实证）。
//   · 分配全检＋sticky 错误位（不 throw）——vfg_table.cu 先例。
// ============================================================================
#include "vfg_mc.h"
#include "vfg_math.h"   // vfgMc* M3 法典段＋VFG_* 宏（Task 17）
#include "vfg_table.cuh"  // vfgProbeFind/vfgPackKey/vfgUnpackKey（Task 6）
#include "vf/vf_types.h"  // kMcSnapEps/kMcSnapKeySalt（端点吸附——与 CPU vf_core.cpp 单一事实源）

// 产线 MC 表（D 字节级——edgeTable/triTable 单一事实源）。**搬不抄**：本 TU
// include 产线头（零改动），设备侧 __constant__ 镜像经首调一次性符号拷贝
// 灌入（数据源＝产线表——产线表若变，设备镜像自动跟随；无第二份表文本）。
#include "../src/vf_mc_tables.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "common/calib_logging.h"

CALIB_DEFINE_LOG_TAG(09, VfgMc)

namespace vfg {
namespace {

constexpr int kBlock = 256;

/// 全检助手：失败＝log（调用方置 sticky 位）——vfg_table.cu 同款纪律
bool cudaOk(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        CALIB_LOG_ERROR("{}: {}", what, cudaGetErrorString(e));
        return false;
    }
    return true;
}

unsigned gridOf(size_t n) {  // n>=1 契约（调用方已处理空态）
    return unsigned((n + kBlock - 1) / kBlock);
}

/// D 位序角偏移——与 CPU vf_core.cpp:128-129 kCornerOff **逐位同**（本 TU
/// 单一事实源；步长 1＝D-T4" 261121 裁定：棱长 1 格、每格恰一套立方体边
/// 对边铺满无重叠）：
///   bit0(0,0,0) bit1(0,1,0) bit2(0,1,1) bit3(0,0,1)
///   bit4(1,0,0) bit5(1,1,0) bit6(1,1,1) bit7(1,0,1)   （(dx,dy,dz)）
/// 消费序同 CPU :234（kx+off[0], ky+off[1], kz+off[2]）。位序实证：D 5.5
/// 调用序 lookup(F2,F1+2,F0)->bit1 … 位权 2/4/8/0x10..0x80（vf_core.cpp:
/// 109-122 完整记录）——**非 Bourke 序**（+x 在 bit4 不在 bit1），勿"修正"。
/// 【M-2 落定】Task 17 mcEmitKernel（本 TU）消费本常量：cubeindex 位权即
/// 此表位序（inside[i]<<i）＋8 角重查/质心遍历同序——**两核同 TU＝单一
/// 事实源，勿复制表**（Task 16 质量审查 M-2 裁定）。
/// （__device__ 限定：核内运行时下标 [i] 引用须驻设备内存——constexpr
///   标量可折叠，数组不可。）
__device__ constexpr int kMcCornerOff[8][3] = {
    {0, 0, 0}, {0, 1, 0}, {0, 1, 1}, {0, 0, 1},
    {1, 0, 0}, {1, 1, 0}, {1, 1, 1}, {1, 0, 1}};

/// 棱→角对表——逐位抄自 CPU vf_core.cpp:134-136 kEdgeCorners（D 5.5
/// FUN_18079e6b0 switch 槽对实证：{0,1},{1,2},...,{3,7}——非 Bourke 序，
/// 与上表配套）。mcEmitKernel 运行时下标消费（__device__ 同上因）。
__device__ constexpr int kMcEdgeCorners[12][2] = {
    {0, 1}, {1, 2}, {2, 3}, {3, 0}, {4, 5}, {5, 6}, {6, 7}, {7, 4},
    {0, 4}, {1, 5}, {2, 6}, {3, 7}};

/// MC 表设备常量内存镜像（edgeTable 1KB＋triTable 16KB——constant 预算
/// 64KB 内）。数据源＝产线头 kEdgeTable/kTriTable（见上方 include 注释）。
__constant__ unsigned int kMcEdgeTable[256];
__constant__ int kMcTriTable[256][16];

/// 首调一次性 H2D 灌表（magic static 线程安全）。cudaMemcpyToSymbol 阻塞
/// 语义：返回时拷贝已完成——后续任意流上的内核发射必见全表。失败粘性
/// 缓存于静态 bool（与 sticky 纪律一致——进程重启才重试）。
bool mcTablesUpload() {
    static const bool ok =
        ::cudaMemcpyToSymbol(kMcEdgeTable, kEdgeTable, sizeof(kEdgeTable)) ==
            cudaSuccess &&
        ::cudaMemcpyToSymbol(kMcTriTable, kTriTable, sizeof(kTriTable)) ==
            cudaSuccess;
    return ok;
}

/// M1 活跃枚举核（1 槽/线程 grid-stride；空槽早退）。
/// 双错误旗标：tblError＝表侧（vfgProbeFind 探测超限自动置位——本核无须
/// 转发）；lstError＝列表侧（容量溢出哨兵）。无 __syncthreads——纯逐槽
/// 独立工作，发散安全。
///
/// 容量门回退论证：溢出线程 atomicAdd 后 atomicSub 回退——每溢出线程净
/// 贡献 0，计数器终值＝成功写入数（count 只计成功的）；计数器不低于在途
/// 成功数 → 成功槽号 [0,n) 永不重发（atomicAdd 唯一性），无覆盖写。
__global__ void mcGatherKernel(const uint64_t* __restrict__ keys,
                               size_t tableCap,  // M-3：表容量（原 cap 混名）
                               uint64_t* __restrict__ outKeys, size_t outCap,
                               unsigned* d_count, uint32_t* lstError,
                               uint32_t* tblError) {
    for (size_t s = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         s < tableCap; s += size_t(gridDim.x) * blockDim.x) {
        const uint64_t key = keys[s];
        if (key == 0) continue;   // 空槽早退（GPU 模式 key!=0 即 valid）
        int kx, ky, kz;
        vfgUnpackKey(key, kx, ky, kz);
        // 8 角存在性（vote 模式射线门已删——设计 §2.1 死门裁定；miss＝
        // 整立跳，「未观测角读 +1」在全过门下是死值）。探测超限＝表位已
        // 置（vfgProbeFind 内置）——按未过门处理，host poll 后整调硬错。
        bool all = true;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint64_t hit = vfgProbeFind(
                keys, tableCap,
                vfgPackKey(kx + kMcCornerOff[i][0], ky + kMcCornerOff[i][1],
                           kz + kMcCornerOff[i][2]),
                tblError);
            if (hit == kProbeMiss || hit == kProbeOverflow) {
                all = false;
                break;
            }
        }
        if (!all) continue;
        // 过门：原子发槽（发射序非确定——Task 18 排序吸收；本层合同＝集合）
        const unsigned slot = atomicAdd(d_count, 1u);
        if (size_t(slot) >= outCap) {   // 容量门前置：硬错，绝不静默
            atomicSub(d_count, 1u);     // 回退——count 只计成功的
            atomicOr(lstError, unsigned(kMcErrOverflow));
            continue;                   // 不写；续扫余槽（哨兵已可观测）
        }
        outKeys[slot] = key;
    }
}

/// 发射顶点（核内工作结构——CPU :260-264 Vtx 的设备对应；anchor→ekey、
/// idx 不落地——Task 18 归并时由 ekey 组秩分配）
struct McVtx {
    float x, y, z;      // raw 插值位置（key 空间 float）
    uint64_t ekey;      // D-MC1' 棱键
};

/// CPU :265-283 vertexOnEdge 的设备镜像（数学全经 vfg_math.h M3 法典段）：
/// c0/c1＝kMcEdgeCorners[e] 棱角对；a/b＝角 tsdf（double）；t 插值＋clamp；
/// pos＝float(c0+t·(c1−c0))（int 域角差先算——CPU 字面形）；ekey＝端点键
/// 有序混合。
/// 【zg_chain 端点吸附 261127】CPU vf_core.cpp vertexOnEdge 吸附段同式镜像：
/// 交点离端点中 |tsdf| 较小的一端更近、且该端 |tsdf| < kMcSnapEps → 顶点落
/// 到该端点（pos＝float(格点坐标)、ekey＝格点键^盐——同格点各棱共用一顶点）。
/// 判定只依赖棱两端 tsdf（同一物理棱在相邻立方体内、在相反遍历方向下结论
/// 与位置位模式均一致——归并段幂等门前提；吸附前近零端点恰是该门的误触源）。
/// iso=0 口径：CPU 的 |tsdf−iso| 在 iso=0.0f 下即 |tsdf|。
__device__ __forceinline__ void mcVertexOnEdge(int e, const double sdf[8],
                                               const int csx[8],
                                               const int csy[8],
                                               const int csz[8], McVtx& v) {
    const int c0 = kMcEdgeCorners[e][0], c1 = kMcEdgeCorners[e][1];
    const double a = sdf[c0], b = sdf[c1];               // CPU :267
    const double da = ::fabs(VFG_SUB(a, 0.0));           // CPU 吸附段 |a-iso|
    const double db = ::fabs(VFG_SUB(b, 0.0));
    if (da <= db ? da < vfm::kMcSnapEps : db < vfm::kMcSnapEps) {
        const int s = (da <= db) ? c0 : c1;
        v.x = static_cast<float>(csx[s]);
        v.y = static_cast<float>(csy[s]);
        v.z = static_cast<float>(csz[s]);
        v.ekey = vfgPackKey(csx[s], csy[s], csz[s]) ^ vfm::kMcSnapKeySalt;
        return;
    }
    const double t = vfgMcClampT(vfgMcInterpT(a, b));    // CPU :268-270
    v.x = vfgMcVertexComp(csx[c0], csx[c1], t);          // CPU :271
    v.y = vfgMcVertexComp(csy[c0], csy[c1], t);          // CPU :272
    v.z = vfgMcVertexComp(csz[c0], csz[c1], t);          // CPU :273
    v.ekey = vfgMcEdgeKey(vfgPackKey(csx[c0], csy[c0], csz[c0]),   // :279-282
                          vfgPackKey(csx[c1], csy[c1], csz[c1]));
}

/// M2 发射核（每活跃锚一线程；1 锚/线程 grid-stride）。核语义见 vfg_mc.h
/// Task 17 节注释——CPU vf_core.cpp:247-375 发射段逐行镜像。双设备哨兵：
/// edgeError/triError（各自容量溢出）；tblError＝表侧探测超限（探测内置
/// 置位，host poll 聚合）。无 __syncthreads——逐锚独立工作，发散安全。
///
/// 容量门回退论证（Task 16 同款）：溢出线程 atomicAdd 后 atomicSub 回退——
/// 每溢出线程净贡献 0，计数器终值＝成功写入数（count 只计成功的）；原子
/// 分配唯一性 → 成功槽段 [base,base+3)/[slot] 永不重发，无覆盖写。
__global__ void mcEmitKernel(const uint64_t* __restrict__ actKeys,
                             const unsigned* __restrict__ d_actCount,
                             const uint64_t* __restrict__ tblKeys,
                             const float* __restrict__ tblTsdf, size_t tblCap,
                             uint32_t* tblError,
                             EdgeTicket* __restrict__ edges, size_t edgeCap,
                             unsigned* d_edgeCount, uint32_t* edgeError,
                             TriTicket* __restrict__ tris, size_t triCap,
                             unsigned* d_triCount, uint32_t* triError) {
    // 活跃计数核内直读（mcGather 同步语义已返回——发射前无写者；流序由
    // 调用方保证〔同流或先同步〕）
    const unsigned n = *d_actCount;
    for (unsigned s = unsigned(blockIdx.x) * blockDim.x + threadIdx.x; s < n;
         s += unsigned(gridDim.x) * blockDim.x) {
        const uint64_t anchor = actKeys[s];
        int kx, ky, kz;
        vfgUnpackKey(anchor, kx, ky, kz);
        // —— 8 角重查（M1 未缓存 tsdf——本核读值；链全 8 探测照 CPU
        //    :233-245「chains all 8 corner lookups」；miss 读 +1.0＝CPU
        //    SdfAt :174-178 未观测口径；超限＝表位哨兵已置，按未过门
        //    处理，host poll 后整调硬错）——
        double sdf[8];
        int csx[8], csy[8], csz[8];
        bool inside[8];
        int anyFound = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            csx[i] = kx + kMcCornerOff[i][0];
            csy[i] = ky + kMcCornerOff[i][1];
            csz[i] = kz + kMcCornerOff[i][2];
            const uint64_t hit =
                vfgProbeFind(tblKeys, tblCap,
                             vfgPackKey(csx[i], csy[i], csz[i]), tblError);
            if (hit == kProbeMiss || hit == kProbeOverflow) {
                sdf[i] = 1.0;   // 未观测角读远外（CPU :174-178）
            } else {
                sdf[i] = static_cast<double>(tblTsdf[hit]);
                anyFound += 1;
            }
            inside[i] = sdf[i] < 0.0;   // CPU :238（iso=0）
        }
        if (anyFound != 8) continue;    // CPU :245（mesh only FULLY OBSERVED）
        unsigned ci = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i)     // CPU :247-249（D 位序位权）
            if (inside[i]) ci |= (1u << i);
        // 表门三联（CPU :253-255）
        if (kMcEdgeTable[ci] == 0 || kMcEdgeTable[ci] == 0xffu ||
            kMcTriTable[ci][0] == 0xFF)
            continue;
        // io/oo 质心（CPU :311-322——i 升序累加，double 加法序＝位级契约）
        double io[3] = {0, 0, 0}, oo[3] = {0, 0, 0};
        int ni = 0, no = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            double* acc = inside[i] ? io : oo;
            (inside[i] ? ni : no) += 1;
            acc[0] = VFG_ADD(acc[0], static_cast<double>(csx[i]));
            acc[1] = VFG_ADD(acc[1], static_cast<double>(csy[i]));
            acc[2] = VFG_ADD(acc[2], static_cast<double>(csz[i]));
        }
        const double dirx = vfgMcDir(oo[0], io[0], no, ni);  // CPU :320-322
        const double diry = vfgMcDir(oo[1], io[1], no, ni);
        const double dirz = vfgMcDir(oo[2], io[2], no, ni);
        // 三角循环全 5 槽（CPU :324——禁抄 InstantMesh 上限丢三角缺陷）
        McVtx v0, v1, v2;
        for (int k = 0; k < 16; k += 3) {
            const int e0 = kMcTriTable[ci][k];
            if (e0 == 0xFF) break;      // CPU :326（行尾短路）
            const int e1 = kMcTriTable[ci][k + 1];
            const int e2 = kMcTriTable[ci][k + 2];
            mcVertexOnEdge(e0, sdf, csx, csy, csz, v0);
            mcVertexOnEdge(e1, sdf, csx, csy, csz, v1);
            mcVertexOnEdge(e2, sdf, csx, csy, csz, v2);
            // 锚碰撞门先（CPU :333-338：三顶点键两两不等才发）
            if (v0.ekey == v1.ekey || v0.ekey == v2.ekey ||
                v1.ekey == v2.ekey)
                continue;
            // L1 退化门后（CPU :339-351：raw pos 三对曼哈顿 ≥1e-6）
            const double l1_01 = vfgMcL1(v1.x, v1.y, v1.z, v0.x, v0.y, v0.z);
            const double l1_02 = vfgMcL1(v2.x, v2.y, v2.z, v0.x, v0.y, v0.z);
            const double l1_12 = vfgMcL1(v2.x, v2.y, v2.z, v1.x, v1.y, v1.z);
            if (l1_01 < 1e-6 || l1_02 < 1e-6 || l1_12 < 1e-6) continue;
            // 绕向位（CPU :357-371——raw pos 版；设计 §2.3 混合幂等性下与
            // CPU 注册后位置判定等价）
            const bool wound = vfgMcWoundBit(v0.x, v0.y, v0.z, v1.x, v1.y,
                                             v1.z, v2.x, v2.y, v2.z, dirx,
                                             diry, dirz);
            // 发射：3 棱票（游标原子分配＋容量门前置——超限回退＋哨兵）
            const unsigned eb = atomicAdd(d_edgeCount, 3u);
            if (size_t(eb) + 3 > edgeCap) {
                atomicSub(d_edgeCount, 3u);   // 回退——count 只计成功的
                atomicOr(edgeError, unsigned(kMcErrEdgeOverflow));
                continue;   // 整三角不发（棱不全则三角无意义）
            }
            edges[eb] = EdgeTicket{v0.ekey, v0.x, v0.y, v0.z, 0u};
            edges[eb + 1] = EdgeTicket{v1.ekey, v1.x, v1.y, v1.z, 0u};
            edges[eb + 2] = EdgeTicket{v2.ekey, v2.x, v2.y, v2.z, 0u};
            // 1 三角票（同款容量门；溢出时本三角棱票已写＝孤票——硬错下
            // 输出整体作废，登记于 vfg_mc.h 节注）
            const unsigned tp = atomicAdd(d_triCount, 1u);
            if (size_t(tp) >= triCap) {
                atomicSub(d_triCount, 1u);
                atomicOr(triError, unsigned(kMcErrTriOverflow));
                continue;
            }
            tris[tp] = TriTicket{anchor, static_cast<uint8_t>(k / 3),
                                 static_cast<uint8_t>(wound), 0u, 0u,
                                 {v0.ekey, v1.ekey, v2.ekey}};
        }
    }
}

}  // namespace

// ============================================================
// host API（同步语义）
// ============================================================

const char* mcErrorText(uint32_t bits) {
    if (bits & kMcErrBlendNonIdempotent) return "edge-blend-non-idempotent";
    if (bits & kMcErrEkeyMiss) return "ekey-binary-search-miss";
    if (bits & kMcErrProbeOverflow) return "table-probe-overflow(mirror)";
    if (bits & kMcErrEdgeOverflow) return "edge-ticket-overflow";
    if (bits & kMcErrTriOverflow) return "tri-ticket-overflow";
    if (bits & kMcErrOverflow) return "active-overflow";
    if (bits & kMcErrAlloc) return "alloc";
    if (bits & kMcErrCuda) return "cuda";
    return bits == kMcErrNone ? "none" : "unknown";
}

bool activeListCreate(ActiveList& al, size_t cap) {
    al = ActiveList{};
    do {
        if (cap < 1) {
            CALIB_LOG_ERROR("activeListCreate: cap={} < 1", cap);
            break;
        }
        if (!cudaOk(::cudaMalloc(reinterpret_cast<void**>(&al.d_keys),
                                 cap * sizeof(uint64_t)),
                    "active keys alloc"))
            break;
        if (!cudaOk(::cudaMalloc(reinterpret_cast<void**>(&al.d_count),
                                 sizeof(unsigned)),
                    "active count alloc"))
            break;
        if (!cudaOk(::cudaMalloc(reinterpret_cast<void**>(&al.d_error),
                                 sizeof(uint32_t)),
                    "active error alloc"))
            break;
        // memset 三连||折叠（失败短路即破 do-while 清理）——照 ticketStoreCreate
        // 先例（Task 16 质量审查 M-1 补注）
        if (!cudaOk(::cudaMemset(al.d_keys, 0, cap * sizeof(uint64_t)),
                    "active keys zero") ||
            !cudaOk(::cudaMemset(al.d_count, 0, sizeof(unsigned)),
                    "active count zero") ||
            !cudaOk(::cudaMemset(al.d_error, 0, sizeof(uint32_t)),
                    "active error zero"))
            break;
        al.cap = cap;
        return true;
    } while (false);
    // 失败＝粘性硬错（部分分配清光，空列表＋错误位——不 throw）
    activeListDestroy(al);
    al.error |= kMcErrAlloc;
    return false;
}

void activeListDestroy(ActiveList& al) {
    if (al.d_keys) cudaFree(al.d_keys);
    if (al.d_count) cudaFree(al.d_count);
    if (al.d_error) cudaFree(al.d_error);
    al = ActiveList{};
}

void activeListClear(ActiveList& al) {
    // memset 失败＝状态不明——置粘性硬错（Destroy 前拒载），不得在失败时
    // 盲目复位 host 错误位（ticketStoreClear M-2 同款纪律）
    const bool okC =
        !al.d_count ||
        cudaOk(::cudaMemset(al.d_count, 0, sizeof(unsigned)), "clear count");
    const bool okE =
        !al.d_error ||
        cudaOk(::cudaMemset(al.d_error, 0, sizeof(uint32_t)), "clear error");
    if (okC && okE)
        al.error = 0;   // 新起始（保容量保指针）
    else
        al.error |= kMcErrCuda;
}

size_t activeListCount(const ActiveList& al) {
    if (al.error || !al.d_count) return SIZE_MAX;
    unsigned c = 0;
    if (!cudaOk(::cudaMemcpy(&c, al.d_count, sizeof(unsigned),
                             cudaMemcpyDeviceToHost),
                "active count D2H"))
        return SIZE_MAX;
    return c;
}

bool activeListDownload(const ActiveList& al, size_t count,
                        std::vector<uint64_t>& out) {
    if (al.error || count > al.cap) return false;
    out.resize(count);
    if (count == 0) return true;
    return cudaOk(::cudaMemcpy(out.data(), al.d_keys, count * sizeof(uint64_t),
                               cudaMemcpyDeviceToHost),
                  "active keys D2H");
}

bool mcGather(Table& t, ActiveList& al, cudaStream_t stream) {
    // 双 sticky 门：列表位（管线门）＋表位（探测超限等表侧硬错——poll 后查）
    if (al.error) {
        CALIB_LOG_ERROR("mcGather: sticky error {} ({:#x}) -- refused",
                        mcErrorText(al.error), al.error);
        return false;
    }
    tablePollState(t);
    if (t.error) {
        CALIB_LOG_ERROR("mcGather: table sticky error {} ({:#x}) -- refused",
                        errorText(t.error), t.error);
        return false;
    }
    if (!al.d_keys || !al.d_count || !al.d_error) {
        // 未建列表——粘性（applyVotes 空表判定 M1 修先例：死列表一次报错
        // 后入口拒载）
        CALIB_LOG_ERROR("mcGather: active list not ready (keys={})",
                        static_cast<const void*>(al.d_keys));
        al.error |= kMcErrCuda;
        return false;
    }
    if (!t.keys || !t.d_error) {
        // 未建表——表侧粘性（applyVotes 空表判定 M1 修先例：死表一次报错
        // 后入口拒载；本分支置表位而非列表位——健康列表不被死表毒化）
        CALIB_LOG_ERROR("mcGather: table not ready (keys={})",
                        static_cast<const void*>(t.keys));
        t.error |= kErrCuda;
        return false;
    }
    // 计数复位（同流有序——user-stream 安全；错误旗标不复位＝sticky，
    // 新起始走 activeListClear）
    if (!cudaOk(::cudaMemsetAsync(al.d_count, 0, sizeof(unsigned), stream),
                "mcGather count reset")) {
        al.error |= kMcErrCuda;
        return false;
    }
    mcGatherKernel<<<gridOf(t.capacity), kBlock, 0, stream>>>(
        t.keys, t.capacity, al.d_keys, al.cap, al.d_count, al.d_error,
        t.d_error);
    if (!cudaOk(cudaGetLastError(), "mcGatherKernel launch")) {
        al.error |= kMcErrCuda;
        return false;
    }
    if (!cudaOk(::cudaStreamSynchronize(stream), "mcGather sync")) {
        al.error |= kMcErrCuda;
        return false;
    }
    // poll：表位（探测超限——vfgProbeFind 自动置）＋列表位（容量哨兵）。
    // 表位镜像 kMcErrProbeOverflow（诊断保真——applyVotes 遗留 M2 同款：
    // 管线门可分辨探测超限与 CUDA API 失败）。
    tablePollState(t);
    if (t.error) {
        CALIB_LOG_ERROR("mcGather: table device error {} ({:#x})",
                        errorText(t.error), t.error);
        al.error |= (t.error & kErrProbeOverflow) ? kMcErrProbeOverflow
                                                  : kMcErrCuda;
        return false;
    }
    unsigned e = 0;
    if (!cudaOk(::cudaMemcpy(&e, al.d_error, sizeof(uint32_t),
                             cudaMemcpyDeviceToHost),
                "mcGather error D2H")) {
        al.error |= kMcErrCuda;
        return false;
    }
    if (e != 0) {
        CALIB_LOG_ERROR("mcGatherKernel: device sticky error {} ({:#x})",
                        mcErrorText(e), e);
        al.error |= e;
        return false;
    }
    return true;
}

// ============================================================
// 【M3 Task 17】票据仓（host API——EdgeStore/TriStore 共用模板实现）
// ============================================================

namespace {

/// 双仓共用生命周期机具（EdgeStore/TriStore 字段同构——Ticket 型别经
/// Store::Ticket 别名导出；纪律逐条照 ActiveList/TicketStore 先例）
template <typename Store>
bool mcStoreCreateImpl(Store& s, size_t cap) {
    s = Store{};
    do {
        if (cap < 1) {
            CALIB_LOG_ERROR("mc ticket store create: cap={} < 1", cap);
            break;
        }
        if (!cudaOk(::cudaMalloc(reinterpret_cast<void**>(&s.d),
                                 cap * sizeof(*s.d)),
                    "mc store tickets alloc"))
            break;
        if (!cudaOk(::cudaMalloc(reinterpret_cast<void**>(&s.d_count),
                                 sizeof(unsigned)),
                    "mc store count alloc"))
            break;
        if (!cudaOk(::cudaMalloc(reinterpret_cast<void**>(&s.d_error),
                                 sizeof(uint32_t)),
                    "mc store error alloc"))
            break;
        // memset 三连||折叠——照 ticketStoreCreate 先例（activeListCreate 同）
        if (!cudaOk(::cudaMemset(s.d, 0, cap * sizeof(*s.d)),
                    "mc store tickets zero") ||
            !cudaOk(::cudaMemset(s.d_count, 0, sizeof(unsigned)),
                    "mc store count zero") ||
            !cudaOk(::cudaMemset(s.d_error, 0, sizeof(uint32_t)),
                    "mc store error zero"))
            break;
        s.cap = cap;
        return true;
    } while (false);
    // 失败＝粘性硬错（部分分配清光，空仓＋错误位——不 throw）
    mcStoreDestroyImpl(s);
    s.error |= kMcErrAlloc;
    return false;
}

template <typename Store>
void mcStoreDestroyImpl(Store& s) {
    if (s.d) cudaFree(s.d);
    if (s.d_count) cudaFree(s.d_count);
    if (s.d_error) cudaFree(s.d_error);
    s = Store{};
}

template <typename Store>
void mcStoreClearImpl(Store& s) {
    // memset 失败＝状态不明——置粘性硬错（Destroy 前拒载），不得在失败时
    // 盲目复位 host 错误位（activeListClear/ticketStoreClear 同款纪律）
    const bool okC =
        !s.d_count ||
        cudaOk(::cudaMemset(s.d_count, 0, sizeof(unsigned)),
               "mc store clear count");
    const bool okE =
        !s.d_error ||
        cudaOk(::cudaMemset(s.d_error, 0, sizeof(uint32_t)),
               "mc store clear error");
    if (okC && okE)
        s.error = 0;   // 新起始（保容量保指针）
    else
        s.error |= kMcErrCuda;
}

template <typename Store>
size_t mcStoreCountImpl(const Store& s) {
    if (s.error || !s.d_count) return SIZE_MAX;
    unsigned c = 0;
    if (!cudaOk(::cudaMemcpy(&c, s.d_count, sizeof(unsigned),
                             cudaMemcpyDeviceToHost),
                "mc store count D2H"))
        return SIZE_MAX;
    return c;
}

template <typename Store>
bool mcStoreDownloadImpl(const Store& s, size_t count,
                         std::vector<typename Store::Ticket>& out) {
    if (s.error || count > s.cap) return false;
    out.resize(count);
    if (count == 0) return true;
    return cudaOk(::cudaMemcpy(out.data(), s.d,
                               count * sizeof(typename Store::Ticket),
                               cudaMemcpyDeviceToHost),
                  "mc store tickets D2H");
}

/// host 票据注入（【Task 18】测试/确定性重放入口——ticketStoreUpload 先例）：
/// H2D＋计数置 n。n>cap＝kMcErrOverflow 粘性硬错（mc 仓扩容走 Destroy+Create
/// 重建——vfg_mc.h EdgeStore 头注；绝不静默截断）。
template <typename Store>
bool mcStoreUploadImpl(Store& s, const typename Store::Ticket* h, size_t n) {
    if (s.error) {
        CALIB_LOG_ERROR("mc store upload: sticky error {} ({:#x}) -- refused",
                        mcErrorText(s.error), s.error);
        return false;
    }
    if (!s.d || !s.d_count || !s.d_error) {
        CALIB_LOG_ERROR("mc store upload: not ready (d={})",
                        static_cast<const void*>(s.d));
        s.error |= kMcErrCuda;
        return false;
    }
    if (n > s.cap) {
        CALIB_LOG_ERROR("mc store upload: n={} > cap={} (hard error)", n,
                        s.cap);
        s.error |= kMcErrOverflow;
        return false;
    }
    if (n == 0) {
        if (!cudaOk(::cudaMemset(s.d_count, 0, sizeof(unsigned)),
                    "mc store upload clear count"))
            s.error |= kMcErrCuda;
        return (s.error & kMcErrCuda) == 0;
    }
    unsigned un = unsigned(n);
    if (!cudaOk(::cudaMemcpy(s.d, h, n * sizeof(typename Store::Ticket),
                             cudaMemcpyHostToDevice),
                "mc store upload H2D") ||
        !cudaOk(::cudaMemcpy(s.d_count, &un, sizeof(unsigned),
                             cudaMemcpyHostToDevice),
                "mc store upload count H2D")) {
        s.error |= kMcErrCuda;
        return false;
    }
    return true;
}

}  // namespace

bool edgeStoreCreate(EdgeStore& s, size_t cap) {
    return mcStoreCreateImpl(s, cap);
}
void edgeStoreDestroy(EdgeStore& s) { mcStoreDestroyImpl(s); }
void edgeStoreClear(EdgeStore& s) { mcStoreClearImpl(s); }
size_t edgeStoreCount(const EdgeStore& s) { return mcStoreCountImpl(s); }
bool edgeStoreDownload(const EdgeStore& s, size_t count,
                       std::vector<EdgeTicket>& out) {
    return mcStoreDownloadImpl(s, count, out);
}

bool triStoreCreate(TriStore& s, size_t cap) {
    return mcStoreCreateImpl(s, cap);
}
void triStoreDestroy(TriStore& s) { mcStoreDestroyImpl(s); }
void triStoreClear(TriStore& s) { mcStoreClearImpl(s); }
size_t triStoreCount(const TriStore& s) { return mcStoreCountImpl(s); }
bool triStoreDownload(const TriStore& s, size_t count,
                      std::vector<TriTicket>& out) {
    return mcStoreDownloadImpl(s, count, out);
}

// 【Task 18】host 票据注入（测试/确定性重放——ticketStoreUpload 先例）
bool edgeStoreUpload(EdgeStore& s, const EdgeTicket* h, size_t n) {
    return mcStoreUploadImpl(s, h, n);
}
bool triStoreUpload(TriStore& s, const TriTicket* h, size_t n) {
    return mcStoreUploadImpl(s, h, n);
}

// ============================================================
// 【M3 Task 17】M2 发射 host API（同步语义——发射 stream＋返回前同步）
// ============================================================

bool mcEmit(Table& t, ActiveList& al, EdgeStore& es, TriStore& tst,
            cudaStream_t stream) {
    // 入口 sticky 门——死组件置自身位拒载，健康方不毒化（mcGather 先例）：
    // 两仓 → 列表 → 表（poll 后查）
    if (es.error) {
        CALIB_LOG_ERROR("mcEmit: edge store sticky error {} ({:#x}) -- refused",
                        mcErrorText(es.error), es.error);
        return false;
    }
    if (tst.error) {
        CALIB_LOG_ERROR("mcEmit: tri store sticky error {} ({:#x}) -- refused",
                        mcErrorText(tst.error), tst.error);
        return false;
    }
    if (al.error) {
        CALIB_LOG_ERROR("mcEmit: active list sticky error {} ({:#x}) -- refused",
                        mcErrorText(al.error), al.error);
        return false;
    }
    tablePollState(t);
    if (t.error) {
        CALIB_LOG_ERROR("mcEmit: table sticky error {} ({:#x}) -- refused",
                        errorText(t.error), t.error);
        return false;
    }
    // not-ready 检查（空指针→各自位；表位＝kErrCuda——mcGather 同款）
    if (!es.d || !es.d_count || !es.d_error) {
        CALIB_LOG_ERROR("mcEmit: edge store not ready (d={})",
                        static_cast<const void*>(es.d));
        es.error |= kMcErrCuda;
        return false;
    }
    if (!tst.d || !tst.d_count || !tst.d_error) {
        CALIB_LOG_ERROR("mcEmit: tri store not ready (d={})",
                        static_cast<const void*>(tst.d));
        tst.error |= kMcErrCuda;
        return false;
    }
    if (!al.d_keys || !al.d_count) {
        CALIB_LOG_ERROR("mcEmit: active list not ready (keys={})",
                        static_cast<const void*>(al.d_keys));
        al.error |= kMcErrCuda;
        return false;
    }
    if (!t.keys || !t.tsdf || !t.d_error) {
        CALIB_LOG_ERROR("mcEmit: table not ready (keys={})",
                        static_cast<const void*>(t.keys));
        t.error |= kErrCuda;
        return false;
    }
    // 计数复位（同流有序——user-stream 安全；错误旗标不复位＝sticky，
    // 新起始走 edge/triStoreClear）
    if (!cudaOk(::cudaMemsetAsync(es.d_count, 0, sizeof(unsigned), stream),
                "mcEmit edge count reset") ||
        !cudaOk(::cudaMemsetAsync(tst.d_count, 0, sizeof(unsigned), stream),
                "mcEmit tri count reset")) {
        es.error |= kMcErrCuda;
        tst.error |= kMcErrCuda;
        return false;
    }
    // MC 表首调灌入（__constant__ 镜像——失败＝粘性硬错，两仓同置）
    if (!mcTablesUpload()) {
        CALIB_LOG_ERROR("mcEmit: mc tables upload failed: {}",
                        cudaGetErrorString(cudaGetLastError()));
        es.error |= kMcErrCuda;
        tst.error |= kMcErrCuda;
        return false;
    }
    mcEmitKernel<<<gridOf(al.cap), kBlock, 0, stream>>>(
        al.d_keys, al.d_count, t.keys, t.tsdf, t.capacity, t.d_error, es.d,
        es.cap, es.d_count, es.d_error, tst.d, tst.cap, tst.d_count,
        tst.d_error);
    if (!cudaOk(cudaGetLastError(), "mcEmitKernel launch")) {
        es.error |= kMcErrCuda;
        tst.error |= kMcErrCuda;
        return false;
    }
    if (!cudaOk(::cudaStreamSynchronize(stream), "mcEmit sync")) {
        es.error |= kMcErrCuda;
        tst.error |= kMcErrCuda;
        return false;
    }
    // poll：表位（8 角重查探测超限——vfgProbeFind 自动置）→ 两仓镜像
    // （发射整体失败，两输出俱不可用；kMcErrProbeOverflow 镜像＝诊断保真）
    tablePollState(t);
    if (t.error) {
        CALIB_LOG_ERROR("mcEmit: table device error {} ({:#x})",
                        errorText(t.error), t.error);
        const uint32_t mirror =
            (t.error & kErrProbeOverflow) ? kMcErrProbeOverflow : kMcErrCuda;
        es.error |= mirror;
        tst.error |= mirror;
        return false;
    }
    // D2H 两仓哨兵——各自镜像（一仓溢出不毒化另一仓：诊断保真）
    unsigned eE = 0, eT = 0;
    if (!cudaOk(::cudaMemcpy(&eE, es.d_error, sizeof(uint32_t),
                             cudaMemcpyDeviceToHost),
                "mcEmit edge error D2H") ||
        !cudaOk(::cudaMemcpy(&eT, tst.d_error, sizeof(uint32_t),
                             cudaMemcpyDeviceToHost),
                "mcEmit tri error D2H")) {
        es.error |= kMcErrCuda;
        tst.error |= kMcErrCuda;
        return false;
    }
    // 双仓哨兵镜像先行（I-1 修：两仓位各自独立置位后再生效返回——棱仓硬错
    // 不得短路三角仓 host 镜像，vfg_mc.h「各仓位独立保真」合同）
    es.error |= eE;
    tst.error |= eT;
    if (eE != 0) {
        CALIB_LOG_ERROR("mcEmitKernel: edge store device sticky {} ({:#x})",
                        mcErrorText(eE), eE);
        return false;
    }
    if (eT != 0) {
        CALIB_LOG_ERROR("mcEmitKernel: tri store device sticky {} ({:#x})",
                        mcErrorText(eT), eT);
        return false;
    }
    return true;
}

}  // namespace vfg
