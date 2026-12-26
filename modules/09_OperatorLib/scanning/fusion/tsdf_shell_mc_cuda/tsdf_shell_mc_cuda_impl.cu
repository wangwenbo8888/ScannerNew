#include "tsdf_shell_mc_cuda_pimpl.h"
#include "../tsdf_hash_common.cuh"
#include "common/calib_logging.h"
#include "tsdf_mc_tables.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace calib {
namespace {

using namespace tsdfhash;
namespace mc = tsdfshell;

constexpr int   kBlockSize = 256;
constexpr int   kStopPct   = 95;

/// 表满阈值（槽数）：核的停建上限与宿主的 tableFull 判定共用（同一算式，逐槽对齐）
__host__ __device__ __forceinline__ size_t tableFullThreshold(size_t cap) {
    return cap * static_cast<size_t>(kStopPct) / 100u;
}

__device__ __constant__ unsigned int dMcEdgeTable[256];
__device__ __constant__ int dMcTriTable[256][16];

// 立方体角编号位序（与查表配套——ZG 位序，见 tsdf_mc_tables.h 尾注；那里是 key 空间步长 2，这里取相邻格点步长 1）
constexpr int kCornerOff[8][3] = {
    {0, 0, 0}, {0, 1, 0}, {0, 1, 1}, {0, 0, 1}, {1, 0, 0}, {1, 1, 0}, {1, 1, 1}, {1, 0, 1}};

// ---------------- 带截断带积分 ----------------
/// 单个格点的读改写（键的锁位自旋）。已有格点：同面门 dot<0 拒绝；跨帧加权 w += (wVal−w)·α，
/// α＝1/(weight+1)（每次写入权重 1、不封顶——沙盒 tsdf_shell_fuse 的运行加权平均）；
/// 命中帧数在同面门之内计、同帧多点只计 1（数据 TSDF 把计数放在门外是已知偏差，本算子不沿用）。
/// 新格点：占用达上限则放弃；否则 CAS 抢空槽初始化。
__device__ void updateSlotBand(TsdfShellParamsDev& p, unsigned long long key, float wVal,
                               float nx, float ny, float nz) {
    size_t pos = static_cast<size_t>(hashKey(key)) & (p.capacity - 1);
    for (int probe = 0; probe < kMaxProbe; ++probe) {
        const unsigned long long cur = readKey(p.keys, pos);
        if (cur != 0ull && (cur & kDead) == 0 && (cur & kKeyMask) == key) {
            const unsigned long long unlocked = cur & ~kLock;
            if (atomicCAS(&p.keys[pos], unlocked, unlocked | kLock) != unlocked) continue;   // 争用：重读本槽
            float sx, sy, sz; unpackNrm(p.nrm[pos], sx, sy, sz);
            if (sx * nx + sy * ny + sz * nz >= 0.f) {          // 同面门：防薄壁反面污染
                const float wSum = p.wt[pos] + 1.f;
                const float alpha = 1.f / wSum;
                p.w[pos] += (wVal - p.w[pos]) * alpha;
                p.nrm[pos] = packNrm(sx + (nx - sx) * alpha, sy + (ny - sy) * alpha, sz + (nz - sz) * alpha);
                p.wt[pos] = wSum;
                if (p.frame[pos] != p.frameId) {
                    p.frame[pos] = p.frameId;
                    if (p.hits[pos] < 65535) ++p.hits[pos];
                }
            }
            __threadfence();
            atomicAnd(&p.keys[pos], ~kLock);
            return;
        }
        if (cur == 0ull) {
            // 表满保护按「累计在用＋本帧新建」判（数据 TSDF 只比本帧新建数、实际不生效——本算子做对）
            if (p.inUseBase + atomicAdd(p.newSlots, 1) >= p.maxSlots) { atomicSub(p.newSlots, 1); return; }
            if (atomicCAS(&p.keys[pos], 0ull, key | kLock) == 0ull) {
                p.w[pos] = wVal; p.wt[pos] = 1.f; p.nrm[pos] = packNrm(nx, ny, nz);
                p.hits[pos] = 1; p.frame[pos] = p.frameId;
                __threadfence();
                atomicAnd(&p.keys[pos], ~kLock);
                return;
            }
            atomicSub(p.newSlots, 1);                          // 被抢先：让回名额，重读本槽
            --probe;
            continue;
        }
        pos = (pos + 1) & (p.capacity - 1);
    }
}

/// 带截断带积分核：每点一线程。沿视线在半径 √(τ²+格²) 的球窗内、横向 ≤ lateral 的所有格点上写
/// w＝dot(点−格点, 朝相机) 夹到 ±τ（相机侧为负）。球窗比 τ 多留一格（沙盒「偏差 D-T2」：保 MC 角覆盖）；
/// 横向窗只刷视线两旁一条（沙盒／ZG：1.5 格）。
__global__ void integrateBandKernel(TsdfShellParamsDev p) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.n) return;
    const double px = p.xyz[3 * i], py = p.xyz[3 * i + 1], pz = p.xyz[3 * i + 2];
    if (!(isfinite(px) && isfinite(py) && isfinite(pz))) return;   // 设备码用 CUDA 的 isfinite
    const double wx = p.R[0] * px + p.R[1] * py + p.R[2] * pz + p.t[0];
    const double wy = p.R[3] * px + p.R[4] * py + p.R[5] * pz + p.t[1];
    const double wz = p.R[6] * px + p.R[7] * py + p.R[8] * pz + p.t[2];
    const double nx = p.t[0] - wx, ny = p.t[1] - wy, nz = p.t[2] - wz;     // 指向相机
    const double nl = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (nl < 1e-12) return;
    const float fnx = static_cast<float>(nx / nl), fny = static_cast<float>(ny / nl), fnz = static_cast<float>(nz / nl);
    const double gx = wx * p.invGrid, gy = wy * p.invGrid, gz = wz * p.invGrid;
    const int cx = static_cast<int>(std::floor(gx)), cy = static_cast<int>(std::floor(gy)), cz = static_cast<int>(std::floor(gz));
    const int r = static_cast<int>(std::ceil(p.trunc * p.invGrid)) + 1;
    const double win2 = static_cast<double>(p.trunc) * p.trunc + static_cast<double>(p.grid) * p.grid;
    const double lat2Max = static_cast<double>(p.lateral) * p.lateral;
    for (int dz = -r; dz <= r; ++dz) {
        const double oz = (cz + dz) * static_cast<double>(p.grid) - wz;
        for (int dy = -r; dy <= r; ++dy) {
            const double oy = (cy + dy) * static_cast<double>(p.grid) - wy;
            for (int dx = -r; dx <= r; ++dx) {
                const double ox = (cx + dx) * static_cast<double>(p.grid) - wx;
                const double d2 = ox * ox + oy * oy + oz * oz;
                if (d2 > win2) continue;                                   // 球窗
                const double along = ox * fnx + oy * fny + oz * fnz;       // (格点−点)·u
                if (d2 - along * along > lat2Max) continue;                // 只刷视线两旁一条
                float wVal = static_cast<float>(-along);                   // w＝dot(点−格点, u)：相机侧为负
                if (wVal > p.trunc) wVal = p.trunc; else if (wVal < -p.trunc) wVal = -p.trunc;
                updateSlotBand(p, packKey(cx + dx, cy + dy, cz + dz), wVal, fnx, fny, fnz);
            }
        }
    }
}

// ---------------- 经典 Marching Cubes ----------------
/// 查格点 (x,y,z)：存在、非墓碑、且过导出门 → 取 w 与紧凑法向。读者不取锁（收工是静止的，没有并发写）
__device__ __forceinline__ bool lookupWN(const TsdfShellParamsDev& p, int x, int y, int z,
                                         float& w, unsigned int& nrm) {
    const unsigned long long key = packKey(x, y, z);
    size_t pos = static_cast<size_t>(hashKey(key)) & (p.capacity - 1);
    for (int probe = 0; probe < kMaxProbe; ++probe) {
        const unsigned long long cur = readKey(p.keys, pos);
        if (cur == 0ull) return false;
        if ((cur & kKeyMask) == key && !(cur & kDead)) {
            if (p.wt[pos] < p.minWeight || p.hits[pos] < p.minHits) return false;   // 不过门视同缺席
            w = p.w[pos];
            nrm = p.nrm[pos];
            return true;
        }
        pos = (pos + 1) & (p.capacity - 1);
    }
    return false;
}

__device__ __forceinline__ unsigned long long mixEdgeKey(unsigned long long a, unsigned long long b) {
    return (a < b) ? (a * 0x9E3779B97F4A7C15ull ^ b) : (b * 0x9E3779B97F4A7C15ull ^ a);
}

/// 棱上顶点登记：同一棱键只占一个槽（相邻立方体共享 → 无裂缝）。槽号即顶点的临时编号；
/// 返回槽号，哈希探测用尽返回 0xFFFFFFFF。不等待别的线程——位置由抢到槽的线程写，读方各自按同一公式现算。
__device__ __forceinline__ unsigned int registerVertex(McBufDev& m, unsigned long long ek,
                                                       float X, float Y, float Z) {
    size_t pos = static_cast<size_t>(hashKey(ek)) & (m.vCap - 1);
    for (int probe = 0; probe < kMaxProbe; ++probe) {
        const unsigned long long cur = readKey(m.vkeys, pos);
        if (cur == ek) return static_cast<unsigned int>(pos);
        if (cur == 0ull) {
            const unsigned long long prev = atomicCAS(&m.vkeys[pos], 0ull, ek);
            if (prev == 0ull) {
                m.verts[3 * pos] = X; m.verts[3 * pos + 1] = Y; m.verts[3 * pos + 2] = Z;
                atomicAdd(&m.cnt[0], 1);
                return static_cast<unsigned int>(pos);
            }
            if (prev == ek) return static_cast<unsigned int>(pos);
            continue;                                       // 被别的键抢先：重读本槽
        }
        pos = (pos + 1) & (m.vCap - 1);
    }
    return 0xFFFFFFFFu;
}

/// 棱上零交叉线性插值并登记顶点；顶点位置经 q 带回（调用方自用，不从缓冲读）
__device__ __forceinline__ unsigned int vertexOnEdge(const TsdfShellParamsDev& p, McBufDev& m,
                                                     const int cs[8][3], const float cw[8], int e, float3& q) {
    const int c0 = m.edgeCorners[e][0], c1 = m.edgeCorners[e][1];
    const float a = cw[c0], b = cw[c1];
    float t = 0.5f;
    if (fabsf(b - a) > 1e-12f) t = (0.f - a) / (b - a);
    t = fminf(fmaxf(t, 0.f), 1.f);
    q.x = (cs[c0][0] + t * static_cast<float>(cs[c1][0] - cs[c0][0])) * p.grid;
    q.y = (cs[c0][1] + t * static_cast<float>(cs[c1][1] - cs[c0][1])) * p.grid;
    q.z = (cs[c0][2] + t * static_cast<float>(cs[c1][2] - cs[c0][2])) * p.grid;
    const unsigned long long k0 = packKey(cs[c0][0], cs[c0][1], cs[c0][2]);
    const unsigned long long k1 = packKey(cs[c1][0], cs[c1][1], cs[c1][2]);
    return registerVertex(m, mixEdgeKey(k0, k1), q.x, q.y, q.z);
}

/// 经典 MC 核：每槽一线程。锚自身过门 → 查八角（全有才切；角间观察方向门）→ 查表出三角。
/// 不限每立方体三角数；绕向＝面法向朝相机侧（w<0 一侧），与视线法线口径一致。
__global__ void mcKernel(TsdfShellParamsDev p, McBufDev m) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.capacity) return;
    const unsigned long long cur = readKey(p.keys, i);
    if (cur == 0ull || (cur & kDead)) return;
    if (p.wt[i] < p.minWeight || p.hits[i] < p.minHits) return;
    int x, y, z; unpackKey(cur & kKeyMask, x, y, z);
    float fa, fb, fc; unpackNrm(p.nrm[i], fa, fb, fc);
    const float fl = sqrtf(fa * fa + fb * fb + fc * fc);
    if (fl > 1e-12f) { fa /= fl; fb /= fl; fc /= fl; } else { fa = fb = fc = 0.f; }
    int cs[8][3];
    float cw[8];
    bool inside[8];
    double io[3] = {0.0, 0.0, 0.0}, oo[3] = {0.0, 0.0, 0.0};
    int ni = 0, no = 0;
    for (int c = 0; c < 8; ++c) {
        cs[c][0] = x + m.cornerOff[c][0];
        cs[c][1] = y + m.cornerOff[c][1];
        cs[c][2] = z + m.cornerOff[c][2];
        unsigned int nn = 0;
        if (!lookupWN(p, cs[c][0], cs[c][1], cs[c][2], cw[c], nn)) return;     // 八角全有才切
        if (c != 0 && fl > 1e-12f) {                                           // 角间观察方向门
            float na, nb, nc; unpackNrm(nn, na, nb, nc);
            const float nl = sqrtf(na * na + nb * nb + nc * nc);
            if (nl > 1e-12f && !((na * fa + nb * fb + nc * fc) / nl > p.cornerGate)) return;
        }
        inside[c] = cw[c] < 0.f;                                               // 相机侧＝内侧
        double* acc = inside[c] ? io : oo;
        if (inside[c]) ++ni; else ++no;
        acc[0] += cs[c][0]; acc[1] += cs[c][1]; acc[2] += cs[c][2];
    }
    unsigned int ci = 0;
    for (int c = 0; c < 8; ++c) if (inside[c]) ci |= (1u << c);
    if (dMcEdgeTable[ci] == 0u || dMcEdgeTable[ci] == 0xFFu || dMcTriTable[ci][0] == 0xFF) return;
    const double dir[3] = {oo[0] / no - io[0] / ni, oo[1] / no - io[1] / ni, oo[2] / no - io[2] / ni};
    for (int k = 0; k + 2 < 16 && dMcTriTable[ci][k] != 0xFF; k += 3) {
        float3 q0 = make_float3(0.f, 0.f, 0.f), q1 = q0, q2 = q0;
        const unsigned int v0 = vertexOnEdge(p, m, cs, cw, dMcTriTable[ci][k], q0);
        const unsigned int v1 = vertexOnEdge(p, m, cs, cw, dMcTriTable[ci][k + 1], q1);
        const unsigned int v2 = vertexOnEdge(p, m, cs, cw, dMcTriTable[ci][k + 2], q2);
        if (v0 == 0xFFFFFFFFu || v1 == 0xFFFFFFFFu || v2 == 0xFFFFFFFFu) continue;
        if (v0 == v1 || v1 == v2 || v0 == v2) continue;                        // 撞顶点＝退化
        const float l01 = fabsf(q1.x - q0.x) + fabsf(q1.y - q0.y) + fabsf(q1.z - q0.z);
        const float l02 = fabsf(q2.x - q0.x) + fabsf(q2.y - q0.y) + fabsf(q2.z - q0.z);
        const float l12 = fabsf(q2.x - q1.x) + fabsf(q2.y - q1.y) + fabsf(q2.z - q1.z);
        if (l01 < 1e-9f || l02 < 1e-9f || l12 < 1e-9f) continue;              // 完全退化（数值重合）
        const float e1x = q1.x - q0.x, e1y = q1.y - q0.y, e1z = q1.z - q0.z;
        const float e2x = q2.x - q0.x, e2y = q2.y - q0.y, e2z = q2.z - q0.z;
        const float fnx = e1y * e2z - e1z * e2y, fny = e1z * e2x - e1x * e2z, fnz = e1x * e2y - e1y * e2x;
        // 面法向朝相机侧＝与 dir（w<0 侧 → w>0 侧）相反：同向则交换后两个顶点
        const unsigned int va = v0;
        unsigned int vb = v1, vc = v2;
        if (static_cast<double>(fnx) * dir[0] + static_cast<double>(fny) * dir[1]
            + static_cast<double>(fnz) * dir[2] > 0.0) { vc = v1; vb = v2; }
        const int idx = atomicAdd(&m.cnt[1], 1);
        if (idx < static_cast<int>(m.maxTriangles)) {
            m.tris[3 * idx] = va; m.tris[3 * idx + 1] = vb; m.tris[3 * idx + 2] = vc;
        } else {
            atomicExch(&m.cnt[3], 1);
        }
    }
}

/// 面片法向累加到顶点（绕向已定，故法向朝相机）。位置从稀疏缓冲读——mcKernel 已结束，全部写完。
/// 注意：核参数一律按值传（McBufDev 约 200 B）——NVCC 对引用型核参数处理有坑：引用被当成指针传进来、
/// 指的不是设备地址，一解引用即非法读（261226 Compute Sanitizer 实测 faceNormalKernel 首条指令即错）
__global__ void faceNormalKernel(McBufDev m) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m.maxTriangles || i >= static_cast<size_t>(m.cnt[1])) return;
    const unsigned int a = m.tris[3 * i], b = m.tris[3 * i + 1], c = m.tris[3 * i + 2];
    const float e1x = m.verts[3 * b] - m.verts[3 * a], e1y = m.verts[3 * b + 1] - m.verts[3 * a + 1],
                e1z = m.verts[3 * b + 2] - m.verts[3 * a + 2];
    const float e2x = m.verts[3 * c] - m.verts[3 * a], e2y = m.verts[3 * c + 1] - m.verts[3 * a + 1],
                e2z = m.verts[3 * c + 2] - m.verts[3 * a + 2];
    const float nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
    const unsigned int vs[3] = {a, b, c};
    for (int k = 0; k < 3; ++k) {
        atomicAdd(&m.vnrm[3 * vs[k]], nx);
        atomicAdd(&m.vnrm[3 * vs[k] + 1], ny);
        atomicAdd(&m.vnrm[3 * vs[k] + 2], nz);
    }
}

__global__ void normalizeNormalKernel(McBufDev m) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m.vCap) return;
    if (readKey(m.vkeys, i) == 0ull) return;
    const float l = sqrtf(m.vnrm[3 * i] * m.vnrm[3 * i] + m.vnrm[3 * i + 1] * m.vnrm[3 * i + 1]
                        + m.vnrm[3 * i + 2] * m.vnrm[3 * i + 2]);
    if (l > 1e-20f) {
        m.vnrm[3 * i] /= l; m.vnrm[3 * i + 1] /= l; m.vnrm[3 * i + 2] /= l;
    }
}

/// 压缩：稀疏槽号 → 连续顶点号；超出 maxVertices 的顶点标 0xFFFFFFFF（其三角随之丢弃）
///（核参数按值传，见 faceNormalKernel 注）
__global__ void compactKernel(McBufDev m) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m.vCap) return;
    if (readKey(m.vkeys, i) == 0ull) return;
    const int n = atomicAdd(&m.cnt[2], 1);
    if (n < static_cast<int>(m.maxVertices)) {
        m.vidx[i] = static_cast<unsigned int>(n);
        m.vout[3 * n] = m.verts[3 * i]; m.vout[3 * n + 1] = m.verts[3 * i + 1]; m.vout[3 * n + 2] = m.verts[3 * i + 2];
        m.nout[3 * n] = m.vnrm[3 * i]; m.nout[3 * n + 1] = m.vnrm[3 * i + 1]; m.nout[3 * n + 2] = m.vnrm[3 * i + 2];
    } else {
        m.vidx[i] = 0xFFFFFFFFu;
        atomicExch(&m.cnt[3], 1);
    }
}

/// 三角改写成压缩后的顶点号，去掉带溢出顶点的三角，紧凑写入 trisOut（核参数按值传，见 faceNormalKernel 注）
__global__ void remapKernel(McBufDev m) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m.maxTriangles || i >= static_cast<size_t>(m.cnt[1])) return;
    const unsigned int a = m.vidx[m.tris[3 * i]], b = m.vidx[m.tris[3 * i + 1]], c = m.vidx[m.tris[3 * i + 2]];
    if (a == 0xFFFFFFFFu || b == 0xFFFFFFFFu || c == 0xFFFFFFFFu) return;
    const int k = atomicAdd(&m.cnt[4], 1);
    if (k < static_cast<int>(m.maxTriangles)) {
        m.trisOut[3 * k] = a; m.trisOut[3 * k + 1] = b; m.trisOut[3 * k + 2] = c;
    }
}

} // namespace

// ============================================================
// Impl — 构造 / 分配 / 析构
// ============================================================
TsdfShellMcCuda::Impl::Impl(const TsdfShellMcCudaParams& p) : params_(p) {
    params_.validate();
    grid_ = params_.voxelSize;
    cap_ = params_.slotCount;
    vCap_ = 1024;
    while (vCap_ < params_.maxVertices * 2) vCap_ <<= 1;      // ≥2× 顶点数：低冲突
    refreshDerived_();
    // 显存余量预检：表＋MC 缓冲，再留 25%
    {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            cudaGetLastError();
            throw std::runtime_error("TsdfShellMcCuda: no CUDA device");
        }
        size_t freeB = 0, totalB = 0;
        const size_t needB = cap_ * 26 + vCap_ * 36 + params_.maxVertices * 24
                           + params_.maxTriangles * 24 + 128;
        if (cudaMemGetInfo(&freeB, &totalB) != cudaSuccess || freeB < needB + needB / 4) {
            cudaGetLastError();
            throw std::runtime_error("TsdfShellMcCuda: not enough free VRAM (need ~"
                                     + std::to_string(needB >> 20) + " MB, free ~"
                                     + std::to_string(freeB >> 20) + " MB)");
        }
    }
    auto chk = [&](cudaError_t e, const char* what) {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string("TsdfShellMcCuda: ") + what + ": " + cudaGetErrorString(e));
    };
    chk(cudaMalloc(&d_keys_,  cap_ * sizeof(unsigned long long)), "alloc keys");
    chk(cudaMalloc(&d_w_,     cap_ * sizeof(float)), "alloc w");
    chk(cudaMalloc(&d_wt_,    cap_ * sizeof(float)), "alloc wt");
    chk(cudaMalloc(&d_nrm_,   cap_ * sizeof(unsigned int)), "alloc nrm");
    chk(cudaMalloc(&d_hits_,  cap_ * sizeof(unsigned short)), "alloc hits");
    chk(cudaMalloc(&d_frame_, cap_ * sizeof(unsigned int)), "alloc frame");
    chk(cudaMalloc(&d_vkeys_, vCap_ * sizeof(unsigned long long)), "alloc vkeys");
    chk(cudaMalloc(&d_vidx_,  vCap_ * sizeof(unsigned int)), "alloc vidx");
    chk(cudaMalloc(&d_verts_, vCap_ * 3 * sizeof(float)), "alloc verts");
    chk(cudaMalloc(&d_vnrm_,  vCap_ * 3 * sizeof(float)), "alloc vnrm");
    chk(cudaMalloc(&d_vout_,  params_.maxVertices * 3 * sizeof(float)), "alloc vout");
    chk(cudaMalloc(&d_nout_,  params_.maxVertices * 3 * sizeof(float)), "alloc nout");
    chk(cudaMalloc(&d_tris_,    params_.maxTriangles * 3 * sizeof(unsigned int)), "alloc tris");
    chk(cudaMalloc(&d_trisOut_, params_.maxTriangles * 3 * sizeof(unsigned int)), "alloc trisOut");
    chk(cudaMalloc(&d_stats_,  4 * sizeof(int)), "alloc stats");
    chk(cudaMalloc(&d_mccnt_,  kMcStats * sizeof(int)), "alloc mc stats");
    chk(cudaHostAlloc(&h_stats_, 4 * sizeof(int), cudaHostAllocDefault), "alloc stats host");
    chk(cudaHostAlloc(&h_mccnt_, kMcStats * sizeof(int), cudaHostAllocDefault), "alloc mc stats host");
    // 任一步抛出 → 析构函数不会运行（对象未构造完成）→ 此处自行回收
    struct Rollback {
        Impl* self;
        ~Rollback() { if (std::uncaught_exceptions()) self->freeAll(); }
    } rollback{this};
    chk(cudaMemcpyToSymbol(dMcEdgeTable, mc::kMcEdgeTable, sizeof(mc::kMcEdgeTable)), "copy mc edge table");
    chk(cudaMemcpyToSymbol(dMcTriTable, mc::kMcTriTable, sizeof(mc::kMcTriTable)), "copy mc tri table");
    clear(0);
    CALIB_LOG_INFO("TsdfShellMcCuda initialized (grid={}mm tau={}mm slots={} {}MB vcap={} vMax={} tMax={})",
                   grid_, trunc_, cap_, cap_ * 26 / (1024 * 1024), vCap_,
                   params_.maxVertices, params_.maxTriangles);
}
TsdfShellMcCuda::Impl::~Impl() {
    cudaDeviceSynchronize();
    freeAll();
}
void TsdfShellMcCuda::Impl::freeAll() noexcept {
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f(d_keys_); f(d_w_); f(d_wt_); f(d_nrm_); f(d_hits_); f(d_frame_);
    f(d_vkeys_); f(d_vidx_); f(d_verts_); f(d_vnrm_); f(d_vout_); f(d_nout_); f(d_tris_); f(d_trisOut_);
    f(d_stats_); f(d_mccnt_);
    if (h_stats_) { cudaFreeHost(h_stats_); h_stats_ = nullptr; }
    if (h_mccnt_) { cudaFreeHost(h_mccnt_); h_mccnt_ = nullptr; }
}
void TsdfShellMcCuda::Impl::refreshDerived_() {
    invGrid_ = 1.0 / grid_;
    trunc_ = params_.truncFactor * static_cast<float>(grid_);
    lateral_ = params_.lateralFactor * static_cast<float>(grid_);
}
void TsdfShellMcCuda::Impl::fillParams(TsdfShellParamsDev& p) const {
    p.keys = d_keys_; p.w = d_w_; p.wt = d_wt_; p.nrm = d_nrm_; p.hits = d_hits_; p.frame = d_frame_;
    p.capacity = cap_; p.grid = static_cast<float>(grid_); p.invGrid = static_cast<float>(invGrid_);
    p.trunc = trunc_; p.lateral = lateral_;
    p.minWeight = params_.minWeight; p.minHits = params_.minHitFrames; p.cornerGate = params_.cornerRayGateDot;
    p.newSlots = d_stats_;
    // 新建上限与宿主的表满判定（finish）用同一算式：核按「累计在用＋本帧新建 ≥ 上限」停建，
    // 宿主按「在用 ≥ 上限」置 tableFull——两式必须逐槽对齐（曾写成 cap/100*95，整除截断后比宿主少几十个槽，
    // 告警永远不触发）
    p.maxSlots = static_cast<int>(tableFullThreshold(cap_));
    p.inUseBase = static_cast<int>(std::min<size_t>(inUse_.load(std::memory_order_relaxed), 0x7fffffffu));
}
void TsdfShellMcCuda::Impl::fillMcBuf(McBufDev& m) const {
    m.vkeys = d_vkeys_; m.vidx = d_vidx_; m.vCap = vCap_;
    m.verts = d_verts_; m.vnrm = d_vnrm_; m.vout = d_vout_; m.nout = d_nout_;
    m.tris = d_tris_; m.trisOut = d_trisOut_;
    m.maxVertices = params_.maxVertices; m.maxTriangles = params_.maxTriangles;
    m.cnt = d_mccnt_;
    std::memcpy(m.cornerOff, kCornerOff, sizeof(kCornerOff));
    std::memcpy(m.edgeCorners, mc::kMcEdgeCorners, sizeof(mc::kMcEdgeCorners));
}

// ============================================================
// ExecuteDeferred / Finish
// ============================================================
TsdfShellMcCudaResult TsdfShellMcCuda::Impl::executeDeferred(const cv::cuda::GpuMat& xyz,
                                                             const cv::Matx33d& R,
                                                             const cv::Vec3d& T, cudaStream_t s) {
    TsdfShellMcCudaResult r;
    if (xyz.empty() || xyz.rows != 1 || xyz.type() != CV_32FC3 || xyz.cols > 1 << 24) {
        r.message = "xyz must be 1 x n CV_32FC3 (n < 16M)";
        return r;
    }
    const int n = static_cast<int>(xyz.cols);
    TsdfShellParamsDev p; fillParams(p);
    p.xyz = xyz.ptr<float>(); p.n = n;
    for (int k = 0; k < 9; ++k) p.R[k] = R.val[k];
    p.t[0] = T[0]; p.t[1] = T[1]; p.t[2] = T[2];
    p.frameId = ++frameId_;
    if (cudaMemsetAsync(d_stats_, 0, sizeof(int), s) != cudaSuccess) {
        cudaGetLastError(); r.message = "memset failed"; return r;
    }
    const int grid = (n + kBlockSize - 1) / kBlockSize;
    integrateBandKernel<<<grid, kBlockSize, 0, s>>>(p);
    if (cudaMemcpyAsync(h_stats_, d_stats_, sizeof(int), cudaMemcpyDeviceToHost, s) != cudaSuccess) {
        cudaGetLastError(); r.message = "D2H failed"; return r;
    }
    pending_ = true; pendStream_ = s; pendInput_ = n; pendT0_ = std::chrono::steady_clock::now();
    r.success = true; r.message = "Deferred"; r.inputCount = n;
    return r;
}
TsdfShellMcCudaResult TsdfShellMcCuda::Impl::finish() {
    TsdfShellMcCudaResult r;
    if (!pending_) { r.message = "no pending frame"; return r; }
    if (cudaStreamSynchronize(pendStream_) != cudaSuccess) {
        cudaGetLastError(); pending_ = false; r.message = "stream sync failed"; return r;
    }
    pending_ = false;
    const int newSlots = h_stats_[0];
    inUse_ += static_cast<size_t>(std::max(0, newSlots));
    r.success = true; r.message = "Frame tsdf completed (CUDA)";
    r.inputCount = pendInput_; r.newSlotCount = newSlots; r.capacity = cap_;
    // 自适应降档：活槽数超过 regridLoad×容量 → 格长×2（到 maxVoxelSize 为止）。流已排干，降档核在同一条流上跑
    if (inUse_ > static_cast<size_t>(params_.regridLoad * static_cast<double>(cap_))
        && grid_ + 1e-9 < static_cast<double>(params_.maxVoxelSize)) {
        if (regrid_(pendStream_)) r.regridHappened = true;
    }
    if (inUse_ >= static_cast<size_t>(tableFullThreshold(cap_))) {
        r.tableFull = true;
        if (!tableFullWarned_) {
            tableFullWarned_ = true;
            CALIB_LOG_WARN("tsdf_shell_mc table full at grid {}mm: {} slots in use -- new voxels are dropped",
                           grid_, inUse_.load(std::memory_order_relaxed));
        }
    }
    r.slotCountInUse = inUse_;
    r.voxelSizeAfter = static_cast<float>(grid_);
    r.totalTimeMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pendT0_).count();
    return r;
}

// ============================================================
// 抽壳（经典 Marching Cubes）＋下载
// ============================================================
ResultStatus TsdfShellMcCuda::Impl::extractMesh(std::vector<float>& xyz, std::vector<float>* nrm,
                                                std::vector<uint32_t>& tris, cudaStream_t s) {
    std::lock_guard<std::mutex> lk(mtx_);
    xyz.clear();
    if (nrm) nrm->clear();
    tris.clear();
    vertexCount_.store(0, std::memory_order_relaxed);
    triangleCount_.store(0, std::memory_order_relaxed);
    truncated_.store(false, std::memory_order_relaxed);
    auto fail = [&](const char* what) {
        cudaGetLastError();
        return ResultStatus::fail(std::string("tsdf_shell_mc extract: ") + what);
    };
    TsdfShellParamsDev p; fillParams(p);
    McBufDev m; fillMcBuf(m);
    const int tableGrid = static_cast<int>((cap_ + kBlockSize - 1) / kBlockSize);
    const int vGrid = static_cast<int>((vCap_ + kBlockSize - 1) / kBlockSize);
    const int tGrid = static_cast<int>((params_.maxTriangles + kBlockSize - 1) / kBlockSize);
    if (cudaMemsetAsync(d_vkeys_, 0, vCap_ * sizeof(unsigned long long), s) != cudaSuccess) return fail("memset vkeys failed");
    if (cudaMemsetAsync(d_vnrm_, 0, vCap_ * 3 * sizeof(float), s) != cudaSuccess) return fail("memset vnrm failed");
    if (cudaMemsetAsync(d_mccnt_, 0, kMcStats * sizeof(int), s) != cudaSuccess) return fail("memset stats failed");
    mcKernel<<<tableGrid, kBlockSize, 0, s>>>(p, m);
    faceNormalKernel<<<tGrid, kBlockSize, 0, s>>>(m);
    normalizeNormalKernel<<<vGrid, kBlockSize, 0, s>>>(m);
    compactKernel<<<vGrid, kBlockSize, 0, s>>>(m);
    remapKernel<<<tGrid, kBlockSize, 0, s>>>(m);
    if (cudaPeekAtLastError() != cudaSuccess) return fail("kernel launch failed");
    if (cudaMemcpyAsync(h_mccnt_, d_mccnt_, kMcStats * sizeof(int), cudaMemcpyDeviceToHost, s) != cudaSuccess
        || cudaStreamSynchronize(s) != cudaSuccess) {
        return fail("stats read-back failed");
    }
    const size_t nv = std::min<size_t>(static_cast<size_t>(std::max(0, h_mccnt_[2])), params_.maxVertices);
    const size_t nt = std::min<size_t>(static_cast<size_t>(std::max(0, h_mccnt_[4])), params_.maxTriangles);
    truncated_.store(h_mccnt_[3] != 0, std::memory_order_relaxed);
    if (nv > 0) {
        xyz.resize(nv * 3);
        if (cudaMemcpyAsync(xyz.data(), d_vout_, xyz.size() * sizeof(float), cudaMemcpyDeviceToHost, s) != cudaSuccess) {
            cudaGetLastError(); xyz.clear(); return ResultStatus::fail("tsdf_shell_mc extract: D2H xyz failed");
        }
        if (nrm) {
            nrm->resize(xyz.size());
            if (cudaMemcpyAsync(nrm->data(), d_nout_, nrm->size() * sizeof(float), cudaMemcpyDeviceToHost, s) != cudaSuccess) {
                cudaGetLastError(); xyz.clear(); nrm->clear();
                return ResultStatus::fail("tsdf_shell_mc extract: D2H nrm failed");
            }
        }
    }
    if (nt > 0) {
        tris.resize(nt * 3);
        if (cudaMemcpyAsync(tris.data(), d_trisOut_, tris.size() * sizeof(unsigned int), cudaMemcpyDeviceToHost, s) != cudaSuccess) {
            cudaGetLastError(); xyz.clear(); if (nrm) nrm->clear(); tris.clear();
            return ResultStatus::fail("tsdf_shell_mc extract: D2H tris failed");
        }
    }
    if (cudaStreamSynchronize(s) != cudaSuccess) {
        cudaGetLastError(); xyz.clear(); if (nrm) nrm->clear(); tris.clear();
        return ResultStatus::fail("tsdf_shell_mc extract: D2H sync failed");
    }
    vertexCount_.store(nv, std::memory_order_relaxed);
    triangleCount_.store(nt, std::memory_order_relaxed);
    if (truncated_.load(std::memory_order_relaxed) && !truncWarned_) {
        truncWarned_ = true;
        CALIB_LOG_WARN("tsdf_shell_mc mesh truncated: vertices {} > {} or triangles {} > {} (grid {}mm)",
                       h_mccnt_[0], params_.maxVertices, h_mccnt_[1], params_.maxTriangles, grid_);
    }
    return ResultStatus::ok();
}

// ============================================================
// Clear
// ============================================================
void TsdfShellMcCuda::Impl::clear(cudaStream_t s) {
    std::lock_guard<std::mutex> lk(mtx_);
    cudaMemsetAsync(d_keys_, 0, cap_ * sizeof(unsigned long long), s);
    cudaMemsetAsync(d_hits_, 0, cap_ * sizeof(unsigned short), s);
    cudaMemsetAsync(d_stats_, 0, 4 * sizeof(int), s);
    cudaStreamSynchronize(s);
    inUse_ = 0; vertexCount_ = 0; triangleCount_ = 0; truncated_ = false;
    tableFullWarned_ = false; truncWarned_ = false;
    grid_ = params_.voxelSize;
    refreshDerived_();
    pending_ = false;
}

// ============================================================
// 降档（Finish 内；流 s 已排干）：格长×2；合并式（见 tsdf_hash_common.cuh 的 mergeKernel 注）
// ============================================================
bool TsdfShellMcCuda::Impl::regrid_(cudaStream_t s) {
    std::lock_guard<std::mutex> lk(mtx_);
    unsigned long long* nk = nullptr;
    float* nw = nullptr;
    float* nwt = nullptr;
    unsigned int* nnm = nullptr;
    unsigned short* nh = nullptr;
    unsigned int* nf = nullptr;
    const size_t needB = cap_ * 26;
    {   // 余量预检：降档期间新旧两套并存，再留 25%
        size_t freeB = 0, totalB = 0;
        if (cudaMemGetInfo(&freeB, &totalB) != cudaSuccess || freeB < needB + needB / 4) {
            cudaGetLastError();
            CALIB_LOG_WARN("tsdf_shell_mc regrid skipped: not enough free VRAM (need ~{} MB) -- keep grid {}mm",
                           needB >> 20, grid_);
            return false;
        }
    }
    const bool ok = cudaMalloc(&nk,  cap_ * sizeof(unsigned long long)) == cudaSuccess
                 && cudaMalloc(&nw,  cap_ * sizeof(float)) == cudaSuccess
                 && cudaMalloc(&nwt, cap_ * sizeof(float)) == cudaSuccess
                 && cudaMalloc(&nnm, cap_ * sizeof(unsigned int)) == cudaSuccess
                 && cudaMalloc(&nh,  cap_ * sizeof(unsigned short)) == cudaSuccess
                 && cudaMalloc(&nf,  cap_ * sizeof(unsigned int)) == cudaSuccess;
    auto releaseNew = [&]() {
        if (nk) cudaFree(nk);
        if (nw) cudaFree(nw);
        if (nwt) cudaFree(nwt);
        if (nnm) cudaFree(nnm);
        if (nh) cudaFree(nh);
        if (nf) cudaFree(nf);
    };
    if (!ok) {
        cudaGetLastError();
        releaseNew();
        CALIB_LOG_WARN("tsdf_shell_mc regrid failed: allocation -- keep grid {}mm", grid_);
        return false;
    }
    cudaMemsetAsync(nk, 0, cap_ * sizeof(unsigned long long), s);
    cudaMemsetAsync(d_stats_ + 3, 0, sizeof(int), s);
    TsdfShellParamsDev p; fillParams(p);
    const int grid = static_cast<int>((cap_ + kBlockSize - 1) / kBlockSize);
    for (int pass = 0; pass < 4; ++pass)          // 精确位 → 距离 1 → 2 → 3（近者先占）
        mergeKernel<<<grid, kBlockSize, 0, s>>>(p, nk, nw, nwt, nnm, nh, nf, d_stats_ + 3, pass);
    const bool rbOk = cudaMemcpyAsync(h_stats_ + 3, d_stats_ + 3, sizeof(int), cudaMemcpyDeviceToHost, s) == cudaSuccess
                   && cudaStreamSynchronize(s) == cudaSuccess;
    if (!rbOk || h_stats_[3] <= 0) {
        // 读不回计数／新表为空：无法确认新表完整 → 放弃降档，保留旧表
        cudaGetLastError();
        releaseNew();
        CALIB_LOG_WARN("tsdf_shell_mc regrid aborted: {} -- keep grid {}mm",
                       rbOk ? "merged table empty" : "count read-back failed", grid_);
        return false;
    }
    cudaFree(d_keys_); cudaFree(d_w_); cudaFree(d_wt_); cudaFree(d_nrm_); cudaFree(d_hits_); cudaFree(d_frame_);
    d_keys_ = nk; d_w_ = nw; d_wt_ = nwt; d_nrm_ = nnm; d_hits_ = nh; d_frame_ = nf;
    const double oldGrid = grid_;
    const size_t oldUse = inUse_.load(std::memory_order_relaxed);
    grid_ *= 2.0;
    refreshDerived_();
    inUse_.store(static_cast<size_t>(h_stats_[3]), std::memory_order_relaxed);
    tableFullWarned_ = false;
    CALIB_LOG_WARN("tsdf_shell_mc regrid: grid {}->{}mm, slots {}->{} (cap {}) -- mesh at a coarser grid",
                   oldGrid, grid_, oldUse, inUse_.load(std::memory_order_relaxed), cap_);
    return true;
}

} // namespace calib
