// vf_impl.cpp -- exported members + CPU TSDF integration pipeline.
#include "vf/vf_api.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <unordered_map>   // 【261129 平面拟合积分】Impl::planeAcc 直接用到（原先靠 vf_core.h 传递包含）

#include <cstdio>
#include <cstring>
#include <vector>

#include "vf_core.h"

// 【M1 Task 11】GPU 引擎路由（缝合层——数学本体零改动；门控/首帧参考/
// prev 账本/fused 计数全留本文件共用段）
#include "zg/fusion/gpu/vfg_engine.h"

namespace {

struct Impl {
    vfm::Options opt;
    vfm::VoxelHash hash;
    // keyframe bookkeeping (evidenced gates)
    double prev_R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    double prev_t[3] = {0, 0, 0};
    bool has_pose = false;
    long frame_count = 0;
    long fused_frames = 0;
    double ext_pose[16] = {};   // SetTransformMatrix slot
    // last mesh
    vfm::Mesh mesh;
    // per-frame voxel view bookkeeping
    std::vector<size_t> frame_voxel_counts;
    size_t view_cursor = 0;
    double trunc = 0.0;  // TSDF truncation = 3.0×grid（D-7=2×，逐点步长化后加宽——261120 偏差登记）
    double sn[3] = {0, 0, 0};   // 主面法向（非零=法向投影口径）
    // 【261129 平面拟合积分】（opt.integrate_mode=1）：每格累积量另存一张表（不动 VoxelEntry——
    // SaveVoxelData 按 sizeof(VoxelEntry) 整块存盘）；plane_dirty＝取值未刷新
    struct PlaneAcc { float w = 0, sx = 0, sy = 0, sz = 0, nx = 0, ny = 0, nz = 0; };
    std::unordered_map<uint64_t, PlaneAcc> planeAcc;
    double plane_radius = 0.0;   // 铺开半径；≤0＝τ
    bool plane_dirty = false;
    // 【M1 Task 11】GPU 路由两成员：engine="gpu" 时 gpuMode=true（请求即路由
    // ——引擎建失败＝粘性拒载＋log，不静默回退 CPU）；门控后 InsertFrames
    // 分派 gpu->integrate（K0 在设备侧做 R·p）
    bool gpuMode = false;
    vfg::GpuEngine* gpu = nullptr;
    ~Impl() { delete gpu; }   // 引擎析构＝流/表/仓/pinned 释放
};

Impl* P(void* p) { return static_cast<Impl*>(p); }

// 【同步义务 M1·261123】窗口数学/聚合的复刻件：tests/test_zg_capacity_probe.cpp
// (countTickets) 与 tests/test_zg_gpu_fusion.cpp (refSplatTickets/深点门)——改本
// 函数须同步（plan 附录 C 清单）；设备侧法典＝zg/fusion/gpu/vfg_math.h。
// integrate one posed frame into the TSDF hash (CPU equivalent of
// integrateFromGlobalHashPass1, design D-1): per-sample ray splat with a
// spherical tau window, one-and-a-half-cell lateral window and min-|sdf|
// cross-frame fusion (a plain running average lets opposing-view
// projections cancel and drag the zero crossing off the surface).
void IntegrateFrame(Impl& im, const float* pts, int n, const double t[3],
                    float frame_index) {
    const double grid = im.opt.grid_size;
    const double tau = im.trunc;
    // 【帧内聚合 261121】per_frame_vote：格内先取本帧中位、每帧每格一票
    // （对齐 ZG 每帧整体积分一次的语义；逐点泼溅下激光线内密集点主导场，
    // 密度混叠成为跳动来源；帧内中位+单票消除该偏差）
    if (im.opt.per_frame_vote) {
        struct Agg { std::vector<float> sdfs; };
        std::map<uint64_t, Agg> agg;
        for (int i = 0; i < n; ++i) {
            const double wx = pts[3 * i] + t[0];
            const double wy = pts[3 * i + 1] + t[1];
            const double wz = pts[3 * i + 2] + t[2];
            double ux = wx - t[0], uy = wy - t[1], uz = wz - t[2];
            const double ul = std::sqrt(ux * ux + uy * uy + uz * uz);
            if (ul < 1e-12) continue;
            ux /= ul; uy /= ul; uz /= ul;
            const int r = static_cast<int>(std::ceil(tau / grid)) + 1;
            const int cx = static_cast<int>(std::floor(wx / grid));
            const int cy = static_cast<int>(std::floor(wy / grid));
            const int cz = static_cast<int>(std::floor(wz / grid));
            for (int dz = -r; dz <= r; ++dz)
                for (int dy = -r; dy <= r; ++dy)
                    for (int dx = -r; dx <= r; ++dx) {
                        if ((dx * dx + dy * dy + dz * dz) * grid * grid > tau * tau)
                            continue;
                        const double vx = (cx + dx + 0.5) * grid;
                        const double vy = (cy + dy + 0.5) * grid;
                        const double vz = (cz + dz + 0.5) * grid;
                        const double rx = vx - wx, ry = vy - wy, rz = vz - wz;
                        const double along = rx * ux + ry * uy + rz * uz;
                        const double lat2 = (rx * rx + ry * ry + rz * rz) - along * along;
                        if (lat2 > (1.5 * grid) * (1.5 * grid)) continue;
                        // 【几何距离度量 261121】sdf=|r|·sign(along)/τ——点到格心欧氏距离（视角/
                        // 线在格内位置无关），消"格-线相对位置混叠"（每帧线扫过格内
                        // 位置随机 ±0.5 格→视线度量 sdf 票间系统差~0.5τ→跳动）
                        const double sdf = std::max(-1.0, std::min(1.0, along / tau));   // 视线度量（实测最优：几何 0.594/法向投影坏圆冠）
                        agg[vfm::PackKey(cx + dx, cy + dy, cz + dz)].sdfs.push_back(static_cast<float>(sdf));
                    }
        }
        for (auto& kv : agg) {
            auto& v = kv.second.sdfs;
            std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
            const double sdf = v[v.size() / 2];
            vfm::VoxelEntry* e = im.hash.Insert(kv.first);
            if (!e->valid) {
                e->valid = 1; e->key = kv.first;
                e->tsdf = static_cast<float>(sdf); e->weight = 1.0f;
                e->frame_index = frame_index;
                e->px = 0; e->py = 0; e->pz = 1;
            } else {
                e->weight += 1.0f;
                e->tsdf = (e->tsdf * (e->weight - 1.0f) + static_cast<float>(sdf)) / e->weight;
            }
        }
        return;
    }

    for (int i = 0; i < n; ++i) {
        const double wx = pts[3 * i] + t[0];
        const double wy = pts[3 * i + 1] + t[1];
        const double wz = pts[3 * i + 2] + t[2];
        // view ray direction (sensor center -> sample)
        double ux = wx - t[0], uy = wy - t[1], uz = wz - t[2];
        const double ul = std::sqrt(ux * ux + uy * uy + uz * uz);
        if (ul < 1e-12) continue;
        ux /= ul; uy /= ul; uz /= ul;
        const int r = static_cast<int>(std::ceil(tau / grid)) + 1;
        const int cx = static_cast<int>(std::floor(wx / grid));
        const int cy = static_cast<int>(std::floor(wy / grid));
        const int cz = static_cast<int>(std::floor(wz / grid));
        for (int dz = -r; dz <= r; ++dz)
            for (int dy = -r; dy <= r; ++dy)
                for (int dx = -r; dx <= r; ++dx) {
                    // spherical key-offset window (the cube diagonal
                    // reaches r*sqrt(3)*grid >> tau and would splat the
                    // radial projection onto voxels far off the surface)
                    if ((dx * dx + dy * dy + dz * dz) * grid * grid >
                        tau * tau)
                        continue;
                    const double vx = (cx + dx + 0.5) * grid;
                    const double vy = (cy + dy + 0.5) * grid;
                    const double vz = (cz + dz + 0.5) * grid;
                    const double rx = vx - wx, ry = vy - wy, rz = vz - wz;
                    const double along = rx * ux + ry * uy + rz * uz;
                    // lateral window: only voxels adjacent to this ray
                    const double lat2 =
                        (rx * rx + ry * ry + rz * rz) - along * along;
                    if (lat2 > (1.5 * grid) * (1.5 * grid)) continue;
                    const double sdf =
                        std::max(-1.0, std::min(1.0, along / tau));
                    const int kx = cx + dx, ky = cy + dy, kz = cz + dz;
                    // unit sensor->voxel observation ray of THIS write
                    // (R2, 261111): stored per voxel; the MC corner
                    // lookups gate neighbors on dot(u_nb, u_center) >
                    // -0.5 (D RVA 0x1807a2f5b, -0.5 double @0x9C5F20;
                    // the entry's homogeneous v2/w holds the sensor-
                    // relative voxel vector, unit(v2/w) = this ray)
                    const double rl =
                        std::sqrt(rx * rx + ry * ry + rz * rz);
                    const float ux = rl > 1e-12 ? float(rx / rl) : 0.f;
                    const float uy = rl > 1e-12 ? float(ry / rl) : 0.f;
                    const float uz = rl > 1e-12 ? float(rz / rl) : 0.f;
                    vfm::VoxelEntry* e = im.hash.Insert(vfm::PackKey(kx, ky, kz));
                    if (!e->valid) {
                        e->valid = 1;
                        e->key = vfm::PackKey(kx, ky, kz);
                        e->tsdf = static_cast<float>(sdf);
                        e->weight = 1.0f;
                        e->frame_index = frame_index;
                        e->px = ux;
                        e->py = uy;
                        e->pz = uz;
                    } else {
                        e->weight += 1.0f;
                        if (im.opt.avg_fuse) {
                            // 【zg_chain D-T3' 偏差修正 261120】运行加权平均
                            // 替代 min|sdf|（点级泼溅下 min 被邻居杂讯写入赢得
                            // → 过零面抖动；单面场景平均无互消风险）
                            e->tsdf = (e->tsdf * (e->weight - 1.0f) +
                                       static_cast<float>(sdf)) / e->weight;
                            // 观测方向同样滚动平均（归一化供 MC 角门）
                            const float nrm =
                                std::sqrt(e->px * e->px + e->py * e->py +
                                          e->pz * e->pz) + 1e-12f;
                            const float ox = e->px / nrm, oy = e->py / nrm,
                                       oz = e->pz / nrm;
                            e->px = (ox * (e->weight - 1.0f) + ux) / e->weight;
                            e->py = (oy * (e->weight - 1.0f) + uy) / e->weight;
                            e->pz = (oz * (e->weight - 1.0f) + uz) / e->weight;
                        } else if (std::fabs(sdf) < std::fabs(e->tsdf)) {
                            e->tsdf = static_cast<float>(sdf);
                            // the winning write's observation ray rides
                            // along with the winning scalar (the D entry
                            // stores the (sdf*u, u) homogeneous pair)
                            e->px = ux;
                            e->py = uy;
                            e->pz = uz;
                        }
                    }
                }
    }
}

// 【261129 平面拟合积分】铺开（设计 §2(2)、§11(2)）：每个采样点把 (位置, 法线, 权重) 贡献给
// 半径 r 球窗内的每个格点 c=k·grid（整数倍格宽——与 MC 读值同位；不是格心）：W+=w、
// S+=w·(p−c)、N+=w·n。没有横向窗限制；窗内权重为常数。单线程、插入序确定。
void IntegrateFramePlane(Impl& im, const float* world, const float* normals,
                         const float* weights, int n, float frame_index) {
    const double grid = im.opt.grid_size;
    const double r = (im.plane_radius > 0.0) ? im.plane_radius : im.trunc;
    const double r2 = r * r;
    for (int i = 0; i < n; ++i) {
        const double w = weights ? weights[i] : 1.0f;
        if (!(w > 0.0)) continue;
        const double px = world[3 * i], py = world[3 * i + 1], pz = world[3 * i + 2];
        if (!(std::fabs(px) < 1e9 && std::fabs(py) < 1e9 && std::fabs(pz) < 1e9)) continue;   // 非有限/离谱坐标不铺开（NaN/inf 的 floor→int 是未定义行为、窗下标会失控）
        const double nx = normals[3 * i], ny = normals[3 * i + 1], nz = normals[3 * i + 2];
        const int kx0 = int(std::floor((px - r) / grid)), kx1 = int(std::floor((px + r) / grid));
        const int ky0 = int(std::floor((py - r) / grid)), ky1 = int(std::floor((py + r) / grid));
        const int kz0 = int(std::floor((pz - r) / grid)), kz1 = int(std::floor((pz + r) / grid));
        for (int kz = kz0; kz <= kz1; ++kz)
            for (int ky = ky0; ky <= ky1; ++ky)
                for (int kx = kx0; kx <= kx1; ++kx) {
                    const double dx = px - kx * grid, dy = py - ky * grid, dz = pz - kz * grid;
                    if (dx * dx + dy * dy + dz * dz > r2) continue;
                    const uint64_t key = vfm::PackKey(kx, ky, kz);
                    vfm::VoxelEntry* e = im.hash.Insert(key);
                    if (!e->valid) {
                        e->valid = 1;
                        e->key = key;
                        e->frame_index = frame_index;
                    }
                    Impl::PlaneAcc& a = im.planeAcc[key];
                    a.w += float(w);
                    a.sx += float(w * dx);
                    a.sy += float(w * dy);
                    a.sz += float(w * dz);
                    a.nx += float(w * nx);
                    a.ny += float(w * ny);
                    a.nz += float(w * nz);
                }
    }
}

// 【261129 平面拟合积分】由累积量算出 MC 用的 tsdf/法线字段（设计 §2(3)）：n̂=unit(N)；
// d=(S·n̂)/W；tsdf=d/τ（不截断——与 kMcSnapEps 的 τ 口径一致）；px/py/pz 存 n̂（MC 邻角门
// →法线一致性）。无累积或法线退化的格置无效（MC 视作未观测）。
void FinalizePlane(Impl& im) {
    const double tau = im.trunc;
    for (auto& kv : im.hash.Map()) {
        vfm::VoxelEntry* e = &kv.second;
        if (!e->valid) continue;
        const auto it = im.planeAcc.find(e->key);
        if (it == im.planeAcc.end() || !(it->second.w > 0.0f)) { e->valid = 0; continue; }
        const Impl::PlaneAcc& a = it->second;
        const double nl = std::sqrt(double(a.nx) * a.nx + double(a.ny) * a.ny +
                                    double(a.nz) * a.nz);
        if (!(nl > 0.0)) { e->valid = 0; continue; }
        const double nx = a.nx / nl, ny = a.ny / nl, nz = a.nz / nl;
        e->tsdf = float((double(a.sx) * nx + double(a.sy) * ny + double(a.sz) * nz) /
                        (double(a.w) * tau));
        e->px = float(nx);
        e->py = float(ny);
        e->pz = float(nz);
        e->weight = a.w;
    }
}

void FinalizePlaneIfDirty(Impl& im) {
    if (im.opt.integrate_mode != 1 || !im.plane_dirty) return;
    FinalizePlane(im);
    im.plane_dirty = false;
}

}  // namespace


ZGAPI_PointFusion::ZGAPI_PointFusion() : m_impl(new Impl()) {}
ZGAPI_PointFusion::~ZGAPI_PointFusion() { delete P(m_impl); }
ZGAPI_PointFusion& ZGAPI_PointFusion::operator=(const ZGAPI_PointFusion&) {
    return *this;
}
void ZGAPI_PointFusion::autoclassinit2(unsigned int) {}

void ZGAPI_PointFusion::Initialize(const vfm::Options& opt) {
    Impl* im = P(m_impl);
    im->opt = opt;
    im->trunc = 3.0 * opt.grid_size;   // 步长2需要3×格保远角覆盖
    im->hash.Clear();
    im->mesh = vfm::Mesh{};
    im->frame_count = im->fused_frames = 0;
    im->has_pose = false;
    im->frame_voxel_counts.clear();
    im->view_cursor = 0;
    im->planeAcc.clear(); im->plane_dirty = false; im->plane_radius = 0.0;   // 【261129 平面拟合积分】累积量/脏标/半径一并复位
    for (int i = 0; i < 9; ++i) im->prev_R[i] = i % 4 == 0 ? 1 : 0;
    im->prev_t[0] = im->prev_t[1] = im->prev_t[2] = 0;
    // 【M1 Task 11】引擎路由：gpu＝建引擎（请求即路由——建失败＝引擎粘性
    // 拒载＋log，不静默回退 CPU）；unknown 值兜底 cpu＋一行告警（配置面防呆）
    delete im->gpu;
    im->gpu = nullptr;
    im->gpuMode = false;
    if (opt.engine == "gpu") {
        im->gpu = new vfg::GpuEngine();
        im->gpuMode = true;
        im->gpu->initialize(opt);   // false＝引擎已置粘性（后续调用拒载）
    } else if (opt.engine != "cpu") {
        std::fprintf(stderr,
                     "[PointFusion] unknown engine '%s' -- falling back to "
                     "cpu\n",
                     opt.engine.c_str());
        im->opt.engine = "cpu";
    }
}

void ZGAPI_PointFusion::BlurField(int rounds) {
    Impl* im = P(const_cast<void*>(m_impl));
    // 【M2 Task 14】GPU 引擎分派（B1 六邻 Jacobi ping-pong——blur 数学本体
    // 仍零改动，本缝合金仅此分派；失败＝引擎粘性＋stderr，不静默回退 CPU）
    if (im->gpuMode) {
        if (im->gpu && !im->gpu->blurField(rounds))
            std::fprintf(stderr,
                         "[PointFusion] GPU engine: BlurField failed "
                         "(sticky) -- no CPU fallback\n");
        return;
    }
    FinalizePlaneIfDirty(*im);   // 【261129 平面拟合积分】取值未刷新则先刷新（模糊作用在取值上）
    for (int rd = 0; rd < rounds; ++rd) {
        // 收集旧值
        std::map<uint64_t, float> old;
        for (const auto& kv : im->hash.Map())
            if (kv.second.valid) old[kv.first] = kv.second.tsdf;
        // 六邻面模糊 w=0.5：v' = v + 0.5*(avg6 − v)
        for (auto& kv : im->hash.Map()) {   // 非 const 重载
            if (!kv.second.valid) continue;
            int32_t x, y, z;
            vfm::UnpackKey(kv.first, x, y, z);
            double sum = 0; int n = 0;
            const int off[6][3] = {{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1}};
            for (const auto& o : off) {
                auto it = old.find(vfm::PackKey(x + o[0], y + o[1], z + o[2]));
                if (it != old.end()) { sum += it->second; ++n; }
            }
            if (n > 0) {
                const double avg = sum / n;
                kv.second.tsdf = float(kv.second.tsdf + 0.5 * (avg - kv.second.tsdf));
            }
        }
    }
}

void ZGAPI_PointFusion::SetSurfNormal(const double n[3]) {
    Impl* im = P(m_impl);
    const double m = std::sqrt(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]);
    if (m < 1e-9) { im->sn[0]=im->sn[1]=im->sn[2]=0; return; }
    im->sn[0]=n[0]/m; im->sn[1]=n[1]/m; im->sn[2]=n[2]/m;
}

void ZGAPI_PointFusion::SetGrid(double grid) {
    P(m_impl)->opt.grid_size = static_cast<float>(grid);
    P(m_impl)->trunc = 3.0 * grid;
    // 【M1 Task 11】参数转发（引擎侧留档——M2/M3 阶段消费；integrate 的
    // 窗参数仍由 InsertFrames 逐帧显式传入）
    if (P(m_impl)->gpuMode && P(m_impl)->gpu) P(m_impl)->gpu->setGrid(grid);
}
// 【261129 平面拟合积分】积分方式开关（见 vf_api.h 声明处说明）
bool ZGAPI_PointFusion::SetIntegrateMode(int mode, double radiusMm) {
    Impl* im = P(m_impl);
    if (mode != 0 && mode != 1) return false;
    if (mode == 1 && im->gpuMode) return false;   // 平面模式只在处理器路径实现——不静默回退
    if (!std::isfinite(radiusMm)) return false;   // 【261129 平面拟合积分】NaN/±inf 一律拒绝（≤0 仍是「用 τ」）
    // 【261129 平面拟合积分】灌过帧之后不允许切换方式或改半径（会静默丢数据/出幻影面）——拒绝。
    // 「灌过帧」含参照帧：参照帧不进 fused_frames、不写格，但会话已经开始（has_pose）——只看数据的话
    // 灌了参照帧就切方式仍会被接受（实测），与接口约定「灌过帧后再切换返回 false」不符。
    if ((im->has_pose || im->fused_frames > 0 || !im->hash.Map().empty()) &&
        (mode != im->opt.integrate_mode || radiusMm != im->plane_radius)) return false;
    im->opt.integrate_mode = mode;
    im->plane_radius = radiusMm;
    return true;
}
// 【261129 平面拟合积分】当前积分方式（只读取；与 GetGridSize 同样的 const 写法）
int ZGAPI_PointFusion::GetIntegrateMode() const {
    return P(const_cast<void*>(m_impl))->opt.integrate_mode;
}
double ZGAPI_PointFusion::GetGridSize() const {
    return P(const_cast<void*>(m_impl))->opt.grid_size;
}

bool ZGAPI_PointFusion::SetTransformMatrix(const double* pose4x4) {
    if (!pose4x4) return false;
    Impl* im = P(m_impl);
    std::memcpy(im->ext_pose, pose4x4, sizeof(double) * 16);
    // R7 (261112, dynamic evidence): D SetTransformMatrix 0x8259A0 copies
    // the first THREE rows (12 doubles) into the impl ext slot and returns
    // bool = (stored ext t.z != 0), NaN -> true (vucomisd vs 0.0 @0x825A1A:
    // jp/jne -> al=1). R8 (261113) address refinement: the 12 doubles land
    // at impl+0x79E0..+0x7A3F (copy loop 2x6 qword, base impl+0x79E0; R7
    // recorded +0x79D8) and the return reads the stored t.z at +0x7A38
    // (verified in-process: stored slot == input, return 1/0/1 for
    // tz = 1 / 0 / NaN).
    return !(im->ext_pose[11] == 0.0);
}

int ZGAPI_PointFusion::InsertFrames(const float* pts, int n,
                                    const double* pose4x4) {
    return InsertFrames(pts, nullptr, nullptr, n, pose4x4);
}

int ZGAPI_PointFusion::InsertFrames(const float* pts, const float* normals,
                                    const float* weights, int n,
                                    const double* pose4x4) {
    Impl* im = P(m_impl);
    if (!pts || n == 0 || !pose4x4) return 0;
    if (im->opt.global_enable == 0) return 0;  // evidenced global switch
    // 【261129 平面拟合积分】平面模式必须有法线；没有＝不喂（不静默退化成沿视线）
    if (im->opt.integrate_mode == 1 && !normals) return 0;
    ++im->frame_count;

    // pose: row-major 4x4 world-from-sensor
    double R[9], t[3];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) R[i * 3 + j] = pose4x4[i * 4 + j];
        t[i] = pose4x4[i * 4 + 3];
    }
    // R7 (261112, dynamic evidence): the FIRST real frame establishes the
    // REFERENCE pose and is NOT fused. D: the one-shot flag impl+0x28
    // (set by the ctor 0x8243C8, Initialize 0x828F3A and re-armed by
    // ClearAll 0x82B38A) makes the insf kernel 0x7F6B90's first call copy
    // the current pose into the backup slot +0x40D8 without integrating;
    // the return value is al = (impl+0x7EE8 == 0), which the worker only
    // clears for processed (non-reference) frames -> first call returns
    // FALSE. Observed in-process: fresh object, first InsertFrames with
    // t=(5,0,0) (displacement far over the gate) -> return false, backup
    // := (5,0,0), second frame (4.5,0,0) gated (backup unchanged), third
    // (4.0,0,0) fused (backup := 4.0). Guards (global off / n==0) return
    // BEFORE the reference is consumed (D shell 0x8258E6/0x8258FD).
    if (!im->has_pose) {
        for (int i = 0; i < 9; ++i) im->prev_R[i] = R[i];
        for (int i = 0; i < 3; ++i) im->prev_t[i] = t[i];
        im->has_pose = true;
        return 0;  // consumed as the reference frame, not fused
    }
    // evidenced keyframe gate (R4: InsertFrames-path form): displacement
    // dsq > grid/15 (Options +0xDC divisor, default 15; kernel 0x7F6DA1)
    // or rotation > 0.05 deg (Options +0xE0, default 0.05f; 0x7F6E0C).
    // On gate pass the D kernel tail 0x7F7075 copies the current pose to
    // the backup unconditionally (reject path 0x7F6D1D bypasses it), so
    // the backup tracks the last FUSED pose exactly like prev_* here.
    if (!vfm::KeyframeGate(im->prev_R, im->prev_t, R, t, im->opt.grid_size)) {
        return 0;  // gated out (frame registered, not fused)
    }
    im->has_pose = true;
    for (int i = 0; i < 9; ++i) im->prev_R[i] = R[i];
    for (int i = 0; i < 3; ++i) im->prev_t[i] = t[i];
    ++im->fused_frames;

    if (im->gpuMode) {
        if (im->opt.integrate_mode == 1) return 0;   // 【261129 平面拟合积分】Options 直设绕过了 SetIntegrateMode 的显卡拒绝——兜底，不静默回退
        // 【M1 Task 11】GPU 路由（缝合点）：pts＝传感器系原点列——K0 在设备
        // 侧做 R·p（vfg_math.h 法典镜像 :367-371）；产线两字段原值入参
        // （opt.grid_size float＋impl->trunc double——混合精度口径锁死于
        // SplatParams）。失败＝引擎粘性（已 log）→ 返回 0（不静默回退 CPU）
        size_t newCells = 0;
        if (!im->gpu->integrate(pts, n, R, t, im->opt.grid_size, im->trunc,
                                &newCells))
            return 0;
        im->frame_voxel_counts.push_back(newCells);
        return n;
    }

    const size_t before = im->hash.Map().size();
    const float fi = static_cast<float>(im->fused_frames);
    // 【261129 平面拟合积分】平面分支：世界系点与法线→铺开→标记待取值（不做沿视线积分）。
    // 世界系＝R·p＋t（沿视线路径的平移在 IntegrateFrame 内部加，本分支须在此加——
    // Task 3 实测：Task 2 骨架漏加 t 时全部线堆在传感器系 x 处）
    if (im->opt.integrate_mode == 1) {
        std::vector<float> worldP(3 * size_t(n)), wn(3 * size_t(n));
        for (int i = 0; i < n; ++i)
            for (int k = 0; k < 3; ++k) {
                worldP[3 * i + k] = static_cast<float>(
                    R[k * 3 + 0] * pts[3 * i] + R[k * 3 + 1] * pts[3 * i + 1] +
                    R[k * 3 + 2] * pts[3 * i + 2] + t[k]);
                wn[3 * i + k] = static_cast<float>(
                    R[k * 3 + 0] * normals[3 * i] + R[k * 3 + 1] * normals[3 * i + 1] +
                    R[k * 3 + 2] * normals[3 * i + 2]);
            }
        IntegrateFramePlane(*im, worldP.data(), wn.data(), weights, n, fi);
        im->plane_dirty = true;
        im->frame_voxel_counts.push_back(im->hash.Map().size() - before);
        return n;
    }
    // projective first-hit integration (sensor at the pose translation;
    // general R applied to the sensor-frame points first)
    std::vector<float> world(3 * size_t(n));
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < 3; ++k)
            world[3 * i + k] = static_cast<float>(
                R[k * 3 + 0] * pts[3 * i] + R[k * 3 + 1] * pts[3 * i + 1] +
                R[k * 3 + 2] * pts[3 * i + 2]);
    IntegrateFrame(*im, world.data(), n, t, fi);
    im->frame_voxel_counts.push_back(im->hash.Map().size() - before);
    return n;
}

int ZGAPI_PointFusion::Reconstruct(VfProgressCb cb) {
    Impl* im = P(m_impl);
    // 【M3 Task 19】GPU 真分派：引擎全链 mcGather→mcEmit→mcCompact→
    // meshOutDownload 填 im->mesh（Get 五件套零改动——读原语义）。×grid
    // 世界化在 mcCompact C3（grid_＝引擎 setGrid/initialize 留档的
    // opt.grid_size float 口径——与下方 CPU 路径 :401-402 同源）。失败＝引擎
    // 粘性（已 log）→ -1（不静默回退 CPU；CPU 路径 ≥0，-1＝GPU 拒绝
    // 语义）；空表＝0 三角直通（CPU 空 hash 行为同义）
    if (im->gpuMode) {
        if (cb) cb(0);
        if (!im->gpu ||
            !im->gpu->reconstruct(im->mesh.vertices, im->mesh.normals,
                                  im->mesh.indices))
            return -1;
        if (cb) cb(100);
        return int(im->mesh.indices.size() / 3);
    }
    FinalizePlaneIfDirty(*im);   // 【261129 平面拟合积分】构网前刷新取值（方式 0 时空操作）
    if (cb) cb(0);
    im->mesh = vfm::MarchingCubes(im->hash);
    // MarchingCubes emits vertices in key units -- scale to world (mm)
    const float g = im->opt.grid_size;
    for (auto& v : im->mesh.vertices) v *= g;
    if (cb) cb(100);
    return int(im->mesh.indices.size() / 3);
}

const float* ZGAPI_PointFusion::GetVertexs() const {
    return P(const_cast<void*>(m_impl))->mesh.vertices.data();
}
int ZGAPI_PointFusion::GetVerticesNum() const {
    return int(P(const_cast<void*>(m_impl))->mesh.vertices.size() / 3);
}
const uint32_t* ZGAPI_PointFusion::GetTriangleIndices() const {
    return P(const_cast<void*>(m_impl))->mesh.indices.data();
}
int ZGAPI_PointFusion::GetTriangleNum() const {
    return int(P(const_cast<void*>(m_impl))->mesh.indices.size() / 3);
}
const float* ZGAPI_PointFusion::GetNormals() const {
    return P(const_cast<void*>(m_impl))->mesh.normals.data();
}
double ZGAPI_PointFusion::GetNumEstimatedTriangleRate() const {
    const Impl* im = P(const_cast<void*>(m_impl));
    // D-evidenced default (RVA 0x82C7E0, 1.6.0.1112): the return register
    // is pre-loaded with 1.0f@0x9C5AF0 and only overwritten when the impl
    // and the frame-record vector are non-empty; 5.5 (0x18082da70) shows
    // the same fVar2 = 1.0 default.
    if (im->fused_frames == 0) return 1.0;
    // evidenced formula: active voxels x 1.1 / frame records
    // (D: (float)activeCount@Impl+0x747C * 1.1f@0x9C5B20 / (float)frames)
    // 【M1 Task 11·Follow-up I-1】GPU 路由：同公式的 GPU 侧镜像——active 走
    // 引擎 occupied（tablePollState 的 D2H 刷新；副作用＝镜像/诊断聚合，
    // 不动场）。不镜像则空 CPU hash 静默返 0.0（"看似合理实则错"——估计
    // 口径失真；1.0 是 fused_frames==0 的 D 默认域，不适用于有数据态）。
    if (im->gpuMode && im->gpu)
        return double(im->gpu->occupied()) * vfm::kTriRateFactor /
               double(im->fused_frames);
    return double(im->hash.ActiveCount()) * vfm::kTriRateFactor /
           double(im->fused_frames);
}

bool ZGAPI_PointFusion::SaveVoxelData(const char* path) {
    Impl* im = P(m_impl);
    if (!path) return false;
    // 【M1 Task 11】GPU 引擎该接口未实现（M2 交付）——拒绝执行，不静默
    // 回退 CPU（零文件＝无回退的物证）
    if (im->gpuMode) {
        std::fprintf(stderr,
                     "[PointFusion] GPU engine: SaveVoxelData not implemented "
                     "(M2 deliverable) -- refusing, no CPU fallback\n");
        return false;
    }
    FILE* f = std::fopen(path, "wb");
    if (!f) return false;
    // evidenced sectioned format (skeleton): header carries the rebuild's
    // entry stride (the 0x60 layout is the original's; the named-field
    // VoxelEntry serializes at its own size, design D-6)
    const int32_t header[4] = {1, 0, 0, int32_t(sizeof(vfm::VoxelEntry))};
    const int64_t count = static_cast<int64_t>(im->hash.Map().size());
    std::fwrite(header, 4, 4, f);
    std::fwrite(&count, 8, 1, f);
    for (const auto& kv : im->hash.Map()) {
        std::fwrite(&kv.second, sizeof(vfm::VoxelEntry), 1, f);
        const uint8_t flag = kv.second.valid;
        std::fwrite(&flag, 1, 1, f);
    }
    const int64_t frames = im->frame_count;
    std::fwrite(&frames, 8, 1, f);
    std::fclose(f);
    return true;
}

bool ZGAPI_PointFusion::ReadVoxelData(const char* path) {
    Impl* im = P(m_impl);
    if (!path) return false;
    // 【261129 平面拟合积分】存档不含每格累积量：读档后累积表清空；平面模式请勿与存档/读档混用
    // 【M1 Task 11】GPU 引擎该接口未实现（M2 交付）——拒绝执行，不静默
    // 回退 CPU
    if (im->gpuMode) {
        std::fprintf(stderr,
                     "[PointFusion] GPU engine: ReadVoxelData not implemented "
                     "(M2 deliverable) -- refusing, no CPU fallback\n");
        return false;
    }
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    int32_t header[4];
    if (std::fread(header, 4, 4, f) != 4) {
        std::fclose(f);
        return false;
    }
    if (header[3] != int32_t(sizeof(vfm::VoxelEntry))) {
        std::fclose(f);
        return false;  // stride mismatch -> not this build's file
    }
    int64_t count = 0;
    if (std::fread(&count, 8, 1, f) != 1) {
        std::fclose(f);
        return false;
    }
    im->hash.Clear();
    im->planeAcc.clear(); im->plane_dirty = false;   // 【261129 平面拟合积分】
    for (int64_t i = 0; i < count; ++i) {
        vfm::VoxelEntry e{};
        if (std::fread(&e, sizeof(vfm::VoxelEntry), 1, f) != 1) break;
        uint8_t flag = 0;
        if (std::fread(&flag, 1, 1, f) != 1) break;
        e.valid = flag;
        im->hash.Insert(e.key)->operator=(e);
    }
    int64_t frames = 0;
    if (std::fread(&frames, 8, 1, f) == 1) im->frame_count = frames;
    std::fclose(f);
    return true;
}

void ZGAPI_PointFusion::ClearVoxelData() {
    Impl* im = P(m_impl);
    // 【M1 Task 11】GPU 引擎该接口未实现（M2 交付）——拒绝执行，不静默
    // 回退 CPU（void 返回＝log 早退；clearAll 走 ClearAll 入口）
    if (im->gpuMode) {
        std::fprintf(stderr,
                     "[PointFusion] GPU engine: ClearVoxelData not implemented "
                     "(M2 deliverable) -- refusing, no CPU fallback\n");
        return;
    }
    im->hash.Clear();
    im->planeAcc.clear(); im->plane_dirty = false;   // 【261129 平面拟合积分】
}

void ZGAPI_PointFusion::ClearAll() {
    Impl* im = P(m_impl);
    // 【M1 Task 11】GPU 清场保容量（tableClear＋仓复位——失败＝粘性已 log）；
    // Impl 状态复位照旧
    if (im->gpuMode && im->gpu) im->gpu->clearAll();
    im->hash.Clear();
    im->planeAcc.clear(); im->plane_dirty = false;   // 【261129 平面拟合积分】
    im->mesh = vfm::Mesh{};
    im->frame_count = im->fused_frames = 0;
    im->has_pose = false;
    im->frame_voxel_counts.clear();
}

void ZGAPI_PointFusion::DeleteData(float xmin, float ymin, float zmin,
                                   float xmax, float ymax, float zmax) {
    Impl* im = P(m_impl);
    // 【M1 Task 11·Follow-up I-1】GPU 引擎该接口未实现（M2 交付）——拒绝
    // 执行，不静默回退 CPU（CPU 侧遍历空 hash 后"成功无操作"是静默假象）
    if (im->gpuMode) {
        std::fprintf(stderr,
                     "[PointFusion] GPU engine: DeleteData not implemented "
                     "(M2 deliverable) -- refusing, no CPU fallback\n");
        return;
    }
    const double grid = im->opt.grid_size;
    std::vector<uint64_t> doomed;
    for (const auto& kv : im->hash.Map()) {
        int32_t x, y, z;
        vfm::UnpackKey(kv.first, x, y, z);
        const double wx = (x + 0.5) * grid, wy = (y + 0.5) * grid,
                     wz = (z + 0.5) * grid;
        if (wx >= xmin && wx <= xmax && wy >= ymin && wy <= ymax &&
            wz >= zmin && wz <= zmax)
            doomed.push_back(kv.first);
    }
    for (uint64_t k : doomed) im->hash.SoftDelete(k);  // evidenced semantics
}

int ZGAPI_PointFusion::GetFrameVoxelsCount(int frame) const {
    const Impl* im = P(const_cast<void*>(m_impl));
    if (frame < 0 || frame >= int(im->frame_voxel_counts.size())) return 0;
    return int(im->frame_voxel_counts[frame]);
}

bool ZGAPI_PointFusion::SetToNextVoxelFrame() {
    Impl* im = P(m_impl);
    if (im->view_cursor + 1 >= im->frame_voxel_counts.size()) return false;
    ++im->view_cursor;
    return true;
}

void ZGAPI_PointFusion::SetFramesFilterProportion(double v) {
    P(m_impl)->opt.filter_proportion = v;
}
void ZGAPI_PointFusion::SetFramesFilterRMS(double v) {
    P(m_impl)->opt.filter_rms = v;
}
void ZGAPI_PointFusion::SetFramesFilterStrength(double v) {
    P(m_impl)->opt.filter_strength = v;
}
