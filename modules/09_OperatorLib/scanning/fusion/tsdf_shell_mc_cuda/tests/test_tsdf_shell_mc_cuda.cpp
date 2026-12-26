// ============================================================================
// test_tsdf_shell_mc_cuda.cpp — 收工「TSDF 接 MC」算子单测
// 设计：docs/plans/2026-12-26-收工TSDF接MC出点云-design.md §5.8
// 计划：docs/plans/2026-12-26-收工TSDF接MC出点云-plan.md
// CUDA 不可用时整文件不编译（WITH_CUDA_TESTS＝BUILD_CUDA 的 0/1 值，故用 #if 判值）。
// ============================================================================
#include "tsdf_shell_mc_cuda.h"
#include "../tsdf_mc_tables.h"
#include <gtest/gtest.h>
#include <opencv2/core.hpp>
#include <opencv2/core/cuda.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <map>
#include <sstream>
#include <utility>
#include <vector>

#if WITH_CUDA_TESTS
namespace {
using namespace calib;

// 平面放 z=300.3（相机在原点、朝 +z 看）：格点层 300（相机侧，w=−0.3）／301（w=+0.7）之间有零交叉
constexpr float kPlaneZ = 300.3f;

TsdfShellMcCudaParams smallParams(float grid = 1.0f) {
    TsdfShellMcCudaParams p;
    p.voxelSize = grid;
    p.slotCount = 1u << 16;            // 65,536 槽，测试用小表
    p.minHitFrames = 2;
    p.maxVertices = 1u << 20;
    p.maxTriangles = 1u << 20;
    return p;
}
// 相机系平面网格（x,y∈[-6,6]，间距 step），位姿＝单位 → 世界系＝相机系
std::vector<cv::Point3f> planePts(double step) {
    std::vector<cv::Point3f> pts;
    for (double y = -6.0; y <= 6.0; y += step)
        for (double x = -6.0; x <= 6.0; x += step)
            pts.emplace_back(static_cast<float>(x), static_cast<float>(y), kPlaneZ);
    return pts;
}
// 大平面：x,y∈[0,40)，间距 1（降档/表满用例）
std::vector<cv::Point3f> bigPlanePts() {
    std::vector<cv::Point3f> pts;
    for (int y = 0; y < 40; ++y)
        for (int x = 0; x < 40; ++x)
            pts.emplace_back(static_cast<float>(x), static_cast<float>(y), kPlaneZ);
    return pts;
}
cv::cuda::GpuMat toGpu(const std::vector<cv::Point3f>& pts) {
    cv::Mat h(1, static_cast<int>(pts.size()), CV_32FC3, const_cast<cv::Point3f*>(pts.data()));
    return cv::cuda::GpuMat(h);
}
// 空流的具名引用（算子接口收 cv::cuda::Stream&，不把临时对象绑到非 const 左值引用上）
cv::cuda::Stream& ts() {
    static cv::cuda::Stream s = cv::cuda::Stream::Null();
    return s;
}
TsdfShellMcCudaResult feed(TsdfShellMcCuda& op, const std::vector<cv::Point3f>& pts,
                           const cv::Matx33d& R = cv::Matx33d::eye(), const cv::Vec3d& t = cv::Vec3d(0, 0, 0)) {
    cv::cuda::Stream s;
    cv::cuda::GpuMat dev = toGpu(pts);                // 须活到 Finish 同步之后：核在流上异步读它
    auto r = op.ExecuteDeferred(dev, R, t, s);
    EXPECT_TRUE(r.success) << r.message;
    auto f = op.Finish();
    EXPECT_TRUE(f.success) << f.message;
    return f;
}
std::vector<std::array<float, 3>> sortedXyz(const std::vector<float>& xyz) {
    std::vector<std::array<float, 3>> pts;
    for (size_t i = 0; i < xyz.size(); i += 3) pts.push_back({xyz[i], xyz[i + 1], xyz[i + 2]});
    std::sort(pts.begin(), pts.end());
    return pts;
}

// ---------------------------------------------------------------------------
// CPU 参照（与算子同公式；只在小平面上对拍用——抓原子操作与锁的错，不追求覆盖全部路径）
// ---------------------------------------------------------------------------
struct RefNode { float w = 0.f, wt = 0.f; float n[3] = {0.f, 0.f, 0.f}; int hits = 0; long long frame = -1; };
using RefKey = std::array<int, 3>;
using RefTable = std::map<RefKey, RefNode>;
constexpr int kRefCornerOff[8][3] = {
    {0, 0, 0}, {0, 1, 0}, {0, 1, 1}, {0, 0, 1}, {1, 0, 0}, {1, 1, 0}, {1, 1, 1}, {1, 0, 1}};

void refSplat(RefTable& T, const std::vector<cv::Point3f>& pts, int frameId, float grid, float tau, float lat) {
    // 与算子同式：每点的朝相机方向 u＝(相机位置−点)/模（相机在原点）——不能简化成 (0,0,−1)：
    // 离轴 6 mm 处视线倾角约 1.1°，w 与横向窗都会跟着变，顶点位置差到 0.06 mm（261226 对拍 73% 的原因）
    const int r = static_cast<int>(std::ceil(tau / grid)) + 1;
    for (const auto& p : pts) {
        const double nx = 0.0 - p.x, ny = 0.0 - p.y, nz = 0.0 - p.z;
        const double nl = std::sqrt(nx * nx + ny * ny + nz * nz);
        const float u[3] = {static_cast<float>(nx / nl), static_cast<float>(ny / nl), static_cast<float>(nz / nl)};
        const int c[3] = {static_cast<int>(std::floor(p.x / grid)), static_cast<int>(std::floor(p.y / grid)),
                          static_cast<int>(std::floor(p.z / grid))};
        for (int dz = -r; dz <= r; ++dz)
            for (int dy = -r; dy <= r; ++dy)
                for (int dx = -r; dx <= r; ++dx) {
                    const double o[3] = {(c[0] + dx) * static_cast<double>(grid) - p.x,
                                         (c[1] + dy) * static_cast<double>(grid) - p.y,
                                         (c[2] + dz) * static_cast<double>(grid) - p.z};
                    const double d2 = o[0] * o[0] + o[1] * o[1] + o[2] * o[2];
                    if (d2 > static_cast<double>(tau) * tau + static_cast<double>(grid) * grid) continue;
                    const double along = o[0] * u[0] + o[1] * u[1] + o[2] * u[2];
                    if (d2 - along * along > static_cast<double>(lat) * lat) continue;
                    float wVal = static_cast<float>(-along);
                    wVal = std::min(std::max(wVal, -tau), tau);
                    RefNode& v = T[RefKey{c[0] + dx, c[1] + dy, c[2] + dz}];
                    if (v.wt == 0.f) {
                        v.w = wVal; v.wt = 1.f;
                        v.n[0] = u[0]; v.n[1] = u[1]; v.n[2] = u[2];
                        v.hits = 1; v.frame = frameId;
                    } else if (v.n[0] * u[0] + v.n[1] * u[1] + v.n[2] * u[2] >= 0.f) {
                        const float wSum = v.wt + 1.f, a = 1.f / wSum;
                        v.w += (wVal - v.w) * a;
                        for (int k = 0; k < 3; ++k) v.n[k] += (u[k] - v.n[k]) * a;
                        v.wt = wSum;
                        if (v.frame != frameId) { v.frame = frameId; ++v.hits; }
                    }
                }
    }
}

struct RefMesh { std::vector<std::array<float, 3>> verts; std::vector<std::array<uint32_t, 3>> tris; };

RefMesh refMesh(const RefTable& T, float grid, int minHits, float minW, float gateDot) {
    RefMesh M;
    std::map<std::pair<RefKey, RefKey>, uint32_t> vid;       // 棱键（有序端点）→ 顶点号
    auto at = [&](const RefKey& k) -> const RefNode* {
        const auto it = T.find(k);
        return it == T.end() ? nullptr : &it->second;
    };
    auto unit = [](float* n) {
        const float l = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        if (l > 1e-12f) { n[0] /= l; n[1] /= l; n[2] /= l; } else { n[0] = n[1] = n[2] = 0.f; }
    };
    for (const auto& kv : T) {
        const RefNode& a = kv.second;
        if (a.wt < minW || a.hits < minHits) continue;
        float na[3] = {a.n[0], a.n[1], a.n[2]};
        unit(na);
        const bool hasNa = (na[0] != 0.f || na[1] != 0.f || na[2] != 0.f);
        RefKey cs[8]; float cw[8]; bool inside[8]; bool ok = true;
        double io[3] = {0, 0, 0}, oo[3] = {0, 0, 0}; int ni = 0, no = 0;
        for (int c = 0; c < 8 && ok; ++c) {
            cs[c] = RefKey{kv.first[0] + kRefCornerOff[c][0], kv.first[1] + kRefCornerOff[c][1],
                           kv.first[2] + kRefCornerOff[c][2]};
            const RefNode* q = at(cs[c]);
            if (!q || q->wt < minW || q->hits < minHits) { ok = false; break; }
            cw[c] = q->w;
            inside[c] = cw[c] < 0.f;
            if (c != 0 && hasNa) {
                float nb[3] = {q->n[0], q->n[1], q->n[2]};
                unit(nb);
                const bool hasNb = (nb[0] != 0.f || nb[1] != 0.f || nb[2] != 0.f);
                if (hasNb && !((nb[0] * na[0] + nb[1] * na[1] + nb[2] * na[2]) > gateDot)) { ok = false; break; }
            }
            double* acc = inside[c] ? io : oo;
            if (inside[c]) ++ni; else ++no;
            acc[0] += cs[c][0]; acc[1] += cs[c][1]; acc[2] += cs[c][2];
        }
        if (!ok || ni == 0 || no == 0) continue;
        unsigned ci = 0;
        for (int c = 0; c < 8; ++c) if (inside[c]) ci |= (1u << c);
        if (tsdfshell::kMcEdgeTable[ci] == 0u || tsdfshell::kMcEdgeTable[ci] == 0xFFu
            || tsdfshell::kMcTriTable[ci][0] == 0xFF) continue;
        const double dir[3] = {oo[0] / no - io[0] / ni, oo[1] / no - io[1] / ni, oo[2] / no - io[2] / ni};
        auto vert = [&](int e, std::array<float, 3>& q) -> uint32_t {
            const int c0 = tsdfshell::kMcEdgeCorners[e][0], c1 = tsdfshell::kMcEdgeCorners[e][1];
            const float A = cw[c0], B = cw[c1];
            float t = 0.5f;
            if (std::fabs(B - A) > 1e-12f) t = (0.f - A) / (B - A);
            t = std::min(std::max(t, 0.f), 1.f);
            for (int k = 0; k < 3; ++k)
                q[k] = (cs[c0][k] + t * static_cast<float>(cs[c1][k] - cs[c0][k])) * grid;
            const std::pair<RefKey, RefKey> key = cs[c0] < cs[c1] ? std::make_pair(cs[c0], cs[c1])
                                                                  : std::make_pair(cs[c1], cs[c0]);
            const auto it = vid.find(key);
            if (it != vid.end()) return it->second;
            const auto id = static_cast<uint32_t>(M.verts.size());
            M.verts.push_back(q);
            vid.emplace(key, id);
            return id;
        };
        for (int k = 0; k + 2 < 16 && tsdfshell::kMcTriTable[ci][k] != 0xFF; k += 3) {
            std::array<float, 3> q0{}, q1{}, q2{};
            const auto v0 = vert(tsdfshell::kMcTriTable[ci][k], q0);
            const auto v1 = vert(tsdfshell::kMcTriTable[ci][k + 1], q1);
            const auto v2 = vert(tsdfshell::kMcTriTable[ci][k + 2], q2);
            if (v0 == v1 || v1 == v2 || v0 == v2) continue;
            float l01 = 0.f, l02 = 0.f, l12 = 0.f;
            for (int k2 = 0; k2 < 3; ++k2) {
                l01 += std::fabs(q1[k2] - q0[k2]); l02 += std::fabs(q2[k2] - q0[k2]); l12 += std::fabs(q2[k2] - q1[k2]);
            }
            if (l01 < 1e-9f || l02 < 1e-9f || l12 < 1e-9f) continue;
            const float e1[3] = {q1[0] - q0[0], q1[1] - q0[1], q1[2] - q0[2]};
            const float e2[3] = {q2[0] - q0[0], q2[1] - q0[1], q2[2] - q0[2]};
            const float n[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
            const bool flip = static_cast<double>(n[0]) * dir[0] + static_cast<double>(n[1]) * dir[1]
                            + static_cast<double>(n[2]) * dir[2] > 0.0;   // 面法向朝相机侧
            if (flip) M.tris.push_back({v0, v2, v1}); else M.tris.push_back({v0, v1, v2});
        }
    }
    return M;
}

cv::Matx33d rotYawPitch(double yawDeg, double pitchDeg) {
    const double ya = yawDeg * CV_PI / 180.0, pi = pitchDeg * CV_PI / 180.0;
    const cv::Matx33d Ry(std::cos(ya), 0, std::sin(ya),  0, 1, 0,  -std::sin(ya), 0, std::cos(ya));
    const cv::Matx33d Rx(1, 0, 0,  0, std::cos(pi), -std::sin(pi),  0, std::sin(pi), std::cos(pi));
    return Ry * Rx;
}
} // namespace

// ============================================================
// 积分
// ============================================================

// 1) 带截断带积分：一个孤点写到的格点数远多于 8（τ＝2 格：横向 3×3、纵深约 4 层）；同批点第二遍不新增槽
TEST(TsdfShellMcCuda, IntegrateBandWritesMoreThanEightCorners) {
    TsdfShellMcCuda op(smallParams());
    const std::vector<cv::Point3f> one = {{0.3f, 0.3f, kPlaneZ}};
    feed(op, one);
    const size_t n1 = op.GetSlotCountInUse();
    EXPECT_GT(n1, 8u) << "带截断带：一个点写的格点数应多于 8（窄带是 8）";
    EXPECT_LE(n1, 36u) << "横向 3×3 × 纵深至多 4 层";
    const auto pts = planePts(1.0);
    feed(op, pts);
    const size_t n = op.GetSlotCountInUse();
    EXPECT_GT(n, n1);
    feed(op, pts);
    EXPECT_EQ(op.GetSlotCountInUse(), n) << "同一批点第二遍：全部命中已有格点";
}

// 2) 参数校验与 JSON 往返；缺省值＝人工裁定
TEST(TsdfShellMcCuda, ParamsValidateAndJson) {
    TsdfShellMcCudaParams p;
    EXPECT_EQ(p.minHitFrames, 2) << "人工裁定缺省 2";
    EXPECT_FLOAT_EQ(p.truncFactor, 2.0f);
    EXPECT_FLOAT_EQ(p.lateralFactor, 1.5f);
    EXPECT_FLOAT_EQ(p.cornerRayGateDot, -0.5f);
    auto q = TsdfShellMcCudaParams::fromJson(p.toJson());
    EXPECT_FLOAT_EQ(q.voxelSize, p.voxelSize);
    EXPECT_EQ(q.slotCount, p.slotCount);
    EXPECT_EQ(q.minHitFrames, p.minHitFrames);
    EXPECT_FLOAT_EQ(q.truncFactor, p.truncFactor);
    EXPECT_FLOAT_EQ(q.lateralFactor, p.lateralFactor);
    EXPECT_FLOAT_EQ(q.cornerRayGateDot, p.cornerRayGateDot);
    EXPECT_EQ(q.maxVertices, p.maxVertices);
    EXPECT_EQ(q.maxTriangles, p.maxTriangles);
    p.voxelSize = 0.f;                   EXPECT_THROW(p.validate(), std::invalid_argument);
    p = TsdfShellMcCudaParams{}; p.slotCount = 1000;                  // 非 2 的幂
    EXPECT_THROW(p.validate(), std::invalid_argument);
    p = TsdfShellMcCudaParams{}; p.truncFactor = 0.5f;   EXPECT_THROW(p.validate(), std::invalid_argument);
    p = TsdfShellMcCudaParams{}; p.minHitFrames = 0;     EXPECT_THROW(p.validate(), std::invalid_argument);
    p = TsdfShellMcCudaParams{}; p.maxVoxelSize = 0.1f;  EXPECT_THROW(p.validate(), std::invalid_argument);
    p = TsdfShellMcCudaParams{}; p.regridLoad = 1.0;     EXPECT_THROW(p.validate(), std::invalid_argument);
}

// 3) Finish 无在飞帧 → 失败且消息非空；空输入 Deferred 失败
TEST(TsdfShellMcCuda, FinishWithoutPendingFails) {
    TsdfShellMcCuda op(smallParams());
    auto f = op.Finish();
    EXPECT_FALSE(f.success);
    EXPECT_FALSE(f.message.empty());
    cv::cuda::Stream s;
    cv::cuda::GpuMat empty;
    auto r = op.ExecuteDeferred(empty, cv::Matx33d::eye(), cv::Vec3d(0, 0, 0), s);
    EXPECT_FALSE(r.success);
}

// 4) 位姿生效：同一片点平移 (100.5,0,0) 再喂 → 槽数明显增加（世界坐标不同的格点）
TEST(TsdfShellMcCuda, PoseMovesPoints) {
    TsdfShellMcCuda op(smallParams());
    const auto pts = planePts(2.0);
    feed(op, pts);
    const size_t n1 = op.GetSlotCountInUse();
    feed(op, pts, cv::Matx33d::eye(), cv::Vec3d(100.5, 0, 0));
    EXPECT_GT(op.GetSlotCountInUse(), n1 * 1.5);
}

// ============================================================
// 抽壳（经典 Marching Cubes）
// ============================================================

// 5) 平面：喂 3 帧后出网格；顶点都落在 z≈300.3（±格长/10），法线≈−z（朝相机）；不超出数据范围
TEST(TsdfShellMcCuda, ExtractMeshPlanePositionAndNormal) {
    TsdfShellMcCuda op(smallParams(1.0f));
    for (int k = 0; k < 3; ++k) feed(op, planePts(0.5));
    std::vector<float> xyz, nrm;
    std::vector<uint32_t> tris;
    auto st = op.extractMesh(xyz, &nrm, tris, ts());
    ASSERT_TRUE(st.success) << st.message;
    ASSERT_GE(xyz.size() / 3, 100u);
    ASSERT_GE(tris.size() / 3, 100u);
    EXPECT_EQ(op.vertexCount(), xyz.size() / 3);
    EXPECT_EQ(op.triangleCount(), tris.size() / 3);
    EXPECT_EQ(nrm.size(), xyz.size());
    EXPECT_FALSE(op.truncated());
    for (size_t i = 0; i < xyz.size(); i += 3) {
        EXPECT_NEAR(xyz[i + 2], kPlaneZ, 0.1f) << "z=" << xyz[i + 2];
        EXPECT_LT(nrm[i + 2], -0.95f) << "法线朝相机（−z）";
        EXPECT_NEAR(std::sqrt(nrm[i] * nrm[i] + nrm[i + 1] * nrm[i + 1] + nrm[i + 2] * nrm[i + 2]), 1.f, 1e-3);
        for (int k = 0; k < 2; ++k)
            EXPECT_LE(std::fabs(xyz[i + k]), 8.0f) << "不外推：顶点不超出数据范围";
    }
    for (uint32_t v : tris) EXPECT_LT(v, xyz.size() / 3);
}

// 6) minHitFrames：缺省 2——单帧不出顶点；两帧后出
TEST(TsdfShellMcCuda, MinHitFramesGatesSingleFrame) {
    TsdfShellMcCuda op(smallParams(1.0f));
    std::vector<float> xyz;
    std::vector<uint32_t> tris;
    feed(op, planePts(0.5));
    EXPECT_TRUE(op.extractMesh(xyz, nullptr, tris, ts()).success);
    EXPECT_TRUE(xyz.empty()) << "单帧：hits=1 < 2 不导出";
    feed(op, planePts(0.5));
    EXPECT_TRUE(op.extractMesh(xyz, nullptr, tris, ts()).success);
    EXPECT_FALSE(xyz.empty()) << "两帧后导出";
}

// 7) 帧序无关：左右两半各喂 2 遍，先后两种顺序 → 排序顶点集在 1e-2 内一致
TEST(TsdfShellMcCuda, FrameOrderIndependent) {
    auto run = [](bool reverse) {
        TsdfShellMcCuda op(smallParams(1.0f));
        std::vector<cv::Point3f> a, b;
        for (const auto& q : planePts(1.0)) (q.x < 0.f ? a : b).push_back(q);
        if (reverse) { feed(op, b); feed(op, a); feed(op, b); feed(op, a); }
        else         { feed(op, a); feed(op, b); feed(op, a); feed(op, b); }
        std::vector<float> xyz;
        std::vector<uint32_t> tris;
        EXPECT_TRUE(op.extractMesh(xyz, nullptr, tris, ts()).success);
        return sortedXyz(xyz);
    };
    const auto p1 = run(false), p2 = run(true);
    ASSERT_EQ(p1.size(), p2.size());
    for (size_t i = 0; i < p1.size(); ++i)
        for (int k = 0; k < 3; ++k) EXPECT_NEAR(p1[i][k], p2[i][k], 1e-2f) << "顶点 " << i << " 轴 " << k;
}

// 8) 八角规则：一小片点 → 只切八角全有的立方体，顶点不越过数据带（对比 Z6 对缺席角外推成面）
TEST(TsdfShellMcCuda, EightCornerRuleNoPhantomFaces) {
    TsdfShellMcCuda op(smallParams(1.0f));
    std::vector<cv::Point3f> pts;                          // 3×3、间距 0.5
    for (double y = -0.5; y <= 0.5; y += 0.5)
        for (double x = -0.5; x <= 0.5; x += 0.5)
            pts.emplace_back(static_cast<float>(x), static_cast<float>(y), kPlaneZ);
    feed(op, pts); feed(op, pts);
    std::vector<float> xyz;
    std::vector<uint32_t> tris;
    ASSERT_TRUE(op.extractMesh(xyz, nullptr, tris, ts()).success);
    EXPECT_GT(tris.size() / 3, 0u);
    for (size_t i = 0; i < xyz.size(); i += 3) {
        EXPECT_LE(std::fabs(xyz[i]), 1.5f) << "x=" << xyz[i];
        EXPECT_LE(std::fabs(xyz[i + 1]), 1.5f) << "y=" << xyz[i + 1];
        EXPECT_NEAR(xyz[i + 2], kPlaneZ, 0.5f);
    }
}

// ---- 球壳造数与统计（用例 9／9b 共用）----
// 球面：半径 20、心 (0,0,100)、间距 0.5；相机在心外 100 mm 处，按（方位角, 俯仰角）方向表摆放，每个姿态只取
// 朝向相机（n·(−f) ≥ 0.6）的点。统计：半径偏差 ≥0.6 格的顶点、法线不朝外的顶点、非流形边（被 ≠2 个三角
// 共享的无向边）。wantDiag 时把缺陷在球面上的方位分布写进 diag（仰角 15°×方位角 30° 分格）
struct SphereStats {
    size_t fedPts = 0, nv = 0, nt = 0, badR = 0, badN = 0, badEdges = 0;
    double minDr = 0.0, maxDr = 0.0;        // 全部顶点的 r−R 范围（负＝偏内）
    std::string diag;
};
SphereStats sphereRun(const std::vector<int>& yaws, const std::vector<int>& pitches,
                      float lateralFactor, float truncFactor, bool wantDiag) {
    TsdfShellMcCudaParams p = smallParams(1.0f);
    p.minHitFrames = 1;
    p.slotCount = 1u << 22;
    p.lateralFactor = lateralFactor;
    p.truncFactor = truncFactor;
    TsdfShellMcCuda op(p);
    const cv::Vec3d c0(0.0, 0.0, 100.0);
    const double R = 20.0, step = 0.5, D = 100.0;
    SphereStats s;
    for (int yaw : yaws)
        for (int pitch : pitches) {
            const cv::Matx33d Rm = rotYawPitch(yaw, pitch);
            const cv::Vec3d f = Rm * cv::Vec3d(0, 0, 1);            // 相机朝向
            const cv::Vec3d C = c0 - D * f;                         // 相机位置＝平移
            std::vector<cv::Point3f> pts;
            for (double th = 0.05; th < CV_PI - 0.05; th += step / R)
                for (double ph = 0.0; ph < 2 * CV_PI; ph += (step / R) / std::max(0.25, std::sin(th))) {
                    const cv::Vec3d n(std::sin(th) * std::cos(ph), std::sin(th) * std::sin(ph), std::cos(th));
                    if (n.dot(-f) < 0.6) continue;                  // 只取朝向相机（夹角 < 约 53°）的点
                    const cv::Vec3d q = Rm.t() * (cv::Vec3d(R * n[0], R * n[1], R * n[2]) + c0 - C);
                    pts.emplace_back(static_cast<float>(q[0]), static_cast<float>(q[1]), static_cast<float>(q[2]));
                }
            feed(op, pts, Rm, C);
            s.fedPts += pts.size();
        }
    std::vector<float> xyz, nrm;
    std::vector<uint32_t> tris;
    const auto st = op.extractMesh(xyz, &nrm, tris, ts());
    if (!st.success) {
        ADD_FAILURE() << st.message;
        return s;
    }
    s.nv = xyz.size() / 3;
    s.nt = tris.size() / 3;
    std::map<std::pair<uint32_t, uint32_t>, int> edges;
    for (size_t t = 0; t < s.nt; ++t)
        for (int k = 0; k < 3; ++k) {
            const uint32_t a = tris[3 * t + k], b = tris[3 * t + (k + 1) % 3];
            ++edges[a < b ? std::make_pair(a, b) : std::make_pair(b, a)];
        }
    for (const auto& e : edges) if (e.second != 2) ++s.badEdges;
    std::map<std::string, int> hR, hN, hE;
    auto dirKey = [](double dx, double dy, double dz) {
        const double el = std::asin(std::max(-1.0, std::min(1.0, dy))) * 180.0 / CV_PI;   // 仰角（y 轴）
        const double az = std::atan2(dx, dz) * 180.0 / CV_PI;                              // 方位角（绕 y 轴）
        char b[32];
        std::snprintf(b, sizeof(b), "el%+03d/az%+04d", static_cast<int>(std::floor(el / 15.0)) * 15,
                      static_cast<int>(std::floor(az / 30.0)) * 30);
        return std::string(b);
    };
    s.minDr = 1e9;
    s.maxDr = -1e9;
    for (size_t i = 0; i < s.nv; ++i) {
        const double dx = xyz[3 * i] - c0[0], dy = xyz[3 * i + 1] - c0[1], dz = xyz[3 * i + 2] - c0[2];
        const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
        s.minDr = std::min(s.minDr, r - R);
        s.maxDr = std::max(s.maxDr, r - R);
        if (std::fabs(r - R) >= 0.6) { ++s.badR; ++hR[dirKey(dx, dy, dz)]; }
        if (r > 1e-9 && (nrm[3 * i] * dx + nrm[3 * i + 1] * dy + nrm[3 * i + 2] * dz) / r < 0.9) {
            ++s.badN;
            ++hN[dirKey(dx, dy, dz)];
        }
    }
    if (!wantDiag) return s;
    std::ostringstream os;
    os << "顶点=" << s.nv << " 三角=" << s.nt << "｜半径超差=" << s.badR << " 法线不朝外=" << s.badN
       << " 非流形边=" << s.badEdges << "｜r−R 范围 " << std::fixed << std::setprecision(3)
       << s.minDr << " .. " << s.maxDr;
    auto hist = [&](const char* what, const std::map<std::string, int>& h) {
        os << "\n    " << what << "（" << h.size() << " 格）:";
        for (const auto& kv : h) os << " " << kv.first << "=" << kv.second;
    };
    hist("半径超差顶点方位", hR);
    hist("法线不朝外顶点方位", hN);
    for (const auto& e : edges) {
        if (e.second == 2) continue;
        double mx = 0, my = 0, mz = 0;
        for (uint32_t v : {e.first.first, e.first.second}) {
            mx += xyz[3 * v] / 2.0; my += xyz[3 * v + 1] / 2.0; mz += xyz[3 * v + 2] / 2.0;
        }
        ++hE[dirKey(mx - c0[0], my - c0[1], mz - c0[2])];
    }
    hist("非流形边中点方位", hE);
    s.diag = os.str();
    return s;
}

// 9) 球壳水密（核正确性）：40 个相机方向（方位每 45°×俯仰 5 档，入射较正对）→ 顶点半径误差 <0.6 格、
//    法线全部朝外、每条无向边恰被 2 个三角共享（水密＝相邻立方体共享棱上的顶点；变异「registerVertex
//    不去重」在此必挂）。261226 实测 0/0/0
TEST(TsdfShellMcCuda, SphereShellWatertight) {
    const auto s = sphereRun({0, 45, 90, 135, 180, 225, 270, 315}, {-60, -30, 0, 30, 60}, 1.5f, 2.0f, true);
    ASSERT_GT(s.fedPts, 10000u);
    ASSERT_GT(s.nv, 1000u);
    ASSERT_GT(s.nt, 1000u);
    EXPECT_EQ(s.badR, 0u) << "半径误差超限的顶点数\n" << s.diag;
    EXPECT_EQ(s.badN, 0u) << "法线不朝外的顶点数\n" << s.diag;
    EXPECT_EQ(s.badEdges, 0u) << "非流形边数（应为 0＝水密）\n" << s.diag;
}

// 9b)〔已知效应·261226 实测定格〕斜入射的「横向外溢」：12 个相机方向（方位每 90°×俯仰 −60/0/60）时，
//    极点处 4 台相机各以约 35° 斜看、每台的可见帽盖过极点约 23°——射线越过极点后，带的两侧（横向窗 1.5 格）
//    翘出球面，被记成「后方」（w>0）：球外多出一圈假内侧，MC 面向外鼓。这是逐点带截断带积分的固有性质
//   （沙盒 tsdf_shell_fuse 同款），不是实现错误——用例 9 证明核本身水密。本用例把量级定格；若改进算法
//   （横向窗分前后、自由空间雕刻），应随之收紧。实测：r−R +0.6..+1.3、半径超差 230/7688=3.0%、
//    法线不朝外 157/7688=2.0%、非流形边 150 条（≈0.65%）
//    参数对照（261226，同机同造数；40 个正对方向各档均 0/0/0）——
//      lateral 1.5／τ 2.0（缺省）：230／157／150，鼓 1.32 ｜ lateral 1.0／τ 2.0：60／13／49，鼓 0.77
//      lateral 0.75／τ 2.0：0／0／99，鼓 0.55 ｜ lateral 1.5／τ 1.5：203／214／313 ｜ lateral 0.75／τ 1.5：0／1／638
//    ⇒ τ 2.0 是对的（1.5 带太薄、非流形边翻倍）；横向窗是「斜入射鼓包 ↔ 稀疏处缺角出洞」的权衡旋钮，
//      缺省 1.5 取「少洞」——真机快扫若见鼓包再议是否调小（人工定，见说明与交接 §3）
TEST(TsdfShellMcCuda, SphereObliqueCapsBumpIsBounded) {
    const auto s = sphereRun({0, 90, 180, 270}, {-60, 0, 60}, 1.5f, 2.0f, true);
    ASSERT_GT(s.nv, 1000u);
    EXPECT_GE(s.minDr, -0.6) << "不向内凹\n" << s.diag;
    EXPECT_LE(s.maxDr, 1.5) << "向外鼓不超过 1.5 格\n" << s.diag;
    EXPECT_LT(s.badR * 20, s.nv) << "半径超差顶点 <5%\n" << s.diag;
    EXPECT_LT(s.badN * 20, s.nv) << "法线不朝外顶点 <5%\n" << s.diag;
    EXPECT_LT(s.badEdges * 50, s.nt * 3) << "非流形边 <2%（无向边总数≈1.5×三角数）\n" << s.diag;
}

// 10) 与 CPU 参照对拍：同一小平面喂 2 遍，CPU 按同公式重算 → 三角数相差 ≤1%+3；
//     99% 的 GPU 顶点到最近 CPU 顶点距离 < 1e-2
TEST(TsdfShellMcCuda, MatchesCpuReferenceOnSmallPlane) {
    const float grid = 1.0f, tau = 2.0f, lat = 1.5f;
    TsdfShellMcCuda op(smallParams(grid));
    const auto pts = planePts(0.5);
    feed(op, pts); feed(op, pts);
    std::vector<float> xyz;
    std::vector<uint32_t> tris;
    ASSERT_TRUE(op.extractMesh(xyz, nullptr, tris, ts()).success);
    RefTable T;
    refSplat(T, pts, 1, grid, tau, lat);
    refSplat(T, pts, 2, grid, tau, lat);
    const RefMesh ref = refMesh(T, grid, 2, 0.25f, -0.5f);
    ASSERT_GT(ref.tris.size(), 0u);
    EXPECT_NEAR(static_cast<double>(tris.size() / 3), static_cast<double>(ref.tris.size()),
                 std::max<double>(3.0, ref.tris.size() / 100.0));
    const auto g = sortedXyz(xyz);
    size_t matched = 0;
    for (const auto& p : g) {
        float best = 1e9f;
        for (const auto& q : ref.verts) {
            const float d = std::fabs(p[0] - q[0]) + std::fabs(p[1] - q[1]) + std::fabs(p[2] - q[2]);
            best = std::min(best, d);
        }
        if (best < 1e-2f) ++matched;
    }
    EXPECT_GE(matched * 100, g.size() * 99) << "对上参照的顶点比例";
}

// ============================================================
// 降档 / 表满 / 缓冲溢出
// ============================================================

// 11) 自适应降档：占用超 regridLoad → 格长×2，降档后仍出同一平面（位置误差放宽到一个粗格）
TEST(TsdfShellMcCuda, AdaptiveRegridDoublesGrid) {
    TsdfShellMcCudaParams p = smallParams(1.0f);
    p.slotCount = 1u << 12;
    p.maxVoxelSize = 4.0f;
    TsdfShellMcCuda op(p);
    auto f = feed(op, bigPlanePts());
    EXPECT_TRUE(f.regridHappened) << "在用槽 " << f.slotCountInUse;
    EXPECT_FLOAT_EQ(op.GetVoxelSize(), 2.0f);
    for (int k = 0; k < 2; ++k) feed(op, bigPlanePts());
    std::vector<float> xyz;
    std::vector<uint32_t> tris;
    ASSERT_TRUE(op.extractMesh(xyz, nullptr, tris, ts()).success);
    ASSERT_FALSE(xyz.empty());
    for (size_t i = 0; i < xyz.size(); i += 3) EXPECT_NEAR(xyz[i + 2], kPlaneZ, 2.0f);
}

// 12) 表满：关闭降档、小表喂大平面 → tableFull；在用数不超容量×95%；不崩
TEST(TsdfShellMcCuda, TableFullStopsByCumulativeInUse) {
    TsdfShellMcCudaParams p = smallParams(1.0f);
    p.slotCount = 1u << 10;
    p.maxVoxelSize = 1.0f;
    TsdfShellMcCuda op(p);
    auto f = feed(op, bigPlanePts());
    EXPECT_TRUE(f.tableFull) << "在用槽 " << f.slotCountInUse;
    EXPECT_LE(op.GetSlotCountInUse(), p.slotCount * 95u / 100u + 1u);
}

// 13) 输出缓冲溢出：maxVertices/maxTriangles 很小 → truncated=true，仍成功返回、数量不超上限
TEST(TsdfShellMcCuda, TruncatedFlagWhenBuffersOverflow) {
    TsdfShellMcCudaParams p = smallParams(1.0f);
    p.maxVertices = 16;
    p.maxTriangles = 16;
    TsdfShellMcCuda op(p);
    for (int k = 0; k < 3; ++k) feed(op, planePts(0.5));
    std::vector<float> xyz;
    std::vector<uint32_t> tris;
    ASSERT_TRUE(op.extractMesh(xyz, nullptr, tris, ts()).success);
    EXPECT_TRUE(op.truncated());
    EXPECT_LE(xyz.size() / 3, 16u);
    EXPECT_LE(tris.size() / 3, 16u);
}
#endif  // WITH_CUDA_TESTS
