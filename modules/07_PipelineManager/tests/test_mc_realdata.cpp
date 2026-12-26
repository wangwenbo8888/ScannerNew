// ============================================================================
// test_mc_realdata.cpp — 收工「TSDF 接 MC」真数据回归（261226 立）
//
// 数据：真机 261226 第 3 趟（0.1 mm 短趟）的 FrameObs checkpoint（会话终局自动落盘的
// artifacts/scan_obs_checkpoint.dat，存档在 test_data/收工TSDF接MC/ 下；不入库）。
// 找得到才跑、找不到 SKIP。也可用环境变量 JMW_MC_CKPT 指定别的 checkpoint。
//
// 为什么要有它（261226 真机暴露的两件事，合成数据都测不出）：
//   ① 收工定档的数格循环把「整帧被删空」的标志跨帧带着，有未定案圈选删除时只数到 1 帧 →
//      表建成 100 万槽 → 重放中降档两次 → 0.1 mm 档出的是 0.4 mm 网格。合成用例的删除账
//      造不出「97 帧整帧被删空」这种序列；本用例的 checkpoint 里就有。
//   ② 真机后初判「MC 网格只覆盖约两成、终版点云少 80%」是拿实时位姿下的快照比优化位姿下的
//      结果——同口径（同一份 checkpoint、真 GBA、同一套优化位姿）复核是 96%～114%。
//      本用例锁住这个比值，防止以后真回退。
//
// 用例：
//   McRealData.ProductionReplayMatchesLegacy（缺省跑）——legacy 与 mc 各走一遍生产同口径的
//       GlobalOptimObject::run，断言：两边都成形、来源正确、质量 Normal、定档没被粗化、
//       mc 终版点数是 legacy 的 0.6～1.5 倍、显示网格的顶点就是终版点云。
//   McRealData.DiagParameterSweep / DiagProductionCompareAndSave（设 JMW_MC_DIAG=1 才跑）——
//       参数对照、CPU 归因、网格落盘，只打印不断言，供以后排查用。
// ============================================================================
#include <gtest/gtest.h>

#include <opencv2/core.hpp>
#include <opencv2/core/cuda.hpp>

#include "pipelines/scan/FrameObsAccumulator.h"
#include "pipelines/globaloptim/GlobalOptimObject.h"
#include "scanning/fusion/tsdf_shell_mc_cuda/tsdf_shell_mc_cuda.h"
#include "scanning/fusion/laser_cloud_tsdf_cuda/laser_cloud_tsdf_cuda.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

namespace fs = std::filesystem;
using Scanner::pipeline::FinalCloudSource;
using Scanner::pipeline::GlobalOptimObject;

// ---------------------------------------------------------------------------
// checkpoint 定位：JMW_MC_CKPT 优先；否则从当前目录逐级向上找仓库根，看
// test_data/<主题>/<趟>/scan_obs_checkpoint.dat 与 build/bin/Release/artifacts/ 下的会话落盘
// ---------------------------------------------------------------------------
fs::path findCheckpoint() {
    if (const char* e = std::getenv("JMW_MC_CKPT"))
        if (*e && fs::exists(fs::path(e))) return fs::path(e);
    std::error_code ec;
    fs::path dir = fs::current_path(ec);
    for (int level = 0; level < 8 && !dir.empty(); ++level) {
        const fs::path td = dir / "test_data";
        if (fs::is_directory(td)) {
            std::vector<fs::path> found;
            for (const auto& topic : fs::directory_iterator(td, ec))
                if (topic.is_directory()) {
                    const fs::path direct = topic.path() / "scan_obs_checkpoint.dat";
                    if (fs::exists(direct)) found.push_back(direct);
                    for (const auto& run : fs::directory_iterator(topic.path(), ec))
                        if (run.is_directory()) {
                            const fs::path p = run.path() / "scan_obs_checkpoint.dat";
                            if (fs::exists(p)) found.push_back(p);
                        }
                }
            std::sort(found.begin(), found.end());
            if (!found.empty()) return found.front();
        }
        const fs::path live = dir / "build" / "bin" / "Release" / "artifacts" / "scan_obs_checkpoint.dat";
        if (fs::exists(live)) return live;
        const fs::path parent = dir.parent_path();
        if (parent == dir) break;
        dir = parent;
    }
    return {};
}

/// FrameObsAccumulator::loadCheckpoint 收窄字符串路径（按系统代码页解释），test_data 下的中文目录传不进去
/// → 拷到临时目录下的纯 ASCII 文件名再加载（一次性；大小相同就不重拷）。返回可直接传给算子的路径。
std::string stageCheckpoint(const fs::path& src) {
    std::error_code ec;
    const fs::path dst = fs::temp_directory_path(ec) / "jmw_mc_realdata_checkpoint.dat";
    if (!fs::exists(dst) || fs::file_size(dst) != fs::file_size(src))
        fs::copy_file(src, dst, fs::copy_options::overwrite_existing, ec);
    return dst.string();
}

// ---------------------------------------------------------------------------
// GPU 诊断用的轻量帧视图＋网格统计
// ---------------------------------------------------------------------------
struct FrameData {
    const float* xyz = nullptr;
    int n = 0;
    double R[9] = {0};
    double t[3] = {0};
};

double envDouble(const char* name, double dflt) {
    const char* e = std::getenv(name);
    return (e && *e) ? std::atof(e) : dflt;
}
int envInt(const char* name, int dflt) {
    const char* e = std::getenv(name);
    return (e && *e) ? std::atoi(e) : dflt;
}

inline void worldOf(const FrameData& f, int k, double out[3]) {
    const double x = f.xyz[3 * k], y = f.xyz[3 * k + 1], z = f.xyz[3 * k + 2];
    out[0] = f.R[0] * x + f.R[1] * y + f.R[2] * z + f.t[0];
    out[1] = f.R[3] * x + f.R[4] * y + f.R[5] * z + f.t[1];
    out[2] = f.R[6] * x + f.R[7] * y + f.R[8] * z + f.t[2];
}

// 格点键：三轴各 21 位（±2^20 格）
constexpr int64_t kBias = int64_t(1) << 20;
inline uint64_t ikey(int64_t x, int64_t y, int64_t z) {
    return (uint64_t(x + kBias) << 42) | (uint64_t(y + kBias) << 21) | uint64_t(z + kBias);
}
inline void iunpack(uint64_t k, int64_t& x, int64_t& y, int64_t& z) {
    x = int64_t((k >> 42) & 0x1FFFFF) - kBias;
    y = int64_t((k >> 21) & 0x1FFFFF) - kBias;
    z = int64_t(k & 0x1FFFFF) - kBias;
}

struct MeshStats {
    size_t inUse = 0, nv = 0, nt = 0, edges = 0, boundary = 0, nonmanifold = 0, comps = 0, small = 0;
    double area = 0.0;
    bool tableFull = false, truncated = false;
};

void meshStatsOf(const std::vector<float>& xyz, const std::vector<uint32_t>& tris, MeshStats& st) {
    st.nv = xyz.size() / 3;
    st.nt = tris.size() / 3;
    if (st.nt == 0 || st.nv == 0) return;
    for (size_t t = 0; t < st.nt; ++t) {
        const float* a = &xyz[3 * tris[3 * t]];
        const float* b = &xyz[3 * tris[3 * t + 1]];
        const float* c = &xyz[3 * tris[3 * t + 2]];
        const double ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
        const double vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
        const double nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
        st.area += 0.5 * std::sqrt(nx * nx + ny * ny + nz * nz);
    }
    std::vector<std::pair<uint32_t, uint32_t>> e;
    e.reserve(st.nt * 3);
    for (size_t t = 0; t < st.nt; ++t)
        for (int k = 0; k < 3; ++k) {
            const uint32_t a = tris[3 * t + k], b = tris[3 * t + (k + 1) % 3];
            e.emplace_back(a < b ? a : b, a < b ? b : a);
        }
    std::sort(e.begin(), e.end());
    std::vector<uint32_t> parent(st.nv);
    std::iota(parent.begin(), parent.end(), 0u);
    auto find = [&](uint32_t x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };
    for (size_t i = 0; i < e.size();) {
        size_t j = i;
        while (j < e.size() && e[j] == e[i]) ++j;
        ++st.edges;
        if (j - i == 1) ++st.boundary;
        if (j - i > 2) ++st.nonmanifold;
        const uint32_t ra = find(e[i].first), rb = find(e[i].second);
        if (ra != rb) parent[ra] = rb;
        i = j;
    }
    std::vector<uint32_t> size(st.nv, 0);
    for (uint32_t v = 0; v < st.nv; ++v) ++size[find(v)];
    for (uint32_t c : size)
        if (c > 0) {
            ++st.comps;
            if (c <= 4) ++st.small;
        }
}

size_t runDataTsdf(const std::vector<FrameData>& frames, double grid, cv::cuda::Stream& s) {
    calib::LaserCloudTsdfCUDAParams p;
    p.voxelSize = static_cast<float>(grid);
    p.slotCount = 1ull << 26;
    p.minHitFrames = 1;
    p.maxVoxelSize = static_cast<float>(grid);
    p.maxSurfacePoints = 16000000;
    calib::LaserCloudTsdfCuda op(p);
    for (const FrameData& fd : frames) {
        cv::Mat host(1, fd.n, CV_32FC3, const_cast<float*>(fd.xyz));
        cv::cuda::GpuMat dev(host);
        auto r = op.ExecuteDeferred(dev, cv::Matx33d(fd.R), cv::Vec3d(fd.t), s);
        if (r.success) r = op.Finish();
    }
    size_t n = 0;
    op.extractSurfaceCount(n, s);
    return n;
}

MeshStats runMc(const std::vector<FrameData>& frames, double grid, float trunc, float lateral, int minHits,
                cv::cuda::Stream& s, float gate = -0.5f) {
    MeshStats st;
    calib::TsdfShellMcCudaParams p;
    p.voxelSize = static_cast<float>(grid);
    p.slotCount = 1ull << 26;
    p.maxVoxelSize = static_cast<float>(grid);      // 关降档：看原始覆盖率
    p.truncFactor = trunc;
    p.lateralFactor = lateral;
    p.minHitFrames = minHits;
    p.cornerRayGateDot = gate;
    p.maxVertices = 24u << 20;
    p.maxTriangles = 36u << 20;
    calib::TsdfShellMcCuda op(p);
    for (const FrameData& fd : frames) {
        cv::Mat host(1, fd.n, CV_32FC3, const_cast<float*>(fd.xyz));
        cv::cuda::GpuMat dev(host);
        auto r = op.ExecuteDeferred(dev, cv::Matx33d(fd.R), cv::Vec3d(fd.t), s);
        if (!r.success) continue;
        r = op.Finish();
        if (r.tableFull) st.tableFull = true;
    }
    st.inUse = op.GetSlotCountInUse();
    std::vector<float> xyz;
    std::vector<uint32_t> tris;
    if (!op.extractMesh(xyz, nullptr, tris, s).success) return st;
    st.truncated = op.truncated();
    meshStatsOf(xyz, tris, st);
    return st;
}

// ---------------------------------------------------------------------------
// CPU 带模型（与算子同式；不做同面门；hits 按帧去重）
// ---------------------------------------------------------------------------
struct Node {
    uint64_t key = 0;
    float w = 0.f;
    unsigned last = 0;
    unsigned short hits = 0;
};
class NodeTable {
public:
    explicit NodeTable(size_t capPow2) : mask_(capPow2 - 1), buf_(capPow2) {}
    Node* findOrInsert(uint64_t key) {
        size_t pos = static_cast<size_t>(hash(key)) & mask_;
        for (int probe = 0; probe < 4096; ++probe) {
            Node& n = buf_[pos];
            if (n.key == key) return &n;
            if (n.key == 0) {
                n.key = key;
                ++count_;
                return &n;
            }
            pos = (pos + 1) & mask_;
        }
        return nullptr;
    }
    const Node* find(uint64_t key) const {
        size_t pos = static_cast<size_t>(hash(key)) & mask_;
        for (int probe = 0; probe < 4096; ++probe) {
            const Node& n = buf_[pos];
            if (n.key == key) return &n;
            if (n.key == 0) return nullptr;
            pos = (pos + 1) & mask_;
        }
        return nullptr;
    }
    size_t count() const { return count_; }
    template <class F>
    void forEach(F&& f) const {
        for (const Node& n : buf_)
            if (n.key) f(n);
    }
    void clear() {
        std::fill(buf_.begin(), buf_.end(), Node{});
        count_ = 0;
    }

private:
    static uint64_t hash(uint64_t k) {
        k ^= k >> 33;
        k *= 0xff51afd7ed558ccdULL;
        k ^= k >> 33;
        k *= 0xc4ceb9fe1a85ec53ULL;
        k ^= k >> 33;
        return k;
    }
    size_t mask_;
    size_t count_ = 0;
    std::vector<Node> buf_;
};

std::unordered_set<uint64_t> collectCells(const std::vector<FrameData>& frames, double grid) {
    std::unordered_set<uint64_t> cells;
    cells.reserve(1u << 24);
    for (const FrameData& fd : frames) {
        for (int k = 0; k < fd.n; ++k) {
            double w[3];
            worldOf(fd, k, w);
            cells.insert(ikey(static_cast<int64_t>(std::floor(w[0] / grid)),
                              static_cast<int64_t>(std::floor(w[1] / grid)),
                              static_cast<int64_t>(std::floor(w[2] / grid))));
        }
    }
    return cells;
}

void bandModel(const std::vector<FrameData>& frames, double grid, double truncFactor, double lateralFactor,
               NodeTable& tab) {
    tab.clear();
    const double g = grid, tau = truncFactor * g, lat = lateralFactor * g;
    const int r = static_cast<int>(std::ceil(tau / g)) + 1;
    const double win2 = tau * tau + g * g, lat2 = lat * lat;
    for (size_t f = 0; f < frames.size(); ++f) {
        const FrameData& fd = frames[f];
        const unsigned tag = static_cast<unsigned>(f) + 1u;
        for (int k = 0; k < fd.n; ++k) {
            double w[3];
            worldOf(fd, k, w);
            double u[3] = {fd.t[0] - w[0], fd.t[1] - w[1], fd.t[2] - w[2]};
            const double nl = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
            if (nl < 1e-12) continue;
            u[0] /= nl;
            u[1] /= nl;
            u[2] /= nl;
            const int c[3] = {static_cast<int>(std::floor(w[0] / g)),
                              static_cast<int>(std::floor(w[1] / g)),
                              static_cast<int>(std::floor(w[2] / g))};
            for (int dz = -r; dz <= r; ++dz)
                for (int dy = -r; dy <= r; ++dy)
                    for (int dx = -r; dx <= r; ++dx) {
                        const double o[3] = {(c[0] + dx) * g - w[0], (c[1] + dy) * g - w[1], (c[2] + dz) * g - w[2]};
                        const double d2 = o[0] * o[0] + o[1] * o[1] + o[2] * o[2];
                        if (d2 > win2) continue;
                        const double along = o[0] * u[0] + o[1] * u[1] + o[2] * u[2];
                        if (d2 - along * along > lat2) continue;
                        Node* n = tab.findOrInsert(ikey(c[0] + dx, c[1] + dy, c[2] + dz));
                        if (!n) continue;
                        float wv = static_cast<float>(-along);
                        wv = std::min(std::max(wv, static_cast<float>(-tau)), static_cast<float>(tau));
                        if (n->last != tag) {
                            n->last = tag;
                            if (n->hits < 65535) ++n->hits;
                            n->w += (wv - n->w) / static_cast<float>(n->hits);   // 以命中帧数为权的运行平均
                        } else {
                            n->w += (wv - n->w) * 0.25f;                         // 同帧多点：小步融合
                        }
                    }
        }
    }
}

struct Attr {
    size_t cells = 0, all8 = 0, all8Hits = 0, cuttable = 0;
};
Attr attribute(const std::unordered_set<uint64_t>& cells, const NodeTable& tab, int minHits) {
    Attr a;
    for (uint64_t k : cells) {
        int64_t x, y, z;
        iunpack(k, x, y, z);
        int present = 0, ok = 0, nin = 0, nout = 0;
        for (int c = 0; c < 8; ++c) {
            const Node* n = tab.find(ikey(x + (c & 1), y + ((c >> 1) & 1), z + ((c >> 2) & 1)));
            if (!n) continue;
            ++present;
            if (n->hits >= minHits) {
                ++ok;
                if (n->w < 0.f) ++nin; else ++nout;
            }
        }
        ++a.cells;
        if (present == 8) ++a.all8;
        if (ok == 8) {
            ++a.all8Hits;
            if (nin > 0 && nout > 0) ++a.cuttable;
        }
    }
    return a;
}

// 以表内每个格点为锚（立方体最小角），按算子同样的规则分类：
//   cut＝八角都在（且过命中门）并且有符号翻转（会切）；
//   incompleteFlip＝有符号翻转但缺角（角不在带里）→ 被跳过 → 网格在此开洞；
//   gatedFlip＝有符号翻转、角都在但有的角命中帧数不够 → 被跳过 → 开洞
struct AnchorAttr {
    size_t anchors = 0, cut = 0, incompleteFlip = 0, gatedFlip = 0, sameSign = 0;
};
AnchorAttr classifyAnchors(const NodeTable& tab, int minHits) {
    AnchorAttr a;
    tab.forEach([&](const Node& n) {
        int64_t x, y, z;
        iunpack(n.key, x, y, z);
        ++a.anchors;
        int present = 0, ok = 0, ninP = 0, noutP = 0, nin = 0, nout = 0;
        for (int c = 0; c < 8; ++c) {
            const Node* q = tab.find(ikey(x + (c & 1), y + ((c >> 1) & 1), z + ((c >> 2) & 1)));
            if (!q) continue;
            ++present;
            if (q->w < 0.f) ++ninP; else ++noutP;
            if (q->hits >= minHits) {
                ++ok;
                if (q->w < 0.f) ++nin; else ++nout;
            }
        }
        const bool flipP = ninP > 0 && noutP > 0;
        if (present < 8) {
            if (flipP) ++a.incompleteFlip;
            return;
        }
        if (ok == 8) {
            if (nin > 0 && nout > 0) ++a.cut; else ++a.sameSign;
        } else if (flipP) {
            ++a.gatedFlip;
        }
    });
    return a;
}

std::vector<FrameData> framesOf(const Scanner::pipeline::FrameObsAccumulator::Snapshot& snap) {
    std::vector<FrameData> frames;
    for (size_t i = 0; i < snap.obs.size(); ++i) {
        const auto& o = snap.obs[i];
        if (o.laserCacheSlot == Scanner::pipeline::FrameObs::kNoLaserSlot || o.laserCacheSlot >= snap.laserFrames.size()) continue;
        if (o.laserFuse == 0) continue;
        const auto& lf = snap.laserFrames[o.laserCacheSlot];
        FrameData fd;
        fd.xyz = lf.data();
        fd.n = static_cast<int>(lf.size() / 3);
        std::memcpy(fd.R, o.R_init, sizeof(fd.R));
        std::memcpy(fd.t, o.t_init, sizeof(fd.t));
        frames.push_back(fd);
    }
    return frames;
}

// ---------------------------------------------------------------------------
// 生产同口径：GlobalOptimObject::run（真 GBA → 优化位姿重放）
// ---------------------------------------------------------------------------
struct NullSceneFeed : Scanner::pipeline::ISceneFeed {
    void pushPostureView(const Scanner::Pose&, int, const std::vector<uint8_t>&) override {}
    void pushCloudSnapshot(Scanner::pipeline::CloudViewHandle) override {}
    void notifyFreeze(bool) override {}
};
struct NullRepo : Scanner::pipeline::ICloudRepoWriter {
    bool write(const std::string&) override { return true; }
};

struct ProdOut {
    bool success = false, normal = false;
    std::string message, reason;
    FinalCloudSource source = FinalCloudSource::None;
    size_t points = 0;
    double gridMm = 0.0;
    std::vector<float> xyz, nrm, verts;
    std::vector<uint32_t> tris;
};

// legacy＝数据 TSDF 重放出终版点云（本设计之前的行为）；mc＝TSDF＋MC（缺省）。
// savePath 非空＝把成品网格落盘（legacy＝Z6 收工网格，mc＝TSDF＋MC 网格）
// ledger 非空＝注入激光编辑删除账（复现真机第 3 趟的「未定案圈选删除」条件）
ProdOut runProduction(const std::string& ckpt, double grid, bool legacy, double bandFactor, const char* savePath,
                      const Scanner::pipeline::LaserEditLedger* ledger = nullptr) {
    ProdOut o;
    Scanner::pipeline::FrameObsAccumulator acc(0);
    if (!acc.loadCheckpoint(ckpt).success) {
        o.message = "checkpoint 读入失败: " + ckpt;
        return o;
    }
    GlobalOptimObject::Config cfg;
    cfg.laserVoxelSizeMm = static_cast<float>(grid);
    cfg.zgOrigFusionCfg.grid = grid;
    cfg.finalSourceLegacy = legacy;
    cfg.tsdfBandFactor = bandFactor;
    cfg.zgOrigFusionEnabled = savePath != nullptr;   // 落盘开关（legacy 下同时决定建不建 Z6 收工网格）
    if (savePath) {
        cfg.zgOrigFusionOutPath = savePath;
        cfg.shellMcOutPath = savePath;
    }
    GlobalOptimObject obj(cfg);
    if (ledger) obj.setLaserEditLedger(*ledger);
    NullSceneFeed sf;
    NullRepo repo;
    Scanner::pipeline::PipelineDeps deps;
    deps.sceneFeed = &sf;
    deps.cloudRepo = &repo;
    if (!obj.configure(deps).success) {
        o.message = "GlobalOptimObject 装配失败";
        return o;
    }
    Scanner::pipeline::CancelToken cancel;
    const auto res = obj.run(acc, nullptr, cancel);
    const auto& out = obj.output();
    o.success = res.success;
    o.message = res.message;
    o.normal = out.quality == Scanner::QualityFlag::Normal;
    o.reason = out.finalCloudReason;
    o.source = out.finalCloudSource;
    o.points = out.laserXyzFinal.size() / 3;
    o.gridMm = out.finalTsdfGridMm;
    o.xyz = out.laserXyzFinal;
    o.nrm = out.laserNrmFinal;
    o.verts = out.zgOrigVertsOcv;
    o.tris = out.zgOrigTrisOcv;
    return o;
}

/// 造一份「未定案圈选删除」的删除账：把第 frameIndex 帧的全部原料点（按实时位姿变到世界系）当作已删位置
/// → 该帧整帧落在删除区（真机第 3 趟：97 帧整帧被删空，触发了数格只数到 1 帧的 bug）。返回空账＝该帧不可用。
/// 注意：别的帧里落在这条激光线附近的点也会被一并排除——高冗余扫描里可达一半原料点
///（261226 第 4 趟实测 56%）；用例断言的是 mc／legacy 的比值，两边同受影响，不受此干扰
Scanner::pipeline::LaserEditLedger makeEmptiedFrameLedger(const std::string& ckpt, size_t frameIndex, float tolMm) {
    using Scanner::pipeline::FrameObs;
    using Scanner::pipeline::LaserEditLedger;
    Scanner::pipeline::FrameObsAccumulator acc(0);
    LaserEditLedger ledger;
    if (!acc.loadCheckpoint(ckpt).success) return ledger;
    const auto snap = acc.snapshot();
    size_t seen = 0;
    for (size_t i = 0; i < snap.obs.size(); ++i) {
        const auto& o = snap.obs[i];
        if (o.laserCacheSlot == FrameObs::kNoLaserSlot || o.laserCacheSlot >= snap.laserFrames.size()) continue;
        if (o.laserFuse == 0) continue;
        if (seen++ != frameIndex) continue;
        const auto& lf = snap.laserFrames[o.laserCacheSlot];
        std::vector<cv::Point3f> pos;
        for (size_t k = 0; k + 2 < lf.size(); k += 3)
            pos.emplace_back(static_cast<float>(o.R_init[0] * lf[k] + o.R_init[1] * lf[k + 1] + o.R_init[2] * lf[k + 2] + o.t_init[0]),
                             static_cast<float>(o.R_init[3] * lf[k] + o.R_init[4] * lf[k + 1] + o.R_init[5] * lf[k + 2] + o.t_init[1]),
                             static_cast<float>(o.R_init[6] * lf[k] + o.R_init[7] * lf[k + 1] + o.R_init[8] * lf[k + 2] + o.t_init[2]));
        ledger.add(pos, LaserEditLedger::kAllFrames, tolMm);
        break;
    }
    return ledger;
}

} // namespace

// ============================================================
// 缺省用例：真数据上新旧流程的生产同口径对比
// ============================================================
TEST(McRealData, ProductionReplayMatchesLegacy) {
    const fs::path ckptPath = findCheckpoint();
    if (ckptPath.empty()) GTEST_SKIP() << "找不到 checkpoint（test_data/ 下或 JMW_MC_CKPT）";
    const std::string ckpt = stageCheckpoint(ckptPath);
    ASSERT_TRUE(fs::exists(fs::path(ckpt))) << "checkpoint 暂存失败";
    const double grid = envDouble("JMW_MC_GRID", 0.1);
    const double band = envDouble("JMW_MC_BAND", 1.5);     // 缺省同 GlobalOptimObject::Config
    // 注入「第 5 帧整帧被删空」的未定案删除：数格循环若有标志跨帧残留，就只会数到前 5 帧 →
    // 表过小 → 重放中降档 → mc 终版点骤减（261226 真机第 3 趟 0.1 mm 档出 0.4 mm 网格的复现条件）
    const auto ledger = makeEmptiedFrameLedger(ckpt, 5, Scanner::pipeline::laserEditTolMm(0.5f, grid));
    ASSERT_FALSE(ledger.empty()) << "删除账没造成（第 5 帧不可用？）";
    const auto L = runProduction(ckpt, grid, true, band, nullptr, &ledger);
    const auto M = runProduction(ckpt, grid, false, band, nullptr, &ledger);
    ASSERT_TRUE(L.success) << "legacy: " << L.message;
    ASSERT_TRUE(M.success) << "mc: " << M.message;
    EXPECT_EQ(L.source, FinalCloudSource::TsdfReplay) << "legacy: " << L.reason;
    EXPECT_EQ(M.source, FinalCloudSource::McVertices) << "mc: " << M.reason;
    EXPECT_TRUE(L.reason.empty()) << L.reason;
    EXPECT_TRUE(M.reason.empty()) << M.reason;
    EXPECT_TRUE(L.normal) << "legacy 质量应 Normal";
    EXPECT_TRUE(M.normal) << "mc 质量应 Normal";
    ASSERT_GT(L.points, 0u);
    ASSERT_GT(M.points, 0u);
    // 定档没有被粗化：261226 真机第 3 趟数格 bug 时，0.1 mm 档重放中降档两次出的是 0.4 mm 网格
    EXPECT_DOUBLE_EQ(L.gridMm, grid) << "legacy 定档格长";
    EXPECT_DOUBLE_EQ(M.gridMm, grid) << "mc 定档格长";
    // 终版点数同量级（261226 实测 mc／legacy＝885,265／778,362＝114%；0.2 mm 96%、0.3 mm 108%）
    EXPECT_GE(M.points * 10, L.points * 6) << "mc 终版点不应少于 legacy 的 60%：mc " << M.points << " legacy " << L.points;
    EXPECT_LE(M.points * 2, L.points * 3) << "mc 终版点不应多于 legacy 的 150%：mc " << M.points << " legacy " << L.points;
    ASSERT_EQ(M.nrm.size(), M.points * 3) << "mc 终版视线法线与点对齐";
    ASSERT_EQ(L.nrm.size(), L.points * 3) << "legacy 终版视线法线与点对齐";
    // 收工只抽一次壳：显示网格的顶点就是终版点云
    ASSERT_EQ(M.verts.size(), M.points * 3) << "显示网格顶点＝终版点云";
    EXPECT_GT(M.tris.size(), 0u);
    EXPECT_LT(M.tris.size(), M.points * 9) << "三角索引数应为顶点数的合理倍数";
    for (uint32_t v : M.tris) ASSERT_LT(v, M.points) << "三角索引不越界";

    MeshStats st;
    meshStatsOf(M.verts, M.tris, st);
    std::printf("[mc-realdata] checkpoint=%s｜格长 %.2f mm｜legacy 终版点 %zu｜mc 终版点 %zu（%.0f%%）｜"
                "mc 网格 三角 %zu 面积 %.0f mm² 边界边 %.1f%% 连通片 %zu（≤4 顶点 %zu）\n",
                ckpt.c_str(), grid, L.points, M.points, 100.0 * static_cast<double>(M.points) / L.points,
                st.nt, st.area, st.edges ? 100.0 * st.boundary / st.edges : 0.0, st.comps, st.small);
}

// ============================================================
// 诊断用例（设 JMW_MC_DIAG=1 才跑）：只打印不断言
// ============================================================
TEST(McRealData, DiagParameterSweep) {
    if (!envInt("JMW_MC_DIAG", 0)) GTEST_SKIP() << "设 JMW_MC_DIAG=1 才跑";
    const fs::path ckptPath = findCheckpoint();
    if (ckptPath.empty()) GTEST_SKIP() << "找不到 checkpoint";
    const std::string ckpt = stageCheckpoint(ckptPath);
    const double grid = envDouble("JMW_MC_GRID", 0.1);
    const int wantCpu = envInt("JMW_MC_DIAG_CPU", 1);
    Scanner::pipeline::FrameObsAccumulator acc(0);
    ASSERT_TRUE(acc.loadCheckpoint(ckpt).success);
    const auto frames = framesOf(acc.snapshot());
    ASSERT_GT(frames.size(), 10u);
    size_t total = 0, mn = size_t(-1), mx = 0;
    std::vector<size_t> counts;
    for (const auto& fd : frames) {
        total += static_cast<size_t>(fd.n);
        mn = std::min(mn, size_t(fd.n));
        mx = std::max(mx, size_t(fd.n));
        counts.push_back(static_cast<size_t>(fd.n));
    }
    std::sort(counts.begin(), counts.end());
    std::printf("[diag] checkpoint=%s｜格长 %.3f mm｜帧 %zu｜点 %zu｜每帧点数 min %zu 中位 %zu max %zu\n", ckpt.c_str(), grid,
                frames.size(), total, mn, counts[counts.size() / 2], mx);
    {
        std::vector<double> between;
        for (size_t f = 0; f + 2 < frames.size(); f += std::max<size_t>(1, frames.size() / 25)) {
            const FrameData& a = frames[f];
            const FrameData& b = frames[f + 2];
            for (int k = 0; k < a.n; k += 25) {
                double wa[3];
                worldOf(a, k, wa);
                double best = 1e30;
                for (int m = 0; m < b.n; ++m) {
                    double wb[3];
                    worldOf(b, m, wb);
                    const double d = (wa[0] - wb[0]) * (wa[0] - wb[0]) + (wa[1] - wb[1]) * (wa[1] - wb[1]) +
                                    (wa[2] - wb[2]) * (wa[2] - wb[2]);
                    best = std::min(best, d);
                }
                between.push_back(std::sqrt(best));
            }
        }
        std::sort(between.begin(), between.end());
        if (!between.empty())
            std::printf("[diag] 隔 2 帧（同激光管）最近点距 mm：p10 %.4f 中位 %.4f p90 %.4f\n", between[between.size() / 10],
                        between[between.size() / 2], between[between.size() * 9 / 10]);
    }
    const auto cells = collectCells(frames, grid);
    std::printf("[diag] 含点格 %zu 个（≈表面格数上限；面积上限 ≈ %.0f mm²）\n", cells.size(),
                static_cast<double>(cells.size()) * grid * grid);
    cv::cuda::Stream stream;
    const size_t refPts = runDataTsdf(frames, grid, stream);
    std::printf("[diag] 参照（实时位姿）：数据 TSDF 零交叉表面点 %zu\n", refPts);

    const struct Cfg { const char* name; float trunc, lateral, gate; int hits; } base[] = {
        {"缺省 tau2.0 lat1.5 hit2", 2.0f, 1.5f, -0.5f, 2}, {"tau2.0 lat1.5 hit1", 2.0f, 1.5f, -0.5f, 1},
        {"tau2.0 lat3.0 hit2", 2.0f, 3.0f, -0.5f, 2},       {"tau2.0 lat3.0 hit1", 2.0f, 3.0f, -0.5f, 1},
        {"tau3.0 lat4.0 hit2", 3.0f, 4.0f, -0.5f, 2},       {"tau3.0 lat4.0 hit1", 3.0f, 4.0f, -0.5f, 1},
    };
    for (const auto& c : base) {
        const auto st = runMc(frames, grid, c.trunc, c.lateral, c.hits, stream, c.gate);
        std::printf("[mc] %-24s 在用槽 %9zu｜顶点 %9zu 三角 %9zu｜面积 %8.0f mm²｜边界边 %5.1f%%｜连通片 %6zu（≤4 顶点 %zu）\n",
                    c.name, st.inUse, st.nv, st.nt, st.area, st.edges ? 100.0 * st.boundary / st.edges : 0.0,
                    st.comps, st.small);
    }
    if (wantCpu) {
        NodeTable tab(1ull << 26);
        for (const auto& c : base) {
            bandModel(frames, grid, c.trunc, c.lateral, tab);
            const auto an = classifyAnchors(tab, c.hits);
            const size_t cuttable = an.cut + an.incompleteFlip + an.gatedFlip;
            std::printf("[cpu] %-24s 带内格点 %9zu｜以格点为锚：会切 %zu｜缺角被跳过 %zu（占应切 %.1f%%）｜命中门拦掉 %zu（%.1f%%）\n",
                        c.name, tab.count(), an.cut, an.incompleteFlip, cuttable ? 100.0 * an.incompleteFlip / cuttable : 0.0,
                        an.gatedFlip, cuttable ? 100.0 * an.gatedFlip / cuttable : 0.0);
        }
    }
}

TEST(McRealData, DiagProductionCompareAndSave) {
    const char* saveDir = std::getenv("JMW_MC_DIAG_SAVE");
    if (!envInt("JMW_MC_DIAG", 0) || !saveDir || !*saveDir) GTEST_SKIP() << "设 JMW_MC_DIAG=1 与 JMW_MC_DIAG_SAVE=<目录> 才跑";
    const fs::path ckptPath = findCheckpoint();
    if (ckptPath.empty()) GTEST_SKIP() << "找不到 checkpoint";
    const std::string ckpt = stageCheckpoint(ckptPath);
    std::vector<double> grids;
    if (const char* g = std::getenv("JMW_MC_DIAG_GRIDS"); g && *g) {
        std::string s(g);
        size_t pos = 0;
        while ((pos = s.find(',')) != std::string::npos) {
            grids.push_back(std::atof(s.substr(0, pos).c_str()));
            s.erase(0, pos + 1);
        }
        if (!s.empty()) grids.push_back(std::atof(s.c_str()));
    }
    if (grids.empty()) grids = {0.1, 0.2, 0.3};
    const double band = envDouble("JMW_MC_BAND", 1.5);
    for (double grid : grids) {
        const std::string tag = std::to_string(static_cast<int>(grid * 1000 + 0.5)) + "um.ply";
        for (int legacy = 1; legacy >= 0; --legacy) {
            const std::string save = std::string(saveDir) + "/" + (legacy ? "z6_" : std::string("mc_")) + tag;
            const auto o = runProduction(ckpt, grid, legacy != 0, band, save.c_str());
            ASSERT_TRUE(o.success) << o.message;
            std::unordered_set<uint64_t> fc;
            for (size_t k = 0; k + 2 < o.xyz.size(); k += 3)
                fc.insert(ikey(static_cast<int64_t>(std::floor(o.xyz[k] / grid)),
                               static_cast<int64_t>(std::floor(o.xyz[k + 1] / grid)),
                               static_cast<int64_t>(std::floor(o.xyz[k + 2] / grid))));
            std::printf("[prod] 请求 %.2fmm %s｜来源 %s｜终版点 %zu｜覆盖格 %zu（≈ %.0f mm²）｜定档格长 %.2fmm｜回退原因 %s\n", grid,
                        legacy ? "legacy" : "mc    ", Scanner::pipeline::finalCloudSourceName(o.source), o.points,
                        fc.size(), static_cast<double>(fc.size()) * grid * grid, o.gridMm,
                        o.reason.empty() ? "-" : o.reason.c_str());
            if (legacy) {   // 旧流程的终版点云另存顶点 PLY，供与两种网格同视图对比
                std::ofstream f(std::string(saveDir) + "/legacy_pts_" + tag, std::ios::binary);
                f << "ply\nformat binary_little_endian 1.0\nelement vertex " << o.points
                  << "\nproperty float x\nproperty float y\nproperty float z\nend_header\n";
                f.write(reinterpret_cast<const char*>(o.xyz.data()), static_cast<std::streamsize>(o.points * 12));
            }
            if (!o.verts.empty()) {
                MeshStats st;
                meshStatsOf(o.verts, o.tris, st);
                std::printf("[prod]   %s 网格：顶点 %zu 三角 %zu｜面积 %.0f mm²｜边界边 %.2f%%｜连通片 %zu（≤4 顶点 %zu）\n",
                            legacy ? "Z6 " : "mc ", st.nv, st.nt, st.area, st.edges ? 100.0 * st.boundary / st.edges : 0.0,
                            st.comps, st.small);
            }
        }
    }
}
