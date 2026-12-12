#pragma once
// ============================================================================
// RenderSanity.h — 渲染快照摄入防御（纯函数；渲染加固计划 P1.1）
//
// 职责：loadFromPointCloudBuffer 摄入前的四道闸——
//   版本短路（未变不重建）/ 空数据 / NaN·Inf 滤除（颜色同步）/
//   包围盒 sanity（半径越界拒绝）/ 点数预算均匀抽稀。
// 拒绝语义：一律「保留现画面」由调用方执行；本函数只做就地净化与判定。
// 依赖仅 OpenCV core 类型——无 Qt/OSG，无头环境可单测。
//
// 03 事件码表（RenderEvent；经 OSGWidget::setFaultSink 注出的轻量出口，
// app 装配桥接 EventBus/日志——03 不直接依赖 base，保持可测）：
//   0x0301 快照拒绝 / 0x0302 构建降级（保留旧景）/ 0x0303 渲染挂起 /
//   0x0304 挂起恢复 / 0x0311 帧超时抽稀 / 0x0312 降级级别变化
// ============================================================================
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>
#include "LassoMask.h"   // 261212 P12：套索多边 O(1) 掩码查表（与 collectLassoHits 同源）

#include <opencv2/core.hpp>

namespace Scanner::render {

enum class RenderEvent : int32_t {
    SnapshotRejected = 0x0301,   // 快照拒绝（版本未变/全空/全无效/尺寸不配/包围盒越界）
    BuildDegraded    = 0x0302,   // 场景构建异常（bad_alloc 等）——旧画面保留
    RenderSuspended  = 0x0303,   // 渲染帧异常，循环已挂起（UI 存活）
    RenderResumed    = 0x0304,   // 挂起恢复
    FrameOverbudget  = 0x0311,   // 帧超时自动抽稀（P2 接入）
    DegradeChanged   = 0x0312,   // 降级级别变化（含摄入截断）
};

struct IngestDecision {
    bool accept = false;         // false → 调用方丢弃本次更新，保留现画面
    bool truncated = false;      // true → 点数超预算被均匀抽稀（keptCount 条）
    size_t keptCount = 0;        // 净化/抽稀后点数
    size_t nanFiltered = 0;      // 滤除的 NaN/Inf 点数
    const char* reason = "";     // 拒绝原因（accept=true 时空串）
};

inline bool pointIsFinite(const cv::Point3f& p) {
    return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
}

/// 就地净化快照并给出摄入判定。points/colors 可被修改（滤除/抽稀后 resize）。
/// colors 为空＝无颜色语义（跳过颜色同步）；非空须与 points 等长（否则拒绝）。
inline IngestDecision sanitizeSnapshot(std::vector<cv::Point3f>& points,
                                       std::vector<cv::Vec3b>& colors,
                                       uint64_t newVersion, uint64_t lastVersion,
                                       size_t maxPoints, double maxExtentMm) {
    IngestDecision d;
    if (newVersion == lastVersion) { d.reason = "unchanged"; return d; }
    if (points.empty())            { d.reason = "empty";     return d; }

    const bool hasColors = !colors.empty();
    if (hasColors && colors.size() != points.size()) {
        d.reason = "size-mismatch";
        return d;
    }

    // NaN/Inf 滤除（就地压缩；颜色同步搬移）
    size_t w = 0;
    for (size_t i = 0; i < points.size(); ++i) {
        if (!pointIsFinite(points[i])) { ++d.nanFiltered; continue; }
        if (w != i) {
            points[w] = points[i];
            if (hasColors) colors[w] = colors[i];
        }
        ++w;
    }
    points.resize(w);
    if (hasColors) colors.resize(w);
    if (w == 0) { d.reason = "all-invalid"; return d; }

    // 包围盒 sanity：原点最远点距离（渲染系单位 mm）——越界整份拒绝
    double r2max = 0.0;
    for (const auto& p : points) {
        const double r2 = double(p.x) * p.x + double(p.y) * p.y + double(p.z) * p.z;
        if (r2 > r2max) r2max = r2;
    }
    if (std::sqrt(r2max) > maxExtentMm) { d.reason = "extent"; return d; }

    // 超预算均匀抽稀：k*w/max 索引映射——恰留 maxPoints 条、首尾保留、分布均匀
    if (w > maxPoints) {
        std::vector<cv::Point3f> kept;
        std::vector<cv::Vec3b> keptColors;
        kept.reserve(maxPoints);
        if (hasColors) keptColors.reserve(maxPoints);
        for (size_t k = 0; k < maxPoints; ++k) {
            const size_t i = (k + 1 == maxPoints)
                                 ? w - 1                       // 末点显式保留（契约：首尾都在）
                                 : static_cast<size_t>(
                                       static_cast<uint64_t>(k) * w / maxPoints);
            kept.push_back(points[i]);
            if (hasColors) keptColors.push_back(colors[i]);
        }
        points.swap(kept);
        if (hasColors) colors.swap(keptColors);
        d.truncated = true;
        w = maxPoints;
    }

    d.accept = true;
    d.keptCount = w;
    d.reason = "";
    return d;
}

// ============================================================================
// 圈选区域命中（纯几何；261206 人工选 A「圈选按区域补删未上屏的点」）
//
// 【为什么要】三维视图的显示减负会把超过 displayMaxPoints 的点隔一隐藏（真机趟 3：融合云
// 161.7 万点只显示一半），圈选删除只能命中上了屏的点；关闭会话后视图从仓库全额重载，
// 被藏起来的点全部冒出＝「删除的点又回来」。本函数把任意一批世界点（仓库全量）按
// OSGWidget::collectLassoHits **同一投影、同一多边形判定**求出圈内的点（含未上屏的），
// 交 app 令仓库同步真删。
//
// 口径（与 collectLassoHits 逐式一致）：clip = mvp·[x,y,z,1]（mvp 行主存，OSG Matrix
// 的行 r 列 c 存在 m[4r+c]）；|clip.w|≈0 跳过；clip.w<0 翻转符号（相机背后的点与已显示
// 点同一既有行为——保持一致，不在隐藏点上另立口径）；屏幕坐标 sx=(cx/cw)·vpW/2、
// sy=(cy/cw)·vpH/2（与套索点同一坐标系）；先按多边形屏幕包围盒预筛，再射线法判内外。
// depth＝−viewZ（viewGL＝GL 列向量约定的 view，行 2）——供「只删表面一层」深度过滤。
// ============================================================================
struct LassoProjection {
    double mvp[16] = {1, 0, 0, 0,  0, 1, 0, 0,  0, 0, 1, 0,  0, 0, 0, 1};   // 行主存
    double viewGL[16] = {1, 0, 0, 0,  0, 1, 0, 0,  0, 0, 1, 0,  0, 0, 0, 1};
    int vpW = 0;                  // 视口宽（物理像素）
    int vpH = 0;                  // 视口高（物理像素）
};

struct LassoScreenPoint {
    int px = 0;                   // 屏幕像素 x
    int py = 0;                   // 屏幕像素 y
    float depth = 0.f;            // −viewZ（前向为正，越小越近）
};

/// xyz：世界点交错 (n×3)；px/py：屏幕坐标多边形（≥3 点）。圈内点下标追加到 outIdx；
/// outScreen 非空时同步给出屏幕像素与深度（与 outIdx 对齐）。返回圈内点数。
inline size_t lassoSelectProjected(const std::vector<float>& xyz, const LassoProjection& proj,
                                   const std::vector<double>& px, const std::vector<double>& py,
                                   std::vector<uint32_t>& outIdx,
                                   std::vector<LassoScreenPoint>* outScreen = nullptr) {
    outIdx.clear();
    if (outScreen) outScreen->clear();
    const size_t nEdges = px.size();
    if (xyz.empty() || xyz.size() % 3 != 0 || nEdges < 3 || py.size() != nEdges) return 0;
    double minX = 1e30, minY = 1e30, maxX = -1e30, maxY = -1e30;
    for (size_t i = 0; i < nEdges; ++i) {
        if (px[i] < minX) minX = px[i];
        if (px[i] > maxX) maxX = px[i];
        if (py[i] < minY) minY = py[i];
        if (py[i] > maxY) maxY = py[i];
    }
    const double* m = proj.mvp;
    const double* v = proj.viewGL;
    const double kx = proj.vpW * 0.5, ky = proj.vpH * 0.5;
    // 261212 P12：套索 Catmull-Rom 细分后边数常达 1000~3000，逐点射线法 O(N·E) 在数百万点上
    // 卡数秒；边数 > 16 且视口有效时与 collectLassoHits 统一改走 LassoMask 栅格化 O(1) 查表
    //（+半屏平移与 collectLassoHits 居中屏幕坐标同口径）。
    const bool useMask = (nEdges > 16 && proj.vpW >= 16.0 && proj.vpH >= 16.0);
    LassoMask mask;
    if (useMask) {
        std::vector<double> mx(nEdges), my(nEdges);
        for (size_t i = 0; i < nEdges; ++i) {
            mx[i] = px[i] + kx;
            my[i] = py[i] + ky;
        }
        buildLassoMask(mx, my, static_cast<int>(proj.vpW), static_cast<int>(proj.vpH), 2, mask);
    }
    const size_t n = xyz.size() / 3;
    for (size_t i = 0; i < n; ++i) {
        const double x = xyz[3 * i], y = xyz[3 * i + 1], z = xyz[3 * i + 2];
        double cx = m[0] * x + m[1] * y + m[2] * z + m[3];
        double cy = m[4] * x + m[5] * y + m[6] * z + m[7];
        double cw = m[12] * x + m[13] * y + m[14] * z + m[15];
        if (!(std::fabs(cw) > 1e-10)) continue;        // w≈0／NaN：在奇异面上，不可判
        if (cw < 0.0) { cx = -cx; cy = -cy; cw = -cw; }
        const double sx = (cx / cw) * kx;
        const double sy = (cy / cw) * ky;
        if (!(sx >= minX && sx <= maxX && sy >= minY && sy <= maxY)) continue;
        bool inside = false;
        if (useMask) {
            inside = mask.lookup(sx + kx, sy + ky);
        } else {
            for (size_t a = 0, b = nEdges - 1; a < nEdges; b = a++) {
                if ((py[a] > sy) != (py[b] > sy) &&
                    (sx < (px[b] - px[a]) * (sy - py[a]) / (py[b] - py[a]) + px[a]))
                    inside = !inside;
            }
        }
        if (!inside) continue;
        outIdx.push_back(static_cast<uint32_t>(i));
        if (outScreen) {
            const double viewZ = v[8] * x + v[9] * y + v[10] * z + v[11];
            LassoScreenPoint s;
            s.px = static_cast<int>(sx);
            s.py = static_cast<int>(sy);
            s.depth = static_cast<float>(-viewZ);
            outScreen->push_back(s);
        }
    }
    return outIdx.size();
}

// ============================================================================
// 261211 逐帧更新的几何（套索线等）：渲染方式是否允许「原地改数据后下一帧生效」
// OSG 新建的 osg::Geometry 缺省「显示列表开、顶点缓冲关」：首帧把内容编译进显示
// 列表，之后每帧只回放；给顶点数组 dirty()、改 DrawArrays 的 count 都不会让它重编译
//（只有 dirtyGLObjects()／addPrimitiveSet 会——后者正是旧套索每加一点调用一次、
// 线才画得出的原因）。261118 沙盒改成复用指令＋标脏后线不再出现（真机 261211
//「点击后没有出现多段线」）。规则：显示列表必须关；顶点缓冲开不开不影响正确性
//（关＝每帧直接读内存里的数组，开＝数组 dirty() 后重传进显存）
// ============================================================================
struct DynamicGeomPolicy {
    bool useDisplayList = true;          // false＝不缓存，每帧按当前数据画
    bool useVertexBufferObjects = false; // true＝顶点进显存缓冲（数组 dirty() 后重传）
};

/// 套索线等逐帧更新几何应采用的渲染方式
inline DynamicGeomPolicy dynamicUpdateGeomPolicy() {
    DynamicGeomPolicy p;
    p.useDisplayList = false;
    p.useVertexBufferObjects = true;
    return p;
}

/// 实际渲染方式能否让原地修改逐帧生效（false＝改了也不显示）。
/// 与 OSG Drawable::draw 的判定同口径：只有「不用顶点缓冲 且 显示列表开」才回放缓存
constexpr bool dynamicGeomUpdatable(bool useDisplayList, bool useVertexBufferObjects) {
    return useVertexBufferObjects || !useDisplayList;
}

} // namespace Scanner::render
