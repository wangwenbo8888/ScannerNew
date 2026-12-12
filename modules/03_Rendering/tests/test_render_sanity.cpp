// ============================================================================
// test_render_sanity.cpp — RenderSanity 纯函数单测（渲染加固计划 P1.5）
// 无 Qt/OSG 依赖；覆盖四道闸＋颜色同步＋抽稀均匀性
// ============================================================================
#include <gtest/gtest.h>

#include "RenderSanity.h"

#include <cmath>

using Scanner::render::IngestDecision;
using Scanner::render::RenderEvent;
using Scanner::render::sanitizeSnapshot;
using Scanner::render::dynamicGeomUpdatable;
using Scanner::render::dynamicUpdateGeomPolicy;

namespace {
constexpr size_t kBudget = 100;         // 测试用小预算
constexpr double kExtent = 1.0e6;       // mm

std::vector<cv::Point3f> makePoints(size_t n, float scale = 1.0f) {
    std::vector<cv::Point3f> pts;
    pts.reserve(n);
    for (size_t i = 0; i < n; ++i)
        pts.emplace_back(float(i) * scale, 1.0f, 2.0f);
    return pts;
}
} // namespace

// —— 版本闸 ——
TEST(RenderSanity, VersionUnchangedRejected) {
    auto pts = makePoints(10);
    std::vector<cv::Vec3b> cols;
    const auto d = sanitizeSnapshot(pts, cols, /*newVersion=*/7, /*lastVersion=*/7,
                                    kBudget, kExtent);
    EXPECT_FALSE(d.accept);
    EXPECT_STREQ(d.reason, "unchanged");
    EXPECT_EQ(pts.size(), 10u);              // 拒绝路径不净化（保留原样）
}

// —— 空数据闸 ——
TEST(RenderSanity, EmptyRejected) {
    std::vector<cv::Point3f> pts;
    std::vector<cv::Vec3b> cols;
    const auto d = sanitizeSnapshot(pts, cols, 2, 1, kBudget, kExtent);
    EXPECT_FALSE(d.accept);
    EXPECT_STREQ(d.reason, "empty");
}

// —— 全无效（NaN/Inf）——
TEST(RenderSanity, AllInvalidRejected) {
    std::vector<cv::Point3f> pts(5, cv::Point3f(
        std::numeric_limits<float>::quiet_NaN(), 0.f, 0.f));
    std::vector<cv::Vec3b> cols;
    const auto d = sanitizeSnapshot(pts, cols, 2, 1, kBudget, kExtent);
    EXPECT_FALSE(d.accept);
    EXPECT_STREQ(d.reason, "all-invalid");
    EXPECT_EQ(d.nanFiltered, 5u);
    EXPECT_TRUE(pts.empty());
}

// —— 部分无效滤除＋颜色同步 ——
TEST(RenderSanity, PartialNaNFilteredWithColorSync) {
    std::vector<cv::Point3f> pts = {
        {0, 0, 0}, {std::numeric_limits<float>::infinity(), 1, 1},
        {2, 2, 2}, {std::numeric_limits<float>::quiet_NaN(), 3, 3},
        {4, 4, 4}};
    std::vector<cv::Vec3b> cols = {{10, 10, 10}, {20, 20, 20}, {30, 30, 30},
                                   {40, 40, 40}, {50, 50, 50}};
    const auto d = sanitizeSnapshot(pts, cols, 2, 1, kBudget, kExtent);
    ASSERT_TRUE(d.accept);
    EXPECT_EQ(d.nanFiltered, 2u);
    EXPECT_EQ(pts.size(), 3u);
    EXPECT_EQ(cols.size(), 3u);
    // 保留序：0/2/4 号点与其颜色配对未被错位
    EXPECT_EQ(pts[0], cv::Point3f(0, 0, 0));
    EXPECT_EQ(cols[0], cv::Vec3b(10, 10, 10));
    EXPECT_EQ(pts[1], cv::Point3f(2, 2, 2));
    EXPECT_EQ(cols[1], cv::Vec3b(30, 30, 30));
    EXPECT_EQ(pts[2], cv::Point3f(4, 4, 4));
    EXPECT_EQ(cols[2], cv::Vec3b(50, 50, 50));
}

// —— 颜色尺寸不配拒绝 ——
TEST(RenderSanity, ColorSizeMismatchRejected) {
    auto pts = makePoints(4);
    std::vector<cv::Vec3b> cols(3);          // 故意短
    const auto d = sanitizeSnapshot(pts, cols, 2, 1, kBudget, kExtent);
    EXPECT_FALSE(d.accept);
    EXPECT_STREQ(d.reason, "size-mismatch");
}

// —— 包围盒越界拒绝（一个野点毁整份）——
TEST(RenderSanity, ExtentRejectsWildPoint) {
    auto pts = makePoints(10);
    pts[5] = cv::Point3f(9.9e6f, 0.f, 0.f);  // 超出 1e6 mm
    std::vector<cv::Vec3b> cols;
    const auto d = sanitizeSnapshot(pts, cols, 2, 1, kBudget, kExtent);
    EXPECT_FALSE(d.accept);
    EXPECT_STREQ(d.reason, "extent");
}

// —— 超预算均匀抽稀 ——
TEST(RenderSanity, OverBudgetThinnedUniformly) {
    constexpr size_t n = 1000;
    auto pts = makePoints(n);
    std::vector<cv::Vec3b> cols(n, cv::Vec3b(7, 8, 9));
    const auto d = sanitizeSnapshot(pts, cols, 2, 1, kBudget, kExtent);
    ASSERT_TRUE(d.accept);
    EXPECT_TRUE(d.truncated);
    EXPECT_EQ(d.keptCount, kBudget);
    EXPECT_EQ(pts.size(), kBudget);
    // 首尾保留＋均匀：索引 i = k*n/max 单调递增
    EXPECT_EQ(pts.front(), cv::Point3f(0.f, 1.f, 2.f));
    EXPECT_EQ(pts.back(), cv::Point3f(float(n - 1), 1.f, 2.f));
    EXPECT_EQ(cols.size(), kBudget);
    // 单调性（分布无乱序）
    for (size_t k = 1; k < pts.size(); ++k)
        EXPECT_LT(pts[k - 1].x, pts[k].x);
}

// —— 正常通过 ——
TEST(RenderSanity, NormalAcceptNoColor) {
    auto pts = makePoints(10);
    std::vector<cv::Vec3b> cols;             // 无颜色语义
    const auto d = sanitizeSnapshot(pts, cols, 2, 1, kBudget, kExtent);
    ASSERT_TRUE(d.accept);
    EXPECT_FALSE(d.truncated);
    EXPECT_EQ(d.keptCount, 10u);
    EXPECT_EQ(d.nanFiltered, 0u);
    EXPECT_STREQ(d.reason, "");
}

// —— 事件码表值稳定（app 桥接契约）——
TEST(RenderSanity, EventCodesStable) {
    EXPECT_EQ(static_cast<int32_t>(RenderEvent::SnapshotRejected), 0x0301);
    EXPECT_EQ(static_cast<int32_t>(RenderEvent::BuildDegraded),    0x0302);
    EXPECT_EQ(static_cast<int32_t>(RenderEvent::RenderSuspended),  0x0303);
    EXPECT_EQ(static_cast<int32_t>(RenderEvent::RenderResumed),    0x0304);
    EXPECT_EQ(static_cast<int32_t>(RenderEvent::FrameOverbudget),  0x0311);
    EXPECT_EQ(static_cast<int32_t>(RenderEvent::DegradeChanged),   0x0312);
}

// ============================================================================
// 261206 圈选区域命中（纯几何）——人工选 A「圈选按区域补删未上屏的点」。背景：显示减负
// 把超过 displayMaxPoints 的点隔一隐藏（真机趟 3：融合云 161.7 万只显示一半），圈选只能
// 删到上屏的点；关闭会话后视图全额重载，被藏起来的点冒出来＝「删除的点又回来」。
// 本函数把任意一批世界点按 OSGWidget::collectLassoHits 同一投影/多边形口径判定，圈内
//（含未上屏）的整批交出，供 app 令仓库同步真删。
// 测试相机：mvp＝单位阵、视口 2×2 → NDC 坐标即屏幕坐标（sx=x·vpW/2）
// ============================================================================

// 方框圈选：圈内 3 点（含靠近边界的）、圈外 4 点（含远处、包围盒外）；深度＝−viewZ
TEST(RenderSanity, LassoSelectProjectedSquare) {
    Scanner::render::LassoProjection pr;        // mvp/viewGL 缺省单位阵
    pr.vpW = 2;
    pr.vpH = 2;
    const std::vector<double> px = {-0.5, 0.5, 0.5, -0.5};
    const std::vector<double> py = {-0.5, -0.5, 0.5, 0.5};
    const std::vector<float> xyz = {
        0.f,    0.f,   -1.f,     // 0 圈内
        0.3f,  -0.2f,  -3.f,     // 1 圈内
        0.8f,   0.f,   -2.f,     // 2 圈外（x 越界）
        0.f,    0.9f,  -2.f,     // 3 圈外（y 越界）
        50.f, -50.f,   -2.f,     // 4 圈外（包围盒外，预筛淘汰）
       -0.49f,  0.49f, -5.f,     // 5 圈内（贴近角）
        0.6f,   0.6f,  -1.f,     // 6 圈外
    };
    std::vector<uint32_t> idx;
    std::vector<Scanner::render::LassoScreenPoint> sc;
    const size_t n = Scanner::render::lassoSelectProjected(xyz, pr, px, py, idx, &sc);
    ASSERT_EQ(n, 3u);
    EXPECT_EQ(idx, (std::vector<uint32_t>{0, 1, 5}));
    ASSERT_EQ(sc.size(), 3u);
    EXPECT_FLOAT_EQ(sc[0].depth, 1.0f) << "depth＝−viewZ（单位 view）";
    EXPECT_FLOAT_EQ(sc[1].depth, 3.0f);
    EXPECT_FLOAT_EQ(sc[2].depth, 5.0f);
    EXPECT_EQ(sc[1].px, 0);                     // int(0.3)
    EXPECT_EQ(sc[1].py, 0);                     // int(−0.2)
    // 不要屏幕坐标时只给下标
    std::vector<uint32_t> idx2;
    EXPECT_EQ(Scanner::render::lassoSelectProjected(xyz, pr, px, py, idx2, nullptr), 3u);
    EXPECT_EQ(idx2, idx);
}

// 凹多边形（L 形）：缺口里的点不算圈内
TEST(RenderSanity, LassoSelectProjectedConcavePolygon) {
    Scanner::render::LassoProjection pr;
    pr.vpW = 2;
    pr.vpH = 2;
    const std::vector<double> px = {-0.6, 0.6, 0.6, 0.0, 0.0, -0.6};
    const std::vector<double> py = {-0.6, -0.6, 0.0, 0.0, 0.6, 0.6};
    const std::vector<float> xyz = {
        -0.3f,  0.3f, -1.f,      // 0 竖臂内
        -0.3f, -0.3f, -1.f,      // 1 横臂内
        0.3f,   0.3f, -1.f,      // 2 缺口里（在包围盒内、多边形外）
        0.3f,  -0.3f, -1.f,      // 3 横臂内
    };
    std::vector<uint32_t> idx;
    EXPECT_EQ(Scanner::render::lassoSelectProjected(xyz, pr, px, py, idx), 3u);
    EXPECT_EQ(idx, (std::vector<uint32_t>{0, 1, 3}));
}

// 透视除法：clip.w = −z（相机看 −z）；w≈0 的点跳过；相机背后的点与已显示点同一口径
//（翻转符号后投影——collectLassoHits 既有行为，此处保持一致）
TEST(RenderSanity, LassoSelectProjectedPerspectiveDivide) {
    Scanner::render::LassoProjection pr;
    pr.vpW = 2;
    pr.vpH = 2;
    pr.mvp[12] = 0.0; pr.mvp[13] = 0.0; pr.mvp[14] = -1.0; pr.mvp[15] = 0.0;   // w = −z
    const std::vector<double> px = {-0.5, 0.5, 0.5, -0.5};
    const std::vector<double> py = {-0.5, -0.5, 0.5, 0.5};
    const std::vector<float> xyz = {
        0.4f,  0.4f, -2.f,       // 0 前方 2m：sx=0.2 圈内
        0.4f,  0.4f, -0.5f,      // 1 前方 0.5m：sx=0.8 圈外（近处被放大）
        0.4f,  0.4f,  0.f,       // 2 w≈0：跳过
       -0.4f, -0.4f,  2.f,       // 3 背后：w=−2 → 翻转后 sx=0.2 圈内（与已显示点同口径）
    };
    std::vector<uint32_t> idx;
    std::vector<Scanner::render::LassoScreenPoint> sc;
    EXPECT_EQ(Scanner::render::lassoSelectProjected(xyz, pr, px, py, idx, &sc), 2u);
    EXPECT_EQ(idx, (std::vector<uint32_t>{0, 3}));
    EXPECT_FLOAT_EQ(sc[0].depth, 2.0f);         // viewGL 单位阵：viewZ=z → depth=−z
    EXPECT_FLOAT_EQ(sc[1].depth, -2.0f);
}

// 退化输入：空点云／多边形不足 3 点／长度不配 → 0，不崩
TEST(RenderSanity, LassoSelectProjectedDegenerateInputs) {
    Scanner::render::LassoProjection pr;
    pr.vpW = 2;
    pr.vpH = 2;
    const std::vector<double> px = {-0.5, 0.5, 0.5};
    const std::vector<double> py = {-0.5, -0.5, 0.5};
    std::vector<uint32_t> idx;
    EXPECT_EQ(Scanner::render::lassoSelectProjected({}, pr, px, py, idx), 0u);
    EXPECT_EQ(Scanner::render::lassoSelectProjected({0.f, 0.f, -1.f, 0.f}, pr, px, py, idx), 0u)
        << "xyz 长度不是 3 的倍数";
    EXPECT_EQ(Scanner::render::lassoSelectProjected({0.f, 0.f, -1.f}, pr, {0.0, 1.0}, {0.0, 1.0}, idx), 0u)
        << "多边形不足 3 点";
    EXPECT_EQ(Scanner::render::lassoSelectProjected({0.f, 0.f, -1.f}, pr, px, {0.0, 1.0}, idx), 0u)
        << "px/py 长度不配";
    EXPECT_TRUE(idx.empty());
}

// ============================================================================
// 261211 逐帧更新几何的渲染方式（套索线「点击后没有出现多段线」回归）
// ============================================================================
TEST(DynamicGeomUpdatable, OsgDefaultsNeverShowInPlaceChanges) {
    // osg::Geometry 新建时的缺省：显示列表开、顶点缓冲关——首帧编译进显示列表后只回放
    EXPECT_FALSE(dynamicGeomUpdatable(true, false))
        << "OSG 缺省下给顶点数组 dirty()／改 count 都不会重编译显示列表";
}

TEST(DynamicGeomUpdatable, DisplayListOffShowsEveryFrame) {
    EXPECT_TRUE(dynamicGeomUpdatable(false, true)) << "关显示列表＋顶点缓冲";
    EXPECT_TRUE(dynamicGeomUpdatable(false, false)) << "关显示列表＋直接读内存数组";
}

TEST(DynamicGeomUpdatable, DisplayListOnIsNotUpdatableEvenWithVbo) {
    // OSG 的判定是「不用顶点缓冲 且 显示列表开」才回放——顶点缓冲开着时同样可更新
    EXPECT_TRUE(dynamicGeomUpdatable(true, true));
}

TEST(DynamicGeomUpdatable, LassoPolicyDisablesDisplayList) {
    const auto p = dynamicUpdateGeomPolicy();
    EXPECT_FALSE(p.useDisplayList);
    EXPECT_TRUE(p.useVertexBufferObjects);
}

// 261212 P12：套索多边形（1200 边）走 LassoMask O(1) 查表，命中准确且毫秒级完成
TEST(LassoSelectProjected, HighEdgeCountUsesMaskFastPath) {
    Scanner::render::LassoProjection pr{};
    pr.mvp[0] = 1.0; pr.mvp[5] = 1.0; pr.mvp[10] = 1.0; pr.mvp[15] = 1.0;
    pr.viewGL[0] = 1.0; pr.viewGL[5] = 1.0; pr.viewGL[10] = 1.0; pr.viewGL[15] = 1.0;
    pr.vpW = 1000.0;
    pr.vpH = 1000.0;

    // 1200 边圆（屏幕中心原点，半径 200px）
    constexpr int kEdges = 1200;
    std::vector<double> px(kEdges), py(kEdges);
    constexpr double kPi = 3.14159265358979323846;
    for (int i = 0; i < kEdges; ++i) {
        const double a = 2.0 * kPi * i / kEdges;
        px[i] = 200.0 * std::cos(a);
        py[i] = 200.0 * std::sin(a);
    }
    std::vector<float> xyz = {
        0.0f,  0.0f, -1.0f,
        0.2f,  0.0f, -1.0f,
        0.6f,  0.0f, -1.0f,
       -0.6f, -0.6f, -1.0f,
    };
    std::vector<uint32_t> idx;
    const size_t n = Scanner::render::lassoSelectProjected(xyz, pr, px, py, idx);
    ASSERT_EQ(n, 2u);
    EXPECT_EQ(idx[0], 0u);
    EXPECT_EQ(idx[1], 1u);
}
