// ============================================================================
// test_cloud_warehouse.cpp — 点云仓库（PointCloudBuffer）契约测试
//
// B-T4：marker 通道（续扫基准，globalId 保真）——setMarkers/snapshotMarkers
//       独立锁＋独立版本号（与点云版本分家），并发读写无死锁。
// B-T5：按需导出——exportCloud/exportMarkers 走 fileio（02-D5 唯一出口）。
// ============================================================================

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

#include "PointCloudBuffer.h"
#include "file_io.h"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

using Scanner::data::MarkerRecord;
using Scanner::data::PointCloudBuffer;
namespace fio = Scanner::data::fileio;
namespace fs = std::filesystem;

namespace {

fs::path tempFile(const char* name) {
    return fs::temp_directory_path() / name;
}

void expectMarkerEq(const MarkerRecord& got, const MarkerRecord& want) {
    EXPECT_EQ(got.globalId, want.globalId);
    EXPECT_FLOAT_EQ(got.pos.x, want.pos.x);
    EXPECT_FLOAT_EQ(got.pos.y, want.pos.y);
    EXPECT_FLOAT_EQ(got.pos.z, want.pos.z);
    EXPECT_FLOAT_EQ(got.normal[0], want.normal[0]);
    EXPECT_FLOAT_EQ(got.normal[1], want.normal[1]);
    EXPECT_FLOAT_EQ(got.normal[2], want.normal[2]);
}

} // namespace

// —— 1. marker 往返：globalId/pos/normal 全等 ——
TEST(CloudWarehouse, MarkersRoundtrip) {
    PointCloudBuffer buf;
    MarkerRecord in;
    in.globalId = 7;
    in.pos = cv::Point3f(1.f, 2.f, 3.f);
    in.normal = cv::Vec3f(0.f, 0.f, 1.f);
    buf.setMarkers({in});

    uint64_t v = 0;
    std::vector<MarkerRecord> out;
    buf.snapshotMarkers(v, out);
    ASSERT_EQ(out.size(), 1u);
    expectMarkerEq(out[0], in);
}

// —— 2. marker 版本号：未写过为 0，每次 setMarkers 递增 ——
TEST(CloudWarehouse, MarkersVersionBumps) {
    PointCloudBuffer buf;
    uint64_t v = 999;
    std::vector<MarkerRecord> out;
    buf.snapshotMarkers(v, out);
    EXPECT_EQ(v, 0u);
    EXPECT_TRUE(out.empty());

    MarkerRecord m;
    m.globalId = 1;
    m.pos = cv::Point3f(0.f, 0.f, 0.f);
    m.normal = cv::Vec3f(1.f, 0.f, 0.f);
    buf.setMarkers({m});
    buf.snapshotMarkers(v, out);
    EXPECT_EQ(v, 1u);

    buf.setMarkers({});
    buf.snapshotMarkers(v, out);
    EXPECT_EQ(v, 2u);
    EXPECT_TRUE(out.empty());
}

// —— 3. marker 通道并发读写：独立锁，~2s 无死锁无崩 ——
TEST(CloudWarehouse, ConcurrentMarkerWriteRead) {
    PointCloudBuffer buf;
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> reads{0};

    std::thread writer([&] {
        uint32_t id = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            std::vector<MarkerRecord> ms(4);
            for (auto& m : ms) {
                m.globalId = id;
                m.pos = cv::Point3f(1.f, 2.f, 3.f);
                m.normal = cv::Vec3f(0.f, 0.f, 1.f);
            }
            buf.setMarkers(ms);
            ++id;
        }
    });
    std::thread reader([&] {
        uint64_t v = 0;
        std::vector<MarkerRecord> out;
        while (!stop.load(std::memory_order_relaxed)) {
            buf.snapshotMarkers(v, out);
            reads.fetch_add(1);
        }
    });

    std::this_thread::sleep_for(std::chrono::seconds(2));
    stop.store(true);
    writer.join();
    reader.join();
    EXPECT_GT(reads.load(), 0u);
}

// —— 4. 点云按需导出：pushPointCloud → exportCloud(.ply) → fileio 读回点数一致 ——
TEST(CloudWarehouse, ExportCloudRoundtrip) {
    PointCloudBuffer buf;
    Scanner::data::PointCloudFrame frame;
    frame.points = {{1.5f, 2.5f, 3.5f}, {-4.f, 5.f, -6.f}, {0.f, 100.f, 0.25f}, {7.f, 8.f, 9.f}};
    frame.pointCount = static_cast<int>(frame.points.size());
    ASSERT_TRUE(buf.pushPointCloud(frame).success);

    auto path = tempFile("jmw_cloud_warehouse.ply").string();
    ASSERT_TRUE(buf.exportCloud(path));

    std::vector<cv::Point3f> out;
    ASSERT_TRUE(fio::importPLY(path, out));
    EXPECT_EQ(out.size(), frame.points.size());
    fs::remove(path);
}

// —— 5. 标志点按需导出：setMarkers → exportMarkers(.json) → fileio 读回数量一致 ——
TEST(CloudWarehouse, ExportMarkersRoundtrip) {
    PointCloudBuffer buf;
    std::vector<MarkerRecord> ms(3);
    for (size_t i = 0; i < ms.size(); ++i) {
        ms[i].globalId = static_cast<uint32_t>(i);
        ms[i].pos = cv::Point3f(1.f * i, 2.f * i, 3.f * i);
        ms[i].normal = cv::Vec3f(0.f, 0.f, 1.f);
    }
    buf.setMarkers(ms);

    auto path = tempFile("jmw_cloud_warehouse_markers.json").string();
    ASSERT_TRUE(buf.exportMarkers(path));

    std::vector<cv::Point3f> out;
    ASSERT_TRUE(fio::importMarkers(path, out));
    EXPECT_EQ(out.size(), ms.size());
    fs::remove(path);
}

// —— 6. 空仓库导出：返回 true（空文件），不崩 ——
TEST(CloudWarehouse, ExportEmptyOk) {
    PointCloudBuffer buf;
    auto ply = tempFile("jmw_cloud_warehouse_empty.ply").string();
    auto json = tempFile("jmw_cloud_warehouse_empty.json").string();
    EXPECT_TRUE(buf.exportCloud(ply));
    EXPECT_TRUE(buf.exportMarkers(json));
    fs::remove(ply);
    fs::remove(json);
}

// ============================================================================
// 261205 编辑删除落库（人工裁定：扫描中途删除操作一结束即真删——之后继续扫描或直接
// 做全局优化，导出都不得再含被删点）。契约见 PointCloudBuffer.h syncEditExclusions
// ============================================================================
namespace {

std::vector<float> xyzOf(std::initializer_list<cv::Point3f> pts) {
    std::vector<float> v;
    for (const auto& p : pts) { v.push_back(p.x); v.push_back(p.y); v.push_back(p.z); }
    return v;
}

std::vector<cv::Point3f> snapshotPoints(const PointCloudBuffer& buf) {
    uint64_t v = 0;
    std::vector<cv::Point3f> pts;
    std::vector<cv::Vec3b> cols;
    buf.getSnapshot(v, pts, cols);
    return pts;
}

bool hasPoint(const std::vector<cv::Point3f>& pts, const cv::Point3f& p) {
    for (const auto& q : pts)
        if (cv::norm(q - p) < 1e-3f) return true;
    return false;
}

const cv::Point3f kA(0.f, 0.f, 0.f);
const cv::Point3f kB(10.f, 0.f, 0.f);
const cv::Point3f kC(20.f, 0.f, 0.f);
const cv::Point3f kD(30.f, 0.f, 0.f);
const cv::Point3f kE(40.f, 0.f, 0.f);
constexpr float kTol = 0.5f;

} // namespace

// —— 7. 同步已删位置：仓库内对应的点被移出，其余保留 ——
TEST(CloudWarehouse, EditExclusionRemovesDeletedPoints) {
    PointCloudBuffer buf;
    buf.pushSessionCloud(xyzOf({kA, kB, kC}));
    ASSERT_EQ(buf.getTotalPointCount(), 3);
    EXPECT_EQ(buf.syncEditExclusions({kB}, kTol), 1u);
    EXPECT_EQ(buf.getTotalPointCount(), 2);
    const auto pts = snapshotPoints(buf);
    EXPECT_FALSE(hasPoint(pts, kB));
    EXPECT_TRUE(hasPoint(pts, kA));
    EXPECT_TRUE(hasPoint(pts, kC));
}

// —— 8. 之后的全量/增量推送都自动滤掉已删位置（继续扫描不会把被删点带回） ——
TEST(CloudWarehouse, EditExclusionSurvivesLaterPushes) {
    PointCloudBuffer buf;
    buf.pushSessionCloud(xyzOf({kA, kB, kC}));
    ASSERT_EQ(buf.syncEditExclusions({kB}, kTol), 1u);
    buf.pushSessionCloud(xyzOf({kA, kB, kC, kD}));     // 全量推送（融合云仍含被删点）
    EXPECT_EQ(buf.getTotalPointCount(), 3);
    buf.appendSessionCloud(xyzOf({kB, kE}));           // 增量推送
    EXPECT_EQ(buf.getTotalPointCount(), 4);
    const auto pts = snapshotPoints(buf);
    EXPECT_FALSE(hasPoint(pts, kB));
    EXPECT_TRUE(hasPoint(pts, kD));
    EXPECT_TRUE(hasPoint(pts, kE));
}

// —— 9. 撤销（已删位置集清空）：暂存点放回 ——
TEST(CloudWarehouse, EditExclusionUndoRestoresPoints) {
    PointCloudBuffer buf;
    buf.pushSessionCloud(xyzOf({kA, kB, kC}));
    ASSERT_EQ(buf.syncEditExclusions({kB}, kTol), 1u);
    EXPECT_EQ(buf.syncEditExclusions({}, kTol), 0u);
    EXPECT_EQ(buf.getTotalPointCount(), 3);
    EXPECT_TRUE(hasPoint(snapshotPoints(buf), kB));
}

// —— 9b. 261206 删除定案（续采时调用——人工报「删除后继续扫描、扫描仪没动，那一部分的
//     点扫描不出来了」）：已删点此时已从实时融合算子里真正移除，仓库忘掉已删位置记忆与
//     暂存点且不放回；此后重扫到同一位置的点可正常入仓（全量/增量都一样）；定案后再
//     同步空集（撤销语义）不得把已删点放回 ——
TEST(CloudWarehouse, CommitEditExclusionsForgetsWithoutRestore) {
    PointCloudBuffer buf;
    buf.pushSessionCloud(xyzOf({kA, kB, kC}));
    ASSERT_EQ(buf.syncEditExclusions({kB}, kTol), 1u);
    ASSERT_EQ(buf.getTotalPointCount(), 2);
    buf.commitEditExclusions();
    buf.pushSessionCloud(xyzOf({kA, kB, kC, kD}));      // 重扫后的全量推送（kB 位置是新点）
    EXPECT_EQ(buf.getTotalPointCount(), 4) << "定案后同一位置的点可正常入仓";
    EXPECT_TRUE(hasPoint(snapshotPoints(buf), kB));
    buf.appendSessionCloud(xyzOf({kE}));                 // 增量推送
    EXPECT_EQ(buf.getTotalPointCount(), 5);
    EXPECT_EQ(buf.syncEditExclusions({}, kTol), 0u) << "定案后同步空集：无点可放回";
    EXPECT_EQ(buf.getTotalPointCount(), 5);
    // 暂存点同样出账：再删 kD → 定案 → 同步空集不回来
    EXPECT_EQ(buf.syncEditExclusions({kD}, kTol), 1u);
    ASSERT_EQ(buf.getTotalPointCount(), 4);
    buf.commitEditExclusions();
    EXPECT_EQ(buf.syncEditExclusions({}, kTol), 0u);
    EXPECT_EQ(buf.getTotalPointCount(), 4) << "定案过的删除不再可撤销";
    EXPECT_FALSE(hasPoint(snapshotPoints(buf), kD));
}

// —— 10. 部分撤销：只放回不再被删的，仍在集合里的继续排除 ——
TEST(CloudWarehouse, EditExclusionPartialUndoRestoresOnlyReleased) {
    PointCloudBuffer buf;
    buf.pushSessionCloud(xyzOf({kA, kB, kC}));
    ASSERT_EQ(buf.syncEditExclusions({kB, kC}, kTol), 2u);
    buf.syncEditExclusions({kC}, kTol);
    EXPECT_EQ(buf.getTotalPointCount(), 2);
    const auto pts = snapshotPoints(buf);
    EXPECT_TRUE(hasPoint(pts, kB));
    EXPECT_FALSE(hasPoint(pts, kC));
}

// —— 11. 容差：0.5mm 内的算被删，0.6mm 的保留 ——
TEST(CloudWarehouse, EditExclusionToleranceIsHalfMm) {
    PointCloudBuffer buf;
    const cv::Point3f near(10.4f, 0.f, 0.f), far(10.6f, 0.f, 0.f);
    buf.pushSessionCloud(xyzOf({kA, kB, near, far}));
    EXPECT_EQ(buf.syncEditExclusions({kB}, kTol), 2u);   // kB 与 near(0.4mm)
    const auto pts = snapshotPoints(buf);
    EXPECT_FALSE(hasPoint(pts, near));
    EXPECT_TRUE(hasPoint(pts, far));
}

// —— 12. 跨格界的容差命中（负坐标、格界两侧）——查询只查本格，靠邻格登记 ——
TEST(CloudWarehouse, EditExclusionHitsAcrossCellBoundary) {
    PointCloudBuffer buf;
    const cv::Point3f p1(-0.3f, 1.9f, -2.2f), p2(0.2f, 2.1f, -1.9f);   // 相距 0.62mm
    const cv::Point3f q1(-0.1f, 2.0f, -2.0f), q2(0.1f, 2.3f, -1.8f);    // q1 离 p1 0.30mm；q2 离 p1 0.69mm
    buf.pushSessionCloud(xyzOf({p1, p2, q1, q2}));
    EXPECT_EQ(buf.syncEditExclusions({p1}, kTol), 2u);   // p1 与 q1
    const auto pts = snapshotPoints(buf);
    EXPECT_FALSE(hasPoint(pts, q1));
    EXPECT_TRUE(hasPoint(pts, p2));
    EXPECT_TRUE(hasPoint(pts, q2));
}

// —— 13. 新会话清空记忆：重扫到的被删位置可正常入仓 ——
TEST(CloudWarehouse, EditExclusionResetsOnNewSession) {
    PointCloudBuffer buf;
    buf.pushSessionCloud(xyzOf({kA, kB, kC}));
    ASSERT_EQ(buf.syncEditExclusions({kB}, kTol), 1u);
    buf.beginCloudSession();                              // 基线 {A,C}
    buf.pushSessionCloud(xyzOf({kA, kB}));
    EXPECT_EQ(buf.getTotalPointCount(), 4);
    EXPECT_TRUE(hasPoint(snapshotPoints(buf), kB));
}

// —— 14. 基线里的点被删：基线计数随之减，后续全量推送不误伤 ——
TEST(CloudWarehouse, EditExclusionShrinksBaselineCount) {
    PointCloudBuffer buf;
    buf.pushSessionCloud(xyzOf({kA, kB}));
    buf.beginCloudSession();                              // 基线 {A,B}
    buf.pushSessionCloud(xyzOf({kC}));
    ASSERT_EQ(buf.syncEditExclusions({kA}, kTol), 1u);
    EXPECT_EQ(buf.cloudBaselineCount(), 1u);
    buf.pushSessionCloud(xyzOf({kC, kD}));               // 截回基线（B）再写会话层
    EXPECT_EQ(buf.getTotalPointCount(), 3);
    const auto pts = snapshotPoints(buf);
    EXPECT_FALSE(hasPoint(pts, kA));
    EXPECT_TRUE(hasPoint(pts, kB));
    EXPECT_TRUE(hasPoint(pts, kC));
    EXPECT_TRUE(hasPoint(pts, kD));
}

// —— 15. 会话法线随点同步剔除，保持逐点对齐 ——
TEST(CloudWarehouse, EditExclusionKeepsSessionNormalsAligned) {
    PointCloudBuffer buf;
    buf.pushSessionCloud(xyzOf({kA, kB, kC}));
    buf.setSessionCloudNormals({1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f});   // A:+x B:+y C:+z
    ASSERT_EQ(buf.syncEditExclusions({kB}, kTol), 1u);
    std::vector<float> n;
    ASSERT_TRUE(buf.snapshotSessionNormals(n));
    ASSERT_EQ(n.size(), 6u);
    EXPECT_FLOAT_EQ(n[0], 1.f);   // A 的法线
    EXPECT_FLOAT_EQ(n[5], 1.f);   // C 的法线
}

// —— 15b. 261211 全量推送按「已删位置记忆」滤点后，随后设入的法线按同一批点对齐 ——
// 真机 261211 18:53：终版入仓 1,625,893 点，仓库按已删位置滤掉 271 点（全局优化把点挪了
// 毫米级，合法的点也会落进某个已删位置的容差内），随后设入的法线仍是 1,625,893 组——
// 长度不齐，snapshotSessionNormals 恒 false，关闭会话后的显示退回不带着色的路径（一片
// 平色）。push 记下本次滤掉的下标，setSessionCloudNormals 送来推送前那一份时按同一批剔除 ——
TEST(CloudWarehouse, SessionNormalsFollowPointsFilteredOnPush) {
    PointCloudBuffer buf;
    buf.pushSessionCloud(xyzOf({kA}));
    ASSERT_EQ(buf.syncEditExclusions({kB}, kTol), 0u);          // 记住 kB 已删（仓库里此刻没有它）
    // 终版全量推送：其中一个点落在已删位置附近（离 kB 0.3mm，容差内）
    const cv::Point3f kBNear(10.3f, 0.f, 0.f);
    buf.pushSessionCloud(xyzOf({kA, kBNear, kC, kD}));
    ASSERT_EQ(buf.getTotalPointCount(), 3);
    // 法线是推送前那一份：4 组，与调用方推送的点数一致
    buf.setSessionCloudNormals({0.f, 0.f, 1.f,    // A:+z
                                0.f, 1.f, 0.f,    // B':+y（随点一起剔除）
                                1.f, 0.f, 0.f,    // C:+x
                                0.f, 0.f, -1.f}); // D:−z
    std::vector<float> n;
    ASSERT_TRUE(buf.snapshotSessionNormals(n)) << "法线须与入仓的点逐点对齐";
    ASSERT_EQ(n.size(), 9u);
    EXPECT_FLOAT_EQ(n[2], 1.f);
    EXPECT_FLOAT_EQ(n[3], 1.f);
    EXPECT_FLOAT_EQ(n[8], -1.f);
    // 法线数已与入仓点数一致时（调用方自行对齐过）照常整份接受
    buf.setSessionCloudNormals({1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f});
    ASSERT_TRUE(buf.snapshotSessionNormals(n));
    ASSERT_EQ(n.size(), 9u);
    EXPECT_FLOAT_EQ(n[0], 1.f);
    // 没有删除记忆时：推送多少入仓多少，法线整份接受（原行为不变）
    buf.commitEditExclusions();
    buf.pushSessionCloud(xyzOf({kA, kBNear, kC}));
    buf.setSessionCloudNormals({0.f, 0.f, 1.f, 0.f, 1.f, 0.f, 1.f, 0.f, 0.f});
    ASSERT_TRUE(buf.snapshotSessionNormals(n));
    ASSERT_EQ(n.size(), 9u);
    EXPECT_FLOAT_EQ(n[4], 1.f) << "kBNear 的法线 (0,1,0) 在位";
}

// —— 16. 导出口径＝仓库口径：导出文件里没有已删点 ——
TEST(CloudWarehouse, EditExclusionExportMatchesWarehouse) {
    PointCloudBuffer buf;
    buf.pushSessionCloud(xyzOf({kA, kB, kC}));
    ASSERT_EQ(buf.syncEditExclusions({kB}, kTol), 1u);
    auto path = tempFile("jmw_cloud_warehouse_edit.ply").string();
    ASSERT_TRUE(buf.exportCloud(path));
    std::vector<cv::Point3f> out;
    ASSERT_TRUE(fio::importPLY(path, out));
    EXPECT_EQ(out.size(), 2u);
    EXPECT_FALSE(hasPoint(out, kB));
    fs::remove(path);
}

// —— 17. 重复同步同一集合：幂等（不重复移出、不丢点） ——
TEST(CloudWarehouse, EditExclusionResyncIsIdempotent) {
    PointCloudBuffer buf;
    buf.pushSessionCloud(xyzOf({kA, kB, kC}));
    ASSERT_EQ(buf.syncEditExclusions({kB}, kTol), 1u);
    EXPECT_EQ(buf.syncEditExclusions({kB}, kTol), 0u);
    EXPECT_EQ(buf.getTotalPointCount(), 2);
    EXPECT_FALSE(hasPoint(snapshotPoints(buf), kB));
}

// —— 18. 261213 模块 D：扁平编辑删除索引大批量精确筛选与撤销还原 ——
TEST(CloudWarehouse, FlatEditExclusionLargeBatchExactAndUndo) {
    PointCloudBuffer buf;
    const size_t N = 50000;
    std::vector<float> xyz;
    xyz.reserve(N * 3);
    std::vector<cv::Point3f> del;
    del.reserve(N / 2);
    for (size_t i = 0; i < N; ++i) {
        const float x = static_cast<float>(i % 250) * 1.0f;
        const float y = static_cast<float>(i / 250) * 1.0f;
        const float z = 300.0f;
        xyz.push_back(x); xyz.push_back(y); xyz.push_back(z);
        if (x < 125.0f) del.emplace_back(x + 0.1f, y - 0.1f, z);  // 距真点 0.14mm < 0.5mm
    }
    buf.pushSessionCloud(xyz);
    ASSERT_EQ(buf.getTotalPointCount(), static_cast<int>(N));
    const size_t removed = buf.syncEditExclusions(del, 0.5f);
    EXPECT_EQ(removed, N / 2);
    EXPECT_EQ(buf.getTotalPointCount(), static_cast<int>(N / 2));
    // 撤销全部删除应 100% 放回
    EXPECT_EQ(buf.syncEditExclusions({}, 0.5f), 0u);
    EXPECT_EQ(buf.getTotalPointCount(), static_cast<int>(N));
}

// —— 19. 261213 增量追加编辑删除（appendEditExclusions）：跨 2mm 格边界＋惰性全表滤波＋撤销 ——
TEST(CloudWarehouse, AppendEditExclusionsIncrementalLazyPushAndUndo) {
    PointCloudBuffer buf;
    // 特意选在 2.0mm 粗格边界两侧的点（1.95 与 2.05 跨格，距离 0.10mm < 0.5mm）
    const cv::Point3f pBoundA(1.95f, 3.98f, 5.99f);
    const cv::Point3f pDelA(2.05f, 4.02f, 6.01f);   // 跨 x/y/z 三轴格界，距 pBoundA ≈ 0.11mm
    const cv::Point3f pBoundB(20.0f, 30.0f, 40.0f);
    const cv::Point3f pKeep(100.0f, 100.0f, 100.0f);
    const std::vector<float> fullXyz = xyzOf({pBoundA, pBoundB, pKeep});
    buf.pushSessionCloud(fullXyz);
    ASSERT_EQ(buf.getTotalPointCount(), 3);

    // 第 1 次增量追加：跨格边界点 pBoundA 必须被删
    EXPECT_EQ(buf.appendEditExclusions({pDelA}, 0.5f), 1u);
    EXPECT_EQ(buf.getTotalPointCount(), 2);

    // 第 2 次增量追加：删 pBoundB
    EXPECT_EQ(buf.appendEditExclusions({pBoundB}, 0.5f), 1u);
    EXPECT_EQ(buf.getTotalPointCount(), 1);
    EXPECT_TRUE(hasPoint(snapshotPoints(buf), pKeep));

    // 后续全量推送与增量推送：触发惰性全表重建，两批已删位置必须全部继续生效
    buf.pushSessionCloud(fullXyz);
    EXPECT_EQ(buf.getTotalPointCount(), 1);
    buf.appendSessionCloud(xyzOf({pBoundA, pBoundB}));
    EXPECT_EQ(buf.getTotalPointCount(), 1);

    // 撤销第 2 批（只保留第 1 批 pDelA）：pBoundB 放回，pBoundA 仍被删
    // 先把全集放回再测：注意上面 pushSessionCloud 没改变 quarantine（里面保留着前两批）
    EXPECT_EQ(buf.syncEditExclusions({pDelA}, 0.5f), 0u);
    const auto afterUndo = snapshotPoints(buf);
    EXPECT_TRUE(hasPoint(afterUndo, pBoundB));
    EXPECT_TRUE(hasPoint(afterUndo, pKeep));
    EXPECT_FALSE(hasPoint(afterUndo, pBoundA));
}
