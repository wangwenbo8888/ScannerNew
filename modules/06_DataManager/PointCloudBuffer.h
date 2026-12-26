#pragma once
// ============================================================================
// PointCloudBuffer.h — 全局点云缓冲（DataPlane）
//
// 实现 IPointCloudSink。读写锁保护，融合线程写、渲染线程并发只读。
// 版本号机制：每次写入递增 version，UI 可检测变化后再取快照。
// ============================================================================

#include "IPointCloudSink.h"
#include "ICloudWarehouse.h"   // 07 融合线程直写口（260919 正式接线）
#include <atomic>
#include <cstdint>
#include <limits>
#include <shared_mutex>

namespace Scanner::data {

// 续扫基准标志点（会话尾产物）：globalId 保真走内存通道，落盘格式只有坐标
struct MarkerRecord {
    uint32_t globalId = 0;
    cv::Point3f pos;
    cv::Vec3f normal;
};

class PointCloudBuffer : public IPointCloudSink, public ICloudWarehouse {
public:
    PointCloudBuffer();

    // IPointCloudSink
    Result pushPointCloud(const PointCloudFrame& cloud) override;
    Result getSnapshot(uint64_t& version,
                       std::vector<cv::Point3f>& points,
                       std::vector<cv::Vec3b>& colors) const override;
    int getTotalPointCount() const override;
    Result clear() override;

    // marker 通道：独立锁＋独立版本号（与点云版本分家）
    void setMarkers(const std::vector<MarkerRecord>& markers);
    void snapshotMarkers(uint64_t& version, std::vector<MarkerRecord>& out) const;

    // 整包替换（260912 激光导出口径）：一次锁内清+写——渲染节流推送的融合云是
    // 全量快照（体素去重累计），追加语义会致点重复数十次（真机 52 万点导出
    // 不可用实证）；替换语义=仓库恒等当前融合云，导出/计数皆真
    //（260919 正式写口上线后由 ICloudWarehouse 会话两层语义接管，本口保留
    //  为旧路径兼容/测试）
    Result replacePointCloud(const PointCloudFrame& cloud);

    // —— ICloudWarehouse（07 融合线程直写正式口；见 ICloudWarehouse.h）——
    void beginCloudSession() override;
    void pushSessionCloud(const std::vector<float>& xyzInterleaved) override;
    void appendSessionCloud(const std::vector<float>& xyzTailInterleaved) override;   // 261018 增量
    size_t cloudBaselineCount() const override;   // 261018 UI 实时拼值（基线＋轻计数）

    // 261121 会话法线通道（后处理定向参考——NE 符号修复口径）：与会话层点云
    // 同长（3N 交错）才有效。导入路径（file_io 六列直读）写；扫描链接法线后
    // 同口复用。begin/push/append 重建会话点集时即清（防错位）。
    // 261221：升入 ICloudWarehouse 接口（07 数据 TSDF 快照路径经接口调用；02 终版法线仍走本类）
    void setSessionCloudNormals(const std::vector<float>& nrmInterleaved) override;
    /// 快照会话法线（仅基线为空＝全量即会话层时有效；否则 false）
    bool snapshotSessionNormals(std::vector<float>& out) const;

    // —— 261205 编辑删除落库（人工裁定：扫描中途删除操作一结束即真删——之后继续扫描
    //    或直接做全局优化，导出都不得再含被删点）——
    /// 让仓库的「已删位置集」＝deletedPositions（三维视图撤销历史里的激光已删位置）：
    /// 新进集合的位置 → 仓库内 tolMm 内的点移出（暂存备撤销）；已不在集合里的（撤销）
    /// → 暂存点放回。此后每次 pushSessionCloud/appendSessionCloud 自动滤掉已删位置附近的
    /// 新点（五链融合云不做物理移除，全量推送会把被删点带回）。beginCloudSession()/
    /// clear() 清空记忆（新会话重扫的区域可正常入仓）。返回本次移出的点数；写锁内完成。
    size_t syncEditExclusions(const std::vector<cv::Point3f>& deletedPositions, float tolMm);
    /// 261213 增量追加编辑删除（正常圈选删除快路径）：只为「本次新增被删位置」建临时小表过滤
    /// 仓库剩余点，不再把历史累计千万级已删位置全量重建/排序一遍；历史位置仅追加到原始表并置脏，
    /// 待后续 pushSessionCloud/appendSessionCloud 真需要时再 O(N) 惰性建全表。
    /// 若 tolMm 大于已有容差则自动退回全量重同步，保证语义与 syncEditExclusions 严格等价。
    size_t appendEditExclusions(const std::vector<cv::Point3f>& newlyDeletedPositions, float tolMm);
    /// 261206 编辑删除定案（续采时调用）：已删点已从实时融合算子里真正移除，仓库忘掉
    /// 已删位置记忆与暂存点且不放回——此后重扫到同一位置的点可正常入仓；定案过的删除
    /// 不再可撤销。与 beginCloudSession() 的「记忆随会话作废」同义，但不折基线。
    /// 语义见 ICloudWarehouse.h
    void commitEditExclusions() override;

    // 人工按需导出（02-D5 唯一出口）：锁内拷贝后走 fileio，扩展名分派 ply/pcd/xyz
    // markers 导出 globalId 不落盘（标志点格式只有坐标），续扫基准走内存通道
    bool exportCloud(const std::string& path);
    bool exportMarkers(const std::string& path);

private:
    mutable std::shared_mutex rwlock_;
    std::vector<cv::Point3f> allPoints_;
    std::vector<cv::Vec3b>   allColors_;
    std::atomic<uint64_t>    version_{0};
    std::atomic<int>         totalPoints_{0};
    size_t cloudBaseCount_ = 0;   // 会话基线前缀长（beginCloudSession 折叠；
                                  // pushSessionCloud 覆写其后＝会话层）
    std::vector<float> sessionNormals_;   // 261121 会话法线（可选；基线为空时有效）
    // 261211 最近一次全量推送的滤点账（受 rwlock_ 保护）：推送的原始点数＋按「已删位置
    // 记忆」滤掉的下标（升序）。随后 setSessionCloudNormals 若送来推送前那一份（组数＝原始
    // 点数），按同一批下标剔除——法线与入仓的点逐点对齐（真机 261211：终版入仓滤掉 271 点
    // 后法线长度不齐，关闭会话后的显示不带着色）。push/append/begin/clear/同步删除时重置
    size_t sessionPushedCount_ = 0;
    std::vector<uint32_t> sessionPushDroppedIdx_;
    // 261213 模块 D＋提速版：扁平 CSR＋开放寻址编辑删除粗格索引（每点仅存本格 1 份，两遍 O(N)
    // 直建零 std::sort；查询按边界距离只探邻格）。支持增量追加（appendEditExclusions 只建本次小表
    // 过滤，历史位置记在 editExclRawPts_ 惰性建全表），杜绝连续圈选越删越慢
    static constexpr int64_t kEmptyExclKey = std::numeric_limits<int64_t>::min();
    struct ExclBucketRef {
        int64_t key = kEmptyExclKey;
        uint32_t begin = 0;
        uint32_t count = 0;
    };
    struct FlatExclIndex {
        std::vector<ExclBucketRef> table;
        size_t mask = 0;
        std::vector<cv::Point3f> pts;
        float cell = 2.0f;
        float invCell = 0.5f;
        float tol = 0.0f;
        float tol2 = 0.0f;
        void clear() {
            table.clear();
            mask = 0;
            pts.clear();
            cell = 2.0f;
            invCell = 0.5f;
            tol = 0.0f;
            tol2 = 0.0f;
        }
        bool empty() const noexcept { return pts.empty(); }
        void build(const std::vector<cv::Point3f>& positions, float tolMm);
        bool contains(const cv::Point3f& p) const noexcept;
    };
    FlatExclIndex editExclIndex_;
    std::vector<cv::Point3f> editExclRawPts_;
    float editExclTol_ = 0.0f;
    bool editExclDirty_ = false;
    void clearEditExcl_() {
        editExclIndex_.clear();
        editExclRawPts_.clear();
        editExclTol_ = 0.0f;
        editExclDirty_ = false;
    }
    bool hasEditExcl_() const noexcept { return !editExclRawPts_.empty() || !editExclIndex_.empty(); }
    void ensureEditExclIndex_();                                                         // 调用方持写锁
    struct EditQuarantine {
        cv::Point3f pos;
        cv::Vec3b color;
        cv::Vec3f nrm;
        bool hasColor = false;
        bool hasNrm = false;
    };
    std::vector<EditQuarantine> editQuarantine_;
    void rebuildEditExclusion(const std::vector<cv::Point3f>& positions, float tolMm);   // 调用方持写锁
    bool isEditExcluded(const cv::Point3f& p) const;                                     // 调用方持锁

    mutable std::shared_mutex markerRwlock_;
    std::vector<MarkerRecord> markers_;
    std::atomic<uint64_t>     markerVersion_{0};
};

} // namespace Scanner::data
