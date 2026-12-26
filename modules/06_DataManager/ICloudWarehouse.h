#pragma once
// ============================================================================
// ICloudWarehouse.h — 点云仓库流式写口（06 定义、07 消费的窄接口）
//
// 260919 补齐 06 设计图「07/09 融合结果 —pushPointCloud→ PointCloudBuffer」的
// 正式接线：融合线程（07 FuseConsumer）直写仓库，app 层「基线锁存＋整包替换」
// UI 补丁链退役。02 以 06 PointCloudBuffer 适配实现。
//
// 语义（会话两层）：
//   beginCloudSession()              会话边界——既有内容折叠为基线前缀（跨会话
//                                    只增不减，原 UI 层基线锁存语义入仓）
//   pushSessionCloud(xyz 交错 float) 本会话融合云**累计快照**（体素去重后单调
//                                    不减——替换会话层而非追加，防重复入账）
// ============================================================================

#include <cstddef>
#include <vector>

namespace Scanner::data {

class ICloudWarehouse {
public:
    virtual ~ICloudWarehouse() = default;
    virtual void beginCloudSession() = 0;
    virtual void pushSessionCloud(const std::vector<float>& xyzInterleaved) = 0;
    /// 261018 会话层尾部追加（增量推送）：调用方保证 tail 语义（融合云追加制
    /// ——与 pushSessionCloud(全量) 等价账面；唯一实现 PointCloudBuffer）
    virtual void appendSessionCloud(const std::vector<float>& xyzTailInterleaved) = 0;
    /// 261221 会话层法线：与最近一次 pushSessionCloud/appendSessionCloud 推来的**同一批点**逐点对齐
    ///（07 FiveChainAdapter 推送后调用；唯一实现 PointCloudBuffer——按该次推送的滤除下标同步剔除）。
    /// 缺省空实现。供「会话内按法线着色」的显示路径取用（snapshotSessionNormals）
    virtual void setSessionCloudNormals(const std::vector<float>& nrmInterleaved) {}
    /// 会话基线点数（beginCloudSession 折入的既有内容量——UI「基线＋会话实时
    /// 值」拼显示用；261018 轻计数通道配套）
    virtual size_t cloudBaselineCount() const { return 0; }
    /// 261206 编辑删除定案（续采时调用——07 FiveChainAdapter::resumeRealtime）：已删点
    /// 此时已从实时融合算子里真正移除，此后不再需要按「已删位置」过滤推送。清掉仓库的
    /// 已删位置记忆与暂存点且**不放回**（与 beginCloudSession 的「记忆随会话作废」同义，
    /// 但不折基线）——之后重扫到同一位置的点可正常入仓。缺省空实现（唯一实现
    /// PointCloudBuffer）
    virtual void commitEditExclusions() {}
};

} // namespace Scanner::data
