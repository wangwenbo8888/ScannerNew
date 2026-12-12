#pragma once
/**
 * @file LassoRegionDelete.h
 * @brief 圈选按区域补删未上屏点：隐藏点批次账本（纯逻辑；无 Qt／无 OpenCV／无 OSG，可单测）
 *
 * 261206 人工选 A。背景：三维视图的显示减负会把超过 displayMaxPoints 的点隔一隐藏
 * （真机趟 3：融合云 161.7 万点只显示一半），圈选删除只能命中上了屏的点；关闭会话后
 * 视图从仓库全额重载，被藏起来的点全部冒出＝「删除的点又回来」。
 *
 * 做法：圈选确认时，三维视图把圈内的**全量**点（含未上屏的）连同本次删除的动作号
 * （OSGWidget::deleteActionSeq——撤销账本里每个条目都记着它）成批登记；之后每次
 * 「让仓库的已删位置集＝当前有效集」时，交仓库的是
 *     视图撤销历史里的激光已删位置 ∪ 动作号仍在撤销账本里的批次位置。
 * 撤销某次圈选（Ctrl+Z）后该动作号从账本消失 → 同批隐藏点一起恢复（仓库把暂存点
 * 放回）；关闭会话／重置时撤销账本清空 → 全部批次作废（删除定案由关闭流程处理）。
 *
 * 位置一律用交错 3n 的 float（世界系 mm），与仓库全量快照同型；由 app 侧转 cv::Point3f。
 */
#include <cstddef>
#include <cstdint>
#include <vector>

namespace Scanner::app::lasso_region {

/// 一次圈选动作里被补删的圈内全量点位置
struct HiddenBatch {
    uint64_t actionSeq = 0;        // 本次圈选删除的动作号（对应视图撤销账本条目的 actionId）
    std::vector<float> positions;  // 3n 交错，世界系 mm
};

/// 登记一次圈选动作：按下标从全量点 xyz（交错 3n）里拷出位置。越界下标忽略；
/// 没有有效下标则不登记（这次圈选圈内没有全量点）
inline void registerBatch(std::vector<HiddenBatch>& batches, uint64_t actionSeq,
                          const std::vector<float>& fullXyz,
                          const std::vector<uint32_t>& indices) {
    HiddenBatch b;
    b.actionSeq = actionSeq;
    const size_t n = fullXyz.size() / 3;
    b.positions.reserve(indices.size() * 3);
    for (const uint32_t i : indices) {
        if (i >= n) continue;
        b.positions.push_back(fullXyz[3 * i]);
        b.positions.push_back(fullXyz[3 * i + 1]);
        b.positions.push_back(fullXyz[3 * i + 2]);
    }
    if (b.positions.empty()) return;
    batches.push_back(std::move(b));
}

/// 261212 登记一批直接给出的世界系位置（如纯三角面编辑期被隐藏的实时三角面顶点），
/// 与同一次圈选的 actionSeq 绑定：Ctrl+Z 撤销时随 pruneBatches 一并作废恢复。
inline void registerPositionBatch(std::vector<HiddenBatch>& batches, uint64_t actionSeq,
                                  std::vector<float> xyz) {
    const size_t validFloats = (xyz.size() / 3) * 3;
    if (validFloats == 0) return;
    xyz.resize(validFloats);
    HiddenBatch b;
    b.actionSeq = actionSeq;
    b.positions = std::move(xyz);
    batches.push_back(std::move(b));
}

/// 撤销收敛：只保留动作号仍在撤销账本里的批次（aliveActions＝视图当前全部删除动作号）。
/// 返回被作废的批次数
inline size_t pruneBatches(std::vector<HiddenBatch>& batches,
                           const std::vector<uint64_t>& aliveActions) {
    std::vector<HiddenBatch> kept;
    kept.reserve(batches.size());
    for (auto& b : batches) {
        bool alive = false;
        for (const uint64_t a : aliveActions)
            if (a == b.actionSeq) { alive = true; break; }
        if (alive) kept.push_back(std::move(b));
    }
    const size_t removed = batches.size() - kept.size();
    batches.swap(kept);
    return removed;
}

/// 交仓库的已删位置集（交错 3n）＝视图撤销历史里的激光已删位置 ∪ 仍有效的批次位置。
/// 顺序：视图在前，批次按登记序（仓库按位置建格，顺序无语义）
inline std::vector<float> unionDeletedPositions(const std::vector<float>& viewDeleted,
                                                const std::vector<HiddenBatch>& batches) {
    std::vector<float> out;
    size_t total = viewDeleted.size();
    for (const auto& b : batches) total += b.positions.size();
    out.reserve(total);
    out.insert(out.end(), viewDeleted.begin(), viewDeleted.end());
    for (const auto& b : batches)
        out.insert(out.end(), b.positions.begin(), b.positions.end());
    return out;
}

/// 交错 3n → 点数
inline size_t pointCount(const std::vector<float>& xyz) { return xyz.size() / 3; }

} // namespace Scanner::app::lasso_region
