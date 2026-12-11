#pragma once
// ============================================================================
// fc_weak_map_reanchor.h — 弱地图重锚（纯逻辑：判定）
//
// 261211 真机 17:39 趟：首帧只锁进 4 个标志点，之后一个点对不上就重定位失败（需要
// ≥4 个对应，而地图只有这 4 个）；地图要长大又必须先配准成功——755 帧只成功 1 帧、
// 激光零融合、全局优化失败（失败兜底把逐帧观测摊成 747 个「标志点」）。
// 本头文件是可单测的判定；配准链（runRegistration）只做接线：条件全满足时清空地图
// 状态，让当前帧重走首帧建图。全部缺省关＝行为逐位不变。
// ============================================================================
#include <string>

#include "fc_tracking_recovery.h"

namespace Scanner::pipeline::fc {

/// 判定输入（配准线程逐帧填；全部是快照值，无副作用）
struct FcWeakMapReanchorInput {
    bool firstPoseTaken = false;           // 本会话已有过首次配准
    double secondsSinceLastSuccess = 0.0;  // 距上次成功配准的秒数
    int mapSize = 0;                       // 当前地图点数
    int curValidPts = 0;                   // 当前帧有效标志点数
    unsigned long long fusedLaserPts = 0;  // 融合云激光点数（非 0＝旧世界系已有数据）
};

/// 返回空串＝不重锚；非空＝重锚理由（日志用）。
/// 四个前提缺一不可：开关开、已有首次配准、激光零融合（旧世界系里没有丢不起的数据）、
/// 地图点数不超过上限；再加两个触发条件：距上次成功配准时长达标、当前帧足够丰富。
inline std::string fcWeakMapReanchorReason(const FcTrackingRecovery& cfg,
                                           const FcWeakMapReanchorInput& in) {
    if (!cfg.weakMapReanchor) return {};
    if (!in.firstPoseTaken) return {};
    if (in.fusedLaserPts != 0) return {};
    if (in.mapSize > cfg.weakMapMaxSize) return {};
    if (!(in.secondsSinceLastSuccess >= cfg.weakMapHoldSeconds)) return {};   // NaN 也不重锚
    if (in.curValidPts < cfg.weakMapMinValidPts) return {};
    return "弱地图重锚：距上次成功配准 " + std::to_string(in.secondsSinceLastSuccess)
         + "s｜地图 " + std::to_string(in.mapSize)
         + " 点｜当前帧有效 " + std::to_string(in.curValidPts) + " 点｜融合云 0 点";
}

} // namespace Scanner::pipeline::fc
