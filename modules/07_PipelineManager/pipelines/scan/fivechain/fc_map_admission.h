#pragma once
// ============================================================================
// fc_map_admission.h — 标志点地图准入判定（纯函数：无 CUDA／无日志／无全局状态）
//
// 261205 晚：自 FiveChainAdapter.cpp／adoptRegistration 原样抽出，行为逐分支不变
//（399 帧回放对拍 0 行不同为准）——两条写图路径的规则收在一处、可单测：
//   · 离最近地图点 < mergeMm 且明显最近             → 并入该地图点（候选池不动）
//   · 离所有地图点 ≥ 2×mergeMm（新标志点）：
//       - 重定位（fuse）路径：首见即发号（promoteN=1；不看、不动候选池）
//       - 帧间跟踪（adoptRegistration）路径：先当候选，同一位置（kFcCandidateMergeMm 内）
//         累计观察到第 promoteN 次（env JMW_FC_PROMOTE，缺省 2）才发新号
//   · 两门之间／同时靠近两个地图点                  → 拿不准：不入图、不计候选
// 人工裁定口径不变：是不是同一个标志点只看位置——不看检出来源、不看配准路径、法线不参与。
//
// 「只闪现一帧的误检出进终版」的问题（261205 真机趟 gid=20）不在这里修：曾试过让重定位
// 路径也走候选确认，399 帧回放实测定位成功帧 303→266（前沿只被扫到一帧的真点晚一帧入图，
// 临界帧随即丢定位、级联）——与「扫描要连贯」冲突，撤销。改在全局优化输入处设门：
// FrameObsAccumulator::setMinObsPerMarker（全程被观测 <2 帧的标志点不进终版）。
//
// 已知问题（261205 读码发现，只报告未改）：转正后的候选条目不清出池；经重定位路径发号的
// 候选也不清出（被超员清理按 count<2 带走）。于是帧间跟踪路径每转正一个点，池里就多一条
// 常驻条目——累计 4 条后，任何新候选在当次收编末尾即被超员清理清掉，此后帧间跟踪路径
// 的新点实际无法再转正入图（只能等重定位路径首见即发号）。改动它会让发号时序变化，需单独验证。
// ============================================================================
#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <vector>

#include <opencv2/core.hpp>

namespace Scanner::pipeline::fc {

/// 地图身份合并半径缺省值 mm（可配：config fivechain_operators.json 的 map_identity.mergeRadiusMm）
constexpr double kFcMapMergeDefaultMm = 10.0;
/// 候选匹配半径 mm：同一新点的两次观测世界位置在此之内才算「又看到了它」
constexpr double kFcCandidateMergeMm = 2.0;
/// 候选池条目上限：超过时清掉只被看到 1 次的候选
constexpr size_t kFcCandidateMaxIdle = 4;

/// 地图身份判定（只看位置）。返回 ≥0＝并入该地图下标；-1＝离所有地图点都远，是新标志点；
/// -2＝拿不准（合并半径与新建下限之间，或同时靠近两个地图点），本帧不入图、不发号。
/// d1/d2 带回离最近／次近地图点的距离（mm；地图不足两个点时为 1e30）。
inline int fcMapIdentity(const std::vector<cv::Point3d>& lib, const cv::Point3d& p,
                         double mergeMm, double& d1, double& d2) {
    d1 = 1e30;
    d2 = 1e30;
    int nearest = -1;
    for (size_t k = 0; k < lib.size(); ++k) {
        const double d = cv::norm(lib[k] - p);
        if (d < d1) {
            d2 = d1;
            d1 = d;
            nearest = static_cast<int>(k);
        } else if (d < d2) {
            d2 = d;
        }
    }
    if (nearest < 0) return -1;                                    // 地图为空
    if (d1 >= 2.0 * mergeMm) return -1;                            // 离所有点都远：新标志点
    if (d1 < mergeMm && d1 <= 0.5 * d2) return nearest;             // 明显最近且在合并半径内：同一个点
    return -2;                                                     // 两门之间，或同时靠近两个点
}

/// 帧间跟踪路径新点转正所需观测次数：env JMW_FC_PROMOTE（缺省 2，最小 2）
inline int fcPromoteThreshold() {
    static const int kN = [] {
        const char* e = getenv("JMW_FC_PROMOTE");
        return (e != nullptr && e[0] != '\0') ? std::max(2, atoi(e)) : 2;
    }();
    return kN;
}

/// 候选池条目：一个「离所有地图点都远、还没攒够观测次数」的新点
struct FcCandidate {
    cv::Point3d position;             // 最新一次观测的世界位置
    cv::Vec3d normal;                 // 最新一次观测的法线
    int count = 1;                    // 同位置累计观测次数
    long long firstFrame = -1;        // 首见帧号（诊断）
    long long lastFrame = -1;         // 最近一次观测帧号（诊断）
};

enum class FcAdmit {
    MergeExisting,   // 并入已有地图点（result.mapIndex）
    Mint,            // 新标志点：发新号（首见即发号模式，或候选已累计到 promoteN 次）
    Candidate,       // 新标志点尚未攒够次数：不入图、不发号（调用方按无编号处理）
    Ambiguous        // 拿不准：不入图、不计候选（调用方按无编号处理）
};

struct FcAdmitResult {
    FcAdmit action = FcAdmit::Ambiguous;
    int mapIndex = -1;          // MergeExisting：地图下标
    double d1 = 0.0;            // 离最近地图点距离 mm
    double d2 = 0.0;            // 离次近地图点距离 mm
    int count = 0;              // Candidate／Mint：该候选累计观测次数
    long long firstFrame = -1;  // Candidate／Mint：候选首见帧号
};

/// 准入判定（两条写图路径共用）。一次「当前帧某检出」的世界位置 → 该怎么处置。
/// 只改 pool，不改 map（入图由调用方按返回值执行）。frame＝单调递增的帧号（诊断）。
/// promoteN＝新点转正所需观测次数：1＝首见即发号（重定位路径；不看、不动候选池）；
/// ≥2＝候选确认（帧间跟踪路径）。
inline FcAdmitResult fcAdmitObservation(const std::vector<cv::Point3d>& map,
                                        const cv::Point3d& pos, const cv::Vec3d& nrm,
                                        std::vector<FcCandidate>& pool,
                                        double mergeMm, int promoteN, long long frame) {
    FcAdmitResult r;
    const int ident = fcMapIdentity(map, pos, mergeMm, r.d1, r.d2);
    if (ident >= 0) {
        r.action = FcAdmit::MergeExisting;
        r.mapIndex = ident;
        return r;                                  // 候选池不动（原有行为）
    }
    if (ident == -2) {
        r.action = FcAdmit::Ambiguous;             // 拿不准：不入图、不计候选
        return r;
    }
    // 新标志点（离所有地图点都远）
    const int need = std::max(1, promoteN);
    if (need <= 1) {                               // 首见即发号：不建候选、不动池
        r.action = FcAdmit::Mint;
        r.count = 1;
        r.firstFrame = frame;
        return r;
    }
    // 候选确认——同一位置累计到 promoteN 次观测才发号
    FcCandidate* hit = nullptr;
    for (auto& c : pool)
        if (cv::norm(c.position - pos) < kFcCandidateMergeMm) { hit = &c; break; }
    if (hit == nullptr) {
        FcCandidate c;
        c.position = pos;
        c.normal = nrm;
        c.count = 1;
        c.firstFrame = frame;
        c.lastFrame = frame;
        pool.push_back(c);
        r.action = FcAdmit::Candidate;
        r.count = 1;
        r.firstFrame = frame;
        return r;
    }
    ++hit->count;
    hit->position = pos;
    hit->normal = nrm;
    hit->lastFrame = frame;
    r.count = hit->count;
    r.firstFrame = hit->firstFrame;
    if (hit->count < need) {
        r.action = FcAdmit::Candidate;
        return r;
    }
    r.action = FcAdmit::Mint;                      // 原有行为：转正后条目留在池里（见文件头「已知问题」）
    return r;
}

/// 候选池超员清理（帧间跟踪收编末尾调用）：条目超过 kFcCandidateMaxIdle 时清掉只被看到 1 次的
inline void fcExpireCandidates(std::vector<FcCandidate>& pool) {
    if (pool.size() > kFcCandidateMaxIdle) {
        size_t w = 0;
        for (size_t k = 0; k < pool.size(); ++k)
            if (pool[k].count >= 2) pool[w++] = pool[k];
        pool.resize(w);
    }
}

} // namespace Scanner::pipeline::fc
