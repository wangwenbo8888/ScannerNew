#pragma once
// ============================================================================
// fc_tracking_recovery.h — 定位断档的恢复与补帧（纯逻辑：配置读取／断档缓存策略／位姿插值）
//
// 261205 21:11 真机趟调查（07 说明同日条）：定位成功仅 42%、断档占 58% 的时间，断档期间的
// 激光帧因「位姿过期」被整帧丢弃（62% 激光点），一断就接不上。本头文件是三项改进里可单测的
// 纯逻辑部分；执行器（fc_executor fuseLoop）与配准链（harness runRegistration）只做接线：
//   D relockEveryFrame  断档中只要当前帧有效标志点 ≥4 就每帧尝试地图重定位，不被 hold 连击节流
//   A gapFill           断档补帧：断档期间有激光点的未融合帧先进缓存，跟踪恢复（下一帧配准
//                       成功）时按「上一成功位姿 → 本次成功位姿」的插值位姿补融合；断档超过
//                       gapFillMaxFrames 帧则整段放弃（运动未知，插值不可信）
//   B laserReplay       逐帧激光点在 E 块释放前拷出送入观测缓存（CycleProductsCompat::
//                       laserXyzHost 原设计如此，五链漏接），关闭会话时全局优化用优化后位姿
//                       重放激光（GlobalOptimObject 既有路径，产出替换实时融合云）
//   C fuseFailDump      诊断：重定位失败且有效点 ≥4 时，把算子输入输出落盘（离线复现用）
// 全部缺省关＝行为逐位不变；按「新算法先离线验证＋真机确认再进源码配置」的口径。
// ============================================================================
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <vector>

#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>

namespace Scanner::pipeline::fc {

/// 配置（config fivechain_operators.json 的 tracking_recovery 节）
struct FcTrackingRecovery {
    bool relockEveryFrame = false;   // D
    bool gapFill = false;            // A
    int gapFillMaxFrames = 45;       // A：断档帧数上限（约 2s @22fps；钳到 [1, 600]）
    // A 补帧运动门（261206）：补帧位姿是「上一配准成功 → 本次配准成功」的直线插值，只在
    // 两端运动不大时可信。真机趟 3（99 个被补断档）实证：两端相对旋转 <2° 的断档孤立点
    // 2.2%、2~5° 27%、≥5° 55%；平移 <3mm 1.1%、≥30mm 58%（标志点离相机 ~400mm，转 3°
    // 点就挪 20mm）。「旋转 <2° 且平移 <10mm 才补」保留 51% 补帧点、保留部分孤立率 1.8%
    //（＝配准帧水平）、拦掉 95% 的补帧孤立点。任一项超上限＝整段不补；0＝该项不限
    double gapFillMaxRotDeg = 2.0;   // A：两端相对旋转上限（度；钳到 [0, 180]）
    double gapFillMaxTransMm = 10.0; // A：两端相对平移上限（mm；钳到 [0, 1e5]）
    bool laserReplay = false;        // B
    int fuseFailDump = 0;            // C 诊断：最多落盘份数（钳到 [0, 1000]）
    // E weakMapReanchor  弱地图重锚（261211）：首帧只锁进很少标志点（真机 17:39 趟 4 个）
    //                   后重定位死锁——需 ≥4 个对应而地图只有 4 个、地图长大又要先配准成功。
    //                   整趟无成功配准且激光零融合时，丢掉弱地图、以当前帧重建。判定见
    //                   fc_weak_map_reanchor.h
    bool weakMapReanchor = false;         // E
    double weakMapHoldSeconds = 3.0;      // E：距上次成功配准的时长下限（秒；钳到 [0.5, 60]）
    int weakMapMaxSize = 5;               // E：地图点数上限（不超过才算弱；钳到 [4, 64]）
    int weakMapMinValidPts = 6;           // E：当前帧有效标志点下限（钳到 [4, 64]）
};

/// 读配置；节缺失／不是对象／键类型不对一律取缺省（＝全关）
inline FcTrackingRecovery fcTrackingRecoveryOf(const nlohmann::json& ops) {
    FcTrackingRecovery r;
    if (!ops.contains("tracking_recovery") || !ops.at("tracking_recovery").is_object()) return r;
    const auto& t = ops.at("tracking_recovery");
    const auto flag = [&](const char* k, bool d) {
        return (t.contains(k) && t.at(k).is_boolean()) ? t.at(k).get<bool>() : d;
    };
    const auto num = [&](const char* k, int d) {
        return (t.contains(k) && t.at(k).is_number_integer()) ? t.at(k).get<int>() : d;
    };
    const auto numd = [&](const char* k, double d) {
        return (t.contains(k) && t.at(k).is_number()) ? t.at(k).get<double>() : d;
    };
    r.relockEveryFrame = flag("relockEveryFrame", false);
    r.gapFill = flag("gapFill", false);
    r.gapFillMaxFrames = std::clamp(num("gapFillMaxFrames", 45), 1, 600);
    r.gapFillMaxRotDeg = std::clamp(numd("gapFillMaxRotDeg", 2.0), 0.0, 180.0);
    r.gapFillMaxTransMm = std::clamp(numd("gapFillMaxTransMm", 10.0), 0.0, 100000.0);
    r.laserReplay = flag("laserReplay", false);
    r.fuseFailDump = std::clamp(num("fuseFailDump", 0), 0, 1000);
    r.weakMapReanchor = flag("weakMapReanchor", false);
    r.weakMapHoldSeconds = std::clamp(numd("weakMapHoldSeconds", 3.0), 0.5, 60.0);
    r.weakMapMaxSize = std::clamp(num("weakMapMaxSize", 5), 4, 64);
    r.weakMapMinValidPts = std::clamp(num("weakMapMinValidPts", 6), 4, 64);
    return r;
}

/// 旋转矩阵 → 轴角向量（与 cv::Rodrigues 同口径；不引 calib3d 依赖）。返回 false＝接近 180°
/// 的奇异情形（调用方自行回退）
inline bool fcMatToRodrigues(const cv::Matx33d& R, cv::Vec3d& r) {
    const double tr = R(0, 0) + R(1, 1) + R(2, 2);
    const double theta = std::acos(std::clamp((tr - 1.0) * 0.5, -1.0, 1.0));
    if (theta > CV_PI - 1e-3) return false;
    if (theta < 1e-9) {
        r = cv::Vec3d(0.0, 0.0, 0.0);
        return true;
    }
    const double k = theta / (2.0 * std::sin(theta));
    r = cv::Vec3d(k * (R(2, 1) - R(1, 2)), k * (R(0, 2) - R(2, 0)), k * (R(1, 0) - R(0, 1)));
    return true;
}

/// 轴角向量 → 旋转矩阵（罗德里格斯公式）
inline cv::Matx33d fcRodriguesToMat(const cv::Vec3d& r) {
    const double th = cv::norm(r);
    if (th < 1e-12) return cv::Matx33d::eye();
    const double x = r(0) / th, y = r(1) / th, z = r(2) / th;
    const double c = std::cos(th), s = std::sin(th), C = 1.0 - c;
    return {c + x * x * C,     x * y * C - z * s, x * z * C + y * s,
            y * x * C + z * s, c + y * y * C,     y * z * C - x * s,
            z * x * C - y * s, z * y * C + x * s, c + z * z * C};
}

/// 位姿插值：alpha=0 得 (R0,T0)，1 得 (R1,T1)；旋转走测地线（相对旋转 R1·R0ᵀ 的轴角按
/// 比例缩放），平移线性。相对转角接近 180°（不可能是扫描中的真实帧间运动）→ 取较近端点。
inline void fcInterpPose(const cv::Matx33d& R0, const cv::Vec3d& T0,
                         const cv::Matx33d& R1, const cv::Vec3d& T1, double alpha,
                         cv::Matx33d& R, cv::Vec3d& T) {
    T = T0 * (1.0 - alpha) + T1 * alpha;
    if (!(alpha > 0.0)) {
        R = R0;
        return;
    }
    if (alpha >= 1.0) {
        R = R1;
        return;
    }
    cv::Vec3d rv;
    if (!fcMatToRodrigues(R1 * R0.t(), rv)) {
        R = alpha < 0.5 ? R0 : R1;
        return;
    }
    R = fcRodriguesToMat(rv * alpha) * R0;
}

/// 补帧运动门（261206）：断档两端位姿的相对运动量——旋转角 angle(R1·R0ᵀ)（度）与
/// 光心平移 |T1−T0|（mm）
struct FcGapMotion {
    double rotDeg = 0.0;
    double transMm = 0.0;
};

inline FcGapMotion fcGapMotionOf(const cv::Matx33d& R0, const cv::Vec3d& T0,
                                 const cv::Matx33d& R1, const cv::Vec3d& T1) {
    FcGapMotion m;
    const cv::Matx33d D = R1 * R0.t();
    const double c = std::clamp((D(0, 0) + D(1, 1) + D(2, 2) - 1.0) * 0.5, -1.0, 1.0);
    m.rotDeg = std::acos(c) * 180.0 / CV_PI;
    m.transMm = cv::norm(T1 - T0);
    return m;
}

/// 是否允许补这段断档：两项上限任一 >0 即生效，超出＝不许补（直线插值不可信）；
/// 两项都是 0＝不限（原行为）
inline bool fcGapFillMotionOk(const FcGapMotion& m, const FcTrackingRecovery& cfg) {
    if (cfg.gapFillMaxRotDeg > 0.0 && m.rotDeg > cfg.gapFillMaxRotDeg) return false;
    if (cfg.gapFillMaxTransMm > 0.0 && m.transMm > cfg.gapFillMaxTransMm) return false;
    return true;
}

/// 断档缓存（仅融合线程使用，非线程安全）：断档期间有激光点的未融合帧按序缓存，
/// 等跟踪恢复后补融合；超过上限整段判废。
class FcGapBuffer {
public:
    struct Frame {
        uint64_t frameId = 0;          // 观测累加器里的帧号（配准帧 metaFrameId；无元数据＝帧序号）
        int idx = -1;                  // 执行器帧序号（插值定比用）
        std::vector<float> xyz;        // 本帧激光点（设备系 xyz 三元组）
    };

    explicit FcGapBuffer(int maxFrames) : maxFrames_(maxFrames < 1 ? 0 : maxFrames) {}
    void setMaxFrames(int maxFrames) { maxFrames_ = maxFrames < 1 ? 0 : maxFrames; }

    bool enabled() const { return maxFrames_ > 0; }
    bool broken() const { return broken_; }
    size_t size() const { return frames_.size(); }
    size_t points() const { return points_; }
    const std::deque<Frame>& frames() const { return frames_; }

    /// 断档帧入缓存。prevRegIdx＝上一次配准成功帧的序号（未知传 -1）。
    /// 返回 false＝没存（缓存关／空帧／整段已判废／本帧导致判废）
    bool add(uint64_t frameId, int idx, const float* xyz, int nPts, int prevRegIdx = -1) {
        if (!enabled() || broken_ || xyz == nullptr || nPts <= 0) return false;
        // 断档长短按「距上一次配准成功的帧数」算（261206 真机实证：隔 179 帧的断档里只有 2 帧
        // 有激光点，按缓存条数算被当成了短断档）——那段时间的运动早已不可插值
        const bool spanTooLong = prevRegIdx >= 0
            && static_cast<long long>(idx) - static_cast<long long>(prevRegIdx)
                   > static_cast<long long>(maxFrames_);
        if (spanTooLong || frames_.size() >= static_cast<size_t>(maxFrames_)) {
            // 断档超过上限：运动未知，插值位姿不可信——整段判废（不补不存）
            frames_.clear();
            points_ = 0;
            broken_ = true;
            return false;
        }
        Frame f;
        f.frameId = frameId;
        f.idx = idx;
        f.xyz.assign(xyz, xyz + 3 * static_cast<size_t>(nPts));
        points_ += static_cast<size_t>(nPts);
        frames_.push_back(std::move(f));
        return true;
    }

    /// 恢复时各缓存帧的插值系数：按帧序在 (prevIdx, nextIdx) 之间线性定比。
    /// 空缓存／已判废／区间退化（nextIdx 不比 prevIdx 大 1 帧以上）／断档总帧数超过上限 → 空
    std::vector<double> alphas(int prevIdx, int nextIdx) const {
        std::vector<double> out;
        if (frames_.empty() || broken_) return out;
        const double span = static_cast<double>(nextIdx) - static_cast<double>(prevIdx);
        if (!(span > 1.0)) return out;
        if (static_cast<long long>(nextIdx) - static_cast<long long>(prevIdx) - 1
                > static_cast<long long>(maxFrames_))
            return out;
        out.reserve(frames_.size());
        for (const auto& f : frames_) {
            const double a = (static_cast<double>(f.idx) - static_cast<double>(prevIdx)) / span;
            out.push_back(std::min(1.0, std::max(0.0, a)));
        }
        return out;
    }

    /// 一段断档处理完（补了或弃了）后调用：开始记下一段
    void reset() {
        frames_.clear();
        points_ = 0;
        broken_ = false;
    }

private:
    int maxFrames_ = 0;
    bool broken_ = false;
    size_t points_ = 0;
    std::deque<Frame> frames_;
};

} // namespace Scanner::pipeline::fc
