#pragma once
// ============================================================================
// TvPulseClock.h — 按相机设备时间戳数激光脉冲序号（纯逻辑；无 Qt/OpenCV/OS，可单测）
//
// 261208 起为**缺省**判法（人工裁定；JMW_FC_TVMODE=cnt 回退到交付脉冲计数，见
// tvTimestampModeFromEnv）。真机验证（261208，7 趟／9 次⑤重置）：自纠偏 0 翻转、处理的 3,130 帧
// 管号全部正确、时间轴序号与相机帧号逐帧相等；同日缺省的交付计数一趟翻转 11 次。
//
// 261207 背景：T/V 管号此前由 CameraControl 按「交付帧计数奇偶」推断（锚＝首交付脉冲 T），
// 计数器不清零——物理丢一帧即错一拍（真机 261206 晚：一趟里相位翻 0~12 次，靠 07 的
// 自纠偏兜回）。时间轴数脉冲不怕丢帧：相邻交付帧的序号差＝round(Δt/周期)，时间轴上
// 没有帧就不留缝。下位机每次触亮点一管、T→V→C→D 在已开启管间轮流（协议 N10），
// 故管号＝脉冲序号在已开启管数上的模（T/V 两管＝奇偶）。
//   - 首帧（或重新锚定后）序号 0；周期未知／不可信（出 [min,max] 区间）时退化为逐帧 +1
//   - 时间戳倒退（相机重开／上电、时钟回跳）→ 重新锚定
//   - 相邻帧间隔超过 reanchorGapNs（触发停过：M 停→启、N11 H0→N10）→ 重新锚定
//     （下位机重新开始触发时轮到哪根管未知＝锚点未知，交 07 自纠偏在数帧内定下）
//   - 序号只增不减：Δt 再小至少 +1（时间戳相同＝两个脉冲挤在同一刻）
// 依据（261207 复盘 261206 日志）：同一触发左右相机时间戳之差中位 1.3µs、最大 21µs
// （周期 7.69ms 的 0.3%）——时间戳锁在触发瞬间，不受 USB 到达抖动影响。
//
// 周期从哪来（261207 晚补，关键）：
//   外部估计（08 的「近 8 差中位数」）在成串丢帧时会被带偏——窗口里一半以上是多周期差
//   时中位数变成 2T，之后 round(Δt/2T) 把「丢 1 帧」数成 +1，奇偶就错。按真机丢帧形态
//   （单帧随机丢约 8%、成串丢 1.5% 起头每串 2~6 帧）压测 20 万脉冲：只用外部估计时数错
//   362 次（约每 4 秒一次）。对策＝时钟自估：窗口（近 16 个交付间隔）预热满 8 个样本后
//   先算自估，外部估计 ≥ 1.5×自估（＝被带偏成整数倍）才换用自估——同压测 0 次；外部估计
//   没被带偏时行为与原实现逐位相同。
//   自估算法：成串丢帧只会让间隔变大成整数倍，不会变小——取窗口下半中位数 m 作基准
//   （最多容忍 16 个里 12 个是多周期差），每个间隔按 m 的最近整数倍除回去（d/k），再对
//   这些商取中位数（无偏：±20% 抖动下也不偏）。重新锚定时窗口清空、重新预热。
// 单线程属主：配对交付线程（与 m_tvPulseCount 同口径——本类不加锁）。
// ============================================================================
#include <algorithm>
#include <cstdint>
#include <cstring>

namespace Scanner::device {

/// 管号判法选择（读环境变量 JMW_FC_TVMODE）：true＝按相机时间戳数脉冲，false＝交付脉冲计数。
/// 261208 人工裁定：按时间戳数脉冲＝**缺省**（真机 7 趟／9 次⑤重置验证：自纠偏 0 翻转、处理的
/// 3,130 帧管号全部正确；同日同一台机器上交付计数一趟翻转 11 次）。JMW_FC_TVMODE=cnt 是回到
/// 交付脉冲计数的回退口；未设／为空／认不出的值一律按缺省。
inline bool tvTimestampModeFromEnv(const char* modeEnv) noexcept {
    return !(modeEnv != nullptr && std::strcmp(modeEnv, "cnt") == 0);
}

class TvPulseClock {
public:
    /// 重新锚定的原因（诊断日志用）
    enum class Why : uint8_t { None = 0, First = 1, Backwards = 2, Gap = 3 };

    struct Params {
        uint64_t minPeriodNs = 100000;          // 100 µs：周期估计小于此＝不可信
        uint64_t maxPeriodNs = 2000000000;      // 2 s：大于此＝不可信
        uint64_t reanchorGapNs = 500000000;     // 500 ms：相邻帧间隔超过它＝触发停过
    };
    struct Step {
        uint64_t index = 0;       // 本帧的脉冲序号（相对当前锚点）
        bool reanchored = false;  // 本帧重新锚定（index 归零）
        int increment = 0;        // 相对上一帧的序号增量（重新锚定时为 0）
        Why why = Why::None;      // 本步为何重新锚定（None＝按时间轴推进）
        uint64_t dtNs = 0;        // 距上一帧的时间差（ns）；首帧／时间戳倒退为 0，长间隔重锚＝该间隔长度
        uint64_t periodNs = 0;    // 本步实际采用的周期估计（ns；0＝未知→逐帧 +1）
    };

    explicit TvPulseClock(Params p = Params()) : p_(p) {}

    /// 喂一对已配对交付帧的左相机设备时间戳（ns）；periodNs＝外部触发周期估计（0＝未知）
    Step feed(uint64_t tsNs, uint64_t periodNs) {
        if (!anchored_)
            return anchor(tsNs, Why::First);          // 首帧
        if (tsNs < tsPrev_)
            return anchor(tsNs, Why::Backwards);      // 时间戳倒退（相机重开／时钟回跳）
        const uint64_t d = tsNs - tsPrev_;
        if (d > p_.reanchorGapNs)
            return anchor(tsNs, Why::Gap, d);        // 触发停过（M 停→启）：记下停了多久
        const uint64_t used = periodFor(d, periodNs);
        uint64_t step = 1;                           // 缺省：逐帧 +1（＝交付计数）
        if (used != 0) {
            const uint64_t q = (d + used / 2) / used;   // round(Δt/T)
            if (q > step) step = q;
        }
        index_ += step;
        tsPrev_ = tsNs;
        return Step{index_, false, static_cast<int>(step), Why::None, d, used};
    }

    /// 显式重新锚定：下一帧序号 0
    void reset() { anchored_ = false; index_ = 0; tsPrev_ = 0; wn_ = 0; }
    uint64_t index() const { return index_; }

private:
    static constexpr int kWin = 16;    // 自估窗口：近 16 个交付间隔
    static constexpr int kWarm = 8;    // 窗口样本数达到它之后才用自估（之前沿用外部估计）

    Step anchor(uint64_t tsNs, Why why, uint64_t dtNs = 0) {
        anchored_ = true;
        index_ = 0;
        tsPrev_ = tsNs;
        wn_ = 0;                                     // 触发重新开始：周期可能已变，自估重新预热
        return Step{0, true, 0, why, dtNs, 0};
    }

    uint64_t plausible(uint64_t p) const {
        return (p >= p_.minPeriodNs && p <= p_.maxPeriodNs) ? p : 0;
    }

    /// 本步采用的周期估计（ns；0＝未知）。
    ///   预热期（窗口不足 kWarm 个既往间隔）：沿用外部估计
    ///   之后：先算自估；外部估计 ≥ 1.5×自估（＝被成串丢帧带偏成整数倍）才用自估，否则沿用外部
    uint64_t periodFor(uint64_t d, uint64_t ext) {
        const uint64_t e = plausible(ext);
        const bool warm = wn_ >= kWarm;
        if (d > 0) {
            win_[wn_ % kWin] = d;
            ++wn_;
        }
        if (!warm)
            return e;
        const int n = wn_ < kWin ? wn_ : kWin;
        uint64_t s[kWin];
        for (int i = 0; i < n; ++i) s[i] = win_[i];
        std::sort(s, s + n);
        const double m = static_cast<double>(s[n / 4]);           // 下半中位数＝基准周期
        double t[kWin];
        for (int i = 0; i < n; ++i) {
            const double k = std::max(1.0, std::floor(static_cast<double>(s[i]) / m + 0.5));
            t[i] = static_cast<double>(s[i]) / k;                 // 除回最近整数倍
        }
        std::sort(t, t + n);
        const double est = (n % 2) != 0 ? t[n / 2] : 0.5 * (t[n / 2 - 1] + t[n / 2]);
        const uint64_t own = plausible(static_cast<uint64_t>(est + 0.5));
        // 自估只用来识破「外部被带偏」：成串丢帧只会让外部估计变成整数倍（2T、3T…），
        // 故外部 ≥ 1.5×自估才换用自估；其余情况一律沿用外部估计——外部正确时行为与原实现逐位相同
        if (own == 0 || (e != 0 && e < own + own / 2))
            return e;
        return own;
    }

    Params p_;
    bool anchored_ = false;
    uint64_t tsPrev_ = 0;      // 上一对交付帧的左相机时间戳
    uint64_t index_ = 0;       // 当前脉冲序号（相对锚点）
    uint64_t win_[kWin] = {};  // 近 kWin 个交付间隔（环）
    uint32_t wn_ = 0;          // 已记入窗口的间隔总数
};

} // namespace Scanner::device
