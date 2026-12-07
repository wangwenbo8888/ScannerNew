#pragma once
// ============================================================================
// TvPulseClock.h — 按相机设备时间戳数激光脉冲序号（纯逻辑；无 Qt/OpenCV/OS，可单测）
//
// 261207 背景：T/V 管号现由 CameraControl 按「交付帧计数奇偶」推断（锚＝首交付脉冲 T），
// 计数器不清零——物理丢一帧即错一拍（真机 261206 晚：一趟里相位翻 0~12 次，靠 07 的
// 自纠偏兜回）。时间轴数脉冲不怕丢帧：相邻交付帧的序号差＝round(Δt/周期)，时间轴上
// 没有帧就不留缝。下位机每次触亮点一管、T→V→C→D 在已开启管间轮流（协议 N10），
// 故管号＝脉冲序号在已开启管数上的模（T/V 两管＝奇偶）。
//   - 首帧（或重新锚定后）序号 0；周期未知／不可信（出 [min,max] 区间）时退化为逐帧 +1
//   - 时间戳倒退（相机重开／上电、时钟回跳）→ 重新锚定
//   - 相邻帧间隔超过 reanchorGapNs（触发停过：M 停→启、N11 H0→N10）→ 重新锚定
//     （下位机重新开始触发时轮到哪根管未知＝锚点未知，交 07 自纠偏在数帧内定下）
//   - 序号只增不减：Δt 再小至少 +1（时间戳相同＝两个脉冲挤在同一刻）
// 单线程属主：配对交付线程（与 m_tvPulseCount 同口径——本类不加锁）。
// ============================================================================
#include <cstdint>

namespace Scanner::device {

class TvPulseClock {
public:
    struct Params {
        uint64_t minPeriodNs = 100000;          // 100 µs：周期估计小于此＝不可信
        uint64_t maxPeriodNs = 2000000000;      // 2 s：大于此＝不可信
        uint64_t reanchorGapNs = 500000000;     // 500 ms：相邻帧间隔超过它＝触发停过
    };
    struct Step {
        uint64_t index = 0;       // 本帧的脉冲序号（相对当前锚点）
        bool reanchored = false;  // 本帧重新锚定（index 归零）
        int increment = 0;        // 相对上一帧的序号增量（重新锚定时为 0）
    };

    explicit TvPulseClock(Params p = Params()) : p_(p) {}

    /// 喂一对已配对交付帧的左相机设备时间戳（ns）；periodNs＝当前触发周期估计（0＝未知）
    Step feed(uint64_t tsNs, uint64_t periodNs) {
        if (!anchored_ || tsNs < tsPrev_)
            return anchor(tsNs);                       // 首帧，或时间戳倒退（相机重开／时钟回跳）
        const uint64_t d = tsNs - tsPrev_;
        if (d > p_.reanchorGapNs)
            return anchor(tsNs);                       // 触发停过（M 停→启）
        uint64_t step = 1;                             // 缺省：逐帧 +1（＝交付计数）
        if (periodNs >= p_.minPeriodNs && periodNs <= p_.maxPeriodNs) {
            const uint64_t q = (d + periodNs / 2) / periodNs;   // round(Δt/T)
            if (q > step) step = q;
        }
        index_ += step;
        tsPrev_ = tsNs;
        return Step{index_, false, static_cast<int>(step)};
    }

    /// 显式重新锚定：下一帧序号 0
    void reset() { anchored_ = false; index_ = 0; tsPrev_ = 0; }
    uint64_t index() const { return index_; }

private:
    Step anchor(uint64_t tsNs) {
        anchored_ = true;
        index_ = 0;
        tsPrev_ = tsNs;
        return Step{0, true, 0};
    }

    Params p_;
    bool anchored_ = false;
    uint64_t tsPrev_ = 0;      // 上一对交付帧的左相机时间戳
    uint64_t index_ = 0;       // 当前脉冲序号（相对锚点）
};

} // namespace Scanner::device
