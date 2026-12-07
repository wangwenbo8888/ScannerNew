// ============================================================================
// test_tv_pulse_clock.cpp — TvPulseClock 按相机设备时间戳数激光脉冲序号（纯逻辑）单测
//
// 261207 背景：T/V 管号现按「交付帧计数奇偶」推断（CameraControl），物理丢一帧即错一拍
// （真机一趟自纠偏翻 0~12 次＝丢帧频繁）。时间轴数脉冲不怕丢帧：相邻帧序号 += round(Δt/周期)。
// 先测后码：头文件为桩（只会数帧）时 3 红——丢帧、时间戳倒退、长间隔，真实现后全绿。
//   - 首帧（或重新锚定后）序号 0
//   - 周期未知／不可信 → 逐帧 +1（＝交付计数，旧行为）
//   - 规则节拍（±20% 抖动）逐帧 +1，2 万帧不差
//   - 丢帧：Δt=3T → +3（关键性质：丢帧不再让奇偶出错）
//   - 时间戳倒退（流重开／时钟回跳）→ 重新锚定
//   - 间隔超过阈值（触发达停过，如 M 停／启）→ 重新锚定；短停顿按时间轴继续
//   - 周期估计偏 100 ppm、3 万帧，序号不差 1
// ============================================================================

#include <gtest/gtest.h>
#include <cstdint>
#include <random>
#include "TvPulseClock.h"

using Scanner::device::TvPulseClock;

static constexpr uint64_t kT = 7693700;   // 真机实测触发周期（ns，130 fps）

TEST(TvPulseClock, FirstFrameAnchorsAtZero) {
    TvPulseClock c;
    const auto s = c.feed(1000000000ull, 0);
    EXPECT_EQ(s.index, 0u);
    EXPECT_TRUE(s.reanchored);
    EXPECT_EQ(c.index(), 0u);
}

TEST(TvPulseClock, UnknownOrImplausiblePeriodFallsBackToCountingFrames) {
    TvPulseClock c;
    c.feed(0, 0);
    EXPECT_EQ(c.feed(kT, 0).index, 1u);                      // 周期未知：+1
    EXPECT_EQ(c.feed(4 * kT, 50).index, 2u);                 // 周期 < 下限（不可信）：+1，不按 Δt=3T 算
    EXPECT_EQ(c.feed(9 * kT, 5000000000ull).index, 3u);      // 周期 > 上限（不可信）：+1
}

TEST(TvPulseClock, RegularCadenceAdvancesOnePerFrameDespiteJitter) {
    TvPulseClock c;
    std::mt19937_64 rng(7);
    std::uniform_int_distribution<int64_t> jit(-(int64_t)(kT / 5), (int64_t)(kT / 5));   // ±20% 周期
    const uint64_t t0 = 1000000000ull;
    c.feed(t0, 0);
    for (uint64_t i = 1; i <= 20000; ++i) {
        const uint64_t ts = t0 + i * kT + static_cast<uint64_t>(jit(rng));
        const auto s = c.feed(ts, kT);
        ASSERT_EQ(s.index, i) << "i=" << i;
        EXPECT_FALSE(s.reanchored);
    }
}

TEST(TvPulseClock, DroppedFramesAdvanceByWholePulses) {
    TvPulseClock c;
    const uint64_t t0 = 1000000000ull;
    c.feed(t0, 0);
    // 第 1、2 个脉冲的帧丢了（Δt=3T）→ 序号直接到 3：奇偶仍正确（3 号脉冲＝V）
    EXPECT_EQ(c.feed(t0 + 3 * kT, kT).increment, 3);
    EXPECT_EQ(c.feed(t0 + 4 * kT, kT).index, 4u);
    // 再一次丢 10 帧（USB 突发）→ +11
    EXPECT_FALSE(c.feed(t0 + 15 * kT, kT).reanchored);
    EXPECT_EQ(c.index(), 15u);
    EXPECT_EQ(c.feed(t0 + 16 * kT, kT).index, 16u);
}

TEST(TvPulseClock, TimestampGoingBackwardsReanchors) {
    TvPulseClock c;
    c.feed(5000000000ull, 0);
    c.feed(5000000000ull + kT, kT);
    const auto s = c.feed(1200000000ull, kT);       // 时钟回跳（相机重开／上电）
    EXPECT_TRUE(s.reanchored);
    EXPECT_EQ(s.index, 0u);
    EXPECT_EQ(c.feed(1200000000ull + kT, kT).index, 1u);
}

TEST(TvPulseClock, LongGapReanchorsShortGapDoesNot) {
    TvPulseClock::Params p;
    p.reanchorGapNs = 500000000ull;                 // 500 ms
    TvPulseClock c(p);
    const uint64_t t0 = 1000000000ull;
    c.feed(t0, 0);
    // 400 ms 停顿（未达阈值）：按时间轴继续——丢掉的脉冲数照算
    EXPECT_FALSE(c.feed(t0 + 400000000ull, kT).reanchored);
    EXPECT_EQ(c.index(), (400000000ull + kT / 2) / kT);
    // 再隔 600 ms（触发停过，如 M 停／启）：重新锚定
    const auto s = c.feed(t0 + 400000000ull + 600000000ull, kT);
    EXPECT_TRUE(s.reanchored);
    EXPECT_EQ(s.index, 0u);
}

TEST(TvPulseClock, PeriodEstimateOffBy100ppmNeverMiscounts) {
    TvPulseClock c;
    const uint64_t t0 = 1000000000ull;
    c.feed(t0, 0);
    const uint64_t tWrong = kT + kT / 10000;        // 周期估计偏 +100 ppm
    for (uint64_t i = 1; i <= 30000; ++i) {
        const auto s = c.feed(t0 + i * kT, tWrong);
        ASSERT_EQ(s.index, i) << "i=" << i;
    }
}

TEST(TvPulseClock, ExplicitResetReanchors) {
    TvPulseClock c;
    c.feed(1000000000ull, 0);
    c.feed(1000000000ull + kT, kT);
    c.reset();
    EXPECT_TRUE(c.feed(2000000000ull, kT).reanchored);
    EXPECT_EQ(c.index(), 0u);
}
