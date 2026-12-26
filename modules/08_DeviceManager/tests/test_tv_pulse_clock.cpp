// ============================================================================
// test_tv_pulse_clock.cpp — TvPulseClock 按相机设备时间戳数激光脉冲序号（纯逻辑）单测
//
// 261207 背景：T/V 管号现按「交付帧计数奇偶」推断（CameraControl），物理丢一帧即错一拍
// （真机一趟自纠偏翻 0~12 次＝丢帧频繁）。时间轴数脉冲不怕丢帧：相邻帧序号 += round(Δt/周期)。
//   - 外部周期估计被成串丢帧带偏（真机丢帧形态，6 种子×20 万脉冲）也数不错；时钟自估周期
// 先测后码：头文件为桩（只会数帧）时 3 红——丢帧、时间戳倒退、长间隔，真实现后全绿。
//   - 首帧（或重新锚定后）序号 0
//   - 周期未知／不可信 → 逐帧 +1（＝交付计数，旧行为）
//   - 规则节拍（±5% 抖动）逐帧 +1，2 万帧不差
//   - 丢帧：Δt=3T → +3（关键性质：丢帧不再让奇偶出错）
//   - 时间戳倒退（流重开／时钟回跳）→ 重新锚定
//   - 间隔超过阈值（触发达停过，如 M 停／启）→ 重新锚定；短停顿按时间轴继续
//   - 周期估计偏 100 ppm、3 万帧，序号不差 1
// ============================================================================

#include <gtest/gtest.h>
#include <algorithm>
#include <cstdint>
#include <random>
#include "TvPulseClock.h"

using Scanner::device::TvPulseClock;

static constexpr uint64_t kT = 8000000;    // 触发周期（ns）：261226 人工把帧率 130→125（原因：130 fps 的帧间隔时间
                                           // 不是固定值——1000/130≈7.69 ms；125 fps 固定 8 ms）后取标称 8 ms。125 fps 的
                                           // 真机实测值待复测后校正（130 fps 时实测 7,693,700）——算法按传入周期算，
                                           // 用例不依赖具体值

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
    // 抖动加在绝对时间戳上，相邻间隔的抖动是它的两倍：取 ±5%（实测 ≤0.3% 的 15 倍）。
    // 不取原来的 ±20%——那时相邻间隔可达 ±40%，「周期被高估一倍后的一半」(0.5T) 与「抖动的
    // 单步间隔」(最小 0.6T) 只差 0.1T，自估无法把它们分开（261207 晚加自估后实证 2 万帧错 1 次）
    std::uniform_int_distribution<int64_t> jit(-(int64_t)(kT / 20), (int64_t)(kT / 20));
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

TEST(TvPulseClock, TimestampModeIsTheDefaultAndCountingIsTheOptOut) {
    // 261208 人工裁定（真机 7 趟验证通过）：按相机时间戳数脉冲＝缺省判法；
    // JMW_FC_TVMODE=cnt 是回到「交付脉冲计数」的回退口；未设／为空／认不出的值一律按缺省
    using Scanner::device::tvTimestampModeFromEnv;
    EXPECT_TRUE(tvTimestampModeFromEnv(nullptr));
    EXPECT_TRUE(tvTimestampModeFromEnv("ts"));
    EXPECT_TRUE(tvTimestampModeFromEnv(""));
    EXPECT_TRUE(tvTimestampModeFromEnv("whatever"));
    EXPECT_FALSE(tvTimestampModeFromEnv("cnt"));
}

TEST(TvPulseClock, StepReportsWhyAndDelta) {
    // 诊断可观测性（261207）：每步给出「为什么重新锚定」与「距上一帧的时间差」——
    // 真机排障时日志要能离线逐步复算时间轴
    using Why = TvPulseClock::Why;
    TvPulseClock c;
    const uint64_t t0 = 1000000000ull;
    auto s = c.feed(t0, 0);
    EXPECT_EQ(s.why, Why::First);
    EXPECT_EQ(s.dtNs, 0u);
    EXPECT_EQ(s.increment, 0);
    s = c.feed(t0 + kT, kT);
    EXPECT_EQ(s.why, Why::None);
    EXPECT_EQ(s.dtNs, kT);
    EXPECT_EQ(s.increment, 1);
    s = c.feed(t0 + 4 * kT, kT);                      // 中间丢了 2 帧
    EXPECT_EQ(s.why, Why::None);
    EXPECT_EQ(s.dtNs, 3 * kT);
    EXPECT_EQ(s.increment, 3);
    s = c.feed(t0 + 4 * kT + 600000000ull, kT);       // 停了 600 ms（触发停过）
    EXPECT_EQ(s.why, Why::Gap);
    EXPECT_EQ(s.dtNs, 600000000ull);
    EXPECT_TRUE(s.reanchored);
    EXPECT_EQ(s.index, 0u);
    s = c.feed(t0 + 2 * kT, kT);                      // 时间戳倒退（相机重开）
    EXPECT_EQ(s.why, Why::Backwards);
    EXPECT_TRUE(s.reanchored);
}

// ---------------------------------------------------------------------------
// 261207 晚：周期估计的软肋与对策。外部周期（08 的「近 8 差中位数」）在成串丢帧时会被
// 带偏——窗口里一半以上是多周期差时中位数变成 2T，之后 round(Δt/2T) 把「丢 1 帧」数成
// +1，奇偶就错。按真机 261206 日志量到的丢帧形态（左相机单帧随机丢约 8%、成串丢约 1.5%
// 起头每串 2~6 帧）合成 20 万个脉冲，外部估计照 08 的算法在测试里现算：时钟的序号必须
// 始终等于真实脉冲序号。对策＝时钟自估周期（近 16 个交付间隔：下半中位数定基准、各间隔
// 按最近整数倍除回去、再取中位数；与外部估计一致时以外部为准），预热后不再受外部带偏影响
//（修改前同一压测数错 362 次）。
// 注：相机流常开、周期估计在开扫前就有——本用例让回调估计先跑 kPre 个脉冲，时钟之后才锚定。
// 开流头两帧谁都还没有周期估计（只能逐帧 +1），那是锚点未知的冷启动区间，由 07 自纠偏兜底。
// 已知局限：触发周期在不经长间隔的情况下变大（如降帧率），新间隔会被当成「丢了帧」，
// 最多 16 帧后自估窗口填满才纠正；改帧率通常伴随触发重配（长间隔→重锚→重新预热），不落在此列。
// ---------------------------------------------------------------------------
TEST(TvPulseClock, BurstyLossPatternOfTheRealMachineNeverMisleadsTheClock) {
    const uint64_t kN = 200000ull;          // 每个种子的脉冲数（125 fps 下约 26.7 分钟）
    const uint64_t kPre = 64;               // 时钟锚定前，相机回调已在跑的脉冲数
    int extPolluted = 0, slips = 0, wrongParity = 0;
    for (const uint64_t seed : {20261207ull, 1ull, 2ull, 3ull, 5ull, 11ull}) {
        const uint64_t t0 = 1000000000ull + seed * kT;
        std::mt19937_64 rng(seed);
        std::bernoulli_distribution singleLoss(0.08), burstStart(0.015);
        std::uniform_int_distribution<int> burstLen(2, 6);
        TvPulseClock c;
        uint64_t ext[8] = {};               // 近 8 个相机回调间隔（照抄 08 的估计窗口）
        int nExt = 0, burstLeft = 0;
        uint64_t lastCb = 0, firstPulse = 0, prevPulse = 0;
        bool anchored = false;
        for (uint64_t i = 0; i < kN; ++i) {
            const uint64_t ts = t0 + i * kT + rng() % 10000;      // ≤10 µs 抖动（真机实测 ≤21 µs）
            bool lost;
            if (burstLeft > 0) {
                lost = true;
                --burstLeft;
            } else if (burstStart(rng)) {
                burstLeft = burstLen(rng) - 1;
                lost = true;
            } else {
                lost = singleLoss(rng);
            }
            if (lost) continue;                                   // 左相机帧丢了：没有回调
            uint64_t extPeriod = 0;
            if (lastCb != 0) {
                ext[nExt % 8] = ts - lastCb;
                ++nExt;
                if (nExt >= 2) {
                    uint64_t s[8];
                    const int n = nExt < 8 ? nExt : 8;
                    for (int k = 0; k < n; ++k) s[k] = ext[k];
                    std::sort(s, s + n);
                    extPeriod = s[n / 2];
                }
            }
            lastCb = ts;
            if (i < kPre) continue;                               // 回调在跑，时钟尚未锚定
            const auto st = c.feed(ts, extPeriod);
            if (!anchored) {
                anchored = true;
                firstPulse = prevPulse = i;
                continue;
            }
            if (extPeriod > kT * 3 / 2) ++extPolluted;             // 外部估计被带偏（≠T）
            if (static_cast<uint64_t>(st.increment) != i - prevPulse) {
                ++slips;                                          // 这一步数错了
                if (slips <= 3)
                    ADD_FAILURE() << "数错现场 #" << slips << ": 种子 " << seed << " 脉冲 " << i
                                  << "（锚后第 " << i - firstPulse << " 个） 应+" << (i - prevPulse)
                                  << " 实+" << st.increment << "  Δt=" << st.dtNs
                                  << "ns  采用周期=" << st.periodNs << "ns  外部估计=" << extPeriod << "ns";
            }
            if ((st.index % 2) != ((i - firstPulse) % 2)) ++wrongParity;   // 管号奇偶错的帧
            prevPulse = i;
        }
    }
    EXPECT_GT(extPolluted, 0) << "测试前提：外部估计必须真的被带偏过，否则本用例什么也没验证";
    EXPECT_EQ(slips, 0) << "时间轴数错的次数（6 个种子 × 20 万脉冲；外部估计被带偏 "
                        << extPolluted << " 帧）";
    EXPECT_EQ(wrongParity, 0);
}

TEST(TvPulseClock, OwnPeriodEstimateTakesOverAfterWarmupAndIsReported) {
    TvPulseClock c;
    const uint64_t t0 = 1000000000ull;
    c.feed(t0, 0);
    for (uint64_t i = 1; i <= 40; ++i)
        EXPECT_EQ(c.feed(t0 + i * kT, kT).index, i);              // 预热：外部估计正确
    for (uint64_t i = 41; i <= 80; ++i) {
        const auto s = c.feed(t0 + i * kT, 2 * kT);               // 外部估计被带偏到 2T
        ASSERT_EQ(s.index, i) << "i=" << i;
        EXPECT_NEAR(static_cast<double>(s.periodNs), static_cast<double>(kT),
                    static_cast<double>(kT) / 100.0) << "i=" << i;   // 自估＝T（±1%），不受 2T 影响
    }
    // 外部估计未知（0）也不影响：自估已接管
    EXPECT_EQ(c.feed(t0 + 83 * kT, 0).index, 83u);
}

TEST(TvPulseClock, ReanchorRestartsTheWarmupWithTheExternalEstimate) {
    TvPulseClock c;
    const uint64_t t0 = 1000000000ull;
    c.feed(t0, 0);
    for (uint64_t i = 1; i <= 40; ++i) c.feed(t0 + i * kT, kT);
    const uint64_t t1 = t0 + 40 * kT + 700000000ull;              // 触发停了 700 ms
    ASSERT_TRUE(c.feed(t1, kT).reanchored);
    for (uint64_t i = 1; i <= 8; ++i) {                           // 预热期（窗口不足 8 个样本）：沿用外部估计
        const auto s = c.feed(t1 + i * kT, 3 * kT);
        EXPECT_EQ(s.periodNs, 3 * kT) << "i=" << i;
        EXPECT_EQ(s.index, i) << "i=" << i;
    }
    const auto s = c.feed(t1 + 9 * kT, 3 * kT);                   // 预热完成：自估接管
    EXPECT_NEAR(static_cast<double>(s.periodNs), static_cast<double>(kT),
                static_cast<double>(kT) / 100.0);
    EXPECT_EQ(s.index, 9u);
}

TEST(TvPulseClock, OwnPeriodEstimateIsNotBiasedByJitter) {
    // 抖动远大于真机（真机 ≤0.3%，这里 ±5%）且外部估计未知：自估周期不被系统性地带偏
    //（下半中位数直接当估计会偏低百分之十几），序号照旧逐帧正确。
    // 注：不取 ±20%——那时相邻间隔在 0.9~1.1T 之外可达 ±10%，任何估计器的抽样噪声都会把
    // 1.1T 推过 1.5T 的取整边界，那是在测一个物理上没有余量的场景。
    TvPulseClock c;
    std::mt19937_64 rng(11);
    std::uniform_int_distribution<int64_t> jit(-(int64_t)(kT / 20), (int64_t)(kT / 20));
    const uint64_t t0 = 1000000000ull;
    c.feed(t0, 0);
    for (uint64_t i = 1; i <= 20000; ++i) {
        const auto s = c.feed(t0 + i * kT + static_cast<uint64_t>(jit(rng)), 0);
        ASSERT_EQ(s.index, i) << "i=" << i;
        if (i == 20000)
            EXPECT_NEAR(static_cast<double>(s.periodNs), static_cast<double>(kT),
                        static_cast<double>(kT) / 20.0);            // ±5%
    }
}
