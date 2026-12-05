// test_scan_hints.cpp — app/ScanHints.h 全黑帧提示判定（261205 人工指令「实现 2」）
// 行为口径：连续 N 帧暗 → 提示一次；亮帧打断重新计数；持续全黑按间隔再提示；
// 任意两次提示不小于最小间隔；reset 只清连续计数。
#include <gtest/gtest.h>

#include "ScanHints.h"

namespace {

DarkFrameMonitor::Params small() {
    DarkFrameMonitor::Params p;
    p.darkFramesToHint = 4;
    p.rehintFrames = 20;
    p.minGapFrames = 6;
    return p;
}

constexpr double kOff = 2.0;   // 关灯（1 档）实测帧均值 0.7~3.1
constexpr double kOn = 16.0;   // 激光亮着实测均值 ≥11（3~7 档中位 16~64）

} // namespace

TEST(DarkFrameMonitor, NoHintBeforeEnoughDarkFrames) {
    DarkFrameMonitor m(small());
    for (int i = 0; i < 3; ++i) EXPECT_FALSE(m.feed(kOff)) << "i=" << i;
}

TEST(DarkFrameMonitor, HintsExactlyOnceWhenThresholdReached) {
    DarkFrameMonitor m(small());
    for (int i = 0; i < 3; ++i) m.feed(kOff);
    EXPECT_TRUE(m.feed(kOff));
    for (int i = 0; i < 15; ++i) EXPECT_FALSE(m.feed(kOff)) << "i=" << i;
}

TEST(DarkFrameMonitor, BrightFrameRestartsCount) {
    DarkFrameMonitor m(small());
    for (int i = 0; i < 3; ++i) m.feed(kOff);
    EXPECT_FALSE(m.feed(kOn));
    EXPECT_EQ(m.consecutiveDark(), 0);
    for (int i = 0; i < 3; ++i) EXPECT_FALSE(m.feed(kOff)) << "i=" << i;
    EXPECT_TRUE(m.feed(kOff));
}

TEST(DarkFrameMonitor, RehintsWhileStaysDark) {
    DarkFrameMonitor m(small());
    for (int i = 0; i < 4; ++i) m.feed(kOff);              // 第 4 帧：提示①
    for (int i = 0; i < 19; ++i) EXPECT_FALSE(m.feed(kOff)) << "i=" << i;
    EXPECT_TRUE(m.feed(kOff));                              // 距提示① 20 帧
}

TEST(DarkFrameMonitor, BrightThenDarkAgainHintsWithoutSpam) {
    DarkFrameMonitor m(small());
    for (int i = 0; i < 4; ++i) m.feed(kOff);              // 提示①
    for (int i = 0; i < 6; ++i) EXPECT_FALSE(m.feed(kOn)); // 亮了最小间隔那么多帧
    for (int i = 0; i < 3; ++i) EXPECT_FALSE(m.feed(kOff)) << "i=" << i;
    EXPECT_TRUE(m.feed(kOff));                              // 再次连续 4 帧全黑：提示②
}

TEST(DarkFrameMonitor, AlternatingShorterThanThresholdNeverHints) {
    DarkFrameMonitor m(small());
    for (int round = 0; round < 20; ++round) {
        m.feed(kOn);
        for (int i = 0; i < 3; ++i) EXPECT_FALSE(m.feed(kOff)) << "round=" << round << " i=" << i;
    }
}

TEST(DarkFrameMonitor, ResetClearsConsecutiveCount) {
    DarkFrameMonitor m(small());
    for (int i = 0; i < 3; ++i) m.feed(kOff);
    m.reset();
    for (int i = 0; i < 3; ++i) EXPECT_FALSE(m.feed(kOff)) << "i=" << i;
    EXPECT_TRUE(m.feed(kOff));
}

TEST(DarkFrameMonitor, ThresholdIsStrictlyBelow) {
    DarkFrameMonitor m(small());
    for (int i = 0; i < 3; ++i) EXPECT_FALSE(m.feed(5.9)) << "i=" << i;
    EXPECT_FALSE(m.feed(6.0));                              // 恰等于门限不算暗
    EXPECT_EQ(m.consecutiveDark(), 0);
}

TEST(DarkFrameMonitor, ProductionDefaultsHintAtNinetiethDarkFrame) {
    DarkFrameMonitor m;   // 缺省口径：门限 6.0、90 帧提示、持续全黑每 900 帧再提示
    for (int i = 0; i < 89; ++i) EXPECT_FALSE(m.feed(kOff)) << "i=" << i;
    EXPECT_TRUE(m.feed(kOff));
    for (int i = 0; i < 899; ++i) EXPECT_FALSE(m.feed(kOff)) << "i=" << i;
    EXPECT_TRUE(m.feed(kOff));
}
