// test_tv_phase_guard.cpp — T/V 激光管号相位自纠偏（纯逻辑，无 Qt/OpenCV/CUDA）。
// 261206 真机「开扫后好半天才出激光点」根因：帧的 T/V 管号按交付帧计数奇偶推断（锚=首交付脉冲 T，
// 计数器不清零），物理丢帧/流重开/停启激光后相位整体反掉→拿错温表→左右目激光匹配判定为 0。
// 对策：当前表匹配为 0 的帧用另一张表重试，连续 K 帧都是「当前表 0、另一张表 >0」即翻转软件相位。
// 先测后码：头文件为桩时 4 红，真实现后全绿。
#include <gtest/gtest.h>
#include "pipelines/scan/fivechain/fc_tv_phase.h"

using scr::fc::TvPhaseGuard;

TEST(TvPhaseGuard, StartsAlignedAndOnlyTouchesTvTubes) {
    TvPhaseGuard g;
    EXPECT_EQ(g.flip(), 0);
    EXPECT_EQ(g.tubeFor(0), 0);     // T 左斜
    EXPECT_EQ(g.tubeFor(1), 1);     // V 右斜
    EXPECT_EQ(g.tubeFor(2), 2);     // C 深孔：不参与翻转
    EXPECT_EQ(g.tubeFor(3), 3);     // D 精细：不参与翻转
    EXPECT_EQ(g.flips(), 0);
}

TEST(TvPhaseGuard, MatchingFramesNeverFlipEvenWithBlankFramesInterleaved) {
    TvPhaseGuard g(3);
    for (int i = 0; i < 200; ++i) {
        EXPECT_FALSE(g.note(/*cur=*/120 + i, /*other=*/0));   // 相位对：当前表有匹配
        EXPECT_FALSE(g.note(0, 0));                            // 两张表都零＝激光不可见，无信息
    }
    EXPECT_EQ(g.flip(), 0);
    EXPECT_EQ(g.flips(), 0);
}

TEST(TvPhaseGuard, FlipsOnceAfterEnoughEvidenceBlankFramesDoNotBreakTheStreak) {
    TvPhaseGuard g(3);
    EXPECT_FALSE(g.note(0, 800));      // 证据 1：当前表 0、另一张表 800
    EXPECT_FALSE(g.note(0, 0));        // 空白帧：不打断连胜、也不计证据
    EXPECT_EQ(g.streak(), 1);
    EXPECT_FALSE(g.note(0, 900));      // 证据 2
    EXPECT_EQ(g.flip(), 0);            // 还差一个
    EXPECT_TRUE(g.note(0, 700));       // 证据 3 → 翻转
    EXPECT_EQ(g.flip(), 1);
    EXPECT_EQ(g.flips(), 1);
    EXPECT_EQ(g.tubeFor(0), 1);        // 从此 T/V 互换
    EXPECT_EQ(g.tubeFor(1), 0);
    EXPECT_EQ(g.tubeFor(3), 3);
    EXPECT_EQ(g.streak(), 0);
}

TEST(TvPhaseGuard, AMatchingFrameResetsTheStreak) {
    TvPhaseGuard g(3);
    g.note(0, 500);
    g.note(0, 500);
    g.note(300, 0);                    // 当前相位下匹配成功＝相位对的证据，连胜清零
    EXPECT_EQ(g.streak(), 0);
    g.note(0, 500);
    g.note(0, 500);                    // 只有两个证据，不够
    EXPECT_EQ(g.flip(), 0);
    EXPECT_EQ(g.streak(), 2);
}

TEST(TvPhaseGuard, FlipsBackWhenThePhaseDriftsAgain) {
    TvPhaseGuard g(2);
    g.note(0, 500);
    EXPECT_TRUE(g.note(0, 500));       // → 1
    g.note(400, 0);                    // 对齐后正常匹配
    g.note(0, 500);
    EXPECT_TRUE(g.note(0, 500));       // → 0（再漂一次就翻回来）
    EXPECT_EQ(g.flip(), 0);
    EXPECT_EQ(g.flips(), 2);
}

TEST(TvPhaseGuard, ThresholdIsAtLeastTwoFrames) {
    // 单帧「另一张表能匹配」不足以翻相位：错表也可能出现零星幻影匹配（离线实测约 6% 的帧两表都出点）
    TvPhaseGuard g(1);
    g.note(0, 10);
    EXPECT_EQ(g.flip(), 0);
    g.note(0, 10);
    EXPECT_EQ(g.flip(), 1);
}

TEST(TvPhaseGuard, NoteRatioFlipsWhenWrongTableHasStrayCrossings) {
    // 261212 真机 V5 分体路径：滑相后错表在交叉线交点残留 55~255 点，正表 6000~12000 点
    TvPhaseGuard g(3);
    EXPECT_FALSE(g.noteRatio(108, 11200));   // 证据 1
    EXPECT_FALSE(g.noteRatio(0, 0));         // 暗帧：不打断连胜也不计数
    EXPECT_EQ(g.streak(), 1);
    EXPECT_FALSE(g.noteRatio(145, 9800));    // 证据 2
    EXPECT_EQ(g.flip(), 0);
    EXPECT_TRUE(g.noteRatio(95, 10500));     // 证据 3 → 翻转
    EXPECT_EQ(g.flip(), 1);
    EXPECT_EQ(g.flips(), 1);
    EXPECT_EQ(g.tubeFor(0), 1);
    EXPECT_EQ(g.tubeFor(1), 0);
}

TEST(TvPhaseGuard, NoteRatioHealthyOrLowSparseFramesNeverFlip) {
    TvPhaseGuard g(3);
    // 正常帧永不翻转
    for (int i = 0; i < 50; ++i) {
        EXPECT_FALSE(g.noteRatio(8500, 120));
        EXPECT_FALSE(g.noteRatio(6000, 0));
    }
    EXPECT_EQ(g.flip(), 0);
    // 稀疏边缘（两表都弱）不翻转
    for (int i = 0; i < 10; ++i) {
        EXPECT_FALSE(g.noteRatio(120, 180));
        EXPECT_FALSE(g.noteRatio(80, 400));
    }
    EXPECT_EQ(g.flip(), 0);
    // 中途恢复健康帧会清零连胜
    EXPECT_FALSE(g.noteRatio(100, 9000));
    EXPECT_FALSE(g.noteRatio(100, 9000));
    EXPECT_EQ(g.streak(), 2);
    EXPECT_FALSE(g.noteRatio(7000, 100));
    EXPECT_EQ(g.streak(), 0);
    EXPECT_EQ(g.flip(), 0);
}
