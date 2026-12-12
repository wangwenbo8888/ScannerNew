#pragma once
// ============================================================================
// fc_tv_phase.h — T/V 激光管号相位自纠偏（纯逻辑；无 Qt/OpenCV/CUDA，可单测）
//
// 261206 背景（真机「开扫后好半天才出激光点」根因）：帧的 T/V 管号由 08 按「交付帧
// 计数奇偶」推断（锚＝首交付脉冲 T），计数器不清零——开流丢帧、链路重开、停启激光
// 都会让相位整体反掉。反了即拿错温表（harness::tableFor），左右目激光线匹配判定
// 为 0，激光三维点全无（配准/标志点不看管号，不受影响）。真机实证：逐帧成败成片
// 连续（全成或全败），重开流即重新掷一次；离线回放两管分表实证「标签对＝有点、
// 标签反＝0」（有效帧 94% 全有或全无）。
//
// 对策（人工「做 C」）：当前表匹配为 0 的帧用另一张表重试；连续 K 帧都是
// 「当前表 0、另一张表 >0」即翻转软件相位（ tubeFor 对 T/V 取反）。当前表有匹配
// ＝相位对的证据，连胜清零；两表都零（激光不可见）无信息，不打断也不计。
// 门槛至少 2：错表也会有零星幻影匹配（离线实测约 6% 的有效帧两表都出点）。
// ============================================================================
#include <atomic>

namespace scr {
namespace fc {

class TvPhaseGuard {
public:
    explicit TvPhaseGuard(int streakToFlip = 3)
        : streakToFlip_(streakToFlip < 2 ? 2 : streakToFlip) {}

    /// 生效管号：只翻 T(0)/V(1)；C(2)/D(3) 不动。多线程可读（flip 为原子量）
    int tubeFor(int tubeIdx) const {
        return (tubeIdx == 0 || tubeIdx == 1)
                   ? (tubeIdx ^ flip_.load(std::memory_order_acquire))
                   : tubeIdx;
    }

    /// 记一帧证据（仅匹配线程调用）。cur＝当前相位所用表的匹配点对数；other＝
    /// cur==0 时用另一张表重试的点对数（未重试传 0）。
    /// 返回 true＝本帧证据达到门槛，相位已翻转。
    bool note(int curMatched, int otherMatched) {
        if (curMatched > 0) {                 // 当前相位下匹配成功
            streak_ = 0;
            return false;
        }
        if (otherMatched <= 0) return false;  // 两张表都零：无信息
        if (++streak_ < streakToFlip_) return false;
        streak_ = 0;
        flip_.fetch_xor(1, std::memory_order_release);
        ++flips_;
        return true;
    }

    /// 261212 比例判据版（分体 V5/ZG 路径用）：错表在交叉线交点处仍可残留 50~250 个杂点
    ///（不严格归零），而正表为数千~上万点。另一张表 ≥ minOther 且 ≥ curMatched*ratio
    /// 视作强反相证据，连续 streakToFlip_ 帧即翻转；当前表 ≥ minOther 且非强反相则清零连胜；
    /// 两边都低（暗帧/无激光）保持现状。
    bool noteRatio(int curMatched, int otherMatched, int minOther = 500, int ratio = 4) {
        const long long thr = static_cast<long long>(curMatched) * static_cast<long long>(ratio);
        if (otherMatched >= minOther && static_cast<long long>(otherMatched) >= thr) {
            if (++streak_ < streakToFlip_) return false;
            streak_ = 0;
            flip_.fetch_xor(1, std::memory_order_release);
            ++flips_;
            return true;
        }
        if (curMatched >= minOther) {
            streak_ = 0;
        }
        return false;
    }

    int flip() const { return flip_.load(std::memory_order_acquire); }
    int streak() const { return streak_; }
    int flips() const { return flips_; }

private:
    const int streakToFlip_;
    std::atomic<int> flip_{0};   // 0＝与 08 的标注一致；1＝T/V 互换
    int streak_ = 0;             // 「当前表 0、另一张表 >0」连续帧数（匹配线程私有）
    int flips_ = 0;              // 累计翻转次数（观测用）
};

} // namespace fc
} // namespace scr
