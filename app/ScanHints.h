#pragma once
/**
 * @file ScanHints.h
 * @brief 扫描期界面提示的纯判定逻辑（无 Qt／无 OpenCV，可单测）
 *
 * 261205 人工指令「实现 2」：开扫后连续若干帧全黑，界面提示检查亮度档。
 * 背景：亮度档被调到 1 档（激光 0／补光 0／曝光 0.2ms）并存成默认档，之后每次开扫
 * 相机都是黑图（帧均值 0.7~3.1），界面无任何提示，人工以为「启停失效」。
 * 门限依据（主程序 [帧过滤诊断] 帧均值，采集进行中）：关灯 0.7~3.1；激光亮着
 * 3~7 档中位 16~64、最低 11 以上 → 暗帧门限取 6.0，两侧一倍以上余量。
 * 只在「采集进行中」喂帧（相机流常开，未开扫时的帧不属此判定）。
 *
 * 提示节奏（真机操作者离屏较远，靠顶部横幅大字提示——须可重复但不刷屏）：
 *   · 连续暗帧刚凑满 N 帧 → 提示（一次全黑事件里这一帧返回 true）
 *   · 之后一直全黑 → 每隔 rehintFrames 帧再提示一次（横幅停留 10s）
 *   · 中途亮过又变黑 → 重新凑满 N 帧即再提示，但距上次提示不足 minGapFrames 帧时不提示
 *   · 亮暗交替且每段暗帧不足 N 帧 → 永不提示
 */
struct DarkFrameMonitor {
    struct Params {
        double darkMeanMax = 6.0;    ///< 帧均值 < 此值＝暗帧（0~255 灰度均值）
        int darkFramesToHint = 90;   ///< 连续暗帧达到此数 → 提示（130fps≈0.7s／60fps≈1.5s）
        int rehintFrames = 900;      ///< 持续全黑时，每隔这么多帧再提示一次（横幅停留 10s）
        int minGapFrames = 150;      ///< 任意两次提示之间的最小帧间隔（防亮暗交替刷屏）
    };

    explicit DarkFrameMonitor(Params p = Params{}) : p_(p) {}

    /// 退出采集时调用：连续暗帧计数清零（提示间隔账不清——避免停/开采刷屏）
    void reset() { dark_ = 0; }

    /// 每个采集帧调用。返回 true＝应当提示（一次提示里恰好一帧返回 true）
    bool feed(double meanGray) {
        if (hinted_) ++sinceHint_;
        if (meanGray < p_.darkMeanMax) ++dark_;
        else dark_ = 0;
        const bool freshRun = (dark_ == p_.darkFramesToHint);   // 刚凑满连续暗帧
        const bool stillDark = (dark_ > p_.darkFramesToHint);   // 提示后一直全黑
        const bool due = (!hinted_ && freshRun)
                      || (hinted_ && freshRun && sinceHint_ >= p_.minGapFrames)
                      || (hinted_ && stillDark && sinceHint_ >= p_.rehintFrames);
        if (!due) return false;
        hinted_ = true;
        sinceHint_ = 0;
        return true;
    }

    int consecutiveDark() const { return dark_; }

private:
    Params p_;
    int dark_ = 0;          ///< 当前连续暗帧数
    int sinceHint_ = 0;     ///< 距上次提示的帧数
    bool hinted_ = false;   ///< 本会话是否已提示过（决定再提示的间隔口径）
};
