# -*- coding: utf-8 -*-
"""synth_log.py -- 合成一份「已知答案」的 T/V 诊断日志，自检 analyze.py 用。

按真机 261206 日志量到的形态模拟（周期 T=7.69ms；左相机单帧随机丢＋成串丢；配对偶发
丢组；链过载跳帧；锚点未知＋自纠偏连续 3 帧证据翻转；错表偶发小匹配＝噪点行；激光
不可见；触发停顿→长间隔重锚；相机时钟回跳→时间戳倒退重锚；图像方向角含 1% 判错）。
时间轴与两种周期估计逐行照抄 TvPulseClock / CameraControl 的算法（外部＝近 8 差中位数；
时钟自估＝近 16 个交付间隔、下半中位数定基准、除回整数倍、取中位数，外部 ≥1.5×自估才用）。

generate(seed) -> (日志行列表, 每趟期望值列表)。期望值由生成过程直接记账，不调用被测脚本。
"""
import math
import random

T = 7693700                                   # 触发周期 ns（真机实测）
TV = "[T/V\u8bca\u65ad] "                     # [T/V诊断]


def generate(seed=7, n_sess=3, n_pulse=1400):
    rng = random.Random(seed)
    L, E = [], []
    cam0, fid0 = 3_000_000_000_000, 1000

    def emit(ns, src, tag, msg, *args, lvl="info"):
        if args:
            msg = msg % args
        sec = ns // 10 ** 9
        L.append("[%02d:%02d:%02d.%03d][%s][jmw][%s] [%s] %s" % (
            sec // 3600 % 24, sec // 60 % 60, sec % 60, ns // 10 ** 6 % 1000, lvl, src, tag, msg))

    for si in range(n_sess):
        t0 = ((9 + si) * 3600 + si * 97) * 10 ** 9
        emit(t0, "StateMachine.cpp:114", "10-StateMachine",
             "[StateMachine] Standby \u2192 ScanMarkerLaser")
        mode = "ts" if si != 2 else "cnt"       # 第 3 趟跑缺省判法（交付计数）——时间轴仅作对照
        anchor = rng.randint(0, 1)              # 触发重开后首个脉冲是哪根管（未知量）
        pause_at, back_at = ((700, -1) if si == 1 else (-1, 1000) if si == 2 else (-1, -1))
        ex = dict(flips=0, truth_n=0, weak_n=0, eff_ok=0, dl_chg=0, ts_chg=0, segs=set(),
                  phantom_wrong=0, inc_mism=0, ra={0: 0, 1: 0, 2: 0, 3: 0}, zero_n=0, zero_wrong=0, w5_wrong=0,
                  w5_invis=0, skips=0, img_n=0, img_ok=0, n_rec=0, n_dl=0, first_i=None,
                  fid={"more": 0, "less": 0, "back": 0, "same": 0}, puse_own=0)
        flip = streak = 0
        deltas, periodL, last_cb = [], 0, None
        anchored, last_dl, idx, seg = False, 0, 0, 0
        win, prev_dl_fid = [], None             # 时钟自估窗口 / 上一对交付的左帧号
        pulse, fid, fi, run_sk, nsk, burst = 0, fid0, 0, 0, 0, 0
        last_dl_map, last_ts_map = None, {}
        n = 0
        while n < n_pulse:
            tube = (n + anchor) % 2
            jit = rng.randint(-5000, 5000)
            pshift = 700_000_000 if n > pause_at >= 0 else 0        # 触发停顿 700ms 之后的脉冲整体后移
            bshift = -1_000_000_000 if n > back_at >= 0 else 0      # 相机时钟回跳 1s
            ts = cam0 + n * T + pshift + bshift + jit
            clk = t0 + n * T + pshift + 3_000_000 + jit // 1000
            n += 1
            if burst > 0:
                burst -= 1
                lost = True
            elif rng.random() < 0.015:
                burst = rng.randint(1, 5)
                lost = True
            else:
                lost = rng.random() < 0.08
            # 帧号由相机分配：传输中丢的帧帧号已被消耗；相机漏触发（丢的里约 20%）不消耗
            if not (lost and rng.random() < 0.2):
                fid += 1
            if lost:                              # 左相机帧丢了：没有回调
                continue
            if last_cb is not None:               # 外部周期估计＝近 8 差中位数（照抄 08）
                deltas.append(ts - last_cb)
                if len(deltas) >= 2:
                    periodL = sorted(deltas[-8:])[len(deltas[-8:]) // 2]
            last_cb = ts
            if rng.random() < 0.05:               # 右伙伴丢了：配对未命中，这对不交付
                emit(clk + 500_000, "CameraControl.cpp:218", "08-CameraControl",
                     "[CameraControl] \u65f6\u95f4\u6233\u76f4\u914d\u672a\u547d\u4e2d\u4e22\u65e7\uff1a"
                     "L.fid=%d R.fid=%d d=%dns \u03b5=%dns \u0394=%dns",
                     fid, fid - 1, 2 * T, T // 4, -4390000000)
                continue
            # —— 交付：时间轴照抄 TvPulseClock（含自估周期）
            if not anchored:
                idx, ra, inc, dt, used, anchored, last_dl = 0, 1, 0, 0, 0, True, ts
                win = []
            elif ts < last_dl:
                idx, ra, inc, dt, used, last_dl = 0, 2, 0, 0, 0, ts
                win = []
            else:
                dt = ts - last_dl
                if dt > 500_000_000:
                    idx, ra, inc, used, last_dl = 0, 3, 0, 0, ts
                    win = []
                else:
                    warm = len(win) >= 8
                    if dt > 0:
                        win.append(dt)
                    used = periodL if 100000 <= periodL <= 2000000000 else 0
                    if warm:
                        s_ = sorted(win[-16:])
                        m = s_[len(s_) // 4]
                        t_ = sorted(x / max(1.0, math.floor(x / m + 0.5)) for x in s_)
                        own = t_[len(t_) // 2] if len(t_) % 2 else 0.5 * (t_[len(t_) // 2 - 1] + t_[len(t_) // 2])
                        own = int(own + 0.5)
                        if 100000 <= own <= 2000000000 and (used == 0 or used >= own + own // 2):
                            used = own
                    inc = 1
                    if used:
                        inc = max(inc, (dt + used // 2) // used)
                    idx, ra, last_dl = idx + inc, 0, ts
            if ra:
                seg += 1
            ex["ra"][ra] += 1
            if ra == 0:
                if inc != int(round(dt / float(T))):
                    ex["inc_mism"] += 1
                if used != periodL:
                    ex["puse_own"] += 1
                k = int(round(dt / float(T)))
                dfid = fid - prev_dl_fid
                ex["fid"]["back" if dfid < 0 else "more" if dfid > k else "less" if dfid < k else "same"] += 1
            prev_dl_fid = fid
            lab = (idx % 2 == 0) if mode == "ts" else (pulse % 2 == 0)
            raw = 0 if lab else 1
            ex["n_dl"] += 1
            emit(clk + 1_000_000, "CameraControl.cpp:322", "08-CameraControl",
                 TV + "dl fidL=%d fidR=%d pulse=%d idx=%d inc=%d ra=%d dt=%d tsL=%d tsR=%d "
                 "periodL=%d puse=%d mode=%s lab=%s",
                 fid, fid, pulse, idx, inc, ra, dt, ts, ts + 4_390_000_000 + rng.randint(-5000, 5000),
                 periodL, used, mode, "T" if lab else "V")
            emit(clk + 2_000_000, "AppContext.cpp:1022", "app-AppContext",
                 TV + "push fidL=%d fidR=%d pulseEven=%d tsL=%d tsR=%d", fid, fid, 0 if lab else 1, ts, 0)
            my_pulse = pulse
            pulse += 1
            # —— 链：过载跳帧
            if rng.random() < 0.15:
                run_sk += 1
                continue
            fidx = fi
            fi += 1
            emit(clk + 5_000_000, "FiveChainAdapter.cpp:2745", "07-FiveChain",
                 TV + "served idx=%d fid=%d raw=%d sk=%d nsk=%d", fidx, fid, raw, run_sk, nsk + run_sk)
            nsk += run_sk
            ex["skips"] += run_sk
            run_sk = 0
            # —— 匹配＋自纠偏（照抄 TvPhaseGuard，K=3）
            eff = raw ^ flip
            invisible = rng.random() < 0.03
            if rng.random() < 0.5:                 # 后台方向角（只覆盖一部分帧）
                if rng.random() < 0.01:
                    theta = 60.0 if tube == 0 else -46.0          # 判错
                else:
                    theta = (-60.0 if tube == 0 else 46.0) + rng.gauss(0, 3)
                emit(clk + 8_000_000, "fc_executor.cpp:0", "07-FiveChain",
                     TV + "img idx=%d fid=%d theta=%.1f coh=0.912 npx=%d ms=4.7", fidx, fid, theta,
                     rng.randint(20000, 160000))
                if not invisible:                  # 脚本只在能定真值的帧上评估方向角
                    ex["img_n"] += 1
                    ex["img_ok"] += (0 if theta < -25.0 else 1) == tube
            weak = (not invisible) and eff == tube and rng.random() < 0.01
            gated = False
            oth, oth2, flipped = -1, -1, False
            if invisible:
                cur, oth, m, p, why, tl, zmed = 0, 0, 0, 0, 5, 0, 0.0      # 两表都 0：不打断连胜
            elif eff == tube:
                cur = rng.randint(50, 150) if weak else rng.randint(1500, 12000)
                gated = (not weak) and rng.random() < 0.03                # 匹配得上，但点全被质量门拦掉
                m = cur
                if gated:
                    p, why, zmed, oth2 = 0, 7, 0.0, 0                     # 换表对照：另一张表配 0
                else:
                    p, why, zmed = int(cur * 0.9), 0, 400.0 + rng.gauss(0, 4)
                    if weak:
                        oth2 = rng.randint(0, 30)
                tl = rng.randint(2000, 30000)
                streak = 0
            elif rng.random() < 0.95:              # 管号错：错表通常配 0
                cur, oth = 0, rng.randint(1500, 12000)
                streak += 1
                if streak >= 3:
                    streak, flip, flipped = 0, flip ^ 1, True
                    ex["flips"] += 1
                    emit(clk + 6_500_000, "fc_executor.cpp:491", "07-FiveChain",
                         "[FC-TVPHASE] T/V \u7ba1\u53f7\u76f8\u4f4d\u81ea\u7ea0\u504f\uff1a\u7ffb\u8f6c"
                         "\uff08\u5e27 %d\uff1b\u5f53\u524d\u8868\u5339\u914d 0\u3001\u53e6\u4e00\u5f20"
                         "\u8868 %d\uff1b\u7d2f\u8ba1\u7ffb\u8f6c %d \u6b21\uff09", fidx, oth, ex["flips"],
                         lvl="warning")
                if flipped:
                    m, p, why = oth, int(oth * 0.9), 0
                    tl, zmed = rng.randint(2000, 30000), 400.0 + rng.gauss(0, 4)
                else:
                    m, p, why, tl, zmed = 0, 0, 5, rng.randint(2000, 30000), 0.0
            elif rng.random() < 0.5:               # 管号错、错表却配出极少量＝噪点行
                cur, oth2 = rng.randint(8, 40), rng.randint(1500, 12000)
                m, p, why = cur, int(cur * 0.8), 0
                tl, zmed = rng.randint(500, 3000), rng.uniform(60, 1500)
                streak = 0                          # 有匹配＝被当成「相位对」的证据，连胜清零
            else:                                   # 管号错、错表配出大量过不了质量门的垃圾
                cur = rng.randint(1500, 6000)
                oth2 = rng.randint(2 * cur, 2 * cur + 8000)          # 换表对照：真表配得远多
                m, p, why, zmed = cur, 0, 7, 0.0
                tl = rng.randint(2000, 30000)
                streak = 0                          # 同样被当成「相位对」的证据
            emit(clk + 6_000_000, "fc_executor.cpp:2508", "07-FiveChain",
                 TV + "match idx=%d raw=%d eff=%d cur=%d oth=%d st=%d", fidx, raw, eff, cur, oth, flip)
            emit(clk + 7_000_000, "fc_executor.cpp:0", "07-FiveChain",
                 TV + "rec idx=%d eff=%d m=%d tl=%d tr=%d seg=%d dg=%d p=%d why=%d oth2=%d "
                 "zmed=%.1f zmin=%.1f zmax=%.1f",
                 fidx, eff, m, tl, tl, rng.randint(50, 400), 0, p, why, oth2, zmed,
                 zmed * 0.95 if zmed else 0.0, zmed * 1.05 if zmed else 0.0)
            # —— 记账（与被测脚本的指标定义一一对应）
            ex["n_rec"] += 1
            if p > 0 and ex["first_i"] is None:
                ex["first_i"] = ex["n_rec"] - 1
            if p <= 0:
                ex["zero_n"] += 1
                ex["zero_wrong"] += (tube != eff) and not invisible     # 脚本只计能定真值的帧
            if why == 5 and cur == 0 and oth == 0:      # 两表都 0＝真值无从得知，先归「不可见」
                ex["w5_invis"] += 1
            elif why == 5 and tube != eff:
                ex["w5_wrong"] += 1
            if not invisible:
                ex["truth_n"] += 1
                ex["weak_n"] += weak or gated
                ex["eff_ok"] += eff == tube
                dmap = (0 if my_pulse % 2 == 0 else 1) ^ tube
                if last_dl_map is not None and last_dl_map != dmap:
                    ex["dl_chg"] += 1
                last_dl_map = dmap
                tmap = (idx % 2) ^ tube
                if seg in last_ts_map and last_ts_map[seg] != tmap:
                    ex["ts_chg"] += 1
                last_ts_map[seg] = tmap
                ex["segs"].add(seg)
                if p > 0 and m <= 200 and tube == (eff ^ 1):
                    ex["phantom_wrong"] += 1
        emit(t0 + n_pulse * T + 20_000_000, "StateMachine.cpp:114", "10-StateMachine",
             "[StateMachine] ScanMarkerLaser \u2192 Standby")
        E.append(ex)
    return L, E
