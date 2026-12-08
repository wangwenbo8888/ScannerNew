# -*- coding: utf-8 -*-
"""
analyze.py -- T/V 激光管号诊断日志分析（261207；真机验证用）

用法（在仓库任意位置都可以，路径相对本文件）:
  report.cmd                       今天的日志、全部扫描趟（等价于 analyze.py 00:00:00 --csv）
  report.cmd 14:30:00 [--detail]   今天的日志，只看该时刻之后的扫描趟
  report.cmd --selftest            用已知答案的合成日志自检本脚本（多个随机种子）
  python analyze.py [HH:MM:SS] [日志路径] [--csv [逐帧.csv]] [--detail]

默认读 <仓库>\\build\\bin\\Release\\logs\\jmw_<日期>.log，自 00:00:00 起；只统计
「Standby → ScanMarkerLaser … → Standby」之间的扫描趟。主程序须用同目录的 run_scan.cmd 启动
（JMW_FC_TVDIAG=1）。报告副本与逐帧明细写到 %TEMP%\\opencode\\tv_diag\\（不写进仓库）。
各行的含义与真值口径见 analyze_core.py 文件头；合成日志生成器见 synth_log.py。
"""
import collections
import datetime
import os
import re
import sys

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_core as core  # noqa: E402

# <仓库>＝本文件向上五级（modules\07_PipelineManager\tests\tools\tv_diag）
_REPO = os.path.normpath(os.path.join(HERE, "..", "..", "..", "..", ".."))
LOGDIR = os.path.join(_REPO, "build", "bin", "Release", "logs")
OUTDIR = os.path.join(os.environ.get("TEMP", "."), "opencode", "tv_diag")   # 报告落点：不写进仓库


def hms(t):
    return "%02d:%02d:%06.3f" % (int(t // 3600) % 24, int(t % 3600 // 60), t % 60) if t is not None else "-"


def pct(a, b):
    return "%5.1f%%" % (100.0 * a / b) if b else "   n/a"


def fmt_counter(c, order=None):
    keys = order if order is not None else sorted(c, key=lambda k: (str(type(k)), k))
    return "  ".join("%s:%d" % (k, c[k]) for k in keys if c.get(k)) or "(无)"


def report(sessions, path, t0, detail=False):
    print("=" * 100)
    print("T/V 管号诊断分析    日志: %s    自 %s 起    扫描趟数: %d" % (path, t0, len(sessions)))
    if not sessions:
        print("这段时间没有扫描趟。确认：① 主程序是用 run_scan.cmd 启动的（JMW_FC_TVDIAG=1）"
              "② 时刻是今天日志里的时刻 ③ 日志路径没传错")
        return
    Rs = [core.analyze(s) for s in sessions]
    modes = collections.Counter()
    for s in sessions:
        modes.update(s["modes"])
    print("主程序管号判法: " + (", ".join("%s×%d 帧" % (k, v) for k, v in modes.items()) or "无交付诊断行")
          + "    （ts＝按相机时间戳数脉冲，261208 起为缺省；cnt＝交付脉冲计数，JMW_FC_TVMODE=cnt 回退）")
    print("真管号没有设备侧来源，由匹配结果反推：生效表匹配>200 对＝管号对；生效表 0 而另一张表>0＝管号错；"
          "小匹配帧看换表对照。")
    print()
    print("[1] 每趟概览")
    print(" 趟  开始         交付对  入链帧 链跳帧 配对未命中 翻转 | 首个激光点: 第几个处理帧 / 开扫后几秒 | 零点帧   | 最长连续无点")
    for i, (s, R) in enumerate(zip(sessions, Rs), 1):
        first = ("第 %d 个 / %.2f s" % (R["first_i"], R["first_dt"])) if R["first_i"] is not None else "整趟无点"
        print(" %2d  %s  %6d  %6d  %6d  %7d  %3d | %-28s | %4d %s | %4d 帧 @%s" % (
            i, hms(R["t0"])[:8], R["n_dl"], R["n_srv"], R["skips"], R["pairmiss"], len(R["flips"]),
            first, R["zero_n"], pct(R["zero_n"], R["n_rec"]), R["longest_zero"],
            hms(R["longest_zero_t"])[:8] if R["longest_zero_t"] is not None else "-"))
        pre = R["pre_why"]
        if R["first_i"]:
            print("       开扫到首点之间 %d 帧: %s" % (R["first_i"], fmt_counter(pre, ["管号错", "激光不可见"])))
        if R["longest_zero"]:
            print("       最长无点段的原因: %s" % fmt_counter(R["longest_zero_why"], ["管号错", "激光不可见"]))
    print()
    print("[2] 管号判法对比（只计能定出真值的帧；一致率已扣除「起始锚点」这个未知量）")
    print(" 趟  真值帧 | 实际生效管号正确 | 交付计数奇偶: 一致  滑相次数 | 时间轴奇偶: 一致  锚点段  段内出错 | 图像方向角: 覆盖  直接一致")
    for i, R in enumerate(Rs, 1):
        print(" %2d  %6d | %s %6d/%-6d | %s  %5d      | %s  %4d   %4d     | %5d  %s" % (
            i, R["truth_n"], pct(R["eff_ok"], R["truth_n"]), R["eff_ok"], R["truth_n"],
            pct(R["dl_ok"], R["dl_n"]), R["dl_chg"], pct(R["ts_ok"], R["ts_n"]), R["ts_segs"],
            R["ts_chg"], R["img_n"], pct(R["img_raw_ok"], R["img_n"])))
    print(" 读法：「滑相次数／段内出错」是中途判错的次数（交付计数按整趟、时间轴按每个锚点段取多数映射）。")
    print("       时间轴法成立 ⇒ 段内出错接近 0、每趟翻转只剩开扫定锚那一下；交付计数的滑相次数＝它错的总次数。")
    print("       「实际生效管号正确」是管线真实用对管号的比例——错的那部分帧要么没点、要么是噪点。")
    print()
    print("[3] 时间戳质量（08 交付行）")
    print(" 趟  周期(离线估计)  紧贴整数倍  最大偏差  | 间隔倍数 1 / 2 / 3 / 4-6 / >=7 | 周期估计被带偏 → 其中数错 | 步进≠离线复算 | 重锚 首帧/倒退/长间隔 | L-R时差偏离 p50/最大 | 帧号差 多/少/回退")
    for i, R in enumerate(Rs, 1):
        if not R["n_dl"]:
            print(" %2d  (无交付诊断行)" % i)
            continue
        ra, kh, fid = R["ra"], R["kh"], R["fid"]
        nadv = sum(v for k, v in kh.items())
        print(" %2d  %9.1f us   %s   %5.1f%%   | %6d / %5d / %5d / %5d / %5d | %6d → %6d        | %6d        | %3d / %3d / %3d       | %7.1f / %7.1f us | %d/%d/%d" % (
            i, R["T_ns"] / 1000.0, pct(R["tight"], nadv), 100.0 * R["maxfrac"],
            kh[1], kh[2], kh[3], kh[4] + kh[5] + kh[6], kh[7],
            R["polluted"], R["inc_mism_pol"], R["inc_mism"], ra[1], ra[2], ra[3],
            R["lr_skew_us"][0], R["lr_skew_us"][1], fid["more"], fid["less"], fid["back"]))
        print("       时钟自估接管 %d 帧（外部周期估计被带偏时由时钟自估顶上）" % R["puse_own"])
        if R["anom"]:
            print("       时间戳不贴整数倍的帧（至多 5 个）: " + "; ".join(
                "%s fid=%d dt=%.2fT inc=%d" % (hms(d["t"])[:8], d["fid"], d["dt"] / R["T_ns"], d["inc"])
                for _, d in R["anom"][:5]))
    print(" 读法：「紧贴整数倍」高 ⇒ 时间戳锁在触发瞬间、时间轴法的前提成立；「周期估计被带偏」是近 8 差中位数")
    print("       混入多周期差的帧（成串丢帧时出现），「其中数错」是它真造成程序步进错误的帧数——要改进就改这里。")
    print("       帧号差＝相邻两对交付的左相机帧号之差 对 时间轴脉冲数：相同＝正常（丢帧的帧号已被相机消耗）；")
    print("       少＝相机出的帧比脉冲少（相机漏触发）；多＝时间轴漏数或有多余的帧。")
    print()
    print("[4] 没出激光点的原因（逐帧 why 码）")
    tot = collections.Counter()
    for i, R in enumerate(Rs, 1):
        tot.update({k: v for k, v in R["zero_why"].items()})
        print(" 趟 %2d  零点 %4d / %4d 帧 %s | %s" % (
            i, R["zero_n"], R["n_rec"], pct(R["zero_n"], R["n_rec"]),
            fmt_counter(R["zero_why"], ["管号错", "激光不可见"] + [core.WHY[k] for k in range(1, 8)])))
        print("         其中「匹配0对」细分: 管号错 %d（本可出点） / 激光不可见 %d（两表都 0） / 无法判定 %d" % (
            R["w5_wrong"], R["w5_invis"], R["w5_n"] - R["w5_wrong"] - R["w5_invis"]))
    print(" 合计: " + fmt_counter(tot, ["管号错", "激光不可见"] + [core.WHY[k] for k in range(1, 8)]))
    print()
    print("[5] 噪点候选")
    for i, R in enumerate(Rs, 1):
        ph = R["phantom"]
        st = collections.Counter(x["status"] for x in ph)
        print(" 趟 %2d  (a) 小匹配却出了点（匹配≤200 且有三维点）: %3d 帧 | 错表(确认) %d / 管号对但匹配少 %d / 无法判定 %d"
              "    (b) 深度离群: %d 帧   三维点合计 %d" % (
                  i, len(ph), R["phantom_wrong"], st.get("管号对、匹配少", 0), st.get("无法判定", 0),
                  len(R["depth_out"]), R["pts_total"]))
        for x in ph[:12] if detail else [x for x in ph if x["status"].startswith("错表")][:6]:
            r = x["r"]
            print("        %s  %s  idx=%-6d eff=%s truth=%s  匹配 %d → 三维点 %d  另一张表 %s  深度中位 %.1f" % (
                x["status"], hms(r["t"])[:8], r["idx"], r["eff"], r["truth"], r["m"], r["p"],
                r["oth2"] if r["oth2"] >= 0 else "-", r["zmed"]))
        for dev, r, med in (R["depth_out"][:8] if detail else R["depth_out"][:3]):
            print("        深度离群 %s  idx=%-6d 三维点 %d  深度中位 %.1f（邻帧 %.1f，偏离 %.0f%%）" % (
                hms(r["t"])[:8], r["idx"], r["p"], r["zmed"], med, 100.0 * dev))
        if R["many_few"]:
            r = max(R["many_few"], key=lambda x: x["m"])
            print("        (c) 匹配>200 但只有不到 20% 变成三维点: %d 帧（最大的一帧 idx=%d 匹配 %d → 三维点 %d，真值 %s）" % (
                len(R["many_few"]), r["idx"], r["m"], r["p"], r["truth"] if r["truth"] is not None else "?"))
    print()
    print("[6] 自纠偏翻转 / 重锚事件")
    for i, (s, R) in enumerate(zip(sessions, Rs), 1):
        ev = [("翻转", f["t"], "帧 %d：当前表 0、另一张表 %d" % (f["idx"], f["oth"])) for f in s["flips"]]
        ev += [("重锚", d["t"], "%s（时间轴序号归 0）" % core.RA[d["ra"]]) for d in s["dl"]
               if d["ra"] in (2, 3)]
        ev.sort(key=lambda e: e[1])
        print(" 趟 %2d  共 %d 次翻转、%d 次中途重锚%s" % (
            i, len(s["flips"]), sum(1 for e in ev if e[0] == "重锚"),
            "" if (detail or len(ev) <= 8) else "（列前 8 个，--detail 看全部）"))
        for kind, t, what in (ev if detail else ev[:8]):
            print("        %s  %s  开扫后 %6.2f s" % (kind, hms(t)[:8], t - R["t0"]))
    print()
    if any(R["unjoined"] for R in Rs):
        print("注意: 有 %d 个入链帧在日志里找不到对应的交付行（帧号回退或日志截断），这些帧不参与判法对比。"
              % sum(R["unjoined"] for R in Rs))


def selftest():
    import synth_log
    checks = [("n_dl", "n_dl"), ("n_srv", "n_rec"), ("n_rec", "n_rec"), ("skips", "skips"),
              ("truth_n", "truth_n"), ("truth_n_excl_weak", "truth_strong"), ("eff_ok", "eff_ok"),
              ("dl_n", "truth_n"), ("dl_chg", "dl_chg"), ("ts_n", "truth_n"), ("ts_chg", "ts_chg"),
              ("ts_segs", "segs"), ("img_n", "img_n"), ("img_raw_ok", "img_ok"),
              ("flips_n", "flips"), ("inc_mism", "inc_mism"), ("ra", "ra"),
              ("phantom_wrong", "phantom_wrong"), ("first_i", "first_i"), ("zero_n", "zero_n"),
              ("w5_wrong", "w5_wrong"), ("w5_invis", "w5_invis"), ("zero_wrong", "zero_wrong"), ("fid", "fid"),
              ("puse_own", "puse_own")]
    n_bad, n_cmp, n_sess = 0, 0, 0
    for seed in (1, 2, 3, 5, 7, 11):
        lines, E = synth_log.generate(seed=seed)
        S = core.parse(lines, "00:00:00")
        if len(S) != len(E):
            print("seed %d: 解析出 %d 趟，应为 %d" % (seed, len(S), len(E)))
            n_bad += 1
            continue
        for si, (s, ex) in enumerate(zip(S, E), 1):
            n_sess += 1
            R = core.analyze(s)
            R["flips_n"] = len(R["flips"])
            R["ra"] = {k: R["ra"].get(k, 0) for k in range(4)}
            ex["segs"] = len(ex["segs"])
            ex["ra"] = {k: ex["ra"].get(k, 0) for k in range(4)}
            fk = ("more", "less", "back", "same")
            R["fid"] = {k: R["fid"].get(k, 0) for k in fk}
            ex["fid"] = {k: ex["fid"].get(k, 0) for k in fk}
            ex["truth_strong"] = ex["truth_n"] - ex["weak_n"]
            for rk, ek in checks:
                n_cmp += 1
                if R[rk] != ex[ek]:
                    n_bad += 1
                    print("  MISMATCH seed=%d 趟%d  %s: 脚本=%s  期望=%s" % (seed, si, rk, R[rk], ex[ek]))
    print("自检: %d 趟合成日志 × %d 项指标 = %d 次比对，不一致 %d 次 -> %s" % (
        n_sess, len(checks), n_cmp, n_bad, "PASS" if n_bad == 0 else "FAIL"))
    return 1 if n_bad else 0


class _Tee:
    """stdout 同时落一份文件（报告副本）"""

    def __init__(self, path, stdout):
        self.f, self.stdout = open(path, "w", encoding="utf-8"), stdout

    def write(self, s):
        self.stdout.write(s)
        self.f.write(s)

    def flush(self):
        self.stdout.flush()
        self.f.flush()


def _stamp():
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


def main(argv):
    if "--selftest" in argv:
        return selftest()
    pos = [a for a in argv if not a.startswith("--")]
    t0 = pos[0] if pos and re.match(r"^\d\d:\d\d:\d\d$", pos[0]) else "00:00:00"
    path = next((a for a in pos if a != t0), None) or os.path.join(
        LOGDIR, "jmw_%s.log" % datetime.date.today().isoformat())
    if not os.path.exists(path):
        print("找不到日志: %s" % path)
        return 2
    os.makedirs(OUTDIR, exist_ok=True)
    report_path = os.path.join(OUTDIR, "report_%s.txt" % _stamp())
    real_stdout = sys.stdout
    sessions = core.parse(core.load_lines(path, t0), t0)
    sys.stdout = _Tee(report_path, real_stdout)
    try:
        report(sessions, path, t0, detail="--detail" in argv)
    finally:
        sys.stdout.flush()
        sys.stdout = real_stdout
    print("报告副本: %s" % report_path)
    if "--csv" in argv:
        out = argv[argv.index("--csv") + 1] if len(argv) > argv.index("--csv") + 1 and not argv[argv.index("--csv") + 1].startswith("--") else None
        out = out or os.path.join(OUTDIR, "rows_%s.csv" % _stamp())
        import csv
        with open(out, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            for s in sessions:
                cols, rows = core.csv_rows(core.analyze(s))
                w.writerow(["趟 开始 %s" % hms(s["t0"])] + [""] * (len(cols) - 1))
                w.writerow(cols)
                w.writerows(rows)
        print("逐帧明细已写出: %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
