# -*- coding: utf-8 -*-
"""analyze_core.py -- T/V 激光管号诊断日志：解析与逐项计算（被 analyze.py 调用；不含任何打印）

诊断行（主程序 JMW_FC_TVDIAG=1 时写；缺哪种就少哪项）：
  08 交付   [T/V诊断] dl fidL= fidR= pulse= idx= inc= ra= dt= tsL= tsR= periodL= mode= lab=
     pulse＝交付计数；idx＝时间轴序号；inc＝本步脉冲增量；ra＝重锚原因(0无 1首帧 2时间戳倒退
     3长间隔)；dt＝距上一对的时间差 ns；mode＝ts/cnt＝本帧管号用的判法；lab＝贴上的管号 T/V
  07 入链   [T/V诊断] served idx= fid= raw= sk= nsk=        sk＝本次取帧链跳过的帧数；nsk＝累计
  07 方向角 [T/V诊断] img idx= fid= theta= coh= npx= ms=    （后台线程；负≈T 正≈V）
  07 匹配   [T/V诊断] match idx= raw= eff= cur= oth= st=    cur＝生效表的匹配数；oth＝当前表为 0
                                                                时另一张表的重试数（未重试＝-1）
  07 重建   [T/V诊断] rec idx= eff= m= tl= tr= seg= dg= p= why= oth2= zmed= zmin= zmax=
     m＝用于重建的匹配数；tl/tr＝左右目提取到的激光点数；p＝质量门后的三维点数；
     oth2＝小匹配帧（m≤200）用另一张表重试的匹配数（未重试＝-1）；
     why＝没出点的原因（0 出点了 1 读图失败 2 前段失败 3 缺温表 4 匹配算子失败 5 匹配 0 对
          6 重建无产出 7 质量门全拦）
  07 翻转   [FC-TVPHASE] …相位自纠偏：翻转（帧 N；当前表匹配 0、另一张表 M；累计翻转 k 次）

真值（每帧的「真管号」）没有设备侧来源，由匹配结果反推，带置信度。回放实证错表不只会配 0：
也会配出极少量（沙盒约 30 对、真机 10~42 点＝噪点行）或大量过不了质量门的垃圾（匹配上千、点 0），
所以必须同时看「有没有点留下」和「换表对照 oth2」：
  strong   生效表匹配 > STRONG 且有三维点留下 → 管号对
  strong   匹配 ≤ STRONG 且另一张表 ≥ max(1000, 5×) → 管号错（错表配出的极少量＝噪点行）
  strong   匹配 > STRONG 却没出点，且另一张表 ≥ 2× → 管号错（垃圾匹配全被质量门拦掉）
  inferred 生效表 0、另一张表 > 0 → 管号错
  weak     有匹配、另一张表不明显更多 → 暂按管号对（不下结论；含「匹配得上但点全被门拦」）
  none     两张表都 0（激光不可见）或无对照 → 不计入判法评估

管号编码：0＝T（左斜）1＝V（右斜），与程序一致。管号＝pulse/idx 的奇偶：偶＝T。
"""
import collections
import re
import statistics

STRONG = 200            # 「匹配数超过它＝管号对」的门槛（与 fc_executor.cpp kTvDiagSmallMatch 同）
IMG_COH_MIN = 0.5       # 图像方向角可用的一致性下限
IMG_THR_DEG = 25.0      # |theta| 超过它才判 T/V（沙盒：T −74~−56°、V +45~+59°）
WHY = {0: "出点了", 1: "读图失败", 2: "前段失败", 3: "缺温表", 4: "匹配算子失败",
       5: "匹配0对", 6: "重建无产出", 7: "质量门全拦"}
RA = {0: "推进", 1: "首帧", 2: "时间戳倒退", 3: "长间隔"}

TV = "[T/V\u8bca\u65ad] "                       # [T/V诊断]
RE_HEAD = re.compile(r"^\[(\d\d):(\d\d):(\d\d)\.(\d{3})\]\[\w+\]\[jmw\]\[([^\]]+)\] (.*)$")
DL = re.compile(r"dl fidL=(\d+) fidR=(\d+) pulse=(\d+) idx=(\d+) inc=(\d+) ra=(\d) dt=(\d+) "
                r"tsL=(\d+) tsR=(\d+) periodL=(\d+) puse=(\d+) mode=(\w+) lab=(\w)")
SRV = re.compile(r"served idx=(\d+) fid=(\d+) raw=(-?\d+) sk=(\d+) nsk=(\d+)")
IMG = re.compile(r"img idx=(\d+) fid=(\d+) theta=(-?[\d.]+) coh=([\d.]+) npx=(\d+) ms=([\d.]+)")
MAT = re.compile(r"match idx=(\d+) raw=(-?\d+) eff=(-?\d+) cur=(\d+) oth=(-?\d+) st=(\d+)")
REC = re.compile(r"rec idx=(\d+) eff=(-?\d+) m=(\d+) tl=(\d+) tr=(\d+) seg=(\d+) dg=(\d+) p=(\d+) "
                 r"why=(\d+) oth2=(-?\d+) zmed=(-?[\d.]+) zmin=(-?[\d.]+) zmax=(-?[\d.]+)")
FLIP = re.compile(r"\[FC-TVPHASE\] [^\n]*\uff1a\u7ffb\u8f6c\uff08\u5e27 (\d+)\uff1b\u5f53\u524d\u8868"
                  r"\u5339\u914d (\d+)\u3001\u53e6\u4e00\u5f20\u8868 (\d+)")
START = re.compile(r"\[StateMachine\] Standby\D*ScanMarkerLaser")
STOP = re.compile(r"\[StateMachine\] ScanMarkerLaser\D*Standby")
PAIRMISS = re.compile(r"\u65f6\u95f4\u6233\u76f4\u914d\u672a\u547d\u4e2d\u4e22\u65e7")       # 时间戳直配未命中丢旧
PAIRHIT = re.compile(r"\u65f6\u95f4\u6233\u76f4\u914d\u547d\u4e2d\uff1aL\.fid=\d+ R\.fid=\d+ d=(-?\d+)ns")


def _new_session(t):
    return dict(t0=t, t1=None, dl=[], srv={}, img={}, mat={}, rec={}, flips=[], sm=[],
                pairmiss=0, hitd=[], modes=collections.Counter())


def parse(lines, t0):
    """lines：日志行（str）；t0：'HH:MM:SS' 起算。返回按开始时间排序的扫描趟列表。"""
    S, cur = [], None
    for s in lines:
        if len(s) < 40 or s[0] != "[" or s[1:9] < t0:
            continue
        m = RE_HEAD.match(s)
        if not m:
            continue
        msg = m.group(6)
        if "[StateMachine]" in msg:
            t = (int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
                 + int(m.group(4)) / 1000.0)
            sm = msg[msg.find("[StateMachine]"):]
            if START.search(msg):
                cur = _new_session(t)
                cur["sm"].append(sm)
                S.append(cur)
            elif cur is not None:
                cur["sm"].append(sm)
                if STOP.search(msg):
                    cur["t1"] = t
                    cur = None
            continue
        if cur is None:
            continue
        t = (int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
             + int(m.group(4)) / 1000.0)
        i = msg.find(TV)
        if i >= 0:
            rest = msg[i + len(TV):]
            if rest.startswith("dl "):
                g = DL.match(rest)
                if g:
                    cur["dl"].append(dict(t=t, fid=int(g.group(1)), fidR=int(g.group(2)),
                                          pulse=int(g.group(3)), idx=int(g.group(4)), inc=int(g.group(5)),
                                          ra=int(g.group(6)), dt=int(g.group(7)), tsL=int(g.group(8)),
                                          tsR=int(g.group(9)), periodL=int(g.group(10)),
                                          puse=int(g.group(11)), mode=g.group(12), lab=g.group(13)))
                    cur["modes"][g.group(12)] += 1
            elif rest.startswith("served "):
                g = SRV.match(rest)
                if g:
                    cur["srv"][int(g.group(1))] = dict(t=t, fid=int(g.group(2)), raw=int(g.group(3)),
                                                       sk=int(g.group(4)), nsk=int(g.group(5)))
            elif rest.startswith("img "):
                g = IMG.match(rest)
                if g:
                    cur["img"][int(g.group(1))] = dict(t=t, fid=int(g.group(2)), theta=float(g.group(3)),
                                                       coh=float(g.group(4)), npx=int(g.group(5)),
                                                       ms=float(g.group(6)))
            elif rest.startswith("match "):
                g = MAT.match(rest)
                if g:
                    cur["mat"][int(g.group(1))] = dict(t=t, raw=int(g.group(2)), eff=int(g.group(3)),
                                                       cur=int(g.group(4)), oth=int(g.group(5)),
                                                       st=int(g.group(6)))
            elif rest.startswith("rec "):
                g = REC.match(rest)
                if g:
                    cur["rec"][int(g.group(1))] = dict(t=t, eff=int(g.group(2)), m=int(g.group(3)),
                                                       tl=int(g.group(4)), tr=int(g.group(5)),
                                                       seg=int(g.group(6)), dg=int(g.group(7)),
                                                       p=int(g.group(8)), why=int(g.group(9)),
                                                       oth2=int(g.group(10)), zmed=float(g.group(11)),
                                                       zmin=float(g.group(12)), zmax=float(g.group(13)))
            continue
        if "[FC-TVPHASE]" in msg and "\u7ffb\u8f6c\uff08\u5e27" in msg:      # ：翻转（帧
            g = FLIP.search(msg)
            if g:
                cur["flips"].append(dict(t=t, idx=int(g.group(1)), cur=int(g.group(2)),
                                         oth=int(g.group(3))))
        elif PAIRMISS.search(msg):
            cur["pairmiss"] += 1
        elif PAIRHIT.search(msg):
            cur["hitd"].append(int(PAIRHIT.search(msg).group(1)))
    return S


def truth_of(eff, cur, oth, oth2, p):
    """(真管号, 置信度)；真管号 None＝无法判定。cur/oth 来自 match 行；oth2/p 来自 rec 行。
    oth2 只在「匹配 ≤ STRONG」或「没出点」的帧上才有（其余为 -1）。"""
    if cur > STRONG:
        if oth2 >= max(1000, 5 * cur):
            return eff ^ 1, "strong"            # 有对照且另一张表多得多
        if p > 0:
            return eff, "strong"                # 匹配多且有点留下
        if oth2 >= 0:                           # 匹配多却没出点：看对照
            return (eff ^ 1, "strong") if oth2 >= 2 * cur else (eff, "weak")
        return None, "none"
    if cur == 0:
        return (eff ^ 1, "inferred") if oth > 0 else (None, "none")
    if oth2 >= max(1000, 5 * cur):              # 0 < cur <= STRONG
        return eff ^ 1, "strong"                # 错表配出的极少量＝噪点行
    if p > 0 or oth2 == 0:
        return eff, "weak"
    return None, "none"


def _mapping_stats(pairs):
    """pairs：[(组号, 映射值)]。映射值＝某判法的标签 XOR 真值；同一组内应恒定（组＝锚点段）。
    返回 (帧数, 与组内多数映射一致的帧数, 组内相邻两次映射变化次数, 组数)"""
    if not pairs:
        return 0, 0, 0, 0
    by = collections.defaultdict(collections.Counter)
    for g, mv in pairs:
        by[g][mv] += 1
    ok = sum(c.most_common(1)[0][1] for c in by.values())
    ch, last = 0, {}
    for g, mv in pairs:
        if g in last and last[g] != mv:
            ch += 1
        last[g] = mv
    return len(pairs), ok, ch, len(by)


def analyze(s):
    """一趟的全部指标（dict）。"""
    R = {}
    dl = s["dl"]
    seg = 0
    for d in dl:
        if d["ra"]:
            seg += 1
        d["seg"] = seg
    by_fid = collections.defaultdict(list)
    for i, d in enumerate(dl):
        by_fid[d["fid"]].append(i)

    rows = []
    for idx in sorted(s["rec"]):
        rc, mt, sv, im = s["rec"][idx], s["mat"].get(idx), s["srv"].get(idx), s["img"].get(idx)
        r = dict(idx=idx, t=rc["t"], eff=rc["eff"], m=rc["m"], p=rc["p"], why=rc["why"],
                 tl=rc["tl"], zmed=rc["zmed"], oth2=rc["oth2"], cur=None, oth=None, raw=None,
                 fid=None, dl=None, theta=None, coh=None, truth=None, conf="none")
        if mt is not None:
            r.update(t=mt["t"], cur=mt["cur"], oth=mt["oth"])
        if sv is not None:
            r.update(fid=sv["fid"], raw=sv["raw"])
            cand = by_fid.get(sv["fid"])
            if cand:
                r["dl"] = dl[min(cand, key=lambda i: abs(dl[i]["t"] - sv["t"]))]
        if mt is not None:
            r["truth"], r["conf"] = truth_of(r["eff"], mt["cur"], mt["oth"], rc["oth2"], rc["p"])
        if im is not None:
            r.update(theta=im["theta"], coh=im["coh"])
        rows.append(r)
    R["rows"] = rows
    R["t0"], R["t1"] = s["t0"], s["t1"]
    R["n_dl"], R["n_srv"], R["n_rec"] = len(dl), len(s["srv"]), len(rows)
    R["skips"] = sum(v["sk"] for v in s["srv"].values())
    R["pairmiss"], R["flips"] = s["pairmiss"], s["flips"]
    R["modes"] = s["modes"]
    R["unjoined"] = sum(1 for r in rows if r["fid"] is not None and r["dl"] is None)

    tr = [r for r in rows if r["truth"] is not None]
    R["truth_n"] = len(tr)
    R["truth_n_excl_weak"] = sum(1 for r in tr if r["conf"] != "weak")
    R["eff_ok"] = sum(1 for r in tr if r["eff"] == r["truth"])
    R["wrong_rows"] = [r for r in tr if r["eff"] != r["truth"]]
    pdl = [(0, (0 if r["dl"]["pulse"] % 2 == 0 else 1) ^ r["truth"]) for r in tr if r["dl"] is not None]
    R["dl_n"], R["dl_ok"], R["dl_chg"], _ = _mapping_stats(pdl)
    pts = [(r["dl"]["seg"], (r["dl"]["idx"] % 2) ^ r["truth"]) for r in tr if r["dl"] is not None]
    R["ts_n"], R["ts_ok"], R["ts_chg"], R["ts_segs"] = _mapping_stats(pts)
    pim = [(0, ((0 if r["theta"] < -IMG_THR_DEG else 1) ^ r["truth"])) for r in tr
           if r["theta"] is not None and r["coh"] >= IMG_COH_MIN and abs(r["theta"]) >= IMG_THR_DEG]
    R["img_n"], R["img_ok"], _, _ = _mapping_stats(pim)
    R["img_raw_ok"] = sum(1 for r in tr if r["theta"] is not None and r["coh"] >= IMG_COH_MIN
                          and abs(r["theta"]) >= IMG_THR_DEG
                          and (0 if r["theta"] < 0 else 1) == r["truth"])

    # ---- 激光点：首点延迟、零点占比、最长无点段
    fi = next((i for i, r in enumerate(rows) if r["p"] > 0), None)
    R["first_i"] = fi
    R["first_dt"] = (rows[fi]["t"] - s["t0"]) if fi is not None else None
    R["first_t"] = rows[fi]["t"] if fi is not None else None
    pre = rows[:fi] if fi is not None else rows

    def why_of(r):
        if r["truth"] is not None and r["truth"] != r["eff"]:
            return "管号错"
        if r["why"] == 5 and r["cur"] == 0 and (r["oth"] or 0) == 0:
            return "激光不可见"
        return WHY.get(r["why"], "?%d" % r["why"])
    R["pre_why"] = collections.Counter(why_of(r) for r in pre)
    zero = [r for r in rows if r["p"] <= 0]
    R["zero_n"] = len(zero)
    R["zero_why"] = collections.Counter(why_of(r) for r in zero)
    R["zero_wrong"] = sum(1 for r in zero if r["truth"] is not None and r["truth"] != r["eff"])   # 本可出点却没出的帧
    R["w5_wrong"] = sum(1 for r in zero if r["why"] == 5 and r["truth"] is not None and r["truth"] != r["eff"])
    R["w5_invis"] = sum(1 for r in zero if r["why"] == 5 and r["cur"] == 0 and (r["oth"] or 0) == 0)
    R["w5_n"] = sum(1 for r in zero if r["why"] == 5)
    best, run = None, []
    for r in rows + [None]:
        if r is not None and r["p"] <= 0:
            run.append(r)
            continue
        if run and (best is None or len(run) > len(best)):
            best = list(run)
        run = []
    R["longest_zero"] = len(best) if best else 0
    R["longest_zero_t"] = best[0]["t"] if best else None
    R["longest_zero_why"] = collections.Counter(why_of(r) for r in best) if best else {}
    R["pts_total"] = sum(r["p"] for r in rows)
    R["many_few"] = [r for r in rows if r["m"] > STRONG and r["p"] < 0.2 * r["m"]]   # 匹配多、出点少
    R["pts_lost"] = sum(1 for r in R["wrong_rows"])      # 管号错而没出点的真值帧（已翻转取回的除外）

    # ---- 噪点候选：小匹配却出了点；门后点深度相对邻帧离群
    ph = []
    for r in rows:
        if r["p"] > 0 and r["m"] <= STRONG:
            st = ("\u9519\u8868\uff08\u786e\u8ba4\uff09" if r["truth"] == (r["eff"] ^ 1) else
                  ("\u7ba1\u53f7\u5bf9\u3001\u5339\u914d\u5c11" if r["truth"] == r["eff"] else "\u65e0\u6cd5\u5224\u5b9a"))
            ph.append(dict(r=r, status=st))
    R["phantom"] = ph
    R["phantom_wrong"] = sum(1 for x in ph if x["status"].startswith("\u9519\u8868"))
    big = [r for r in rows if r["p"] >= 100]
    out = []
    for i, r in enumerate(rows):
        if r["p"] < 50 or r["dl"] is None and False:
            continue
        nb = [b["zmed"] for b in big if abs(b["t"] - r["t"]) <= 0.3]      # ±0.3 s 内点数 ≥100 的邻帧
        if len(nb) < 8:
            continue
        med = statistics.median(nb)
        dev = abs(r["zmed"] - med) / max(abs(med), 1e-6)
        if dev > 0.4:
            out.append((dev, r, med))
    out.sort(key=lambda x: -x[0])
    R["depth_out"] = out[:15]

    # ---- 时间戳质量（交付行）
    singles = [d["dt"] for d in dl if d["ra"] == 0 and d["inc"] == 1 and d["dt"] > 0]
    if len(singles) < 5:
        singles = [d["dt"] for d in dl if d["ra"] == 0 and d["dt"] > 0]
    T = statistics.median(singles) if singles else 0.0
    R["T_ns"] = T
    kh, tight, maxfrac, polluted, mism, mis_pol, anom = collections.Counter(), 0, 0.0, 0, 0, 0, []
    ra_c = collections.Counter()
    for d in dl:
        ra_c[d["ra"]] += 1
        if d["ra"] != 0 or T <= 0:
            continue
        k = int(round(d["dt"] / T))
        frac = d["dt"] / T - k
        kh[min(k, 7)] += 1
        if abs(frac) <= 0.02:
            tight += 1
        else:
            anom.append((abs(frac), d))
        maxfrac = max(maxfrac, abs(frac))
        pol = T > 0 and d["periodL"] > 0 and abs(d["periodL"] / T - 1) > 0.05
        polluted += pol
        if d["inc"] != k:
            mism += 1
            mis_pol += pol
    anom.sort(key=lambda x: -x[0])
    R.update(kh=kh, tight=tight, maxfrac=maxfrac, polluted=polluted, inc_mism=mism, inc_mism_pol=mis_pol,
             anom=anom[:10], ra=ra_c)
    if dl:
        sk = [d["tsL"] - d["tsR"] for d in dl]
        med = statistics.median(sk)
        dev = [abs(v - med) for v in sk]          # 相对中位数的偏离（钟差 Δ 抵掉）
        R["lr_skew_us"] = (statistics.median(dev) / 1000.0, max(dev) / 1000.0)
        fidm = collections.Counter()
        for a, b in zip(dl, dl[1:]):
            if b["ra"] != 0:
                continue
            dfid = b["fid"] - a["fid"]
            k = int(round(b["dt"] / T)) if T > 0 else 1
            fidm["back" if dfid < 0 else "more" if dfid > k else "less" if dfid < k else "same"] += 1
        R["fid"] = fidm
        per = [d["periodL"] for d in dl if d["periodL"] > 0]
        R["periodL_med"] = statistics.median(per) if per else 0
        R["puse_own"] = sum(1 for d in dl if d["ra"] == 0 and d["puse"] != d["periodL"])
    else:
        R["lr_skew_us"], R["fid"], R["periodL_med"] = (0.0, 0.0), collections.Counter(), 0
    return R


def load_lines(path, t0, tail_mb=600):
    """读日志尾部（至多 tail_mb MB）并解码；早于 t0 的行不读入。"""
    import os
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        f.seek(max(0, size - tail_mb * 1024 * 1024))
        if f.tell() > 0:
            f.readline()                       # 丢弃可能被截断的半行
        data = f.read()
    out = []
    for b in data.split(b"\n"):
        if len(b) > 9 and b[:1] == b"[" and b[1:9].decode("ascii", "replace") < t0:
            continue
        try:
            out.append(b.decode("utf-8"))
        except UnicodeDecodeError:
            out.append(b.decode("gbk", "replace"))
    return out


def csv_rows(R):
    cols = ["idx", "t", "fid", "pulse", "idx_ts", "inc", "ra", "dt", "periodL", "puse", "mode", "seg", "lab_dl",
            "lab_ts", "theta", "coh", "raw", "eff", "cur", "oth", "m", "tl", "p", "why", "oth2", "zmed",
            "truth", "conf"]
    out = []
    for r in R["rows"]:
        d = r["dl"]
        out.append([r["idx"], "%.3f" % r["t"], r["fid"], d["pulse"] if d else "", d["idx"] if d else "",
                    d["inc"] if d else "", d["ra"] if d else "", d["dt"] if d else "",
                    d["periodL"] if d else "", d["puse"] if d else "", d["mode"] if d else "",
                    d["seg"] if d else "",
                    (0 if d["pulse"] % 2 == 0 else 1) if d else "", (d["idx"] % 2) if d else "",
                    r["theta"] if r["theta"] is not None else "", r["coh"] if r["coh"] is not None else "",
                    r["raw"], r["eff"], r["cur"], r["oth"], r["m"], r["tl"], r["p"], r["why"], r["oth2"],
                    r["zmed"], r["truth"] if r["truth"] is not None else "", r["conf"]])
    return cols, out
