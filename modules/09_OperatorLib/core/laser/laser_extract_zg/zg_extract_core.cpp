// zg_extract_core.cpp — 见 zg_extract_core.h。
// 移植源（只读）：prodline_benchmark/ZG/operator_porting/laser_line_extract_gpu/
//   src/core/lleg_core.cpp —— 数值语义逐字保留（R1..R9 证据注释随行拷贝）。
// 与原版差异（设计 §4 登记）：A1 掩膜门＋弃点记账（SearchCandidate）、
// 亚像素改双精度 subX 并行数组输出（FitSubCenter，不打 milli 包）、
// A3 断线重连取"窗口内行距最近者"且被吞段不留空壳（DecodeChains）。
#include "core/laser/laser_extract_zg/zg_extract_core.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>

namespace calib {
namespace zgex {

// —— 原版容量/上限常量（数值与移植源逐字一致，仅具名化，M5）——
// 【A8·261122】候选容量 250000 与各门常数参数化进 ZgCoreParams（默认＝原
// 值）；kMaxLineHeads/kChainWalkGuard 留作组合基值（GetLineHeads 上限
// min(100000, maxCapacity)、DecodeChains 保险丝 max(300000, maxCapacity+50000)）。
constexpr int kMaxLineHeads = 100000;    // GetLineHeads 线头上限基值（原版写死）
constexpr int kChainWalkGuard = 300000;  // DecodeChains 链行走防死循环保险丝基值

int BlurWidthFor(int w) {
    if (w <= 1280) return 6;
    if (w <= 2050) return 11;
    return 15;
}

int ScanMargin(int h, double ratio, int floor) {
    // R9-1: the source clamp (D 0x1807771ff..0x180777261) is compiled as
    // maxsd(0.0, ratio) / minsd(1.0, t) -- SSE returns the SECOND operand
    // when either input is NaN, so a NaN ratio is NOT clamped to 0 but
    // propagates: (1-NaN)*H*0.5 = NaN, cvttsd2si(NaN) = INT_MIN, and the
    // cmovl floor yields margin = 10. (R1 #4 / R4 §1.2 "NaN->0" readings
    // came from the Ghidra branch-style pseudocode and are an artifact;
    // probe_nan_margin: h=147 NaN -> D=10 vs old A=73, ordinary and
    // +-inf domains identical.)
    // 【A8】保底 10 参数化为 floor（默认 10＝原味；NaN → floor）。
    if (std::isnan(ratio)) return floor;
    if (!(ratio >= 0)) ratio = 0;
    if (ratio > 1) ratio = 1;
    const int m = int((1.0 - ratio) * h * 0.5);
    return std::max(floor, m);
}

ZgCandidates SearchCandidate(const uint8_t* gray, int w, int h, size_t stride,
                             const uint8_t* mask, size_t maskStride,
                             const ZgCoreParams& p, ZgDropStats& drops) {
    // 【I2】12 位打包契约防线（Debug-only：Release/NDEBUG 下 assert 编译消
    // 失，保持原版静默行为）。y/x 各占 w0/w1 低 12 位，w1 位 12 是 claimed。
    assert(h < 4096 && w < 4096 && "ZgPointRec 12-bit packing limit");
    ZgCandidates c;
    std::vector<ZgPointRec>& pts = c.pts;
    std::vector<uint32_t>& maskIdx = c.maskIdx;
    // 【A8】blurWidth>0 显式覆盖自动档；0＝BlurWidthFor(w)（原味）
    const int blurW = p.blurWidth > 0 ? p.blurWidth : BlurWidthFor(w);
    // 【A8】留白保底参数化（原味 10；NaN ratio → floor）
    const int margin = ScanMargin(h, p.ratio, p.marginFloor);
    // 【A6·参数化】平顶宽度门上限夹取 [1,10]：±5 同亮窗最多数 10，>10 无意
    // 义；<1 视为未初始化/误传（含聚合初始化漏字段的 0）→ 回落 ZG 原味 6。
    // core 无异常，优雅降级口径同 ScanMargin 的 ratio 夹取。
    const int plateauMaxEq =
        p.plateauMaxEq < 1 ? 6 : (p.plateauMaxEq > 10 ? 10 : p.plateauMaxEq);
    const int cw = w / 3;
    c.cw = cw;
    if (cw <= 0) return c;
    maskIdx.assign(size_t(cw) * h, 0);
    // PTX BB1_2: colLo = blurW < 10 ? 10 : blurW+1 (== max(10, blurW+1) for
    // the host ladder 6/11/15)
    const int colLo = blurW < 10 ? 10 : blurW + 1;
    // PTX: rows margin .. H-margin INCLUSIVE (BB1_45: loop while row <= H-m)
    for (int y = margin; y <= h - margin; ++y) {
        const uint8_t* row = gray + size_t(y) * stride;
        // 【A7·宽饱和】同排饱和锚点去重状态：细胞扫描天然从左到右，同平顶
        // 多细胞锚到同一中心（ax 互差 ≤1）只收 1 个。非饱和候选不参与
        // （既不查也不更新）。每行复位。
        int lastAx = -1000;
        // PTX: cells anchored at column 0; cell scanned while 3*cx+colLo < W
        for (int cx = 0; 3 * cx + colLo < w; ++cx) {
            const int x0 = cx * 3;
            // 1) argmax of the 3-pixel cell with the GPU tie-break
            //    (BB1_4: middle wins ties vs neighbours; {left,right} tie
            //    -> right; strictly-greater comparisons only)
            const int v0 = row[x0];
            const int v1 = row[x0 + 1];
            const int v2 = row[x0 + 2];
            int bestX;
            if (v1 < v0 || v1 < v2)
                bestX = (v2 < v0) ? x0 : x0 + 2;
            else
                bestX = x0 + 1;
            // PTX p25: candidate column must be strictly > colLo
            if (bestX <= colLo) {
                ++drops.pos;
                continue;
            }
            const int bestV = row[bestX];
            // 2) intensity gate I > lowThreshold (kernel param 5; 原版写死 10)
            if (bestV <= p.lowThreshold) {
                ++drops.bright;
                continue;
            }
            // 【A7·宽饱和模式】饱和候选（开关开且 bestV==255）改走下方专用分
            // 支：掩膜门随之改在锚点 ax（物理线中心）判而非 bestX。开关关时
            // 逐位走原路（零变化钉子：WideSatModeOffIsBitIdentical）。
            const bool satBranch = p.wideSaturation && bestV == 255;
            // 【A1 适配·新增】掩膜门：候选峰须落在激光掩膜内（mask==nullptr
            // 或 !p.useMask ＝纯灰度，门跳过）。插在亮度门之后、六门之前。
            if (!satBranch && mask != nullptr && p.useMask &&
                mask[size_t(y) * maskStride + bestX] == 0) {
                ++drops.mask;
                continue;
            }
            // R4 / D-14 final adjudication: the kernel reads the image with
            // NO column bounds checks (ld.global.u8 at [img + y*stride + x],
            // PTX BB1_4..BB1_42). Geometry: bestX > colLo = max(10, blurW+1)
            // keeps every probe >= 0, so the ONLY reachable out-of-row read
            // is index exactly w (ring k = blurW when bestX = w - blurW,
            // reachable when (w - colLo - 1) % 3 == 0 and blurW in {11,15});
            // the host never copies the image -- the kernels dereference the
            // caller's buffer directly (zero-copy), so img[y*stride + w] is a
            // well-defined caller byte: first padding byte (stride > w) or
            // the next row's column 0 (stride == w). Replicate that byte.
            const auto at = [&](int xx) {
                // 【M10】x==w 越行读的安全性：扫描行 ≤ h−margin（margin ≥
                // marginFloor〔默认 10〕，ScanMargin 保底），故 img[y*stride+w]
                // 必落在缓冲内——stride>w＝行尾填充字节；stride==w＝下一行首
                // 字节（y+1 ≤ h−9）。
                if (xx == w) return int(row[w]);  // raw read img[y*stride+w]
                return (xx < 0 || xx > w) ? -1 : int(row[xx]);
            };
            // 3) peak dominance: +-1 not greater (plateau tolerant), then
            //    rings k=2..5 always, k=6..blurW when blurW >= 6 (PTX
            //    BB1_8/BB1_9: rings 2..5 unconditional, extended 6..blurW)
            if (at(bestX - 1) > bestV || at(bestX + 1) > bestV) {
                ++drops.dominance;
                continue;
            }
            {
                const int rings = blurW < 6 ? 5 : blurW;
                bool ok = true;
                for (int k = 2; k <= rings && ok; ++k) {
                    if (at(bestX - k) > bestV || at(bestX + k) > bestV)
                        ok = false;
                }
                if (!ok) {
                    ++drops.dominance;
                    continue;
                }
            }
            // 【A7·宽饱和模式】饱和候选专用分支（plan Task 11 七点设计）：
            // 位置/亮度/支配门已在 bestX 判毕（上方原路）；此后宽度门
            // （plateauMaxEq）不再消费——由实测平顶门（每侧上限 12）取代。
            if (satBranch) {
                // ① 实测平顶：从 bestX 向两侧数连续 ==255，各上限 satPlateauCap
                //    （原版 12）；任一侧到上限且之外仍是 255 → 超限大白斑
                //    （~26px+）→ 弃，记 drops.plateau（与宽度门同账本）。
                int pl = 0, pr = 0;
                while (pl < p.satPlateauCap && at(bestX - 1 - pl) == 255) ++pl;
                while (pr < p.satPlateauCap && at(bestX + 1 + pr) == 255) ++pr;
                if ((pl == p.satPlateauCap &&
                     at(bestX - 1 - p.satPlateauCap) == 255) ||
                    (pr == p.satPlateauCap &&
                     at(bestX + 1 + p.satPlateauCap) == 255)) {
                    ++drops.plateau;
                    continue;
                }
                // ② 重锚平顶中心：ax = bestX + (pr-pl)/2（整数除法）。下游
                //    连链与亚像素均以 ax 为准；位置/支配门不重判（bestX 判
                //    毕即有效——平顶内部任何点等价）。
                const int ax = bestX + (pr - pl) / 2;
                // ⑥ 掩膜门改在 ax 判（A1 门值不变，挪到物理线中心）
                if (mask != nullptr && p.useMask &&
                    mask[size_t(y) * maskStride + ax] == 0) {
                    ++drops.mask;
                    continue;
                }
                // ③ bal 门以 ax 重算（同亮计数＝等于 255 的像元，±1..5 窗），
                //    口径不变 eqL-eqR ∈ {0,1}——中心锚自然均衡，仍走真实检
                //    查不豁免；弃点同账本 drops.plateau。
                int eqL = 0, eqR = 0;
                for (int k = 1; k <= 5; ++k) {
                    if (at(ax - k) == 255) ++eqL;
                    if (at(ax + k) == 255) ++eqR;
                }
                const int bal = eqL - eqR;
                if (bal < 0 || bal > 1) {
                    ++drops.plateau;
                    continue;
                }
                // ④ 肩门（饱和档门值 satShoulderGate〔原版 15〕沿用）：探测点＝
                //    实际平顶沿外 satShoulderDist px（原版 2）。
                //    el/er＝从 ax 重新实测的两侧 255 连续长（非超限平顶每侧
                //    ≤18px，24 上限纯保险）。界检查口径（如实）：仅肩门探测
                //    显式查界（∉ [0,w) 该侧判失败）；eq/el/er 循环共用 at()，
                //    xx==w 仍可能读到越行字节（原路 M10 语义）——ax ≤ w−3 使
                //    ax+5==w 为唯一可达例，无害：多计的 er 只会把探测点推出
                //    界外、该侧照判失败。
                int el = 0, er = 0;
                while (el < 24 && at(ax - 1 - el) == 255) ++el;
                while (er < 24 && at(ax + 1 + er) == 255) ++er;
                const auto shoulderOk = [&](int probe) {
                    if (probe < 0 || probe >= w) return false;
                    return bestV - int(row[probe]) >= p.satShoulderGate;
                };
                if (!(shoulderOk(ax - el - p.satShoulderDist) ||
                      shoulderOk(ax + er + p.satShoulderDist))) {
                    ++drops.shoulder;
                    continue;
                }
                // ⑤ 同排去重：与同行上一个已收饱和锚点横距 >satDedupDx 才收
                //    （重复压制不是质量门弃点，不记账本）。satDedupDx=0＝
                //    不去重（每个候选都收，含同平顶多格同锚）。原版写死 1。
                if (p.satDedupDx > 0 && ax - lastAx <= p.satDedupDx &&
                    lastAx - ax <= p.satDedupDx)
                    continue;
                // 过门收点：容量检查同原路口径（M8）；坐标记 ax。
                if (int(pts.size()) >= p.maxCapacity) break;
                const int idx = int(pts.size());
                ZgPointRec q;
                q.w0 = uint32_t(y);
                q.w1 = uint32_t(ax);
                pts.push_back(q);
                // 【I-1·261121 审查修复】饱和分支按【锚点格】ax/3 登记（写空格
                // 优先：同格已登记则保留首点——近重复锚共享格，后到点仍在
                // pts[] 里以叶子身份参与链）。登记在扫描格 cx 时 ≥9px 平顶锚
                // 点位移 ±6px 可跨 2 格，ConnectNbr 按 ax/3±1 查找够不着 →
                // 对位相关的整线静默丢失（回归：WideSatAnchorCellRegistration，
                // x0=81/84 修复前 linked 0/221）。界内保证：ax ≤ bestX+6 且
                // bestX ≤ w+1−colLo（colLo ≥ 10）→ ax ≤ w−3 → ax/3 ≤ cw−1。
                uint32_t& regSlot = maskIdx[size_t(y) * cw + ax / 3];
                if (regSlot == 0) regSlot = uint32_t(idx + 1);
                lastAx = ax;
                continue;
            }
            // 4) plateau alignment (PTX BB1_32..BB5_39): equal-value counts
            //    over +-5, then -- only when the argmax sits on the cell
            //    middle -- reposition bestX onto the plateau centre, and
            //    finally gate eqL-eqR in {0,1} with eqL+eqR < 6
            int eqL = 0, eqR = 0;
            for (int k = 1; k <= 5; ++k) {
                if (at(bestX - k) == bestV) ++eqL;
                if (at(bestX + k) == bestV) ++eqR;
            }
            if (bestX == x0 + 1) {
                if (eqL - eqR == 2 && bestV == v0) {  // plateau leans left
                    bestX = x0;
                    --eqL;
                    ++eqR;
                }
                const int d = eqR - eqL;
                if (d == 1 || d == 2) {
                    if (at(bestX + 1) == bestV) {
                        ++bestX;
                        ++eqL;
                        --eqR;
                    }
                } else if (d == 3) {
                    // 【M7·忠实保留，勿"修"】bestX 可被推到 x0+3（跨入右格），
                    // 但 maskIdx 仍记在原格 cx，ConnectNbr 以后续点 x/3 取格
                    // ——与 GPU 线程逐格（thread-per-cell）语义一致。
                    // 【I-1·261121 审查】登记格总规则：原路径按【扫描格】cx
                    // （bestX 至多重定位到 x0+3，至多跨 1 格——cx±1 查找窗必
                    // 够）；饱和分支按【锚点格】ax/3（见下方收点处——ax 可跨
                    // 2 格，登记在扫描格会让 ConnectNbr 够不着、整线静默丢
                    // 失）。
                    if (at(bestX + 2) == bestV) {
                        bestX += 2;
                        eqL += 2;
                        eqR -= 2;
                    }
                }
            }
            const int bal = eqL - eqR;
            if (bal < 0 || bal > 1) {
                ++drops.plateau;
                continue;
            }
            // 【A6·参数化】原版写死 6（线宽门：平顶宽 -1 ≈ 同亮计数）；
            // p.plateauMaxEq 默认 6＝ZG 原味，右眼宽饱和平顶（8.7px）需 10。
            if (eqL + eqR >= plateauMaxEq) {
                ++drops.plateau;
                continue;
            }
            // 5/6) adaptive shoulder (PTX r33/r34): the gate value and the
            // shoulder distance come from two DIFFERENT tables --
            //   dist = peak==255 ? (p5+1)/2+1 : 2
            //   gate = 230<peak<255 ? 20 : (peak==255 ? 15 : 5)
            // R2: kernel param_5 is the host literal 6 (C FUN_1807791a0
            // arg6, B §3.2 step 4), NOT blurW -- so dist(255) = (6+1)/2+1
            // = 4 constant for every width. At least one side must
            // satisfy peak - shoulder >= gate
            const int dist = (bestV == 255) ? (6 + 1) / 2 + 1 : 2;
            const int gate = (bestV > 230 && bestV != 255)
                                 ? 20
                                 : (bestV == 255 ? 15 : 5);
            if (!(bestV - at(bestX - dist) >= gate ||
                  bestV - at(bestX + dist) >= gate)) {
                ++drops.shoulder;
                continue;
            }
            // passed: capacity-checked append, one point per cell
            // 【M8·忠实保留】break 只断本行格循环；后续行照常扫描、过门、
            // 计数，直到该行首次到达容量判断为止——容量后的弃点仍进 drops。
            // 登记格＝扫描格 cx（原路径规则，见 M7 注）。容量＝maxCapacity
            // （原版写死 250000）。
            if (int(pts.size()) >= p.maxCapacity) break;
            const int idx = int(pts.size());
            ZgPointRec q;
            q.w0 = uint32_t(y);
            q.w1 = uint32_t(bestX);
            pts.push_back(q);
            maskIdx[size_t(y) * cw + cx] = uint32_t(idx + 1);
        }
    }
    return c;
}

void ConnectNbr(ZgCandidates& c, int w, int h, const ZgCoreParams& p) {
    std::vector<ZgPointRec>& pts = c.pts;
    const int nPts = int(pts.size());
    const int cw = w / 3;
    if (cw <= 0) return;
    for (int i = 0; i < nPts; ++i) {
        const int y = pts[i].y();
        if (y + 1 >= h) continue;  // PTX: word0(=y) >= H-1 -> skip
        const int x = pts[i].x();
        const int cell = x / 3;
        const uint32_t* mrow = &c.maskIdx[size_t(y + 1) * cw];
        // PTX BB4_2..BB4_8 lookup order: same cell (no dx check) -> left
        // neighbour (signed dx = x - childx < linkDx) -> right neighbour
        // (childx - x < linkDx); a dx failure falls through to the next cell,
        // but a lost claim race is terminal (no further lookup).
        // 【A8】横距门 4 → p.linkDx（默认 4＝原味）
        int child = -1;
        const uint32_t same = mrow[cell];
        if (same > 0) {
            child = int(same) - 1;
        } else {
            const uint32_t ml = cell > 0 ? mrow[cell - 1] : 0u;
            if (ml > 0 && x - pts[ml - 1].x() < p.linkDx) {
                child = int(ml) - 1;
            } else {
                const uint32_t mr = cell + 1 < cw ? mrow[cell + 1] : 0u;
                if (mr > 0 && pts[mr - 1].x() - x < p.linkDx)
                    child = int(mr) - 1;
            }
        }
        if (child < 0) continue;
        if (pts[child].claimed()) continue;  // atom.or race lost: give up
        pts[child].w1 |= 0x1000u;
        pts[i].w0 |= (uint32_t(child) + 1u) << 12;  // link
    }
}

std::vector<int> GetLineHeads(const ZgCandidates& c, const ZgCoreParams& p) {
    std::vector<int> headIdx;
    const std::vector<ZgPointRec>& pts = c.pts;
    const int nPts = int(pts.size());
    // PTX BB6_2: true chain head = NOT claimed (word1 bit 12 clear) AND self +
    // child + grandchild all carry links (word0 >= 0x1000) => chain length
    // >= 4 points. 【A8】三代检查泛化为 minChainPoints−1 代（默认 4 → 3 代，
    // 逐位同原版）；上限 min(100000, maxCapacity)。
    const int gens = p.minChainPoints - 1;
    const int headCap = std::min(kMaxLineHeads, p.maxCapacity);
    for (int i = 0; i < nPts; ++i) {
        if (pts[i].claimed()) continue;
        int k = i;
        bool ok = true;
        for (int g = 0; g < gens; ++g) {
            const int ch = pts[k].child();
            if (ch < 0) {
                ok = false;
                break;
            }
            k = ch;
        }
        if (!ok) continue;
        if (int(headIdx.size()) < headCap) headIdx.push_back(i);
    }
    return headIdx;
}

void FitSubCenter(const uint8_t* gray, int w, int h, size_t stride,
                  const std::vector<ZgPointRec>& pts, std::vector<double>& subX,
                  const ZgCoreParams& p) {
    const auto at = [&](int y, int x) {
        if (y < 0 || y >= h || x < 0 || x >= w) return 0;
        return int(gray[size_t(y) * stride + x]);
    };
    // 适配：subX 与 pts 等长由调用方保证；不等长时取 min 优雅降级（不越界）
    const int nPts = int(std::min(pts.size(), subX.size()));
    // 【A8】拟合窗每侧样本数参数化（原版写死 4）。数组按容量上限 6 备位：
    // 第 5/6 抽头从不被 15 抽头网格消费（V 只读 |j|≤4），写入即死数据。
    const int fw = std::min(p.fitWindow, 6);
    for (int i = 0; i < nPts; ++i) {
        const int y = pts[i].y();
        const int x = pts[i].x();
        const int peak = at(y, x);
        // (1) saturated-plateau scan: exact 255 only, limit (5+1)/2 = 3
        //     (kernel param 4 = 5). 【A8】上限参数化 satScanLimit（原版 3；
        //     0＝不扫，pl=pr=0）
        int pl = 0, pr = 0;
        if (peak == 255) {
            while (pl < p.satScanLimit && at(y, x - 1 - pl) == 255) ++pl;
            while (pr < p.satScanLimit && at(y, x + 1 + pr) == 255) ++pr;
        }
        // (2) window: peak + 4 taps beyond each plateau edge (the plateau
        //     columns themselves are skipped)
        int Lv[7] = {0, 0, 0, 0, 0, 0, 0}, Rv[7] = {0, 0, 0, 0, 0, 0, 0};
        for (int k = 1; k <= fw; ++k) Lv[k] = at(y, x - k - pl);
        for (int k = 1; k <= fw; ++k) Rv[k] = at(y, x + k + pr);
        // (3) monotonic decay clamp outward (PTX BB5_15..BB5_30): a shoulder
        //     pixel brighter than its inner neighbour (and not 255) is
        //     replaced by floor((inner+1)*decayFactor), cascading outward
        //     【A8】系数 0.8 → p.decayFactor（默认 0.8＝原味，int 截断保留）；
        //     级联 k=2..min(fw,4)——k>4 抽头从不被读，无行为差异
        const auto decay = [&](int v, int inner) {
            return (v > inner && v != 255) ? int(double(inner + 1) * p.decayFactor)
                                           : v;
        };
        const int dMax = std::min(fw, 4);
        for (int k = 2; k <= dMax; ++k) {
            Lv[k] = decay(Lv[k], Lv[k - 1]);
            Rv[k] = decay(Rv[k], Rv[k - 1]);
        }
        // window sample at column offset j (|j| <= 4), 0 = the peak
        const auto V = [&](int j) -> int {
            if (j == 0) return peak;
            return j < 0 ? Lv[-j] : Rv[j];
        };
        // (4) effective tap domain in third-pixel units (PTX BB5_30): zero
        //     shoulder taps shrink the fit window; r20/r21 also feed the
        //     status bits
        const int r20 = (Lv[1] == 0) ? -1 : ((Lv[2] == 0) ? -2 : -3);
        const int r21 = (Rv[1] == 0) ? 1 : ((Rv[2] == 0) ? 2 : 3);
        const int lo = std::max(-7, 3 * r20 - 1);
        const int hi = std::min(7, 3 * r21 + 1);
        // (5) 15 oversampled taps t = -7..+7 (third-pixel grid): tap
        //     t = 3c+s, c in {-2..2}, s in {-1,0,+1}; the sub-samples come
        //     from three 5-tap kernels over the clamped window (PTX
        //     f3..f17; weights 0.6 at the centre). R2 decode of the fma
        //     forest (0f3E3851EC = 0.18, not 0.19):
        //       s=-1: {0.07,0.18,0.6,0.12,0.03}  s=0: {0.05,0.15,0.6,0.15,0.05}
        //       s=+1: {0.03,0.12,0.6,0.18,0.07}
        //     R3 third decode: ALL 15 taps follow this pattern exactly --
        //     R2's claimed shipped defects at t=-4 (0.07 on L4) and t=-1
        //     (second weight 0.12) are NOT in the PTX: f6 = 0.07*L3 +
        //     0.18*L2 + 0.6*L1 + 0.12*P + 0.03*R1 (lines 1402..1408, the
        //     0.07 multiplies %f90 = clamped L3) and f9 carries %f106 =
        //     %f95 * 0f3E3851EC = L1*0.18 (lines 1399/1421). The defect
        //     branches replicated since R2 were removed (R3 fix).
        // (6) log domain: the source fast-log BIT TRICK (R4 / D-2 final).
        //     The kernel never calls log -- it approximates ln in f32:
        //     e = bits[30:23] - 128 ; m = mantissa|exponent<<127 in [1,2) ;
        //     ln = (e + m*(2 - m/3) - 2/3) * ln2   (PTX BB5_122/124: fma
        //     0fBEAAAAAB / 0fBF2AAAAB / mul 0f3F317218), sentinel -7.0f when
        //     the f32 tap is <= 0.001f (setp.leu -- NaN also takes the
        //     sentinel). R4 probe decomposition on 1,844 windows: every
        //     OTHER f32-vs-double ordering difference in this kernel
        //     cancels to 0 milli at the packed output; this ln
        //     approximation alone shifts the vertex by mean 3.7 / max 8
        //     milli -- so it is replicated (the old std::log substitution
        //     was registered as "sub-milli equivalent"; that is false).
        const auto ln_src = [](float x) -> float {
            if (!(x > 0.001f)) return -7.0f;  // leu: unordered or <= 0.001f
            uint32_t bits;
            std::memcpy(&bits, &x, 4);
            const int e = int((bits >> 23) & 0xFFu) - 128;
            const uint32_t mb = (bits & 0x807FFFFFu) + 0x3F800000u;
            float m;
            std::memcpy(&m, &mb, 4);
            const uint32_t cp1 = 0xBEAAAAABu, cp2 = 0xBF2AAAABu,
                           cln2 = 0x3F317218u;
            float w1, w2, ln2;
            std::memcpy(&w1, &cp1, 4);
            std::memcpy(&w2, &cp2, 4);
            std::memcpy(&ln2, &cln2, 4);
            const float p1 = std::fmaf(m, w1, 2.0f);  // 2 - m/3
            const float p2 = std::fmaf(m, p1, w2);    // m(2 - m/3) - 2/3
            return (float(e) + p2) * ln2;
        };
        double S[3][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
        for (int t = lo; t <= hi; ++t) {
            const int c = (t >= 0) ? (t + 1) / 3 : (t - 1) / 3;
            const int s = t - 3 * c;  // in {-1, 0, +1}
            double val;
            if (s < 0)  // sample at c - 1/3
                val = 0.07 * V(c - 2) + 0.18 * V(c - 1) + 0.6 * V(c) +
                      0.12 * V(c + 1) + 0.03 * V(c + 2);
            else if (s == 0)  // sample at c
                val = 0.05 * V(c - 2) + 0.15 * V(c - 1) + 0.6 * V(c) +
                      0.15 * V(c + 1) + 0.05 * V(c + 2);
            else  // sample at c + 1/3
                val = 0.03 * V(c - 2) + 0.12 * V(c - 1) + 0.6 * V(c) +
                      0.18 * V(c + 1) + 0.07 * V(c + 2);
            const double v = double(ln_src(static_cast<float>(val)));
            const double pw[3] = {1.0, double(t), double(t) * double(t)};
            for (int r = 0; r < 3; ++r) {
                for (int cc = 0; cc < 3; ++cc) S[r][cc] += pw[r] * pw[cc];
                S[r][3] += pw[r] * v;
            }
        }
        // normal-equation solve (unified Gauss-Jordan, D-3)
        double offset = 0.0;
        bool solved = true;
        for (int col = 0; col < 3 && solved; ++col) {
            int piv = col;
            for (int r = col + 1; r < 3; ++r)
                if (std::fabs(S[r][col]) > std::fabs(S[piv][col])) piv = r;
            if (std::fabs(S[piv][col]) < 1e-12) {
                solved = false;
                break;
            }
            if (piv != col)
                for (int cc = 0; cc < 4; ++cc)
                    std::swap(S[col][cc], S[piv][cc]);
            for (int r = 0; r < 3; ++r) {
                if (r == col) continue;
                const double f = S[r][col] / S[col][col];
                for (int cc = col; cc < 4; ++cc) S[r][cc] -= f * S[col][cc];
            }
        }
        if (solved) {
            const double c1 = S[1][3] / S[1][1];  // linear coefficient
            const double c2 = S[2][3] / S[2][2];  // quadratic coefficient
            // PTX BB5_153: vertex = (c1/(2*c2)) / (-3.0f); degenerate
            // (c2 == 0) contributes 0 -- no fallback, the centroid path is
            // dead code in the shipped kernel
            if (std::fabs(c2) > 1e-12) offset = -c1 / (6.0 * c2);
        }
        // saturation compensation: +0.5 * plateau imbalance (pr - pl)
        offset += 0.5 * double(pr - pl);
        // 【适配】原版此处为 milli 打包段（lleg_core.cpp:356-362：f32 ×1000
        // trunc→int16 高 16 位＋状态位 13..15）；本核心改写全量双精度 subX，
        // pts[i].w1 不再获得 milli/status 位（Extract 调用方只读 x()）。
        subX[i] = double(x) + offset;
    }
}

std::vector<std::vector<std::pair<int, double>>> DecodeChains(
    const ZgCandidates& c, const std::vector<int>& heads, int h,
    const std::vector<double>& subX, const ZgCoreParams& p) {
    return DecodeChainsRaw(c.pts.data(), c.pts.size(), heads.data(), heads.size(),
                           h, subX.data(), p);
}

std::vector<std::vector<std::pair<int, double>>> DecodeChainsRaw(
    const ZgPointRec* pts, size_t nPts, const int* heads, size_t nHeads,
    int h, const double* subX, const ZgCoreParams& p) {
    // 【A8】链行走保险丝＝max(300000, maxCapacity+50000)（默认 250000 → 300000
    // ＝原味 kChainWalkGuard）
    const int walkGuard = std::max(kChainWalkGuard, p.maxCapacity + 50000);
    // w0 打包解码（链解码只消费 y/child 两字段，w1 不读）
    const auto yOf = [pts](size_t i) { return int(pts[i].w0 & 0xFFFu); };
    const auto childOf = [pts](size_t i) {
        const uint32_t c = (pts[i].w0 >> 12) & 0xFFFFFu;
        return c == 0 ? -1 : int(c) - 1;
    };
    std::vector<std::vector<std::pair<int, double>>> lines;
    for (size_t hi = 0; hi < nHeads; ++hi) {
        std::vector<std::pair<int, double>> line;
        int i = heads[hi];
        int guard = 0;
        while (i >= 0 && i < int(nPts) && guard++ < walkGuard) {
            const double sx = size_t(i) < nPts ? subX[size_t(i)] : 0.0;
            line.push_back({yOf(size_t(i)), sx});
            i = childOf(size_t(i));
        }
        if (line.size() >= size_t(p.minChainPoints))
            lines.push_back(std::move(line));
    }
    // —— 断线重连（A3 语义重写，替换原版 C FUN_180777d50 的"由远及近＋
    // 覆盖甩尾"扫描；候选资格/距离门/方向余弦数值口径逐字保留）——
    //
    // 原版行为（不复刻）：行扫描由远及近，命中即 next[i]=j 并 kill(j)、除名，
    // 但行扫描继续——更近的合格 j' 会【覆盖】next[i]，先前的 j 已死却无人
    // 拼装，作为重复段残留在输出（"覆盖甩尾"怪癖）。
    //
    // A3 行为：对每条线 i（>minChainPoints 点），收集窗口内【全部】合格候选
    // (d, j, 槽位)，扫完取 d 最小者（平手取 j 最小）唯一接线；被吞段清空且
    // 不再输出。候选资格与原版一致：目标线 >minChainPoints 点；横距门
    // T = reconnectGapLadder[d-1]（默认 {7,7,5,5,4,3}）；gap≤4 ∧ d≤4 免方向
    // 检查，否则首尾十点方向余弦 > reconnectCosGate（默认 0.9659；f32/f64
    // 混序照搬，milli 打包位换成全量 double subX）。循环消链（i→j→k 时 j
    // 已死但 next[j] 有效——拼装阶段沿链走）。
    const size_t n = lines.size();
    if (n == 0) return lines;
    // buckets[y] = line indices (source allocates H entries)
    std::vector<std::vector<int>> bucket(size_t(h > 0 ? h : 1));
    for (size_t i = 0; i < n; ++i) {
        const int y0 = lines[i].front().first;
        if (y0 >= 0 && y0 < h) bucket[size_t(y0)].push_back(int(i));
    }
    std::vector<int> next(n, -1);
    std::vector<char> alive(n, 1);
    for (size_t i = 0; i < n; ++i) {
        if (lines[i].size() <= size_t(p.minChainPoints))
            continue;  // source: needs > minChainPoints points (原版 >4)
        const auto& Li = lines[i];
        const int tailY = Li.back().first;
        const double tailX = Li.back().second;  // f64（原版 totalMilli*0.001 位）
        // 【A8】窗口 6 → p.reconnectWindow（默认 6＝原味；end=min(尾+值,
        // h−值−1)）
        const int end = std::min(tailY + p.reconnectWindow,
                                 h - p.reconnectWindow - 1);
        int bestD = 0, bestJ = -1, bestR = 0, bestK = 0;
        for (int r = end; r > tailY; --r) {  // farthest row first（A3 下仅为遍历序）
            const int d = r - tailY;
            // 【A8】梯 {7,7,5,5,4,3}[d-1] → p.reconnectGapLadder；d 钳 1..6
            // （窗口 >6 时第 6 档封顶沿用；窗口 <6 时只有前 reconnectWindow
            // 项可达）
            const int dIdx = std::min(std::max(d, 1), 6);
            const int thr = p.reconnectGapLadder[size_t(dIdx - 1)];
            for (size_t k = 0; k < bucket[size_t(r)].size(); ++k) {
                const int j = bucket[size_t(r)][k];
                if (j < 0) continue;
                const auto& Lj = lines[size_t(j)];
                if (Lj.size() <= size_t(p.minChainPoints))
                    continue;  // source: needs > 4 points（A8：>minChainPoints）
                // gap: |tail subX of i − head subX of j| 取整 px。原版在
                // milli 域做 int(|dm|*0.001 + 0.5)（四舍五入），全量 double
                // 等价写法 = floor(|dx| + 0.5)（|dx|≥0 时 int() 即 floor）。
                const double dxh = tailX - Lj.front().second;
                const int gap = int(std::fabs(dxh) + 0.5);
                if (gap >= thr) continue;
                if (gap > 4 || d > 4) {
                    // direction compatibility: tail decile of i vs head
                    // decade of j, cosine over (dy, dx).
                    // R6 / D-2(5) closure: the source chain is NOT plain
                    // double -- D 0x1807780b2..0x180778195 decodes as
                    //   pointX_f32 = (float)((double)milli * 0.001 + (double)x)
                    //   tailX stays f64: (double)totalMilli * 0.001
                    //   dxi = (float)(tailX - (double)decX_f32)   [f64 sub]
                    //   dyi/dxj/dyj = f32 subtractions
                    //   ni/nj = sqrtf, num/den/cos = f32 (divss)
                    //   pass iff (double)cos > 0.9659 (cvtps2pd+comisd+ja vs
                    //   the f64 constant 0x3FEEE8A71DE69AD4 at 0x18077cdd8)
                    // replicated exactly; NaN/0-den rejects (comisd unordered)
                    // ——milli 打包位在此换为全量 double subX（M10：恒等
                    // lambda ptXf 已内联为 (float) 强转，cast 链逐位不变）：
                    // pointX_f32 = (float)((double)subX_of_point)。
                    // 【A8】门常数 0.9659 → p.reconnectCosGate（f32/f64 链
                    // 不动，仅阈值常数替换；默认＝原味）
                    const size_t ai = Li.size() < 10 ? 0 : Li.size() - 10;
                    const float dxi = float(tailX - double(float(Li[ai].second)));
                    const float dyi = float(tailY) -
                                      float(Li[ai].first);
                    const size_t aj = Lj.size() < 10 ? Lj.size() - 1 : 9;
                    const float dxj =
                        float(Lj[aj].second) -
                        float(Lj.front().second);
                    const float dyj = float(Lj[aj].first) -
                                      float(Lj.front().first);
                    const float ni = std::sqrt(dyi * dyi + dxi * dxi);
                    const float nj = std::sqrt(dyj * dyj + dxj * dxj);
                    const float cosv = (dyj * dyi + dxj * dxi) / (nj * ni);
                    if (!(double(cosv) > p.reconnectCosGate))
                        continue;  // direction mismatch: next candidate
                }
                // A3：不 break——窗口内全部合格候选先记账，扫完统一取最近
                if (bestJ < 0 || d < bestD || (d == bestD && j < bestJ)) {
                    bestD = d;
                    bestJ = j;
                    bestR = r;
                    bestK = int(k);
                }
            }
        }
        if (bestJ >= 0) {
            next[i] = bestJ;
            alive[size_t(bestJ)] = 0;
            bucket[size_t(bestR)][size_t(bestK)] = -1;  // remove j from bucket
        }
    }
    // concatenate: alive lines absorb their next-chains; absorbed
    // vectors are cleared in place
    for (size_t i = 0; i < n; ++i) {
        if (!alive[i]) continue;
        for (int j = next[i]; j >= 0; j = next[size_t(j)]) {
            lines[i].insert(lines[i].end(),
                            lines[size_t(j)].begin(),
                            lines[size_t(j)].end());
            lines[size_t(j)].clear();
        }
    }
    // 【A3 适配】被吞空段不再作为空壳留在输出（设计 §4 A3："被吞并的段
    // 直接丢弃，不再作为重复段输出"；原版保留空条目）。
    lines.erase(std::remove_if(lines.begin(), lines.end(),
                               [](const std::vector<std::pair<int, double>>& L) {
                                   return L.empty();
                               }),
                lines.end());
    return lines;
}

bool FlattenLines(const std::vector<std::vector<std::pair<int, double>>>& lines,
                  size_t cap, std::vector<ZgOutPoint>& out) {
    size_t total = 0;
    for (const auto& L : lines) total += L.size();
    out.clear();
    out.reserve(std::min(total, cap));
    for (const auto& L : lines) {
        for (const auto& [y, sx] : L) {
            if (out.size() >= cap) return true;
            ZgOutPoint q;
            q.x = static_cast<float>(sx);
            q.y = static_cast<float>(y);
            out.push_back(q);
        }
    }
    return false;
}

std::vector<std::vector<std::pair<int, double>>> ExtractLaserCore(
    const uint8_t* gray, int w, int h, size_t stride,
    const uint8_t* mask, size_t maskStride,
    const ZgCoreParams& p, ZgDropStats& drops) {
    ZgCandidates c = SearchCandidate(gray, w, h, stride, mask, maskStride, p, drops);
    ConnectNbr(c, w, h, p);
    const std::vector<int> heads = GetLineHeads(c, p);
    if (heads.empty()) return {};
    std::vector<double> subX(c.pts.size(), 0.0);
    FitSubCenter(gray, w, h, stride, c.pts, subX, p);
    return DecodeChains(c, heads, h, subX, p);
}

} }  // namespace calib::zgex
