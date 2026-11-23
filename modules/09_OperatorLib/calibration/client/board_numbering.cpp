// board_numbering.cpp -- 五锚点标志点编号实现（方案 A，设计文档 2026-11-21）
//
// 链路：OTSU 自适应极性（261122：实机暗底亮点/合成白底黑点双向兼容）+ CCL 斑块检出
//   → 双面积带（期望面积几何均值分带）
//   → 五大点指纹匹配（最近锚对两方向假设检验 → 相似变换板坐标架）
//   → 5 锚单应精化（透视稳健）→ 大点按锚对应指派 / 小点反投板系吸附格位 → missing 汇总
// 无 PnP、无内参依赖、无姿态表（设计 §3；实现差异见设计文档 §3 实现注）。
#include "board_numbering.h"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace scal {
namespace {

// 锚校验窗：指纹假设剩余锚投影允许偏差（格距倍数；设计 §3 取 0.3）
constexpr double kAnchorGate = 0.3;
// 锚校验宽容窗（261122 m15 诊断：两点相似变换在大板＋强透视下自身失拟可达
// ~0.5 格距（m10 G5 同源），窄门把「模型误差」误判成「假设失败」——24° 对角
// 倾站＋5° 偏差即触发。窄门不过 → 宽门重试；正确性由 ⑤ 步单应精化后的
// 0.5 格距锚残差门兜底（错配/互换 10 约束 vs 8 自由度吸收不掉）。
constexpr double kAnchorGateWide = 0.9;
// 格位指派窗：小点吸附格位允许偏差（格距倍数；设计 §3 取 0.35）
constexpr double kCellGate = 0.35;

// 格位状态（编号占用标记）
enum class Cell : char { Empty, Missing, Big, Small };

// ---------------------------------------------------------------------------
// 相似变换 img = s·R·board + t（R 以 cos/sin 存储；板系 mm ↔ 像素系）
// ——仅用于指纹假设检验与单应精化前的锚初指派（编号投影走单应精化）
// ---------------------------------------------------------------------------
struct SimXform {
    double s = 1.0;             // 尺度（px/mm）
    double c = 1.0, sn = 0.0;   // R = [[c,−sn],[sn,c]]
    cv::Point2d t{0.0, 0.0};

    cv::Point2d toImg(cv::Point2d b) const {
        return {s * (c * b.x - sn * b.y) + t.x, s * (sn * b.x + c * b.y) + t.y};
    }
    cv::Point2d toBoard(cv::Point2d p) const {  // board = Rᵀ·(p−t)/s
        const cv::Point2d x{p.x - t.x, p.y - t.y};
        return {(c * x.x + sn * x.y) / s, (-sn * x.x + c * x.y) / s};
    }
};

// 由两对应点对 (bA→iA, bB→iB) 构造相似变换（2 点定尺度/朝向/平移）
SimXform fromPairs(cv::Point2d bA, cv::Point2d bB, cv::Point2d iA, cv::Point2d iB) {
    SimXform T;
    const cv::Point2d vb = bB - bA, vi = iB - iA;
    const double lb = std::hypot(vb.x, vb.y), li = std::hypot(vi.x, vi.y);
    T.s = li / lb;
    T.c = (vb.x * vi.x + vb.y * vi.y) / (lb * li);   // cos（2D 保角意义）
    T.sn = (vb.x * vi.y - vb.y * vi.x) / (lb * li);  // sin（叉积方向）
    const cv::Point2d rba{T.c * bA.x - T.sn * bA.y, T.sn * bA.x + T.c * bA.y};
    T.t = iA - cv::Point2d{T.s * rba.x, T.s * rba.y};  // t = iA − s·R·bA
    return T;
}

// 检出斑块（面积 px² + 质心 px）
struct DetectedBlob {
    double area = 0.0;
    cv::Point2d cent{0.0, 0.0};
};

// 板系 mm ↔ 像素的统一映射：H 有效走单应（透视稳健），否则回退相似变换
struct BoardMap {
    cv::Mat H;              // 板 → 像（3×3 CV_64F；空 = 回退）
    cv::Mat Hinv;           // 像 → 板（H⁻¹；空 = 回退）
    const SimXform* X = nullptr;

    cv::Point2d toImg(cv::Point2d b) const {
        if (!H.empty()) {
            std::vector<cv::Point2d> in{b}, out;
            cv::perspectiveTransform(in, out, H);
            return out[0];
        }
        return X->toImg(b);
    }
    cv::Point2d toBoard(cv::Point2d p) const {
        if (!Hinv.empty()) {
            std::vector<cv::Point2d> in{p}, out;
            cv::perspectiveTransform(in, out, Hinv);
            return out[0];
        }
        return X->toBoard(p);
    }
};

// 261122 锚候选池指纹枚举：面积交叠（透视）下的锚识别回退。
// 池＝面积 ≥ 0.55·thr 的斑块（按面积取前 12）；枚举池内点对充当图案最近锚对
// （两种朝向），相似变换初投影贪心配 5 锚后【对每个假设拟 H 并以最大残差评分】
// ——位置命中数在密集网格上无区分度（相邻小点对可冒充 30mm 锚对），单应残差
// 才是判据。最优假设返回 图案锚 k → blobs 下标（⑤ 的 0.5 格距门复验）。
static std::vector<int> enumerateAnchorMatch(const std::vector<DetectedBlob>& blobs,
                                             double thr,
                                             const scal::BoardSpec& spec) {
    std::vector<int> pool;
    for (size_t i = 0; i < blobs.size(); ++i)
        if (blobs[i].area >= 0.55 * thr) pool.push_back((int)i);
    std::sort(pool.begin(), pool.end(),
              [&](int a, int b) { return blobs[(size_t)a].area > blobs[(size_t)b].area; });
    if ((int)pool.size() > 12) pool.resize(12);
    if ((int)pool.size() < 5) return {};

    std::vector<cv::Point2d> pat;   // 图案锚（板系 mm，序同 spec.bigDots）
    pat.reserve(5);
    for (const auto& p : spec.bigDots) pat.push_back(spec.dotAt(p.x, p.y));
    int pa = -1, pb = -1;           // 图案最近锚对
    double bestPat = 1e300;
    for (int i = 0; i < 5; ++i)
        for (int j = i + 1; j < 5; ++j) {
            const double d = cv::norm(pat[i] - pat[j]);
            if (d < bestPat) { bestPat = d; pa = i; pb = j; }
        }

    double bestScore = 1e300;
    double secondScore = 1e300;   // 歧义检查：次优假设分（镜像/错配角集可能与真相近分）
    std::vector<int> bestAssign;
    std::vector<cv::Point2d> obj5(5), img5(5);
            for (int ii = 0; ii < (int)pool.size(); ++ii)
        for (int jj = ii + 1; jj < (int)pool.size(); ++jj)
            for (int flip = 0; flip < 2; ++flip) {
                const cv::Point2d ci = blobs[(size_t)pool[(size_t)ii]].cent;
                const cv::Point2d cj = blobs[(size_t)pool[(size_t)jj]].cent;
                const SimXform T = flip ? fromPairs(pat[pa], pat[pb], cj, ci)
                                        : fromPairs(pat[pa], pat[pb], ci, cj);
                const double pitchPx = T.s * spec.pitchMm;
                if (pitchPx < 8.0) continue;   // 尺度离谱
                std::vector<int> assign(5, -1);
                std::vector<char> used(pool.size(), 0);
                assign[(size_t)pa] = pool[(size_t)(flip ? jj : ii)];
                assign[(size_t)pb] = pool[(size_t)(flip ? ii : jj)];
                used[(size_t)(flip ? jj : ii)] = 1;
                used[(size_t)(flip ? ii : jj)] = 1;
                bool ok = true;
                for (int k = 0; k < 5 && ok; ++k) {
                    if (k == pa || k == pb) continue;
                    const cv::Point2d q = T.toImg(pat[(size_t)k]);
                    int b = -1;
                    double bd = 1e300;
                    for (int m = 0; m < (int)pool.size(); ++m)
                        if (!used[(size_t)m]) {
                            const double d = cv::norm(blobs[(size_t)pool[(size_t)m]].cent - q);
                            if (d < bd) { bd = d; b = m; }
                        }
                    if (b < 0 || bd > 1.6 * pitchPx) {
                        ok = false; break;
                    }  // 配不齐即弃
                    used[(size_t)b] = 1;
                    assign[(size_t)k] = pool[(size_t)b];
                }
                if (!ok) continue;
                // 迭代精化（ICP 式）：相似初值配点 → H → H 重投影重配 → H。
                // 强透视下相似投影误差 ~0.5 格距会配错邻近点，直接 H 评分会把真
                // 假设否掉；两轮迭代后真假设收敛（残差<<格距），假假设残差居大。
                double maxResid = 1e300;
                for (int iter = 0; iter < 3; ++iter) {
                    for (int k = 0; k < 5; ++k) {
                        obj5[(size_t)k] = pat[(size_t)k];
                        img5[(size_t)k] = blobs[(size_t)assign[(size_t)k]].cent;
                    }
                    const cv::Mat H = cv::findHomography(obj5, img5, 0);
                    if (H.empty()) break;
                    maxResid = 0.0;
                    for (int k = 0; k < 5; ++k) {
                        std::vector<cv::Point2d> in{pat[(size_t)k]}, out;
                        cv::perspectiveTransform(in, out, H);
                        maxResid = std::max(maxResid, cv::norm(img5[(size_t)k] - out[0]));
                    }
                    if (iter == 2) break;
                    // H 重投影 → 重匹配（基准对锁定；其余 3 锚取 1.0 格距内最近未用点）
                    std::vector<int> reassign = assign;
                    std::vector<char> used2(pool.size(), 0);
                    used2[(size_t)(flip ? jj : ii)] = 1;
                    used2[(size_t)(flip ? ii : jj)] = 1;
                    bool ok2 = true;
                    for (int k = 0; k < 5 && ok2; ++k) {
                        if (k == pa || k == pb) continue;
                        std::vector<cv::Point2d> in{pat[(size_t)k]}, out;
                        cv::perspectiveTransform(in, out, H);
                        int b = -1;
                        double bd = 1e300;
                        for (int m = 0; m < (int)pool.size(); ++m)
                            if (!used2[(size_t)m]) {
                                const double d = cv::norm(blobs[(size_t)pool[(size_t)m]].cent - out[0]);
                                if (d < bd) { bd = d; b = m; }
                            }
                        if (b < 0 || bd > 1.2 * pitchPx) { ok2 = false; break; }
                        used2[(size_t)b] = 1;
                        reassign[(size_t)k] = pool[(size_t)b];
                    }
                    if (ok2) assign = reassign;
                }
                const double score = maxResid / pitchPx;
                if (score < bestScore) {
                    secondScore = bestScore;
                    bestScore = score;
                    bestAssign = assign;
                } else if (score < secondScore) {
                    secondScore = score;
                }
            }
    // 接受条件：① 最优残差 < 0.3 格距；② 与次优差距显著（镜像/错配角集可与真相
    // 近分——实测 161615 会话救援帧中出现 180° 翻转错配，靠本条件拦截）。
    if (bestScore >= 0.30) return {};
    if (secondScore < bestScore * 3.0 + 0.02) return {};   // 歧义＝不猜
    return bestAssign;
}

}  // namespace

// ---------------------------------------------------------------------------
// numberBoard -- 主入口（算法见设计 §3 与本文件分步注释）
// ---------------------------------------------------------------------------
NumberingResult numberBoard(const cv::Mat& gray8u, const scal::BoardSpec& spec,
                            int minAreaPx) {
    NumberingResult res;

    // ---- ① 输入与板定义校验 -------------------------------------------------
    if (gray8u.empty() || gray8u.type() != CV_8UC1) {
        res.message = "输入须为非空 CV_8UC1 灰度图";
        return res;
    }
    if (spec.cols < 1 || spec.rows < 1 || spec.pitchMm <= 0.0) {
        res.message = "板定义非法：须 cols>=1、rows>=1、pitchMm>0";
        return res;
    }
    if (spec.bigDots.size() != 5) {
        res.message = "板定义 bigDots 须恰为 5 个锚点";
        return res;
    }
    for (const auto& p : spec.missingDots)
        if (p.x < 0 || p.x >= spec.cols || p.y < 0 || p.y >= spec.rows) {
            res.message = "missingDots 格位越界：(" + std::to_string(p.x) + "," +
                          std::to_string(p.y) + ")";
            return res;
        }
    for (const auto& p : spec.bigDots)
        if (p.x < 0 || p.x >= spec.cols || p.y < 0 || p.y >= spec.rows) {
            res.message = "bigDots 格位越界：(" + std::to_string(p.x) + "," +
                          std::to_string(p.y) + ")";
            return res;
        }
    for (int i = 0; i < 5; ++i)
        for (int j = i + 1; j < 5; ++j)
            if (spec.bigDots[i] == spec.bigDots[j]) {
                res.message = "bigDots 格位重复：(" + std::to_string(spec.bigDots[i].x) + "," +
                              std::to_string(spec.bigDots[i].y) + ")";
                return res;
            }

    // ---- ② 斑块检出：OTSU 自适应极性 + 连通域（面积 < minAreaPx 剔除） -------
    // 261122: adaptive polarity — real board is bright-on-dark (gray≈28), synthetic
    // is black-on-white; OTSU decides threshold, this picks direction: both
    // THRESH_BINARY_INV and THRESH_BINARY are run, whichever yields MORE valid
    // blobs wins (wrong polarity makes CCL merge the background into one giant
    // blob → near-zero count; right polarity isolates every dot).
    // 261122：m14 多策略检测（多阈值取最优——比单次 OTSU 鲁棒得多）
    auto detectBlobsEx = [&](int threshFlag, int fixedT, std::vector<DetectedBlob>& out) {
        cv::Mat bin, labels, stats, cent;
        if (fixedT > 0)
            cv::threshold(gray8u, bin, fixedT, 255, cv::THRESH_BINARY);
        else
            cv::threshold(gray8u, bin, 0, 255, threshFlag | cv::THRESH_OTSU);
        const int n = cv::connectedComponentsWithStats(bin, labels, stats, cent, 8);
        const int W = gray8u.cols, H = gray8u.rows;
        const double imgArea = (double)W * H;
        out.clear();
        for (int i = 1; i < n; ++i) {
            const double a = (double)stats.at<int>(i, cv::CC_STAT_AREA);
            const int x = stats.at<int>(i, cv::CC_STAT_LEFT);
            const int y = stats.at<int>(i, cv::CC_STAT_TOP);
            const int w = stats.at<int>(i, cv::CC_STAT_WIDTH);
            const int h = stats.at<int>(i, cv::CC_STAT_HEIGHT);
            if (a < minAreaPx || a < 25) continue;          // 噪点
            if (a > 0.08 * imgArea) continue;               // 背景/整板大块
            if (x <= 0 || y <= 0 || x + w >= W || y + h >= H) continue;  // 触边
            const int mn = std::min(w, h), mx = std::max(w, h);
            if (mn < 4) continue;
            if ((double)mx / mn > 1.7) continue;            // 长条
            const double fill = a / ((double)w * h);
            if (fill < 0.55) continue;                      // 圆填充率
            out.push_back({a, cv::Point2d(cent.at<double>(i, 0), cent.at<double>(i, 1))});
        }
    };
    // 多策略竞争：取检出数最多且 ≥6 的那个（m14 实证 otsu_pos 在实机 100% 胜出）
    std::vector<DetectedBlob> blobs, tmp;
    int bestCount = 0;
    struct { int flag; int fixedT; } strategies[] = {
        {cv::THRESH_BINARY, 0},      // OTSU 正极性（暗底亮点——实机主力）
        {cv::THRESH_BINARY_INV, 0},  // OTSU 反极性（白底黑点——合成主力）
        {0, 140}, {0, 170}, {0, 200}, // 固定阈值扫描（OTSU 失效时的兜底）
    };
    for (auto& s : strategies) {
        detectBlobsEx(s.flag, s.fixedT, tmp);
        if ((int)tmp.size() > bestCount) {
            bestCount = (int)tmp.size();
            blobs = tmp;
        }
        // 261122 策略短路：≥60 斑块＝整板已检出（99 点板；60＝过半）——实机
        // otsu_pos 首策略即达（m14 实证 100% 胜出），免跑其余 4 策略：检测
        // ~18ms → ~8ms。otsu 失效场景（合成图/暗帧）计数低自动落回全策略。
        if (bestCount >= 60) break;
    }
    if (bestCount < 6) {
        res.message = "斑块不足（多策略最优检出 " + std::to_string(bestCount) + " < 6）";
        return res;
    }

    // ---- ③ 双面积带：期望面积几何均值分带 ------------------------------------
    // 大点/小点半径比须使面积可分（建议 R/r ≥ 1.5）；阈值 = med·√(R²/r²)
    //（默认 6/3 恰 = 2×med：两带期望面积的几何均值处切分）
    std::vector<double> areas;
    areas.reserve(blobs.size());
    for (auto& b : blobs) areas.push_back(b.area);
    std::sort(areas.begin(), areas.end());
    const double med = areas[areas.size() / 2];
    const double rho = (spec.bigDotRadiusMm / spec.dotRadiusMm) *
                       (spec.bigDotRadiusMm / spec.dotRadiusMm);
    const double thr = med * std::sqrt(rho);
    std::vector<DetectedBlob> bigs, smalls;
    for (auto& b : blobs) (b.area >= thr ? bigs : smalls).push_back(b);
    // 面积降序（回退判据诊断用）
    std::vector<DetectedBlob> byArea = blobs;
    std::sort(byArea.begin(), byArea.end(),
              [](const DetectedBlob& a, const DetectedBlob& b) { return a.area > b.area; });
    if (bigs.size() != 5) {
        // 261122 m15 G11 回退：近距＋强透视下板内点面积差可达 ~1.85×，且边缘触边
        // 剔除会拉偏中位数——med·√ρ 门误分（近侧小点混入大点带）。
        // 改判据：面积前 5 ＋间隔校验（第 5 大 ≥ 1.5×第 6 大；大小点理论面积比
        // = ρ ≥ 3.8，透视损耗后仍 ≥2 余量；合并长条已被形状过滤排除）。
        if (byArea.size() >= 6 && byArea[4].area >= 1.5 * byArea[5].area &&
            byArea[4].area >= 2.0 * med) {
            bigs.assign(byArea.begin(), byArea.begin() + 5);
            smalls.assign(byArea.begin() + 5, byArea.end());
        }
    }
    // 261122 实测回退②（161615 会话 64% 失败帧的根因）：tilt24/400mm 下远侧大锚
    // 与近侧小点面积交叠（a5/a6 ≈ 1.0x），任何纯面积判据都无解——改用【位置指纹
    // 枚举】：候选池（放宽面积门）内枚举锚对假设，相似变换投影 5 锚按命中数评分，
    // 最优假设直接给出锚↔斑块对应（后续 H 精化＋0.5 格距残差门兜底验证）。
    std::vector<int> matchOverride;   // 非空＝枚举已给出 图案锚k→blobs下标
    if (bigs.size() != 5) {
        matchOverride = enumerateAnchorMatch(blobs, thr, spec);
        if ((int)matchOverride.size() == 5) {
            std::vector<char> sel(blobs.size(), 0);
            for (int i : matchOverride) sel[(size_t)i] = 1;
            bigs.assign(5, DetectedBlob{});        // bigs[k]＝图案锚 k 对应的 blob
            for (int k = 0; k < 5; ++k)
                bigs[(size_t)k] = blobs[(size_t)matchOverride[(size_t)k]];
            smalls.clear();
            for (size_t i = 0; i < blobs.size(); ++i)
                if (!sel[i]) smalls.push_back(blobs[i]);
            // bigs[k] 已按图案锚 k 排列 —— 跳过 ④ 的假设搜索，直接进 H 精化
        }
    }
    if (bigs.size() != 5) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "大点带检出 %d 个（期望 5）：med=%.1f max=%.1f thr=%.1f a5=%.1f a6=%.1f，锚不定不猜",
                      (int)bigs.size(), med, areas.back(), thr,
                      byArea.size() > 4 ? byArea[4].area : 0.0,
                      byArea.size() > 5 ? byArea[5].area : 0.0);
        res.message = buf;
        return res;
    }

    // ---- ④ 指纹匹配：最近锚对 → 两方向假设 → 剩余 3 锚投影残差 --------------
    std::vector<cv::Point2d> pat;  // 图案锚（板系 mm，顺序同 spec.bigDots）
    pat.reserve(5);
    for (auto& p : spec.bigDots) pat.push_back(spec.dotAt(p.x, p.y));
    // 图案最近对 (pa,pb)——相邻大点对
    int pa = -1, pb = -1;
    double bestPat = 1e300;
    for (int i = 0; i < 5; ++i)
        for (int j = i + 1; j < 5; ++j) {
            const double d = cv::norm(pat[i] - pat[j]);
            if (d < bestPat) { bestPat = d; pa = i; pb = j; }
        }
    // 261122 枚举回退路径：matchOverride 非空时 bigs 已按图案锚序排列（③ 中给出
    // 对应）。跳过 ④ 假设搜索与 ⑤ 贪心，恒等指派后沿用 ⑤ 单应精化＋0.5 格距
    // 残差门（错配假设在此被拒绝）。
    SimXform X{};                       // ⑤ 精化回退用（H 空时）
    std::vector<int> bigMatch(5, -1);   // 图案锚 k → 检出大点下标
    if (!matchOverride.empty()) {
        X = fromPairs(pat[0], pat[1], bigs[0].cent, bigs[1].cent);
        for (int k = 0; k < 5; ++k) bigMatch[(size_t)k] = k;
    } else {
    // 检出最近对 (ia,ib)
    int ia = -1, ib = -1;
    double bestImg = 1e300;
    for (int i = 0; i < 5; ++i)
        for (int j = i + 1; j < 5; ++j) {
            const double d = cv::norm(bigs[i].cent - bigs[j].cent);
            if (d < bestImg) { bestImg = d; ia = i; ib = j; }
        }

    struct Hypothesis { SimXform T; int consistent = 0; };
    Hypothesis hyps[2] = {
        {fromPairs(pat[pa], pat[pb], bigs[ia].cent, bigs[ib].cent), 0},  // 正向
        {fromPairs(pat[pa], pat[pb], bigs[ib].cent, bigs[ia].cent), 0},  // 两端互换
    };
    // 一致性计数（门宽参数化：窄门 0.3 → 宽门 0.9 两级，见 kAnchorGateWide 注）
    const auto countConsistent = [&](double gate) {
        for (auto& h : hyps) {
            h.consistent = 0;
            const double pitchPx = h.T.s * spec.pitchMm;
            std::vector<char> used(5, 0);
            for (int k = 0; k < 5; ++k) {
                if (k == pa || k == pb) continue;
                const cv::Point2d q = h.T.toImg(pat[k]);
                int best = -1;
                double bd = 1e300;
                for (int i = 0; i < 5; ++i)
                    if (!used[i]) {
                        const double d = cv::norm(bigs[i].cent - q);
                        if (d < bd) { bd = d; best = i; }
                    }
                used[best] = 1;  // 各锚占用互异大点
                if (bd < gate * pitchPx) ++h.consistent;
            }
        }
    };
    countConsistent(kAnchorGate);
    if (hyps[0].consistent < 2 && hyps[1].consistent < 2)
        countConsistent(kAnchorGateWide);  // 透视宽容重试（正确性由 ⑤ 步 H 残差门兜底）
    res.anchorHypotheses = (int)(hyps[0].consistent >= 2) + (int)(hyps[1].consistent >= 2);
    const int bestIdx = hyps[1].consistent > hyps[0].consistent ? 1 : 0;
    if (hyps[bestIdx].consistent < 2) {
        res.message = "指纹匹配无假设达 2/3 一致（锚对校验失败）";
        return res;
    }
    if (res.anchorHypotheses != 1) {
        res.message = "指纹匹配歧义（双假设并列通过）";
        return res;
    }
    X = hyps[bestIdx].T;

    // ---- ⑤ 锚对应：贪心指派（相似变换投影；残差门在 pitchPx 定夺后校验） ------
    {
        std::vector<char> used(5, 0);
        for (int k = 0; k < 5; ++k) {
            const cv::Point2d q = X.toImg(pat[k]);
            int best = -1;
            double bd = 1e300;
            for (int i = 0; i < 5; ++i)
                if (!used[i]) {
                    const double d = cv::norm(bigs[i].cent - q);
                    if (d < bd) { bd = d; best = i; }
                }
            used[best] = 1;  // 5 锚 ↔ 5 大点，恒有解
            bigMatch[k] = best;
        }
    }
    }  // else（非枚举回退）结束

    // ---- 单应精化：5 锚精确对 → H（板系 mm → 像素；透视/畸变下优于相似变换） ---
    // H 求解失败（空）→ 回退相似变换；假设检验仍用 SimXform（不变）。
    std::vector<cv::Point2d> imgPts(5);
    for (int k = 0; k < 5; ++k) imgPts[k] = bigs[bigMatch[k]].cent;
    BoardMap map;
    map.X = &X;
    const cv::Mat H = cv::findHomography(pat, imgPts, 0);  // 无鲁棒标志：5 对精确对应
    if (!H.empty()) {
        map.H = H;
        map.Hinv = H.inv();
    }
    // 投影格距（板原点处，px）——后续 0.35/0.5 门的统一尺度
    const double pitchPx =
        cv::norm(map.toImg(spec.dotAt(0, 0)) - map.toImg(spec.dotAt(1, 0)));

    // 锚指派残差门（0.5 格距）：超限按假设失败处理。
    // 残差基准＝精化映射 map（H 或相似回退）投影，而非 2 点相似变换 X——大物理板
    // （如 300×240mm）透视＋径向畸变下 X 自身失拟可达 ~0.5 格距，把「模型误差」
    // 误判成「指派误差」（m10 G5 实测 62px 门 59.8px）；5 对自洽指派对 H 残差≈0，
    // 错配/互换才留大残差（10 约束 vs 8 自由度吸收不掉），语义回归「指派」本身。
    for (int k = 0; k < 5; ++k) {
        const double resid = cv::norm(imgPts[k] - map.toImg(pat[k]));
        if (resid >= 0.5 * pitchPx) {
            char buf[256];
            std::snprintf(buf, sizeof(buf), "锚指派残差超限（%.1f px ≥ 0.5 格距），假设失效",
                          resid);
            res.message = buf;
            return res;
        }
    }

    // ---- ⑤ 大点编号：锚对应直接落位 ------------------------------------------
    std::vector<Cell> cell((size_t)spec.cols * spec.rows, Cell::Empty);
    auto cellAt = [&](int c, int r) -> Cell& { return cell[(size_t)r * spec.cols + c]; };
    std::vector<int> cellDot((size_t)spec.cols * spec.rows, -1);  // 格位 → res.dots 下标
    for (const auto& m : spec.missingDots) cellAt(m.x, m.y) = Cell::Missing;
    for (const auto& g : spec.bigDots) cellAt(g.x, g.y) = Cell::Big;  // 先占位防小点抢占

    for (int k = 0; k < 5; ++k) {
        NumberedDot d;
        d.col = spec.bigDots[k].x;
        d.row = spec.bigDots[k].y;
        d.center = bigs[bigMatch[k]].cent;
        d.big = true;
        cellDot[(size_t)d.row * spec.cols + d.col] = (int)res.dots.size();
        res.dots.push_back(d);
    }

    // ---- ⑥ 小点编号：反投板系 → lround 吸附格位 → 残差门 + 格位争用 ----------
    for (auto& sm : smalls) {
        const cv::Point2d bp = map.toBoard(sm.cent);
        const int col = (int)std::lround(bp.x / spec.pitchMm + (spec.cols - 1) / 2.0);
        const int row = (int)std::lround(bp.y / spec.pitchMm + (spec.rows - 1) / 2.0);
        if (col < 0 || col >= spec.cols || row < 0 || row >= spec.rows) continue;  // 界外
        // 离格门（像域）：斑块质心与吸附格心投影的偏差 < 格位指派窗
        const double resid = cv::norm(sm.cent - map.toImg(spec.dotAt(col, row)));
        if (resid >= kCellGate * pitchPx) continue;
        Cell& st = cellAt(col, row);
        if (st == Cell::Empty) {
            st = Cell::Small;
            NumberedDot d;
            d.col = col;
            d.row = row;
            d.center = sm.cent;
            d.big = false;
            cellDot[(size_t)row * spec.cols + col] = (int)res.dots.size();
            res.dots.push_back(d);
        } else if (st == Cell::Small) {
            // 格位争用：保留更贴近格心投影者
            const int di = cellDot[(size_t)row * spec.cols + col];
            const double oldResid =
                cv::norm(cv::Point2d(res.dots[di].center) - map.toImg(spec.dotAt(col, row)));
            if (resid < oldResid) res.dots[di].center = sm.cent;
        }  // Missing/Big：占位格，跳过
    }

    // ---- ⑦ missing 汇总：所有从未指派的界内格位（板定义缺失 ∪ 未检出） --------
    for (int r = 0; r < spec.rows; ++r)
        for (int c = 0; c < spec.cols; ++c) {
            const Cell st = cellAt(c, r);
            if (st == Cell::Empty || st == Cell::Missing) res.missing.push_back({c, r});
        }

    // ---- ⑧ 板→像映射导出：消费方（板范围激光门控）投影物理板矩形用 -----------
    if (!map.H.empty()) {
        // findHomography 输出 3×3 CV_64F（齐次尺度任意；齐次除法投影尺度不变）
        for (int r = 0; r < 3; ++r)
            for (int q = 0; q < 3; ++q) res.boardToImg(r, q) = map.H.at<double>(r, q);
    } else {  // 相似回退：[[s·c,−s·sn,tx],[s·sn,s·c,ty],[0,0,1]]（同 SimXform::toImg）
        res.boardToImg = cv::Matx33d(
            map.X->s * map.X->c, -map.X->s * map.X->sn, map.X->t.x,
            map.X->s * map.X->sn,  map.X->s * map.X->c, map.X->t.y,
            0.0, 0.0, 1.0);
    }

    res.success = true;
    return res;
}

}  // namespace scal
