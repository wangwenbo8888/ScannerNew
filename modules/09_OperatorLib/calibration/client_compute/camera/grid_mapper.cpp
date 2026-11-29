// 261128 并入自沙盒 sandbox/sandbox_client_calib/src/camera/grid_mapper.cpp（客户端标定计算链并入主仓 09：
// 算法与沙盒一致，仅 include 路径/命名空间适配。此后以主仓为准——沙盒 C++ 计算链冻结）
// grid_mapper.cpp -- 网格拓扑对应实现（连通分量整型化 + 轴规范化 + 维度过滤 + IPPE roll 消歧）
#include "grid_mapper.h"
#include "calibration/client/board_numbering.h"  // 261121 Task B：NumberingResult（锚点交叉匹配）

#include <algorithm>
#include <cmath>
#include <map>
#include <opencv2/calib3d.hpp>

namespace scal {
namespace {

struct GridFit {
    bool ok = false;
    std::string err;
    std::vector<cv::Point2i> ij;  // 每点整型网格坐标（i=列向、j=行向，0 基）
    double pitch = 0.0;
};

double medianOf(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

GridFit fitGrid(const std::vector<cv::Point2f>& pts) {
    GridFit g;
    const int n = static_cast<int>(pts.size());
    if (n < 6) { g.err = "TOO_FEW"; return g; }
    // 最近邻 → pitch0
    std::vector<double> nn(n, 1e18);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            if (i != j) {
                double dx = pts[i].x - pts[j].x, dy = pts[i].y - pts[j].y;
                double d = std::sqrt(dx * dx + dy * dy);
                if (d < nn[i]) nn[i] = d;
            }
    const double pitch0 = medianOf(nn);
    if (pitch0 <= 1.0) { g.err = "DEGENERATE_PITCH"; return g; }
    // 邻接边（<1.6 pitch0）角度环形平滑直方图（±2 桶）→ 主方向
    std::vector<int> hist(36, 0);
    std::vector<double> edgeAng;
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j) {
            double dx = pts[j].x - pts[i].x, dy = pts[j].y - pts[i].y;
            double d = std::sqrt(dx * dx + dy * dy);
            if (d < 1.6 * pitch0) {
                double a = std::atan2(dy, dx);
                if (a < 0) a += CV_PI;
                if (a >= CV_PI) a -= CV_PI;
                edgeAng.push_back(a);
                hist[static_cast<int>(a / CV_PI * 36) % 36]++;
            }
        }
    std::vector<double> smooth(36, 0.0);
    for (int b = 0; b < 36; ++b) {
        double s = 0;
        for (int k = -2; k <= 2; ++k) s += hist[((b + k) % 36 + 36) % 36];
        smooth[b] = s;
    }
    int bestBin = 0;
    for (int b = 1; b < 36; ++b)
        if (smooth[b] > smooth[bestBin]) bestBin = b;
    double asum = 0; int acnt = 0;
    double ubin = bestBin * CV_PI / 36.0;
    for (double a : edgeAng) {
        double d = std::abs(a - ubin);
        d = std::min(d, CV_PI - d);
        if (d > 10.0 * CV_PI / 180.0) continue;
        double a2 = a;  // 回卷到参考角附近（179.7° 应记作 -0.3°）
        if (a2 - ubin > CV_PI / 2) a2 -= CV_PI;
        if (ubin - a2 > CV_PI / 2) a2 += CV_PI;
        asum += a2; ++acnt;
    }
    if (acnt < 10) { g.err = "AXIS_WEAK"; return g; }
    double ua = asum / acnt;
    if (const char* dbg = std::getenv("SCAL_GRID_DEBUG"))
        if (dbg[0] == '1')
            std::fprintf(stderr, "[axis] bestBin=%d ua=%.3fdeg acnt=%d pitch0=%.2f\\n",
                         bestBin, ua * 180 / CV_PI, acnt, pitch0);
    cv::Point2d u(std::cos(ua), std::sin(ua)), v(-u.y, u.x);
    // 方向精化 ×2：|∠u|<15° 的邻接边符号对齐后取平均方向（消直方图分箱残差）
    for (int it = 0; it < 2; ++it) {
        double sx = 0, sy = 0;
        for (int i = 0; i < n; ++i)
            for (int j = i + 1; j < n; ++j) {
                double dx = pts[j].x - pts[i].x, dy = pts[j].y - pts[i].y;
                double d = std::sqrt(dx * dx + dy * dy);
                if (d < 0.9 * pitch0 || d > 1.2 * pitch0) continue;
                dx /= d; dy /= d;
                double dot = dx * u.x + dy * u.y;
                if (std::abs(dot) < std::cos(15.0 * CV_PI / 180.0)) continue;
                if (dot < 0) { dx = -dx; dy = -dy; }
                sx += dx; sy += dy;
            }
        double m2 = std::sqrt(sx * sx + sy * sy);
        if (m2 < 1e-6) break;
        u = cv::Point2d(sx / m2, sy / m2);
        v = cv::Point2d(-u.y, u.x);
    }
    // 轴向归一化：u 恒取跨度更长方向（11×8 板 ⇒ u=列向），使候选集确定
    {
        double cxm = 0, cym = 0;
        for (auto& p : pts) { cxm += p.x; cym += p.y; }
        cxm /= n; cym /= n;
        double umin = 1e18, umax = -1e18, wmin = 1e18, wmax = -1e18;
        for (auto& p : pts) {
            double a = (p.x - cxm) * u.x + (p.y - cym) * u.y;
            double b = (p.x - cxm) * v.x + (p.y - cym) * v.y;
            umin = std::min(umin, a); umax = std::max(umax, a);
            wmin = std::min(wmin, b); wmax = std::max(wmax, b);
        }
        if ((wmax - wmin) > (umax - umin) + 1e-9) std::swap(u, v);
    }
    // 手性规范化：u×v 恒指向屏幕内（否则镜像指派，旋转变体覆盖不了）
    if (u.x * v.y - u.y * v.x < 0) v = cv::Point2d(-v.x, -v.y);
    // u 符号规范化：u 优先 +x（竖直时 +y）；同步翻 v 保持手性
    if (u.x < -1e-9 || (std::abs(u.x) <= 1e-9 && u.y < 0)) {
        u = cv::Point2d(-u.x, -u.y);
        v = cv::Point2d(-v.x, -v.y);
    }
    auto fuOf = [&](int i) { return pts[i].x * u.x + pts[i].y * u.y; };
    auto fvOf = [&](int i) { return pts[i].x * v.x + pts[i].y * v.y; };
    // —— 行分量：u 型邻接连通（抗行内倾斜）——
    std::vector<int> parU(n);
    for (int i = 0; i < n; ++i) parU[i] = i;
    auto find = [](std::vector<int>& par, int x) {
        while (par[x] != x) { par[x] = par[par[x]]; x = par[x]; }
        return x;
    };
    auto uni = [&](std::vector<int>& par, int a, int b) {
        a = find(par, a); b = find(par, b);
        if (a != b) par[a] = b;
    };
    const double cosThr = std::cos(25.0 * CV_PI / 180.0);
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j) {
            double dx = pts[j].x - pts[i].x, dy = pts[j].y - pts[i].y;
            double d = std::sqrt(dx * dx + dy * dy);
            if (d < 0.45 * pitch0 || d > 1.8 * pitch0) continue;
            dx /= d; dy /= d;
            if (std::abs(dx * u.x + dy * u.y) > cosThr) uni(parU, i, j);  // 同行
        }
    // 行分量按 fv 均值排序 → j
    std::vector<std::vector<int>> rows;
    {
        std::map<int, std::vector<int>> rmap;
        for (int i = 0; i < n; ++i) rmap[find(parU, i)].push_back(i);
        for (auto& kv : rmap) rows.push_back(kv.second);
    }
    std::sort(rows.begin(), rows.end(), [&](const std::vector<int>& a, const std::vector<int>& b) {
        double ma = 0, mb = 0;
        for (int i : a) ma += fvOf(i);
        for (int i : b) mb += fvOf(i);
        return ma / a.size() < mb / b.size();
    });
    // —— 列指标：行内 fu 排序定局部秩，跨行 v 型邻接边多数投票对齐偏移（抗列距透视收缩）——
    // v 型邻接边（同列相邻行点对）
    std::vector<std::pair<int, int>> vEdges;
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j) {
            double dx = pts[j].x - pts[i].x, dy = pts[j].y - pts[i].y;
            double d = std::sqrt(dx * dx + dy * dy);
            if (d < 0.45 * pitch0 || d > 1.8 * pitch0) continue;
            dx /= d; dy /= d;
            if (std::abs(dx * v.x + dy * v.y) > cosThr) vEdges.push_back({i, j});
        }
    std::vector<int> I(n, -1);
    {
        // 行内秩
        std::vector<std::vector<int>> rowPts = rows;  // 已按 fv 排序的行分量
        std::vector<std::vector<int>> rankInRow(rows.size());
        std::vector<int> rowOf(n, -1), rankOf(n, -1);
        std::vector<bool> rowKnown(rows.size(), false);
        for (size_t r = 0; r < rows.size(); ++r) {
            auto rp = rows[r];
            std::sort(rp.begin(), rp.end(), [&](int a, int b) { return fuOf(a) < fuOf(b); });
            rowPts[r] = rp;
            for (int k = 0; k < (int)rp.size(); ++k) {
                rowOf[rp[k]] = (int)r;
                rankOf[rp[k]] = k;
            }
        }
        // 首行偏移 0，逐行（按 fv 序）用 v 边对齐
        for (int p : rowPts[0]) I[p] = rankOf[p];
        for (size_t r = 1; r < rows.size(); ++r) {
            std::map<int, int> votes;
            for (int p : rowPts[r]) {
                if (rowOf[p] < 0) continue;
                for (auto& e : vEdges) {
                    int other = -1;
                    if (e.first == p) other = e.second;
                    else if (e.second == p) other = e.first;
                    if (other < 0 || rowOf[other] == (int)r || !rowKnown[rowOf[other]]) continue;
                    if (rankOf[other] < 0 || I[other] < 0) continue;
                    votes[I[other] - rankOf[p]]++;
                }
            }
            int off = 0, bestv = -1;
            for (auto& kv : votes)
                if (kv.second > bestv) { bestv = kv.second; off = kv.first; }
            for (int p : rowPts[r]) I[p] = rankOf[p] + off;
            rowKnown[r] = true;
        }
    }
    std::vector<int> J(n, -1);
    for (int r = 0; r < (int)rows.size(); ++r)
        for (int i : rows[r]) J[i] = r;
    for (int i = 0; i < n; ++i)
        if (I[i] < 0 || J[i] < 0) { g.err = "GRID_SPLIT"; return g; }
    {
        std::vector<std::pair<int, int>> key(n);
        for (int i = 0; i < n; ++i) key[i] = {I[i], J[i]};
        std::vector<int> ord(n);
        for (int i = 0; i < n; ++i) ord[i] = i;
        std::sort(ord.begin(), ord.end(), [&](int a, int b) { return key[a] < key[b]; });
        for (int k = 1; k < n; ++k)
            if (key[ord[k]] == key[ord[k - 1]]) {
                g.err = "DUPLICATE";
                std::printf("[dup] (%d,%d): p%d fu=%.1f | p%d fu=%.1f pitch0=%.1f\n",
                            I[ord[k]], J[ord[k]], ord[k - 1], fuOf(ord[k - 1]), ord[k], fuOf(ord[k]), pitch0);
                std::fflush(stdout);
                return g;
            }
    }
    g.ij.clear();
    for (int i = 0; i < n; ++i) g.ij.emplace_back(I[i], J[i]);
    g.pitch = pitch0;
    g.ok = true;
    return g;
}

struct VariantMap {
    int W = 0, H = 0;  // 检测网格 extents（W=列向点数、H=行向点数）
    void map(int rotId, int i, int j, int& col, int& row) const {
        switch (rotId) {
        case 0:   col = i; row = j; break;
        case 180: col = W - 1 - i; row = H - 1 - j; break;
        case 90:  col = H - 1 - j; row = i; break;
        default:  col = j; row = W - 1 - i; break;  // 270
        }
    }
};

}  // namespace

GridMapResult mapDotsToBoard(const std::vector<cv::Point2f>& centers,
                             const scal::BoardSpec& board,
                             const cv::Matx33d& K0, const cv::Mat& dist0,
                             const cv::Matx33d* Rtarget,
                             int sessionConvention, int forceRotId, int rotOffsetDeg) {
    GridMapResult r;
    const int n = static_cast<int>(centers.size());
    const int expect = board.pointCount();
    // 复制点前置检查（N-U11 几何损坏类）
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j) {
            double dx = centers[i].x - centers[j].x, dy = centers[i].y - centers[j].y;
            if (std::sqrt(dx * dx + dy * dy) < 0.1) {
                r.reason = "DUPLICATE"; r.message = "coincident centers"; return r;
            }
        }
    if (n > expect) { r.reason = "EXTRA_POINTS"; r.message = "n>board"; return r; }
    if (n < expect) { r.reason = "MISSING_POINTS"; r.message = "n<board"; return r; }

    GridFit gf = fitGrid(centers);
    if (!gf.ok) { r.reason = gf.err; r.message = "grid fit failed"; return r; }
    int W = 0, H = 0;
    for (auto& p : gf.ij) { W = std::max(W, p.x); H = std::max(H, p.y); }
    ++W; ++H;
    VariantMap vm{W, H};

    auto dimValid = [&](int rot) {
        if (rot == 0 || rot == 180) return W == board.cols && H == board.rows;
        return W == board.rows && H == board.cols;
    };
    const int allRots[4] = {0, 90, 180, 270};
    for (int rot : allRots)
        if (dimValid(rot)) r.candidates.push_back(rot);
    if (r.candidates.empty()) {
        r.reason = "DIM_MISMATCH";
        r.message = "grid " + std::to_string(W) + "x" + std::to_string(H) +
                    " vs board " + std::to_string(board.cols) + "x" + std::to_string(board.rows);
        return r;
    }

    // 每变体：洞位否决 + IPPE 双解 PnP 评分（正视二义性双解都打分取优）
    double best = 1e18; int bestRot = -1, secondRot = -1; double second = 1e18;
    std::vector<double> scores;
    for (int rot : r.candidates) {
        std::vector<cv::Point3f> obj;
        std::vector<cv::Point2f> img;
        bool holeHit = false;
        for (int i = 0; i < n; ++i) {
            int col, row; vm.map(rot, gf.ij[i].x, gf.ij[i].y, col, row);
            if (board.isMissing(col, row)) { holeHit = true; break; }
            cv::Point2d b = board.dotAt(col, row);
            obj.emplace_back((float)b.x, (float)b.y, 0.f);
            img.push_back(centers[i]);
        }
        if (holeHit) { scores.push_back(-1.0); continue; }
        std::vector<cv::Mat> rvecs2, tvecs2;
        bool ok = cv::solvePnPGeneric(obj, img, cv::Mat(K0), dist0, rvecs2, tvecs2,
                                      false, cv::SOLVEPNP_IPPE);
        {  // SQPNP 补充解源（IPPE 偶发数值失灵的兜底；rms 门控自然去重）
            cv::Mat rv, tv;
            if (cv::solvePnP(obj, img, cv::Mat(K0), dist0, rv, tv, false, cv::SOLVEPNP_SQPNP)) {
                rvecs2.push_back(rv);
                tvecs2.push_back(tv);
            }
        }
        if (!ok || rvecs2.empty()) { scores.push_back(-1.0); continue; }
        double sc = -1;
        if (Rtarget) {
            // 解按重投影 RMS 门控竞争：真解 rms~1e-6、平面翻转解 rms~px 级（可分离）
            double minRms = 1e18;
            std::vector<double> rms(rvecs2.size(), 0.0);
            for (size_t s = 0; s < rvecs2.size(); ++s) {
                std::vector<cv::Point2f> pr;
                cv::projectPoints(obj, rvecs2[s], tvecs2[s], cv::Mat(K0), dist0, pr);
                double e = 0;
                for (size_t t = 0; t < pr.size(); ++t) {
                    double dx = pr[t].x - img[t].x, dy = pr[t].y - img[t].y;
                    e += dx * dx + dy * dy;
                }
                rms[s] = std::sqrt(e / pr.size());
                minRms = std::min(minRms, rms[s]);
            }
            for (size_t s = 0; s < rvecs2.size(); ++s) {
                if (rms[s] > 1.5 * minRms + 0.05) continue;  // 翻转解劣化明显 → 不竞争
                cv::Mat Rk; cv::Rodrigues(rvecs2[s], Rk);
                cv::Mat Rt = cv::Mat(cv::Matx33d(*Rtarget));
                double tr = 0;
                for (int a = 0; a < 3; ++a)
                    for (int b = 0; b < 3; ++b) tr += Rk.at<double>(a, b) * Rt.at<double>(a, b);
                double ang = std::acos(std::max(-1.0, std::min(1.0, (tr - 1.0) / 2.0))) * 180.0 / CV_PI;
                if (const char* dbg = std::getenv("SCAL_GRID_DEBUG"))
                    if (dbg[0] == '1')
                        std::fprintf(stderr, "[score] rot=%d sol=%d rms=%.6f ang=%.2f\\n", rot, (int)s, rms[s], ang);
                sc = (sc < 0) ? ang : std::min(sc, ang);
            }
        }
        scores.push_back(sc);
        if (sc >= 0 && sc < best) { second = best; secondRot = bestRot; best = sc; bestRot = rot; }
        else if (sc >= 0 && sc < second) { second = sc; secondRot = rot; }
    }
    r.scoresDeg = scores;

    if (Rtarget) {
        if (bestRot < 0) { r.reason = "PNP_FAIL"; r.message = "all candidates rejected"; return r; }
        r.rotId = (forceRotId >= 0) ? forceRotId : bestRot;
        if (rotOffsetDeg == 180) r.rotId = (r.rotId + 180) % 360;
        r.bestScoreDeg = best;
        r.secondScoreDeg = (secondRot < 0 || second >= 1e17) ? -1 : second;
        r.planeRmsDeg = variantReprojRms(centers, board, r.rotId, K0, dist0);
    } else {
        r.ambiguous = true;
        r.rotId = (forceRotId >= 0) ? forceRotId : sessionConvention;
        if (rotOffsetDeg == 180) r.rotId = (r.rotId + 180) % 360;
        r.planeRmsDeg = variantReprojRms(centers, board, r.rotId, K0, dist0);
    }

    int col, row;
    for (int i = 0; i < n; ++i) {
        vm.map(r.rotId, gf.ij[i].x, gf.ij[i].y, col, row);
        r.boardIdx.push_back(row * board.cols + col);
    }
    std::vector<int> srt(r.boardIdx);
    std::sort(srt.begin(), srt.end());
    for (size_t i = 0; i < srt.size(); ++i)
        if (srt[i] != (int)i) {
            r.reason = "IDENTITY_MISMATCH"; r.message = "assignment not a permutation";
            r.success = false; return r;
        }
    r.success = true;
    r.reason = "OK";
    return r;
}

double variantReprojRms(const std::vector<cv::Point2f>& centers,
                        const scal::BoardSpec& board, int rotId,
                        const cv::Matx33d& K0, const cv::Mat& dist0) {
    GridFit gf = fitGrid(centers);
    if (!gf.ok) return -1;
    int W = 0, H = 0;
    for (auto& p : gf.ij) { W = std::max(W, p.x); H = std::max(H, p.y); }
    ++W; ++H;
    VariantMap vm{W, H};
    std::vector<cv::Point3f> obj;
    for (size_t i = 0; i < centers.size(); ++i) {
        int col, row; vm.map(rotId, gf.ij[i].x, gf.ij[i].y, col, row);
        cv::Point2d b = board.dotAt(col, row);
        obj.emplace_back((float)b.x, (float)b.y, 0.f);
    }
    cv::Mat rvec, tvec;
    if (!cv::solvePnP(obj, centers, cv::Mat(K0), dist0, rvec, tvec, false, cv::SOLVEPNP_ITERATIVE))
        return -1;
    std::vector<cv::Point2f> proj;
    cv::projectPoints(obj, rvec, tvec, cv::Mat(K0), dist0, proj);
    double s = 0;
    for (size_t i = 0; i < proj.size(); ++i) {
        double dx = proj[i].x - centers[i].x, dy = proj[i].y - centers[i].y;
        s += dx * dx + dy * dy;
    }
    return std::sqrt(s / proj.size());
}

// ---- 261121 Task B：锚点编号交叉匹配（见 grid_mapper.h 注释）----
GridMapResult mapDotsToBoardByAnchor(const std::vector<cv::Point2f>& centers,
                                     const NumberingResult& numbered,
                                     const scal::BoardSpec& board,
                                     double tolPx, double* meanDistPx) {
    GridMapResult r;
    if (meanDistPx) *meanDistPx = -1.0;
    if (!numbered.success || numbered.dots.empty()) {
        r.reason = "NUMBERING_FAIL";
        r.message = "numberBoard: " + numbered.message;
        return r;
    }
    const int expect = board.pointCount();
    if ((int)centers.size() > expect) {
        r.reason = "EXTRA_POINTS";
        r.message = "centers " + std::to_string(centers.size()) + " != board " +
                    std::to_string(expect);
        return r;
    }
    // 261122 部分网格放行（实机帧边缘点常被裁 74-98/99）：少点不再整体拒绝——
    // 逐点最近邻匹配天然支持部分集，未匹配的 numbered 点自然弃用；
    // 数量下限由调用方把控（camera_chain minDotsPerView，CALIB_MIN_DOTS）。
    // 最近邻交叉匹配：精确中心 → numberBoard blob 质心（≤ tolPx 转移编号）
    r.boardIdx.assign(centers.size(), -1);
    // 261128 格位索引口径：格位点 row*cols+col ∈ [0, cols*rows)；网格外锚
    //（col=-1）映射虚拟格位 [cols*rows, +nOff)——与 camera_chain objTpl 对齐
    const int nCells = board.cols * board.rows;
    const int nGridAnchors = (int)board.bigDots.size();
    const auto cellIndexOf = [&](const NumberedDot& nd) -> int {
        if (nd.col >= 0 && nd.row >= 0) return nd.row * board.cols + nd.col;
        if (nd.anchorIdx >= nGridAnchors)
            return nCells + (nd.anchorIdx - nGridAnchors);
        return -1;
    };
    std::vector<char> cellTaken((size_t)nCells + board.bigDotMm.size(), 0);
    double sum = 0.0;
    for (size_t i = 0; i < centers.size(); ++i) {
        int best = -1;
        double bd = 1e18;
        for (size_t k = 0; k < numbered.dots.size(); ++k) {
            const double dx = centers[i].x - numbered.dots[k].center.x;
            const double dy = centers[i].y - numbered.dots[k].center.y;
            const double d = std::sqrt(dx * dx + dy * dy);
            if (d < bd) { bd = d; best = (int)k; }
        }
        if (best < 0 || bd > tolPx) {
            r.reason = "ANCHOR_MATCH_MISS";
            r.message = "center #" + std::to_string(i) + " no numbered dot within " +
                        std::to_string(tolPx) + "px (best=" + std::to_string(bd) + ")";
            return r;
        }
        const auto& nd = numbered.dots[best];
        const int cellIdx = cellIndexOf(nd);
        if (cellIdx < 0 || cellIdx >= (int)cellTaken.size()) {
            r.reason = "BAD_CELL";
            r.message = "numbered dot has invalid cell index";
            return r;
        }
        if (cellTaken[(size_t)cellIdx]) {
            r.reason = "DUPLICATE_CELL";
            r.message = "grid cell (" + std::to_string(nd.col) + "," +
                        std::to_string(nd.row) + ") assigned twice";
            return r;
        }
        cellTaken[(size_t)cellIdx] = 1;
        r.boardIdx[i] = cellIdx;
        sum += bd;
    }
    // 编号即身份：无旋转二义性可言（消歧由五锚指纹在 numberBoard 内完成）
    r.rotId = 0;
    r.ambiguous = false;
    r.success = true;
    r.reason = "OK";
    if (meanDistPx) *meanDistPx = sum / (double)centers.size();
    return r;
}

// 261122 直通模式：numberBoard 编号即身份，blob 质心即中心（实机帧工厂椭圆链
// 退化——25/98 且含退化椭圆；交叉匹配无从谈起。质心精度 ~0.2-0.5px，标定可用）。
GridMapResult mapDotsToBoardByNumbering(const NumberingResult& numbered,
                                        const scal::BoardSpec& board) {
    GridMapResult r;
    if (!numbered.success || numbered.dots.empty()) {
        r.reason = "NUMBERING_FAIL";
        r.message = "numberBoard: " + numbered.message;
        return r;
    }
    // 261128 格位索引口径（与 mapDotsToBoardByAnchor/camera_chain objTpl 对齐）：
    // 格位点 row*cols+col；网格外锚（col=-1）→ 虚拟格位 cols*rows + (anchorIdx-格位锚数)
    const int nCells = board.cols * board.rows;
    const int nGridAnchors = (int)board.bigDots.size();
    r.boardIdx.resize(numbered.dots.size());
    for (size_t k = 0; k < numbered.dots.size(); ++k) {
        const auto& nd = numbered.dots[k];
        if (nd.col >= 0 && nd.row >= 0)
            r.boardIdx[k] = nd.row * board.cols + nd.col;
        else if (nd.anchorIdx >= nGridAnchors)
            r.boardIdx[k] = nCells + (nd.anchorIdx - nGridAnchors);
        else
            r.boardIdx[k] = -1;   // 非法——防御（消费方按 <0 剔除）
    }
    r.rotId = 0;
    r.ambiguous = false;
    r.success = true;
    r.reason = "OK_DIRECT";
    return r;
}

}  // namespace scal
