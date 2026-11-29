// track_matching.cpp —— 未编码点轨迹构建实现（见 track_matching.h 头注）
#include "track_matching.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <numeric>
#include <set>

namespace calib {
namespace {

// 归一化 DLT 单应拟合（认证 fit_homography：Ts 为 2×2 归一化 + 平移）
struct Normalization {
    Eigen::Matrix3d T = Eigen::Matrix3d::Identity();
};
Normalization makeNorm(const std::vector<std::pair<double, double>>& pts) {
    double cx = 0, cy = 0;
    for (auto& p : pts) { cx += p.first; cy += p.second; }
    cx /= (double)pts.size();
    cy /= (double)pts.size();
    double m = 0;
    for (auto& p : pts) m += std::hypot(p.first - cx, p.second - cy);
    m /= (double)pts.size();
    double s = (m > 1e-12) ? std::sqrt(2.0) / m : 1.0;
    Normalization n;
    n.T << s, 0, -s * cx, 0, s, -s * cy, 0, 0, 1;
    return n;
}
Eigen::Vector3d applyH(const Eigen::Matrix3d& H, double x, double y) {
    Eigen::Vector3d v(x, y, 1.0);
    Eigen::Vector3d w = H * v;
    return w / w[2];
}

} // namespace

std::optional<Eigen::Matrix3d> fitHomography(
    const std::vector<std::pair<double, double>>& src,
    const std::vector<std::pair<double, double>>& dst) {
    if (src.size() < 4 || src.size() != dst.size()) return std::nullopt;
    Normalization ns = makeNorm(src), nd = makeNorm(dst);
    Eigen::MatrixXd A(2 * (int)src.size(), 9);
    A.setZero();
    for (size_t i = 0; i < src.size(); ++i) {
        Eigen::Vector3d s = ns.T * Eigen::Vector3d(src[i].first, src[i].second, 1.0);
        Eigen::Vector3d d = nd.T * Eigen::Vector3d(dst[i].first, dst[i].second, 1.0);
        const double x = s[0], y = s[1], u = d[0], v = d[1];
        A.row(2 * (int)i)     << x, y, 1, 0, 0, 0, -u * x, -u * y, -u;
        A.row(2 * (int)i + 1) << 0, 0, 0, x, y, 1, -v * x, -v * y, -v;
    }
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(A, Eigen::ComputeFullV);
    Eigen::Matrix3d Hn;
    Eigen::VectorXd last = svd.matrixV().col(8);
    for (int i = 0; i < 9; ++i) Hn(i / 3, i % 3) = last[i];
    Eigen::Matrix3d H = nd.T.inverse() * Hn * ns.T;
    return H / H(2, 2);
}

std::vector<std::pair<int, int>> matchPairByHomography(
    const std::vector<std::pair<double, double>>& codedA,
    const std::vector<std::pair<double, double>>& codedB,
    const std::vector<std::pair<double, double>>& uncA,
    const std::vector<std::pair<double, double>>& uncB,
    double ransacThrPx, int ransacIters, double skipMedResPx, int minInliers) {
    std::vector<std::pair<int, int>> out;
    if ((int)codedA.size() < minInliers || uncA.empty() || uncB.empty())
        return out;
    // RANSAC（认证：4 点采样、内点阈值、双轮精化——内点<6 或中位残差>2px 弃对）
    // RNG：认证 fit_homography_ransac 用 numpy default_rng(12345)；本实现用
    // 确定性线性同余（位级轨迹不追认证——稠密网终点由 G4/G5/G2 门裁决，
    // 偏差登记见说明与交接.md #9）
    struct Lcg { uint64_t s = 12345; uint64_t next() { s = s * 6364136223846793005ULL + 1442695040888963407ULL; return s; } };
    Lcg rng;
    auto pick4 = [&](int n) {
        std::vector<int> idx;
        while ((int)idx.size() < 4) {
            int k = (int)(rng.next() % (uint64_t)n);
            if (std::find(idx.begin(), idx.end(), k) == idx.end()) idx.push_back(k);
        }
        return idx;
    };
    std::vector<char> bestMask(codedA.size(), 0);
    int bestInliers = -1;
    int n = (int)codedA.size();
    for (int it = 0; it < ransacIters; ++it) {
        std::vector<int> pick = pick4(n);
        std::vector<std::pair<double, double>> s4, d4;
        for (int k : pick) { s4.push_back(codedA[k]); d4.push_back(codedB[k]); }
        auto H = fitHomography(s4, d4);
        if (!H) continue;
        std::vector<char> mask(n, 0);
        int inliers = 0;
        for (int i = 0; i < n; ++i) {
            Eigen::Vector3d p = applyH(*H, codedA[i].first, codedA[i].second);
            double d = std::hypot(p[0] - codedB[i].first, p[1] - codedB[i].second);
            if (d < ransacThrPx) { mask[i] = 1; ++inliers; }
        }
        if (inliers > bestInliers) { bestInliers = inliers; bestMask = mask; }
        if (inliers >= n - 1) break;
    }
    if (bestInliers < minInliers) return out;
    // 精化两轮（认证：内点重拟合→阈值×2 再内点→再拟合）
    for (int round = 0; round < 2; ++round) {
        std::vector<std::pair<double, double>> s2, d2;
        for (int i = 0; i < n; ++i)
            if (bestMask[i]) { s2.push_back(codedA[i]); d2.push_back(codedB[i]); }
        if ((int)s2.size() < 4) break;
        auto H = fitHomography(s2, d2);
        if (!H) break;
        std::vector<char> mask(n, 0);
        for (int i = 0; i < n; ++i) {
            Eigen::Vector3d p = applyH(*H, codedA[i].first, codedA[i].second);
            double d = std::hypot(p[0] - codedB[i].first, p[1] - codedB[i].second);
            if (d < ransacThrPx * 2.0) mask[i] = 1;
        }
        std::vector<std::pair<double, double>> s3, d3;
        for (int i = 0; i < n; ++i)
            if (mask[i]) { s3.push_back(codedA[i]); d3.push_back(codedB[i]); }
        if ((int)s3.size() < 4) break;
        auto H3 = fitHomography(s3, d3);
        if (!H3) break;
        for (int i = 0; i < n; ++i) {
            Eigen::Vector3d p = applyH(*H3, codedA[i].first, codedA[i].second);
            double d = std::hypot(p[0] - codedB[i].first, p[1] - codedB[i].second);
            bestMask[i] = (d < ransacThrPx * 2.0) ? 1 : 0;
        }
        std::vector<std::pair<double, double>> sF, dF;
        for (int i = 0; i < n; ++i)
            if (bestMask[i]) { sF.push_back(codedA[i]); dF.push_back(codedB[i]); }
        if ((int)sF.size() < minInliers) return out;
        // 中位残差（精化后内点上）
        Eigen::Matrix3d HF = *fitHomography(sF, dF);
        std::vector<double> res;
        for (int i = 0; i < n; ++i) {
            if (!bestMask[i]) continue;
            Eigen::Vector3d p = applyH(HF, codedA[i].first, codedA[i].second);
            res.push_back(std::hypot(p[0] - codedB[i].first, p[1] - codedB[i].second));
        }
        if (res.empty()) return out;
        std::sort(res.begin(), res.end());
        double medRes = res[res.size() / 2];
        if (medRes > skipMedResPx) return out;   // 基线过大/非平面 → 弃对（靠链式传递）
        break;   // 两轮即止（认证两轮精化）
    }
    // 最终单应＝全体内点拟合
    std::vector<std::pair<double, double>> sF, dF;
    for (int i = 0; i < n; ++i)
        if (bestMask[i]) { sF.push_back(codedA[i]); dF.push_back(codedB[i]); }
    auto Hf = fitHomography(sF, dF);
    if (!Hf) return out;
    Eigen::Matrix3d Hinv = Hf->inverse();

    // 预测近邻 + 正反互检 + 一对一（认证 match_pair_h：贪心距离升序）
    double radius = 4.0;
    {
        // r = max(4, 3×内点中位残差)（认证口径）
        std::vector<std::pair<double, double>> s2, d2;
        for (int i = 0; i < n; ++i)
            if (bestMask[i]) { s2.push_back(codedA[i]); d2.push_back(codedB[i]); }
        Eigen::Matrix3d HF = *fitHomography(s2, d2);
        std::vector<double> res;
        for (int i = 0; i < n; ++i) {
            if (!bestMask[i]) continue;
            Eigen::Vector3d p = applyH(HF, codedA[i].first, codedA[i].second);
            res.push_back(std::hypot(p[0] - codedB[i].first, p[1] - codedB[i].second));
        }
        if (!res.empty()) {
            std::sort(res.begin(), res.end());
            radius = std::max(4.0, 3.0 * res[res.size() / 2]);
        }
    }
    struct Cand { double d; int ia, ib; };
    std::vector<Cand> cands;
    for (int ia = 0; ia < (int)uncA.size(); ++ia) {
        Eigen::Vector3d p = applyH(*Hf, uncA[ia].first, uncA[ia].second);
        for (int ib = 0; ib < (int)uncB.size(); ++ib) {
            double d = std::hypot(p[0] - uncB[ib].first, p[1] - uncB[ib].second);
            if (d < radius) cands.push_back({d, ia, ib});
        }
    }
    std::sort(cands.begin(), cands.end(),
              [](const Cand& x, const Cand& y) { return x.d < y.d; });
    std::set<int> usedA, usedB;
    for (auto& c : cands) {
        if (usedA.count(c.ia) || usedB.count(c.ib)) continue;
        // 正反互检：反单应回投
        Eigen::Vector3d q = applyH(Hinv, uncB[c.ib].first, uncB[c.ib].second);
        double back = std::hypot(q[0] - uncA[c.ia].first, q[1] - uncA[c.ia].second);
        if (back >= radius) continue;
        usedA.insert(c.ia);
        usedB.insert(c.ib);
        out.emplace_back(c.ia, c.ib);
    }
    return out;
}

namespace {
// 并查集
struct UF {
    std::map<std::pair<int, int>, std::pair<int, int>> p;   // (img,idx)→父
    std::pair<int, int> find(std::pair<int, int> a) {
        auto it = p.find(a);
        if (it == p.end()) { p[a] = a; return a; }
        if (it->second == a) return a;
        return it->second = find(it->second);
    }
    void unite(std::pair<int, int> a, std::pair<int, int> b) {
        auto ra = find(a), rb = find(b);
        if (ra != rb) p[rb] = ra;
    }
};
} // namespace

std::vector<TrackViews> buildTracks(
    const std::vector<std::tuple<int, int, int, int>>& pairMatches,
    const std::vector<std::vector<std::pair<double, double>>>& uncodedPerImage,
    int minViews) {
    UF uf;
    for (auto& [imgA, ia, imgB, ib] : pairMatches)
        uf.unite({imgA, ia}, {imgB, ib});
    std::map<std::pair<int, int>, std::vector<std::pair<int, int>>> clusters;
    for (auto& [k, _] : uf.p) clusters[uf.find(k)].push_back(k);
    std::vector<TrackViews> tracks;
    for (auto& [root, members] : clusters) {
        (void)root;
        // 认证语义：同图冲突保留先加入成员（这里取最小检测下标——确定性近似，
        // 认证的"先加入"按 pair 处理序，二者在半径窗口内等价）
        std::map<int, std::pair<int, std::pair<double, double>>> perImage;
        for (auto& [img, idx] : members) {
            auto it = perImage.find(img);
            if (it == perImage.end() || idx < it->second.first) {
                if (img < 0 || img >= (int)uncodedPerImage.size() ||
                    idx < 0 || idx >= (int)uncodedPerImage[img].size())
                    continue;
                perImage[img] = {idx, uncodedPerImage[img][idx]};
            }
        }
        if ((int)perImage.size() >= minViews) {
            TrackViews t;
            for (auto& [img, pv] : perImage) t[img] = pv.second;
            tracks.push_back(t);
        }
    }
    return tracks;
}

std::optional<std::pair<double, double>> projectPoint(
    const Eigen::Vector3d& P, const SimplePose& pose, const TrackCam& cam) {
    Eigen::Vector3d q = pose.R * (P - pose.C);
    if (q[2] >= 0.0) return std::nullopt;   // pgstudio 约定：相机沿 −Z 看
    double W2 = cam.W / 2.0, H2 = cam.H / 2.0;
    return std::make_pair(W2 - cam.F * q[0] / q[2], H2 + cam.F * q[1] / q[2]);
}

std::optional<Eigen::Vector3d> triangulateTrack(
    const TrackViews& views, const std::vector<SimplePose>& poses,
    const TrackCam& cam) {
    if (views.size() < 2) return std::nullopt;
    double W2 = cam.W / 2.0, H2 = cam.H / 2.0;
    std::vector<Eigen::Vector3d> rowsA, rowsB;   // A·X = b
    std::vector<double> b;
    for (auto& [imgIdx, uv] : views) {
        if (imgIdx < 0 || imgIdx >= (int)poses.size()) return std::nullopt;
        const SimplePose& p = poses[imgIdx];
        double x = (uv.first - W2) / cam.F;    // x=(u−W2)/F = −q0/q2（约定）
        double y = (uv.second - H2) / cam.F;   // y=(v−H2)/F = +q1/q2
        Eigen::Vector3d rA = p.R.row(0) + x * p.R.row(2);
        Eigen::Vector3d rB = p.R.row(1) - y * p.R.row(2);
        rowsA.push_back(rA);
        rowsB.push_back(rB);
        b.push_back(rA.dot(p.C));
        b.push_back(rB.dot(p.C));
    }
    Eigen::MatrixXd A(2 * (int)views.size(), 3);
    Eigen::VectorXd rhs(2 * (int)views.size());
    for (size_t i = 0; i < views.size(); ++i) {
        A.row(2 * (int)i) = rowsA[i];
        A.row(2 * (int)i + 1) = rowsB[i];
        rhs(2 * (int)i) = b[2 * i];
        rhs(2 * (int)i + 1) = b[2 * i + 1];
    }
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(A, Eigen::ComputeThinU | Eigen::ComputeThinV);
    Eigen::Vector3d X = svd.solve(rhs);
    if (!X.allFinite()) return std::nullopt;
    // 前方判定（相机沿 −Z：q2<0）；规模过滤由调用方按模型尺度自适应执行
    for (auto& [imgIdx, uv] : views) {
        (void)uv;
        Eigen::Vector3d q = poses[imgIdx].R * (X - poses[imgIdx].C);
        if (q[2] >= 0.0) return std::nullopt;
    }
    return X;
}

std::vector<std::pair<Eigen::Vector3d, TrackViews>> triangulateTracks(
    std::vector<TrackViews> tracks, const std::vector<SimplePose>& poses,
    const TrackCam& cam, double maxReprojPx) {
    // 认证 v4 语义（optimize_v4.triangulate_tracks 对齐）：
    //   - 全视角三角化（不预抽样）
    //   - 坏视角剪枝至多 2 轮（剔最差，由 max<maxReprojPx 引导提前停）
    //   - 死刑门仅：无解 / |X|>1e5 / 后方 / 剪后 ≤3 视角
    //   - 重投影残差不作死刑（认证 92.5% 存活；曾用中位门 6px 杀 69%——种子
    //     数 598 vs 认证 1885 的直接根因）
    //   - 输出视角封顶 12（v4 BBA 控规模语义，均匀抽样）
    std::vector<std::pair<Eigen::Vector3d, TrackViews>> out;
    int nNoSol = 0, nBadRp = 0;
    int nDbg = 0;
    for (auto& t0 : tracks) {
        TrackViews cur = t0;
        Eigen::Vector3d X;
        // v4 语义：残差不杀——3 轮剪枝（剔最差×2）后仍超差也保留（X 非 None
        // 即存活）；死刑仅无解/|X|>1e5/后方/≤3 视角
        bool ok = true;
        std::string deathWhy;
        for (int attempt = 0; attempt < 3; ++attempt) {
            auto Xopt = triangulateTrack(cur, poses, cam);
            if (!Xopt) { ok = false; deathWhy = "nosol/behind"; break; }
            if (Xopt->norm() > 1e5) { ok = false; deathWhy = "norm"; break; }
            X = *Xopt;
            // 逐视角重投影（任一后方 → 死：认证 bad→X=None 同义）
            std::vector<std::pair<int, double>> errs;   // (imgIdx, err)
            bool behind = false;
            int behindImg = -1;
            for (auto& [imgIdx, uv] : cur) {
                auto pr = projectPoint(X, poses[imgIdx], cam);
                if (!pr) { behind = true; behindImg = imgIdx; break; }
                errs.push_back({imgIdx, std::hypot(uv.first - pr->first,
                                                    uv.second - pr->second)});
            }
            if (behind) { ok = false; deathWhy = "behind2:" + std::to_string(behindImg); break; }
            if (errs.empty()) { ok = false; deathWhy = "empty"; break; }
            double maxE = 0.0;
            for (auto& [_, e] : errs) maxE = std::max(maxE, e);
            if (maxE < maxReprojPx) { ok = true; break; }
            if ((int)cur.size() <= 3) { ok = false; deathWhy = "views<=3"; break; }
            // 剔最差视角（认证 argmax 剪枝）
            int worstImg = -1;
            double worstE = -1.0;
            for (auto& [im, e] : errs)
                if (e > worstE) { worstE = e; worstImg = im; }
            cur.erase(worstImg);
        }
        if (ok) {
            // 输出视角封顶 12（按图下标均匀抽样——认证 v4 控规模同款）
            TrackViews t;
            if ((int)cur.size() > 12) {
                std::vector<int> keys;
                for (auto& [img, _] : cur) keys.push_back(img);
                for (int k : {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}) {
                    int pos = (int)((double)k * ((double)cur.size() - 1.0) / 11.0 + 0.5);
                    t[keys[pos]] = cur[keys[pos]];
                }
            } else {
                t = cur;
            }
            out.emplace_back(X, t);
        } else {
            if (std::getenv("JMW_TRI_DEBUG") && nDbg < 5) {
                std::fprintf(stderr, "[tri-die2] nviews=%d why=%s\n",
                             (int)t0.size(), deathWhy.c_str());
                ++nDbg;
            }
            if (triangulateTrack(t0, poses, cam)) ++nBadRp;
            else ++nNoSol;
        }
    }
    if (std::getenv("JMW_PHOTOGRAM_DEBUG")) {
        // 轨迹规模分布 + 失败轨迹的重投影量级
        std::vector<int> sizes;
        for (auto& t : tracks) sizes.push_back((int)t.size());
        std::sort(sizes.begin(), sizes.end());
        std::fprintf(stderr,
                     "  [tri] 总 %d 无解 %d 重投影差 %d 存活 %d | 视角数 "
                     "min=%d med=%d p90=%d max=%d\n",
                     (int)tracks.size(), nNoSol, nBadRp, (int)out.size(),
                     sizes.empty() ? 0 : sizes.front(),
                     sizes.empty() ? 0 : sizes[sizes.size() / 2],
                     sizes.empty() ? 0 : sizes[(sizes.size() * 9) / 10],
                     sizes.empty() ? 0 : sizes.back());
    }
    return out;
}

std::vector<std::pair<int, TrackViews>> assignModelProjections(
    const std::vector<Eigen::Vector3d>& modelPts,
    const std::vector<SimplePose>& poses,
    const std::vector<std::vector<std::pair<double, double>>>& uncodedPerImage,
    const TrackCam& cam, double radiusPx, int minViews) {
    // 全局一对一（认证 assign 语义）：逐图收集全部候选（点×检测），按距离
    // 升序贪心——每个检测与每个点至多配一次
    std::vector<TrackViews> acc(modelPts.size());
    for (size_t img = 0; img < poses.size() && img < uncodedPerImage.size(); ++img) {
        struct Cand { double d; int pt, det; };
        std::vector<Cand> cands;
        for (size_t k = 0; k < modelPts.size(); ++k) {
            auto pr = projectPoint(modelPts[k], poses[img], cam);
            if (!pr) continue;
            if (pr->first < 0 || pr->first > cam.W || pr->second < 0 || pr->second > cam.H)
                continue;
            for (size_t j = 0; j < uncodedPerImage[img].size(); ++j) {
                double d = std::hypot(uncodedPerImage[img][j].first - pr->first,
                                      uncodedPerImage[img][j].second - pr->second);
                if (d < radiusPx) cands.push_back({d, (int)k, (int)j});
            }
        }
        std::sort(cands.begin(), cands.end(),
                  [](const Cand& x, const Cand& y) { return x.d < y.d; });
        std::set<int> usedPt, usedDet;
        for (auto& c : cands) {
            if (usedPt.count(c.pt) || usedDet.count(c.det)) continue;
            usedPt.insert(c.pt);
            usedDet.insert(c.det);
            acc[c.pt][(int)img] = uncodedPerImage[img][c.det];
        }
    }
    std::vector<std::pair<int, TrackViews>> out;
    for (size_t k = 0; k < acc.size(); ++k)
        if ((int)acc[k].size() >= minViews)
            out.emplace_back((int)k, std::move(acc[k]));
    return out;
}

} // namespace calib
