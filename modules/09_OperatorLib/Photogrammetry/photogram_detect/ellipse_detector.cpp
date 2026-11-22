// ellipse_detector.cpp —— 标志点椭圆+环形编码检测内核（数学与沙盒逐位一致）
//
// 移植口径见 ellipse_detector.h 文件头。本文件相对沙盒源的全部差异：
//   1) include 路径适配（沙盒 pg/ 前缀 → 同目录）；
//   2) 沙盒 pg/Num.h 的 median（numpy.median 等价）以同源实现并入下方匿名
//      命名空间——公式逐位一致，仅为摆脱沙盒内部头；
//   3) 注释 C1 清洗（去除来源/规格指引字样）。
#include "ellipse_detector.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>  // std::accumulate（沙盒经 pg/Num.h 间接引入，此处显式补上）
#include <stdexcept>

namespace pg {
namespace {
constexpr double kPi = 3.14159265358979323846;

// numpy.median：偶数个取中间两均值（线性插值）——沙盒 Num.h 同源实现
inline double median(std::vector<double> v) {
    if (v.empty()) return std::numeric_limits<double>::quiet_NaN();
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    if (n % 2 == 1) return v[n / 2];
    return 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// EllipseQuality 预设三字段
const std::map<int, std::array<double, 3>>& ellipseQualityPresets() {
    static const std::map<int, std::array<double, 3>> m = {
        {0, {0.4, 3.0, 0.0}}, {1, {0.25, 2.0, 25.0}}, {2, {0.3, 1.5, 20.0}},
        {3, {0.5, 2.25, 15.0}}, {4, {1.0, 4.0, 15.0}}};
    return m;
}

// 循环码查找表（懒初始化；规范形 = 右移轨道最小值，升序分配 ID）
struct BcTables {
    std::vector<int64_t> idt;
    std::vector<double> angt;
};
const BcTables& bcTables(int bctype) {
    static std::map<int, BcTables> cache;
    auto it = cache.find(bctype);
    if (it != cache.end()) return it->second;
    if (bcNSeg(bctype) == 0) throw std::runtime_error("unsupported barcode type");
    int S = bcNSeg(bctype);
    int64_t size = 1LL << S;
    int limit = bcIdLimit(bctype);
    int parity = (bctype == 2) ? BC_TYPE2_POPCOUNT : -1;
    std::vector<int64_t> canon(size, -1), rot(size, 0);
    for (int64_t v = 0; v < size; ++v) {
        if (parity >= 0) {
            int pc = 0;
            for (int b = 0; b < S; ++b) pc += (v >> b) & 1;
            if (pc != parity) continue;
        }
        int64_t m = v;
        int best_r = 0;
        int64_t cur = v;
        for (int i = 0; i < S; ++i) {  // 右移 v → (v>>1)|((v&1)<<(S−1))
            cur = (cur >> 1) | ((cur & 1) << (S - 1));
            if (cur < m) {
                m = cur;
                best_r = i + 1;
            }
        }
        canon[v] = m;
        rot[v] = best_r;
    }
    std::vector<int64_t> classes;
    for (int64_t cv : canon)
        if (cv >= 0) classes.push_back(cv);
    std::sort(classes.begin(), classes.end());
    classes.erase(std::unique(classes.begin(), classes.end()), classes.end());
    if (static_cast<int>(classes.size()) != bcNecklaces(bctype))
        throw std::runtime_error("barcode table class count mismatch");
    std::map<int64_t, int> rank;
    for (int i = 0; i < (int)classes.size(); ++i) rank[classes[i]] = i;
    BcTables t;
    t.idt.assign(size, -1);
    t.angt.assign(size, -1.0);
    for (int64_t v = 0; v < size; ++v) {
        if (canon[v] < 0) continue;
        int i = rank[canon[v]];
        if (limit < 0 || i < limit) t.idt[v] = i;
        if (bctype == 2) t.angt[v] = 2.0 * kPi * static_cast<double>(rot[v]) / S;
    }
    cache[bctype] = std::move(t);
    return cache[bctype];
}

double bilinearAt(const Eigen::MatrixXd& img, double x, double y) {
    int h = (int)img.rows(), w = (int)img.cols();
    if (x < 0.0 || x > w - 1 || y < 0.0 || y > h - 1) return std::numeric_limits<double>::quiet_NaN();
    int x0 = (int)std::floor(x), y0 = (int)std::floor(y);
    int x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, h - 1);
    double fx = x - x0, fy = y - y0;
    return img(y0, x0) * (1 - fx) * (1 - fy) + img(y0, x1) * fx * (1 - fy) +
           img(y1, x0) * (1 - fx) * fy + img(y1, x1) * fx * fy;
}

// 环形采样（像幅极角约定）
std::vector<double> sampleRing(const Eigen::MatrixXd& img, const EllipseResult& e, double factor,
                               int N) {
    std::vector<double> vals;
    vals.reserve(N);
    double ph = e.angle_deg * kPi / 180.0;
    double cph = std::cos(ph), sph = std::sin(ph);
    for (int i = 0; i < N; ++i) {
        double t = 2.0 * kPi * i / N - ph;
        double lx = factor * std::cos(t) * e.a;
        double ly = factor * std::sin(t) * e.b;
        double x = e.cx + cph * lx - sph * ly;
        double y = e.cy + sph * lx + cph * ly;
        vals.push_back(bilinearAt(img, x, y));
    }
    return vals;
}

bool anyNaN(const std::vector<double>& v) {
    for (double x : v)
        if (std::isnan(x)) return true;
    return false;
}

}  // namespace

int bcNSeg(int t) {
    if (t == 0) return 10;
    if (t == 1) return 12;
    if (t == 2) return 15;
    return 0;
}
double bcRingF(int t) {
    if (t == 0) return 1.0;
    if (t == 1) return 1.2;
    if (t == 2) return 1.1;
    return 0.0;
}
int bcIdLimit(int t) {
    if (t == 0) return 100;
    if (t == 1) return 300;
    return -1;  // type2 全部 429 类有效
}
int bcNecklaces(int t) { return t == 0 ? 108 : (t == 1 ? 352 : 429); }
double bcSwallowF(int t) {
    if (t == 0) return 11.0 / 3.0;
    if (t == 1) return 4.4;
    return 121.0 / 30.0;
}

EllipseParams EllipseParams::fromJson(const Json& j) {
    EllipseParams p;
    auto get_b = [&](const char* k, bool& v) { if (j.contains(k) && j[k].is_boolean()) v = j[k].get<bool>(); };
    auto get_i = [&](const char* k, int& v) { if (j.contains(k) && j[k].is_number_integer()) v = j[k].get<int>(); };
    auto get_d = [&](const char* k, double& v) { if (j.contains(k) && j[k].is_number()) v = j[k].get<double>(); };
    get_b("whiteOnBlack", p.whiteOnBlack);
    get_i("boxSizeMax", p.boxSizeMax);
    get_d("minQuality", p.minQuality);
    get_d("minQualityBarcode", p.minQualityBarcode);
    get_d("minRadius", p.minRadius);
    get_d("minRadiusBarcode", p.minRadiusBarcode);
    get_d("minContrast", p.minContrast);
    get_d("minContrastBarcode", p.minContrastBarcode);
    get_i("barcodeType", p.barcodeType);
    get_i("binarisationOffset", p.binarisationOffset);
    get_i("binarizationMode", p.binarizationMode);
    get_b("experimentalOptimizations", p.experimentalOptimizations);
    get_d("minContrastAbs", p.minContrastAbs);
    if (j.contains("barcodeRingFactors") && j["barcodeRingFactors"].is_array() &&
        j["barcodeRingFactors"].size() == 4) {
        std::array<double, 4> f{};
        for (int i = 0; i < 4; ++i) f[i] = j["barcodeRingFactors"][i].get<double>();
        p.barcodeRingFactors = f;
    }
    get_b("barcodeOuterCheck", p.barcodeOuterCheck);
    get_b("barcodeDarkSegmentIsOne", p.barcodeDarkSegmentIsOne);
    get_b("barcode_mode", p.barcode_mode);
    return p;
}

// ---------------------------------------------------------------------------
// 预处理 / 二值化
// ---------------------------------------------------------------------------

std::pair<Eigen::MatrixXd, double> prepareImage(const Eigen::MatrixXd& img, double max_gray,
                                                const EllipseParams& params) {
    Eigen::MatrixXd work = img;
    if (!params.whiteOnBlack) work = Eigen::MatrixXd::Constant(img.rows(), img.cols(), max_gray) - img;
    return {work, max_gray};
}

Eigen::MatrixXd localMean(const Eigen::MatrixXd& img, int kernel) {
    int h = (int)img.rows(), w = (int)img.cols();
    Eigen::MatrixXd ii = Eigen::MatrixXd::Zero(h + 1, w + 1);
    for (int y = 0; y < h; ++y) {
        double row_acc = 0.0;
        for (int x = 0; x < w; ++x) {
            row_acc += img(y, x);
            ii(y + 1, x + 1) = ii(y, x + 1) + row_acc;
        }
    }
    int r = kernel / 2;
    Eigen::MatrixXd out(h, w);
    for (int y = 0; y < h; ++y) {
        int y0 = std::max(0, y - r), y1 = std::min(h, y + r + 1);
        for (int x = 0; x < w; ++x) {
            int x0 = std::max(0, x - r), x1 = std::min(w, x + r + 1);
            double area = (y1 - y0) * (double)(x1 - x0);
            out(y, x) = (ii(y1, x1) - ii(y1, x0) - ii(y0, x1) + ii(y0, x0)) / area;
        }
    }
    return out;
}

BinImg erode3x3(const BinImg& b) {
    int h = (int)b.rows(), w = (int)b.cols();
    BinImg out(h, w);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            uint8_t v = 1;
            for (int dy = -1; dy <= 1 && v; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    int ny = y + dy, nx = x + dx;
                    // 图像外按前景处理（True）
                    if (ny < 0 || ny >= h || nx < 0 || nx >= w) continue;
                    if (!b(ny, nx)) {
                        v = 0;
                        break;
                    }
                }
            }
            out(y, x) = v;
        }
    }
    return out;
}

BinImg binarize(const Eigen::MatrixXd& img, const EllipseParams& params, int kernel) {
    Eigen::MatrixXd mean = localMean(img, kernel);
    int h = (int)img.rows(), w = (int)img.cols();
    BinImg b(h, w);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) b(y, x) = img(y, x) > (mean(y, x) + params.binarisationOffset) ? 1 : 0;
    for (int i = 0; i < ERODE_ITERATIONS; ++i) b = erode3x3(b);
    return b;
}

// ---------------------------------------------------------------------------
// 种子扫描
// ---------------------------------------------------------------------------

std::vector<Seed> scanSeeds(const BinImg& binimg, const EllipseParams& params, int flood_window) {
    BinImg b = binimg;
    int h = (int)b.rows(), w = (int)b.cols();
    int gate = params.minRadius >= SEED_GATE_MINRADIUS ? SEED_GATE_LARGE : 1;
    std::vector<Seed> seeds;
    for (int y0 = 0; y0 < h; ++y0) {
        for (int x0 = 0; x0 < w; ++x0) {
            if (!b(y0, x0)) continue;  // 光栅序：已被先前洪泛吃掉
            // ① 6×6 网格质心（窗口参数 5 → [x..x+5]×[y..y+5]）
            double sx = 0.0, sy = 0.0;
            {
                long long cnt = 0, sumx = 0, sumy = 0;
                int ye = std::min(y0 + SEED_CENTROID_WIN, h), xe = std::min(x0 + SEED_CENTROID_WIN, w);
                for (int y = y0; y < ye; ++y)
                    for (int x = x0; x < xe; ++x)
                        if (b(y, x)) {
                            cnt++;
                            sumx += x;
                            sumy += y;
                        }
                if (cnt > 0) {
                    sx = (double)sumx / cnt;  // 子窗内绝对坐标均值 = x0 + mean(相对 x)
                    sy = (double)sumy / cnt;
                }
            }
            // ② 8 连通洪泛（边遍历边清零；只统计面积与 bbox）
            long long area = 0;
            int minx = x0, maxx = x0, miny = y0, maxy = y0;
            std::vector<std::pair<int, int>> stack;
            stack.emplace_back(y0, x0);
            b(y0, x0) = 0;
            while (!stack.empty()) {
                auto [cy, cx] = stack.back();
                stack.pop_back();
                area += 1;
                minx = std::min(minx, cx);
                maxx = std::max(maxx, cx);
                miny = std::min(miny, cy);
                maxy = std::max(maxy, cy);
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (dx == 0 && dy == 0) continue;
                        int ny = cy + dy, nx = cx + dx;
                        if (ny < 0 || ny >= h || nx < 0 || nx >= w || !b(ny, nx)) continue;
                        if (flood_window >= 0 &&
                            (std::abs(nx - x0) > flood_window || std::abs(ny - y0) > flood_window))
                            continue;  // 阶段B：超出 ±8px 窗口不洪泛
                        b(ny, nx) = 0;
                        stack.emplace_back(ny, nx);
                    }
                }
            }
            int r_est = std::min(std::max(maxx - minx + 1, maxy - miny + 1),
                                 (int)std::floor(std::sqrt(R_EST_AREA_K * (area + R_EST_AREA_ADD))));
            if (r_est >= gate) seeds.emplace_back(sx, sy, r_est);
        }
    }
    return seeds;
}

void punchExclusionHoles(BinImg& binimg, const std::vector<EllipseResult>& ellipses) {
    int h = (int)binimg.rows(), w = (int)binimg.cols();
    for (const auto& e : ellipses) {
        double b = e.a * (e.coded ? 6.0 : 1.0);
        int x0 = std::max(0, (int)std::floor(e.cx - b - 1.0));
        int x1 = std::min(w - 1, (int)std::ceil(e.cx + b + 1.0));
        int y0 = std::max(0, (int)std::floor(e.cy - b - 1.0));
        int y1 = std::min(h - 1, (int)std::ceil(e.cy + b + 1.0));
        if (x1 < x0 || y1 < y0) continue;
        for (int y = y0; y <= y1; ++y)
            for (int x = x0; x <= x1; ++x) binimg(y, x) = 0;
    }
}

// ---------------------------------------------------------------------------
// 射线 / 剖面 / 亚像素
// ---------------------------------------------------------------------------

std::optional<int> estimateThreshold(const Eigen::MatrixXd& img, std::pair<double, double> seed,
                                     int box_size, int mode) {
    int h = (int)img.rows(), w = (int)img.cols();
    int sx = std::min(std::max((int)std::floor(seed.first + 0.5), 0), w - 1);
    int sy = std::min(std::max((int)std::floor(seed.second + 0.5), 0), h - 1);
    static const int dirs[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
    std::vector<double> tks;
    for (auto& d : dirs) {
        std::vector<double> vals;
        for (int i = 1; i <= box_size; ++i) {
            int x = sx + d[0] * i, y = sy + d[1] * i;
            if (x < 0 || x >= w || y < 0 || y >= h) break;
            vals.push_back(img(y, x));
        }
        if (vals.empty()) continue;
        if (mode == 1) {  // 均值参考
            double s = 0.0;
            for (double v : vals) s += v;
            tks.push_back(std::floor(s / (double)vals.size()));
        } else {  // 默认：每方向中点 (max+min)//2
            double mx = vals[0], mn = vals[0];
            for (double v : vals) {
                mx = std::max(mx, v);
                mn = std::min(mn, v);
            }
            tks.push_back(std::floor((mx + mn) / 2.0));
        }
    }
    if (tks.empty()) return std::nullopt;
    double s = 0.0;
    for (double v : tks) s += v;
    return (int)std::floor((s + 1.0) / (double)tks.size());  // (Σ+1)//n
}

std::optional<std::pair<int, int>> getMonotonPart(const std::vector<double>& prof,
                                                  double min_contrast) {
    int n = (int)prof.size();
    if (n < 2) return std::nullopt;
    std::vector<double> ds(n - 1);
    double m = 0.0;
    for (int i = 0; i < n - 1; ++i) {
        ds[i] = std::abs(prof[i + 1] - prof[i]);
        m = std::max(m, ds[i]);
    }
    if (m < min_contrast) return std::nullopt;
    int isel = -1;
    for (int i = 0; i < n - 1; ++i)
        if (ds[i] >= MONO_TIE_FRAC * m) {
            isel = i;  // 最早的最强过渡
            break;
        }
    if (isel < 0) return std::nullopt;
    bool falling = prof[isel + 1] <= prof[isel];
    int b = isel;
    while (b > 0 && (falling ? prof[b - 1] >= prof[b] : prof[b - 1] <= prof[b])) b--;
    int e = isel + 2;
    while (e < n && (falling ? prof[e] <= prof[e - 1] : prof[e] >= prof[e - 1])) e++;
    double con = std::abs(prof[e - 1] - prof[b]);
    if (con < min_contrast) return std::nullopt;
    return std::make_pair(b, e - b);
}

std::optional<std::array<double, 4>> edgeFromProfile(const std::vector<double>& prof,
                                                     double min_contrast) {
    auto seg = getMonotonPart(prof, min_contrast);
    if (!seg) return std::nullopt;
    auto [b, n] = *seg;
    std::vector<double> s(prof.begin() + b, prof.begin() + b + n);
    double m1 = 0.0;
    for (double v : s) m1 += v;
    m1 /= s.size();
    double m2 = 0.0, m3 = 0.0;
    for (double v : s) {
        double dv = v - m1;
        m2 += dv * dv;
        m3 += dv * dv * dv;
    }
    m2 /= s.size();
    m3 /= s.size();
    double sigma = std::sqrt(std::max(m2, 0.0));
    if (sigma <= 1e-12) return std::nullopt;
    double gamma = m3 / (sigma * sigma * sigma);
    double chi = (1.0 - gamma / std::sqrt(gamma * gamma + 4.0)) / 2.0;  // χ 公式
    if (chi < CHI_EPS || chi > 1.0 - CHI_EPS) return std::nullopt;
    double pos_in_seg = chi * n - 0.5;
    double dark = m1 - sigma * std::sqrt((1.0 - chi) / chi);
    double bright = m1 + sigma * std::sqrt(chi / (1.0 - chi));
    double pmin = *std::min_element(prof.begin(), prof.end());
    double pmax = *std::max_element(prof.begin(), prof.end());
    double rng = pmax - pmin;
    double width = 0.0;
    if (rng > 0) {
        double lo = pmin + WIDTH_TRIM_FRAC * rng;
        double hi = pmax - WIDTH_TRIM_FRAC * rng;
        int imin = -1, imax = -1;
        for (int i = 0; i < (int)prof.size(); ++i)
            if (prof[i] >= lo && prof[i] <= hi) {
                if (imin < 0) imin = i;
                imax = i;
            }
        if (imin >= 0) width = imax - imin;
    }
    return std::array<double, 4>{b + pos_in_seg, bright, dark, width};
}

std::optional<std::array<double, 5>> castRay(const Eigen::MatrixXd& img,
                                             std::pair<double, double> c, double theta, double T,
                                             int max_steps) {
    int h = (int)img.rows(), w = (int)img.cols();
    double dx = std::cos(theta), dy = std::sin(theta);
    double cx = c.first, cy = c.second;
    bool hit = false;
    int i_used = 0;
    for (int i = 1; i <= max_steps; ++i) {
        int px = (int)std::floor(cx + i * dx + 0.5);
        int py = (int)std::floor(cy + i * dy + 0.5);
        if (px < 0 || px >= w || py < 0 || py >= h) return std::nullopt;
        if (img(py, px) <= T) {  // 离开亮区的穿阈点
            hit = true;
            i_used = i;
            break;
        }
    }
    if (!hit) return std::nullopt;
    double cross_x = cx + (i_used - 0.5) * dx;
    double cross_y = cy + (i_used - 0.5) * dy;
    if (cross_x - RAY_PROFILE_HALF < RAY_BOUND_LO ||
        cross_x + RAY_PROFILE_HALF > w - RAY_BOUND_HI_MARGIN ||
        cross_y - RAY_PROFILE_HALF < RAY_BOUND_LO ||
        cross_y + RAY_PROFILE_HALF > h - RAY_BOUND_HI_MARGIN)
        return std::nullopt;
    std::vector<double> prof(RAY_PROFILE_N);
    for (int j = -RAY_PROFILE_HALF; j <= RAY_PROFILE_HALF; ++j) {
        int qx = (int)std::floor(cross_x + j * dx + 0.5);
        int qy = (int)std::floor(cross_y + j * dy + 0.5);
        prof[j + RAY_PROFILE_HALF] = img(qy, qx);
    }
    auto r = edgeFromProfile(prof, MONO_MIN_CONTRAST);
    if (!r) return std::nullopt;
    auto [pos, bright, dark, width] = *r;
    double t = pos - RAY_PROFILE_HALF;
    return std::array<double, 5>{cross_x + t * dx, cross_y + t * dy, bright, dark, width};
}

// ---------------------------------------------------------------------------
// Fitzgibbon 直接最小二乘
// ---------------------------------------------------------------------------

std::optional<std::array<double, 5>> conicToEllipse(const Eigen::Matrix<double, 6, 1>& a6) {
    double A = a6[0], B = a6[1], C = a6[2], D = a6[3], E = a6[4], F = a6[5];
    double h = 0.5 * (A - C);
    double disc = h * h + 0.25 * B * B;
    if (disc < 0.0) return std::nullopt;
    double sq = std::sqrt(disc);
    double lam1 = 0.5 * (A + C) + sq;
    double lam2 = 0.5 * (A + C) - sq;
    if (lam1 * lam2 <= 0.0) return std::nullopt;  // 双曲线/抛物线
    if (std::abs(lam1) < LAM_EPS || std::abs(lam2) < LAM_EPS) return std::nullopt;
    double scale = std::max(1.0, std::abs(A) + std::abs(C));
    double ux = 0.5 * B, uy = lam1 - A;  // λ1 特征向量
    double nrm = std::hypot(ux, uy);
    if (nrm < 1e-12 * scale) {
        ux = lam1 - C;
        uy = 0.5 * B;
        nrm = std::hypot(ux, uy);
        if (nrm < 1e-12 * scale) {
            ux = 0.0;
            uy = 1.0;  // 完美圆：任意正交基
            nrm = 1.0;
        }
    }
    ux /= nrm;
    uy /= nrm;
    if (uy < 0.0) {
        ux = -ux;
        uy = -uy;
    }
    double px = -uy, py = ux;  // u_perp
    double t1 = ux * D + uy * E;
    double t2 = px * D + py * E;
    double nu = t1 * t1 / (4.0 * lam1) + t2 * t2 / (4.0 * lam2) - F;
    if (std::abs(nu) < NU_EPS) return std::nullopt;
    double r1sq = nu / lam1;
    double r2sq = nu / lam2;
    if (r1sq <= 0.0 || r2sq <= 0.0) return std::nullopt;
    double c1 = t1 / (2.0 * lam1);
    double c2 = t2 / (2.0 * lam2);
    double cx = -(c1 * ux + c2 * px);
    double cy = -(c1 * uy + c2 * py);
    double rA, rB, phi;
    if (r1sq < r2sq) {  // rA 取大者
        rA = std::sqrt(r2sq);
        rB = std::sqrt(r1sq);
        phi = std::atan2(py, px);
    } else {
        rA = std::sqrt(r1sq);
        rB = std::sqrt(r2sq);
        phi = std::atan2(uy, ux);
    }
    if (phi < 0.0) phi += kPi;
    if (phi >= kPi) phi -= kPi;
    return std::array<double, 5>{cx, cy, rA, rB, phi};
}

std::optional<EllipseFit> ellipseAdjust(const Eigen::MatrixXd& pts) {
    int N = (int)pts.rows();
    if (N < ADJUST_MIN_POINTS) return std::nullopt;
    Eigen::RowVector2d c = pts.colwise().mean();
    bool have = false;
    Eigen::MatrixXd D;
    Eigen::LLT<Eigen::MatrixXd> llt;
    for (int jitter = 0; jitter < 2 && !have; ++jitter) {  // 退化重试（一次）
        Eigen::MatrixXd P = pts.rowwise() - c;
        if (jitter) {
            for (int i = 0; i < N; ++i) {
                double nrm = P.row(i).norm();
                if (nrm > 1e-50) {
                    double sg = (i % 2 == 0) ? 1.0 : -1.0;
                    P.row(i) += sg * (P.row(i) / nrm) * ADJUST_JITTER;
                }
            }
        }
        D = Eigen::MatrixXd(N, 6);
        for (int i = 0; i < N; ++i) {
            double x = P(i, 0), y = P(i, 1);
            D(i, 0) = x * x;
            D(i, 1) = x * y;
            D(i, 2) = y * y;
            D(i, 3) = x;
            D(i, 4) = y;
            D(i, 5) = 1.0;
        }
        Eigen::MatrixXd S = D.transpose() * D;
        llt.compute(S);
        bool ok = (llt.info() == Eigen::Success);
        if (ok) {  // 对角平方比近奇异 → 视同奇异
            Eigen::MatrixXd Lm = llt.matrixL();
            double dmin = std::numeric_limits<double>::max(), dmax = 0.0;
            for (int i = 0; i < 6; ++i) {
                dmin = std::min(dmin, Lm(i, i));
                dmax = std::max(dmax, Lm(i, i));
            }
            if (dmin * dmin < ADJUST_COND_EPS * dmax * dmax) ok = false;
        }
        have = ok;
    }
    if (!have) return std::nullopt;
    const Eigen::MatrixXd L = llt.matrixL();
    Eigen::Matrix<double, 6, 6> Cm = Eigen::Matrix<double, 6, 6>::Zero();  // 4AC−B²=1
    Cm(0, 2) = 2.0;
    Cm(2, 0) = 2.0;
    Cm(1, 1) = -1.0;
    Eigen::Matrix<double, 6, 6> I6 = Eigen::Matrix<double, 6, 6>::Identity();
    Eigen::Matrix<double, 6, 6> Li =
        L.template triangularView<Eigen::Lower>().solve(I6);
    Eigen::Matrix<double, 6, 6> Bm = Li * Cm * Li.transpose();
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> es(Bm);
    if (es.info() != Eigen::Success) return std::nullopt;
    Eigen::VectorXd mu = es.eigenvalues();       // 升序
    int k = 0;
    for (int i = 1; i < 6; ++i)
        if (mu[i] > mu[k]) k = i;  // argmax
    if (mu[k] <= MU_MIN) return std::nullopt;
    Eigen::Matrix<double, 6, 1> a =
        L.transpose().template triangularView<Eigen::Upper>().solve(es.eigenvectors().col(k));
    a /= a.norm();
    auto ce = conicToEllipse(a);
    if (!ce) return std::nullopt;
    auto [cx0, cy0, rA, rB, phi] = *ce;
    if (std::abs(a[5]) > CONIC_F_EPS) {  // 量纲归一
        double cph = std::cos(-phi), sph = std::sin(-phi);
        double xpc = cph * cx0 + sph * cy0;
        double ypc = -sph * cx0 + cph * cy0;
        double factor = (xpc * xpc / (rA * rA) + ypc * ypc / (rB * rB) - 1.0) / a[5];
        a *= factor;
    }
    Eigen::VectorXd r = D * a;  // 质量
    double quality = std::sqrt(r.squaredNorm() / N) * (rA + rB) / 2.0;
    EllipseFit fit;
    fit.cx = c[0] + cx0;
    fit.cy = c[1] + cy0;
    fit.rA = rA;
    fit.rB = rB;
    fit.phi = phi;
    fit.quality = quality;
    fit.conic = a;
    return fit;
}

std::optional<EllipseFit> adjustStable(const Eigen::MatrixXd& pts) {
    if (pts.rows() < ADJUST_MIN_POINTS) return std::nullopt;
    double m = pts.cwiseAbs().maxCoeff();
    if (m <= 0.0) return std::nullopt;
    Eigen::MatrixXd P = pts / m;
    auto fit = ellipseAdjust(P);
    if (!fit) {
        Eigen::RowVector2d c = P.colwise().mean();
        Eigen::MatrixXd Q = P.rowwise() - c;
        Eigen::MatrixXd Q2 = Q;
        for (int i = 0; i < (int)Q.rows(); ++i) {
            double nrm = Q.row(i).norm();
            if (nrm > 1e-50) {
                double sg = (i % 2 == 0) ? 1.0 : -1.0;
                Q2.row(i) = Q.row(i) + sg * (Q.row(i) / nrm) * 1e-6;
            }
        }
        fit = ellipseAdjust(Q2);
        if (!fit) return std::nullopt;
        fit->cx += c[0];  // 重试点集已质心化 → 加回归一化质心
        fit->cy += c[1];
    }
    EllipseFit out;
    out.cx = fit->cx * m;
    out.cy = fit->cy * m;
    out.rA = fit->rA * m;
    out.rB = fit->rB * m;
    out.phi = fit->phi;
    out.quality = fit->quality;  // 不反缩放（原版行为）
    out.conic = fit->conic;
    return out;
}

// ---------------------------------------------------------------------------
// 亮心径向拟合
// ---------------------------------------------------------------------------

std::optional<EllipseResult> fitBright(const Eigen::MatrixXd& img, std::pair<double, double> seed,
                                       int box_size, const EllipseParams& params, double max_gray) {
    int h = (int)img.rows(), w = (int)img.cols();
    auto T = estimateThreshold(img, seed, box_size, params.binarizationMode);
    if (!T) return std::nullopt;
    std::vector<std::pair<double, double>> pts;
    double contrast_acc = 0.0, width_acc = 0.0;
    for (int k = 0; k < RAY_COUNT_ROUND1; ++k) {
        auto r = castRay(img, seed, 2.0 * kPi * k / RAY_COUNT_ROUND1, *T, RAY_MAX_STEPS);
        if (r) {
            pts.emplace_back((*r)[0], (*r)[1]);
            contrast_acc += (*r)[2] - (*r)[3];
            width_acc += (*r)[4];
        }
    }
    if ((int)pts.size() < RAY_MIN_FRAC_ROUND1) return std::nullopt;  // ≥20（60%）
    double mean_contrast = contrast_acc / pts.size();
    Eigen::MatrixXd P(pts.size(), 2);
    for (size_t i = 0; i < pts.size(); ++i) {
        P(i, 0) = pts[i].first;
        P(i, 1) = pts[i].second;
    }
    auto fit = ellipseAdjust(P);
    if (!fit) return std::nullopt;
    if (!(0.0 <= fit->cx && fit->cx < w && 0.0 <= fit->cy && fit->cy < h && fit->rA >= 0.0 &&
          fit->rB >= 0.0 && fit->rA <= box_size))
        return std::nullopt;
    // ④ 第二轮：n_rays = ⌊√rA·15⌋（阈值同 T）
    int n_rays = (int)std::floor(std::sqrt(fit->rA) * ROUND2_RAY_K);
    if (n_rays < 6) n_rays = 6;
    std::vector<std::pair<double, double>> pts2;
    for (int k = 0; k < n_rays; ++k) {
        auto r = castRay(img, {fit->cx, fit->cy}, 2.0 * kPi * k / n_rays, *T, RAY_MAX_STEPS);
        if (r) pts2.emplace_back((*r)[0], (*r)[1]);
    }
    if ((double)pts2.size() < ROUND2_MIN_FRAC * n_rays) return std::nullopt;
    Eigen::MatrixXd P2(pts2.size(), 2);
    for (size_t i = 0; i < pts2.size(); ++i) {
        P2(i, 0) = pts2[i].first;
        P2(i, 1) = pts2[i].second;
    }
    auto fit2 = ellipseAdjust(P2);
    if (!fit2) return std::nullopt;
    if (fit2->rA > box_size) return std::nullopt;
    double mgn = fit2->rA + FIT_MARGIN_PX;
    if (!(fit2->cx - mgn >= 0.0 && fit2->cx + mgn < w && fit2->cy - mgn >= 0.0 &&
          fit2->cy + mgn < h))
        return std::nullopt;
    EllipseResult res;
    res.cx = fit2->cx;
    res.cy = fit2->cy;
    res.a = fit2->rA;
    res.b = fit2->rB;
    res.angle_deg = fit2->phi * 180.0 / kPi;
    res.quality = fit2->quality;
    res.contrast = mean_contrast / max_gray;
    res.mean_contrast_gray = mean_contrast;
    res.blur_size = width_acc / pts.size();
    return res;
}

// ---------------------------------------------------------------------------
// 暗边/环形拟合（阶段B）
// ---------------------------------------------------------------------------

std::optional<std::array<double, 5>> castRayDark(const Eigen::MatrixXd& img,
                                                 std::pair<double, double> c, double theta,
                                                 int box_size) {
    int h = (int)img.rows(), w = (int)img.cols();
    double dx = std::cos(theta), dy = std::sin(theta);
    double cx = c.first, cy = c.second;
    int steps = std::min(box_size, DARK_RAY_MAX_STEPS);
    if (steps < 2) return std::nullopt;
    int px = (int)std::floor(cx + dx + 0.5);
    int py = (int)std::floor(cy + dy + 0.5);
    if (px < 0 || px >= w || py < 0 || py >= h) return std::nullopt;
    double v_prev = img(py, px);
    double best_g = -1e300;
    int best_i = -1;
    for (int i = 2; i <= steps + 1; ++i) {
        px = (int)std::floor(cx + i * dx + 0.5);
        py = (int)std::floor(cy + i * dy + 0.5);
        if (px < 0 || px >= w || py < 0 || py >= h) return std::nullopt;
        double v = img(py, px);
        double g = v - v_prev;
        if (g > best_g) {
            best_g = g;
            best_i = i - 1;  // 梯度位于样本 (i−1, i) 之间
        }
        v_prev = v;
    }
    if (best_g < DARK_MIN_GRADIENT) return std::nullopt;
    double cross_x = cx + (best_i + 0.5) * dx;
    double cross_y = cy + (best_i + 0.5) * dy;
    if (cross_x - RAY_PROFILE_HALF < RAY_BOUND_LO ||
        cross_x + RAY_PROFILE_HALF > w - RAY_BOUND_HI_MARGIN ||
        cross_y - RAY_PROFILE_HALF < RAY_BOUND_LO ||
        cross_y + RAY_PROFILE_HALF > h - RAY_BOUND_HI_MARGIN)
        return std::nullopt;
    std::vector<double> prof(RAY_PROFILE_N);
    for (int j = -RAY_PROFILE_HALF; j <= RAY_PROFILE_HALF; ++j) {
        int qx = (int)std::floor(cross_x + j * dx + 0.5);
        int qy = (int)std::floor(cross_y + j * dy + 0.5);
        prof[j + RAY_PROFILE_HALF] = img(qy, qx);
    }
    // 配对规则：反转剖面成下降沿再走同一剖面链
    std::vector<double> prof_rev(prof.rbegin(), prof.rend());
    auto r = edgeFromProfile(prof_rev, MONO_MIN_CONTRAST);
    if (!r) return std::nullopt;
    auto [pos_rev, bright, dark, width] = *r;
    double pos = (RAY_PROFILE_N - 1) - pos_rev;
    double t = pos - RAY_PROFILE_HALF;
    return std::array<double, 5>{cross_x + t * dx, cross_y + t * dy, bright, dark, width};
}

namespace {
EllipseFit darkInlierRefit(const Eigen::MatrixXd& pts, const EllipseFit& fit) {
    // 一致性筛点：|a·vᵢ| ≤ 2×RMS；6 < 内点 < N → 内点重拟合择优
    int N = (int)pts.rows();
    Eigen::VectorXd r(N);
    for (int i = 0; i < N; ++i) {
        double x = pts(i, 0), y = pts(i, 1);
        Eigen::Matrix<double, 6, 1> row;
        row << x * x, x * y, y * y, x, y, 1.0;
        r[i] = fit.conic.dot(row);
    }
    double rms = std::sqrt(r.squaredNorm() / N);
    if (rms <= 0.0) return fit;
    std::vector<int> inl;
    for (int i = 0; i < N; ++i)
        if (std::abs(r[i]) <= 2.0 * rms) inl.push_back(i);
    if ((int)inl.size() > 6 && (int)inl.size() < N) {
        Eigen::MatrixXd sub(inl.size(), 2);
        for (size_t i = 0; i < inl.size(); ++i) {
            sub(i, 0) = pts(inl[i], 0);
            sub(i, 1) = pts(inl[i], 1);
        }
        auto refit = ellipseAdjust(sub);
        if (refit && refit->quality < fit.quality) return *refit;
    }
    return fit;
}
}  // namespace

std::optional<EllipseResult> fitDark(const Eigen::MatrixXd& img, std::pair<double, double> seed,
                                     int box_size, const EllipseParams& params, double max_gray) {
    (void)params;
    int h = (int)img.rows(), w = (int)img.cols();
    double cx = seed.first, cy = seed.second;
    std::vector<std::pair<double, double>> pts;
    double contrast_acc = 0.0, width_acc = 0.0;
    bool converged = false;
    for (int round = 0; round < DARK_MAX_ROUNDS; ++round) {
        pts.clear();
        contrast_acc = 0.0;
        width_acc = 0.0;
        for (int k = 0; k < RAY_COUNT_ROUND1; ++k) {
            auto r = castRayDark(img, {cx, cy}, 2.0 * kPi * k / RAY_COUNT_ROUND1, box_size);
            if (r) {
                pts.emplace_back((*r)[0], (*r)[1]);
                contrast_acc += (*r)[2] - (*r)[3];
                width_acc += (*r)[4];
            }
        }
        if ((int)pts.size() <= DARK_MIN_EDGE_POINTS) return std::nullopt;  // >5 才继续
        std::vector<double> xs, ys;
        for (auto& p : pts) {
            xs.push_back(p.first);
            ys.push_back(p.second);
        }
        double nx = median(xs);  // 分量中位数重定心
        double ny = median(ys);
        double moved2 = (nx - cx) * (nx - cx) + (ny - cy) * (ny - cy);
        cx = nx;
        cy = ny;
        if (moved2 > DARK_RECENTER_TOL2) continue;  // >0.5px → 整轮重来
        converged = true;
        break;
    }
    if (!converged) return std::nullopt;  // 8 轮未收敛
    if (!(0.0 <= cx && cx <= w - 1 && 0.0 <= cy && cy <= h - 1)) return std::nullopt;
    Eigen::MatrixXd P(pts.size(), 2);
    for (size_t i = 0; i < pts.size(); ++i) {
        P(i, 0) = pts[i].first;
        P(i, 1) = pts[i].second;
    }
    auto fit0 = ellipseAdjust(P);
    if (!fit0) return std::nullopt;
    EllipseFit fit = darkInlierRefit(P, *fit0);
    double mean_contrast = contrast_acc / pts.size();
    EllipseResult res;
    res.cx = fit.cx;
    res.cy = fit.cy;
    res.a = fit.rA;
    res.b = fit.rB;
    res.angle_deg = fit.phi * 180.0 / kPi;
    res.quality = fit.quality;
    res.contrast = mean_contrast / max_gray;
    res.mean_contrast_gray = mean_contrast;
    res.blur_size = width_acc / pts.size();
    res.robust = true;
    return res;
}

// ---------------------------------------------------------------------------
// 条码解码
// ---------------------------------------------------------------------------

std::pair<int, double> barcodeToNumber(int mask, int bctype) {
    const BcTables& t = bcTables(bctype);
    if (mask < 0 || mask >= (int)t.idt.size()) return {-1, -1.0};
    return {(int)t.idt[mask], t.angt[mask]};
}

std::optional<std::array<int, 3>> findBarcode(const std::vector<double>& samples, double ref,
                                              int sps, int S, bool dark_is_one) {
    (void)S;
    int N = (int)samples.size();
    if (N == 0) return std::nullopt;
    bool have_best = false;
    int best_err = 0, best_mask = 0, best_max_min = 0, best_shift = 0;
    for (int shift = 0; shift < sps; ++shift) {
        int err = 0, mask = 0, max_min = 0;
        int idx = shift;
        while (idx < N) {
            int hi = 0;
            for (int j = 0; j < sps; ++j)
                if (samples[(idx + j) % N] >= ref) hi++;
            int lo = sps - hi;
            int bit, minority;
            if (hi < lo) {  // 暗段
                bit = dark_is_one ? 1 : 0;
                minority = hi;
            } else {  // 亮段（平局 3:3 归亮）
                bit = dark_is_one ? 0 : 1;
                minority = lo;
            }
            mask = (mask << 1) | bit;  // 段0→MSB
            err += minority;
            max_min = std::max(max_min, minority);
            idx += sps;
        }
        if (!have_best || err < best_err) {
            best_err = err;
            best_mask = mask;
            best_max_min = max_min;
            best_shift = shift;
            have_best = true;
        }
    }
    if (!have_best || best_max_min > sps / 3.0) return std::nullopt;  // 歧义段拒绝
    return std::array<int, 3>{best_mask, best_shift, best_max_min};
}

void tryBarcode(const Eigen::MatrixXd& img, EllipseResult& e, const EllipseParams& params) {
    int S = bcNSeg(params.barcodeType);
    int N = SAMPLES_PER_SEG * S;
    double f = bcRingF(params.barcodeType);
    std::array<double, 4> kf = params.barcodeRingFactors
                                   ? *params.barcodeRingFactors
                                   : std::array<double, 4>{BC_CODE_RING_K * f, BC_REF1_RING_K * f,
                                                           BC_REF2_RING_K * f,
                                                           BC_OUTER_RING_K * f};
    auto [k_code, k_ref1, k_ref2, k_out] = kf;
    auto code = sampleRing(img, e, k_code, N);
    if (anyNaN(code)) return;  // 内侧环越界 → 失败
    auto ref1 = sampleRing(img, e, k_ref1, N);
    if (anyNaN(ref1)) return;
    auto ref2 = sampleRing(img, e, k_ref2, N);
    if (anyNaN(ref2)) return;
    double ref = 0.5 * (std::accumulate(ref1.begin(), ref1.end(), 0.0) / ref1.size() +
                        std::accumulate(ref2.begin(), ref2.end(), 0.0) / ref2.size());
    if (params.barcodeOuterCheck) {
        int bad = 0;
        for (double v : sampleRing(img, e, k_out, N)) {
            if (!std::isnan(v) && v > ref) {
                bad++;
                if (bad > BC_OUTER_TOL) return;
            }
        }
    }
    auto res = findBarcode(code, ref, SAMPLES_PER_SEG, S, params.barcodeDarkSegmentIsOne);
    if (!res) return;
    auto [mask, shift, maj] = *res;
    (void)maj;
    auto [idn, ang] = barcodeToNumber(mask, params.barcodeType);
    e.code = mask;
    e.code_id = idn;
    e.coded = true;
    if (params.barcodeType == 2 && idn >= 0 && ang >= 0.0)
        e.bc_angle_deg = (2.0 * kPi * shift / N + ang) * 180.0 / kPi;
    else
        e.bc_angle_deg = -1.0;
}

// ---------------------------------------------------------------------------
// 过曝判定
// ---------------------------------------------------------------------------

bool isPixelInsideInnerEllipse(const EllipseResult& e, double px, double py) {
    double c = std::sqrt(std::max(e.a * e.a - e.b * e.b, 0.0));
    double ph = e.angle_deg * kPi / 180.0;
    double fx = std::cos(ph) * c, fy = std::sin(ph) * c;
    double d1 = std::hypot(px - (e.cx + fx), py - (e.cy + fy));
    double d2 = std::hypot(px - (e.cx - fx), py - (e.cy - fy));
    return d1 + d2 < 2.0 * e.a;
}

bool isEllipseOverexposed(const Eigen::MatrixXd& img, const EllipseResult& e, double max_gray,
                          std::optional<double> saturation) {
    int h = (int)img.rows(), w = (int)img.cols();
    double sat;
    if (saturation) {
        sat = *saturation;
    } else {
        sat = max_gray;
    }
    int x0 = (int)std::floor(e.cx - e.a + 0.5);
    int x1 = (int)std::floor(e.cx + e.a + 0.5);
    int y0 = (int)std::floor(e.cy - e.a + 0.5);
    int y1 = (int)std::floor(e.cy + e.a + 0.5);
    long long n_in = 0, n_above = 0;
    double ph = e.angle_deg * kPi / 180.0;
    double c = std::sqrt(std::max(e.a * e.a - e.b * e.b, 0.0));
    double fx = std::cos(ph) * c, fy = std::sin(ph) * c;
    for (int y = std::max(y0, 0); y <= std::min(y1, h - 1); ++y) {
        for (int x = std::max(x0, 0); x <= std::min(x1, w - 1); ++x) {
            double gx = x, gy = y;
            double d1 = std::hypot(gx - (e.cx + fx), gy - (e.cy + fy));
            double d2 = std::hypot(gx - (e.cx - fx), gy - (e.cy - fy));
            if (d1 + d2 < 2.0 * e.a) {
                n_in++;
                if (img(y, x) > sat) n_above++;
            }
        }
    }
    if (n_in == 0) return false;
    return (double)n_above / (double)n_in > OVEREXPOSED_RATIO;
}

std::array<double, 3> ellipseQualityPreset(int q) { return ellipseQualityPresets().at(q); }

std::vector<EllipseResult> removeOnBarcode(std::vector<EllipseResult> results,
                                           const EllipseParams& params) {
    double f = bcSwallowF(params.barcodeType);
    std::vector<const EllipseResult*> coded;
    for (auto& e : results)
        if (e.coded) coded.push_back(&e);
    if (coded.empty()) return results;
    std::vector<EllipseResult> keep;
    for (auto& e : results) {
        if (e.coded) {
            keep.push_back(e);
            continue;
        }
        bool swallowed = false;
        for (auto* c : coded)
            if (std::hypot(e.cx - c->cx, e.cy - c->cy) < f * c->a) {
                swallowed = true;
                break;
            }
        if (!swallowed) keep.push_back(e);
    }
    return keep;
}

// ---------------------------------------------------------------------------
// 总控（阶段A + 阶段B）
// ---------------------------------------------------------------------------

std::vector<EllipseResult> detect(const Eigen::MatrixXd& img, double max_gray,
                                  const EllipseParams& params,
                                  const std::vector<EllipseResult>* known_ellipses) {
    auto [work, mg] = prepareImage(img, max_gray, params);
    BinImg binimg = binarize(work, params, BIN_KERNEL_A);
    if (known_ellipses && !known_ellipses->empty()) punchExclusionHoles(binimg, *known_ellipses);
    std::vector<Seed> seeds = scanSeeds(binimg, params);
    std::vector<EllipseResult> accepted;
    std::vector<Seed> seeds_failed;  // 失败种子记账

    // 接受链（质量门先于 3px 去重）+ 条码 + 过曝 + 撞码
    auto try_accept = [&](std::optional<EllipseResult> res) -> bool {
        if (!res) return false;                                   // 拟合失败
        if (!(0.0 <= res->quality && res->quality <= params.minQuality)) return false;
        if (res->b < params.minRadius) return false;
        if (res->contrast < params.minContrast) return false;
        if (res->mean_contrast_gray < params.minContrastAbs) return false;
        for (const auto& a : accepted)                            // 3px 去重
            if (std::hypot(res->cx - a.cx, res->cy - a.cy) < DEDUP_DIST_PX) return false;
        if (res->b >= params.minRadiusBarcode && res->quality <= params.minQualityBarcode)
            tryBarcode(work, *res, params);
        res->overexposed = isEllipseOverexposed(work, *res, mg);
        if (res->coded && res->code_id >= 0) {                    // 撞码作废
            for (auto& a : accepted) {
                if (a.code_id == res->code_id) {
                    a.coded = false;
                    a.code = -1;
                    a.code_id = -1;
                    a.bc_angle_deg = -1.0;
                    res->coded = false;
                    res->code = -1;
                    res->code_id = -1;
                    res->bc_angle_deg = -1.0;
                    break;
                }
            }
        }
        accepted.push_back(*res);
        return true;
    };

    for (const auto& seed : seeds) {
        if (!try_accept(fitBright(work, {std::get<0>(seed), std::get<1>(seed)}, params.boxSizeMax,
                                 params, mg)))
            seeds_failed.push_back(seed);
    }
    if (!params.barcode_mode) return removeOnBarcode(std::move(accepted), params);

    // ══ 阶段B：补捞编码点（仅条码模式且存在失败种子）══
    if (!seeds_failed.empty()) {
        auto mean_ra = [&](const std::vector<EllipseResult>& v) {
            if (v.empty()) return 0.0;
            double s = 0.0;
            for (auto& e : v) s += e.a;
            return s / v.size();
        };
        int box_b1 = (int)(DARK_BOX_B1_K * mean_ra(accepted));
        if (box_b1 == 0) box_b1 = params.boxSizeMax;
        // retry_dark（PK 规则）
        for (const auto& seed : seeds_failed) {
            auto r = fitDark(work, {std::get<0>(seed), std::get<1>(seed)}, box_b1, params, mg);
            if (!r) continue;
            std::optional<EllipseResult> cand;
            if (std::hypot(r->cx - std::get<0>(seed), r->cy - std::get<1>(seed)) > DARK_DRIFT_PX)
                cand = r;  // 漂移 >1px → 直取暗
            else {
                auto bright = fitBright(work, {r->cx, r->cy}, box_b1, params, mg);
                if (bright && bright->quality < DARK_BRIGHT_PK * r->quality)
                    cand = bright;  // 亮残差 < 3×暗残差才取亮
                else
                    cand = r;
            }
            try_accept(cand);
        }
        BinImg bin2 = binarize(work, params, BIN_KERNEL_B);
        punchExclusionHoles(bin2, accepted);  // 阶段B（编码 6·rA）
        std::vector<Seed> still_failed;
        for (const auto& seed : scanSeeds(bin2, params, RESCAN_FLOOD_WIN)) {
            if (!try_accept(fitBright(work, {std::get<0>(seed), std::get<1>(seed)}, box_b1,
                                      params, mg)))
                still_failed.push_back(seed);
        }
        int box_b2 = (int)(DARK_BOX_B2_K * mean_ra(accepted));
        if (box_b2 == 0) box_b2 = params.boxSizeMax;
        for (const auto& seed : still_failed) {
            auto r = fitDark(work, {std::get<0>(seed), std::get<1>(seed)}, box_b2, params, mg);
            if (!r) continue;
            std::optional<EllipseResult> cand;
            if (std::hypot(r->cx - std::get<0>(seed), r->cy - std::get<1>(seed)) > DARK_DRIFT_PX)
                cand = r;
            else {
                auto bright = fitBright(work, {r->cx, r->cy}, box_b2, params, mg);
                if (bright && bright->quality < DARK_BRIGHT_PK * r->quality)
                    cand = bright;
                else
                    cand = r;
            }
            try_accept(cand);
        }
    }
    return accepted;
}

}  // namespace pg
