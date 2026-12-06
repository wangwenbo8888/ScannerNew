/**
 * @file adaptive_threshold.cpp
 * @brief 激光分离阈值自适应 —— 参数校验/JSON ＋ CPU 孪生（标定链 ScanThreshold 前端与测试用）
 *
 * CPU 孪生与 GPU 例程（mask_separation _impl.cu 的 adaptiveHistKernel/adaptiveThresholdKernel）
 * 共用 adaptive_threshold.h 的采样点/定点高斯/分位/公式/平滑定义 → 同一帧 T 逐位相同。
 */

#include "adaptive_threshold.h"

#include <algorithm>
#include <type_traits>

namespace calib {

// ---------------------------------------------------------------------------
// 参数
// ---------------------------------------------------------------------------
void AdaptiveThresholdParams::validate() const {
    auto range = [](float v, float lo, float hi, const char* name) {
        if (!(v >= lo && v <= hi))   // NaN 也拦
            throw std::invalid_argument(std::string("AdaptiveThresholdParams::") + name
                + " must be in [" + std::to_string(lo) + ", " + std::to_string(hi) + "], got "
                + std::to_string(v));
    };
    range(k, 0.f, 1.f, "k");
    range(margin, 0.f, 255.f, "margin");
    range(marginHigh, 0.f, 255.f, "marginHigh");
    range(cap, 1.f, 255.f, "cap");
    range(tMin, 0.f, 255.f, "tMin");
    range(emaAlpha, 0.f, 1.f, "emaAlpha");
    range(snapDelta, 0.f, 255.f, "snapDelta");
    if (stride < 1 || stride > 8)
        throw std::invalid_argument("AdaptiveThresholdParams::stride must be [1, 8], got "
                                    + std::to_string(stride));
    if (tMin > cap)
        throw std::invalid_argument("AdaptiveThresholdParams::tMin must be <= cap, got tMin="
                                    + std::to_string(tMin) + " cap=" + std::to_string(cap));
    if (gridX < 1 || gridX > 64)
        throw std::invalid_argument("AdaptiveThresholdParams::gridX must be [1, 64], got " + std::to_string(gridX));
    if (gridY < 1 || gridY > 64)
        throw std::invalid_argument("AdaptiveThresholdParams::gridY must be [1, 64], got " + std::to_string(gridY));
    if (gridX * gridY > 256)
        throw std::invalid_argument("AdaptiveThresholdParams::gridX*gridY must be <= 256, got "
                                    + std::to_string(gridX * gridY));
    if (!(marginCref <= 0.f || (marginCref >= 1.f && marginCref <= 1000.f)))   // NaN 也拦
        throw std::invalid_argument("AdaptiveThresholdParams::marginCref must be <= 0 (off) or in [1, 1000], got "
                                    + std::to_string(marginCref));
    // 261206 实验·两尺度：小块边长须是 16 的倍数（直方图核一个线程块＝16 个采样）；0＝关
    if (peakCell < 0 || peakCell > 4096 || peakCell % kAtTileAlign != 0)
        throw std::invalid_argument("AdaptiveThresholdParams::peakCell must be 0 or a multiple of 16 in [16, 4096], got "
                                    + std::to_string(peakCell));
    if (peakPermille < 1 || peakPermille > 1000)
        throw std::invalid_argument("AdaptiveThresholdParams::peakPermille must be [1, 1000], got "
                                    + std::to_string(peakPermille));
    if (peakProminence < 0 || peakProminence > 255)
        throw std::invalid_argument("AdaptiveThresholdParams::peakProminence must be [0, 255], got "
                                    + std::to_string(peakProminence));
    if (peakShadow < 0 || peakShadow > 255)
        throw std::invalid_argument("AdaptiveThresholdParams::peakShadow must be [0, 255], got "
                                    + std::to_string(peakShadow));
}

nlohmann::json AdaptiveThresholdParams::toJson() const {
    return {
        {"adaptiveThreshold", enabled},
        {"adaptiveK", k},
        {"adaptiveMargin", margin},
        {"adaptiveMarginHigh", marginHigh},
        {"adaptiveCap", cap},
        {"adaptiveTMin", tMin},
        {"adaptiveEmaAlpha", emaAlpha},
        {"adaptiveSnapDelta", snapDelta},
        {"adaptiveStride", stride},
        {"adaptiveGridX", gridX},
        {"adaptiveGridY", gridY},
        {"adaptiveMarginCref", marginCref},
        {"adaptivePeakCell", peakCell},
        {"adaptivePeakPermille", peakPermille},
        {"adaptivePeakProminence", peakProminence},
        {"adaptivePeakShadow", peakShadow}
    };
}

AdaptiveThresholdParams AdaptiveThresholdParams::fromJson(const nlohmann::json& j) {
    AdaptiveThresholdParams p;
    auto rd = [&](const char* key, auto& dst) {
        if (j.contains(key)) dst = j.at(key).get<std::remove_reference_t<decltype(dst)>>();
    };
    rd("adaptiveThreshold", p.enabled);
    rd("adaptiveK", p.k);
    rd("adaptiveMargin", p.margin);
    rd("adaptiveMarginHigh", p.marginHigh);
    rd("adaptiveCap", p.cap);
    rd("adaptiveTMin", p.tMin);
    rd("adaptiveEmaAlpha", p.emaAlpha);
    rd("adaptiveSnapDelta", p.snapDelta);
    rd("adaptiveStride", p.stride);
    rd("adaptiveGridX", p.gridX);
    rd("adaptiveGridY", p.gridY);
    rd("adaptiveMarginCref", p.marginCref);
    rd("adaptivePeakCell", p.peakCell);
    rd("adaptivePeakPermille", p.peakPermille);
    rd("adaptivePeakProminence", p.peakProminence);
    rd("adaptivePeakShadow", p.peakShadow);
    p.validate();
    return p;
}

// ---------------------------------------------------------------------------
// CPU 孪生
// ---------------------------------------------------------------------------
AdaptiveThresholdStats computeAdaptiveThresholdHost(const uint8_t* src, int width, int height, int step,
                                                    const AdaptiveThresholdParams& p,
                                                    AdaptiveThresholdState& state) {
    if (!src) throw std::invalid_argument("computeAdaptiveThresholdHost: src is null");
    if (width <= 0 || height <= 0)
        throw std::invalid_argument("computeAdaptiveThresholdHost: width/height must be positive");
    if (step < width)
        throw std::invalid_argument("computeAdaptiveThresholdHost: step must be >= width");
    if (p.stride < 1 || p.stride > 8)
        throw std::invalid_argument("computeAdaptiveThresholdHost: stride must be [1, 8], got "
                                    + std::to_string(p.stride));
    unsigned hist[256] = {0};
    const int s = p.stride;
    unsigned n = 0;
    // 图变了 → 整帧平滑状态回首帧（与 GPU 侧尺寸变化分支一致；261206 代码审查发现的不对称）
    if (state.globW != width || state.globH != height) {
        state.ema = -1.f;
        state.globW = width; state.globH = height;
    }
    // 采样点集合与 GPU 核严格相同：x = s/2 + i·s（< width），y 同
    for (int y = s / 2; y < height; y += s) {
        for (int x = s / 2; x < width; x += s) {
            ++hist[atFixedBlurGray(src, width, height, step, x, y)];
            ++n;
        }
    }
    AdaptiveThresholdStats o;
    o.samples = n;
    o.p50 = atPercentileFromHist(hist, 1, 2);
    o.p85 = atPercentileFromHist(hist, 17, 20);      // 85/100——背景上沿（与 GPU 核同目标值）
    o.p999 = atPercentileFromHist(hist, 999, 1000);
    o.tRaw = atThresholdRaw(o.p50, o.p85, o.p999, p);
    o.tSmoothed = atSmooth(o.tRaw, state.ema, p);
    state.ema = o.tSmoothed;
    o.threshold = atFinalThreshold(o.tSmoothed);
    return o;
}

// ---------------------------------------------------------------------------
// 261206 分块：CPU 孪生（标定链 ScanThreshold 前端分块分支与测试用）
// ---------------------------------------------------------------------------
AdaptiveThresholdTiles computeAdaptiveThresholdFieldHost(const uint8_t* src, int width, int height, int step,
                                                          const AdaptiveThresholdParams& p, AdaptiveThresholdState& state,
                                                          int* field) {
    if (!src) throw std::invalid_argument("computeAdaptiveThresholdFieldHost: src is null");
    if (!field) throw std::invalid_argument("computeAdaptiveThresholdFieldHost: field is null");
    if (width <= 0 || height <= 0)
        throw std::invalid_argument("computeAdaptiveThresholdFieldHost: width/height must be positive");
    if (step < width)
        throw std::invalid_argument("computeAdaptiveThresholdFieldHost: step must be >= width");
    if (p.stride < 1 || p.stride > 8)
        throw std::invalid_argument("computeAdaptiveThresholdFieldHost: stride must be [1, 8], got "
                                    + std::to_string(p.stride));
    const int s = p.stride;
    const int nSx = atSampleCount(width, s), nSy = atSampleCount(height, s);
    int perX = 0, nX = 0, perY = 0, nY = 0;
    atTileSpan(nSx, p.gridX, perX, nX);
    atTileSpan(nSy, p.gridY, perY, nY);
    const int n = nX * nY;
    if (n > kAtMaxTiles)
        throw std::invalid_argument("computeAdaptiveThresholdFieldHost: tile count exceeds " + std::to_string(kAtMaxTiles));
    // 各块状态：网格变了（块数、块跨度——即图宽/高或子采样步长变了）回到首帧；同一网格内连续帧照常演进
    const bool gridChanged = state.tileNX != nX || state.tileNY != nY || (int)state.emaTiles.size() != n
                          || state.tileW != width || state.tileH != height || state.tileStride != s;
    if (gridChanged) {
        state.emaTiles.assign((size_t)n, -1.f);
        state.tileNX = nX; state.tileNY = nY;
        state.tileW = width; state.tileH = height; state.tileStride = s;
        state.cellNX = 0; state.cellNY = 0;        // 大网格变了 → 小块状态随之作废（下面按需重新初始化）
    }
    // 两尺度（261206 实验）：小块网格——峰值的来源；背景分位（P50/P85）与基准阈值 Tq 仍用上面的大块
    const bool two = atIsTwoScale(p);
    const int cell = p.peakCell;
    const int cNX = two ? atCellCount(nSx, cell) : 0, cNY = two ? atCellCount(nSy, cell) : 0;
    const size_t nc = (size_t)cNX * cNY;
    // 各块直方图：采样点集合与 GPU 直方图核严格相同（x = s/2 + i·s；块号＝样本下标 / per）；两尺度时同一趟累加小块直方图
    std::vector<unsigned int> hist((size_t)n * 256, 0u);
    std::vector<unsigned int> ch(two ? nc * 256 : 0, 0u);
    for (int y = s / 2; y < height; y += s) {
        const int sy = (y - s / 2) / s;
        const int ty = std::min(sy / perY, nY - 1);
        for (int x = s / 2; x < width; x += s) {
            const int sx = (x - s / 2) / s;
            const int tx = std::min(sx / perX, nX - 1);
            const int v = atFixedBlurGray(src, width, height, step, x, y);
            ++hist[(size_t)(ty * nX + tx) * 256 + v];
            if (two) ++ch[(size_t)(std::min(sy / cell, cNY - 1) * cNX + std::min(sx / cell, cNX - 1)) * 256 + v];
        }
    }
    AdaptiveThresholdTiles out;
    out.nX = nX; out.nY = nY;
    out.Tq.assign((size_t)n, 0); out.p50.assign((size_t)n, 0); out.p85.assign((size_t)n, 0); out.p999.assign((size_t)n, 0);
    const int crefI = atCrefInt(p);
    for (int t = 0; t < n; ++t) {
        const unsigned int* h = hist.data() + (size_t)t * 256;
        out.p50[t] = atPercentileFromHist(h, 1, 2);
        out.p85[t] = atPercentileFromHist(h, 17, 20);
        out.p999[t] = atPercentileFromHist(h, 999, 1000);
        const int tq = atTileThresholdQ(out.p50[t], out.p85[t], out.p999[t], p, crefI);
        const float sm = atSmooth((float)tq * (1.f / 16.f), state.emaTiles[t], p);   // 原始值＝1/16 级整数折回浮点（精确）
        state.emaTiles[t] = sm;
        out.Tq[t] = atQuantize16(sm);
    }
    // —— 两尺度：小块峰值 → 降阈值门（显著 ∧ 不在更亮邻块的阴影里）→ 小块原始阈值
    //     （降：现役公式但线峰项/w 用小块峰值；否则：大块平滑后 Tq 插值到小块块心）→ 各小块 EMA
    if (two) {
        out.cNX = cNX; out.cNY = cNY;
        out.cpk.assign(nc, 0); out.cp50.assign(nc, 0); out.cp85.assign(nc, 0); out.ctc.assign(nc, 0);
        out.cuse.assign(nc, 0); out.craw.assign(nc, 0); out.cq.assign(nc, 0);
        if (state.cellNX != cNX || state.cellNY != cNY || state.emaCells.size() != nc || state.cellSide != cell) {
            // 网格变了（块数/边长/图尺寸——图变了时上面已把 cellNX 置 0）→ 状态回首帧
            state.emaCells.assign(nc, -1.f);
            state.cellNX = cNX; state.cellNY = cNY; state.cellSide = cell;
        }
        for (int ty = 0; ty < cNY; ++ty)
            for (int tx = 0; tx < cNX; ++tx) {
                const size_t i = (size_t)ty * cNX + tx;
                out.cpk[i] = atPercentileFromHist(ch.data() + i * 256, (unsigned)p.peakPermille, 1000u);
                out.cp50[i] = atCellCenterStat(out.p50.data(), perX, nX, nSx, perY, nY, nSy, s, cell, cNX, cNY, tx, ty);
                out.cp85[i] = atCellCenterStat(out.p85.data(), perX, nX, nSx, perY, nY, nSy, s, cell, cNX, cNY, tx, ty);
                out.ctc[i]  = atCellCenterStat(out.Tq.data(),  perX, nX, nSx, perY, nY, nSy, s, cell, cNX, cNY, tx, ty);
            }
        for (int ty = 0; ty < cNY; ++ty)
            for (int tx = 0; tx < cNX; ++tx) {
                const size_t i = (size_t)ty * cNX + tx;
                int nbMax = 0;                       // 8 邻域最大峰值（图边外没有的邻块不参与）
                for (int dy = -1; dy <= 1; ++dy) {
                    const int yy = ty + dy;
                    if (yy < 0 || yy >= cNY) continue;
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int xx = tx + dx;
                        if (xx < 0 || xx >= cNX) continue;
                        nbMax = std::max(nbMax, out.cpk[(size_t)yy * cNX + xx]);
                    }
                }
                const bool use = atCellLowers(out.cpk[i], out.cp50[i], nbMax, p);
                out.cuse[i] = use ? 1 : 0;
                out.craw[i] = use ? atTileThresholdQ(out.cp50[i], out.cp85[i], out.cpk[i], p, crefI) : out.ctc[i];
                const float sm = atSmooth((float)out.craw[i] * (1.f / 16.f), state.emaCells[i], p);   // 原始值＝1/16 级整数折回浮点（精确）
                state.emaCells[i] = sm;
                out.cq[i] = atQuantize16(sm);
            }
    }
    // 逐像素阈值：与 atTileFieldSample 同一算式；按可分离性先算每列/每行的插值参数，内层只做取值与加权
    //   【两尺度】场取自小块（per＝cell、块数 cNX/cNY）；单尺度取自大块（算式不变）
    const int fPerX = two ? cell : perX, fPerY = two ? cell : perY;
    const int fNX = two ? cNX : nX, fNY = two ? cNY : nY;
    const int* fq = two ? out.cq.data() : out.Tq.data();
    std::vector<int> lx((size_t)width), rx((size_t)width), ax((size_t)width);
    std::vector<int> ly((size_t)height), ry((size_t)height), ay((size_t)height);
    for (int x = 0; x < width; ++x) atAxisInterp(x, s, fPerX, fNX, nSx, lx[(size_t)x], rx[(size_t)x], ax[(size_t)x]);
    for (int y = 0; y < height; ++y) atAxisInterp(y, s, fPerY, fNY, nSy, ly[(size_t)y], ry[(size_t)y], ay[(size_t)y]);
    for (int y = 0; y < height; ++y) {
        const int* rowL = fq + (size_t)ly[(size_t)y] * fNX;
        const int* rowR = fq + (size_t)ry[(size_t)y] * fNX;
        const int a = ay[(size_t)y];
        int* f = field + (size_t)y * width;
        for (int x = 0; x < width; ++x) {
            const int w = ax[(size_t)x];
            const int acc = (256 - w) * ((256 - a) * rowL[lx[(size_t)x]] + a * rowR[lx[(size_t)x]])
                          + w * ((256 - a) * rowL[rx[(size_t)x]] + a * rowR[rx[(size_t)x]]);
            int v = (((acc + 32768) >> 16) + 8) >> 4;
            f[x] = v > 255 ? 255 : v;
        }
    }
    return out;
}

} // namespace calib
