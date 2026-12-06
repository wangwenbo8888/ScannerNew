/**
 * @file adaptive_threshold.cpp
 * @brief 激光分离阈值自适应 —— 参数校验/JSON ＋ CPU 孪生（标定链 ScanThreshold 前端与测试用）
 *
 * CPU 孪生与 GPU 例程（mask_separation _impl.cu 的 adaptiveHistKernel/adaptiveThresholdKernel）
 * 共用 adaptive_threshold.h 的采样点/定点高斯/分位/公式/平滑定义 → 同一帧 T 逐位相同。
 */

#include "adaptive_threshold.h"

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
        {"adaptiveMarginCref", marginCref}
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

} // namespace calib
