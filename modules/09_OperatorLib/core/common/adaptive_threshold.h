/**
 * @file adaptive_threshold.h
 * @brief 激光分离阈值自适应 —— 参数 ＋ 主机/设备共用纯函数（唯一驻点）
 *
 * 设计：docs/plans/2026-12-01-激光分离阈值自适应-design.md（261201 批准）。
 * 口径（两条链逐位同）：
 *   统计图 = 产线分离算子第①步同一定点 5×5 高斯（g={19,66,100,66,19}，和 270；
 *            灰度 = sum/72900，边界钳位）——不用 OpenCV GaussianBlur（浮点权重不同）
 *   子采样 = 每 stride×stride 取 1（x = stride/2 + i·stride；默认 2，758 张真机图 T 误差 ≤1 级）
 *   分位   = 256 bin 直方图前缀和，首个 cum[b] ≥ ceil(N·num/den) 的 b（整数，无插值；N=0 → 0）
 *   公式   = T_raw = max( min(k·P99.9, cap), max(P50+margin, P85+marginHigh) )，再 max(T_raw, tMin)；背景项优先
 *            （261202：P85 项为批准新增——亮且不均匀背景的中位以上长尾使 P50+60 偏低）
 *   平滑   = prev<0 或 |T_raw−prev| ≥ snapDelta → T_raw；否则 (1−α)·prev + α·T_raw；α=1 即无状态
 *   取整   = floor(x+0.5)
 * 所有函数只用整数与单精度浮点单步运算（无 FMA 可融合的乘加链，除 EMA 一处），主机 SSE 与 GPU
 * 逐位同。标 AT_HD 的函数被 .cu（nvcc）与 .cpp（MSVC）同时编译；含 json/std::string 的成员只在 .cpp。
 */

#pragma once

#include <cstdint>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__CUDACC__)
#define AT_HD __host__ __device__ inline
#else
#define AT_HD inline
#endif

namespace calib {

/**
 * @brief 自适应阈值参数（JSON 键与宿主节点平铺：adaptiveThreshold/adaptiveK/adaptiveMargin/adaptiveCap/
 *        adaptiveTMin/adaptiveEmaAlpha/adaptiveSnapDelta/adaptiveStride/
 *        adaptiveGridX/adaptiveGridY/adaptiveMarginCref/
 *        adaptivePeakCell/adaptivePeakPermille/adaptivePeakProminence/adaptivePeakShadow；缺键＝默认）
 */
struct AdaptiveThresholdParams {
    bool  enabled = true;     ///< 总开关。261202 人工决定：默认开（261201 初版默认关，生产 config 开启需批准——已批准）
    float k = 0.45f;          ///< 线峰比例：k·P99.9
    float margin = 60.f;      ///< 背景余量（中位）：P50+margin
    float marginHigh = 35.f;  ///< 背景余量（上沿）：P85+marginHigh。T_bg = max(P50+margin, P85+marginHigh)
                              ///< （261202 批准：亮且不均匀背景的中位以上有长尾，P50+60 偏低 40~60 级——10-06 数据集
                              ///<   Steger 点 −9%/−6%；最优 T 跟 P85~P90 走。标定帧线峰项仍主导，200 帧 T 不变）
    float cap = 200.f;        ///< 常态上限（只限线峰项；背景项不受限——三组真机数据标记点均饱和 255）
    float tMin = 40.f;        ///< 下限
    float emaAlpha = 0.25f;   ///< 时域平滑系数（1.0＝无状态；标定链用 1.0）
    float snapDelta = 40.f;   ///< 跳变直取门限（0＝每帧直取）
    int   stride = 2;         ///< 子采样步长 [1,8]

    /// 【261206 分块局部阈值】（设计 docs/plans/2026-12-06-分块局部阈值-design.md）
    /// gridX·gridY > 1＝阈值按块取分位、块心之间整数双线性插值：每块各算 P50/P85/P99.9 → 现役公式 → 各块时域平滑。
    int   gridX = 1;          ///< 列向分块数 [1,64]，gridX·gridY ≤ 256；1×1＝整帧一个阈值（261201 现状，逐位不变）
    int   gridY = 1;          ///< 行向分块数
    float marginCref = 0.f;   ///< 背景余量随块内对比度缩放的基准：每块余量乘 w=min(1,max(0,(P99.9−P50)/本值))；
                              ///< ≤0＝不缩放；>0 时取值 [1,1000]（内部四舍五入成整数参与运算）。
                              ///< 独立开关——1×1 下缺省关闭才等于现状。

    /// 【261206 实验·两尺度阈值】线峰项与余量权重改用「目标尺度」的小块峰值（背景分位与基准阈值仍用大块）。
    /// 借鉴 Python 参考（14×14 局部窗）/原厂找贴片（逐行局部对比）/原厂找激光（唯一性闸）：
    /// 目标和「自己紧邻的 surroundings」比，不和几百像素外最亮的东西比（分块设计 §8 局限 1、2 的成因）。
    /// 缺省 peakCell=0＝关闭（单尺度，与定稿 C 逐位相同）。
    int   peakCell = 0;        ///< 小块边长（采样数，16 的倍数；像素＝本值×子采样步长）。0＝关。
                               ///< 小块状态容量按最小合法边长 16 个采样计（与 peakCell 取值无关），上限 16384 块，超出时出帧失败
                               ///< （success=false；如 2448×2048、步长 1 → 153×128=19584）——大图须加大子采样步长
    int   peakPermille = 990;  ///< 小块峰值分位（千分比：990＝P99，999＝P99.9）
    int   peakProminence = 40; ///< 显著门：小块峰值须比大块背景中位（插值到小块块心）高出本值（灰度级）才降阈值
    int   peakShadow = 60;     ///< 阴影门：8 邻域最大峰值比本块峰值高出超过本值时不降阈值（挡亮线两侧的光晕）

    void validate() const;
    nlohmann::json toJson() const;
    static AdaptiveThresholdParams fromJson(const nlohmann::json& j);
};

/// 分块是否启用（gridX·gridY > 1）
inline bool atIsTiled(const AdaptiveThresholdParams& p) { return p.gridX > 1 || p.gridY > 1; }

/// 两尺度是否启用（peakCell > 0）——启用时阈值场取自小块（大块 1×1 也可以：整帧一个背景＋局部峰值）
inline bool atIsTwoScale(const AdaptiveThresholdParams& p) { return p.peakCell > 0; }

/// 一帧的自适应阈值统计（诊断/对拍；GPU 侧由分离算子 ReadAdaptiveThresholdDiag 回读）
struct AdaptiveThresholdStats {
    int p50 = 0;              ///< 平滑图 P50（≈背景中位）
    int p85 = 0;              ///< 平滑图 P85（≈背景上沿）
    int p999 = 0;             ///< 平滑图 P99.9（≈线峰）
    unsigned samples = 0;     ///< 实际参与统计的样本数
    float tRaw = 0.f;         ///< 公式值（未平滑）
    float tSmoothed = 0.f;    ///< 平滑后
    int threshold = 0;        ///< 本帧生效阈值 = floor(tSmoothed+0.5)
};

/// CPU 孪生的跨帧状态（每个调用序列一份；ema<0＝首帧）。
/// ema＝整帧（1×1 接口）的平滑状态；globW/H＝它对应的图宽/高——图变了回首帧（与 GPU 侧尺寸变化分支一致，261206）。
/// emaTiles＝各块 EMA（分块接口用）；tileW/H/Stride＝这份状态对应的图宽/高/子采样步长——
///   图或步长变了（块网格跟着变，哪怕块数不变）各块状态回到首帧：新网格的同一下标盖的是别的区域，不能沿用别处平滑来的阈值。
/// emaCells＝各小块 EMA（两尺度接口用）；cellSide＝对应的小块边长；网格或边长变化时重新初始化
struct AdaptiveThresholdState {
    float ema = -1.f;
    int globW = 0, globH = 0;      ///< ema 对应的图宽/高（261206：与本次请求不一致时回首帧）
    std::vector<float> emaTiles;   ///< 各块平滑状态（<0＝首帧）
    int tileNX = 0, tileNY = 0;    ///< emaTiles 对应的网格；与本次请求不一致时重新初始化
    int tileW = 0, tileH = 0, tileStride = 0;   ///< emaTiles 对应的图宽/高/子采样步长（261206：不一致时重新初始化）
    std::vector<float> emaCells;   ///< 各小块平滑状态（<0＝首帧）
    int cellNX = 0, cellNY = 0;    ///< emaCells 对应的网格；与本次请求不一致时重新初始化
    int cellSide = 0;              ///< emaCells 对应的小块边长（采样数）
};

// ---------------------------------------------------------------------------
// 主机/设备共用纯函数
// ---------------------------------------------------------------------------
/// 定点高斯单权重（下标 0..4）
AT_HD int atGaussWeight(int i) {
    return (i == 0 || i == 4) ? 19 : ((i == 1 || i == 3) ? 66 : 100);
}
constexpr int kAtGaussScale = 72900;   ///< 270·270

/// 定点 5×5 高斯（与分离算子第①步核同权重/同边界钳位）；step＝每行字节数（≥ width）
AT_HD int atFixedBlurGray(const uint8_t* src, int width, int height, int step, int x, int y) {
    int sum = 0;
    for (int dy = -2; dy <= 2; ++dy) {
        int yy = y + dy;
        yy = yy < 0 ? 0 : (yy >= height ? height - 1 : yy);
        const uint8_t* row = src + static_cast<size_t>(yy) * step;
        const int wy = atGaussWeight(dy + 2);
        for (int dx = -2; dx <= 2; ++dx) {
            int xx = x + dx;
            xx = xx < 0 ? 0 : (xx >= width ? width - 1 : xx);
            sum += wy * atGaussWeight(dx + 2) * row[xx];
        }
    }
    return sum / kAtGaussScale;
}

/// ceil(total·num/den)，整数运算
AT_HD unsigned atCeilRatio(unsigned total, unsigned num, unsigned den) {
    return static_cast<unsigned>((static_cast<unsigned long long>(total) * num + den - 1) / den);
}

/// 分位命中判据：bin b 是首个 cum ≥ target 的 bin（cumBefore=cum[b−1]，cumAt=cum[b]）
AT_HD bool atBinIsPercentile(unsigned cumBefore, unsigned cumAt, unsigned total,
                                    unsigned num, unsigned den) {
    const unsigned target = atCeilRatio(total, num, den);
    return cumBefore < target && cumAt >= target;
}

/// 公式：T_raw = max( min(k·P99.9, cap), max(P50+margin, P85+marginHigh) )，再 max(·, tMin)
///   背景项优先（可超 cap）：P50 项管均匀背景，P85 项管中位以上有长尾的亮背景（261202 批准）
AT_HD float atThresholdRaw(int p50, int p85, int p999, const AdaptiveThresholdParams& p) {
    float t = p.k * static_cast<float>(p999);
    if (t > p.cap) t = p.cap;
    float lo = static_cast<float>(p50) + p.margin;
    const float hi = static_cast<float>(p85) + p.marginHigh;
    if (hi > lo) lo = hi;
    if (t < lo) t = lo;
    if (t < p.tMin) t = p.tMin;
    return t;
}

/// 时域平滑：prev<0（首帧）或 |tRaw−prev| ≥ snapDelta → 直取；否则指数滑动
AT_HD float atSmooth(float tRaw, float prev, const AdaptiveThresholdParams& p) {
    if (!(p.emaAlpha > 0.f && p.emaAlpha < 1.f)) return tRaw;
    if (prev < 0.f) return tRaw;
    const float d = tRaw - prev;
    if (d >= p.snapDelta || -d >= p.snapDelta) return tRaw;
    return (1.f - p.emaAlpha) * prev + p.emaAlpha * tRaw;
}

/// 取整 floor(x+0.5)（x ≥ 0）
AT_HD int atRound(float t) { return static_cast<int>(t + 0.5f); }

/// 最终生效阈值＝取整后钳到 [0,255]（背景项优先可超 255——如全饱和帧 P50+60=315——语义为"无前景"，与 255 等价）
AT_HD int atFinalThreshold(float tSmoothed) {
    const int T = atRound(tSmoothed);
    return T > 255 ? 255 : T;
}

/// 顺序扫描版分位（主机/单线程用）：首个 cum ≥ ceil(N·num/den) 的 bin；N=0 → 0
AT_HD int atPercentileFromHist(const unsigned* hist, unsigned num, unsigned den) {
    unsigned total = 0;
    for (int b = 0; b < 256; ++b) total += hist[b];
    unsigned cumBefore = 0;
    for (int b = 0; b < 256; ++b) {
        const unsigned cumAt = cumBefore + hist[b];
        if (atBinIsPercentile(cumBefore, cumAt, total, num, den)) return b;
        cumBefore = cumAt;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// 261206 分块局部阈值：主机/设备共用纯函数（整数运算 → GPU 与 CPU 孪生逐位同）
// ---------------------------------------------------------------------------
constexpr int kAtTileAlign = 16;    ///< 块界对齐（直方图核一个线程块＝16 个采样 → 一块线程不跨块）
constexpr int kAtMaxTiles = 256;    ///< 分块数上限（设备状态按此一次分配）

/// 余量缩放基准的整数形式（≤0 → 0＝不缩放）
inline int atCrefInt(const AdaptiveThresholdParams& p) {
    return p.marginCref <= 0.f ? 0 : (int)(p.marginCref + 0.5f);
}

/// 采样点个数：x = stride/2 + i·stride < n 的 i 的个数
AT_HD int atSampleCount(int n, int stride) { return (n - stride / 2 + stride - 1) / stride; }

/// 分块跨度：nSamples 个样本分成「约 g 块、每块对齐 16、末块吸收余数且不少于 16」。
/// 块 t 的样本范围＝[t·per, (t+1)<n ? (t+1)·per : nSamples)；n ≤ g（样本不足时提前收尾）。
AT_HD void atTileSpan(int nSamples, int g, int& per, int& n) {
    if (nSamples <= kAtTileAlign || g <= 1) { per = kAtTileAlign; n = 1; return; }
    const int q = nSamples / g;
    int p = ((q + 8) / kAtTileAlign) * kAtTileAlign;      // 四舍五入到 16 的倍数
    if (p < kAtTileAlign) p = kAtTileAlign;
    int k = (nSamples - kAtTileAlign) / p;                  // 还能放下的整块数（C 整除；可为负或 0）
    if (k > g - 1) k = g - 1;
    if (k < 0) k = 0;
    per = p;
    n = 1 + k;
}

/// 块心（半像素单位）：块心样本下标 (b(t)+b(t+1))/2 → 像素 = stride/2 + 样本·stride
AT_HD int atTileCenter2(int t, int per, int n, int nSamples, int stride) {
    const int b1 = (t + 1 < n) ? (t + 1) * per : nSamples;
    return stride + (t * per + b1) * stride;
}

/// 像素 x 沿某一轴的插值参数：左右块号 L/R 与 8 位权重 w8（256＝取 R）。
/// j＝块心不大于 2x 的最大块号（x 在 j、j+1 两块心之间）；x 在首块心左侧 → 钳到块 0。
AT_HD void atAxisInterp(int x, int stride, int per, int n, int nSamples, int& L, int& R, int& w8) {
    const int x2 = 2 * x;
    const int c0 = atTileCenter2(0, per, n, nSamples, stride);
    if (n == 1 || x2 < c0) { L = 0; R = 0; w8 = 0; return; }
    int j = (x2 - c0) / (2 * per * stride);                 // 等差块心（末块除外）上的估计块号
    if (j > n - 1) j = n - 1;
    // 末块心不在等差数列上：各至多修正一步
    while (j + 1 < n && atTileCenter2(j + 1, per, n, nSamples, stride) <= x2) ++j;
    while (j > 0 && atTileCenter2(j, per, n, nSamples, stride) > x2) --j;
    L = j;
    R = (j + 1 < n) ? (j + 1) : (n - 1);
    const int cl = atTileCenter2(L, per, n, nSamples, stride);
    const int cr = atTileCenter2(R, per, n, nSamples, stride);
    w8 = (R == L) ? 0 : (x2 - cl) * 256 / (cr - cl);
}

/// 像素 (x,y) 的阈值（整数级）：Tq＝各块平滑后阈值（1/16 级整数，行主序 nY×nX）；x、y 两向权重合并后两级取整
AT_HD int atTileFieldSample(const int* Tq, int perX, int nX, int nSx, int perY, int nY, int nSy, int stride, int x, int y) {
    int lx, rx, ax, ly, ry, ay;
    atAxisInterp(x, stride, perX, nX, nSx, lx, rx, ax);
    atAxisInterp(y, stride, perY, nY, nSy, ly, ry, ay);
    const int acc = (256 - ax) * ((256 - ay) * Tq[ly * nX + lx] + ay * Tq[ry * nX + lx])
                  + ax * ((256 - ay) * Tq[ly * nX + rx] + ay * Tq[ry * nX + rx]);
    return (((acc + 32768) >> 16) + 8) >> 4;
}

/// 余量缩放权重（定点 Q8，256＝不缩放）：cref ≤ 0 → 256；否则 w = clip((P99.9−P50)/cref, 0, 1)。整数除法
AT_HD int atMarginWeightQ8(int p50, int p999, int crefI) {
    if (crefI <= 0) return 256;
    const int d = (p999 - p50) * 256;
    if (d <= 0) return 0;
    return d / crefI > 256 ? 256 : d / crefI;
}

/// 取整到 1/16 级整数：floor(t·16 + 0.5)
AT_HD int atQuantize16(float t) { return (int)(t * 16.f + 0.5f); }

// ---------------------------------------------------------------------------
// 261206 实验·两尺度阈值：主机/设备共用纯函数（整数运算 → GPU 与 CPU 孪生逐位同）
//   小块：固定边长 cell 个样本、块界对齐 cell（直方图核一个线程块＝16 个采样 → cell 是 16 的倍数时一小块不跨线程块）；
//         末块吸收余数且不少于 16 个样本（不足则并入前一块）。小块块心/插值沿用 atTileCenter2/atAxisInterp（per＝cell）。
// ---------------------------------------------------------------------------
/// 小块数（一轴）：每块 cell 个样本；末块吸收余数且不少于 16（不足则并入前一块）；样本不足一块时＝1
AT_HD int atCellCount(int nSamples, int cell) {
    if (nSamples <= cell) return 1;
    int n = (nSamples + cell - 1) / cell;
    if (n > 1 && nSamples - (n - 1) * cell < kAtTileAlign) --n;
    return n;
}

/// 直方图线程块能否「就地」算出它所在小块的峰值（两尺度；块内一致）。三个条件缺一不可：
///   ① 就地模式（soloPeak≠0——小块边长恰为一个线程块的边长 16 个采样）；
///   ② 本线程块有样本落在图内（块首样本下标 < 样本数）——整块在图外的线程块（网格按 ceil 取整，末尾会有）若不排除，
///      会被下面的钳位归到末行/末列小块，对全零直方图算出峰值 0 就地写出，与真正负责该小块的线程块写同一地址（竞态）；
///      触发尺寸＝某轴像素数 n mod (16·stride) ∈ [1, stride/2]（stride 2 即 n ≡ 1 mod 32）。261206 代码审查发现；
///   ③ 该小块只含这一个线程块：非末行/末列恒成立；末行/末列须样本数恰为 16 的倍数（否则末块吸收余数、跨 2 个及以上线程块）。
/// cell=0（单尺度）恒 false、不做除法。
AT_HD bool atHistBlockIsSolo(int bx, int by, int nSx, int nSy, int cell, int ncX, int ncY, int soloPeak) {
    if (soloPeak == 0 || cell <= 0 || bx >= nSx || by >= nSy) return false;
    const int qx = bx / cell, qy = by / cell;
    const int cx = qx < ncX - 1 ? qx : ncX - 1;
    const int cy = qy < ncY - 1 ? qy : ncY - 1;
    return (cx < ncX - 1 || cx * kAtTileAlign + kAtTileAlign >= nSx)
        && (cy < ncY - 1 || cy * kAtTileAlign + kAtTileAlign >= nSy);
}

/// 降阈值门：显著（pk − p50c ≥ peakProminence）且不在更亮邻块的阴影里（pk ≥ nbMax − peakShadow；nbMax＝8 邻域最大峰值，
/// 图边外没有的邻块不参与）。两道门取 0 ＝ 只要不低于背景中位、且没有更亮的邻块就降（并非无条件降）。
AT_HD bool atCellLowers(int pk, int p50c, int nbMax, const AdaptiveThresholdParams& p) {
    return pk - p50c >= p.peakProminence && pk >= nbMax - p.peakShadow;
}

/// 大块上的量（分位或 1/16 级阈值；定义在块心）在小块 (tx,ty) 块心处的双线性取值：
///   块心像素＝atTileCenter2/2（半像素向下取整）→ 与逐像素取值同一 8 位权重 atAxisInterp → 加权和对 2^16 取整（保留输入单位）
AT_HD int atCellCenterStat(const int* stat, int tPerX, int tNX, int nSx, int tPerY, int tNY, int nSy, int stride,
                           int cell, int cNX, int cNY, int tx, int ty) {
    const int cx = atTileCenter2(tx, cell, cNX, nSx, stride) / 2;
    const int cy = atTileCenter2(ty, cell, cNY, nSy, stride) / 2;
    int lx, rx, ax, ly, ry, ay;
    atAxisInterp(cx, stride, tPerX, tNX, nSx, lx, rx, ax);
    atAxisInterp(cy, stride, tPerY, tNY, nSy, ly, ry, ay);
    const int acc = (256 - ax) * ((256 - ay) * stat[ly * tNX + lx] + ay * stat[ry * tNX + lx])
                  + ax * ((256 - ay) * stat[ly * tNX + rx] + ay * stat[ry * tNX + rx]);
    return (acc + 32768) >> 16;
}

/// 块内公式（1/16 级整数）：线峰项＝min(k·P99.9, cap)（浮点单步，同 atThresholdRaw）；
/// 背景项＝P50 + round(m·w)、P85 + round(m2·w)（m、m2 取 Q8 定点，全程整数）；再 max(·, tMin)。
/// crefI=0 时与现役公式同值（差 1/16 级量化）。
AT_HD int atTileThresholdQ(int p50, int p85, int p999, const AdaptiveThresholdParams& p, int crefI) {
    const int w8 = atMarginWeightQ8(p50, p999, crefI);
    const int mQ  = (int)(p.margin * 256.f + 0.5f);
    const int m2Q = (int)(p.marginHigh * 256.f + 0.5f);
    const int lo = (p50 + ((mQ * w8 + 32768) >> 16)) * 16;
    const int hi = (p85 + ((m2Q * w8 + 32768) >> 16)) * 16;
    float line = p.k * (float)p999;
    if (line > p.cap) line = p.cap;
    int t = atQuantize16(line);
    if (t < lo) t = lo;
    if (t < hi) t = hi;
    const int tMinQ = atQuantize16(p.tMin);
    if (t < tMinQ) t = tMinQ;
    return t;
}

// ---------------------------------------------------------------------------
// CPU 孪生（adaptive_threshold.cpp）：标定链 ScanThreshold 前端与测试用。
// 采样点、定点高斯、分位、公式与 GPU 例程完全同源 → 同一帧 T 逐位相同。
// ---------------------------------------------------------------------------
/// @param src   CV_8UC1 数据（行距 step 字节，step ≥ width）
/// @param state 跨帧 EMA 状态（α=1 时无状态）
AdaptiveThresholdStats computeAdaptiveThresholdHost(const uint8_t* src, int width, int height, int step,
                                                    const AdaptiveThresholdParams& p,
                                                    AdaptiveThresholdState& state);

/// 【261206 分块】一帧的分块阈值结果（CPU 孪生）
struct AdaptiveThresholdTiles {
    int nX = 1, nY = 1;              ///< 实际块数（块界对齐 16，可少于请求值）
    std::vector<int> Tq;             ///< 各块平滑后阈值（1/16 级整数，行主序 [ty·nX+tx]）
    std::vector<int> p50, p85, p999; ///< 各块分位（诊断/测试）

    /// 【261206 实验·两尺度】peakCell > 0 时填充（否则 cNX=cNY=0、各数组为空）。行主序 [cy·cNX+cx]
    int cNX = 0, cNY = 0;                    ///< 小块数
    std::vector<int> cpk;                    ///< 各小块峰值（peakPermille 分位，整数灰度）
    std::vector<int> cp50, cp85;             ///< 大块 P50/P85 插值到小块块心
    std::vector<int> ctc;                    ///< 大块平滑后阈值 Tq 插值到小块块心（1/16 级）＝不降阈值时的小块阈值
    std::vector<unsigned char> cuse;         ///< 各小块是否降阈值（1＝显著且不在阴影里）
    std::vector<int> craw;                   ///< 各小块本帧原始阈值（1/16 级，未平滑）：降 ? 现役公式(小块峰值) : ctc
    std::vector<int> cq;                     ///< 各小块平滑后阈值（1/16 级；逐像素阈值场的来源）
};

/// 【261206 分块】算出一帧各块阈值，并把逐像素阈值（整数级，钳到 255；width×height 行主序）写入 field。
/// 逐像素取值与 GPU 二值化核同一函数（atTileFieldSample）→ GPU 与本函数逐位同。
/// 1×1 时也能用，但算子与标定链在 1×1 时走 261201 的原路径（逐位等于现状）。
/// 【两尺度】peakCell > 0 时：各小块 pk＝小块峰值分位；显著且不在阴影里的小块阈值＝现役公式但线峰/w 用 pk，
/// 否则＝大块 Tq 插值到小块块心；各小块各自时域平滑；逐像素阈值取小块场（小块块心之间双线性）。
AdaptiveThresholdTiles computeAdaptiveThresholdFieldHost(const uint8_t* src, int width, int height, int step,
                                                          const AdaptiveThresholdParams& p, AdaptiveThresholdState& state,
                                                          int* field);

} // namespace calib
