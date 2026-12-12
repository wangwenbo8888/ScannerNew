#pragma once
// ============================================================================
// zg_extract_core.h — ZG 语义激光提取核心（LaserExtractGPU_v140u 1.0.2.0 复现件
// 移植＋实用备胎适配）。CPU 串行纯函数，无 GPU/无 OpenCV 依赖。
// 移植源（只读）：prodline_benchmark/ZG/operator_porting/laser_line_extract_gpu
// 适配点（设计 §4）：A1 掩膜门、A3 重连选择改"窗口内行距最近者"（去重复段怪癖）
// ============================================================================
#include <array>
#include <cstdint>
#include <utility>
#include <vector>

namespace calib {
namespace zgex {

/// 8B 点记录：w0 = y | (child+1)<<12（连链三段编码前两段，同原版）
///
/// 打包契约（与原版 PointRec 一致，I2 登记）：
///   - w0 低 12 位 = y        → 图像高必须 < 4096
///   - w1 低 12 位 = x        → 图像宽必须 < 4096
///   - w1 位 12    = claimed  → x 必须保持 ≤ 4095，否则 claimed() 误读
///   - w0 位 12..31 = child+1（20 位字段）→ 容纳 25 万候选容量上限绰绰有余
/// SearchCandidate 入口有 assert(h<4096 && w<4096) 防线：assert 仅 Debug
/// 生效，Release（NDEBUG）下编译消失——保持原版静默行为（原版无检查）。
struct ZgPointRec {
    uint32_t w0 = 0;
    uint32_t w1 = 0;   // x | claimed<<12（亚像素不打包——core 侧用并行数组 subX）
    int y() const { return int(w0 & 0xFFFu); }
    int child() const {  // 链指针，-1=无下家
        const uint32_t c = (w0 >> 12) & 0xFFFFFu;
        return c == 0 ? -1 : int(c) - 1;
    }
    int x() const { return int(w1 & 0xFFFu); }
    bool claimed() const { return (w1 & 0x1000u) != 0; }
};

struct ZgCoreParams {
    double ratio = 1.0;    // 扫描带占比（1=全幅除上下各 marginFloor 行〔默认 10〕）
    bool useMask = true;   // A1：候选峰须落在激光掩膜内
    int deviceId = 0;      // 契约兼容（core 不用）
    /// 平顶同亮计数上限（右相机宽饱和平顶 8.7px 需 ~10；默认 6＝ZG 原味）
    /// —— ZG 原版写死 6；诊断见 plan Task 10（261121）。宽度门 eqL+eqR ≥
    /// 本值弃点；bal 门（eqL-eqR ∈ {0,1}）不受本参数影响。有效域 [1,10]
    /// （±5 同亮窗最多数 10），SearchCandidate 入口夹取（core 无异常）。
    int plateauMaxEq = 6;
    /// 【A7·宽饱和模式】饱和候选（bestV==255）专用分支开关（plan Task 11，
    /// 261121）：实测平顶重锚中心 ax=bestX+(pr-pl)/2（每侧平顶计数上限 12，
    /// 超限＝大白斑弃点）、bal 门以 ax 重算（口径不变）、肩门改探实际平顶
    /// 沿外 2px（门值仍 15，出界侧判失败）、同排饱和锚点去重（横距>1 才收）、
    /// 掩膜门改在 ax 判。宽度门（plateauMaxEq）不消费于饱和分支（由 12 上
    /// 限的实测平顶门取代）。默认 false＝ZG 原味逐位零变化。
    /// 【A7·末位成员】聚合顺序初始化 {ratio,useMask,deviceId,plateauMaxEq,
    /// wideSaturation}——A6 前的旧四字段初始化列仍合法（本字段缺省 false）。
    bool wideSaturation = false;
    // —— 【A8·261122 全参数暴露】审计出的 16 个原写死常数键（plan Task 12；
    /// 用户裁定调试便利优先）。默认值＝ZG 原味/现行为常数——默认路径数值零
    /// 变化（钉子：AllDefaultsZeroChange）。core 仅两处防御夹取：plateauMaxEq
    /// 夹 [1,10]（SearchCandidate，A6 口径）与 fitWindow 夹 ≤6（FitSubCenter，
    /// Lv[7]/Rv[7] 溢出守卫——适配器 validate 已拦，此处仅兜底）；其余键 core
    /// 不夹（适配器 ZgLaserParams::validate 硬拒；core 优雅降级口径同 ratio）。
    /// 【聚合顺序】{ratio,useMask,deviceId,plateauMaxEq,wideSaturation,
    /// lowThreshold,blurWidth,marginFloor,satPlateauCap,satShoulderDist,
    /// satShoulderGate,satDedupDx,reconnectWindow,reconnectGapLadder,
    /// reconnectCosGate,linkDx,minChainPoints,satScanLimit,fitWindow,
    /// decayFactor,maxCapacity}——本注释只记录结构体的位置初始化序（既有
    /// 测试旧式四字段聚合列 {ratio,useMask,deviceId,plateauMaxEq} 依赖前
    /// 四位）；适配器经命名赋值透传，不依赖本顺序（261122 审查解耦）。
    /// 粗找亮度门：格内峰值 bestV>值才收（原版写死 10）
    int lowThreshold = 10;
    /// 支配门/边界留白半径：0=按图宽自动档 BlurWidthFor（<=1280→6，
    /// <=2050→11，否则 15；原版写死自动档）；>0 显式覆盖（适配器限 3..30）
    int blurWidth = 0;
    /// 上下扫描留白保底：margin = max(值,(1−ratio)·h/2)；NaN ratio → 值
    /// （原版写死 10；语义见 ScanMargin R9-1 注释）
    int marginFloor = 10;
    /// 【宽饱和】实测平顶每侧连续 255 计数上限，到限且之外仍 255＝大白斑弃
    /// （原版写死 12；A7 饱和分支专用，宽度门不消费）
    int satPlateauCap = 12;
    /// 【宽饱和】肩门越沿距离 px：探测点＝平顶沿外该距离（原版写死 2）
    int satShoulderDist = 2;
    /// 【宽饱和】肩门门值：bestV−shoulder ≥ 值（原版写死 15）
    int satShoulderGate = 15;
    /// 【宽饱和】同排饱和锚点去重阈：|Δax| ≤ 值弃；0＝不去重（每个候选都收；
    /// 原版写死 1）
    int satDedupDx = 1;
    /// 断线重连窗口行数：end = min(尾行+值, h−值−1)（原版写死 6）
    int reconnectWindow = 6;
    /// 重连行距 d=1..6 分级横距门 T[d−1]（原版写死 {7,7,5,5,4,3}；窗口 >6 时
    /// d 钳 6 查末档）
    std::array<int, 6> reconnectGapLadder = {7, 7, 5, 5, 4, 3};
    /// 重连方向余弦门：(double)cos > 值（d>4 或 gap>4 时查；原版写死 0.9659）
    double reconnectCosGate = 0.9659;
    /// 连链横距门：下一行接班人 |dx| < 值（原版写死 4）
    int linkDx = 4;
    /// 成线最短点数：线头代数＝值−1（未认领＋值−1 级子链接）；解码保留
    /// ≥值；重连资格 >值（原版写死 4）
    int minChainPoints = 4;
    /// 亚像素饱和清点每侧连续 255 上限：0＝不清（pl=pr=0；原版写死 3）
    int satScanLimit = 3;
    /// 亚像素拟合窗每侧样本数（原版写死 4；>4 无行为差异——15 抽头 ±7 网格
    /// 只消费 |j|≤4，第 5/6 抽头从不被读）
    int fitWindow = 4;
    /// 亚像素单调压制系数：(内邻+1)×值 取整替换（原版写死 0.8）
    double decayFactor = 0.8;
    /// 候选容量：SearchCandidate 截断上限；线头上限＝min(100000,值)；链行走
    /// 保险丝＝max(300000,值+50000)；适配器输出缓冲容量（kOutCap_）联动
    /// （原版写死 250000；20 位 child 字段上限 1,048,575）
    int maxCapacity = 250000;
};

/// 弃点记账（报告用；六门口径对齐 flat_center 的 drop 语义）
struct ZgDropStats {
    int pos = 0, bright = 0, dominance = 0, plateau = 0, shoulder = 0, mask = 0;
    int total() const { return pos + bright + dominance + plateau + shoulder + mask; }
};

/// 平铺输出点（与下游消费的 Point2f 同布局：x＝float(亚像素)，y＝float(行)）。
struct ZgOutPoint {
    float x = 0.f;
    float y = 0.f;
};

/// 解码后线组的平铺：按线的先后、线内按点的先后顺次输出，最多 cap 个点。
/// 返回是否因容量截断。算子收尾与显卡解码的对拍参照共用这一份规则。
bool FlattenLines(const std::vector<std::vector<std::pair<int, double>>>& lines,
                  size_t cap, std::vector<ZgOutPoint>& out);

int BlurWidthFor(int w);
/// 【A8】floor 参数＝留白保底（默认 10＝ZG 原味）；NaN ratio → floor。
int ScanMargin(int h, double ratio, int floor = 10);

struct ZgCandidates {
    std::vector<ZgPointRec> pts;
    std::vector<uint32_t> maskIdx;   // [row*cw+cell] = idx+1（0=空格）
    int cw = 0;
};

/// 阶段二：逐行 3 列格粗找候选（六门＋A1 掩膜门）。
/// gray/mask 均为连续行内存（步长 stride/maskStride）；mask 可为 nullptr（=纯灰度）
ZgCandidates SearchCandidate(const uint8_t* gray, int w, int h, size_t stride,
                             const uint8_t* mask, size_t maskStride,
                             const ZgCoreParams& p, ZgDropStats& drops);

/// 阶段三：逐点找下一行接班人（同格→左格→右格，横距<linkDx〔默认 4〕；
/// 认领竞争失败即止）。前置（M6）：w 必须与 SearchCandidate 所用的 w 相同
/// ——cw 由 w 重算，c.maskIdx 的列数与它耦合。
void ConnectNbr(ZgCandidates& c, int w, int h,
                const ZgCoreParams& p = ZgCoreParams());
/// 阶段四：链头＝未被认领＋（minChainPoints−1）代有下家（链≥minChainPoints
/// 点，默认 4＝三代）；上限 min(100000, maxCapacity)
std::vector<int> GetLineHeads(const ZgCandidates& c,
                              const ZgCoreParams& p = ZgCoreParams());
/// 阶段五：log 域抛物线顶点亚像素（1/3 像素 15 抽头＋位技巧 ln＋饱和补偿）。
/// 结果写 subX[k]（= 峰列 + 亚像素偏移；不走原版 milli 打包口径）。
/// 【A8】饱和清点上限 satScanLimit／拟合窗宽 fitWindow／单调压制系数
/// decayFactor 参数化（默认 3/4/0.8＝原常数）。
/// 前置（M6）：subX 须预扩至 ≥ pts.size()（本函数不 resize；长度不足时只
/// 精修前 min(pts,subX) 段）。
void FitSubCenter(const uint8_t* gray, int w, int h, size_t stride,
                  const std::vector<ZgPointRec>& pts, std::vector<double>& subX,
                  const ZgCoreParams& p = ZgCoreParams());
/// 阶段六＋七：沿链解码成线（≥minChainPoints 保留）＋断线重连（窗口
/// reconnectWindow、分级横距门 reconnectGapLadder、方向余弦门
/// reconnectCosGate）。
/// A3 适配：窗口内全部合格候选取【行距最近者】唯一接线——被吞段清空，
/// 不保留原版"覆盖甩尾"重复段（设计 §4 A3）。
std::vector<std::vector<std::pair<int, double>>> DecodeChains(
    const ZgCandidates& c, const std::vector<int>& heads, int h,
    const std::vector<double>& subX, const ZgCoreParams& p = ZgCoreParams());

/// 【性能】DecodeChains 零拷贝入口：pts/heads/subX 以裸指针传入——GPU 路径
/// 直接喂 pinned D2H 缓冲（h_pts_ 的 uint2 与 ZgPointRec 同 8B 布局，经
/// reinterpret_cast 传入），免逐帧 vector 拷贝/分配。链解码只读 w0
/// （y()/child()），w1 不消费。语义与 DecodeChains 逐位一致（后者委托本入口）。
std::vector<std::vector<std::pair<int, double>>> DecodeChainsRaw(
    const ZgPointRec* pts, size_t nPts, const int* heads, size_t nHeads,
    int h, const double* subX, const ZgCoreParams& p = ZgCoreParams());

/// 全链编排：五阶段顺序执行（SearchCandidate→ConnectNbr→GetLineHeads→
/// FitSubCenter→DecodeChains）。0 条线时 lines 为空、drops 照填。
std::vector<std::vector<std::pair<int, double>>> ExtractLaserCore(
    const uint8_t* gray, int w, int h, size_t stride,
    const uint8_t* mask, size_t maskStride,
    const ZgCoreParams& p, ZgDropStats& drops);

} }  // namespace calib::zgex
