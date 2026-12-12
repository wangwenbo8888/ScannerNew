#pragma once
// ============================================================================
// laser_extract_zg.h — ZG 语义激光提取备选算子（runtime.extractor=zg 启用）
// 契约与 FlatCenterExtractor 同构（StegerResult/GroupMode/流亲和）；
// BUILD_CUDA=1 时走 CUDA 路径（laser_extract_zg_impl.cu），失败回退 CPU 核心，
// 否则 CPU 串行核心＋GpuMat 下载/上传适配（同步语义）。
// 【261126】CUDA 路径的「连成线」（解码成线＋断线重连＋平铺）在显卡上完成
// （laser_extract_zg_decode.cu，与处理器 DecodeChainsRaw 逐点逐位相同）；算子提供
// 与 flat_center 同名同义的「提交后不等」接口（ExecuteDeferred／FinishDeferred／
// GetDeviceCountPtr）。JMW_ZGDECODE=host → 原「回传＋处理器解码」路径（退路与对照）。
// 步骤槽位键恒为 "steger_fast"（harness 惯例——下游/报表零改动）。
// 输出缓冲：容量宽（kOutCap_）持久驻留——陈旧视图＝旧数据被覆写（族语义，
// 同 flat/steger），绝不悬垂；逐帧只写/传 [0,N) 区段。
// ============================================================================
#include <array>
#include <memory>
#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>
#include <opencv2/core/cuda.hpp>   // 成员 GpuMat 需全类型（steger_types.h 只前置声明）
#include "common/steger_types.h"
#include "common/scanner_api.h"
#include "common/version.h"

namespace calib {

struct SCANNER_API ZgLaserParams {
    double ratio = 1.0;    // 扫描带占比
    bool useMask = true;   // A1 掩膜门开关
    /// 平顶同亮计数上限（ZG 原版写死 6）。1..10（±5 窗最多数 10）；
    /// 本机右眼饱和平顶 8.7px 需 10（261121 诊断，plan Task 10 / 设计 §4 A6）
    int plateauMaxEq = 6;
    /// 【A7·宽饱和模式】饱和候选专用分支（默认 false＝ZG 原味；plan Task 11 /
    /// 设计 §4 A7）——右眼 8.4px 宽平顶中央空洞修复，本机定值 true
    bool wideSaturation = false;
    int deviceId = 0;
    // —— 【A8·261122 全参数暴露】16 个原写死常数键（plan Task 12，用户裁定
    /// 调试便利优先；默认＝ZG 原味/现行为）。与 zgex::ZgCoreParams 同名同
    /// 默认；两结构体字段顺序互不耦合——适配器以命名赋值逐字段透传
    /// （261122 审查修复：位置聚合曾仅靠注释保序）。
    int lowThreshold = 10;       // 粗找亮度门（bestV>值；0..∞）
    int blurWidth = 0;           // 支配门/留白半径；0=按图宽自动档，否则 [3,30]
    int marginFloor = 10;        // 上下留白保底 max(值,(1−ratio)h/2)；≥1
    int satPlateauCap = 12;      // 【宽饱和】实测平顶每侧计数上限 [3,24]（超限弃）
    int satShoulderDist = 2;     // 【宽饱和】肩门越沿距离 px [1,8]
    int satShoulderGate = 15;    // 【宽饱和】肩门门值 [1,60]
    int satDedupDx = 1;          // 【宽饱和】同排去重阈 |Δax|≤值弃 [0,10]；0=不去重
    int reconnectWindow = 6;     // 断线重连窗口行数 [1,20]（end=min(尾+值,h−值−1)）
    std::array<int, 6> reconnectGapLadder = {7, 7, 5, 5, 4, 3};  // 行距分级横距门，6 元各 [1,50]
    double reconnectCosGate = 0.9659;  // 重连方向余弦门 (0,1]
    int linkDx = 4;              // 连链横距门 |dx|<值 [1,20]
    int minChainPoints = 4;      // 成线最短点数 [2,8]（线头代数=值−1；保留≥值；重连资格>值）
    int satScanLimit = 3;        // 亚像素饱和清点每侧上限 [0,8]；0=不清
    int fitWindow = 4;           // 拟合窗每侧样本数 [4,6]（>4 无行为差异——15 抽头只消费 ±4）
    double decayFactor = 0.8;    // 亚像素单调压制系数 (0,1]（(内+1)×值 取整）
    int maxCapacity = 250000;    // 候选容量 [10000,1000000]＋线头/保险丝/输出缓冲联动
    void validate() const;   // deviceId<0 / plateauMaxEq∉[1,10] / A8 各键出界 → std::invalid_argument（ratio 由 ScanMargin 兜底夹取）
    nlohmann::json toJson() const;
    static ZgLaserParams fromJson(const nlohmann::json& j);
};

class SCANNER_API ZgLaserExtractor {
public:
    static constexpr const char* kLogTag = "10-ZgLaserExtractor";
    /// 【A8·261122】输出容量随 maxCapacity 键（默认 250000＝原版 kOutCap）。
    /// 原 static constexpr kOutCap 改实例成员 kOutCap_（构造/SetParams 取
    /// params.maxCapacity）；本常量留作默认值引用。
    static constexpr int kDefaultCap = 250000;
    explicit ZgLaserExtractor(const ZgLaserParams& params = {});
    ~ZgLaserExtractor();   // 转出线定义（pImpl_ 不完整类型需 .cpp 处完整化）
    ZgLaserExtractor(const ZgLaserExtractor&) = delete;
    ZgLaserExtractor& operator=(const ZgLaserExtractor&) = delete;

    /// Flat=CV_8UC1 掩膜；ByLabel 不支持（success=false）
    StegerResult Execute(const cv::cuda::GpuMat& d_grayImage,
                         const cv::cuda::GpuMat& d_mask,
                         cv::cuda::Stream& stream, GroupMode groupMode);
    StegerResult Execute(const cv::cuda::GpuMat& d_grayImage,
                         const cv::cuda::GpuMat& d_mask,
                         cv::cuda::Stream& stream);   // = Flat

    void Destroy();                       // 释放下载/上传缓冲
    void Warmup(int rows, int cols);      // 预分配 host/device 缓冲
    void SetParams(const ZgLaserParams& params);
    const ZgLaserParams& GetParams() const;
    void SetCollectHostPoints(bool collect);   // true 时填 r.centerPoints[0]

    // —— 【261126】提交后不等（与 flat_center 同名同义）——
    /// 能否走延迟路：显卡路径可用（未禁用）且 JMW_ZGDECODE 不是 host。
    bool DeferredAvailable() const;
    /// 提交全部显卡工作（K1~K5＋链解码 D1~D5＋回传块回传入队），**不做同步等待**。
    /// 返回提交级壳：success=true、点数未知（−1）、容量宽视图。调用方在同一条流上
    /// 同步后再调 FinishDeferred 补齐 [0,N) 视图与计数。
    /// 不能不等时（无显卡／JMW_ZGDECODE=host／提交失败）退回同步的 Execute，
    /// 结果已完成——随后的 FinishDeferred 空转。
    StegerResult ExecuteDeferred(const cv::cuda::GpuMat& d_grayImage,
                                 const cv::cuda::GpuMat& d_mask,
                                 cv::cuda::Stream& stream);
    /// 收尾：读已回传的回传块（调用方须先同步流），重建 [0,N) 视图，填点数、
    /// 线数、质量标志与消息。对已完成的「已完成」结果空转。
    void FinishDeferred(StegerResult& result);
    /// 设备侧「最终点数」地址——供下游延迟提交作有效点数界（未分配时为 nullptr）
    const int* GetDeviceCountPtr() const;

private:
    ZgLaserParams params_;
    int kOutCap_ = kDefaultCap;   // 可变配置态：随 maxCapacity（构造/SetParams 更新）。k 前缀仅为与旧 constexpr 的差异连续性保留
    bool collectHost_ = false;
    bool deferredPending_ = false;   // 最近一次 ExecuteDeferred 已提交、尚未收尾
    cv::Mat hGray_, hMask_;
    cv::Mat hPts_, hIds_;
    cv::cuda::GpuMat dPts_, dIds_;
    // 【CUDA 管线】BUILD_CUDA=1 时为五内核管线状态（laser_extract_zg_pimpl.h），
    // 否则空壳（flat_center 同款 pImpl 模式）；不影响以上公开契约
    struct Impl;
    std::unique_ptr<Impl> pImpl_;
};

OperatorInfo getZgLaserInfo();

}  // namespace calib
