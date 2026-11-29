// ============================================================================
// PhotogrammetryAdapter.h — 摄影测量后台重建流水线对象（261129 Task 9）
// ============================================================================
// 组合 09 算子族（photogram_config/photogram_detect/photogram_reconstruct）：
//   run(照片目录, 进度, 取消) → 装载 config/photogrammetry.json → 检测（3..55%，
//   逐图进度+中止）→ 稠密重建（58%..95%，认证节奏；阶段间检查取消）→ 定尺。
//
// 会话/线程/进度模式照抄 CalibComputePipeline（不引业务）：
//   start()：后台线程对 attachPhotoDir() 注入的目录执行 run（异步）；
//   stop() ：cancel + join 后台线程；
//   isRunning()：run/start 执行中标志。
//
// 完成上报：PipelineEventSink（configure 接线 EventBus → 内建
// EventBusEventSink）；事件码 1810 摄影测量完成（Normal/Degraded 按
// converged/rms）/ 1811 失败（Fault）。结果经 setResultSink 回调透出
// （app 注册进仓库/显示——Task 10/11 挂点）。
//
// TestHooks：核心（检测+重建）可整体注入（假核心验证编排/进度/取消/事件，
// 不跑真链——CalibComputePipeline 假链模式同款语义）。
#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "photogram_config.h"                            // 09 摄影测量算子族
#include "photogram_types.h"
#include "pipelines/IPipelineObject.h"
#include "pipelines/PipelineDeps.h"
#include "pipelines/PipelineEventSink.h"
#include "pipelines/calibcompute/CalibComputeTypes.h"   // ProgressCb/CancelToken

namespace Scanner::pipeline {

class PhotogrammetryAdapter : public IPipelineObject {
public:
    /// 完成回调（结果只读透出；回调内不得再调本对象——同线程串行）
    using ResultCb = std::function<void(const calib::PhotogramResult&)>;
    /// 进度出口（后台 start() 路径的进度回调；worker 线程调用——UI 侧须 queued）
    using ProgressSink = std::function<void(int percent, const std::string& stage)>;
    /// 核心钩子（测试注入）：替换「检测+重建」计算体；编排（配置/进度映射/
    /// 事件上报/结果回调）保留在适配层——假核心也能走完 1810/回调链
    using CoreFn = std::function<calib::PhotogramResult(
        const calib::PhotogramConfig&, const std::string& photoDir,
        const ProgressCb& cb, CancelToken& cancel)>;

    struct Config {
        std::string configPath = "config/photogrammetry.json";  // 相对 exe 工作目录
        int minTrackViews = 6;    // 稠密指派保留门（认证缺省）
    };

    explicit PhotogrammetryAdapter(const Config& cfg = {});
    ~PhotogrammetryAdapter() override;

    PhotogrammetryAdapter(const PhotogrammetryAdapter&) = delete;
    PhotogrammetryAdapter& operator=(const PhotogrammetryAdapter&) = delete;

    // —— 装配期（start 前调用）——
    void attachPhotoDir(std::string dir);   // start() 异步 run 的输入
    void setResultSink(ResultCb cb);        // 完成回调（app 注册仓库/显示）
    void setProgressSink(ProgressSink sink);  // 后台进度出口（worker 线程调用）

    // IPipelineObject：注入依赖（只接线不拥有）——eventBus（内建
    // EventBusEventSink：1810 完成/1811 失败上报）
    Scanner::Result configure(const PipelineDeps& deps) override;

    // 阻塞批算（检测→重建→定尺；cancel 贯穿检测逐图与阶段边界）
    Scanner::Result run(const std::string& photoDir,
                        const ProgressCb& cb,
                        CancelToken& cancel);

    // 上一次 run 的结果（未 run 过为空壳 converged=false）
    const calib::PhotogramResult& lastResult() const;

    // —— IPipelineObject 适配（内部即后台 run/置停，见文件头语义注明）——
    Scanner::Result start() override;
    void stop() override;
    bool isRunning() const override;

    // 测试注入（空钩子 → 真核心：检测+重建）
    void setTestCoreFn(CoreFn fn);

    // 事件码（07 统一出口契约；1800/1801 为 B 标定占用，摄影测量用 181x 段）
    static constexpr int32_t kEvtPhotogramDone = 1810;
    static constexpr int32_t kEvtPhotogramFail = 1811;

private:
    void workerMain();   // start() 的后台线程体
    // 真核心：检测（3..55% 逐图进度+中止）→ 稠密重建（58%..95%）
    calib::PhotogramResult runCore(const calib::PhotogramConfig& cfg,
                                   const std::string& photoDir,
                                   const ProgressCb& cb,
                                   CancelToken& cancel);

    Config cfg_;
    std::mutex mtx_;                              // 装配期字段保护
    std::string photoDir_;
    ResultCb resultSink_;
    ProgressSink progressSink_;                    // 后台进度出口（worker 调用）
    CoreFn testCore_;                             // 测试钩子（空 → 真核心）
    std::unique_ptr<PipelineEventSink> sink_;     // configure 接线；缺省直连 no-op
    calib::PhotogramResult last_;                 // 上次 run 结果（run 线程写）

    std::thread worker_;
    std::atomic<bool> running_{false};
    CancelToken cancel_;                          // start/stop 生命周期持有
};

}  // namespace Scanner::pipeline
