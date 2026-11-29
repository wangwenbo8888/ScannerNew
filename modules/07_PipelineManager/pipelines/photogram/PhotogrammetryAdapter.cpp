// PhotogrammetryAdapter.cpp —— 实现见同名头注（261129 Task 9）
#include "pipelines/photogram/PhotogrammetryAdapter.h"

#include "photogram_detect.h"
#include "photogram_reconstruct.h"
#include "jmw_logging.h"

namespace Scanner::pipeline {

PhotogrammetryAdapter::PhotogrammetryAdapter(const Config& cfg) : cfg_(cfg) {
    // 缺省 no-op sink（未 configure 也能 run——单测/工具形态）
}

PhotogrammetryAdapter::~PhotogrammetryAdapter() {
    stop();
}

void PhotogrammetryAdapter::attachPhotoDir(std::string dir) {
    std::lock_guard<std::mutex> lk(mtx_);
    photoDir_ = std::move(dir);
}

void PhotogrammetryAdapter::setResultSink(ResultCb cb) {
    std::lock_guard<std::mutex> lk(mtx_);
    resultSink_ = std::move(cb);
}

void PhotogrammetryAdapter::setProgressSink(ProgressSink sink) {
    std::lock_guard<std::mutex> lk(mtx_);
    progressSink_ = std::move(sink);
}

void PhotogrammetryAdapter::setTestCoreFn(CoreFn fn) {
    std::lock_guard<std::mutex> lk(mtx_);
    testCore_ = std::move(fn);
}

Scanner::Result PhotogrammetryAdapter::configure(const PipelineDeps& deps) {
    std::lock_guard<std::mutex> lk(mtx_);
    // 内建 EventBusEventSink（bus 为空 → 全 no-op，安全）
    sink_ = std::make_unique<EventBusEventSink>(deps.eventBus);
    return Scanner::Result::ok("photogram adapter 已接线");
}

calib::PhotogramResult PhotogrammetryAdapter::runCore(const calib::PhotogramConfig& cfg,
                                                      const std::string& photoDir,
                                                      const ProgressCb& cb,
                                                      CancelToken& cancel) {
    // —— 3..55%：检测（逐图进度 + 回调侧取消 → PhotogramCancelled）——
    std::vector<calib::ImageObservation> coded, uncoded;
    calib::DetectSummary ds;
    if (cb) cb(3, "检测");
    try {
        ds = calib::photogramDetectDirectory(photoDir, cfg.detect, coded, uncoded,
                                             nullptr,
                                             [&](int done, int total, const std::string& name) {
                                                 if (cb)
                                                     cb(3 + 52 * done / std::max(total, 1),
                                                        "检测 " + name);
                                                 return !cancel.cancelled();
                                             });
    } catch (const calib::PhotogramCancelled&) {
        return calib::PhotogramResult{};   // converged=false —— 取消路径
    } catch (const std::exception& e) {
        JMW_LOG_ERROR("photogram", "检测失败: {}", e.what());
        throw;   // 编排层统一映射 1811
    }
    if (cancel.cancelled()) return calib::PhotogramResult{};
    JMW_LOG_INFO("photogram", "检测完成: {} 图 / 编码 {} / 未编码 {}",
                 ds.nImages, ds.nCoded, ds.nUncoded);

    // —— 58..95%：稠密重建（增量定向→种子网→指派→大网→定尺）——
    if (cb) cb(58, "重建（增量定向）");
    calib::PhotogramResult r = calib::photogramReconstructDense(
        coded, uncoded, cfg.scaleBars, cfg.reconstruct, cfg_.minTrackViews);
    if (cb) cb(95, "定尺");
    return r;
}

Scanner::Result PhotogrammetryAdapter::run(const std::string& photoDir,
                                           const ProgressCb& cb,
                                           CancelToken& cancel) {
    running_.store(true);
    auto guardRun = [this] { running_.store(false); };   // 全出口复位

    // —— 0..3%：配置装载（缺档回退认证缺省——photogram_config 语义）——
    if (cb) cb(1, "装载配置");
    calib::PhotogramConfig cfg;
    try {
        cfg = calib::loadPhotogramConfig(cfg_.configPath);
    } catch (const std::exception& e) {   // 防御：装载器契约不抛，双保险
        guardRun();
        return Scanner::Result::fail(-1811, std::string("配置装载异常: ") + e.what());
    }
    if (cfg.scaleBars.empty()) {
        guardRun();
        const std::string msg = "标尺注册表为空——定尺不可用（检查 " + cfg_.configPath + "）";
        if (sink_) sink_->report(Scanner::QualityFlag::Fault, kEvtPhotogramFail, msg);
        return Scanner::Result::fail(-1811, msg);
    }
    if (cancel.cancelled()) {
        guardRun();
        return Scanner::Result::fail(-1811, "已取消（配置段）");
    }

    // —— 3..95%：核心（检测+重建）——真链或测试钩子
    CoreFn core;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        core = testCore_;
    }
    calib::PhotogramResult r;
    try {
        r = core ? core(cfg, photoDir, cb, cancel)
                 : runCore(cfg, photoDir, cb, cancel);
    } catch (const std::exception& e) {
        guardRun();
        const std::string msg = std::string("重建异常: ") + e.what();
        if (sink_) sink_->report(Scanner::QualityFlag::Fault, kEvtPhotogramFail, msg);
        return Scanner::Result::fail(-1811, msg);
    }
    {
        std::lock_guard<std::mutex> lk(mtx_);
        last_ = std::move(r);
    }
    if (cancel.cancelled()) {
        guardRun();
        return Scanner::Result::fail(-1811, "已取消");
    }

    // —— 完成上报（1810 Normal / 1811 Fault）——
    const bool okRun = last_.converged;
    if (cb) cb(100, okRun ? "完成" : "未收敛");
    const std::string summary = "相机 " + std::to_string((int)last_.poses.size()) +
                                " / 点 " + std::to_string(last_.points.size()) +
                                " / rms " + std::to_string(last_.rms2dPx) + "px";
    if (sink_) {
        if (okRun)
            sink_->reportCompletion(Scanner::QualityFlag::Normal, kEvtPhotogramDone,
                                    "摄影测量完成: " + summary);
        else
            sink_->report(Scanner::QualityFlag::Fault, kEvtPhotogramFail,
                          "摄影测量未收敛（不成网/标尺点缺失）: " + summary);
    }
    ResultCb cbCopy;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        cbCopy = resultSink_;
    }
    if (cbCopy) cbCopy(last_);   // 完成回调（同线程串行；回调内禁止再调本对象）

    guardRun();
    return okRun ? Scanner::Result::ok("摄影测量完成: " + summary)
                 : Scanner::Result::fail(-1811, "摄影测量未收敛: " + summary);
}

const calib::PhotogramResult& PhotogrammetryAdapter::lastResult() const {
    return last_;
}

Scanner::Result PhotogrammetryAdapter::start() {
    if (running_.load()) return Scanner::Result::warning("已在运行");
    std::string dir;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        dir = photoDir_;
    }
    if (dir.empty())
        return Scanner::Result::fail(-1811, "未 attachPhotoDir——start 无输入");
    cancel_.reset();
    worker_ = std::thread([this, dir] { workerMain(); });
    return Scanner::Result::ok("摄影测量后台重建已启动");
}

void PhotogrammetryAdapter::stop() {
    cancel_.cancel();
    if (worker_.joinable()) worker_.join();
}

bool PhotogrammetryAdapter::isRunning() const {
    return running_.load();
}

void PhotogrammetryAdapter::workerMain() {
    std::string dir;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        dir = photoDir_;
    }
    // 后台进度出口：转发到装配期注册的 sink（worker 线程——UI 侧须 queued）
    const ProgressCb cb = [this](int percent, const std::string& stage) {
        ProgressSink sink;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            sink = progressSink_;
        }
        if (sink) sink(percent, stage);
    };
    const auto res = run(dir, cb, cancel_);
    if (!res.success)
        JMW_LOG_WARN("photogram", "后台重建未成功: {}", res.message);
}

}  // namespace Scanner::pipeline
