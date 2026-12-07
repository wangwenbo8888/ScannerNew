#pragma once
// ============================================================================
// fc_tv_img_worker.h — 后台算「激光线主方向角」的单线程工作器（仅 T/V 管号诊断用）
//
// 261207：fc_tv_image.h 的方向角要全分辨率算（单线程约 5 ms/帧），而算子链线程的
// 帧周期只有 7.7 ms——放在链线程上同步算，诊断本身就会让链掉帧、把要测的丢帧现象
// 搅乱。所以交本工作器：
//   - 独立后台线程（入口可设低优先级），与链线程无关
//   - push 永不阻塞：只有一个待处理槽，忙时丢旧留新（链线程开销＝一次小锁＋引用计数）
//   - 零拷贝：只传图像视图（cv::Mat 头，不拥有数据）＋帧宿主（shared_ptr<const void>，
//     保活像素缓冲；宿主类型由调用方擦除——本头文件不依赖 EnhancedFrame）
//   - 析构＝停线程并 join（幂等；等手上这帧算完，最长约一帧耗时）
// 首次 push 才起线程；stop 之后再 push 是空操作。fn 抛出的异常在此吞掉（诊断件不
// 得影响产线）。
// ============================================================================
#include <opencv2/core.hpp>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>

namespace scr {
namespace fc {

/// 诊断工作器线程入口：低优先级（让路算子链）＋线程名（任务管理器可认）。
/// 实现在 fc_executor.cpp——Windows API 只在该文件包含（FiveChainAdapter.cpp 不能含
/// windows.h：其 `far` 空宏会吃掉既有同名 lambda）。
void setTvImgThreadProps() noexcept;

class TvImageWorker {
public:
    /// fn(idx, fid, roi)：在后台线程里对一帧的左图裁剪区算方向角并记日志
    using Fn = std::function<void(int, uint64_t, const cv::Mat&)>;
    /// onStart()：后台线程入口调用一次（设优先级／线程名；可为空）
    using OnStart = std::function<void()>;

    TvImageWorker(Fn fn, OnStart onStart = nullptr)
        : fn_(std::move(fn)), onStart_(std::move(onStart)) {}
    ~TvImageWorker() { stop(); }
    TvImageWorker(const TvImageWorker&) = delete;
    TvImageWorker& operator=(const TvImageWorker&) = delete;

    /// 提交一帧（永不阻塞；忙时丢旧留新）
    void push(int idx, uint64_t fid, std::shared_ptr<const void> host, const cv::Mat& roi) {
        {
            std::lock_guard<std::mutex> lk(m_);
            if (stop_) return;
            if (!thread_.joinable() && !startLocked()) return;   // 起不了线程＝诊断静默失效
            item_ = Item{idx, fid, std::move(host), roi};
        }
        cv_.notify_one();
    }

    /// 停止并 join（幂等）
    void stop() {
        {
            std::lock_guard<std::mutex> lk(m_);
            if (stop_) return;
            stop_ = true;
            item_ = Item{};
        }
        cv_.notify_all();
        if (thread_.joinable()) thread_.join();
    }

private:
    struct Item {
        int idx = -1;                          // -1＝空槽
        uint64_t fid = 0;
        std::shared_ptr<const void> host;      // 帧宿主（保活像素缓冲）
        cv::Mat roi;                           // 宿主内的图像视图（不拥有数据）
    };

    /// 调用方已持 m_
    bool startLocked() {
        try {
            thread_ = std::thread(&TvImageWorker::run, this);
            return true;
        } catch (...) {
            return false;
        }
    }

    void run() {
        if (onStart_) {
            try { onStart_(); } catch (...) {}
        }
        for (;;) {
            Item it;
            {
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [this] { return stop_ || item_.idx >= 0; });
                if (stop_) return;
                it = std::move(item_);
                item_ = Item{};
            }
            try { fn_(it.idx, it.fid, it.roi); } catch (...) {}
        }
    }

    Fn fn_;
    OnStart onStart_;
    std::mutex m_;
    std::condition_variable cv_;
    Item item_;                 // 待处理槽（m_ 保护）
    bool stop_ = false;         // m_ 保护
    std::thread thread_;        // 首次 push 时启动；stop 时 join
};

} // namespace fc
} // namespace scr
