// 261128 同步自沙盒 sandbox/sandbox_client_calib（新标准板/PnP 消歧/单判据容差真机验证版）
// ——仅 include 路径与命名空间适配；算法与沙盒逐字一致
// client_capture_session.h -- 采集编排核心（真机采集工具 B3：纯逻辑，无 Qt/设备依赖）
//
// 职责：消费 (CaptureFrame, lightPhase) 帧流，驱动 站位门控 → 连续稳定截获 →
//   六态帧组落盘 的完整状态机。gui_capture.cpp＝薄壳（widgets ↔ session）；
//   tests/m12 不经 QWidget 直接测本类（AI 自测口径——真机禁 AI 代劳）。
//
// 状态机（设计 v2 §2/§4）：
//   Guiding   相位0帧逐帧 gateStation（vs 当前站目标）→ onGate 上报（三表盘/提示行）
//             → StationAcceptor.feed(ok && inTol)——连续 need 帧达标触发
//   Capturing 触发帧本身即 p0（落槽 0）＋随后 p1..p5 逐相位落槽；下一个相位0帧
//             （wrap）＝本站六态组闭合 → 落盘 station_XX/ → 推进站位 → 回 Guiding
//             （wrap 帧属上一循环的 p0，但它同样是一张标记帧——261202 起推进站位后
//             立即用它对【新站】做首帧门控：下一站首个读数不再多等一个完整周期；
//             acceptor 已 reset，该帧最多记 1 次达标，不会单独触发截获）
//   Done      全部站位完成 → onSummary（manifest 收口）
//
// 落盘契约（设计 v2 §4；任务书 B3）：
//   <outDir>/capture.json —— manifest（板/站位表/K0/设备/模式/时间/已采清单）
//   <outDir>/station_XX/（XX＝站位 id 两位零填）：
//     p0_marker_L.png p0_marker_R.png
//     p1_T_L.png p1_T_R.png  p2_V_*  p3_D_*  p4_C_*  p5_E_*（T左斜/V右斜/D精细/C深孔/E中竖）
//     pose_target.json  pose_measured.json  temp.txt
//
// 线程纪律：单帧流串行喂入（StationAcceptor 同口径）。GUI 侧调用点＝UI 线程
//   （FrameRelay 已把 SDK 线程回调排队投递）；回放侧＝QTimer tick（同 UI 线程）。
//
// 依赖红线：station_gate（B2）＋ClientCaptureFrame（仅数据形状；app 装配层转填 hal::StereoFrame）＋
//   renderer 类型；实现用 OpenCV imgcodecs + nlohmann + std::filesystem——无 Qt。
#pragma once
#include "calibration/client/client_calib_types.h"
// 261128 帧数据形状：主仓 hal::StereoFrame 由 app 装配层转填（本头不依赖设备层）
#include "calibration/client/station_gate.h"   // StationTarget / GateReading / StationAcceptor

#include <opencv2/imgcodecs.hpp>   // AsyncPngWriter::run 的 cv::imwrite

#include <array>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <vector>

namespace Scanner {
namespace calibration {

// 帧数据形状（app 装配层把 hal::StereoFrame 的图像/帧温转填；Mat 为引用计数共享）
struct ClientCaptureFrame {
    cv::Mat leftGray;
    cv::Mat rightGray;
    double tempC = -1.0;     // -1=未收到温度帧
};

// ---------------------------------------------------------------------------
// AsyncPngWriter -- 调试帧异步落盘（261122：PNG 编码写盘 ~10-30ms 从 UI 线程卸载
// 到后台；积压 >64 帧即丢弃——存盘是调试功能，丢帧不伤采集）。
// ---------------------------------------------------------------------------
class AsyncPngWriter {
public:
    ~AsyncPngWriter() { stop(); }
    void enqueue(const std::string& path, const cv::Mat& img) {
        if (img.empty()) return;
        {
            std::lock_guard<std::mutex> lk(m_);
            if (stopping_ || q_.size() >= 64) return;
            q_.push({path, img.clone()});
        }
        cv_.notify_one();
        if (!th_.joinable()) th_ = std::thread([this] { run(); });
    }
    void stop() {
        {
            std::lock_guard<std::mutex> lk(m_);
            stopping_ = true;
        }
        cv_.notify_all();
        if (th_.joinable()) th_.join();
    }
private:
    struct Item { std::string path; cv::Mat img; };
    void run() {
        for (;;) {
            Item it;
            {
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [&] { return stopping_ || !q_.empty(); });
                if (q_.empty()) return;   // stopping 且队列空＝收工
                it = std::move(q_.front());
                q_.pop();
            }
            cv::imwrite(it.path, it.img);
        }
    }
    std::queue<Item> q_;
    std::mutex m_;
    std::condition_variable cv_;
    std::thread th_;
    bool stopping_ = false;
};

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// AsyncTaskQueue -- 顺序后台任务队列（不丢）。261128：站帧组落盘移出 UI 线程——
// 原 saveStation 在 UI 线程同步 imwrite 12 张 1688×1400 PNG，实测每站阻塞
// 230~295ms（capture_20261128_130722 全 25 站）＝「换姿态时界面卡一下」。站数据
// 不可丢，与 AsyncPngWriter（调试帧，满 64 丢新）分列；stop()＝排空后收口。
// ---------------------------------------------------------------------------
class AsyncTaskQueue {
public:
    ~AsyncTaskQueue() { stop(); }
    void enqueue(std::function<void()> task) {
        {
            std::lock_guard<std::mutex> lk(m_);
            if (stopping_) return;
            q_.push(std::move(task));
        }
        cv_.notify_one();
        if (!th_.joinable()) th_ = std::thread([this] { run(); });
    }
    // 等队列排空且当前任务结束（UI 线程调：启动计算前保证站数据已落盘）
    void waitIdle() {
        std::unique_lock<std::mutex> lk(m_);
        doneCv_.wait(lk, [this] { return q_.empty() && !busy_; });
    }
    void stop() {
        {
            std::lock_guard<std::mutex> lk(m_);
            stopping_ = true;
        }
        cv_.notify_all();
        if (th_.joinable()) th_.join();
    }
private:
    void run() {
        for (;;) {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [&] { return stopping_ || !q_.empty(); });
                if (q_.empty()) { busy_ = false; doneCv_.notify_all(); return; }   // stopping 且已排空
                task = std::move(q_.front());
                q_.pop();
                busy_ = true;
            }
            task();
            {
                std::lock_guard<std::mutex> lk(m_);
                busy_ = false;
            }
            doneCv_.notify_all();
        }
    }
    std::queue<std::function<void()>> q_;
    std::mutex m_;
    std::condition_variable cv_;
    std::condition_variable doneCv_;
    std::thread th_;
    bool stopping_ = false;
    bool busy_ = false;
};

// manifest 的设备/模式信息（GUI 启动时注入）
struct ClientSessionInfo {
    std::string mode;                       // "live" | "replay"
    std::string device;                     // live: "COM5@115200 camL=0 camR=1"；replay: "replay:<脚本名>"
    std::string stationsKind;               // rigel24 | t25
    std::string boardJson;                  // 板 json 路径
    std::string intrinsicsJson;             // 内参 json 路径
    std::vector<std::string> skippedNotes;  // buildStations 剔除备注（存档备查）
};

struct ClientCaptureSessionConfig {
    std::vector<scal::StationTarget> stations;   // buildStations 产物（保留表）
    scal::BoardSpec spec;               // 板定义（--board）
    scal::CameraIntrinsics K0;          // 左相机初始内参（门控 PnP）
    // 261122 方案 B：校正口径上下文（Q/Cmid）——门控角度距离的基准（缺省退化左相机口径）
    scal::RectCtx rect;
    // 261122 B5：右相机初始内参（manifest K0R——计算侧板门控 per-camera K0 消费）。
    // hasK0R=false（缺省）时 manifest 不写 K0R，装载侧回退左右共用（旧会话兼容）。
    scal::CameraIntrinsics K0R;
    bool hasK0R = false;
    std::string outDir;                          // 会话目录（须不存在或为空）
    ClientSessionInfo info;
    int acceptorNeed = 3;                        // 连续稳定帧数
    int phaseCount = 6;                          // 261128 灯序相位数（主仓 08 五态＝5；沙盒六态＝6）
    bool saveGateDebugFrames = false;            // 门控帧全量落盘＋逐帧打印（沙盒脱机排障用；产品缺省关）
};

class ClientCaptureSession {
public:
    enum class State { Guiding, Capturing, Done };

    explicit ClientCaptureSession(ClientCaptureSessionConfig cfg);
    ~ClientCaptureSession();   // 261122：等待异步 PNG 写线程收口

    // 喂一帧。lightPhase＝帧的六态相位（0 补光/1..5 激光管；-1 非灯序帧——忽略）。
    void feed(const ClientCaptureFrame& f, int lightPhase);

    // 261128 异常中止「截获中」帧组（通信中断等——灯态已不可信，已落槽帧作废）：
    // 丢弃槽位、连续达标计数清零、回 Guiding，本站重新引导。非 Capturing 态为空操作。
    // 返回 true＝确有帧组被中止。线程纪律同 feed（UI 线程串行调用）。
    bool abortCapture(const std::string& reason);

    // —— 观测（GUI 状态行/测试断言用） ——
    State state() const { return state_; }
    int stationIndex() const { return idx_; }        // 当前站（0 起；Done 时＝站数）
    int capturedCount() const { return (int)records_.size(); }
    int totalStations() const { return (int)cfg_.stations.size(); }
    bool allDone() const { return state_ == State::Done; }
    const scal::StationTarget& currentStation() const;   // Done 时未定义（调用方自查）
    // 261128 板定义/锚数访问（GUI 锚点面板按实际锚数建格——新板 4 锚）
    const scal::BoardSpec& spec() const { return cfg_.spec; }
    int anchorCount() const { return cfg_.spec.anchorCount(); }

    // —— UI/测试钩子（首帧前装好；回调在 feed 调用线程执行——GUI 侧即 UI 线程） ——
    std::function<void(const scal::GateReading&)> onGate;      // Guiding 态每个相位0帧
    // 261128 标记帧回调（UI 实时显示用）：每个通过过渡帧甄别的相位 0 帧（门控之后）
    // ——参数＝该帧与门控读数（含检测点 dotCenters）。线程纪律同 onGate（feed 调用线程）
    std::function<void(const ClientCaptureFrame& f, const scal::GateReading& g)> onMarker;
    std::function<void(int stationIdx)> onStationCaptured;     // 一站落盘完成
    std::function<void(const std::string&)> onSummary;         // 全部完成（含摘要文本）
    std::function<void(const std::string&)> onLog;             // 过程日志行

    // capture.json 重写（每站完成后自动；停止/收口再补一次幂等）
    void writeManifest() const;
    // 261128 等站帧组后台落盘排空（UI 线程调：启动计算/收口前保证站数据齐全）
    void waitAllSaved();

private:
    struct StationRecord {          // manifest 已采清单条目
        int stationId = 0;
        std::string dir;
        double tempC = -1.0;
        std::vector<int> phasesSaved;   // 实际落盘的相位（0..5；缺帧剔除）
        std::string measuredJsonText;   // pose_measured.json 原文（manifest 内嵌）
    };

    void saveStation();             // Capturing 收口：帧组移交后台落盘＋记账＋触发 onStationCaptured
    std::string stationDirOf(int stationId) const;
    void writeManifestLocked() const;                   // 调用方持 manifestMtx_
    void logFromWorker(const std::string& line) const;  // 后台线程：日志入队，UI 线程 drain 后上屏
    void drainPendingLogs() const;

    ClientCaptureSessionConfig cfg_;
    scal::StationAcceptor acceptor_;
    AsyncPngWriter pngWriter_;   // 261122：门控调试帧异步落盘（UI 线程只入队）
    State state_ = State::Guiding;
    int idx_ = 0;                                   // 当前站位索引（stations 序）
    std::array<ClientCaptureFrame, 6> slots_{};           // p0..p5 截帧槽
    std::array<bool, 6> have_{};
    scal::GateReading measured_;                    // 触发帧读数（pose_measured 源）
    std::vector<StationRecord> records_;
    std::string startTimeIso_;

    // —— 261128 站帧组后台落盘 ——
    AsyncTaskQueue stationWriter_;
    mutable std::mutex manifestMtx_;          // records_/manifest：UI 线程与后台落盘线程互斥
    mutable std::mutex logMtx_;
    mutable std::vector<std::string> pendingLogs_;
};

}  // namespace calibration
}  // namespace Scanner
