// client_calib_adapter.cpp — 客户端标定适配器实现
// 261123 从沙盒采集链路精简——核心逻辑与 gui_capture.cpp 的采集编排同源，
// 但不依赖 Qt/Galaxy 设备层（纯逻辑，由 01/app 编排层驱动）。
// 261128 同步沙盒最新版：板参数走 scal::loadClientBoard（新标准板：双间距/网格外锚/
// 缺孔，逐字段校验）；内参文件补读 imageW/imageH；站位表按图像尺寸做可见性过滤；
// 装载结果存 ClientCalibConfig 快照供 app 构造 ClientCaptureSession。
#include "client_calib_adapter.h"
#include <calibration/client/board_config.h>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>
#include <fstream>
#include <stdexcept>

namespace Scanner {
namespace calibration {

struct ClientCalibAdapter::Impl {
    ClientCalibConfig cfg;
    scal::StationAcceptor acceptor;
    int currentIdx = 0;
    bool configLoaded = false;

    // 板参数 json 装载（261128：board_config 装载器——解析失败/字段非法抛异常，带字段名）
    bool loadBoard(const std::string& path) {
        try {
            cfg.spec = scal::loadClientBoard(path).spec;
        } catch (const std::exception& e) {
            spdlog::error("[client-calib] 板参数加载失败: {} ({})", path, e.what());
            return false;
        }
        cfg.boardJson = path;
        return true;
    }

    // 实机内参 json 装载（沙盒 config/client_intrinsics_machine.json 同构：
    // left/right{fx,fy,cx,cy,dist}＋Rrl/trlMm（可缺省）＋imageW/imageH＋mountRollDeg）
    bool loadIntrinsics(const std::string& path) {
        std::ifstream f(path);
        if (!f) {
            spdlog::warn("[client-calib] 内参文件不存在: {}", path);
            return false;
        }
        try {
            nlohmann::json j;
            f >> j;
            if (!j.is_object())
                throw std::runtime_error("顶层必须是 JSON 对象");
            auto load = [&](const char* keyA, const char* keyB, scal::CameraIntrinsics& K) {
                const char* key = j.contains(keyA) ? keyA : keyB;
                if (!j.contains(key)) return false;
                const auto& c = j.at(key);
                K.fx = c.at("fx").get<double>();
                K.fy = c.at("fy").get<double>();
                K.cx = c.at("cx").get<double>();
                K.cy = c.at("cy").get<double>();
                K.dist.clear();
                if (c.contains("dist"))
                    for (const auto& d : c.at("dist"))
                        K.dist.push_back(d.get<double>());
                return true;
            };
            if (!(load("left", "camL", cfg.rig.camL) && load("right", "camR", cfg.rig.camR))) {
                spdlog::error("[client-calib] 内参文件缺少 left/right（或 camL/camR）: {}", path);
                return false;
            }
            if (j.contains("Rrl")) {
                const auto& r = j.at("Rrl");
                for (int i = 0; i < 3; ++i)
                    for (int k = 0; k < 3; ++k)
                        cfg.rig.Rrl(i, k) = r.at(i).at(k).get<double>();
            }
            if (j.contains("trlMm")) {
                const auto& t = j.at("trlMm");
                cfg.rig.trl = cv::Vec3d(t.at(0).get<double>(), t.at(1).get<double>(),
                                        t.at(2).get<double>());
            }
            cfg.imageSize = cv::Size(j.value("imageW", j.value("width", 1688)),
                                     j.value("imageH", j.value("height", 1400)));
            // 安装滚转（缺省 0——竖直基线时 90）
            const double mountRoll = j.value("mountRollDeg", 0.0);
            cfg.rect = scal::makeRectCtx(cfg.rig.Rrl, cfg.rig.trl, mountRoll);
            cfg.intrinsicsJson = path;
            return true;
        } catch (const std::exception& e) {
            spdlog::error("[client-calib] 内参解析失败: {}", e.what());
            return false;
        }
    }
};

ClientCalibAdapter::ClientCalibAdapter() : pImpl_(std::make_unique<Impl>()) {}
ClientCalibAdapter::~ClientCalibAdapter() = default;

bool ClientCalibAdapter::loadConfig(const std::string& boardJson,
                                    const std::string& stationsKindOrJson,
                                    const std::string& intrinsicsJson) {
    if (!pImpl_->loadBoard(boardJson)) {
        spdlog::error("[client-calib] 板参数加载失败: {}", boardJson);
        return false;
    }
    if (!pImpl_->loadIntrinsics(intrinsicsJson)) {
        spdlog::error("[client-calib] 内参加载失败: {}", intrinsicsJson);
        return false;
    }
    // 站位表（JSON 路径或内置 kind）——按内参文件的图像尺寸做可见性过滤
    try {
        pImpl_->cfg.stations = scal::buildStations(
            stationsKindOrJson.c_str(), pImpl_->cfg.rig, pImpl_->cfg.spec,
            pImpl_->cfg.imageSize.width, pImpl_->cfg.imageSize.height,
            pImpl_->cfg.stationNotes);
    } catch (const std::exception& e) {
        spdlog::error("[client-calib] 站位表加载失败: {}", e.what());
        return false;
    }
    if (pImpl_->cfg.stations.empty()) {
        spdlog::error("[client-calib] 站位表为空");
        return false;
    }
    for (const auto& n : pImpl_->cfg.stationNotes)
        spdlog::warn("[client-calib] 站位剔除: {}", n);
    pImpl_->currentIdx = 0;
    pImpl_->acceptor.reset();
    pImpl_->configLoaded = true;
    cfg_ = pImpl_->cfg;
    spdlog::info("[client-calib] 配置加载成功: {} 站, 板 {}×{}＠{:.0f}/{:.0f}mm, 锚 {} 个",
                 cfg_.stations.size(), cfg_.spec.cols,
                 cfg_.spec.rows, cfg_.spec.pitchX(), cfg_.spec.pitchY(), cfg_.spec.anchorCount());
    return true;
}

ClientPoseResult ClientCalibAdapter::processMarkerFrame(const cv::Mat& markerL) {
    ClientPoseResult result;
    if (!pImpl_->configLoaded || pImpl_->currentIdx >= (int)pImpl_->cfg.stations.size()) {
        result.reading.message = "未配置或已全部完成";
        return result;
    }
    const auto& target = pImpl_->cfg.stations[(size_t)pImpl_->currentIdx];
    result.stationId = target.id;
    result.reading = scal::gateStation(markerL, pImpl_->cfg.spec, target,
                                       pImpl_->cfg.rig.camL, pImpl_->cfg.rect);
    result.ok = result.reading.ok;
    lastReading_ = result.reading;
    return result;
}

bool ClientCalibAdapter::feed(const ClientPoseResult& result) {
    if (!pImpl_->configLoaded) return false;
    const bool confirmed = pImpl_->acceptor.feed(result.reading);
    if (confirmed) {
        spdlog::info("[client-calib] 站 {}/{} 确认达标",
                     pImpl_->currentIdx + 1, (int)pImpl_->cfg.stations.size());
        ++pImpl_->currentIdx;
        pImpl_->acceptor.reset();
    }
    return confirmed;
}

int ClientCalibAdapter::currentStationId() const {
    if (!pImpl_->configLoaded || pImpl_->currentIdx >= (int)pImpl_->cfg.stations.size())
        return -1;
    return pImpl_->cfg.stations[(size_t)pImpl_->currentIdx].id;
}

int ClientCalibAdapter::totalStations() const {
    return (int)pImpl_->cfg.stations.size();
}

bool ClientCalibAdapter::allStationsDone() const {
    return pImpl_->configLoaded && pImpl_->currentIdx >= (int)pImpl_->cfg.stations.size();
}

ClientSessionSummary ClientCalibAdapter::summary() const {
    ClientSessionSummary s;
    s.totalStations = totalStations();
    s.stationsConfirmed = pImpl_->currentIdx;
    s.allDone = allStationsDone();
    for (int i = 0; i < pImpl_->currentIdx && i < (int)pImpl_->cfg.stations.size(); ++i)
        s.confirmedIds.push_back(pImpl_->cfg.stations[(size_t)i].id);
    return s;
}

void ClientCalibAdapter::skipCurrentStation() {
    if (pImpl_->currentIdx < (int)pImpl_->cfg.stations.size()) {
        spdlog::warn("[client-calib] 跳过站 {}", pImpl_->currentIdx);
        ++pImpl_->currentIdx;
        pImpl_->acceptor.reset();
    }
}

const scal::StationTarget& ClientCalibAdapter::stationTarget(int id) const {
    for (const auto& st : pImpl_->cfg.stations)
        if (st.id == id) return st;
    // 不应到达——返回首站兜底
    return pImpl_->cfg.stations.front();
}

}  // namespace calibration
}  // namespace Scanner
