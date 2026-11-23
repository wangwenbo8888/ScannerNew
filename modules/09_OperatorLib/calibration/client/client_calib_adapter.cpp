// client_calib_adapter.cpp — 客户端标定适配器实现
// 261123 从沙盒采集链路精简——核心逻辑与 gui_capture.cpp 的采集编排同源，
// 但不依赖 Qt/Galaxy 设备层（纯逻辑，由 01/07 编排层驱动）。
#include "client_calib_adapter.h"
#include <nlohmann/json.hpp>
#include <fstream>
#include <spdlog/spdlog.h>

namespace Scanner {
namespace calibration {

struct ClientCalibAdapter::Impl {
    scal::BoardSpec boardSpec;
    scal::StereoRig rig;
    scal::RectCtx rect;
    std::vector<scal::StationTarget> stations;
    std::vector<std::string> stationNotes;

    scal::CameraIntrinsics camL;
    scal::StationAcceptor acceptor;
    int currentIdx = 0;
    bool configLoaded = false;

    // 内参 json 装载（主仓 config/calibration.json 或沙盒 client_intrinsics_machine.json）
    bool loadIntrinsics(const std::string& path) {
        std::ifstream f(path);
        if (!f) {
            spdlog::warn("[client-calib] 内参文件不存在: {}", path);
            return false;
        }
        try {
            nlohmann::json j;
            f >> j;
            auto load = [&](const char* key, scal::CameraIntrinsics& K) {
                if (!j.contains(key)) return;
                const auto& c = j[key];
                K.fx = c.at("fx").get<double>();
                K.fy = c.at("fy").get<double>();
                K.cx = c.at("cx").get<double>();
                K.cy = c.at("cy").get<double>();
                if (c.contains("dist"))
                    for (const auto& d : c.at("dist"))
                        K.dist.push_back(d.get<double>());
            };
            load("left", rig.camL);
            load("camL", rig.camL);
            load("right", rig.camR);
            load("camR", rig.camR);
            if (j.contains("Rrl")) {
                const auto& r = j.at("Rrl");
                for (int i = 0; i < 3; ++i)
                    for (int k = 0; k < 3; ++k)
                        rig.Rrl(i, k) = r.at(i).at(k).get<double>();
            }
            if (j.contains("trlMm")) {
                const auto& t = j.at("trlMm");
                rig.trl = cv::Vec3d(t.at(0).get<double>(), t.at(1).get<double>(),
                                    t.at(2).get<double>());
            }
            // 安装滚转（缺省 0——竖直基线时 90）
            const double mountRoll = j.value("mountRollDeg", 0.0);
            rect = scal::makeRectCtx(rig.Rrl, rig.trl, mountRoll);
            camL = rig.camL;
            return true;
        } catch (const std::exception& e) {
            spdlog::error("[client-calib] 内参解析失败: {}", e.what());
            return false;
        }
    }

    // 板参数 json 装载
    bool loadBoard(const std::string& path) {
        std::ifstream f(path);
        if (!f) return false;
        try {
            nlohmann::json j;
            f >> j;
            boardSpec.cols = j.value("cols", 11);
            boardSpec.rows = j.value("rows", 9);
            boardSpec.pitchMm = j.value("pitchMm", 30.0);
            boardSpec.dotRadiusMm = j.value("dotRadiusMm", 6.0);
            boardSpec.bigDotRadiusMm = j.value("bigDotRadiusMm", 11.75);
            if (j.contains("bigDots"))
                for (const auto& b : j.at("bigDots"))
                    boardSpec.bigDots.push_back({b[0].get<int>(), b[1].get<int>()});
            return true;
        } catch (...) { return false; }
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
    // 站位表（内置 kind 或 JSON 路径）
    const bool isFile = stationsKindOrJson.rfind("file", 0) == 0;
    const char* kind = isFile ? stationsKindOrJson.c_str() : stationsKindOrJson.c_str();
    try {
        pImpl_->stations = scal::buildStations(
            kind, pImpl_->rig, pImpl_->boardSpec, 1688, 1400, pImpl_->stationNotes);
    } catch (const std::exception& e) {
        spdlog::error("[client-calib] 站位表加载失败: {}", e.what());
        return false;
    }
    if (pImpl_->stations.empty()) {
        spdlog::error("[client-calib] 站位表为空");
        return false;
    }
    pImpl_->currentIdx = 0;
    pImpl_->acceptor.reset();
    pImpl_->configLoaded = true;
    spdlog::info("[client-calib] 配置加载成功: {} 站, 板 {}×{}＠{:.0f}mm",
                 pImpl_->stations.size(), pImpl_->boardSpec.cols,
                 pImpl_->boardSpec.rows, pImpl_->boardSpec.pitchMm);
    return true;
}

ClientPoseResult ClientCalibAdapter::processMarkerFrame(const cv::Mat& markerL) {
    ClientPoseResult result;
    if (!pImpl_->configLoaded || pImpl_->currentIdx >= (int)pImpl_->stations.size()) {
        result.reading.message = "未配置或已全部完成";
        return result;
    }
    const auto& target = pImpl_->stations[(size_t)pImpl_->currentIdx];
    result.stationId = target.id;
    result.reading = scal::gateStation(markerL, pImpl_->boardSpec, target,
                                        pImpl_->camL, pImpl_->rect);
    result.ok = result.reading.ok;
    lastReading_ = result.reading;
    return result;
}

bool ClientCalibAdapter::feed(const ClientPoseResult& result) {
    if (!pImpl_->configLoaded) return false;
    const bool confirmed = pImpl_->acceptor.feed(result.reading);
    if (confirmed) {
        spdlog::info("[client-calib] 站 {}/{} 确认达标",
                     pImpl_->currentIdx + 1, (int)pImpl_->stations.size());
        ++pImpl_->currentIdx;
        pImpl_->acceptor.reset();
    }
    return confirmed;
}

int ClientCalibAdapter::currentStationId() const {
    if (!pImpl_->configLoaded || pImpl_->currentIdx >= (int)pImpl_->stations.size())
        return -1;
    return pImpl_->stations[(size_t)pImpl_->currentIdx].id;
}

int ClientCalibAdapter::totalStations() const {
    return (int)pImpl_->stations.size();
}

bool ClientCalibAdapter::allStationsDone() const {
    return pImpl_->configLoaded && pImpl_->currentIdx >= (int)pImpl_->stations.size();
}

ClientSessionSummary ClientCalibAdapter::summary() const {
    ClientSessionSummary s;
    s.totalStations = totalStations();
    s.stationsConfirmed = pImpl_->currentIdx;
    s.allDone = allStationsDone();
    for (int i = 0; i < pImpl_->currentIdx && i < (int)pImpl_->stations.size(); ++i)
        s.confirmedIds.push_back(pImpl_->stations[(size_t)i].id);
    return s;
}

void ClientCalibAdapter::skipCurrentStation() {
    if (pImpl_->currentIdx < (int)pImpl_->stations.size()) {
        spdlog::warn("[client-calib] 跳过站 {}", pImpl_->currentIdx);
        ++pImpl_->currentIdx;
        pImpl_->acceptor.reset();
    }
}

const scal::StationTarget& ClientCalibAdapter::stationTarget(int id) const {
    for (const auto& st : pImpl_->stations)
        if (st.id == id) return st;
    // 不应到达——返回首站兜底
    return pImpl_->stations.front();
}

}  // namespace calibration
}  // namespace Scanner
