// ============================================================================
// FrameObsAccumulator.cpp — 逐帧观测累加器 + 激光帧缓存实现
// ============================================================================
#include "pipelines/scan/FrameObsAccumulator.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <unordered_map>
#include <utility>

#include <spdlog/spdlog.h>
#include "jmw_logging.h"

namespace Scanner::pipeline {

namespace {
// 检查点格式：魔术字｜版本｜obs 段｜激光段｜降级标志（小端原生布局，同机恢复）
constexpr char kMagic[8] = {'J', 'M', 'W', 'F', 'O', 'B', 'S', '1'};
// 261030 v2：obs 段增 laserCacheSlot（v1 缺——检查点往返槽位全丢）；v1 载入
// 走按序 1:1 兼容映射（见 loadCheckpoint）
constexpr uint32_t kVersion = 4;

template<typename T>
void wr(std::ostream& o, const T& v) {
    o.write(reinterpret_cast<const char*>(&v), sizeof(T));
}
template<typename T>
bool rd(std::istream& i, T& v) {
    return static_cast<bool>(i.read(reinterpret_cast<char*>(&v), sizeof(T)));
}
} // namespace

FrameObsAccumulator::FrameObsAccumulator(size_t laserBudgetBytes)
    : budgetBytes_(laserBudgetBytes) {}

void FrameObsAccumulator::push(FrameObs obs, const std::vector<float>& laserXyz) {
    obs.laserCacheSlot = FrameObs::kNoLaserSlot;    // 无激光/超限均无槽
    std::lock_guard<std::mutex> lock(mu_);
    if (!laserXyz.empty()) {
        const size_t bytes = laserXyz.size() * sizeof(float);
        if (!degradedLaser_.load(std::memory_order_relaxed) &&
            usedBytes_ + bytes <= budgetBytes_) {   // 预算内（<= 判定）
            laserFrames_.push_back(laserXyz);
            obs.laserCacheSlot = laserFrames_.size() - 1;
            usedBytes_ += bytes;
        } else {
            // 261017 开发期日志补全：超预算翻转只发生一次——落账面数字（用掉/本帧/
            // 预算），D 线重放降级的根因由此可直接对账
            if (!degradedLaser_.exchange(true, std::memory_order_relaxed))
                JMW_LOG_WARN("07-FrameObs",
                    "[FrameObs] 激光缓存超预算停累加：已用 {}B + 本帧 {}B > 预算 {}B"
                    "（后续激光帧不入缓存，全局优化重放将降级）",
                    usedBytes_, bytes, budgetBytes_);
        }
    }
    // 261206 断档补帧：这一帧若已被融合线程标记为「已按插值位姿补融合」→ 换位姿、计入重放
    //（融合线程处理恢复帧时，采集线程可能还没把断档里的帧推进来）
    {
        const auto gn = gapNotes_.find(obs.frameId);
        if (gn != gapNotes_.end()) {
            std::memcpy(obs.R_init, gn->second.R, sizeof(obs.R_init));
            std::memcpy(obs.t_init, gn->second.T, sizeof(obs.t_init));
            obs.laserFuse = 1;
            gapNotes_.erase(gn);
        }
    }
    obsList_.push_back(std::move(obs));             // markerObs 照常累加，整体不失败
}

bool FrameObsAccumulator::degradedLaser() const {
    return degradedLaser_.load(std::memory_order_relaxed);
}

size_t FrameObsAccumulator::laserBytesUsed() const {
    std::lock_guard<std::mutex> lock(mu_);
    return usedBytes_;
}

size_t FrameObsAccumulator::frameCount() const {
    std::lock_guard<std::mutex> lock(mu_);
    return obsList_.size();
}

// 261205 全局优化输入门＋剔除编号：调用方持锁。返回进快照／落盘的逐帧观测视图——
// 已剔除编号的观测、以及（门开时）全程被观测少于 minObsPerMarker_ 帧的标志点观测不进；
// 帧本身与激光帧缓存不动。droppedMinObs 带回被门挡掉的（编号，观测帧数），供日志。
std::vector<FrameObs> FrameObsAccumulator::filteredLocked(
    std::vector<std::pair<int, int>>* droppedMinObs) const {
    const bool gateOn = minObsPerMarker_ > 1;
    if (!gateOn && excludedIds_.empty()) return obsList_;          // 快路径：原样拷贝（原有行为）
    std::unordered_map<int, int> obsCount;
    if (gateOn) {
        for (const auto& fo : obsList_)
            for (const auto& mo : fo.markerObs)
                if (mo.globalId >= 0) ++obsCount[mo.globalId];
    }
    std::vector<FrameObs> out = obsList_;
    for (auto& fo : out) {
        if (fo.markerObs.empty()) continue;
        std::vector<MarkerObs> kept;
        kept.reserve(fo.markerObs.size());
        for (const auto& mo : fo.markerObs) {
            if (mo.globalId >= 0) {
                if (!excludedIds_.empty() && excludedIds_.count(mo.globalId) > 0) continue;
                if (gateOn) {
                    const int n = obsCount[mo.globalId];
                    if (n < minObsPerMarker_) {
                        if (droppedMinObs) droppedMinObs->emplace_back(mo.globalId, n);
                        continue;
                    }
                }
            }
            kept.push_back(mo);
        }
        fo.markerObs = std::move(kept);
    }
    return out;
}

FrameObsAccumulator::Snapshot FrameObsAccumulator::snapshot() const {
    std::lock_guard<std::mutex> lock(mu_);
    Snapshot s;
    std::vector<std::pair<int, int>> dropped;
    s.obs = filteredLocked(minObsPerMarker_ > 1 ? &dropped : nullptr);
    if (!dropped.empty()) {
        // 261205 真删口径的同类留痕：进了门的、被挡在全局优化外的标志点逐个落日志
        //（按编号聚合；每编号一条的观测只出现一次）——排障时与 [FC-MINT]／[FC-EVID] 对号
        std::map<int, int> byGid(dropped.begin(), dropped.end());
        std::string s2;
        int shown = 0;
        for (const auto& kv : byGid) {
            if (++shown > 12) { s2 += " …"; break; }
            s2 += " gid=" + std::to_string(kv.first) + "(" + std::to_string(kv.second) + "帧)";
        }
        JMW_LOG_WARN("07-FrameObs",
            "[FrameObs] 全局优化输入门：全程被观测 <{} 帧的标志点不进全局优化——{} 个编号：{}",
            minObsPerMarker_, byGid.size(), s2);
    }
    s.laserFrames = laserFrames_;
    return s;
}

void FrameObsAccumulator::clear() {
    std::lock_guard<std::mutex> lock(mu_);
    obsList_.clear();
    laserFrames_.clear();
    excludedIds_.clear();
    gapNotes_.clear();
    usedBytes_ = 0;
    degradedLaser_.store(false, std::memory_order_relaxed);
}

void FrameObsAccumulator::excludeMarkerObs(const std::vector<int>& globalIds, bool removed) {
    std::lock_guard<std::mutex> lock(mu_);
    for (int id : globalIds) {
        if (id < 0) continue;              // 链断观测不参与
        if (removed) excludedIds_.insert(id);
        else         excludedIds_.erase(id);
    }
}

size_t FrameObsAccumulator::excludedMarkerObsCount() const {
    std::lock_guard<std::mutex> lock(mu_);
    return excludedIds_.size();
}

void FrameObsAccumulator::setMinObsPerMarker(int n) {
    std::lock_guard<std::mutex> lock(mu_);
    minObsPerMarker_ = n < 1 ? 1 : n;
}
int FrameObsAccumulator::minObsPerMarker() const {
    std::lock_guard<std::mutex> lock(mu_);
    return minObsPerMarker_;
}

// 261206 断档补帧标记（调用方＝融合线程）：帧已在缓存里 → 当即改位姿并计入重放；
// 尚未 push 进来 → 先记下，push 时自动应用（顺序无关）
bool FrameObsAccumulator::markGapFilled(uint64_t frameId, const double R[9], const double T[3]) {
    std::lock_guard<std::mutex> lock(mu_);
    for (size_t k = obsList_.size(); k-- > 0;) {      // 断档帧都是最近几帧：倒序找
        if (obsList_[k].frameId != frameId) continue;
        std::memcpy(obsList_[k].R_init, R, sizeof(obsList_[k].R_init));
        std::memcpy(obsList_[k].t_init, T, sizeof(obsList_[k].t_init));
        obsList_[k].laserFuse = 1;
        return true;
    }
    GapNote& n = gapNotes_[frameId];
    std::memcpy(n.R, R, sizeof(n.R));
    std::memcpy(n.T, T, sizeof(n.T));
    return true;
}

Scanner::Result FrameObsAccumulator::saveCheckpoint(const std::string& path) const {
    std::lock_guard<std::mutex> lock(mu_);
    // 261205 落盘与全局优化输入同口径：已剔除编号／被输入门挡掉的标志点观测不写
    //（「删掉的不回来」对落盘记录同样成立；此前检查点不体现剔除集）
    const std::vector<FrameObs> view = filteredLocked(nullptr);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) return Scanner::Result::fail("检查点打开失败: " + path);
    out.write(kMagic, sizeof(kMagic));
    wr(out, kVersion);
    wr(out, static_cast<uint64_t>(view.size()));
    for (const auto& fo : view) {
        wr(out, fo.frameId);
        out.write(reinterpret_cast<const char*>(fo.R_init), sizeof(fo.R_init));
        out.write(reinterpret_cast<const char*>(fo.t_init), sizeof(fo.t_init));
        // 261030 v2：逐 obs 落 laserCacheSlot（v1 缺此字段——载入后槽位全丢，
        // 快照恢复态 GBA anyLaser=false 激光重放整段跳过＝检查点往返断链）
        wr(out, static_cast<uint64_t>(fo.laserCacheSlot));
        // 261031 v3：逐 obs 落双链深度差 laserDzMm（GBA 激光重放逐帧对齐原料；
        // v1/v2 载入回 NaN＝不可测——重放退化为不修正）
        wr(out, fo.laserDzMm);
        // 261031 v4：live 融合门镜像（hold/skip 位姿过期帧重放须跳过）；
        // v1-v3 载入回默认 1＝全融合（旧档兼容）
        wr(out, static_cast<uint8_t>(fo.laserFuse));
        wr(out, static_cast<uint64_t>(fo.markerObs.size()));
        for (const auto& mo : fo.markerObs) {
            out.write(reinterpret_cast<const char*>(mo.xyz), sizeof(mo.xyz));
            wr(out, mo.globalId);
            wr(out, static_cast<uint8_t>(mo.isHighPrecision ? 1 : 0));
        }
    }
    wr(out, static_cast<uint64_t>(laserFrames_.size()));
    for (const auto& lf : laserFrames_) {
        wr(out, static_cast<uint64_t>(lf.size()));
        if (!lf.empty())
            out.write(reinterpret_cast<const char*>(lf.data()), lf.size() * sizeof(float));
    }
    wr(out, static_cast<uint8_t>(degradedLaser_.load(std::memory_order_relaxed) ? 1 : 0));
    out.flush();
    if (!out) return Scanner::Result::fail("检查点写入失败: " + path);
    return Scanner::Result::ok();
}

Scanner::Result FrameObsAccumulator::loadCheckpoint(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) return Scanner::Result::fail("检查点打开失败: " + path);
    char magic[8];
    if (!in.read(magic, sizeof(magic)) || std::memcmp(magic, kMagic, sizeof(kMagic)) != 0)
        return Scanner::Result::fail("检查点魔术字不符(坏档): " + path);
    uint32_t ver = 0;
    if (!rd(in, ver) || ver < 1 || ver > kVersion)
        return Scanner::Result::fail("检查点版本不符: " + path);

    Snapshot snap;
    uint8_t degraded = 0;
    try {
        uint64_t obsCount = 0;
        if (!rd(in, obsCount)) return Scanner::Result::fail("检查点 obs 段截断");
        snap.obs.reserve(static_cast<size_t>(obsCount));
        for (uint64_t k = 0; k < obsCount; ++k) {
            FrameObs fo;
            if (!rd(in, fo.frameId) ||
                !in.read(reinterpret_cast<char*>(fo.R_init), sizeof(fo.R_init)) ||
                !in.read(reinterpret_cast<char*>(fo.t_init), sizeof(fo.t_init)))
                return Scanner::Result::fail("检查点 obs 记录截断");
            if (ver >= 2) {
                uint64_t slot = FrameObs::kNoLaserSlot;
                if (!rd(in, slot))
                    return Scanner::Result::fail("检查点槽位截断");
                fo.laserCacheSlot = static_cast<size_t>(slot);
            }
            if (ver >= 3) {
                if (!rd(in, fo.laserDzMm))
                    return Scanner::Result::fail("检查点 DUAL-Z 段截断");
            }   // v1/v2：laserDzMm 保持结构体默认 NaN（重放不修正）
            if (ver >= 4) {
                uint8_t lf = 1;
                if (!rd(in, lf))
                    return Scanner::Result::fail("检查点融合门段截断");
                fo.laserFuse = lf;
            }   // v1-v3：默认 1＝全融合（旧档兼容）
            uint64_t mc = 0;
            if (!rd(in, mc)) return Scanner::Result::fail("检查点 marker 段截断");
            fo.markerObs.resize(static_cast<size_t>(mc));
            for (auto& mo : fo.markerObs) {
                uint8_t hp = 0;
                if (!in.read(reinterpret_cast<char*>(mo.xyz), sizeof(mo.xyz)) ||
                    !rd(in, mo.globalId) || !rd(in, hp))
                    return Scanner::Result::fail("检查点 marker 记录截断");
                mo.isHighPrecision = hp != 0;
            }
            snap.obs.push_back(std::move(fo));
        }
        uint64_t lfCount = 0;
        if (!rd(in, lfCount)) return Scanner::Result::fail("检查点激光段截断");
        snap.laserFrames.reserve(static_cast<size_t>(lfCount));
        for (uint64_t k = 0; k < lfCount; ++k) {
            uint64_t n = 0;
            if (!rd(in, n)) return Scanner::Result::fail("检查点激光帧截断");
            std::vector<float> lf(static_cast<size_t>(n));
            if (n && !in.read(reinterpret_cast<char*>(lf.data()),
                              static_cast<std::streamsize>(n * sizeof(float))))
                return Scanner::Result::fail("检查点激光数据截断");
            snap.laserFrames.push_back(std::move(lf));
        }
        if (!rd(in, degraded)) degraded = 0;
        // v1 兼容（无槽位字段）：obs 数==激光帧数时按序 1:1 映射（push 双侧
        // 同序——每 obs 带激光的会话成立）；否则槽位不可恢复（-1，重放无数据）
        if (ver == 1) {
            if (snap.obs.size() == snap.laserFrames.size() && !snap.obs.empty()) {
                JMW_LOG_WARN("07-FrameObs",
                    "[FrameObs] v1 检查点按序映射槽位（obs {}==激光帧 {}——1:1 假设）",
                    snap.obs.size(), snap.laserFrames.size());
                for (size_t k = 0; k < snap.obs.size(); ++k)
                    snap.obs[k].laserCacheSlot = k;
            } else {
                JMW_LOG_WARN("07-FrameObs",
                    "[FrameObs] v1 检查点槽位不可恢复（obs {} != 激光帧 {}）——"
                    "激光重放将无数据",
                    snap.obs.size(), snap.laserFrames.size());
            }
        } else {
            // v2：槽位越界防御（坏档→视为无激光帧）
            for (auto& fo : snap.obs)
                if (fo.laserCacheSlot != FrameObs::kNoLaserSlot
                    && fo.laserCacheSlot >= snap.laserFrames.size())
                    fo.laserCacheSlot = FrameObs::kNoLaserSlot;
        }
    } catch (const std::exception& e) {
        return Scanner::Result::fail(std::string("检查点读异常: ") + e.what());
    }
    replace(std::move(snap), degraded != 0);
    return Scanner::Result::ok();
}

void FrameObsAccumulator::replace(Snapshot&& snap, bool degraded) {
    size_t bytes = 0;
    for (const auto& lf : snap.laserFrames) bytes += lf.size() * sizeof(float);
    std::lock_guard<std::mutex> lock(mu_);
    obsList_ = std::move(snap.obs);
    laserFrames_ = std::move(snap.laserFrames);
    usedBytes_ = bytes;
    degradedLaser_.store(degraded, std::memory_order_relaxed);
}

} // namespace Scanner::pipeline
