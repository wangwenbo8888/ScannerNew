// 261128 同步自沙盒 sandbox/sandbox_client_calib（新标准板/PnP 消歧/单判据容差真机验证版）
// ——仅 include 路径与命名空间适配；算法与沙盒逐字一致
// station_gate.cpp -- 站位门控（v3b 261122 定稿：每帧全检测 + solvePnP 完整位姿）
//
// 演化史（教训存档）：
//   v1  solvePnP＋法向分解（台架语义，符号按"摆板"写——手持场景方向反）
//   v2  单应分解（检测端带跟踪 → 标签漂移 → 位姿全错，"怎么转都变大"的根源）
//   v3a 质心偏移（倾角是二阶效应 (W/Z)²≈5%，倾 10° 只读 0.5°，原理性不灵敏）
//   v3b 本版：每帧全检测（无跟踪）+ solvePnP 全点解算完整 R/t。
//       角度＝精确几何；距离＝五锚质心欧氏模长（纯转动不变 → 与倾角天然解耦）。
// 离线真值验证：tests/m15（renderBoard 合成已知位姿 → 三表盘读数/方向/独立性核对）。
#include "station_gate.h"
#include "board_numbering.h"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>

namespace scal {

// ---- 小工具 ----
static std::string fmtMm(double v) {
    char b[32]; std::snprintf(b, sizeof(b), "%.0f", v); return b;
}
static std::string fmtDeg(double v) {
    char b[32]; std::snprintf(b, sizeof(b), "%.1f", std::abs(v)); return b;
}

cv::Matx33d rotX(double deg) {
    const double c = std::cos(deg * CV_PI / 180.0), s = std::sin(deg * CV_PI / 180.0);
    return {1,0,0, 0,c,-s, 0,s,c};
}
cv::Matx33d rotZ(double deg) {
    const double c = std::cos(deg * CV_PI / 180.0), s = std::sin(deg * CV_PI / 180.0);
    return {c,-s,0, s,c,0, 0,0,1};
}
cv::Matx33d tiltAzRoll(double tilt, double az, double roll) {
    return rotZ(az) * rotX(tilt) * rotZ(-az) * rotZ(roll);
}

// 姿态分解：R = Ry(yaw)·Rx(pitch)·Rz(roll)，roll 先吸附 {0,90,180,270}。
// 去掉板内旋转后取第三列（板背面法向）分解：
//   yawDeg   = atan2(R'(0,2), R'(2,2))
//   pitchDeg = atan2(R'(1,2), R'(2,2))   ← 手持语义口径（m15 合成真值核验）
static void decomposeYPR(const cv::Matx33d& R, double& yawDeg, double& pitchDeg, double& rollDeg) {
    double roll = std::atan2(R(1,0), R(0,0)) * 180.0 / CV_PI;
    roll = std::round(roll / 90.0) * 90.0;           // 吸附到 90° 栅格
    const cv::Matx33d Rp = R * rotZ(-roll);          // 去板内旋转 → 纯倾斜
    yawDeg   = std::atan2(Rp(0,2), Rp(2,2)) * 180.0 / CV_PI;
    pitchDeg = std::atan2(Rp(1,2), Rp(2,2)) * 180.0 / CV_PI;
    rollDeg  = roll;
}

// 锚质心在相机系的 3D 位置（板系 mm, z=0 → P = R·p + t）
// 261128 统一锚表（格位大点＋网格外锚）——新标准板 4 锚口径
static cv::Vec3d anchorCentroid(const scal::BoardSpec& spec,
                                const cv::Matx33d& R, const cv::Vec3d& t) {
    cv::Vec3d c(0, 0, 0);
    for (const auto& p : spec.anchorsMm()) {
        c += cv::Vec3d(R(0,0)*p.x + R(0,1)*p.y + t(0),
                       R(1,0)*p.x + R(1,1)*p.y + t(1),
                       R(2,0)*p.x + R(2,1)*p.y + t(2));
    }
    return c / static_cast<double>(std::max<size_t>(1, spec.anchorCount()));
}

// ---- 门控主函数 ----
GateReading gateStation(const cv::Mat& markerGray, const scal::BoardSpec& spec,
                        const StationTarget& target, const scal::CameraIntrinsics& K0,
                        const RectCtx& rect) {
    GateReading g;
    if (markerGray.empty()) { g.message = "标记帧为空"; return g; }

    // ① 每帧全检测（无跟踪——v2 教训：跟踪标签漂移会让位姿解算整体错误）
    const NumberingResult nr = numberBoard(markerGray, spec);
    if (!nr.success || nr.dots.size() < 10) {
        g.message = "编号失败: " + nr.message;
        return g;
    }
    g.dotsUsed = (int)nr.dots.size();
    // 261128 检测点回传（UI 实时显示用）：编号成功的全部点＋锚点下标
    g.dotCenters.reserve(nr.dots.size());
    g.dotAnchorIdx.reserve(nr.dots.size());
    g.dotCol.reserve(nr.dots.size());
    g.dotRow.reserve(nr.dots.size());
    for (const auto& d : nr.dots) {
        g.dotCenters.push_back(d.center);
        g.dotAnchorIdx.push_back(d.anchorIdx);
        g.dotCol.push_back(d.col);
        g.dotRow.push_back(d.row);
    }

    // ② 板面 mm ↔ 像面 px 配对（全部编号点）
    // 261128 统一入口 d.boardMm：网格点=dotAt、锚点=统一锚表（含网格外锚）——
    // 消费方不再自行 (col,row)→dotAt 换算（网格外锚无格位）
    std::vector<cv::Point3f> obj;
    std::vector<cv::Point2f> img;
    for (const auto& d : nr.dots) {
        if (d.anchorIdx < 0) {                       // 网格小点：missing 双保险
            if (d.col < 0 || d.row < 0 || d.col >= spec.cols || d.row >= spec.rows) continue;
            if (spec.isMissing(d.col, d.row)) continue;
        }
        obj.push_back(cv::Point3f((float)d.boardMm.x, (float)d.boardMm.y, 0.f));
        img.push_back(cv::Point2f(d.center.x, d.center.y));
    }
    if (obj.size() < 10) { g.message = "配对点不足"; return g; }

    // ③ solvePnP（平面 IPPE，全点，含畸变）→ 完整位姿 R/t（板→左相机）
    // 261128 IPPE 平面二义性消解：板偏心＋部分可见（30/42 点）时两解近简并，
    // solvePnP 按重投影误差取胜者会逐帧翻转（实拍 931 帧会话 pitch +2.6↔+9.0
    // 逐帧跳变、dist 恒定＝卡站根因——3/5 采集窗被跳变填不满）。改
    // solvePnPGeneric 取双解：有上帧板法向锚时取「时间连续」者（板物理连续
    // 移动，镜像解法向突跳 ≥30°）；无锚首帧取重投影误差小者。锚仅用于二义
    // 性选择——检测/编号仍每帧独立（无跟踪，261122 v2 教训不破）。
    static cv::Vec3d sLastNormal{0.0, 0.0, 1.0};   // 上帧板法向（左系）
    static bool sHaveLast = false;
    const cv::Mat K = (cv::Mat_<double>(3,3) << K0.fx, 0, K0.cx, 0, K0.fy, K0.cy, 0, 0, 1);
    cv::Mat D;
    if (!K0.dist.empty()) {
        D = cv::Mat::zeros(1, (int)std::min<size_t>(5, K0.dist.size()), CV_64F);
        for (size_t i = 0; i < K0.dist.size() && i < 5; ++i) D.at<double>((int)i) = K0.dist[i];
    }
    const auto solvePnpDisambig = [&](const std::vector<cv::Point3f>& o,
                                      const std::vector<cv::Point2f>& im,
                                      cv::Mat& rv, cv::Mat& tv) -> bool {
        std::vector<cv::Mat> rvs, tvs;
        cv::Mat reprojErr;
        const int ns = cv::solvePnPGeneric(o, im, K, D, rvs, tvs, false,
                                           cv::SOLVEPNP_IPPE, cv::noArray(), cv::noArray(),
                                           reprojErr);
        if (ns <= 0) return false;
        int pick = 0;
        if (ns > 1) {
            // 261128b 锚锁死修复：误差主导＋时间锚仅近简并兜底。原版时间锚
            // 恒优先——一旦锁错分支（换位大跳变时）自我强化不回头（实测站 16
            // 用户大幅倾板 pitch 恒 +5..+13 不响应＝镜像分支锁死）。改为：两解
            // 重投影误差接近（<1.5×）时才用时间锚（近简并——正是原翻转场景）；
            // 误差悬殊时信误差（真实解终将胜出，锚自动纠偏回真）。
            int byErr = 0;
            for (int i = 1; i < ns; ++i)
                if (reprojErr.at<float>((size_t)i) < reprojErr.at<float>((size_t)byErr))
                    byErr = i;
            const int other = byErr == 0 ? 1 : 0;
            const bool nearDegenerate =
                reprojErr.at<float>((size_t)other) <
                1.5f * reprojErr.at<float>((size_t)byErr);
            if (nearDegenerate && sHaveLast) {
                double bestAng = 1e300;
                for (int i = 0; i < ns; ++i) {
                    cv::Mat R2; cv::Rodrigues(rvs[(size_t)i], R2);
                    const cv::Vec3d n2(R2.at<double>(0,2), R2.at<double>(1,2), R2.at<double>(2,2));
                    const double dot = std::max(-1.0, std::min(1.0, n2.dot(sLastNormal)));
                    const double ang = std::acos(dot);
                    if (ang < bestAng) { bestAng = ang; pick = i; }
                }
            } else {
                pick = byErr;
            }
        }
        rv = rvs[(size_t)pick]; tv = tvs[(size_t)pick];
        return true;
    };
    cv::Mat rvec, tvec;
    if (!solvePnpDisambig(obj, img, rvec, tvec)) {
        g.message = "solvePnP 未解"; return g;
    }
    // 261122 离群点剔除：边缘残点/噪声斑单点可偏 4px+，全点最小二乘被带偏
    // （m15 G8 实测：1 点 4.4px → 位姿偏 1.16°）。剔除重投影 >1.5px 的点后重解。
    {
        std::vector<cv::Point2f> proj;
        cv::projectPoints(obj, rvec, tvec, K, D, proj);
        std::vector<cv::Point3f> obj2;
        std::vector<cv::Point2f> img2;
        for (size_t i = 0; i < proj.size(); ++i)
            if (cv::norm(img[i] - proj[i]) <= 1.5) { obj2.push_back(obj[i]); img2.push_back(img[i]); }
        if (obj2.size() >= 20 && obj2.size() < obj.size())
            solvePnpDisambig(obj2, img2, rvec, tvec);
    }
    cv::Rodrigues(rvec, g.R);
    g.t = cv::Vec3d(tvec.at<double>(0), tvec.at<double>(1), tvec.at<double>(2));
    // 时间锚更新（下一帧二义性消解；仅本轮成功解出时刷新）
    sLastNormal = cv::Vec3d(g.R(0,2), g.R(1,2), g.R(2,2));
    sHaveLast = true;
    if (g.t(2) <= 0) { g.message = "位姿异常（板在相机后方）"; return g; }

    // ④ 距离（方案 B 校正口径）：五锚质心到基线中点的欧氏距离（设备中心口径；
    //    纯转动不变 → 与倾角天然解耦；站位构造保证目标读数＝名义 zMm）
    const cv::Vec3d cm = anchorCentroid(spec, g.R, g.t);
    const cv::Vec3d ct = anchorCentroid(spec, target.R, target.t);
    g.distMm  = cv::norm(cm - rect.CmidMm);
    const double targetDist = cv::norm(ct - rect.CmidMm);
    g.dDistMm = g.distMm - targetDist;          // 正＝太远 → 再靠近
    const cv::Matx31d dr = rect.Q * cv::Matx31d(cm(0)-ct(0), cm(1)-ct(1), cm(2)-ct(2));
    g.dXMm = dr(0);
    g.dYMm = dr(1);

    // ⑤ 倾角（校正口径）：Q·R 分解，偏差 = 目标 − 实测。
    //    手持语义（板不动、扫描仪动；m15 合成真值核验）：
    //      用户向左转 θ → 实测 yaw 增 θ   → dYaw = −θ  → 提示"向右转" ✓
    //      用户向上仰 φ → 实测 pitch 增 φ → dPitch = −φ → 提示"向下俯" ✓
    double my, mp, mr, ty, tp, tr;
    decomposeYPR(rect.Q * g.R, my, mp, mr);
    decomposeYPR(rect.Q * target.R, ty, tp, tr);
    g.yawDeg = my;  g.pitchDeg = mp;  g.rollDeg = mr;
    g.dYawDeg   = ty - my;            // 正＝需向左转
    g.dPitchDeg = tp - mp;            // 正＝需向上仰
    g.dRollDeg  = tr - mr;

    // ⑥ 判定（261128 统一口径：inTol＝截获判据 ±4°/±8mm——所见即所得，表盘绿/
    // hint ✓/acceptor 触发同一标准；显示容差 kGateTol* 退役为 hint 文案分段参考）
    g.inTol = std::abs(g.dDistMm) <= kCaptureTolMm &&
              std::abs(g.dYawDeg) <= kCaptureTolDeg &&
              std::abs(g.dPitchDeg) <= kCaptureTolDeg;

    // ⑦ 文字引导（261128 单判据口径：「可截获 ✓」＝截获线内＝表盘绿＝触发条件，
    // 三者同一标准；截获线 2× 内＝「差 X」剩余量，之外＝方向引导。文案分段挂
    // 截获线倍数——不引入第二套判据）
    g.distHint = std::abs(g.dDistMm) <= kCaptureTolMm
        ? "可截获 ✓ (" + fmtMm(g.distMm) + "mm)"
        : (std::abs(g.dDistMm) <= 2.0 * kCaptureTolMm
               ? "差 " + fmtMm(std::abs(g.dDistMm) - kCaptureTolMm) + "mm 可截获 (现在" + fmtMm(g.distMm) + "→目标" + fmtMm(targetDist) + ")"
               : (g.dDistMm > 0 ? "再靠近 " + fmtMm(g.dDistMm) + "mm (现在" + fmtMm(g.distMm) + "→目标" + fmtMm(targetDist) + ")"
                                : "再远离 " + fmtMm(-g.dDistMm) + "mm (现在" + fmtMm(g.distMm) + "→目标" + fmtMm(targetDist) + ")"));
    g.yawHint = std::abs(g.dYawDeg) <= kCaptureTolDeg
        ? "可截获 ✓"
        : (std::abs(g.dYawDeg) <= 2.0 * kCaptureTolDeg
               ? "差 " + fmtDeg(std::abs(g.dYawDeg) - kCaptureTolDeg) + "° 可截获"
               : (g.dYawDeg > 0 ? "向左转 " + fmtDeg(g.dYawDeg) + "°"
                                : "向右转 " + fmtDeg(g.dYawDeg) + "°"));
    g.pitchHint = std::abs(g.dPitchDeg) <= kCaptureTolDeg
        ? "可截获 ✓"
        : (std::abs(g.dPitchDeg) <= 2.0 * kCaptureTolDeg
               ? "差 " + fmtDeg(std::abs(g.dPitchDeg) - kCaptureTolDeg) + "° 可截获"
               : (g.dPitchDeg > 0 ? "向上仰 " + fmtDeg(g.dPitchDeg) + "°"
                                  : "向下俯 " + fmtDeg(g.dPitchDeg) + "°"));

    g.ok = true;
    g.message = "ok";
    return g;
}

}  // namespace scal

// ============================================================================
// buildStations（站位表构建＋可见性过滤）
// 261123 站位表从 config/client_stations.json 读取（kind="file"，路径可覆盖）；
//   内置 kind（rigel24/t25/t25m/frontal）保留为代码路径（测试/回退用）。
// ============================================================================
#include "board_config.h"
#include <nlohmann/json.hpp>
#include <fstream>

namespace scal {

// JSON 站位表装载
static std::vector<StationTarget> loadStationsFromJson(
    const char* jsonPath, const scal::StereoRig& rig,
    const scal::BoardSpec& spec, std::vector<std::string>& notes) {
    std::ifstream f(jsonPath, std::ios::binary);
    if (!f) throw std::runtime_error(std::string("loadStationsFromJson: 无法打开 ") + jsonPath);
    nlohmann::json j;
    try { f >> j; } catch (const std::exception& e) {
        throw std::runtime_error(std::string("loadStationsFromJson: JSON 解析失败 ") + e.what());
    }
    if (!j.contains("stations") || !j["stations"].is_array() || j["stations"].empty())
        throw std::runtime_error("loadStationsFromJson: 缺少 stations 数组");

    // 距离补偿参数（可缺省）
    const double distCompThresh = j.value("distCompThresh", 18.0);
    const double distCompMm = j.value("distCompMm", -8.0);

    const RectCtx rect = makeRectCtx(rig.Rrl, rig.trl);
    // 261128 统一锚质心（板系 mm）——新标准板 4 锚（1 格位＋3 网格外）
    cv::Vec3d c0(0, 0, 0);
    for (const auto& p : spec.anchorsMm()) c0 += cv::Vec3d(p.x, p.y, 0.0);
    c0 = c0 * (1.0 / std::max<size_t>(1, spec.anchorCount()));

    std::vector<StationTarget> out;
    for (size_t i = 0; i < j["stations"].size(); ++i) {
        const auto& s = j["stations"][i];
        if (!s.contains("tilt") || !s.contains("azimuth") || !s.contains("distance"))
            throw std::runtime_error("loadStationsFromJson: 站 #" + std::to_string(i) + " 缺 tilt/azimuth/distance");
        StationTarget t;
        t.id = (int)i;
        t.tiltDeg = s["tilt"].get<double>();
        t.azimuthDeg = s["azimuth"].get<double>();
        t.zMm = s["distance"].get<double>();
        const double roll = s.value("roll", 0.0);
        const double zComp = t.tiltDeg >= distCompThresh ? t.zMm + distCompMm : t.zMm;
        const cv::Matx33d Rr = tiltAzRoll(t.tiltDeg, t.azimuthDeg, roll);
        const cv::Vec3d tRect = rect.Q * rect.CmidMm + cv::Vec3d(0, 0, zComp)
            - cv::Vec3d(Rr(0,0)*c0(0) + Rr(0,1)*c0(1),
                        Rr(1,0)*c0(0) + Rr(1,1)*c0(1),
                        Rr(2,0)*c0(0) + Rr(2,1)*c0(1));
        t.R = rect.Q.t() * Rr;
        t.t = rect.Q.t() * tRect;
        out.push_back(t);
    }
    notes.push_back("JSON 站位表: " + std::string(jsonPath) + "（" +
                    std::to_string(out.size()) + " 站）");
    return out;
}

// 可见性检查（261128 统一锚表口径——沿用 261122 用户裁定「只查锚」语义：
// 锚是编号指纹的必需特征；边缘格点出画不阻断（部分板可编号，PnP 点数门
// 在 gateStation 运行期把关 ≥10）。新板 4 锚聚心亦然——角点实证 25/25 站
// 全过，锚检查自然通过）
static std::string stationViolations(const StationTarget& t,
                                     const scal::StereoRig& rig,
                                     const scal::BoardSpec& spec,
                                     int width, int height) {
    for (const auto& d : spec.anchorsMm()) {
        const double zc = t.R(2,0)*d.x + t.R(2,1)*d.y + t.t(2);
        if (zc < 50) return "锚点太近";
        const double u = rig.camL.fx * (t.R(0,0)*d.x + t.R(0,1)*d.y + t.t(0)) / zc + rig.camL.cx;
        const double v = rig.camL.fy * (t.R(1,0)*d.x + t.R(1,1)*d.y + t.t(1)) / zc + rig.camL.cy;
        const double marg = spec.bigDotRadiusMm * rig.camL.fx / zc + 10.0;
        if (u < marg || u > width - marg || v < marg || v > height - marg)
            return "锚点出画";
    }
    return "";
}

std::vector<StationTarget> buildStations(const char* kind, const scal::StereoRig& rig,
                                          const scal::BoardSpec& spec, int width,
                                          int height, std::vector<std::string>& skippedNotes) {
    skippedNotes.clear();
    const std::string k = kind ? kind : "";
    const bool t25m = (k == "t25m") || (k == "t25" && width == 1688);
    const bool frontal = (k == "frontal");
    // 261123 JSON 站位表：kind="file:<路径>" 或 "file"（缺省 config/client_stations.json）
    const bool fromFile = k.rfind("file", 0) == 0;
    if (!fromFile && k != "rigel24" && k != "t25" && k != "t25m" && !frontal)
        throw std::runtime_error("buildStations: 未知 kind '" + k + "'");

    if (fromFile) {
        std::string path = k.size() > 5 ? k.substr(5) : "";
        if (path.empty())
            path = "config/client_stations.json";   // 相对路径（工作目录）
        return loadStationsFromJson(path.c_str(), rig, spec, skippedNotes);
    }

    struct Spec { double th, az, Z, roll; };
    std::vector<Spec> specs;
    if (frontal) {
        // 261122 测试模式：单一正对站（tilt=0）——表盘读数＝绝对角度，单轴测试基准
        specs.push_back({0.0, 0.0, 400.0, 0.0});
    } else if (k == "rigel24") {
        const double baseMm = 300.0;
        for (int i = 0; i < 16; ++i) specs.push_back({0.0, 0.0, baseMm - 60.0 + 10.0*i, 0.0});
        specs.push_back({10.0, 90.0, baseMm, 0.0});  specs.push_back({20.0, 90.0, baseMm, 0.0});
        specs.push_back({10.0, 270.0, baseMm, 0.0}); specs.push_back({20.0, 270.0, baseMm, 0.0});
        specs.push_back({10.0, 180.0, baseMm, 0.0}); specs.push_back({20.0, 180.0, baseMm, 0.0});
        specs.push_back({10.0, 0.0, baseMm, 0.0});   specs.push_back({20.0, 0.0, baseMm, 0.0});
    } else {
        double zMain = 350.0, zNear = 300.0, zFar = 400.0;
        if (t25m) { zMain = 400.0; zNear = 250.0; zFar = 550.0; }
        for (double th : {5.0, 12.0, 18.0, 24.0, 30.0})
            for (double az : {0.0, 90.0, 180.0, 270.0})
                specs.push_back({th, az, zMain, 0.0});
        specs.push_back({15.0, 45.0, zNear + 50.0, 180.0});   // 261123 st20 修正：250→300（FOV 检查五锚出画）
        specs.push_back({25.0, 225.0, zNear, 180.0});
        specs.push_back({8.0, 315.0, zFar, 0.0});
        specs.push_back({20.0, 135.0, zFar, 180.0});
        specs.push_back({28.0, 45.0, zFar, 0.0});
    }

    // 方案 B（261122）：站位在【校正系】构造——tilt/az＝板法线 vs 校正光轴（用户体感角）；
    // 五锚质心落在基线中点正前 zMm → 门控目标距离读数＝名义值。
    // 261123 高倾角距离补偿：实机数据显示 tilt 越大 dDist 越偏正（用户自然后退），
    // tilt≥18° 的站目标 Z 补偿 −8mm（预判性收紧，让用户实际位置更接近名义值）。
    // 左系表达（R/t）由 Q⁻¹ 换算，供 solvePnP 对比与可见性检查。
    const RectCtx rect = makeRectCtx(rig.Rrl, rig.trl);
    cv::Vec3d c0(0, 0, 0);   // 五锚质心（板系 mm）
    for (const auto& bd : spec.bigDots) {
        const auto p = spec.dotAt(bd.x, bd.y);
        c0 += cv::Vec3d(p.x, p.y, 0.0);
    }
    c0 = c0 * (1.0 / std::max<size_t>(1, spec.bigDots.size()));
    std::vector<StationTarget> all, kept;
    for (size_t i = 0; i < specs.size(); ++i) {
        StationTarget t;
        t.id = (int)i;
        const double zComp = specs[i].th >= 18.0 ? specs[i].Z - 8.0 : specs[i].Z;
        const cv::Matx33d Rr = tiltAzRoll(specs[i].th, specs[i].az, specs[i].roll);  // 校正系
        const cv::Vec3d tRect = rect.Q * rect.CmidMm + cv::Vec3d(0, 0, zComp)
            - cv::Vec3d(Rr(0,0)*c0(0) + Rr(0,1)*c0(1),
                        Rr(1,0)*c0(0) + Rr(1,1)*c0(1),
                        Rr(2,0)*c0(0) + Rr(2,1)*c0(1));
        t.R = rect.Q.t() * Rr;      // 板→左相机
        t.t = rect.Q.t() * tRect;
        t.zMm = specs[i].Z;
        t.tiltDeg = specs[i].th;
        t.azimuthDeg = specs[i].az;
        all.push_back(t);
    }
    for (const auto& t : all) {
        if (t25m || frontal) { kept.push_back(t); continue; }  // t25m/frontal 不做全板过滤
        const auto why = stationViolations(t, rig, spec, width, height);
        if (why.empty()) kept.push_back(t);
        else skippedNotes.push_back(why);
    }
    return kept;
}

}  // namespace scal
