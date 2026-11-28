// 261128 同步自沙盒 sandbox/sandbox_client_calib（新标准板/PnP 消歧/单判据容差真机验证版）
// ——仅 include 路径与命名空间适配；算法与沙盒逐字一致
// board_config.cpp -- 客户端标定板配置装载实现
// nlohmann 解析＋逐字段校验（设计文档 2026-11-21-板范围激光门控 §2 板参数配置化）：
//   未知键（如 _comment）忽略——JSON 对象按需取键，天然不拒新键。
//   bigDots＝[col,row] 格位锚（界内互异）→ Point2i(x=col, y=row)（BoardSpec 约定）。
// 261128 新标准板（6×7＠35/45 双间距＋4 锚 3 个网格外＋3 缺孔）扩展：
//   - pitchXMm/pitchYMm 可选（缺省 0＝回退正方形 pitchMm——旧板兼容）
//   - bigDotMm 可选：[[x,y],...] 板 mm 网格外锚（与 bigDots 合计 4..8）
//   - missingDots 可选：[[col,row],...] 缺孔格位
//   - bigDots 从「恰 5 个」放宽为「0..5 个」（格位锚）；总锚数门 4..8
#include "board_config.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>

namespace scal {
namespace {

[[noreturn]] void fail(const std::string& path, const std::string& what) {
    throw std::runtime_error("loadClientBoard(" + path + "): " + what);
}

int requireInt(const nlohmann::json& j, const char* field, const std::string& path) {
    if (!j.contains(field)) fail(path, std::string("缺少字段 ") + field);
    const auto& v = j.at(field);
    if (!v.is_number_integer()) fail(path, std::string(field) + " 必须是整数");
    return v.get<int>();
}

double requireNum(const nlohmann::json& j, const char* field, const std::string& path) {
    if (!j.contains(field)) fail(path, std::string("缺少字段 ") + field);
    const auto& v = j.at(field);
    if (!v.is_number()) fail(path, std::string(field) + " 必须是数值");
    return v.get<double>();
}

double optionalNum(const nlohmann::json& j, const char* field, double dflt,
                   const std::string& path) {
    if (!j.contains(field)) return dflt;
    const auto& v = j.at(field);
    if (!v.is_number()) fail(path, std::string(field) + " 必须是数值");
    return v.get<double>();
}

std::string num(double v) {  // 校验消息里的数值格式化（避免 locale 依赖）
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%g", v);
    return buf;
}

}  // namespace

ClientBoardConfig loadClientBoard(const std::string& jsonPath) {
    std::ifstream f(jsonPath, std::ios::binary);
    if (!f) fail(jsonPath, "文件无法打开");

    nlohmann::json j;
    try {
        f >> j;
    } catch (const std::exception& e) {
        fail(jsonPath, std::string("JSON 解析失败：") + e.what());
    }
    if (!j.is_object()) fail(jsonPath, "顶层必须是 JSON 对象");

    ClientBoardConfig cfg;
    scal::BoardSpec& s = cfg.spec;
    s.cols = requireInt(j, "cols", jsonPath);
    s.rows = requireInt(j, "rows", jsonPath);
    s.pitchMm = requireNum(j, "pitchMm", jsonPath);
    s.dotRadiusMm = requireNum(j, "dotRadiusMm", jsonPath);
    s.bigDotRadiusMm = requireNum(j, "bigDotRadiusMm", jsonPath);
    cfg.boardMarginMm = requireNum(j, "boardMarginMm", jsonPath);
    // 261128 双间距（可选；0＝正方形回退）
    s.pitchXMm = optionalNum(j, "pitchXMm", 0.0, jsonPath);
    s.pitchYMm = optionalNum(j, "pitchYMm", 0.0, jsonPath);

    if (s.cols < 3 || s.rows < 3)
        fail(jsonPath, "cols/rows 必须 >=3（当前 " + std::to_string(s.cols) + "x" +
             std::to_string(s.rows) + "）");
    if (!(s.pitchMm > 0.0)) fail(jsonPath, "pitchMm 必须 >0（当前 " + num(s.pitchMm) + "）");
    if (s.pitchXMm < 0.0 || s.pitchYMm < 0.0)
        fail(jsonPath, "pitchXMm/pitchYMm 必须 >=0（0=回退 pitchMm；当前 " +
             num(s.pitchXMm) + "/" + num(s.pitchYMm) + "）");
    if (s.pitchXMm > 0.0 && s.pitchYMm <= 0.0)
        fail(jsonPath, "pitchXMm 与 pitchYMm 须成对设置");
    if (s.pitchYMm > 0.0 && s.pitchXMm <= 0.0)
        fail(jsonPath, "pitchXMm 与 pitchYMm 须成对设置");
    if (!(s.pitchX() > 0.0) || !(s.pitchY() > 0.0))
        fail(jsonPath, "实际间距 pitchX/pitchY 必须 >0");
    if (!(s.dotRadiusMm > 0.0))
        fail(jsonPath, "dotRadiusMm 必须 >0（当前 " + num(s.dotRadiusMm) + "）");
    if (!(s.bigDotRadiusMm > 0.0))
        fail(jsonPath, "bigDotRadiusMm 必须 >0（当前 " + num(s.bigDotRadiusMm) + "）");
    const double pitchMin = std::min(s.pitchX(), s.pitchY());
    if (s.bigDotRadiusMm + s.dotRadiusMm > pitchMin)
        fail(jsonPath, "bigDotRadiusMm+dotRadiusMm <= min(pitchX,pitchY) 防相邻粘连（当前 " +
             num(s.bigDotRadiusMm) + "+" + num(s.dotRadiusMm) + " vs " + num(pitchMin) + "）");
    if (!(cfg.boardMarginMm >= 0.0))
        fail(jsonPath, "boardMarginMm 必须 >=0（当前 " + num(cfg.boardMarginMm) + "）");

    // bigDots：0..5 个 [col,row] 格位锚，界内且互异（261128 从恰 5 放宽——
    // 新标准板 4 锚中仅 1 个在格位）
    if (!j.contains("bigDots")) fail(jsonPath, "缺少字段 bigDots");
    const auto& bd = j.at("bigDots");
    if (!bd.is_array() || bd.size() > 5)
        fail(jsonPath, "bigDots 必须是 0..5 个 [col,row] 的数组（当前 " +
             std::to_string(bd.is_array() ? bd.size() : (size_t)0) + " 个）");
    for (const auto& e : bd) {
        if (!e.is_array() || e.size() != 2 ||
            !e[0].is_number_integer() || !e[1].is_number_integer())
            fail(jsonPath, "bigDots 元素必须是 [col,row] 整数对");
        const int c = e[0].get<int>();
        const int r = e[1].get<int>();
        if (c < 0 || c >= s.cols || r < 0 || r >= s.rows)
            fail(jsonPath, "bigDots 格位 [" + std::to_string(c) + "," + std::to_string(r) +
                 "] 越界（板 " + std::to_string(s.cols) + "x" + std::to_string(s.rows) + "）");
        for (const auto& p : s.bigDots)
            if (p.x == c && p.y == r)
                fail(jsonPath, "bigDots 格位 [" + std::to_string(c) + "," + std::to_string(r) +
                     "] 重复");
        s.bigDots.push_back(cv::Point2i(c, r));  // x=col（沿 cols），y=row（沿 rows）
    }

    // bigDotMm：0..8 个 [x,y] 板 mm 网格外锚（可选；新标准板 3 个）
    if (j.contains("bigDotMm")) {
        const auto& bm = j.at("bigDotMm");
        if (!bm.is_array() || bm.size() > 8)
            fail(jsonPath, "bigDotMm 必须是 0..8 个 [x,y] mm 数组");
        for (const auto& e : bm) {
            if (!e.is_array() || e.size() != 2 || !e[0].is_number() || !e[1].is_number())
                fail(jsonPath, "bigDotMm 元素必须是 [x,y] 数值对（板 mm）");
            s.bigDotMm.push_back(cv::Point2d(e[0].get<double>(), e[1].get<double>()));
        }
    }
    // 总锚数门：4..8（numberBoard 口径）
    const int totalAnchors = (int)(s.bigDots.size() + s.bigDotMm.size());
    if (totalAnchors < 4 || totalAnchors > 8)
        fail(jsonPath, "格位锚 bigDots＋网格外锚 bigDotMm 合计须 4..8（当前 " +
             std::to_string(totalAnchors) + "）");
    // 网格外锚范围粗检：板点阵区外扩一档内（防配置手滑写错量级）
    {
        const double hx = s.cols * s.pitchX() / 2.0 + s.pitchX();
        const double hy = s.rows * s.pitchY() / 2.0 + s.pitchY();
        for (const auto& a : s.bigDotMm)
            if (std::abs(a.x) > hx || std::abs(a.y) > hy)
                fail(jsonPath, "bigDotMm 锚 (" + num(a.x) + "," + num(a.y) +
                     ") 超出点阵区外扩一档（±" + num(hx) + "/±" + num(hy) + "）");
    }

    // missingDots：0..cols*rows/4 个 [col,row] 缺孔格位（可选；新标准板 3 个）
    if (j.contains("missingDots")) {
        const auto& md = j.at("missingDots");
        if (!md.is_array() || md.size() > (size_t)(s.cols * s.rows / 4))
            fail(jsonPath, "missingDots 必须是 0.." + std::to_string(s.cols * s.rows / 4) +
                 " 个 [col,row] 数组");
        for (const auto& e : md) {
            if (!e.is_array() || e.size() != 2 ||
                !e[0].is_number_integer() || !e[1].is_number_integer())
                fail(jsonPath, "missingDots 元素必须是 [col,row] 整数对");
            const int c = e[0].get<int>();
            const int r = e[1].get<int>();
            if (c < 0 || c >= s.cols || r < 0 || r >= s.rows)
                fail(jsonPath, "missingDots 格位 [" + std::to_string(c) + "," +
                     std::to_string(r) + "] 越界");
            for (const auto& p : s.missingDots)
                if (p.x == c && p.y == r)
                    fail(jsonPath, "missingDots 格位 [" + std::to_string(c) + "," +
                         std::to_string(r) + "] 重复");
            for (const auto& g : s.bigDots)
                if (g.x == c && g.y == r)
                    fail(jsonPath, "missingDots 格位 [" + std::to_string(c) + "," +
                         std::to_string(r) + "] 与 bigDots 冲突");
            s.missingDots.push_back(cv::Point2i(c, r));
        }
    }
    // 剩余小点至少 8 个（PnP/编号下限）
    if (s.cols * s.rows - (int)s.missingDots.size() - (int)s.bigDots.size() < 8)
        fail(jsonPath, "剩余小点不足 8（cols*rows-missing-bigDots）");
    return cfg;
}

}  // namespace scal
