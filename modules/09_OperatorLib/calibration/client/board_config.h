// 261128 同步自沙盒 sandbox/sandbox_client_calib（新标准板/PnP 消歧/单判据容差真机验证版）
// ——仅 include 路径与命名空间适配；算法与沙盒逐字一致
// board_config.h -- 客户端标定板参数配置装载（config/client_board.json；真实值到位只改文件）
#pragma once
#include "client_calib_types.h"
#include <string>
namespace scal {
struct ClientBoardConfig {
    scal::BoardSpec spec;
    double boardMarginMm = 15.0;
};
// 解析失败/字段非法抛 std::runtime_error（带字段名）；忽略未知键（如 _comment）
ClientBoardConfig loadClientBoard(const std::string& jsonPath);
}
