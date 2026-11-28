# 配置播种（仅缺失时，不覆盖现场档）——261002 定版：
#   camera.json        装机口径基线（含对比度 contrastLeft/Right）——工厂标定 GUI
#                      调好的值经「导出→拷贝到扫描机 config\」落地，构建不得覆盖
#   calibration.json / laser_calib.json  出厂标定基线——exe 侧重标定后的本地档优先
#   fc_testdata.json   五链测试数据回放开关（enabled/dir）——现场在 exe 侧 config\
#                      改 enabled=false 即回在线模式，构建不得覆盖
# 背景：原 POST_BUILD 里 camera.json 用 copy_if_different 每次覆盖——工厂 GUI
#   导出/人工放置的值被重编冲掉（同机与跨机两种交付都被破坏）。
# 用法：cmake -DSRC=<仓库根> -DDEST=<exe 输出目录> -P seed_config.cmake
if(NOT DEFINED SRC OR NOT DEFINED DEST)
    message(FATAL_ERROR "seed_config.cmake 需要 -DSRC=<仓库根> -DDEST=<exe 输出目录>")
endif()

if(NOT EXISTS "${DEST}/config/camera.json")
    file(COPY "${SRC}/config/camera.json" DESTINATION "${DEST}/config")
    message(STATUS "seed: camera.json -> ${DEST}/config/")
endif()
if(NOT EXISTS "${DEST}/config/calibration.json")
    file(COPY "${SRC}/config/calibration.json" DESTINATION "${DEST}/config")
    message(STATUS "seed: calibration.json -> ${DEST}/config/")
endif()
if(NOT EXISTS "${DEST}/config/laser_calib.json")
    file(COPY "${SRC}/config/laser_calib.json" DESTINATION "${DEST}/config")
    message(STATUS "seed: laser_calib.json -> ${DEST}/config/")
endif()
if(NOT EXISTS "${DEST}/config/fc_testdata.json")
    file(COPY "${SRC}/config/fc_testdata.json" DESTINATION "${DEST}/config")
    message(STATUS "seed: fc_testdata.json -> ${DEST}/config/")
endif()

# 261128 客户端标定（校准设备按钮——AppContext 按相对路径 config/client_*.json 装载）：
#   client_board.json / client_stations.json  产品定义（新标准板/站位表）——随仓库走，
#                      copy_if_different 每次同步（定义变更须下发，非现场调参）
#   client_intrinsics.json  本机内外参（源自本机 calibration.json 提取）——仅缺失时播种，
#                      与 calibration.json 同为现场档，构建不得覆盖
configure_file("${SRC}/config/client_board.json" "${DEST}/config/client_board.json" COPYONLY)      # 内容不同才覆盖
configure_file("${SRC}/config/client_stations.json" "${DEST}/config/client_stations.json" COPYONLY)
message(STATUS "seed: client_board.json / client_stations.json -> ${DEST}/config/ (同步)")
if(NOT EXISTS "${DEST}/config/client_intrinsics.json")
    file(COPY "${SRC}/config/client_intrinsics.json" DESTINATION "${DEST}/config")
    message(STATUS "seed: client_intrinsics.json -> ${DEST}/config/")
endif()
