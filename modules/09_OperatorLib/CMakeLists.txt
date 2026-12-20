# OperatorLib：全部算子（core/calibration/scanning/global_optim/PostProcessing/Photogrammetry）一个库
#
# 来源：3DSCANNER 工程机械迁移（命名空间保留 calib::）＋ PCMP 沙盒网格四族移植（261121 M0）＋ 摄影测量算子族（261122 骨架）
# 范围：core/{common,vision,laser,marker} + calibration/算子 + scanning/{preprocess,laser,fusion,global_optim} + PostProcessing/（后处理网格四族）+ Photogrammetry/（摄影测量三算子）
# 不含：pipeline/（workflow 编排）、scheduler/（infra）、bench/benchmark

# === 收集所有源（glob + 分类：库源 / 测试 / 排除）===
file(GLOB_RECURSE OP_ALL_CPP
    "${CMAKE_CURRENT_SOURCE_DIR}/core/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/calibration/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/scanning/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/PostProcessing/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/Photogrammetry/*.cpp")
file(GLOB_RECURSE OP_ALL_CU
    "${CMAKE_CURRENT_SOURCE_DIR}/core/*.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/calibration/*.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/scanning/*.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/PostProcessing/*.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/Photogrammetry/*.cu")

set(OP_SOURCES "")
set(OP_TESTS "")
foreach(f ${OP_ALL_CPP} ${OP_ALL_CU})
    if(f MATCHES "/tests/test_[^/]*\\.cpp$")
        list(APPEND OP_TESTS ${f})
    elseif(f MATCHES "/tests/|bench_|benchmark_|example_usage")
        # 跳过：bench/benchmark/非 test_ 的 tests 目录内文件
    elseif(f MATCHES "gba_dataset_runner\\.cpp$")
        # 独立 exe，不入库
    elseif(f MATCHES "cmtt_regen\\.cpp$")
        # 独立 exe（CMTT 温表再生工具），不入库
    elseif(f MATCHES "client_calib_offline\\.cpp$")
        # 独立 exe（客户端标定计算链离线入口，261128），不入库
    else()
        list(APPEND OP_SOURCES ${f})
    endif()
endforeach()

# 收集所有含头文件的目录 → include 路径（复刻 3DSCANNER 各算子 PUBLIC include 自目录的行为，
# 使跨算子 include 如 plane_map_temp_table → plane_map_cuda.h 可解析）
file(GLOB_RECURSE OP_HEADERS
    "${CMAKE_CURRENT_SOURCE_DIR}/core/*.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/calibration/*.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/scanning/*.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/PostProcessing/*.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/Photogrammetry/*.h")
set(OP_INC_DIRS "")
foreach(h ${OP_HEADERS})
    get_filename_component(d ${h} DIRECTORY)
    list(APPEND OP_INC_DIRS ${d})
endforeach()
list(REMOVE_DUPLICATES OP_INC_DIRS)

# === BUILD_GLOBAL_OPTIM 关时剔除 GBA 源（依赖 Ceres）===
if(NOT BUILD_GLOBAL_OPTIM)
    list(FILTER OP_SOURCES EXCLUDE REGEX "global_ba_cpu\\.cpp$")
endif()

# ============================================================================
# 261220 Debug 配置导出表超限修复（LNK1189「导出项超过 65535 个」）
# CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS 在链接期从 .obj 自动生成全量导出（根 CMakeLists）。Debug
# 下 /Ob0 不内联 inline/模板函数，STL／Eigen／cv／nlohmann 的内部模板实例全成外部符号——实测
# Debug 88,433 个（Release 34,927 个），超出 PE 导出表上限 65,535，OperatorLib 链接失败
# （Debug 配置此前从未在本树编过）。这些符号没有任何消费者跨 DLL 引用（消费者在各自 TU 里
# 自行实例化）。最小修法：本目录 Debug 配置把 /Ob0 换成 /Ob1——仍 /Od，只内联标记为 inline
# 的函数。仅 09 目录作用域（OperatorLib 及其测试）；Release 不变。代价：Debug 下不能单步
# 进 inline 函数。
# ============================================================================
if(MSVC)
    string(REPLACE "/Ob0" "/Ob1" CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG}")
endif()

# ============================================================================
add_library(OperatorLib ${JMW_MODULE_LIB_TYPE} ${OP_SOURCES})
target_include_directories(OperatorLib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}          # #include "core/common/calib_types.h"
    ${CMAKE_CURRENT_SOURCE_DIR}/api      # #include "jmw_op_contract.h"（发布契约面）
    ${CMAKE_CURRENT_SOURCE_DIR}/core     # #include "common/calib_types.h"（3DSCANNER 风格）
    ${CMAKE_CURRENT_SOURCE_DIR}/scanning # #include "zg/zg_types.h" 等（261212 自 zg_chain 迁入）
    ${CMAKE_CURRENT_SOURCE_DIR}/scanning/zg/fusion/include       # #include "vf/vf_api.h"
    ${CMAKE_CURRENT_SOURCE_DIR}/scanning/zg/fusion_orig/include  # #include "zfo/zfo_api.h"
    ${CMAKE_SOURCE_DIR}                  # 工程根
    ${OP_INC_DIRS}                       # 各算子自目录（跨算子 include）
    ${CMAKE_CURRENT_SOURCE_DIR}/PostProcessing/mesh_hole_fill/mhf/include   # hole_filler_pro/* 移植库（261121 M2）
    ${CMAKE_CURRENT_SOURCE_DIR}/calibration/client_compute   # 客户端标定计算链（camera/ laser/ pipeline/ loader/ 相对包含，261128）
)
# 261031 D1-lite 契约指纹：闭包＝自身＋base（exe→07→09 守护链的末梢）
jmw_add_contract(OperatorLib op ${CMAKE_CURRENT_SOURCE_DIR}
    EXTRA_DIRS ${CMAKE_SOURCE_DIR}/base)
# 261205 现场排障：链接期产出 PDB（仅公共符号——源码未开 /Zi；代码与优化不变）
# ——Release 下 DLL 此前无 PDB，真机崩溃调用栈只见「未知」。
if(MSVC)
    target_link_options(OperatorLib PRIVATE /DEBUG /INCREMENTAL:NO)
endif()

target_link_libraries(OperatorLib PUBLIC
    ${OpenCV_LIBS}
    Eigen3::Eigen
    spdlog::spdlog
    nlohmann_json::nlohmann_json
)

# === OpenMP（261117 W1 自 fc 启用）==========================================
# 服务：PJC 解析雅可比/C2 按线并行＋CMTT 档级并行＋curve_map 行级并行。
# 线程数无关确定性红线不变（CMTT 硬规则 #8：嵌套并行禁用＋档独立槽位＋串行组装；
# fc 侧 1/4/8 线程 sha256 对拍先例）。勿开 OMP_NESTED。
find_package(OpenMP REQUIRED COMPONENTS CXX)   # 261120 修：限定 CXX——工程启用 CUDA 语言后 FindOpenMP 会连带探测 OpenMP_CUDA（nvcc 不支持探测）致整包失败
target_link_libraries(OperatorLib PRIVATE OpenMP::OpenMP_CXX)

# curve_map_cuda 等价性红线（fc fc2_curve_map_cuda 同款目的）：-fmad=false
# 保与 CPU 版逐条目等价；仅此一文件专用，禁波及全库既有算子旗标。
set_source_files_properties(
    "${CMAKE_CURRENT_SOURCE_DIR}/calibration/laser_calib/curve_map_cuda/curve_map_cuda.cu"
    PROPERTIES COMPILE_OPTIONS "-fmad=false")

if(BUILD_CUDA)
    target_compile_definitions(OperatorLib PUBLIC BUILD_CUDA=1)
    # 261212 ZG GPU 融合/三维化（vfg_engine.cpp 纯 C++ TU 引 cuda_runtime.h；-fmad=false 仅限 zg GPU 单元）
    find_package(CUDAToolkit REQUIRED)
    target_include_directories(OperatorLib PUBLIC ${CUDAToolkit_INCLUDE_DIRS})
    file(GLOB ZG_FMAD_CU
        "${CMAKE_CURRENT_SOURCE_DIR}/scanning/zg/fusion/gpu/*.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/scanning/zg/triangulate/*.cu")
    if(ZG_FMAD_CU)
        set_source_files_properties(${ZG_FMAD_CU} PROPERTIES COMPILE_OPTIONS "-fmad=false")
    endif()
else()
    target_compile_definitions(OperatorLib PUBLIC BUILD_CUDA=0)
endif()

# laser_match_scan 内部计时开关（target 级，仅该算子源文件引用，与 3DSCANNER 一致）
target_compile_definitions(OperatorLib PRIVATE LM_ENABLE_TIMING=1)

# calibration/scanning 源文件体量大，MSVC 需 /bigobj
# 注意：CUDA 源（.cu，如 pose_optimize_cuda_impl.cu 的 Eigen bdcSvd 重模板实例化）
# 必须经 -Xcompiler 把 /bigobj 传给宿主编译器，否则报 C1128（节数超限）
if(MSVC)
    target_compile_options(OperatorLib PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/bigobj>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
endif()

# === Ceres（GBA + projector_joint_calib 可选后端）===
if(BUILD_GLOBAL_OPTIM)
    target_link_libraries(OperatorLib PUBLIC ceres)
    target_compile_definitions(OperatorLib PUBLIC BUILD_CERES=1)
endif()

# === gba_dataset_runner exe（GBA 离线工具，含 main）===
if(BUILD_GLOBAL_OPTIM)
    add_executable(gba_dataset_runner
        ${CMAKE_CURRENT_SOURCE_DIR}/scanning/global_optim/gba_dataset_runner.cpp)
    target_link_libraries(gba_dataset_runner PRIVATE OperatorLib ceres Eigen3::Eigen)
    if(MSVC)
        target_compile_options(gba_dataset_runner PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/bigobj>)
    endif()
    jmw_deploy_crt(gba_dataset_runner)   # 部署 VS2022 CRT DLL（OpenCV 运行时依赖）
endif()

# === cmtt_regen exe（CMTT 温表再生入口工具，261117 W1）=====================
# 补产线 09 侧"生成器零调用方"缺口：装机位/产物 JSON 三源 → CMTT sidecar。
# 档位/深度窗/rowStep 全参数化（默认＝2026-10-13 产线终态定稿口径）。
add_executable(cmtt_regen
    ${CMAKE_CURRENT_SOURCE_DIR}/calibration/laser_calib/cmtt_cuda/cmtt_regen.cpp)
target_link_libraries(cmtt_regen PRIVATE OperatorLib)
if(MSVC)
    target_compile_options(cmtt_regen PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/bigobj>)
endif()
jmw_deploy_crt(cmtt_regen)

# === client_calib_offline exe（客户端标定计算链离线入口，261128）=====================
# 不接设备：读采集会话 → 主程序同一份计算代码（runClientCalibCompute）→ 落盘＋精度摘要。
# 算法迭代用已采会话离线验证（结果与主程序流程一致）；计算链本体编入 OperatorLib。
add_executable(client_calib_offline
    ${CMAKE_CURRENT_SOURCE_DIR}/calibration/client_compute/client_calib_offline.cpp)
target_link_libraries(client_calib_offline PRIVATE OperatorLib)
if(BUILD_CUDA)
    target_link_libraries(client_calib_offline PRIVATE CUDA::cudart)   # 已封进 DLL，须显式链
endif()
jmw_deploy_crt(client_calib_offline)

# === exp_threshold_dump（261206 实验·两尺度阈值验证工具；不入 ctest）=====================
# 用真实分离算子跑一批灰度帧，导出激光/标志点掩膜与激光原始掩膜（PNG），供离线评估脚本按原型测试
# 同一口径统计指标。实验分支专用：EXCLUDE_FROM_ALL，显式 --target 构建；随实验结论去留。
if(BUILD_CUDA)   # 依赖 CUDA 版分离算子：BUILD_CUDA=OFF 时算子未编译，目标不定义（261206 代码审查）
add_executable(exp_threshold_dump EXCLUDE_FROM_ALL
    ${CMAKE_CURRENT_SOURCE_DIR}/scanning/preprocess/mask_separation/tests/exp_threshold_dump.cpp)
target_link_libraries(exp_threshold_dump PRIVATE OperatorLib CUDA::cudart)   # 已封进 DLL，须显式链
jmw_deploy_crt(exp_threshold_dump)
endif()

# ============================================================================
# 算子单测：每文件一个 exe + 注册 ctest
# ============================================================================
if(BUILD_TESTS)
    foreach(t ${OP_TESTS})
        get_filename_component(tname ${t} NAME_WE)
        add_executable(${tname} ${t})
        target_link_libraries(${tname} PRIVATE OperatorLib GTest::gtest_main)
        target_include_directories(${tname} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/core
            ${CMAKE_SOURCE_DIR})
        # 【V4/V5 回迁 261115】真数据用例的数据集根＝沙盒目录（不入 git 的检出上
        # 文件缺席→用例自 GTEST_SKIP；SCR_SOURCE_DIR 原为沙盒 CMake 专属定义）
        # 【261122 摄影 G1】JMW_TESTDATA_SOURCE_DIR＝根 test_data/（同样不入库，
        # 缺席→SKIP；消费方 test_photogram_golden，定位方式与 SCR_PCMP 同款）
        target_compile_definitions(${tname} PRIVATE
            SCR_SOURCE_DIR="${CMAKE_SOURCE_DIR}/sandbox/fullgpu_optimize"
            SCR_PCMP_SOURCE_DIR="${CMAKE_SOURCE_DIR}/sandbox/PointCloudMeshPostProcessing"
            JMW_TESTDATA_SOURCE_DIR="${CMAKE_SOURCE_DIR}/test_data"
            # 【261129 摄影 Task 8】实档 config/photogrammetry.json 权威源（入库交付）
            JMW_CONFIG_SOURCE_DIR="${CMAKE_SOURCE_DIR}/config")
        # CUDA 测试开关（与 3DSCANNER 一致；无害于纯 CPU 测试）
        target_compile_definitions(${tname} PRIVATE WITH_CUDA_TESTS=$<BOOL:${BUILD_CUDA}>)
        # 261005 DLL 化补账：纯 cpp 测试直接调 cudaDeviceReset 等 cudart API
        #（静态时代经 OperatorLib 静态 obj 引用被动进链；DLL 化后算子符号
        # 已封进 DLL，须显式链 CUDA::cudart。含 .cu 的测试目标 CMake 自动带，多链幂等）
        if(BUILD_CUDA)
            target_link_libraries(${tname} PRIVATE CUDA::cudart)
        endif()
        if(MSVC)
            target_compile_options(${tname} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/bigobj>)
        endif()
        if(BUILD_GLOBAL_OPTIM)
            target_link_libraries(${tname} PRIVATE ceres)
        endif()
        add_test(NAME ${tname} COMMAND ${tname})
        jmw_deploy_crt(${tname})            # 部署 VS2022 CRT DLL（OpenCV 运行时依赖）
    endforeach()
endif()

# === 261212 自 zg_chain 沙盒移植：实时三角面预览引擎（独立 DLL，CUDA 分离编译）===
if(BUILD_CUDA)
    add_subdirectory(live_mesh)
endif()
