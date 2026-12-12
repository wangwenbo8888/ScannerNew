# ============================================================================
# LiveMeshEngine — 261212 自 zg_chain 沙盒移植：实时三角面预览引擎（独立 DLL）
# ----------------------------------------------------------------------------
# 独立分离编译（CUDA_SEPARABLE_COMPILATION ON），与 OperatorLib.dll 解耦，
# 不污染主算子库 46 个算子的 CUDA 编译标志和契约指纹。
# 上游冻结件 im/src/gpu/* 19 文件逐字节不改。
# ============================================================================
if(NOT BUILD_CUDA)
    return()
endif()

set(IM_GPU_DIR "${CMAKE_CURRENT_SOURCE_DIR}/im/src/gpu")
set(IM_GPU_KERNELS
    "${IM_GPU_DIR}/gpu_globals.cu"
    "${IM_GPU_DIR}/reset_kernels.cu"
    "${IM_GPU_DIR}/insert_tri_cubes.cu"
    "${IM_GPU_DIR}/mc_shortv.cu"
    "${IM_GPU_DIR}/find_neighbors.cu"
    "${IM_GPU_DIR}/interp_sd.cu"
    "${IM_GPU_DIR}/blur_insert_keys.cu"
    "${IM_GPU_DIR}/insert_frame_points.cu"
    "${IM_GPU_DIR}/compact_count.cu"
    "${IM_GPU_DIR}/compact_utils.cu"
    "${IM_GPU_DIR}/delete_reorganize.cu"
    "${IM_GPU_DIR}/clear_offset_reorg.cu"
    "${IM_GPU_DIR}/delete_cubes.cu"
    "${IM_GPU_DIR}/delete_invalid_ext.cu"
    "${IM_GPU_DIR}/insert_occupied.cu"
)

add_library(im_gpu_kernels STATIC ${IM_GPU_KERNELS})
target_include_directories(im_gpu_kernels PUBLIC
    "${IM_GPU_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/im/include"
)
set_target_properties(im_gpu_kernels PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

add_library(LiveMeshEngine SHARED
    live_mesh_engine.cu
    im/src/im_core.cpp
    im/src/im_mc_tables.cpp
    im/src/im_impl.cpp
)
target_compile_definitions(LiveMeshEngine PRIVATE LIVE_MESH_EXPORTS)
target_include_directories(LiveMeshEngine PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
)
target_include_directories(LiveMeshEngine PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/im/include"
    "${IM_GPU_DIR}"
)
target_link_libraries(LiveMeshEngine PUBLIC nlohmann_json::nlohmann_json)
target_link_libraries(LiveMeshEngine PRIVATE im_gpu_kernels opengl32)
set_target_properties(LiveMeshEngine PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)
if(MSVC)
    target_compile_options(LiveMeshEngine PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/utf-8 /W3 /wd4996 /bigobj>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/bigobj>)
    target_link_options(LiveMeshEngine PRIVATE /DEBUG /INCREMENTAL:NO)
endif()

if(BUILD_TESTS)
    add_executable(test_live_mesh_engine
        tests/test_live_mesh_engine.cpp
    )
    target_link_libraries(test_live_mesh_engine PRIVATE LiveMeshEngine GTest::gtest_main)
    if(MSVC)
        target_compile_options(test_live_mesh_engine PRIVATE /utf-8 /bigobj)
    endif()
    add_test(NAME test_live_mesh_engine COMMAND test_live_mesh_engine)
    set_tests_properties(test_live_mesh_engine PROPERTIES TIMEOUT 180)
    jmw_deploy_crt(test_live_mesh_engine)
endif()
