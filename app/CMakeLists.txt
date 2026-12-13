set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTOUIC ON)
set(CMAKE_AUTORCC OFF)

# Qt5（路径见 环境配置汇总.md §9；JMW_QT5_PREFIX 可 -D 覆盖）
set(JMW_QT5_PREFIX "C:/Qt/Qt5.15.2/5.15.2/msvc2019_64" CACHE PATH "Qt5 安装前缀")
list(APPEND CMAKE_PREFIX_PATH "${JMW_QT5_PREFIX}")
find_package(Qt5 5.15 COMPONENTS Core Gui Widgets OpenGL Svg SerialPort)

# OSG（本机 F:/osg3.6.5/install，直接 lib 路径，非 imported target）
set(OSG_ROOT "F:/osg3.6.5/install" CACHE PATH "OSG 安装目录")

# LeadScannerK2 仅在 Qt5 Svg/SerialPort 齐备 + stubs/ 源码存在时构建
# （stubs/ 5 个桩头已补齐，当前正常构建；若桩头缺失则跳过以保"库+测试"构建绿）
if(Qt5_FOUND AND Qt5Svg_FOUND AND Qt5SerialPort_FOUND AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/stubs/LEADSCANSeries.h")

# === app 核心文件 ===
# （app.rc→LeadScannerK2.manifest：261117 DPI System Aware 清单，构建期固定感知级别）
set(APP_SOURCES
    main.cpp
    AppContext.cpp
    AppContext.h
    SceneFeedAdapter.cpp
    SceneFeedAdapter.h
    MainWindow.cpp
    MainWindow.h
    WorkflowContext.cpp
    WorkflowContext.h
    ScanHints.h
    app.rc
)

# === 模块文件（物理在 modules/ 下，编译进 LeadScannerK2）===
set(MOD_CALIBRATION
    ${CMAKE_SOURCE_DIR}/modules/01_Calibration/calib_workflow.cpp
    ${CMAKE_SOURCE_DIR}/modules/01_Calibration/calib_workflow.h
    ${CMAKE_SOURCE_DIR}/modules/01_Calibration/CalibDialog.cpp
    ${CMAKE_SOURCE_DIR}/modules/01_Calibration/CalibDialog.h
    ${CMAKE_SOURCE_DIR}/modules/01_Calibration/CalibDisplay.cpp
    ${CMAKE_SOURCE_DIR}/modules/01_Calibration/CalibDisplay.h
    ${CMAKE_SOURCE_DIR}/modules/01_Calibration/IntegrateTestDialog.cpp
    ${CMAKE_SOURCE_DIR}/modules/01_Calibration/IntegrateTestDialog.h
)

set(MOD_SCANNING
    ${CMAKE_CURRENT_SOURCE_DIR}/ScannerWindow.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ScannerWindow.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ScannerWindow.ui
)

# === 工作流（Phase 5：自 fw_workflow 接管编译归属；物理仍 in modules）===
set(MOD_WORKFLOWS
    ${CMAKE_SOURCE_DIR}/modules/02_Scanning/ScanWorkflow.cpp
    ${CMAKE_SOURCE_DIR}/modules/02_Scanning/ScanWorkflow.h
    ${CMAKE_SOURCE_DIR}/modules/01_Calibration/CalibrationWorkflow.cpp
    ${CMAKE_SOURCE_DIR}/modules/01_Calibration/CalibrationWorkflow.h
    ${CMAKE_SOURCE_DIR}/modules/04_PostProcessing/PostProcessWorkflow.cpp
    ${CMAKE_SOURCE_DIR}/modules/04_PostProcessing/PostProcessWorkflow.h
    ${CMAKE_SOURCE_DIR}/modules/05_Editing/EditWorkflow.cpp
    ${CMAKE_SOURCE_DIR}/modules/05_Editing/EditWorkflow.h
)

set(MOD_RENDERING
    ${CMAKE_SOURCE_DIR}/modules/03_Rendering/OSGWidget.cpp
    ${CMAKE_SOURCE_DIR}/modules/03_Rendering/OSGWidget.h
)

set(GENERATED_QRC_CPP ${CMAKE_CURRENT_BINARY_DIR}/qrc_resources.cpp)
add_custom_command(
    OUTPUT ${GENERATED_QRC_CPP}
    COMMAND $<TARGET_FILE:Qt5::rcc> -name resources
            -o "${GENERATED_QRC_CPP}" "${CMAKE_CURRENT_SOURCE_DIR}/resources.qrc"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/resources.qrc"
    COMMENT "Generating qrc_resources.cpp"
    VERBATIM
)

add_executable(LeadScannerK2
    ${APP_SOURCES}
    ${MOD_CALIBRATION}
    ${MOD_SCANNING}
    ${MOD_WORKFLOWS}
    ${MOD_RENDERING}
    ${GENERATED_QRC_CPP}
)

# 261004 排障：Release 链接带 /DEBUG 出 PDB（仅加调试目录不改代码布局；
# 性能不受影响——此后崩溃转储可直接符号化）
target_link_options(LeadScannerK2 PRIVATE $<$<CONFIG:Release>:/DEBUG>)
# 261117 manifest 经 app.rc 内嵌（RT_MANIFEST ID 1）——须关闭链接器默认
# manifest 生成，否则 CVTRES CVT1100 资源重复（类 MANIFEST/名称 1 冲突）
target_link_options(LeadScannerK2 PRIVATE "/MANIFEST:NO")

target_include_directories(LeadScannerK2 PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/modules/01_Calibration
    ${CMAKE_SOURCE_DIR}/modules/02_Scanning
    ${CMAKE_SOURCE_DIR}/modules/03_Rendering
    ${CMAKE_SOURCE_DIR}/modules/05_Editing
    ${CMAKE_SOURCE_DIR}/modules/06_DataManager
    ${CMAKE_SOURCE_DIR}/modules/04_PostProcessing
    ${OSG_ROOT}/include
)

# OSG 按配置分库（261002 修复）：Debug 链 d 后缀库（osg161-osgd.dll 等）——原写死
# Release 库名，Debug LeadScannerK2 混链 Release OSG（/MDd exe 配 /MD DLL），CRT/迭代器
# 布局跨 DLL 不匹配，OSGWidget::initializeGL 首个 OSG 对象构造即跳 0x0 崩溃
# （0xC0000005 执行位置 0x0，261002 VS2022 Debug 实证；F: 的 OSG 带 debug 库/PDB）
foreach(_osg_lib osg osgDB osgViewer osgGA osgUtil osgText OpenThreads)
    list(APPEND APP_OSG_LIBS
        "$<$<CONFIG:Debug>:${OSG_ROOT}/lib/${_osg_lib}d.lib>"
        "$<$<NOT:$<CONFIG:Debug>>:${OSG_ROOT}/lib/${_osg_lib}.lib>")
endforeach()

target_link_libraries(LeadScannerK2 PRIVATE
    base
    DeviceManager
    OperatorLib
    DataManager
    PipelineManager
    Observability
    Editing
    Qt5::Widgets
    Qt5::OpenGL
    Qt5::Svg
    Qt5::SerialPort
    ${APP_OSG_LIBS}
    Eigen3::Eigen
    ${OpenCV_LIBS}
    nlohmann_json::nlohmann_json
)

target_compile_definitions(LeadScannerK2 PRIVATE
    NOMINMAX
    _CRT_SECURE_NO_WARNINGS
)
if(BUILD_CUDA)
    target_link_libraries(LeadScannerK2 PRIVATE LiveMeshEngine opengl32)
    target_compile_definitions(LeadScannerK2 PRIVATE JMW_BUILD_LIVE_MESH=1)
endif()

# ============================================================================
# Copy DLLs to output directory via batch script (handles Debug/Release)
# ============================================================================
add_custom_command(TARGET LeadScannerK2 POST_BUILD
    COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/copy_dlls.bat" "$<TARGET_FILE_DIR:LeadScannerK2>" "$<CONFIG>"
    COMMENT "Copying DLLs to output directory..."
)

# ============================================================================
# 配置播种（261002 定版）：camera.json/calibration.json/laser_calib.json 全部改为
# 「仅缺失时播种」——工厂 GUI（factory_calib）调参后把对比度直接导出到 exe 侧
# config\camera.json（扫描软件启动即读），构建不得覆盖现场调好的值。仓库根
# config/ 只作全新构建目录的出厂基线（custom_target 恒跑＝零编译增量也会补种）
# ============================================================================
add_custom_target(seed_configs ALL
    COMMAND ${CMAKE_COMMAND} "-DSRC=${CMAKE_SOURCE_DIR}" "-DDEST=$<TARGET_FILE_DIR:LeadScannerK2>"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/seed_config.cmake"
    COMMENT "Seeding config files (only if missing)..."
)

# ============================================================================
# VS2022 调试体验：调试工作目录指向 exe 目录（DLLs/platforms 旁）
# （启动项目在顶层 CMakeLists.txt 经目录属性 VS_STARTUP_PROJECT 设置——
#  sln 首个工程即 VS 默认启动项）
# 261005 DLL 化：exe 与模块 DLL 统一落 build/bin/<配置>。⚠ CMake VS 生成器
# 不支持 VS_DEBUGGER_WORKING_DIRECTORY_<CONFIG> 按配置变体（genex 与之均
# 静默丢弃）——工作目录错＝CWD 落 build/app，config/ 标定档加载不到→arm 被拒
# 「标定参数未就绪」→扫描键不激活（260705 真机实证）。故手写 .vcxproj.user
# 双配置 LocalDebuggerWorkingDirectory（VS 原生按配置条件生效）
# ============================================================================
if(JMW_BUILD_MODULE_DLLS AND CMAKE_GENERATOR MATCHES "Visual Studio")
    # 261029 测试数据回放改 config 播种（config/fc_testdata.json——seed_config.cmake
    # 仅缺失时补种，现场 exe 侧改开关不被构建覆盖）。曾用 LocalDebuggerEnvironment
    # 注入 env JMW_FC_TESTDATA——VS 打开期间不重读外部改写的 .vcxproj.user（F5 用
    # 内存缓存，保存项目时还可能写回旧值），换启动方式即丢配置，故废弃
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/LeadScannerK2.vcxproj.user" "<?xml version=\"1.0\" encoding=\"utf-8\"?>
<Project ToolsVersion=\"Current\" xmlns=\"http://schemas.microsoft.com/developer/msbuild/2003\">
  <PropertyGroup Condition=\"'\$(Configuration)|\$(Platform)'=='Debug|x64'\">
    <LocalDebuggerWorkingDirectory>${CMAKE_BINARY_DIR}/bin/Debug</LocalDebuggerWorkingDirectory>
    <DebuggerFlavor>WindowsLocalDebugger</DebuggerFlavor>
  </PropertyGroup>
  <PropertyGroup Condition=\"'\$(Configuration)|\$(Platform)'=='Release|x64'\">
    <LocalDebuggerWorkingDirectory>${CMAKE_BINARY_DIR}/bin/Release</LocalDebuggerWorkingDirectory>
    <DebuggerFlavor>WindowsLocalDebugger</DebuggerFlavor>
  </PropertyGroup>
</Project>
")
else()
    set_target_properties(LeadScannerK2 PROPERTIES
        VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/Debug"
    )
endif()

else()
    message(STATUS "app/LeadScannerK2 跳过：缺 Qt5 Svg/SerialPort 或 stubs/ 源码（库+测试基线不受影响）")
endif()

# ============================================================================
# 261205 app 单元测试（纯逻辑，不依赖 Qt）：app/tests/test_*.cpp 每个文件一个 gtest
# 可执行（与各模块 tests/ 目录同款接法）。首个用例：ScanHints.h 全黑帧提示判定
# （不放进上面的 Qt 守卫——缺 Qt 时库＋测试基线仍可构建）
# ============================================================================
if(BUILD_TESTS)
    file(GLOB APP_TESTS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_*.cpp")
    foreach(t ${APP_TESTS})
        get_filename_component(tname ${t} NAME_WE)
        add_executable(${tname} ${t})
        target_link_libraries(${tname} PRIVATE GTest::gtest_main)
        target_include_directories(${tname} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
        add_test(NAME ${tname} COMMAND ${tname})
        jmw_deploy_crt(${tname})
    endforeach()

    # 261213 Qt5 + OSG 视角跟随单测（SceneFeedAdapter 跨线程队列投递＋swing-twist 朝向插值）
    if(Qt5_FOUND AND EXISTS "${OSG_ROOT}/include/osg/Quat")
        add_executable(test_scene_feed_pose
            tests/qt_test_scene_feed_pose.cpp
            SceneFeedAdapter.cpp
            SceneFeedAdapter.h
        )
        target_include_directories(test_scene_feed_pose PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_SOURCE_DIR}
            ${OSG_ROOT}/include
        )
        target_link_libraries(test_scene_feed_pose PRIVATE
            Qt5::Core
            DataManager
            PipelineManager
            OperatorLib
            Observability
            "$<$<CONFIG:Debug>:${OSG_ROOT}/lib/osgd.lib>"
            "$<$<NOT:$<CONFIG:Debug>>:${OSG_ROOT}/lib/osg.lib>"
            ${OpenCV_LIBS}
            GTest::gtest_main
        )
        add_test(NAME test_scene_feed_pose COMMAND test_scene_feed_pose)
        jmw_deploy_crt(test_scene_feed_pose)
    endif()
endif()
