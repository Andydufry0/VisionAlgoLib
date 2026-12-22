cmake_minimum_required(VERSION 3.20)
project(VisionDiscover_AI LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
# 调试信息用 /Z7 (嵌入 obj, 规避 /MP 并行编译 PDB 争用), 通过 target_compile_options
# 显式配置 (不整体覆盖 CMAKE_CXX_FLAGS_RELEASE, 保留 CMake 默认语义);
# 显式锁 /MD, /GL+link /LTCG 提升跨文件优化, 不启用 /fp:fast (浮点语义必须逐位可复现)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# ---- 第三方依赖: OpenCV 4.x (隔离配置, 可通过 -DOpenCV_DIR=... 覆盖) ----
set(OpenCV_DIR "D:/ThirdLibrary/opencv/build" CACHE PATH "OpenCV build directory")
find_package(OpenCV REQUIRED COMPONENTS world)

# ---- 可选第三方依赖: Paddle Inference C++ 推理库 (OCR 算子, 仅封装 C++ 版, 禁用 Python) ----
# 未检测到时 VisionDiscover_AI_ocr_paddle.cpp 以桩实现编译 (VISIONDISCOVER_AI_HAVE_PADDLE 不定义), 其余算子与测试不受影响。
# 配置方式: -DVISIONDISCOVER_AI_PADDLE_ROOT="Paddle 推理库解压根目录" (要求含 paddle/include/paddle_inference_api.h
#           与 paddle/lib/paddle_inference.lib, Windows 官方 AVX/Windows-CPU/GPU 推理库包均可)。
option(VISIONDISCOVER_AI_ENABLE_PADDLE_OCR "Enable Paddle-OCR operator (requires Paddle Inference C++)" ON)
set(VISIONDISCOVER_AI_PADDLE_ROOT "" CACHE PATH "Paddle Inference C++ 解压根目录 (含 paddle/include 与 paddle/lib)")
set(VISIONDISCOVER_AI_HAVE_PADDLE OFF)
if(VISIONDISCOVER_AI_ENABLE_PADDLE_OCR)
  find_path(VISIONDISCOVER_AI_PADDLE_API_DIR paddle_inference_api.h
    HINTS "${VISIONDISCOVER_AI_PADDLE_ROOT}/paddle/include" "${VISIONDISCOVER_AI_PADDLE_ROOT}/include"
          "$ENV{VISIONDISCOVER_AI_PADDLE_ROOT}/paddle/include" "$ENV{VISIONDISCOVER_AI_PADDLE_ROOT}/include"
    PATHS "D:/ThirdLibrary/paddle_inference" "D:/paddle_inference" "C:/paddle_inference"
    PATH_SUFFIXES paddle/include include)
  find_library(VISIONDISCOVER_AI_PADDLE_LIB paddle_inference
    HINTS "${VISIONDISCOVER_AI_PADDLE_ROOT}/paddle/lib" "${VISIONDISCOVER_AI_PADDLE_ROOT}/lib"
          "$ENV{VISIONDISCOVER_AI_PADDLE_ROOT}/paddle/lib" "$ENV{VISIONDISCOVER_AI_PADDLE_ROOT}/lib"
    PATHS "D:/ThirdLibrary/paddle_inference" "D:/paddle_inference" "C:/paddle_inference"
    PATH_SUFFIXES paddle/lib lib)
  if(VISIONDISCOVER_AI_PADDLE_API_DIR AND VISIONDISCOVER_AI_PADDLE_LIB)
    set(VISIONDISCOVER_AI_HAVE_PADDLE ON)
    # 官方 Windows 发布包解压根目录带 version.txt, 依 WITH_GPU 判定库的 GPU 能力
    set(VISIONDISCOVER_AI_PADDLE_HAS_GPU OFF)
    get_filename_component(VISIONDISCOVER_AI_PADDLE_VERSION_FILE "${VISIONDISCOVER_AI_PADDLE_API_DIR}/../../version.txt" ABSOLUTE)
    if(EXISTS "${VISIONDISCOVER_AI_PADDLE_VERSION_FILE}")
      file(STRINGS "${VISIONDISCOVER_AI_PADDLE_VERSION_FILE}" _pdl_gpu_line REGEX "WITH_GPU:")
      if(_pdl_gpu_line MATCHES "WITH_GPU:[ ]*ON")
        set(VISIONDISCOVER_AI_PADDLE_HAS_GPU ON)
      endif()
    endif()
    message(STATUS "Paddle-OCR: ENABLED (api=${VISIONDISCOVER_AI_PADDLE_API_DIR}, lib=${VISIONDISCOVER_AI_PADDLE_LIB}, gpu=${VISIONDISCOVER_AI_PADDLE_HAS_GPU})")
  else()
    message(STATUS "Paddle-OCR: DISABLED (未找到 Paddle Inference C++ 库, OCR 算子以桩实现编译)")
  endif()
endif()

# ---- 可选第三方依赖: ZXing-C++ (二维码识别, 编译为静态库链接进 DLL) ----
# 源码位于 third_party/zxing-cpp; 未检测到时 VisionDiscover_AI_qr_zxing.cpp 以桩实现编译 (VISIONDISCOVER_AI_HAVE_ZXING 不定义)。
# ---- 第三方依赖: 只在这里锁版本号，源码不进仓库 ----
# 策略: third_party/ 下若已有源码则直接用(离线可用)；没有则按下面锁定的 tag/提交号
#       用 FetchContent 下载到 build/_deps，仓库不保存第三方源码。
# 关闭自动下载: -DVISIONDISCOVER_AI_FETCH_DEPS=OFF (对应算子按桩实现编译)
include(FetchContent)
option(VISIONDISCOVER_AI_FETCH_DEPS "第三方源码缺失时用 FetchContent 自动下载" ON)

# ---- ZXing-C++ (二维码识别, 静态库链接进 DLL) ----
option(VISIONDISCOVER_AI_ENABLE_ZXING_QR "Enable ZXing QR operator" ON)
set(VISIONDISCOVER_AI_ZXING_TAG "v3.2.1" CACHE STRING "zxing-cpp 版本标签 (FetchContent 用)")
set(VISIONDISCOVER_AI_ZXING_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/zxing-cpp"
    CACHE PATH "ZXing-C++ 本地源码目录 (可选, 存在则优先使用)")
set(VISIONDISCOVER_AI_HAVE_ZXING OFF)
if(VISIONDISCOVER_AI_ENABLE_ZXING_QR)
  set(ZXING_READERS ON CACHE BOOL "" FORCE)
  set(ZXING_WRITERS OFF CACHE STRING "" FORCE)
  set(ZXING_C_API OFF CACHE BOOL "" FORCE)
  set(ZXING_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(ZXING_BLACKBOX_TESTS OFF CACHE BOOL "" FORCE)
  set(ZXING_UNIT_TESTS OFF CACHE BOOL "" FORCE)
  set(ZXING_PYTHON_MODULE OFF CACHE BOOL "" FORCE)
  # 关闭 ZXing 的预编译头: 工程路径含非 ASCII 字符时, MSVC PCH 会触发 C4828/MSB8084
  set(CMAKE_DISABLE_PRECOMPILE_HEADERS ON)

  if(EXISTS "${VISIONDISCOVER_AI_ZXING_DIR}/CMakeLists.txt")
    add_subdirectory("${VISIONDISCOVER_AI_ZXING_DIR}" "${CMAKE_BINARY_DIR}/zxing-cpp" EXCLUDE_FROM_ALL)
    set(_zxing_from "本地源码 ${VISIONDISCOVER_AI_ZXING_DIR}")
  elseif(VISIONDISCOVER_AI_FETCH_DEPS)
    FetchContent_Declare(zxing_cpp
      GIT_REPOSITORY https://github.com/zxing-cpp/zxing-cpp.git
      GIT_TAG        ${VISIONDISCOVER_AI_ZXING_TAG}
      GIT_SHALLOW    TRUE)
    FetchContent_GetProperties(zxing_cpp)
    if(NOT zxing_cpp_POPULATED)
      message(STATUS "ZXing-QR: 正在获取 zxing-cpp ${VISIONDISCOVER_AI_ZXING_TAG} ...")
      FetchContent_Populate(zxing_cpp)
    endif()
    add_subdirectory("${zxing_cpp_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/zxing-cpp" EXCLUDE_FROM_ALL)
    set(_zxing_from "FetchContent ${VISIONDISCOVER_AI_ZXING_TAG}")
  else()
    set(_zxing_from "")
  endif()

  if(_zxing_from)
    # ZXing 主分支使用 std::ranges 等 C++20 特性; 仅该目标提升到 C++20, SDK 其余保持 C++17
    set_target_properties(ZXing PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON FOLDER "ThirdParty")
    set(VISIONDISCOVER_AI_HAVE_ZXING ON)
    message(STATUS "ZXing-QR: ENABLED (${_zxing_from})")
  else()
    message(STATUS "ZXing-QR: DISABLED (未找到源码且未开启自动下载, 二维码算子以桩实现编译)")
  endif()
endif()

# ---- 可选第三方依赖: VisionDiscovery_2d / EdgeMatchCpp (边缘模板匹配) ----
# 源码位于 third_party/visiondiscovery2d/EdgeMatchCpp; 未检测到时 VisionDiscover_AI_shape_match.cpp 以桩实现编译。
# ---- EdgeMatchCpp (边缘模板匹配, 来自 VisionDiscovery_2d 仓库) ----
option(VISIONDISCOVER_AI_ENABLE_EDGE_MATCH "Enable edge template matching operator" ON)
# 锁定提交号而非分支名: 分支会漂移, 提交号保证任何人任何时候编译出的代码一致
set(VISIONDISCOVER_AI_EDGE_MATCH_TAG "1b5ba3573a76885390ab6fd8d05e667038e19b14"
    CACHE STRING "VisionDiscovery_2d 提交号/标签 (FetchContent 用)")
set(VISIONDISCOVER_AI_EDGE_MATCH_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/visiondiscovery2d/EdgeMatchCpp"
    CACHE PATH "EdgeMatchCpp 本地源码目录 (可选, 存在则优先使用)")
set(VISIONDISCOVER_AI_HAVE_EDGE_MATCH OFF)
if(VISIONDISCOVER_AI_ENABLE_EDGE_MATCH)
  if(EXISTS "${VISIONDISCOVER_AI_EDGE_MATCH_DIR}/CMakeLists.txt")
    add_subdirectory("${VISIONDISCOVER_AI_EDGE_MATCH_DIR}" "${CMAKE_BINARY_DIR}/edge_match" EXCLUDE_FROM_ALL)
    set(_em_from "本地源码 ${VISIONDISCOVER_AI_EDGE_MATCH_DIR}")
  elseif(VISIONDISCOVER_AI_FETCH_DEPS)
    FetchContent_Declare(edge_match_cpp
      GIT_REPOSITORY https://github.com/Andydufry0/VisionDiscovery_2d.git
      GIT_TAG        ${VISIONDISCOVER_AI_EDGE_MATCH_TAG}
      GIT_SHALLOW    TRUE)
    FetchContent_GetProperties(edge_match_cpp)
    if(NOT edge_match_cpp_POPULATED)
      message(STATUS "EdgeMatch: 正在获取 VisionDiscovery_2d ${VISIONDISCOVER_AI_EDGE_MATCH_TAG} ...")
      FetchContent_Populate(edge_match_cpp)
    endif()
    add_subdirectory("${edge_match_cpp_SOURCE_DIR}/EdgeMatchCpp" "${CMAKE_BINARY_DIR}/edge_match" EXCLUDE_FROM_ALL)
    set(_em_from "FetchContent ${VISIONDISCOVER_AI_EDGE_MATCH_TAG}")
  else()
    set(_em_from "")
  endif()

  if(_em_from)
    set_target_properties(edge_match PROPERTIES FOLDER "ThirdParty")
    set(VISIONDISCOVER_AI_HAVE_EDGE_MATCH ON)
    message(STATUS "EdgeMatch: ENABLED (${_em_from})")
  else()
    message(STATUS "EdgeMatch: DISABLED (未找到源码且未开启自动下载, 模板匹配算子以桩实现编译)")
  endif()
endif()

set(VISIONDISCOVER_AI_ROOT ${CMAKE_CURRENT_SOURCE_DIR})

# ---- DLL: 每个算子独立目录 operators/<算子名>/VisionDiscover_AI_*.cpp 自动收集 ----
file(GLOB_RECURSE VISIONDISCOVER_AI_OP_SOURCES   "${VISIONDISCOVER_AI_ROOT}/operators/*/VisionDiscover_AI_*.cpp")
file(GLOB         VISIONDISCOVER_AI_CORE_SOURCES "${VISIONDISCOVER_AI_ROOT}/core/*.cpp")
# 头文件加入 IDE 工程便于浏览 (CMake 对 .h 不触发编译)
file(GLOB VISIONDISCOVER_AI_PUBLIC_HEADERS
  "${VISIONDISCOVER_AI_ROOT}/include/*.h"
  "${VISIONDISCOVER_AI_ROOT}/include/*.hpp")
# 注意: sdk/tests/c_api_test.c、c_param_test.c 仅是 SDK 内部回归自测, 不参与任何构建目标;
# 本项目 LANGUAGES CXX, 也不会编译 .c 文件。QT/C# 业务工程请直接剔除 sdk/tests。

# VS 解决方案按目录树分组, 解决方案浏览器里逐算子查看源码
set_property(GLOBAL PROPERTY USE_FOLDERS ON)
source_group(TREE "${VISIONDISCOVER_AI_ROOT}" PREFIX "" FILES
  ${VISIONDISCOVER_AI_OP_SOURCES}
  ${VISIONDISCOVER_AI_CORE_SOURCES}
  ${VISIONDISCOVER_AI_PUBLIC_HEADERS})

add_library(VisionDiscover_AI SHARED
  ${VISIONDISCOVER_AI_OP_SOURCES}
  ${VISIONDISCOVER_AI_CORE_SOURCES}
  ${VISIONDISCOVER_AI_PUBLIC_HEADERS})
set_target_properties(VisionDiscover_AI PROPERTIES FOLDER "SDK")
target_compile_definitions(VisionDiscover_AI PRIVATE VISIONDISCOVER_AI_BUILD_DLL)
target_include_directories(VisionDiscover_AI
  PUBLIC  "${VISIONDISCOVER_AI_ROOT}/include"
  PRIVATE "${VISIONDISCOVER_AI_ROOT}/core")
target_link_libraries(VisionDiscover_AI PRIVATE ${OpenCV_LIBS})
# 按配置分层: Debug /Od+Z7, Release /O2+/GL (需配合链接期 /LTCG); 不用 /fp:fast
target_compile_options(VisionDiscover_AI PRIVATE
  /W3 /EHsc /MP /utf-8
  "$<$<CONFIG:Debug>:/Od;/Z7;/MDd>"
  "$<$<CONFIG:Release>:/O2;/Ob2;/DNDEBUG;/Z7;/GL;/MD>")
target_link_options(VisionDiscover_AI PRIVATE
  "$<$<CONFIG:Release>:/LTCG>")

# ---- Paddle-OCR 链接 (可选; VisionDiscover_AI_ocr_paddle.cpp 已由 operators/*/VisionDiscover_AI_*.cpp 自动收集) ----
if(VISIONDISCOVER_AI_HAVE_PADDLE)
  set(_pdl_defs VISIONDISCOVER_AI_HAVE_PADDLE)
  if(VISIONDISCOVER_AI_PADDLE_HAS_GPU)
    list(APPEND _pdl_defs VISIONDISCOVER_AI_OCR_PADDLE_GPU)
  endif()
  target_compile_definitions(VisionDiscover_AI PRIVATE ${_pdl_defs})
  target_include_directories(VisionDiscover_AI PRIVATE "${VISIONDISCOVER_AI_PADDLE_API_DIR}")
  target_link_libraries(VisionDiscover_AI PRIVATE "${VISIONDISCOVER_AI_PADDLE_LIB}" ws2_32.lib)
  # 运行期 paddle_inference.dll + third_party 运行库 (mklml/libiomp5md/mkldnn) 复制到输出目录
  get_filename_component(VISIONDISCOVER_AI_PADDLE_ROOT_RESOLVED "${VISIONDISCOVER_AI_PADDLE_LIB}" DIRECTORY)
  get_filename_component(VISIONDISCOVER_AI_PADDLE_TOP "${VISIONDISCOVER_AI_PADDLE_ROOT_RESOLVED}/../.." ABSOLUTE)
  foreach(_pdl "${VISIONDISCOVER_AI_PADDLE_ROOT_RESOLVED}/paddle_inference.dll" "${VISIONDISCOVER_AI_PADDLE_ROOT_RESOLVED}/../paddle_inference.dll")
    if(EXISTS "${_pdl}")
      add_custom_command(TARGET VisionDiscover_AI POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_pdl}" $<TARGET_FILE_DIR:VisionDiscover_AI>
        COMMENT "Copy Paddle runtime DLL")
      # paddle_inference.dll 依赖 common.dll (同目录)
      if(EXISTS "${VISIONDISCOVER_AI_PADDLE_ROOT_RESOLVED}/common.dll")
        add_custom_command(TARGET VisionDiscover_AI POST_BUILD
          COMMAND ${CMAKE_COMMAND} -E copy_if_different "${VISIONDISCOVER_AI_PADDLE_ROOT_RESOLVED}/common.dll" $<TARGET_FILE_DIR:VisionDiscover_AI>)
      endif()
      break()
    endif()
  endforeach()
  foreach(_tp IN ITEMS mklml/lib/mklml.dll mklml/lib/libiomp5md.dll onednn/lib/mkldnn.dll)
    if(EXISTS "${VISIONDISCOVER_AI_PADDLE_TOP}/third_party/install/${_tp}")
      add_custom_command(TARGET VisionDiscover_AI POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${VISIONDISCOVER_AI_PADDLE_TOP}/third_party/install/${_tp}" $<TARGET_FILE_DIR:VisionDiscover_AI>
        COMMENT "Copy Paddle third_party runtime DLL")
    endif()
  endforeach()
endif()

# ---- ZXing 二维码链接 (可选; VisionDiscover_AI_qr_zxing.cpp 由 operators/*/VisionDiscover_AI_*.cpp 自动收集, 静态链接) ----
if(VISIONDISCOVER_AI_HAVE_ZXING)
  target_compile_definitions(VisionDiscover_AI PRIVATE VISIONDISCOVER_AI_HAVE_ZXING)
  target_link_libraries(VisionDiscover_AI PRIVATE ZXing::ZXing)
  # 仅二维码算子源文件按 C++20 编译 (包含 ZXing 头文件), 其余源文件仍为 C++17
  set_source_files_properties("${VISIONDISCOVER_AI_ROOT}/operators/qr_zxing/VisionDiscover_AI_qr_zxing.cpp"
    PROPERTIES COMPILE_OPTIONS "/std:c++20")
endif()

# ---- EdgeMatch 模板匹配链接 (可选; VisionDiscover_AI_shape_match.cpp 由 operators/*/VisionDiscover_AI_*.cpp 自动收集) ----
if(VISIONDISCOVER_AI_HAVE_EDGE_MATCH)
  target_compile_definitions(VisionDiscover_AI PRIVATE VISIONDISCOVER_AI_HAVE_EDGE_MATCH)
  target_link_libraries(VisionDiscover_AI PRIVATE edge_match)
endif()

# 运行所需 OpenCV DLL 自动复制到输出目录
add_custom_command(TARGET VisionDiscover_AI POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
          $<TARGET_FILE:${OpenCV_LIBS}> $<TARGET_FILE_DIR:VisionDiscover_AI>
  COMMENT "Copy OpenCV runtime DLL")

# ---- 调用示例: C++ (VisionDiscover_AI.hpp); C# 示例见 bindings/csharp/demo ----
option(VISIONDISCOVER_AI_BUILD_EXAMPLES "构建 C++ 调用示例" ON)
if(VISIONDISCOVER_AI_BUILD_EXAMPLES AND EXISTS "${VISIONDISCOVER_AI_ROOT}/examples/VisionDiscover_AI_demo_cpp.cpp")
  add_executable(VisionDiscover_AI_demo_cpp "${VISIONDISCOVER_AI_ROOT}/examples/VisionDiscover_AI_demo_cpp.cpp")
  target_include_directories(VisionDiscover_AI_demo_cpp PRIVATE "${VISIONDISCOVER_AI_ROOT}/include")
  target_link_libraries(VisionDiscover_AI_demo_cpp PRIVATE VisionDiscover_AI)
  target_compile_options(VisionDiscover_AI_demo_cpp PRIVATE /W3 /EHsc /utf-8)
  set_target_properties(VisionDiscover_AI_demo_cpp PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON FOLDER "Examples")

  add_custom_command(TARGET VisionDiscover_AI_demo_cpp POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE:VisionDiscover_AI> $<TARGET_FILE_DIR:VisionDiscover_AI_demo_cpp>
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE:${OpenCV_LIBS}> $<TARGET_FILE_DIR:VisionDiscover_AI_demo_cpp>)
endif()

# ---- 安装规则: 生成干净的 SDK 发布目录 (bin/include/lib/docs/models) ----
install(TARGETS VisionDiscover_AI
  RUNTIME DESTINATION bin
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib)
install(FILES
  "${VISIONDISCOVER_AI_ROOT}/include/VisionDiscover_AI.h"
  "${VISIONDISCOVER_AI_ROOT}/include/VisionDiscover_AI.hpp"
  DESTINATION include)
# 以下目录在「仅算法源码」仓库中可能不存在，存在才安装
foreach(_vd_dir docs models bindings examples)
  if(EXISTS "${VISIONDISCOVER_AI_ROOT}/${_vd_dir}")
    install(DIRECTORY "${VISIONDISCOVER_AI_ROOT}/${_vd_dir}/" DESTINATION ${_vd_dir})
  endif()
endforeach()
install(FILES "${VISIONDISCOVER_AI_ROOT}/README.md" DESTINATION .)
install(FILES $<TARGET_FILE:${OpenCV_LIBS}> DESTINATION bin)
