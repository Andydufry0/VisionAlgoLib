cmake_minimum_required(VERSION 3.20)
project(EdgeMatchCpp LANGUAGES CXX)

# C++17（用户指定）
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# AVX2：与 C# 版 Vector256 等价的 SIMD 路径需要它（运行时另有检测，
# 不支持的机器自动走标量路径，结果完全一致）
if(MSVC)
    add_compile_options(/arch:AVX2 /O2 /utf-8)
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)

# ---- 匹配内核静态库 ----
add_library(edge_match STATIC
    src/par.cpp
    src/json.cpp
    src/img_proc.cpp
    src/gray_pyramid.cpp
    src/template_mask.cpp
    src/edge_template.cpp
    src/edge_matcher.cpp
    src/roi_crop.cpp
)
target_include_directories(edge_match PUBLIC src)
target_link_libraries(edge_match PUBLIC ${OpenCV_LIBS})

if(MSVC)
    # /fp:precise 是 MSVC 默认，显式声明以对齐 C# 的浮点行为
    target_compile_options(edge_match PRIVATE /fp:precise)
endif()
