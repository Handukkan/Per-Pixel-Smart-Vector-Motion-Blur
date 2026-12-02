# OpenVectorBlur - Windows port.
#
# STAGE 3 VERSION: optical-flow core, GPU blur renderer, and their test programs.
# FFmpeg video I/O and the GUI are added in later stages (final file in stage 6).
cmake_minimum_required(VERSION 3.20)

project(OpenVectorBlurWindows VERSION 1.2.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Static C runtime (/MT) to match the vcpkg static triplet.
if(MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV CONFIG REQUIRED)
message(STATUS "OpenCV ${OpenCV_VERSION}, modules: ${OpenCV_LIBS}")
foreach(_m core imgproc video imgcodecs)
    if(NOT "opencv_${_m}" IN_LIST OpenCV_LIBS)
        message(WARNING "OpenCV module 'opencv_${_m}' not found in OpenCV_LIBS - "
                        "check the opencv4 features in vcpkg.json")
    endif()
endforeach()

find_package(OpenGL REQUIRED)
find_package(GLEW REQUIRED)
find_package(glfw3 CONFIG REQUIRED)

# Flags shared by every target.
add_library(ovb_options INTERFACE)
target_compile_definitions(ovb_options INTERFACE NOMINMAX)
if(MSVC)
    # /fp:precise is the MSVC default; spelled out because the Android build used -ffast-math.
    target_compile_options(ovb_options INTERFACE /utf-8 /W3 /EHsc /MP /fp:precise)
endif()

# ---- core: optical flow engine (OpenCV only, no GUI, no OpenGL) -------------------------
add_library(ovb_flow STATIC core/flow_engine.cpp)
target_include_directories(ovb_flow PUBLIC core)
target_link_libraries(ovb_flow PUBLIC ovb_options ${OpenCV_LIBS})

# ---- core: GPU blur renderer (OpenGL 3.3 core via GLEW; the caller owns the context) ----
add_library(ovb_render STATIC core/blur_renderer.cpp)
target_include_directories(ovb_render PUBLIC core)
# The vcpkg static triplet links GLEW statically.
target_compile_definitions(ovb_render PUBLIC GLEW_STATIC)
target_link_libraries(ovb_render PUBLIC ovb_options GLEW::GLEW OpenGL::GL)

# ---- test programs ----------------------------------------------------------------------
add_executable(flow_test tests/flow_test.cpp)
target_link_libraries(flow_test PRIVATE ovb_flow)

add_executable(renderer_test tests/renderer_test.cpp tests/renderer_checks.cpp)
target_include_directories(renderer_test PRIVATE tests)
target_link_libraries(renderer_test PRIVATE ovb_render glfw)
