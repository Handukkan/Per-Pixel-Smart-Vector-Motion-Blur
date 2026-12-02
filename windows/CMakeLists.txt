# OpenVectorBlur - Windows port.
#
# STAGE 2 VERSION: builds only the optical-flow core and its test program.
# The GUI, renderer and FFmpeg video I/O are added in later stages (full file in stage 6).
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

# ---- core: optical flow engine (OpenCV only, no GUI) ----------------------
add_library(ovb_core STATIC core/flow_engine.cpp)
target_include_directories(ovb_core PUBLIC core)
target_link_libraries(ovb_core PUBLIC ${OpenCV_LIBS})
target_compile_definitions(ovb_core PUBLIC NOMINMAX)
if(MSVC)
    # /fp:precise is the MSVC default; spelled out because the Android build used -ffast-math.
    target_compile_options(ovb_core PUBLIC /O2 /fp:precise /utf-8 /W3 /EHsc /MP)
endif()

# ---- test program --------------------------------------------------------
add_executable(flow_test tests/flow_test.cpp)
target_link_libraries(flow_test PRIVATE ovb_core)
