# OpenVectorBlur - Windows port.
#
# STAGE 5 VERSION: the core modules, their test programs and the OpenVectorBlur application (GUI).
# The final, polished file arrives in stage 6.
cmake_minimum_required(VERSION 3.20)

project(OpenVectorBlurWindows VERSION 1.2.0 LANGUAGES C CXX)

set(OVB_VERSION "1.2.0-win1")   # shown in the window title, the credits and the log file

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
find_package(imgui CONFIG REQUIRED)
find_package(tinyfiledialogs CONFIG REQUIRED)
find_package(Threads REQUIRED)
find_package(FFMPEG REQUIRED)   # vcpkg's FindFFMPEG wrapper: FFMPEG_INCLUDE_DIRS / _LIBRARY_DIRS / _LIBRARIES
message(STATUS "FFmpeg include dirs: ${FFMPEG_INCLUDE_DIRS}")
message(STATUS "FFmpeg libraries: ${FFMPEG_LIBRARIES}")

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

# ---- core: FFmpeg video input / output (software decode, H.264 encode, audio copy) -------
add_library(ovb_video STATIC core/video_io.cpp)
target_include_directories(ovb_video PUBLIC core)
if(FFMPEG_INCLUDE_DIRS)
    target_include_directories(ovb_video PUBLIC ${FFMPEG_INCLUDE_DIRS})
endif()
if(FFMPEG_LIBRARY_DIRS)
    target_link_directories(ovb_video PUBLIC ${FFMPEG_LIBRARY_DIRS})
endif()
target_link_libraries(ovb_video PUBLIC ovb_options ${FFMPEG_LIBRARIES})
if(WIN32)
    # System libraries a static FFmpeg build needs (harmless if the wrapper already added them).
    target_link_libraries(ovb_video PUBLIC bcrypt ws2_32 secur32 ole32 user32 advapi32 shlwapi)
endif()

# ---- test programs ----------------------------------------------------------------------
add_executable(flow_test tests/flow_test.cpp)
target_link_libraries(flow_test PRIVATE ovb_flow)

add_executable(renderer_test tests/renderer_test.cpp tests/renderer_checks.cpp)
target_include_directories(renderer_test PRIVATE tests)
target_link_libraries(renderer_test PRIVATE ovb_render glfw)

add_executable(video_io_test tests/video_io_test.cpp)
target_link_libraries(video_io_test PRIVATE ovb_video)

add_executable(worker_test tests/worker_test.cpp)
target_include_directories(worker_test PRIVATE gui)
target_link_libraries(worker_test PRIVATE ovb_options Threads::Threads)

# ---- the application -------------------------------------------------------------------
# WIN32 = no console window; the entry point stays main() (see /ENTRY below). When started from
# PowerShell / cmd the program prints to that console as well, and always writes OpenVectorBlur.log.
add_executable(OpenVectorBlur WIN32 gui/main.cpp)
target_include_directories(OpenVectorBlur PRIVATE gui)
target_compile_definitions(OpenVectorBlur PRIVATE OVB_VERSION="${OVB_VERSION}")
target_link_libraries(OpenVectorBlur PRIVATE ovb_flow ovb_render ovb_video imgui::imgui glfw
                                             tinyfiledialogs::tinyfiledialogs Threads::Threads)
if(MSVC)
    target_link_options(OpenVectorBlur PRIVATE /ENTRY:mainCRTStartup)
endif()
if(WIN32)
    target_link_libraries(OpenVectorBlur PRIVATE comdlg32 ole32 shell32 user32 gdi32)
endif()
