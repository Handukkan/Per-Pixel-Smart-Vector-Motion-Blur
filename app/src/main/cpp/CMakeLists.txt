cmake_minimum_required(VERSION 3.22.1)
project("openvectorblur")

find_package(OpenCV REQUIRED CONFIG)

add_library(openvectorblur SHARED
        optical_flow_engine.cpp)

# Optimise in EVERY build type. The flags in app/build.gradle.kts (cppFlags) come BEFORE CMake's
# per-build-type flags, and the debug ones contain -O0, which would silently win: the debug APK
# ran the whole flow engine unoptimised (about 2x slower here). Target options come last.
target_compile_options(openvectorblur PRIVATE -O3 -ffast-math)

target_link_libraries(openvectorblur
        OpenCV::opencv_java4
        android
        log)
