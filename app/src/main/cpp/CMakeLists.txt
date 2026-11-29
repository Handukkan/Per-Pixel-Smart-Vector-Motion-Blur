cmake_minimum_required(VERSION 3.22.1)
project("openvectorblur")

find_package(OpenCV REQUIRED COMPONENTS opencv_java4)

add_library(openvectorblur SHARED
        optical_flow_engine.cpp)

target_include_directories(openvectorblur PRIVATE ${OpenCV_INCLUDE_DIRS})

target_link_libraries(openvectorblur
        opencv_java4
        android
        log)
