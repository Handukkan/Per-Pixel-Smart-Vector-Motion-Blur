cmake_minimum_required(VERSION 3.22.1)
project("openvectorblur")

find_package(opencv REQUIRED CONFIG)

add_library(openvectorblur SHARED
        optical_flow_engine.cpp)

target_link_libraries(openvectorblur
        opencv::opencv_java4
        android
        log)
        
