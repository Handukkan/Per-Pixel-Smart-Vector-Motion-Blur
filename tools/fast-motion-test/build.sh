#!/bin/bash
# Builds the real engine (app/src/main/cpp/optical_flow_engine.cpp) into a desktop test harness.
# usage: ./build.sh [engine.cpp] [output-binary]
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
ENG="${1:-$HERE/../../app/src/main/cpp/optical_flow_engine.cpp}"
OUT="${2:-$HERE/harness}"
JNI="${JAVA_HOME:-/usr/lib/jvm/java-21-openjdk-amd64}"
g++ -O2 -std=c++17 -DENGINE_CPP="\"$ENG\"" -I"$JNI/include" -I"$JNI/include/linux" \
    $(pkg-config --cflags opencv4) "$HERE/harness.cpp" -o "$OUT" $(pkg-config --libs opencv4) -lpthread
echo "built $OUT"
