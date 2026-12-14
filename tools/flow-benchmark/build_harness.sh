#!/bin/bash
# Builds the desktop harness around the REAL engine source (app/src/main/cpp/optical_flow_engine.cpp)
# with a stub JNIEnv, exactly like tools/fast-motion-tesr/build.sh, but without requiring pkg-config's
# opencv4 file. Needs: g++ (C++17), OpenCV dev headers (core, imgproc, video, imgcodecs), a JDK (for jni.h).
#   usage: ./build_harness.sh [output-binary] [engine.cpp] [extra g++ flags...]
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-$HERE/harness}"
ENGINE="$(readlink -f "${2:-$HERE/../../app/src/main/cpp/optical_flow_engine.cpp}")"
shift $(( $# < 2 ? $# : 2 ))
JAVA_HOME_GUESS="${JAVA_HOME:-$(dirname "$(dirname "$(readlink -f "$(which javac)")")")}"
if pkg-config --exists opencv4 2>/dev/null; then OCV="$(pkg-config --cflags --libs opencv4)"
else OCV="-I/usr/include/opencv4 -lopencv_core -lopencv_imgproc -lopencv_video -lopencv_imgcodecs"; fi
g++ -O2 -std=c++17 -DENGINE_CPP="\"$ENGINE\"" \
    -I"$JAVA_HOME_GUESS/include" -I"$JAVA_HOME_GUESS/include/linux" -I"$JAVA_HOME_GUESS/include/darwin" \
    "$@" "$HERE/../fast-motion-tesr/harness.cpp" -o "$OUT" $OCV -lpthread
echo "built $OUT"
