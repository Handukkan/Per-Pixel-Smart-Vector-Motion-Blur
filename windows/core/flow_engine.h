// flow_engine.h - OpenVectorBlur optical-flow engine (Windows port).
//
// Plain C++17, no GUI / OpenGL / Android dependency. Only OpenCV (core, imgproc, video).
// This replaces the former JNI bridge (NativeFlow.kt + the JNI functions of
// optical_flow_engine.cpp). The flow algorithm itself is unchanged.
//
// Thread-safety: every function takes one internal mutex, so calls from several
// threads are serialised (the engine keeps a single flow cache).
//
// All functions return true on success. On failure they return false and, if `err`
// is not null, store a human-readable message in it. They never throw.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace ovb {

// Creates the DIS optical-flow object and clears the flow cache.
// Must be called once before flowComputeBidirectional(). Calling it again is harmless.
bool flowInit(std::string* err = nullptr);

// Switches the two runtime options of the Android app:
//   overlayTracking - keep tracking motion behind static overlays (banners, text,
//                     translucent GUI) and keep opaque overlays sharp.
//   fineDetail      - slower, finer flow for small / fast / low-contrast detail
//                     (asphalt, grass).
// Cheap when nothing changed. A real change drops the flow cache.
// (The Android app defaults are overlayTracking = true, fineDetail = true.)
bool flowConfigure(bool overlayTracking, bool fineDetail, std::string* err = nullptr);

// Bidirectional motion vectors for the middle frame.
//
// prevGray / currGray / nextGray : width*height bytes each, 8-bit luma, row-major.
//                                  Use the same row order as the image that will be
//                                  blurred (the pipeline uses GL bottom-up rows).
//                                  For the first / last frame of a clip pass the
//                                  current frame as the missing neighbour.
// sensitivity                    : 0..1 (clamped; NaN becomes 0.5).
// outVectors                     : receives width*height*4 floats per pixel:
//                                    [0],[1] = forward  vector curr -> next (fx, fy)
//                                    [2],[3] = backward vector curr -> prev (bx, by)
//                                  in FULL-RESOLUTION PIXELS, same row order as the input.
// outFloatCapacity               : number of floats available in outVectors
//                                  (must be >= width*height*4).
//
// The input buffers are copied; the caller may reuse them immediately.
// Raw optical flows are cached internally: the same three frames again, or a window
// that slid forward by one frame, do not recompute optical flow.
bool flowComputeBidirectional(const uint8_t* prevGray,
                              const uint8_t* currGray,
                              const uint8_t* nextGray,
                              int width, int height,
                              float sensitivity,
                              float* outVectors, size_t outFloatCapacity,
                              std::string* err = nullptr);

}  // namespace ovb
