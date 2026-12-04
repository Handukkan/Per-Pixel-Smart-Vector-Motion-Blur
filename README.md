
<p align="center">
  <img src="logo/logo (1).svg" width="160" alt="OpenVectorBlur logo">
</p>

<h1 align="center">OpenVectorBlur</h1>

**Per-pixel smart vector motion blur for Android and Windows.**

Stand as **Open-Source Vector Motion Blur**. OpenVectorBlur adds realistic motion blur to videos you already shot. It estimates how every pixel moves between frames (optical flow), then blurs each pixel along its own motion path in an OpenGL ES shader. The result is an RSMB-style (ReelSmart Motion Blur) look, processed entirely on-device.

## Features

- **Per-pixel vector blur:** every pixel is blurred along its own forward and backward motion vector, so moving objects and camera movement are both handled.
- **Bidirectional optical flow:** motion is estimated with OpenCV's DIS optical flow in both directions, using the previous, current and next frames.
- **Reliability filtering:** a forward-backward consistency check rejects unreliable vectors, and a cross-fill step borrows the negated vector from the opposite direction when only one passes.
- **Camera-motion fallback:** where flow is rejected, a RANSAC-fitted global affine motion model fills in the camera's movement, so low-texture areas don't break up.
- **Speed-adaptive smoothing:** slow pixels get a small smoothing window and fast pixels a larger one; near-static pixels are skipped to save work.
- **Edge-aware sampling:** vectors are fetched unfiltered so foreground and background motion aren't blended, and samples are weighted by speed similarity to keep edges of moving objects clean.
- **Jittered sampling and soft fade:** per-pixel interleaved gradient noise turns ghost copies into fine noise, and a smooth fade avoids a visible boundary between blurred and unblurred regions.
- **Fast iteration:** flow runs at half resolution by default, and raw flows are cached, so moving a slider doesn't recompute optical flow. During export, the cache is reused as the frame window slides forward.
- **Live preview:** scrub a timeline slider and see the blur on any frame before exporting.
- **Full video export:** decodes with MediaCodec, renders with GLES 3.2, and re-encodes to H.264 MP4. Frame count, timestamps, resolution and rotation are preserved (no frame interpolation), and the original audio is copied over.
- **Built-in diagnostics:** an on-screen log shows the exact pipeline step on failure, and resources are released cleanly.

## Preview Looks

Test in My Home Screen:

- Scroll Down Preview:

![Preview1](gif/preview1.gif)

- Scroll Up Preview:

![Preview2](gif/preview2.gif)

- Left/Right Swipe:

![Preview3](gif/preview3.gif)


## How It Works

For each frame N, the export pipeline runs:

1. **Decode:** MediaCodec to SurfaceTexture to RGBA frame.
2. **Grayscale:** frames N-1, N and N+1 are converted for flow estimation.
3. **Flow:** `NativeFlow.computeBidirectionalVectors` (C++ / OpenCV DIS) produces forward and backward vectors, filtered and smoothed as described above.
4. **Blur:** a GLES 3.2 fragment shader (`rsmb_vector_blur.frag`) blurs frame N along those vectors.
5. **Encode:** MediaCodec (AVC) and MediaMuxer write the output MP4.

## Controls

| Control | Range | Default | What it does |
|---------|-------|---------|--------------|
| Blur Amount | 0 - 1.5 | 0.5 | Scales the blur length (like shutter angle) |
| Sensitivity | 0 - 1 | 0.75 | Controls how strictly motion vectors are accepted |
| Samples | 8 - 32 | 16 | Samples taken along each vector; more is smoother but slower |
| Timeline | video length | 0 | Chooses the frame shown in the preview |

## Requirements

- Android 8.0 (API 26) or newer
- A device with OpenGL ES 3.2 support
- `arm64-v8a` architecture
- To build: JDK 17, Android SDK 34, NDK 26.3.11579264, CMake 3.22.1

## Build

**Locally:**

```bash
git clone https://github.com/Handukkan/Per-Pixel-Smart-Vector-Motion-Blur.git
cd Per-Pixel-Smart-Vector-Motion-Blur
gradle assembleDebug
```

The APK is written to `app/build/outputs/apk/debug/app-debug.apk`.

**With GitHub Actions:** run the **Build OpenVectorBlur APK** workflow from the *Actions* tab (manual trigger), then download the `OpenVectorBlur-APK` artifact.

## Usage

1. Install the APK and open the app.
2. Select a video.
3. Scrub the timeline and adjust **Blur Amount**, **Sensitivity** and **Samples** until the preview looks right.
4. Tap **Export**. The blurred video is saved to your Gallery. Storage permission may be requested on older Android versions.

## Project Structure

```text
app/src/main/
├── java/com/openvectorblur/
│   ├── MainActivity.kt          # UI: preview, sliders, export
│   ├── VideoBlurProcessor.kt    # Decode, GL render, encode pipeline
│   ├── NativeFlow.kt            # JNI bridge to the C++ flow engine
│   └── CreditsActivity.kt       # Credits screen
├── cpp/
│   ├── optical_flow_engine.cpp  # DIS flow, consistency check, RANSAC fallback
│   └── CMakeLists.txt
└── assets/
    ├── rsmb_vector_blur.frag    # Vector blur fragment shader
    └── fullscreen.vert
```

## Tuning

Advanced quality and speed settings are constants at the top of `optical_flow_engine.cpp`, such as `kFlowScale` (flow resolution), `kRadius` / `kRadiusFast` (smoothing windows) and the RANSAC parameters. If forward-only and backward-only smears go the same direction on your build, flip `BACK_SIGN` in the shader.

## Built With

- [OpenCV](https://opencv.org/) 4.10 (DIS optical flow)
- Android MediaCodec, MediaMuxer and OpenGL ES 3.2
- Kotlin, Kotlin Coroutines, AndroidX, Material Components

## License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for details.

## Author

Created by [Handukkan](https://github.com/Handukkan).
with the Help of Gemini and Claude (Most of them actually XD)
