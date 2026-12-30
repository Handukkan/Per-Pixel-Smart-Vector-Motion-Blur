
<p align="center">
  <img src="logo/logo.svg" width="160" alt="OpenVectorBlur logo">
</p>

<h1 align="center">OpenVectorBlur</h1>

**Per-pixel smart vector motion blur for Android.**

Stand as **Open-Source Vector Motion Blur**. OpenVectorBlur adds realistic motion blur to videos you already shot. It estimates how every pixel moves between frames (optical flow), then blurs each pixel along its own motion path in an OpenGL ES shader. The result is an RSMB-style (ReelSmart Motion Blur) look, processed entirely on-device.

## Features

- **Per-pixel vector blur:** every pixel is blurred along its own forward and backward motion vector, so moving objects and camera movement are both handled.
- **Bidirectional optical flow:** motion is estimated with OpenCV's DIS optical flow in both directions, using the previous, current and next frames.
- **Reliability filtering:** a forward-backward consistency check rejects unreliable vectors, and a cross-fill step borrows the negated vector from the opposite direction when only one passes.
- **Camera-motion fallback:** where flow is rejected, a RANSAC-fitted global affine motion model fills in the camera's movement, so low-texture areas don't break up.
- **Scene-cut detection:** when most of the picture cannot be explained even after motion compensation (a hard cut), that direction gets no vectors at all, so one shot is never smeared into the next. Exposure changes and flashes are ignored.
- **Fast-mover recovery:** small objects that move farther than DIS can follow (a thrown ball, a bird, a swinging hand) are found by matching them in the previous and next frame at once, which also settles repeating textures like grass and gravel.
- **Checked guesses:** vectors that were rejected and then filled in are compared with the pixels; next to a fast object the nearby background's motion replaces the object's smeared vector when it clearly explains the picture better.
- **Speed-adaptive smoothing:** slow pixels get a small smoothing window and fast pixels a larger one; near-static pixels are skipped to save work.
- **Edge-aware sampling:** vectors are fetched unfiltered so foreground and background motion aren't blended, and samples are weighted by speed similarity to keep edges of moving objects clean.
- **Jittered sampling and soft fade:** per-pixel interleaved gradient noise turns ghost copies into fine noise, and a smooth fade avoids a visible boundary between blurred and unblurred regions.
- **Fast iteration:** raw flows are cached, so moving a slider doesn't recompute optical flow. During export, the cache is reused as the frame window slides forward.
- **Smooth look:** an even, soft blur: each pixel is averaged along its own smoothed motion vector, with no layering. Turn it off for the layered RSMB-style look where fast objects smear over a still background.
- **Fast engine:** with Smooth look, the whole flow engine runs on frames about 512 px on the long side and the GPU scales the vectors up. On the test footage the picture stays the same; the engine gets several times faster (see [Performance](#performance)).
- **Pipelined export:** the optical flow of the next frame is computed on a worker thread while the current frame is rendered and encoded.
- **Live preview:** scrub a timeline slider and see the blur on any frame before exporting.
- **Full video export:** decodes with MediaCodec, renders with GLES 3.2, and re-encodes to H.264 MP4. Frame count, timestamps, resolution and rotation are preserved (no frame interpolation), and the original audio is copied over.
- **Built-in diagnostics:** an on-screen log shows the exact pipeline step on failure, and resources are released cleanly. During export it also prints the time of every flow stage per frame (`Flow stages (ms/frame)`), which shows where the time goes on your phone.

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
2. **Grayscale:** frames N-1, N and N+1 are converted for flow estimation (native code).
3. **Flow:** `NativeFlow.computeBidirectionalVectors` (C++ / OpenCV DIS) produces forward and backward vectors, filtered and smoothed as described above. With Smooth look and Fast engine it works on frames about 512 px wide and returns a small vector grid (`NativeFlow.flowSize`); otherwise it returns full-size vectors.
4. **Blur:** a GLES 3.2 fragment shader (`rsmb_vector_blur.frag`) blurs frame N along those vectors, scaling the vector grid to the frame. In Smooth look it averages along each pixel's own (interpolated) vectors. In the layered look, a small tile-max pass (`rsmb_tilemax.frag`) first finds the fastest vectors near every pixel, so a fast object also smears over the still background beside it, and the background shows through its soft edges, as in RSMB. Motion relative to the frame's dominant (camera) motion decides what is in front.
5. **Encode:** MediaCodec (AVC) and MediaMuxer write the output MP4.

Steps 3 and 5 overlap: while frame N is rendered and encoded, the flow of frame N+1 is already running on a worker thread (`FramePipeline` in `VideoBlurProcessor.kt`).

## Controls

| Control | Range | Default | What it does |
|---------|-------|---------|--------------|
| Blur Amount | 0 - 1.5 | 0.5 | Scales the blur length (like shutter angle) |
| Sensitivity | 0 - 1 | 0.75 | Controls how strictly motion vectors are accepted |
| Samples | 8 - 32 | 16 | Samples taken along each vector; more is smoother but slower |
| Timeline | video length | 0 | Chooses the frame shown in the preview |

Switches:

| Switch | Default | What it does |
|--------|---------|--------------|
| Overlay tracking | off | Keeps blurring moving things behind static banners, text and translucent GUI; opaque overlays stay sharp |
| Fine detail | off | Slower, finer flow for small fast detail (asphalt, grass, gravel) |
| Fast motion | on | Recovers vectors for very fast motion: the ground rushing past when moving forward or zooming (radial blur), hard pans. See below |
| Smooth look | on | Soft, even blur along smoothed vectors (see Features). Off gives the layered RSMB-style look |
| Fast engine | on | Runs the flow engine on smaller frames (needs Smooth look). Always full size when **Fine detail** or **Overlay tracking** is on, because those need pixel-accurate flow and edges. Turn it off if tiny, very fast objects lose their blur |

**For speed:** Fine detail and Overlay tracking default to on, which keeps the engine at full size. Turn them off (and keep Smooth look and Fast engine on) for the fastest export on footage without HUD or text.

### Fast motion

When the camera moves forward quickly, the pixels that move the most are the ones that **leave the frame** (the near ground at the bottom of the picture). The forward-backward check cannot be evaluated for them, so they used to be rejected, and the fallbacks guessed badly: the near ground got no blur, or a heavy blob. With *Fast motion* on, those vectors are kept as unverified candidates and checked another way:

1. A ground-plane (homography) model is fitted over verified vectors **and** candidates together, so the fast near field takes part in the fit.
2. A candidate is accepted if the model explains it; otherwise the model's own prediction is used, but only where the measured vector of the opposite direction vouches for it (direction and rough length must agree).
3. Mirroring one direction into the other (`bwd = -fwd`) is scaled by the ratio of the two models, because under perspective the near ground accelerates (`|fwd| / |bwd| = (Z+dz)/(Z-dz)`).
4. Verified vectors that are far slower than the model predicts are replaced if the images refute them (optical flow giving up on repetitive texture returns ~0 in both directions, which passes the consistency check), and flat patches follow the model if the nearest textured structure does. Static HUD panels are protected because their edges are unchanged between frames.

It only runs when there are enough fast, unverifiable pixels, and costs roughly 10-20% more flow time on such frames. Footage without such motion is unaffected. The constants are the `kOff*` block at the top of `optical_flow_engine.cpp`.

The behaviour is covered by a synthetic test bench that runs the real C++ engine on a voxel-style ground with exact ground truth; see [`tools/fast-motion-test`](tools/fast-motion-test/README.md).

### Cuts, fast movers and checked guesses

Three more stages of the flow engine (`optical_flow_engine.cpp`, constants in the `kCut*`, `kLm*` and `kRefill*` blocks):

- **Scene cuts** (`detectSceneCut`): after motion compensation, a pair of frames whose 16 px blocks are mostly unexplained (mean error above 18 gray levels, block offset removed) *and* which also differ without compensation is a cut. This is the approach of MVTools' scene-change threshold. The cut direction is emptied, nothing is mirrored into it, and the other direction still blurs normally.
- **Fast movers** (`recoverMovers`): pixels that differ from both neighbouring frames and that DIS explains in neither direction are grouped into blobs. Each blob is searched in the next frame at `+d` and in the previous frame at `-d` (constant velocity) with one summed matching error, then refined at full resolution and grown to the whole object. Weak matches (above `kLmMaxMse`) and ambiguous ones are discarded. It runs on every frame and exits early when there is no such blob; the old `largeMotion` switch is kept for API compatibility but is no longer needed.
- **Checked guesses** (`refillGuessed`): for 4x4 blocks of copied or mirrored vectors, the vectors that dominate the frame (peaks of the vector histogram, refined to sub-pixel) and well-supported neighbours are offered as alternatives. A candidate replaces the guess only if it matches the previous or next frame clearly better. It is skipped when the vector field is continuous (zoom, forward driving), where the fast-motion model is in charge.

### Flow benchmark

[`tools/flow-benchmark`](tools/flow-benchmark/README.md) runs the real engine and the real blur shaders on layered scenes with exact ground truth and scores the blur against a brute-force sub-frame average. On eleven scenes it improved the mean PSNR by about 1.3 dB, by about 9.5 dB on small fast objects, by about 3 dB on a multi-layer parallax scene, and removed all vector leakage across scene cuts. The largest loss on any scene was 0.3 dB. See the tool's README for the table and the caveats.

## Performance

Measured on a TECNO LG6n (Helio G85, Mali-G52) exporting a 1920x804, 24 fps, 26 s clip (644 frames) with Fine detail and Overlay tracking off, Fast motion and Smooth look on:

| Build | Time per frame | Whole export |
|-------|---------------|--------------|
| Before the speed work (v1.3 and v1.4 code, debug build) | about 2.4 s | about 25 minutes |
| v1.4 release | about 0.25 s (4.1 fps) | 159 s |

Calm scenes export at 5 to 6 fps and busy ones at 3 to 4 fps on that phone. What changed: the engine works on small frames (Fast engine), the vectors reach the GPU as a small grid instead of full-size data, unused GPU passes are skipped in Smooth look, the mover search shares its image transforms and runs on all cores, grayscale conversion is native, and flow overlaps with rendering and encoding. v1.5 also forces `-O3` for the native code in every build type. CMake adds `-O0` after the `-O3` from `cppFlags` in debug builds, so the debug build above most likely ran the engine unoptimised; on a desktop core the engine alone is about twice as fast with `-O3`. Expect a release build to be faster than the numbers above.

Quality was checked against the previous engine and against a reference app's output on two test clips (about 65 dB against the previous output on a mostly flat clip; equal or slightly closer to the reference on a textured one). That is a small test set: if tiny, very fast objects lose blur, turn **Fast engine** off.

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
gradle assembleRelease      # optimised; or: gradle assembleDebug
```

The APK is written to `app/build/outputs/apk/release/app-release.apk` (or `.../debug/app-debug.apk`). Without a release keystore the release APK is signed with the debug key, so it installs but cannot update a build signed with another key. The native code is compiled with `-O3` in both variants.

**With GitHub Actions:** run the **Build OpenVectorBlur APK** workflow from the *Actions* tab (choose `release` or `debug`), then download the `OpenVectorBlur-APK` artifact. Pushing a tag such as `v1.4` builds the release APK and attaches it to a GitHub Release. See [`RELEASING.md`](RELEASING.md) for signing and the release steps.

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
│   ├── UiKit.kt                 # Palette and view helpers shared by the screens
│   └── CreditsActivity.kt       # Credits screen
├── cpp/
│   ├── optical_flow_engine.cpp  # DIS flow, consistency check, RANSAC fallback, fast-motion recovery, scene cuts, mover recovery
│   └── CMakeLists.txt
└── assets/
    ├── rsmb_vector_blur.frag    # Vector blur fragment shader (reconstruction filter)
    ├── rsmb_tilemax.frag        # Tile-max pass for the blur shader
    └── fullscreen.vert
tools/
├── fast-motion-test/            # Desktop test bench for the flow engine (synthetic scenes + ground truth)
└── flow-benchmark/              # Layered scenes + real engine + real shaders, scored against a brute-force blur
```

## Tuning

Advanced quality and speed settings are constants at the top of `optical_flow_engine.cpp`, such as `kFlowScale` (flow resolution), `kEngineTargetLong` (size the Fast engine works at), `kRadius` / `kRadiusFast` (smoothing windows) and the RANSAC parameters. If forward-only and backward-only smears go the same direction on your build, flip `BACK_SIGN` in the shader. The blur shader's depth softness (`DEPTH_SOFT_*`) and trail tolerance (`TRAIL_TOL_*`) are constants at its top. `tools/shader-test` runs the shaders on synthetic scenes against a brute-force motion blur (needs `moderngl`, `numpy`, `scipy`, `pillow` and a software GL such as Mesa).

## Built With

- [OpenCV](https://opencv.org/) 4.10 (DIS optical flow)
- Android MediaCodec, MediaMuxer and OpenGL ES 3.2
- Kotlin, Kotlin Coroutines, AndroidX, Material Components

## License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for details.

## Author

Created by [Handukkan (HikkiV)](https://github.com/Handukkan).
with the Help of Gemini and Claude (Most of them actually XD)
