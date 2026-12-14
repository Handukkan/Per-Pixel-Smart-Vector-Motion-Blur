# Flow benchmark

Measures what the optical-flow engine is for: how good the *blur* looks.

* `gen_layers.py` renders scenes made of textured, alpha-masked layers with their own affine motion
  (translation, acceleration, rotation, zoom), from natural images bundled with scikit-image
  (grass, gravel, brick, astronaut...). Because the scene is analytic it yields **exact ground-truth
  flow** (with occlusion masks) and a **brute-force motion blur** (average of 40 sub-frames over the shutter).
* `evalq.py` runs the **real engine** (`optical_flow_engine.cpp`, through the desktop harness with a stub
  `JNIEnv`) and scores the vectors (end-point error, bad-vector rate, fast pixels left without a vector, ...).
  With `--blur` it also feeds the vectors to the **real shaders** (`rsmb_tilemax.frag` and
  `rsmb_vector_blur.frag`, headless on Mesa/llvmpipe through `shader_render.py`) and reports the PSNR of the
  result against the brute-force blur, next to the PSNR you would get with *perfect* vectors ("oracle") and with
  no blur at all ("sharp").
* `compare.py` prints a before/after table from two `--json` files.

## Run

```bash
pip install numpy opencv-python-headless scipy pillow scikit-image moderngl
# C++ side: g++, OpenCV dev headers (core, imgproc, video, imgcodecs), a JDK for jni.h
python3 gen_layers.py scenes                      # all scenes (~1 GB), or name some: ... scenes small cut
./build_harness.sh ./h_new                        # the engine in this checkout
git show <old-commit>:app/src/main/cpp/optical_flow_engine.cpp > old_engine.cpp
./build_harness.sh ./h_old old_engine.cpp         # any other version to compare with
python3 evalq.py ./h_old old "1 1 0 0.75 1" --blur --json old.json     # flags: overlay fine large sens fast
python3 evalq.py ./h_new new "1 1 0 0.75 1" --blur --json new.json
python3 compare.py old.json new.json
```

`OVB_SCENES` sets the scene folder (default `./scenes`), `OVB_ASSETS` the shader folder.
`evalq.py` deletes its (15 MB per frame) output files after scoring unless you pass `--keep`.

## Scenes

| scene | what it tests |
|---|---|
| `obj` | two textured objects (rotating, accelerating) crossing over a still grass field |
| `pan` | fast pan over gravel with a static HUD |
| `follow` | follow-cam: a still object in front of a brick wall rushing by at 45 px/frame |
| `parallax`, `parallax2` | four layers moving at different speeds with irregular outlines; the fastest 70 px/frame |
| `multi` | six mid-size objects with different speeds and rotations |
| `zoom`, `rot` | continuous (non-layered) motion fields |
| `small` | five 36-64 px balls moving 40-65 px/frame over grass (smaller than they move) |
| `noise` | `obj` with sensor noise and exposure flicker |
| `cut` | a hard cut after the third frame |

## Results (1280x720, app defaults: overlay on, fine detail on, sensitivity 0.75, fast motion on)

PSNR in dB of the blurred frame (blur amount 0.5, 16 samples) against the brute-force blur. "oracle" uses the
exact ground-truth vectors in the same shader, so it is the ceiling for any flow engine.

| scene | before | after | change | oracle |
|---|---:|---:|---:|---:|
| obj | 44.39 | 44.21 | -0.18 | 47.56 |
| pan | 41.77 | 41.82 | +0.05 | 44.04 |
| follow | 41.78 | 41.67 | -0.11 | 45.24 |
| parallax | 31.84 | 35.09 | **+3.25** | 38.51 |
| parallax2 | 31.40 | 32.22 | +0.82 | 38.21 |
| multi | 38.70 | 38.43 | -0.28 | 40.24 |
| zoom | 44.21 | 44.21 | 0.00 | 44.29 |
| rot | 47.43 | 47.40 | -0.03 | 47.71 |
| small | 37.66 | 47.16 | **+9.50** | 49.33 |
| noise | 35.87 | 35.90 | +0.03 | 36.25 |
| mean | | | **+1.31** | |

* `cut`: the mean vector magnitude smeared across the cut falls from 25.1 px to 0.
* `small`: the share of fast pixels left without a vector falls from 87% to 4%.
* The repo's own `tools/fast-motion-tesr` suite: 31 of 33 score bands unchanged, one band 0% to 98% good (a block
  leaving the frame at 150 px/frame), one extreme-speed band 3.6 points lower (89.5% to 85.9%).
* Fine detail off: `small` +10.3, `obj` +1.7, `parallax` +0.7, `multi` +0.2.
* Cost: about +2% flow time on footage without fast movers or layered motion, about +20-35% on the `parallax` and
  `small` scenes (single x86 core; not measured on a phone).

## What this does and does not show

* The scenes are synthetic: sharp, noise-free textures with known motion. There is no motion blur in the source
  frames and no real camera behaviour. Differences below about 0.3 dB are within what tiny vector changes cause on
  high-contrast texture.
* It compares against an exact brute-force blur, **not against ReelSmart Motion Blur**; RSMB was not available to
  test. "Near RSMB" cannot be claimed from this.
* The numbers are from the desktop build of the engine (OpenCV 4.6 on x86). The Android build uses OpenCV 4.10 and
  `-ffast-math`; the latter was checked to give the same vectors on the desktop, the former was not.
