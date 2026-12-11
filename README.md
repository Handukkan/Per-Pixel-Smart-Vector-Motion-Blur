# Fast-motion test bench

Runs the **real** `optical_flow_engine.cpp` on a desktop (through a stub `JNIEnv`) over synthetic
scenes with exact ground truth, and scores the vectors it produces. It exists to measure how the
flow pipeline behaves on very fast motion, and to catch regressions.

## Scenes (`gen_scene.py`)

A voxel-style ground: a 1 m grid of pixelated tiles drawn from 5 random 16x16 variants (repetitive
on purpose), a flat sky, distance fog and a static HUD (hotbar + crosshair). The camera is pitched
down 12 degrees, FOV 70.

| scene | what moves | GT flow |
|-------|-----------|---------|
| `fwd` (`0.1 0.3 0.6 1.0`) | camera moves forward by that many metres per frame | 8 px median at 0.1 ... 97 px median / 480 px max at 1.0 |
| `back` (speed -0.6) | camera backs up (the backward flow is the fast one) | like `0.6` mirrored |
| `pan` | camera turns 4 deg per frame | about 70 px |
| `obj` / `obj_s` | static camera, a textured block slides right at 150 / 60 px per frame and leaves the frame | constant |

## Run

```bash
sudo apt install g++ libopencv-dev openjdk-21-jdk-headless   # jni.h + OpenCV (4.6+ is fine)
pip install numpy opencv-python-headless

for s in 0.1 0.3 0.6 1.0; do python3 gen_scene.py scene_$s $s 5 hud fwd; done
python3 gen_scene.py scene_back -0.6 5 hud fwd
python3 gen_scene.py scene_pan 0 5 hud pan 4.0
python3 gen_scene.py scene_obj 150 5 hud obj
python3 gen_scene.py scene_obj_s 60 5 hud obj

./build.sh                                   # -> ./harness
python3 evalflow.py ./harness off "1 1 0 0.75 0" 0.6,1.0,back      # option OFF  (flags: overlay fine large sensitivity fast)
python3 evalflow.py ./harness on  "1 1 0 0.75 1" 0.6,1.0,back      # option ON
```

`evalflow.py` reports, per ground-truth speed band: **good%** (error within max(2 px, 20%)),
**missing%** (vector shorter than 30% of the truth: no blur) and **over%** (longer than 1.8x: blobs),
plus HUD, sky and static-background leakage (those must stay near 0).
`rawdis.py <speed>` shows how raw DIS alone does in the same bands.

Note: with the fast-motion flag off (last argument 0) the engine's output is bit-identical to the
engine before the feature existed.
