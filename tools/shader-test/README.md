# Shader test bench

Runs `rsmb_tilemax.frag` + `rsmb_vector_blur.frag` headless (software GL) on synthetic scenes with
known motion and compares the result with a brute-force motion blur (average of many sub-frames).

    pip install moderngl numpy scipy pillow     # plus Mesa EGL, e.g. apt install libegl1 libgl1-mesa-dri
    python3 run.py 0.5                          # blur amount; writes out_<scene>.png (sharp | old | new | true)

By default "old" is the version committed at git HEAD (the previous shader until you commit the new one); set `OLD_SHADER=/path/to/old.frag` to compare another
version (it must not need `uTileMax`). The GLSL ES 3.20 header is swapped for desktop 3.30 when loading.
Scenes: A fast block over still background, B camera pan, C still GUI over pan, D parallax,
E follow-cam, F radial zoom.
