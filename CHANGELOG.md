# Changelog

## 1.5

Speed and a new look. On a Helio G85 phone a 1920x804 export went from about 2.4 s to about 0.25 s per frame (about 9.7x), see [Performance](README.md#performance).

### Added
- **Smooth look** switch: soft, even blur along smoothed motion vectors. Off gives the previous layered look, which is unchanged.
- **Fast engine** switch: the flow engine works on frames about 512 px on the long side (only with Smooth look; Fine detail and Overlay tracking always use full size) and the GPU scales the vectors up.
- Per-stage timing in the export log (`Flow stages (ms/frame)`), the vector grid size (`Flow grid`) and `wait=` / `decode=` per frame.
- Redesigned interface (new theme, `UiKit`).

### Changed
- Export pipeline: the flow of the next frame runs on a worker thread while the current frame is rendered and encoded. Needs one extra vector buffer; it switches itself off when the memory limit is too low.
- The motion vectors reach the GPU as a small grid instead of full-size data, and the GPU passes that Smooth look never reads (tile maxima, dominant motion) are skipped.
- The fast-mover search shares its image transforms between objects and runs on all cores (identical results).
- Grayscale conversion moved to native code.
- The live export preview shows every frame up to about 12 per second (it showed every second frame at 4 fps).
- Native code is compiled with `-O3` in debug builds too (CMake had been adding `-O0` after it).
- The window theme is set in the manifest, so the app window should be dark from the first frame instead of switching in `onCreate`.

### Fixed
- First and last frames, and duplicated frames, no longer leave fast objects unblurred: a neighbour that is identical to the current frame is treated as missing and the other side is mirrored.

### Project
- Release build type, optional stable signing through repository secrets, and a release workflow for version tags ([`RELEASING.md`](RELEASING.md)).
- `.gitignore`; removed duplicated scripts from the repository root and empty placeholder files; `tools/fast-motion-tesr` renamed to `tools/fast-motion-test` (the README links already pointed there); the logo file is now `logo/logo.svg`.
- `tools/flow-benchmark/shader_render.py` can render vector grids smaller than the frame.
