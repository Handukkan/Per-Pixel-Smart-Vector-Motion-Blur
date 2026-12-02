# Same as vcpkg's built-in x64-windows-static (static libraries + static C runtime),
# but builds the Release configuration only. That roughly halves the time of the first
# (uncached) CI run, because OpenCV and FFmpeg are not built twice.
# To use the stock triplet instead, set TRIPLET to x64-windows-static in the workflow.
set(VCPKG_TARGET_ARCHITECTURE x64)
set(VCPKG_CRT_LINKAGE static)
set(VCPKG_LIBRARY_LINKAGE static)
set(VCPKG_BUILD_TYPE release)
