// renderer_checks.h - GPU checks for ovb::BlurRenderer, independent of any windowing toolkit.
//
// The checks run on whatever OpenGL context is CURRENT on the calling thread (GL functions
// must already be loaded). renderer_test.cpp creates that context with GLFW.
#pragma once

namespace ovb_test {

// Runs all renderer checks, printing one PASS / FAIL line per check to stdout.
// Returns the number of failed checks (0 = everything passed).
int runRendererChecks();

}  // namespace ovb_test
