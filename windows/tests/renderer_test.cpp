// renderer_test.cpp - runs the GPU checks of ovb::BlurRenderer on a hidden GLFW window.
//
// Needs a real OpenGL 3.3 capable GPU / driver, so it can NOT run on GitHub-hosted runners
// (they have no GPU). Run it on a normal Windows PC.
//
// Exit codes:  0  all checks passed
//              1  at least one check failed (or GLEW failed on a valid context)
//              3  skipped: no OpenGL 3.3 core context could be created on this machine
//                 (no GPU driver, remote desktop session, virtual machine, ...)

#include <GL/glew.h>
#include <GLFW/glfw3.h>

#include <cstdio>

#include "renderer_checks.h"

namespace {

void onGlfwError(int code, const char* description) {
    std::fprintf(stderr, "GLFW error 0x%X: %s\n", static_cast<unsigned>(code), description ? description : "?");
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // unbuffered: nothing is lost if the program crashes
    glfwSetErrorCallback(onGlfwError);
    if (!glfwInit()) {
        std::printf("RENDERER TEST SKIPPED: GLFW could not be initialised\n");
        return 3;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);

    GLFWwindow* window = glfwCreateWindow(64, 64, "OpenVectorBlur renderer test", nullptr, nullptr);
    if (!window) {
        std::printf("RENDERER TEST SKIPPED: could not create an OpenGL 3.3 core context\n"
                    "(no GPU driver, remote desktop session or virtual machine?)\n");
        glfwTerminate();
        return 3;
    }
    glfwMakeContextCurrent(window);

    glewExperimental = GL_TRUE;   // required for core profiles
    const GLenum glewStatus = glewInit();
    if (glewStatus != GLEW_OK) {
        std::printf("RENDERER TEST FAILED: glewInit: %s\n",
                    reinterpret_cast<const char*>(glewGetErrorString(glewStatus)));
        glfwDestroyWindow(window);
        glfwTerminate();
        return 1;
    }
    // glewInit() can leave a harmless GL_INVALID_ENUM behind on core profiles; clear it.
    while (glGetError() != GL_NO_ERROR) {
    }

    const int failed = ovb_test::runRendererChecks();

    glfwDestroyWindow(window);
    glfwTerminate();
    return failed == 0 ? 0 : 1;
}
