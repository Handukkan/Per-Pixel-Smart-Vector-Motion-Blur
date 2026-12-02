// blur_renderer.h - OpenVectorBlur per-pixel vector blur on the GPU (Windows port).
//
// Offscreen renderer: a desktop OpenGL 3.3 core fragment shader (ported from the Android
// GLES 3.2 shader) draws into an internal framebuffer object (FBO). The result can be shown
// directly with ImGui::Image (resultTexture()) or read back to the CPU (readPixels()).
//
// No GUI toolkit and no window code in here. The CALLER owns the OpenGL context:
//   * create a 3.3 core context (GLFW) and make it current on the calling thread,
//   * load the GL functions (glewInit(), with glewExperimental = GL_TRUE),
//   * create / use / destroy the BlurRenderer on that same thread while the context is current.
// A renderer belongs to the context it was created in. To render from two threads (UI preview
// and export worker) use two contexts and two BlurRenderer objects.
//
// ROW ORDER: everything is TOP-DOWN. Row 0 of the RGBA frame, row 0 of the motion vectors and
// row 0 of readPixels() are the TOP of the image. With ImGui::Image(..) and its default UVs
// (0,0)-(1,1) the result is displayed upright. The flow engine must be fed gray frames with the
// same row order (it is orientation-agnostic as long as both agree).
//
// Methods return true on success; on failure they return false and, if `err` is not null,
// store a readable message. They never throw. After a failed call the OpenGL state of the
// caller is still restored.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ovb {

class BlurRenderer {
public:
    BlurRenderer();
    // Releases the GL objects. The context that created them must be current (or already gone,
    // in which case call release() never; destroy renderers BEFORE destroying their window).
    ~BlurRenderer();

    BlurRenderer(const BlurRenderer&) = delete;
    BlurRenderer& operator=(const BlurRenderer&) = delete;

    // Creates the shader program, quad, textures and FBO for frames of width x height pixels.
    // Fails with a clear message if there is no usable context, the OpenGL version is below
    // 3.3, GL functions are not loaded, the size exceeds GL_MAX_TEXTURE_SIZE, shader
    // compilation / linking fails, or the framebuffer is incomplete.
    // Calling init() again re-creates everything (use it when the video size changes).
    bool init(int width, int height, std::string* err = nullptr);

    // Deletes all GL objects. Safe to call repeatedly.
    void release();

    bool isInitialized() const;
    int width() const;
    int height() const;

    // frame: width*height*4 bytes RGBA8, top-down, ALPHA MUST BE 255 (the alpha channel is
    //        blended like a colour channel and is shown by ImGui as transparency).
    bool uploadFrame(const uint8_t* rgba, std::string* err = nullptr);

    // vectors: width*height*4 floats per pixel (fx, fy, bx, by) in full-resolution pixels,
    //          exactly what ovb::flowComputeBidirectional() produces. Stored as RGBA16F.
    bool uploadVectors(const float* vectors, std::string* err = nullptr);

    // Draws the blurred frame into the internal FBO using the textures uploaded earlier.
    // Slider changes (blur amount, samples) only need this call - no re-upload, no new flow.
    // blurAmount: 0..1.5 in the UI, samples: 8..32 in the UI (samples <= 0 or blurAmount <= 0
    // gives the unblurred frame, as in the Android shader).
    bool render(float blurAmount, int samples, std::string* err = nullptr);

    // uploadFrame + uploadVectors + render.
    bool draw(const uint8_t* rgba, const float* vectors, float blurAmount, int samples,
              std::string* err = nullptr);

    // RGBA8 texture holding the last render() result (0 if not initialised). Valid in the
    // context that owns the renderer, until the next init()/release().
    unsigned int resultTexture() const;

    // Full-resolution readback of the last result: width*height*4 bytes, top-down RGBA.
    bool readPixels(uint8_t* dstRgba, size_t capacityBytes, std::string* err = nullptr);

    // Cheap small readback for live previews (blit to a small FBO, then glReadPixels):
    // scales the result so its longer side is at most maxDim (never up-scales).
    // outRgba is resized to outW*outH*4, top-down RGBA.
    bool readPixelsScaled(int maxDim, std::vector<uint8_t>& outRgba, int& outW, int& outH,
                          std::string* err = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace ovb
