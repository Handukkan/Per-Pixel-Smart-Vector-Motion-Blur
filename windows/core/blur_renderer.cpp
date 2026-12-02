// blur_renderer.cpp - offscreen OpenGL 3.3 core renderer for the OpenVectorBlur vector blur.
// Port of BlurRenderer / Quad / OffscreenTarget / PreviewReader from VideoBlurProcessor.kt
// (Android, GLES 3.2) to desktop OpenGL 3.3 core. See blur_renderer.h for the contract.
//
// Differences from the Android version that are NOT cosmetic:
//   * glTexStorage2D (GL 4.2 / ES 3.0) is replaced by glTexImage2D with null data (GL 3.3 core).
//   * Rows are top-down end to end (no vertical flips); the shader text is unchanged, so only
//     the per-pixel jitter pattern is mirrored vertically compared with Android.
//   * The caller's OpenGL state (bound FBOs, viewport, program, VAO, texture bindings, pixel
//     store, enable bits) is saved and restored around every call, because the renderer shares
//     its context with the Dear ImGui OpenGL3 backend in the GUI.

#include "blur_renderer.h"

#include <GL/glew.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace ovb {
namespace {

// ---------------------------------------------------------------------------------------
// Shaders (embedded, so the executable needs no extra files).
// Ported from app/src/main/assets/{fullscreen.vert,rsmb_vector_blur.frag}:
//   "#version 320 es" -> "#version 330 core", "precision highp float;" removed.
//   Everything else is identical (texture / texelFetch / textureSize are valid in 330 core).
// ---------------------------------------------------------------------------------------

const char* const kVertexShader = R"GLSL(#version 330 core

layout(location = 0) in vec2 aPosition;
layout(location = 1) in vec2 aTexCoord;

out vec2 vUv;

void main() {
    vUv = aTexCoord;
    gl_Position = vec4(aPosition, 0.0, 1.0);
})GLSL";

const char* const kFragmentShader = R"GLSL(#version 330 core

in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uCurrentFrame;
uniform sampler2D uMotionVectors;
uniform float uBlurAmount;
uniform int uSamples;

// Sign for the backward trace.
//  +1.0 : .ba is a conventional backward flow (current -> previous frame),
//         so the previous position is uv + vBack.
//  -1.0 : .ba points in the direction of motion, so use uv - vBack.
// If forward-only and backward-only smears go the SAME way, flip this.
const float BACK_SIGN = 1.0;

// How strictly a tap must move like the center pixel to contribute.
// 1.0 = lenient (old behaviour). Higher values keep static objects and
// differently-moving neighbours from bleeding into fast pixels.
const float SPEED_SELECTIVITY = 2.5;

// Unfiltered vector fetch: LINEAR filtering would blend foreground and
// background vectors at edges and invent in-between motions.
vec4 fetchVec(vec2 uv, vec2 flowSize) {
    ivec2 p = clamp(ivec2(uv * flowSize), ivec2(0), ivec2(flowSize) - ivec2(1));
    return texelFetch(uMotionVectors, p, 0);
}

void main() {
    vec4 centerColor = texture(uCurrentFrame, vUv);

    vec2 frameSize = vec2(textureSize(uCurrentFrame, 0));
    vec2 flowSize  = vec2(textureSize(uMotionVectors, 0));

    // Flow may be computed at a lower resolution than the frame.
    // Displacements are in flow pixels, so rescale to frame pixels.
    vec2 flowScale = frameSize / flowSize;
    vec2 pxToUv    = 1.0 / frameSize;

    vec4 vecData = fetchVec(vUv, flowSize);

    vec2 centerFwdPx  = vecData.rg * flowScale;   // frame pixels
    vec2 centerBackPx = vecData.ba * flowScale;

    vec2 vFwd  = centerFwdPx  * pxToUv * uBlurAmount * 0.5;  // UV
    vec2 vBack = centerBackPx * pxToUv * uBlurAmount * 0.5;

    // Soft fade instead of a hard on/off cutoff, so there is no visible
    // boundary between blurred and unblurred regions.
    float blurPx = max(length(centerFwdPx), length(centerBackPx)) * uBlurAmount * 0.5;
    float fade   = smoothstep(0.25, 1.0, blurPx);

    if (fade <= 0.0 || uSamples <= 0) {
        fragColor = centerColor;
        return;
    }

    float centerSpeedF = length(centerFwdPx);
    float centerSpeedB = length(centerBackPx);

    // Per-pixel jitter (interleaved gradient noise): turns visible ghost
    // copies into fine noise, which reads as real motion blur.
    float jitter = fract(52.9829189 * fract(dot(gl_FragCoord.xy,
                         vec2(0.06711056, 0.00583715))));

    vec4 accum = centerColor;
    float totalWeight = 1.0;
    float invSamples = 1.0 / float(uSamples);

    for (int i = 0; i < uSamples; i++) {
        float t = (float(i) + jitter) * invSamples;

        // Forward
        vec2 uvF = vUv + vFwd * t;
        if (uvF.x >= 0.0 && uvF.x <= 1.0 && uvF.y >= 0.0 && uvF.y <= 1.0) {
            vec2 sPx = fetchVec(uvF, flowSize).rg * flowScale;
            // Speed similarity, normalized by the center speed so it behaves
            // the same for a 2px move and a 60px move.
            float w = exp(-SPEED_SELECTIVITY * abs(length(sPx) - centerSpeedF) / (centerSpeedF + 1.0));
            accum += texture(uCurrentFrame, uvF) * w;
            totalWeight += w;
        }

        // Backward
        vec2 uvB = vUv + BACK_SIGN * vBack * t;
        if (uvB.x >= 0.0 && uvB.x <= 1.0 && uvB.y >= 0.0 && uvB.y <= 1.0) {
            vec2 sPx = fetchVec(uvB, flowSize).ba * flowScale;
            float w = exp(-SPEED_SELECTIVITY * abs(length(sPx) - centerSpeedB) / (centerSpeedB + 1.0));
            accum += texture(uCurrentFrame, uvB) * w;
            totalWeight += w;
        }
    }

    vec4 blurred = accum / totalWeight;
    fragColor = mix(centerColor, blurred, fade);
})GLSL";

// ---------------------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------------------

void setError(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

const char* glErrorName(GLenum e) {
    switch (e) {
        case GL_INVALID_ENUM: return "GL_INVALID_ENUM";
        case GL_INVALID_VALUE: return "GL_INVALID_VALUE";
        case GL_INVALID_OPERATION: return "GL_INVALID_OPERATION";
        case GL_INVALID_FRAMEBUFFER_OPERATION: return "GL_INVALID_FRAMEBUFFER_OPERATION";
        case GL_OUT_OF_MEMORY: return "GL_OUT_OF_MEMORY";
        default: return "GL_ERROR";
    }
}

// Clears stale errors (from other code sharing the context) so we only report our own.
void drainGlErrors() {
    for (int i = 0; i < 32 && glGetError() != GL_NO_ERROR; ++i) {
    }
}

// Returns true if no GL error is pending; otherwise fills err and returns false.
bool checkGl(const char* stage, std::string* err) {
    GLenum first = GL_NO_ERROR;
    for (int i = 0; i < 32; ++i) {
        const GLenum e = glGetError();
        if (e == GL_NO_ERROR) break;
        if (first == GL_NO_ERROR) first = e;
    }
    if (first == GL_NO_ERROR) return true;
    char buf[160];
    std::snprintf(buf, sizeof buf, "OpenGL error %s (0x%04X) during %s", glErrorName(first),
                  static_cast<unsigned>(first), stage);
    setError(err, buf);
    return false;
}

std::string shaderInfoLog(GLuint s) {
    GLint len = 0;
    glGetShaderiv(s, GL_INFO_LOG_LENGTH, &len);
    if (len <= 1) return "(no log)";
    std::vector<char> buf(static_cast<size_t>(len));
    glGetShaderInfoLog(s, len, nullptr, buf.data());
    return std::string(buf.data());
}

std::string programInfoLog(GLuint p) {
    GLint len = 0;
    glGetProgramiv(p, GL_INFO_LOG_LENGTH, &len);
    if (len <= 1) return "(no log)";
    std::vector<char> buf(static_cast<size_t>(len));
    glGetProgramInfoLog(p, len, nullptr, buf.data());
    return std::string(buf.data());
}

GLuint compileShader(GLenum type, const char* src, const char* name, std::string* err) {
    const GLuint s = glCreateShader(type);
    if (!s) {
        setError(err, std::string("glCreateShader failed for ") + name);
        return 0;
    }
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        const std::string log = shaderInfoLog(s);
        glDeleteShader(s);
        setError(err, std::string(name) + " compile failed: " + log);
        return 0;
    }
    return s;
}

GLuint linkProgram(const char* vertSrc, const char* fragSrc, std::string* err) {
    const GLuint vs = compileShader(GL_VERTEX_SHADER, vertSrc, "Vertex shader", err);
    if (!vs) return 0;
    const GLuint fs = compileShader(GL_FRAGMENT_SHADER, fragSrc, "Fragment shader", err);
    if (!fs) {
        glDeleteShader(vs);
        return 0;
    }
    const GLuint p = glCreateProgram();
    if (!p) {
        glDeleteShader(vs);
        glDeleteShader(fs);
        setError(err, "glCreateProgram failed");
        return 0;
    }
    glAttachShader(p, vs);
    glAttachShader(p, fs);
    glLinkProgram(p);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    glDeleteShader(vs);
    glDeleteShader(fs);
    if (!ok) {
        const std::string log = programInfoLog(p);
        glDeleteProgram(p);
        setError(err, "Program link failed: " + log);
        return 0;
    }
    return p;
}

// Level-0-only texture with immutable-free allocation (glTexImage2D, valid in GL 3.3 core).
GLuint createTexture(int w, int h, GLint internalFormat, GLint filter) {
    GLuint id = 0;
    glGenTextures(1, &id);
    glBindTexture(GL_TEXTURE_2D, id);
    glTexImage2D(GL_TEXTURE_2D, 0, internalFormat, w, h, 0, GL_RGBA,
                 internalFormat == GL_RGBA16F ? GL_FLOAT : GL_UNSIGNED_BYTE, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filter);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    return id;
}

// FBO with `tex` as colour attachment 0. Returns 0 (and fills err) if it is not complete.
GLuint createFbo(GLuint tex, int w, int h, std::string* err) {
    GLuint fbo = 0;
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    const GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (status != GL_FRAMEBUFFER_COMPLETE) {
        char buf[120];
        std::snprintf(buf, sizeof buf, "Offscreen %dx%d framebuffer incomplete (status=0x%04X)", w, h,
                      static_cast<unsigned>(status));
        setError(err, buf);
        glDeleteFramebuffers(1, &fbo);
        return 0;
    }
    return fbo;
}

// Saves the OpenGL state this renderer touches and restores it on destruction, so the renderer
// can share a context with Dear ImGui's OpenGL3 backend without disturbing it.
class GlStateGuard {
public:
    GlStateGuard() {
        glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &drawFbo_);
        glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &readFbo_);
        glGetIntegerv(GL_VIEWPORT, viewport_);
        glGetIntegerv(GL_CURRENT_PROGRAM, &program_);
        glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &vao_);
        glGetIntegerv(GL_ARRAY_BUFFER_BINDING, &arrayBuffer_);
        glGetIntegerv(GL_ACTIVE_TEXTURE, &activeTexture_);
        glActiveTexture(GL_TEXTURE0);
        glGetIntegerv(GL_TEXTURE_BINDING_2D, &tex0_);
        glActiveTexture(GL_TEXTURE1);
        glGetIntegerv(GL_TEXTURE_BINDING_2D, &tex1_);
        glGetIntegerv(GL_UNPACK_ALIGNMENT, &unpackAlign_);
        glGetIntegerv(GL_UNPACK_ROW_LENGTH, &unpackRow_);
        glGetIntegerv(GL_PACK_ALIGNMENT, &packAlign_);
        blend_ = glIsEnabled(GL_BLEND);
        depth_ = glIsEnabled(GL_DEPTH_TEST);
        scissor_ = glIsEnabled(GL_SCISSOR_TEST);
        cull_ = glIsEnabled(GL_CULL_FACE);
        stencil_ = glIsEnabled(GL_STENCIL_TEST);
    }

    ~GlStateGuard() {
        setCap(GL_BLEND, blend_);
        setCap(GL_DEPTH_TEST, depth_);
        setCap(GL_SCISSOR_TEST, scissor_);
        setCap(GL_CULL_FACE, cull_);
        setCap(GL_STENCIL_TEST, stencil_);
        glPixelStorei(GL_UNPACK_ALIGNMENT, unpackAlign_);
        glPixelStorei(GL_UNPACK_ROW_LENGTH, unpackRow_);
        glPixelStorei(GL_PACK_ALIGNMENT, packAlign_);
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(tex1_));
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(tex0_));
        glActiveTexture(static_cast<GLenum>(activeTexture_));
        glBindBuffer(GL_ARRAY_BUFFER, static_cast<GLuint>(arrayBuffer_));
        glBindVertexArray(static_cast<GLuint>(vao_));
        glUseProgram(static_cast<GLuint>(program_));
        glViewport(viewport_[0], viewport_[1], viewport_[2], viewport_[3]);
        glBindFramebuffer(GL_READ_FRAMEBUFFER, static_cast<GLuint>(readFbo_));
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, static_cast<GLuint>(drawFbo_));
    }

    GlStateGuard(const GlStateGuard&) = delete;
    GlStateGuard& operator=(const GlStateGuard&) = delete;

    // The pass must not be affected by whatever the host left enabled.
    static void disableFixedFunctionState() {
        glDisable(GL_BLEND);
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_SCISSOR_TEST);   // also affects glBlitFramebuffer
        glDisable(GL_CULL_FACE);
        glDisable(GL_STENCIL_TEST);
    }

private:
    static void setCap(GLenum cap, GLboolean on) {
        if (on) glEnable(cap); else glDisable(cap);
    }

    GLint drawFbo_ = 0, readFbo_ = 0, program_ = 0, vao_ = 0, arrayBuffer_ = 0, activeTexture_ = 0;
    GLint tex0_ = 0, tex1_ = 0, unpackAlign_ = 4, unpackRow_ = 0, packAlign_ = 4;
    GLint viewport_[4] = {0, 0, 0, 0};
    GLboolean blend_ = GL_FALSE, depth_ = GL_FALSE, scissor_ = GL_FALSE, cull_ = GL_FALSE,
              stencil_ = GL_FALSE;
};

}  // namespace

// ---------------------------------------------------------------------------------------
// BlurRenderer::Impl
// ---------------------------------------------------------------------------------------

struct BlurRenderer::Impl {
    int w = 0;
    int h = 0;

    GLuint program = 0;
    GLuint vao = 0;
    GLuint vbo = 0;
    GLuint frameTex = 0;    // RGBA8, LINEAR
    GLuint vectorTex = 0;   // RGBA16F, NEAREST (LINEAR would invent in-between motions)
    GLuint resultTex = 0;   // RGBA8, LINEAR (shown by ImGui::Image)
    GLuint fbo = 0;

    GLint locFrame = -1, locVectors = -1, locBlur = -1, locSamples = -1;

    // Lazily created small target for readPixelsScaled().
    GLuint smallTex = 0;
    GLuint smallFbo = 0;
    int smallW = 0;
    int smallH = 0;

    bool frameUploaded = false;
    bool vectorsUploaded = false;

    void destroySmall() {
        if (smallFbo) glDeleteFramebuffers(1, &smallFbo);
        if (smallTex) glDeleteTextures(1, &smallTex);
        smallFbo = 0;
        smallTex = 0;
        smallW = smallH = 0;
    }

    void destroyAll() {
        destroySmall();
        if (fbo) glDeleteFramebuffers(1, &fbo);
        if (resultTex) glDeleteTextures(1, &resultTex);
        if (vectorTex) glDeleteTextures(1, &vectorTex);
        if (frameTex) glDeleteTextures(1, &frameTex);
        if (vbo) glDeleteBuffers(1, &vbo);
        if (vao) glDeleteVertexArrays(1, &vao);
        if (program) glDeleteProgram(program);
        fbo = resultTex = vectorTex = frameTex = vbo = vao = program = 0;
        frameUploaded = vectorsUploaded = false;
    }
};

// ---------------------------------------------------------------------------------------
// BlurRenderer
// ---------------------------------------------------------------------------------------

BlurRenderer::BlurRenderer() = default;

BlurRenderer::~BlurRenderer() {
    release();
}

void BlurRenderer::release() {
    if (impl_) {
        impl_->destroyAll();
        impl_.reset();
    }
}

bool BlurRenderer::isInitialized() const { return impl_ != nullptr; }
int BlurRenderer::width() const { return impl_ ? impl_->w : 0; }
int BlurRenderer::height() const { return impl_ ? impl_->h : 0; }
unsigned int BlurRenderer::resultTexture() const { return impl_ ? impl_->resultTex : 0; }

bool BlurRenderer::init(int width, int height, std::string* err) {
    release();

    if (width <= 0 || height <= 0) {
        setError(err, "Renderer size must be positive");
        return false;
    }
    // The GL entry points are plain pointers filled by glewInit(); null means "not loaded".
    if (!glGenFramebuffers || !glCreateProgram || !glBlitFramebuffer || !glGenVertexArrays) {
        setError(err, "OpenGL functions are not loaded (call glewInit() after making the context current)");
        return false;
    }
    if (glGetString(GL_VERSION) == nullptr) {
        setError(err, "No current OpenGL context on this thread");
        return false;
    }
    drainGlErrors();

    GLint major = 0, minor = 0;
    glGetIntegerv(GL_MAJOR_VERSION, &major);
    glGetIntegerv(GL_MINOR_VERSION, &minor);
    if (glGetError() != GL_NO_ERROR || major < 3 || (major == 3 && minor < 3)) {
        char buf[200];
        std::snprintf(buf, sizeof buf,
                      "OpenGL 3.3 or newer is required (this context reports %d.%d: %s)", major, minor,
                      reinterpret_cast<const char*>(glGetString(GL_VERSION)));
        setError(err, buf);
        return false;
    }

    GLint maxTex = 0;
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &maxTex);
    if (maxTex > 0 && (width > maxTex || height > maxTex)) {
        char buf[160];
        std::snprintf(buf, sizeof buf,
                      "Video frame %dx%d exceeds the maximum texture size of this GPU (%d)", width,
                      height, static_cast<int>(maxTex));
        setError(err, buf);
        return false;
    }

    auto impl = std::make_unique<Impl>();
    impl->w = width;
    impl->h = height;

    {
        GlStateGuard guard;

        impl->program = linkProgram(kVertexShader, kFragmentShader, err);
        if (!impl->program) {
            return false;   // impl is destroyed by unique_ptr, nothing else was created yet
        }
        impl->locFrame = glGetUniformLocation(impl->program, "uCurrentFrame");
        impl->locVectors = glGetUniformLocation(impl->program, "uMotionVectors");
        impl->locBlur = glGetUniformLocation(impl->program, "uBlurAmount");
        impl->locSamples = glGetUniformLocation(impl->program, "uSamples");

        // Full-screen quad: attribute 0 = aPosition, attribute 1 = aTexCoord.
        // (Same data as the Android Quad. v = 0 is the first (top) row of the top-down frame.)
        const float quad[] = {
            -1.f, -1.f, 0.f, 0.f,
             1.f, -1.f, 1.f, 0.f,
            -1.f,  1.f, 0.f, 1.f,
             1.f,  1.f, 1.f, 1.f,
        };
        glGenVertexArrays(1, &impl->vao);
        glBindVertexArray(impl->vao);
        glGenBuffers(1, &impl->vbo);
        glBindBuffer(GL_ARRAY_BUFFER, impl->vbo);
        glBufferData(GL_ARRAY_BUFFER, sizeof quad, quad, GL_STATIC_DRAW);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 16, reinterpret_cast<const void*>(0));
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 16, reinterpret_cast<const void*>(8));
        glBindVertexArray(0);

        impl->frameTex = createTexture(width, height, GL_RGBA8, GL_LINEAR);
        impl->vectorTex = createTexture(width, height, GL_RGBA16F, GL_NEAREST);
        impl->resultTex = createTexture(width, height, GL_RGBA8, GL_LINEAR);

        std::string fboErr;
        if (!checkGl("texture allocation", &fboErr)) {
            impl->destroyAll();
            setError(err, fboErr + " (frame " + std::to_string(width) + "x" + std::to_string(height) +
                              "; the GPU may be out of memory)");
            return false;
        }

        impl->fbo = createFbo(impl->resultTex, width, height, err);
        if (!impl->fbo) {
            impl->destroyAll();
            return false;
        }

        std::string glErr;
        if (!checkGl("renderer initialisation", &glErr)) {
            impl->destroyAll();
            setError(err, glErr);
            return false;
        }
    }

    impl_ = std::move(impl);
    return true;
}

bool BlurRenderer::uploadFrame(const uint8_t* rgba, std::string* err) {
    if (!impl_) {
        setError(err, "Renderer is not initialised");
        return false;
    }
    if (!rgba) {
        setError(err, "uploadFrame: null frame pointer");
        return false;
    }
    drainGlErrors();
    {
        GlStateGuard guard;
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, impl_->frameTex);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, impl_->w, impl_->h, GL_RGBA, GL_UNSIGNED_BYTE, rgba);
    }
    if (!checkGl("frame upload", err)) return false;
    impl_->frameUploaded = true;
    return true;
}

bool BlurRenderer::uploadVectors(const float* vectors, std::string* err) {
    if (!impl_) {
        setError(err, "Renderer is not initialised");
        return false;
    }
    if (!vectors) {
        setError(err, "uploadVectors: null vector pointer");
        return false;
    }
    drainGlErrors();
    {
        GlStateGuard guard;
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, impl_->vectorTex);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, impl_->w, impl_->h, GL_RGBA, GL_FLOAT, vectors);
    }
    if (!checkGl("vector upload", err)) return false;
    impl_->vectorsUploaded = true;
    return true;
}

bool BlurRenderer::render(float blurAmount, int samples, std::string* err) {
    if (!impl_) {
        setError(err, "Renderer is not initialised");
        return false;
    }
    if (!impl_->frameUploaded || !impl_->vectorsUploaded) {
        setError(err, "render: upload a frame and motion vectors first");
        return false;
    }
    if (!std::isfinite(blurAmount)) blurAmount = 0.0f;
    if (samples < 0) samples = 0;

    drainGlErrors();
    {
        GlStateGuard guard;
        GlStateGuard::disableFixedFunctionState();

        glBindFramebuffer(GL_FRAMEBUFFER, impl_->fbo);
        glViewport(0, 0, impl_->w, impl_->h);

        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, impl_->frameTex);
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, impl_->vectorTex);

        glUseProgram(impl_->program);
        glUniform1i(impl_->locFrame, 0);
        glUniform1i(impl_->locVectors, 1);
        glUniform1f(impl_->locBlur, blurAmount);
        glUniform1i(impl_->locSamples, samples);

        glBindVertexArray(impl_->vao);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    }
    return checkGl("render", err);
}

bool BlurRenderer::draw(const uint8_t* rgba, const float* vectors, float blurAmount, int samples,
                        std::string* err) {
    return uploadFrame(rgba, err) && uploadVectors(vectors, err) && render(blurAmount, samples, err);
}

bool BlurRenderer::readPixels(uint8_t* dstRgba, size_t capacityBytes, std::string* err) {
    if (!impl_) {
        setError(err, "Renderer is not initialised");
        return false;
    }
    if (!dstRgba) {
        setError(err, "readPixels: null destination");
        return false;
    }
    const size_t need = static_cast<size_t>(impl_->w) * static_cast<size_t>(impl_->h) * 4u;
    if (capacityBytes < need) {
        setError(err, "readPixels: destination buffer too small (need " + std::to_string(need) + " bytes)");
        return false;
    }
    drainGlErrors();
    {
        GlStateGuard guard;
        glBindFramebuffer(GL_READ_FRAMEBUFFER, impl_->fbo);
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
        glReadPixels(0, 0, impl_->w, impl_->h, GL_RGBA, GL_UNSIGNED_BYTE, dstRgba);
    }
    return checkGl("readPixels", err);
}

bool BlurRenderer::readPixelsScaled(int maxDim, std::vector<uint8_t>& outRgba, int& outW, int& outH,
                                    std::string* err) {
    if (!impl_) {
        setError(err, "Renderer is not initialised");
        return false;
    }
    if (maxDim <= 0) {
        setError(err, "readPixelsScaled: maxDim must be positive");
        return false;
    }
    // Same sizing rule as the Android PreviewReader: never up-scale, at least 2 px per side.
    const float scale = std::min(1.0f, static_cast<float>(maxDim) /
                                           static_cast<float>(std::max(impl_->w, impl_->h)));
    const int w = std::max(2, static_cast<int>(std::lround(static_cast<float>(impl_->w) * scale)));
    const int h = std::max(2, static_cast<int>(std::lround(static_cast<float>(impl_->h) * scale)));

    drainGlErrors();
    {
        GlStateGuard guard;
        GlStateGuard::disableFixedFunctionState();

        if (impl_->smallFbo == 0 || impl_->smallW != w || impl_->smallH != h) {
            impl_->destroySmall();
            impl_->smallTex = createTexture(w, h, GL_RGBA8, GL_LINEAR);
            impl_->smallFbo = createFbo(impl_->smallTex, w, h, err);
            if (!impl_->smallFbo) {
                impl_->destroySmall();
                return false;
            }
            impl_->smallW = w;
            impl_->smallH = h;
        }

        glBindFramebuffer(GL_READ_FRAMEBUFFER, impl_->fbo);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, impl_->smallFbo);
        glBlitFramebuffer(0, 0, impl_->w, impl_->h, 0, 0, w, h, GL_COLOR_BUFFER_BIT, GL_LINEAR);

        outRgba.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u);
        glBindFramebuffer(GL_READ_FRAMEBUFFER, impl_->smallFbo);
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
        glReadPixels(0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, outRgba.data());
    }
    if (!checkGl("preview blit/readback", err)) return false;
    outW = w;
    outH = h;
    return true;
}

}  // namespace ovb
