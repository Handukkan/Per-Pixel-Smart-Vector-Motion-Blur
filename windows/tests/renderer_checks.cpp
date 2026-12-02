// renderer_checks.cpp - see renderer_checks.h.
//
// The reference below is an independent CPU re-implementation of rsmb_vector_blur.frag
// (same formulas, float math, bilinear sampling with clamp-to-edge). The GPU output is
// compared against it, so these checks exercise the whole path: texture upload, RGBA16F
// vectors, vector sign / row order, shader maths, FBO render, and readback.

#include "renderer_checks.h"

#include <GL/glew.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "blur_renderer.h"

namespace ovb_test {
namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++failures;
}

std::string fmt(const char* f, double a = 0, double b = 0, double c = 0, double d = 0) {
    char buf[256];
    std::snprintf(buf, sizeof buf, f, a, b, c, d);
    return buf;
}

// ---------------------------------------------------------------------------------------
// Test content
// ---------------------------------------------------------------------------------------

struct Image {
    int w = 0, h = 0;
    std::vector<uint8_t> rgba;   // top-down, alpha 255
};

// Smooth but busy (periods of ~18 / ~21 px), asymmetric in x AND y: a flipped axis or a swapped
// channel changes the result, and an 8 px blur visibly changes the image.
Image makeSmoothImage(int w, int h) {
    Image im;
    im.w = w;
    im.h = h;
    im.rgba.resize(static_cast<size_t>(w) * h * 4);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const double r = 128.0 + 100.0 * std::sin(x * 0.35 + y * 0.20);
            const double g = 128.0 + 100.0 * std::sin(y * 0.30 + 1.0);
            const double b = 255.0 * x / (w - 1);
            uint8_t* p = &im.rgba[(static_cast<size_t>(y) * w + x) * 4];
            p[0] = static_cast<uint8_t>(std::lround(std::min(255.0, std::max(0.0, r))));
            p[1] = static_cast<uint8_t>(std::lround(std::min(255.0, std::max(0.0, g))));
            p[2] = static_cast<uint8_t>(std::lround(std::min(255.0, std::max(0.0, b))));
            p[3] = 255;
        }
    }
    return im;
}

// Content with hard edges (checker + stripes) for a statistical comparison.
Image makeEdgyImage(int w, int h) {
    Image im;
    im.w = w;
    im.h = h;
    im.rgba.resize(static_cast<size_t>(w) * h * 4);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const bool a = ((x / 16) + (y / 16)) % 2 == 0;
            const bool s = (y / 5) % 3 == 0;
            uint8_t* p = &im.rgba[(static_cast<size_t>(y) * w + x) * 4];
            p[0] = a ? 240 : 20;
            p[1] = s ? 200 : 60;
            p[2] = static_cast<uint8_t>((x * 255) / (w - 1));
            p[3] = 255;
        }
    }
    return im;
}

// Vector values are multiples of 0.25 with |v| < 64, so they are exactly representable in
// the RGBA16F texture and the GPU and the reference see identical numbers.
float q(double v) { return static_cast<float>(std::round(v * 4.0) / 4.0); }

enum class VecKind { Smooth, ConstHorizontal, ConstVertical, Zero };

std::vector<float> makeVectors(int w, int h, VecKind kind) {
    std::vector<float> v(static_cast<size_t>(w) * h * 4, 0.0f);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float fx = 0, fy = 0, bx = 0, by = 0;
            switch (kind) {
                case VecKind::Smooth:
                    fx = q(6.0 + 4.0 * std::sin(x * 0.030));
                    fy = q(2.0 + 3.0 * std::cos(y * 0.040));
                    bx = q(-0.8 * fx);
                    by = q(-0.8 * fy + 1.0);
                    break;
                case VecKind::ConstHorizontal:
                    fx = 8.0f; bx = -8.0f;
                    break;
                case VecKind::ConstVertical:
                    fy = 6.0f; by = -6.0f;
                    break;
                case VecKind::Zero:
                    break;
            }
            float* p = &v[(static_cast<size_t>(y) * w + x) * 4];
            p[0] = fx; p[1] = fy; p[2] = bx; p[3] = by;
        }
    }
    return v;
}

// ---------------------------------------------------------------------------------------
// CPU reference of rsmb_vector_blur.frag
// ---------------------------------------------------------------------------------------

struct F4 { float r, g, b, a; };

F4 texel(const Image& im, int x, int y) {
    x = std::min(std::max(x, 0), im.w - 1);
    y = std::min(std::max(y, 0), im.h - 1);
    const uint8_t* p = &im.rgba[(static_cast<size_t>(y) * im.w + x) * 4];
    return {p[0] / 255.0f, p[1] / 255.0f, p[2] / 255.0f, p[3] / 255.0f};
}

// texture() with GL_LINEAR + GL_CLAMP_TO_EDGE.
F4 sampleLinear(const Image& im, float u, float v) {
    const float x = u * static_cast<float>(im.w) - 0.5f;
    const float y = v * static_cast<float>(im.h) - 0.5f;
    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const float fx = x - static_cast<float>(x0);
    const float fy = y - static_cast<float>(y0);
    const F4 a = texel(im, x0, y0), b = texel(im, x0 + 1, y0);
    const F4 c = texel(im, x0, y0 + 1), d = texel(im, x0 + 1, y0 + 1);
    auto lerp2 = [&](float A, float B, float C, float D) {
        return (A * (1 - fx) + B * fx) * (1 - fy) + (C * (1 - fx) + D * fx) * fy;
    };
    return {lerp2(a.r, b.r, c.r, d.r), lerp2(a.g, b.g, c.g, d.g), lerp2(a.b, b.b, c.b, d.b),
            lerp2(a.a, b.a, c.a, d.a)};
}

struct V4 { float x, y, z, w; };

V4 fetchVec(const std::vector<float>& vec, int w, int h, float u, float v) {
    const int px = std::min(std::max(static_cast<int>(u * static_cast<float>(w)), 0), w - 1);
    const int py = std::min(std::max(static_cast<int>(v * static_cast<float>(h)), 0), h - 1);
    const float* p = &vec[(static_cast<size_t>(py) * w + px) * 4];
    return {p[0], p[1], p[2], p[3]};
}

float fract(float x) { return x - std::floor(x); }
float smoothstep(float e0, float e1, float x) {
    float t = (x - e0) / (e1 - e0);
    t = std::min(std::max(t, 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

std::vector<uint8_t> referenceBlur(const Image& im, const std::vector<float>& vec, float blurAmount,
                                   int samples) {
    const int w = im.w, h = im.h;
    const float BACK_SIGN = 1.0f;
    const float SPEED_SELECTIVITY = 2.5f;
    std::vector<uint8_t> out(static_cast<size_t>(w) * h * 4);

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const float uvx = (static_cast<float>(x) + 0.5f) / static_cast<float>(w);
            const float uvy = (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
            const F4 center = sampleLinear(im, uvx, uvy);
            F4 result = center;

            const V4 vd = fetchVec(vec, w, h, uvx, uvy);   // flowScale == 1 (same size as frame)
            const float cfx = vd.x, cfy = vd.y, cbx = vd.z, cby = vd.w;
            const float vFwdX = cfx / w * blurAmount * 0.5f, vFwdY = cfy / h * blurAmount * 0.5f;
            const float vBackX = cbx / w * blurAmount * 0.5f, vBackY = cby / h * blurAmount * 0.5f;

            const float speedF = std::sqrt(cfx * cfx + cfy * cfy);
            const float speedB = std::sqrt(cbx * cbx + cby * cby);
            const float blurPx = std::max(speedF, speedB) * blurAmount * 0.5f;
            const float fade = smoothstep(0.25f, 1.0f, blurPx);

            if (!(fade <= 0.0f || samples <= 0)) {
                const float jitter = fract(52.9829189f * fract((static_cast<float>(x) + 0.5f) * 0.06711056f +
                                                               (static_cast<float>(y) + 0.5f) * 0.00583715f));
                F4 acc = center;
                float total = 1.0f;
                const float invSamples = 1.0f / static_cast<float>(samples);
                for (int i = 0; i < samples; ++i) {
                    const float t = (static_cast<float>(i) + jitter) * invSamples;

                    const float fx = uvx + vFwdX * t, fy = uvy + vFwdY * t;
                    if (fx >= 0.0f && fx <= 1.0f && fy >= 0.0f && fy <= 1.0f) {
                        const V4 s = fetchVec(vec, w, h, fx, fy);
                        const float sp = std::sqrt(s.x * s.x + s.y * s.y);
                        const float wt = std::exp(-SPEED_SELECTIVITY * std::fabs(sp - speedF) / (speedF + 1.0f));
                        const F4 c = sampleLinear(im, fx, fy);
                        acc = {acc.r + c.r * wt, acc.g + c.g * wt, acc.b + c.b * wt, acc.a + c.a * wt};
                        total += wt;
                    }
                    const float bxu = uvx + BACK_SIGN * vBackX * t, byu = uvy + BACK_SIGN * vBackY * t;
                    if (bxu >= 0.0f && bxu <= 1.0f && byu >= 0.0f && byu <= 1.0f) {
                        const V4 s = fetchVec(vec, w, h, bxu, byu);
                        const float sp = std::sqrt(s.z * s.z + s.w * s.w);
                        const float wt = std::exp(-SPEED_SELECTIVITY * std::fabs(sp - speedB) / (speedB + 1.0f));
                        const F4 c = sampleLinear(im, bxu, byu);
                        acc = {acc.r + c.r * wt, acc.g + c.g * wt, acc.b + c.b * wt, acc.a + c.a * wt};
                        total += wt;
                    }
                }
                const F4 bl = {acc.r / total, acc.g / total, acc.b / total, acc.a / total};
                result = {center.r + (bl.r - center.r) * fade, center.g + (bl.g - center.g) * fade,
                          center.b + (bl.b - center.b) * fade, center.a + (bl.a - center.a) * fade};
            }
            uint8_t* o = &out[(static_cast<size_t>(y) * w + x) * 4];
            auto to8 = [](float f) {
                return static_cast<uint8_t>(std::lround(std::min(std::max(f, 0.0f), 1.0f) * 255.0f));
            };
            o[0] = to8(result.r); o[1] = to8(result.g); o[2] = to8(result.b); o[3] = to8(result.a);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------------------
// Comparison helpers
// ---------------------------------------------------------------------------------------

struct DiffStats {
    double mean = 0;
    int p999 = 0;
    int max = 0;
};

DiffStats compare(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    DiffStats s;
    if (a.size() != b.size() || a.empty()) {
        s.mean = 1e9; s.p999 = s.max = 255;
        return s;
    }
    std::vector<int> d(a.size());
    double sum = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        d[i] = std::abs(static_cast<int>(a[i]) - static_cast<int>(b[i]));
        sum += d[i];
        s.max = std::max(s.max, d[i]);
    }
    s.mean = sum / static_cast<double>(a.size());
    const size_t k = static_cast<size_t>(static_cast<double>(d.size() - 1) * 0.999);
    std::nth_element(d.begin(), d.begin() + static_cast<std::ptrdiff_t>(k), d.end());
    s.p999 = d[k];
    return s;
}

bool identical(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) { return a == b; }

// Fresh output buffer + readPixels.
bool readBack(ovb::BlurRenderer& r, std::vector<uint8_t>& out, std::string* err) {
    out.assign(static_cast<size_t>(r.width()) * r.height() * 4, 0xCD);
    return r.readPixels(out.data(), out.size(), err);
}

void compareWithReference(const std::string& name, ovb::BlurRenderer& r, const Image& im,
                          const std::vector<float>& vec, float blur, int samples) {
    std::string err;
    if (!r.render(blur, samples, &err)) {
        check(false, name + ": render failed: " + err);
        return;
    }
    std::vector<uint8_t> gpu;
    if (!readBack(r, gpu, &err)) {
        check(false, name + ": readPixels failed: " + err);
        return;
    }
    const std::vector<uint8_t> ref = referenceBlur(im, vec, blur, samples);
    const DiffStats s = compare(gpu, ref);
    // How much the blur changes the frame. An un-blurred output differs from the reference by exactly
    // this much, so it must be clearly larger than the 0.8 tolerance or the comparison would prove nothing.
    const DiffStats effect = compare(ref, im.rgba);
    check(s.mean <= 0.8 && s.p999 <= 8 && effect.mean >= 1.5,
          name + fmt(": GPU vs CPU mean |diff| %.3f (99.9%% <= %.0f, max %.0f); blur effect %.1f levels",
                     s.mean, s.p999, s.max, effect.mean));
}

}  // namespace

// ---------------------------------------------------------------------------------------

int runRendererChecks() {
    failures = 0;
    constexpr int W = 320, H = 180;
    std::string err;

    const char* ver = reinterpret_cast<const char*>(glGetString(GL_VERSION));
    const char* ren = reinterpret_cast<const char*>(glGetString(GL_RENDERER));
    const char* glsl = reinterpret_cast<const char*>(glGetString(GL_SHADING_LANGUAGE_VERSION));
    std::printf("OpenGL %s | %s | GLSL %s\n", ver ? ver : "?", ren ? ren : "?", glsl ? glsl : "?");
    while (glGetError() != GL_NO_ERROR) {
    }

    // --- init / error handling -------------------------------------------------------------
    std::printf("init and error handling\n");
    {
        ovb::BlurRenderer r;
        std::string e;
        bool ok = r.init(0, 100, &e);
        check(!ok && !e.empty(), "init(0, 100) is rejected (\"" + e + "\")");

        GLint maxTex = 0;
        glGetIntegerv(GL_MAX_TEXTURE_SIZE, &maxTex);
        e.clear();
        ok = r.init(maxTex + 1, 16, &e);
        check(!ok && !e.empty(), "width above GL_MAX_TEXTURE_SIZE is rejected (\"" + e + "\")");

        e.clear();
        ok = r.render(0.5f, 16, &e);
        check(!ok && !e.empty(), "render before init is rejected (\"" + e + "\")");

        ok = r.init(W, H, &e);
        check(ok, ok ? fmt("init(%.0f, %.0f) succeeds", W, H) : "init failed: " + e);
        if (!ok) return failures + 1;   // nothing else can run

        e.clear();
        ok = r.render(0.5f, 16, &e);
        check(!ok && !e.empty(), "render before upload is rejected (\"" + e + "\")");

        std::vector<uint8_t> small(10);
        e.clear();
        ok = r.readPixels(small.data(), small.size(), &e);
        check(!ok && !e.empty(), "readPixels with a too-small buffer is rejected (\"" + e + "\")");
        check(r.resultTexture() != 0, "resultTexture() is non-zero");
    }

    // --- everything below uses one renderer ---------------------------------------------------
    ovb::BlurRenderer r;
    if (!r.init(W, H, &err)) {
        check(false, "init failed: " + err);
        return failures;
    }
    const Image smooth = makeSmoothImage(W, H);
    const Image edgy = makeEdgyImage(W, H);
    const std::vector<float> vSmooth = makeVectors(W, H, VecKind::Smooth);
    const std::vector<float> vHoriz = makeVectors(W, H, VecKind::ConstHorizontal);
    const std::vector<float> vVert = makeVectors(W, H, VecKind::ConstVertical);
    const std::vector<float> vZero = makeVectors(W, H, VecKind::Zero);
    std::vector<uint8_t> out;

    // --- pass-through cases must be bit-exact -----------------------------------------------
    std::printf("pass-through (no blur must return the frame unchanged)\n");
    {
        bool ok = r.draw(smooth.rgba.data(), vZero.data(), 1.0f, 16, &err);
        check(ok, ok ? "draw with zero vectors" : "draw failed: " + err);
        ok = ok && readBack(r, out, &err);
        check(ok && identical(out, smooth.rgba), "zero vectors, blur 1.0: output == input exactly");

        r.uploadVectors(vSmooth.data(), &err);
        ok = r.render(0.0f, 16, &err) && readBack(r, out, &err);
        check(ok && identical(out, smooth.rgba), "blur amount 0 with real vectors: output == input exactly");

        ok = r.render(1.0f, 0, &err) && readBack(r, out, &err);
        check(ok && identical(out, smooth.rgba), "samples 0 with real vectors: output == input exactly");
    }

    // --- row order ------------------------------------------------------------------------------
    std::printf("row order (top-down end to end)\n");
    {
        Image halves;
        halves.w = W;
        halves.h = H;
        halves.rgba.resize(static_cast<size_t>(W) * H * 4);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                uint8_t* p = &halves.rgba[(static_cast<size_t>(y) * W + x) * 4];
                const bool top = y < H / 2;
                p[0] = top ? 255 : 0; p[1] = 0; p[2] = top ? 0 : 255; p[3] = 255;
            }
        bool ok = r.draw(halves.rgba.data(), vZero.data(), 0.5f, 16, &err) && readBack(r, out, &err);
        check(ok && identical(out, halves.rgba), "red top half / blue bottom half survive upload -> render -> readPixels");
        check(ok && out[0] == 255 && out[2] == 0 && out[(static_cast<size_t>(H - 1) * W) * 4] == 0 &&
                  out[(static_cast<size_t>(H - 1) * W) * 4 + 2] == 255,
              "readPixels row 0 is the TOP row (red), last row is the bottom (blue)");

        std::vector<uint8_t> small;
        int sw = 0, sh = 0;
        ok = r.readPixelsScaled(100, small, sw, sh, &err);
        check(ok && sw == 100 && sh == 56 && small.size() == static_cast<size_t>(sw) * sh * 4,
              fmt("readPixelsScaled(100) gives %.0fx%.0f (expect 100x56)", sw, sh));
        check(ok && small[0] == 255 && small[2] == 0 &&
                  small[(static_cast<size_t>(sh - 1) * sw) * 4] == 0 &&
                  small[(static_cast<size_t>(sh - 1) * sw) * 4 + 2] == 255,
              "scaled readback keeps the same row order (top red, bottom blue)");
        ok = r.readPixelsScaled(4000, small, sw, sh, &err);
        check(ok && sw == W && sh == H, fmt("readPixelsScaled(4000) never up-scales: %.0fx%.0f", sw, sh));
        err.clear();
        ok = r.readPixelsScaled(0, small, sw, sh, &err);
        check(!ok && !err.empty(), "readPixelsScaled(0) is rejected (\"" + err + "\")");
    }

    // --- GPU vs CPU reference ----------------------------------------------------------------------
    std::printf("shader output vs CPU reference\n");
    {
        std::string e;
        bool ok = r.draw(smooth.rgba.data(), vSmooth.data(), 0.5f, 16, &e);
        check(ok, ok ? "draw (smooth content, varying vectors)" : "draw failed: " + e);
        if (ok) {
            compareWithReference("Android defaults (blur 0.5, 16 samples)", r, smooth, vSmooth, 0.5f, 16);
            compareWithReference("max settings (blur 1.5, 32 samples)", r, smooth, vSmooth, 1.5f, 32);
            compareWithReference("min samples (blur 1.0, 8 samples)", r, smooth, vSmooth, 1.0f, 8);
        }

        ok = r.draw(smooth.rgba.data(), vHoriz.data(), 1.0f, 16, &e);
        if (ok) compareWithReference("horizontal motion only (+8,0 / -8,0)", r, smooth, vHoriz, 1.0f, 16);
        else check(false, "draw failed: " + e);

        ok = r.draw(smooth.rgba.data(), vVert.data(), 1.0f, 16, &e);
        if (ok) compareWithReference("vertical motion only (0,+6 / 0,-6): Y sign and row order", r, smooth, vVert, 1.0f, 16);
        else check(false, "draw failed: " + e);

        ok = r.draw(edgy.rgba.data(), vSmooth.data(), 1.0f, 16, &e);
        if (ok) compareWithReference("hard-edged content", r, edgy, vSmooth, 1.0f, 16);
        else check(false, "draw failed: " + e);
    }

    // --- caching semantics: slider change = render() only -----------------------------------------------
    std::printf("slider change without re-upload\n");
    {
        std::string e;
        bool ok = r.draw(smooth.rgba.data(), vSmooth.data(), 0.5f, 16, &e);
        std::vector<uint8_t> a, b;
        ok = ok && readBack(r, a, &e);
        ok = ok && r.render(1.5f, 16, &e) && readBack(r, b, &e);
        check(ok && !identical(a, b), "changing only the blur amount changes the output (no re-upload)");
        ok = ok && r.render(0.5f, 16, &e) && readBack(r, b, &e);
        check(ok && identical(a, b), "going back to 0.5 reproduces the first output exactly (deterministic)");
    }

    // --- caller's OpenGL state is preserved --------------------------------------------------------------
    std::printf("OpenGL state preservation (shares a context with Dear ImGui)\n");
    {
        std::string e;
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glViewport(1, 2, 3, 4);
        glUseProgram(0);
        glBindVertexArray(0);
        glActiveTexture(GL_TEXTURE3);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
        glEnable(GL_SCISSOR_TEST);
        glScissor(0, 0, 1, 1);          // render() must not be clipped by this
        glEnable(GL_BLEND);

        const bool ok = r.draw(smooth.rgba.data(), vSmooth.data(), 1.0f, 16, &e) && readBack(r, out, &e);

        GLint fbo = -1, vp[4] = {0, 0, 0, 0}, prog = -1, vao = -1, active = -1, unpack = -1;
        glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &fbo);
        glGetIntegerv(GL_VIEWPORT, vp);
        glGetIntegerv(GL_CURRENT_PROGRAM, &prog);
        glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &vao);
        glGetIntegerv(GL_ACTIVE_TEXTURE, &active);
        glGetIntegerv(GL_UNPACK_ALIGNMENT, &unpack);
        const bool scissorOn = glIsEnabled(GL_SCISSOR_TEST) == GL_TRUE;
        const bool blendOn = glIsEnabled(GL_BLEND) == GL_TRUE;
        glDisable(GL_SCISSOR_TEST);
        glDisable(GL_BLEND);
        glActiveTexture(GL_TEXTURE0);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
        glViewport(0, 0, 1, 1);

        check(ok, ok ? "draw + readPixels with a hostile GL state" : "draw failed: " + e);
        check(fbo == 0 && prog == 0 && vao == 0, "framebuffer, program and VAO bindings are restored");
        check(vp[0] == 1 && vp[1] == 2 && vp[2] == 3 && vp[3] == 4, "viewport is restored");
        check(active == static_cast<GLint>(GL_TEXTURE3) && unpack == 4, "active texture unit and unpack alignment are restored");
        check(scissorOn && blendOn, "scissor test and blend enable bits are restored");

        const std::vector<uint8_t> ref = referenceBlur(smooth, vSmooth, 1.0f, 16);
        const DiffStats s = compare(out, ref);
        check(s.mean <= 0.8 && s.p999 <= 8, "result was not clipped by the caller's scissor / blend state" +
                                                fmt(" (mean |diff| %.3f)", s.mean));
    }

    // --- re-init with another size ------------------------------------------------------------------------------
    std::printf("re-initialisation\n");
    {
        std::string e;
        bool ok = r.init(64, 48, &e);
        check(ok && r.width() == 64 && r.height() == 48, ok ? "init(64, 48) after use" : "re-init failed: " + e);
        if (ok) {
            const Image small = makeSmoothImage(64, 48);
            const std::vector<float> vz = makeVectors(64, 48, VecKind::Zero);
            ok = r.draw(small.rgba.data(), vz.data(), 1.0f, 16, &e) && readBack(r, out, &e);
            check(ok && identical(out, small.rgba), "renders correctly after re-init");
        }
    }

    // --- no GL error left behind ---------------------------------------------------------------------------------
    {
        const GLenum e = glGetError();
        check(e == GL_NO_ERROR, fmt("no pending OpenGL error (glGetError returned %.0f)", static_cast<double>(e)));
    }

    std::printf("%s (%d failed check%s)\n", failures == 0 ? "RENDERER CHECKS PASSED" : "RENDERER CHECKS FAILED",
                failures, failures == 1 ? "" : "s");
    return failures;
}

}  // namespace ovb_test
