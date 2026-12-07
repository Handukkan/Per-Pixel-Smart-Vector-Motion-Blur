// flow_test.cpp - standalone check of core/flow_engine (no GUI, no OpenGL, no GPU needed).
//
// Usage:
//   flow_test
//       Self-test on synthetic frames. Exit code 0 = all checks passed.
//   flow_test A.png B.png [--out DIR] [--plain]
//       Flow for two consecutive frames. Treated like the FIRST frame of a clip:
//       prev = curr = A, next = B, so the forward vectors show the motion A -> B
//       and the backward vectors are zero.
//   flow_test PREV.png CURR.png NEXT.png [--out DIR] [--plain]
//       Flow for the middle frame of three consecutive frames.
//
//   --out DIR  also writes flow_fwd.png and flow_back.png (hue = direction, brightness = length).
//   --plain    turn Overlay tracking and Fine detail OFF (default: ON, like the Android app).
//
// Exit codes: 0 ok, 1 engine failure or failed self-test check, 2 usage / file error.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "flow_engine.h"

namespace {

using Clock = std::chrono::steady_clock;

double msSince(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

struct Gray {
    int w = 0;
    int h = 0;
    std::vector<uint8_t> px;
};

// Same luma formula as the Android pipeline: Rec.601, integer math.
Gray grayFromBgr(const cv::Mat& bgr) {
    Gray g;
    g.w = bgr.cols;
    g.h = bgr.rows;
    g.px.resize(static_cast<size_t>(g.w) * g.h);
    for (int y = 0; y < g.h; ++y) {
        const cv::Vec3b* row = bgr.ptr<cv::Vec3b>(y);
        for (int x = 0; x < g.w; ++x) {
            const int b = row[x][0];
            const int gr = row[x][1];
            const int r = row[x][2];
            g.px[static_cast<size_t>(y) * g.w + x] = static_cast<uint8_t>((77 * r + 150 * gr + 29 * b) >> 8);
        }
    }
    return g;
}

Gray grayFromMat8(const cv::Mat& m) {
    cv::Mat c = m.isContinuous() ? m : m.clone();
    Gray g;
    g.w = c.cols;
    g.h = c.rows;
    g.px.assign(c.data, c.data + static_cast<size_t>(g.w) * g.h);
    return g;
}

bool run(const Gray& prev, const Gray& curr, const Gray& next, float sensitivity,
         std::vector<float>& out, double* ms, std::string* err) {
    out.assign(static_cast<size_t>(curr.w) * curr.h * 4, 0.0f);
    const auto t0 = Clock::now();
    const bool ok = ovb::flowComputeBidirectional(prev.px.data(), curr.px.data(), next.px.data(),
                                                  curr.w, curr.h, sensitivity,
                                                  out.data(), out.size(), err);
    if (ms) *ms = msSince(t0);
    return ok;
}

float medianOf(std::vector<float>& v) {
    const size_t mid = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid), v.end());
    return v[mid];
}

// Median of channel pair (c, c+1) over the frame interior (ignores a border of `margin` px).
void interiorMedian(const std::vector<float>& vec, int w, int h, int margin, int c, float& mx, float& my) {
    std::vector<float> xs, ys;
    xs.reserve(static_cast<size_t>(w) * h);
    ys.reserve(static_cast<size_t>(w) * h);
    for (int y = margin; y < h - margin; ++y) {
        for (int x = margin; x < w - margin; ++x) {
            const size_t i = (static_cast<size_t>(y) * w + x) * 4;
            xs.push_back(vec[i + c]);
            ys.push_back(vec[i + c + 1]);
        }
    }
    mx = medianOf(xs);
    my = medianOf(ys);
}

float maxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e30f;
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

bool allFinite(const std::vector<float>& v) {
    for (float f : v)
        if (!std::isfinite(f)) return false;
    return true;
}

// ---------------------------------------------------------------------------
// Self-test
// ---------------------------------------------------------------------------

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++failures;
}

// Textured canvas from a deterministic xorshift generator (independent of the OpenCV version).
cv::Mat makeCanvas(int w, int h) {
    cv::Mat m(h, w, CV_8UC1);
    uint32_t s = 12345u;
    for (int y = 0; y < h; ++y) {
        uint8_t* row = m.ptr<uint8_t>(y);
        for (int x = 0; x < w; ++x) {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            row[x] = static_cast<uint8_t>(s & 0xFF);
        }
    }
    cv::GaussianBlur(m, m, cv::Size(0, 0), 2.0);
    cv::normalize(m, m, 0, 255, cv::NORM_MINMAX);
    return m;
}

int selfTest() {
    constexpr int W = 640, H = 360, PAD = 40;
    constexpr int DX = 6, DY = 3;     // content moves by (+DX,+DY) px per frame
    constexpr float TOL = 1.0f;       // px, on the median over the frame interior

    std::printf("flow_test self-test: %dx%d synthetic frames, motion (+%d,+%d) px/frame\n", W, H, DX, DY);

    const cv::Mat canvas = makeCanvas(W + 2 * PAD, H + 2 * PAD);
    // Content moves by (+ox,+oy) when the crop window moves by (-ox,-oy): exact integer shifts, no borders.
    auto frame = [&](int ox, int oy) { return grayFromMat8(canvas(cv::Rect(PAD - ox, PAD - oy, W, H)).clone()); };
    const Gray prev = frame(-DX, -DY);
    const Gray curr = frame(0, 0);
    const Gray next = frame(DX, DY);
    const Gray next2 = frame(2 * DX, 2 * DY);

    std::string err;

    // --- error handling -----------------------------------------------------
    // Note: each call is evaluated into a variable BEFORE check(), because the order in which
    // function arguments are evaluated is unspecified (the message below reads the error string).
    std::printf("error handling\n");
    {
        std::vector<float> out(static_cast<size_t>(W) * H * 4);
        std::string e;
        // The engine is not initialised yet in this process: must fail cleanly, not crash.
        const bool ok = ovb::flowComputeBidirectional(prev.px.data(), curr.px.data(), next.px.data(),
                                                      W, H, 0.75f, out.data(), out.size(), &e);
        check(!ok && !e.empty(), "compute before flowInit fails with a message (\"" + e + "\")");
    }
    {
        const bool ok = ovb::flowInit(&err);
        check(ok, ok ? std::string("flowInit succeeds") : "flowInit failed: " + err);
        if (!ok) return 1;
    }
    {
        std::vector<float> out(static_cast<size_t>(W) * H * 4);
        std::string e;

        bool ok = ovb::flowComputeBidirectional(nullptr, curr.px.data(), next.px.data(), W, H, 0.5f,
                                                out.data(), out.size(), &e);
        check(!ok && !e.empty(), "null input buffer is rejected (\"" + e + "\")");

        e.clear();
        ok = ovb::flowComputeBidirectional(prev.px.data(), curr.px.data(), next.px.data(), 0, H, 0.5f,
                                           out.data(), out.size(), &e);
        check(!ok && !e.empty(), "zero width is rejected (\"" + e + "\")");

        e.clear();
        ok = ovb::flowComputeBidirectional(prev.px.data(), curr.px.data(), next.px.data(), W, H, 0.5f,
                                           out.data(), out.size() - 1, &e);
        check(!ok && !e.empty(), "too-small output buffer is rejected (\"" + e + "\")");
    }

    // --- accuracy + cache, in both Android modes ------------------------------
    struct Mode { bool overlay; bool fine; const char* name; };
    const Mode modes[] = {
        {false, false, "plain (overlay off, fine off)"},
        {true,  true,  "Android defaults (overlay on, fine on)"},
    };

    for (const Mode& m : modes) {
        std::printf("mode: %s\n", m.name);
        {
            const bool ok = ovb::flowConfigure(m.overlay, m.fine, &err);
            check(ok, ok ? std::string("flowConfigure") : "flowConfigure failed: " + err);
            if (!ok) continue;
        }

        std::vector<float> v1, v2, v3, v3ref;
        double ms1 = 0, ms2 = 0, ms3 = 0, ms4 = 0;

        if (!run(prev, curr, next, 0.75f, v1, &ms1, &err)) {
            check(false, "compute (cold) - " + err);
            continue;
        }
        check(allFinite(v1), "all output values are finite");

        float fx, fy, bx, by;
        interiorMedian(v1, W, H, 40, 0, fx, fy);
        interiorMedian(v1, W, H, 40, 2, bx, by);
        char buf[200];
        std::snprintf(buf, sizeof buf, "forward median (%+.2f, %+.2f) ~ (+%d, +%d)", fx, fy, DX, DY);
        check(std::fabs(fx - DX) <= TOL && std::fabs(fy - DY) <= TOL, buf);
        std::snprintf(buf, sizeof buf, "backward median (%+.2f, %+.2f) ~ (-%d, -%d)", bx, by, DX, DY);
        check(std::fabs(bx + DX) <= TOL && std::fabs(by + DY) <= TOL, buf);

        // Same three frames again: all four raw flows come from the cache.
        if (!run(prev, curr, next, 0.75f, v2, &ms2, &err)) { check(false, "compute (same frames) - " + err); continue; }
        std::snprintf(buf, sizeof buf, "same frames again: identical result (max diff %.2e), %.0f ms -> %.0f ms",
                      maxAbsDiff(v1, v2), ms1, ms2);
        check(maxAbsDiff(v1, v2) <= 1e-3f, buf);

        // Slider-style change: only sensitivity differs, raw flows are reused.
        std::vector<float> vs;
        double msS = 0;
        if (!run(prev, curr, next, 0.25f, vs, &msS, &err)) { check(false, "compute (sensitivity change) - " + err); continue; }
        check(allFinite(vs), "different sensitivity gives finite output");

        // Window slid forward by one frame: 2 of 4 flows reused.
        if (!run(curr, next, next2, 0.75f, v3, &ms3, &err)) { check(false, "compute (window slid) - " + err); continue; }
        // Reference: drop the cache (a real configure change does that), then compute from scratch.
        ovb::flowConfigure(!m.overlay, m.fine, nullptr);
        ovb::flowConfigure(m.overlay, m.fine, nullptr);
        if (!run(curr, next, next2, 0.75f, v3ref, &ms4, &err)) { check(false, "compute (from scratch) - " + err); continue; }
        std::snprintf(buf, sizeof buf, "slid window == from-scratch result (max diff %.2e), %.0f ms vs %.0f ms",
                      maxAbsDiff(v3, v3ref), ms3, ms4);
        check(maxAbsDiff(v3, v3ref) <= 1e-3f, buf);
    }

    std::printf("%s (%d failed check%s)\n", failures == 0 ? "SELF-TEST PASSED" : "SELF-TEST FAILED",
                failures, failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}

// ---------------------------------------------------------------------------
// Image mode
// ---------------------------------------------------------------------------

cv::Mat flowToBgr(const std::vector<float>& vec, int w, int h, int c, float* maxMagOut) {
    float maxMag = 1.0f;
    for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
        const float fx = vec[i * 4 + c], fy = vec[i * 4 + c + 1];
        maxMag = std::max(maxMag, std::sqrt(fx * fx + fy * fy));
    }
    cv::Mat hsv(h, w, CV_8UC3);
    const float kPi = 3.14159265358979f;
    for (int y = 0; y < h; ++y) {
        cv::Vec3b* row = hsv.ptr<cv::Vec3b>(y);
        for (int x = 0; x < w; ++x) {
            const size_t i = (static_cast<size_t>(y) * w + x) * 4;
            const float fx = vec[i + c], fy = vec[i + c + 1];
            float deg = std::atan2(fy, fx) * 180.0f / kPi;
            if (deg < 0.0f) deg += 360.0f;
            const float mag = std::sqrt(fx * fx + fy * fy);
            row[x][0] = static_cast<uchar>(std::min(179.0f, deg / 2.0f));
            row[x][1] = 255;
            row[x][2] = static_cast<uchar>(std::min(255.0f, mag / maxMag * 255.0f));
        }
    }
    cv::Mat bgr;
    cv::cvtColor(hsv, bgr, cv::COLOR_HSV2BGR);
    if (maxMagOut) *maxMagOut = maxMag;
    return bgr;
}

void printStats(const char* name, const std::vector<float>& vec, int w, int h, int c) {
    double sum = 0.0;
    float mx = 0.0f;
    size_t moving = 0;
    const size_t n = static_cast<size_t>(w) * h;
    for (size_t i = 0; i < n; ++i) {
        const float fx = vec[i * 4 + c], fy = vec[i * 4 + c + 1];
        const float mag = std::sqrt(fx * fx + fy * fy);
        sum += mag;
        mx = std::max(mx, mag);
        if (mag > 0.5f) ++moving;
    }
    std::printf("  %-8s mean length %.3f px, max %.2f px, %.1f%% of pixels > 0.5 px\n",
                name, sum / static_cast<double>(n), mx, 100.0 * static_cast<double>(moving) / static_cast<double>(n));
}

bool loadGray(const std::string& path, Gray& g) {
    const cv::Mat bgr = cv::imread(path, cv::IMREAD_COLOR);
    if (bgr.empty()) {
        std::fprintf(stderr, "error: cannot read image '%s' (missing file or unsupported format)\n", path.c_str());
        return false;
    }
    g = grayFromBgr(bgr);
    return true;
}

int imageMode(const std::vector<std::string>& paths, const std::string& outDir, bool plain) {
    Gray a, b, c;
    if (!loadGray(paths[0], a) || !loadGray(paths[1], b)) return 2;
    Gray prev, curr, next;
    if (paths.size() == 2) {
        prev = a; curr = a; next = b;
    } else {
        if (!loadGray(paths[2], c)) return 2;
        prev = a; curr = b; next = c;
    }
    if (prev.w != curr.w || prev.h != curr.h || next.w != curr.w || next.h != curr.h) {
        std::fprintf(stderr, "error: the images must all have the same size\n");
        return 2;
    }

    std::string err;
    if (!ovb::flowInit(&err)) { std::fprintf(stderr, "flowInit failed: %s\n", err.c_str()); return 1; }
    if (!ovb::flowConfigure(!plain, !plain, &err)) { std::fprintf(stderr, "flowConfigure failed: %s\n", err.c_str()); return 1; }

    std::printf("frame %dx%d, overlay tracking %s, fine detail %s\n", curr.w, curr.h,
                plain ? "off" : "on", plain ? "off" : "on");

    std::vector<float> vec, vec2;
    double ms1 = 0, ms2 = 0;
    if (!run(prev, curr, next, 0.75f, vec, &ms1, &err)) { std::fprintf(stderr, "flow failed: %s\n", err.c_str()); return 1; }
    std::printf("sensitivity 0.75: %.0f ms (cold)\n", ms1);
    printStats("forward", vec, curr.w, curr.h, 0);
    printStats("backward", vec, curr.w, curr.h, 2);

    if (!run(prev, curr, next, 0.75f, vec2, &ms2, &err)) { std::fprintf(stderr, "flow failed: %s\n", err.c_str()); return 1; }
    std::printf("same frames again: %.0f ms (cache), max difference to first result %.2e\n", ms2, maxAbsDiff(vec, vec2));

    if (!outDir.empty()) {
        float maxMag = 0.0f;
        const std::string f = outDir + "/flow_fwd.png", bk = outDir + "/flow_back.png";
        const bool ok1 = cv::imwrite(f, flowToBgr(vec, curr.w, curr.h, 0, &maxMag));
        const bool ok2 = cv::imwrite(bk, flowToBgr(vec, curr.w, curr.h, 2, nullptr));
        if (!ok1 || !ok2) { std::fprintf(stderr, "error: could not write PNGs into '%s'\n", outDir.c_str()); return 2; }
        std::printf("wrote %s and %s (brightness 100%% = %.2f px)\n", f.c_str(), bk.c_str(), maxMag);
    }
    return 0;
}

void usage() {
    std::fprintf(stderr,
        "usage: flow_test                         self-test on synthetic frames\n"
        "       flow_test A.png B.png [--out DIR] [--plain]\n"
        "       flow_test PREV.png CURR.png NEXT.png [--out DIR] [--plain]\n");
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // unbuffered: nothing is lost if the program crashes
    std::vector<std::string> paths;
    std::string outDir;
    bool plain = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) outDir = argv[++i];
        else if (a == "--plain") plain = true;
        else if (a == "-h" || a == "--help") { usage(); return 0; }
        else if (a.rfind("--", 0) == 0) { usage(); return 2; }
        else paths.push_back(a);
    }
    if (paths.empty()) return selfTest();
    if (paths.size() != 2 && paths.size() != 3) { usage(); return 2; }
    return imageMode(paths, outDir, plain);
}
