#include <jni.h>

#include <algorithm>   // std::clamp (requires C++17), std::min, std::max
#include <cmath>       // std::isfinite, std::sqrt, std::exp, std::fabs
#include <cstdint>
#include <cstring>     // std::memcmp
#include <exception>
#include <mutex>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/core/utility.hpp>   // cv::parallel_for_
#include <opencv2/imgproc.hpp>        // resize, Sobel, boxFilter
#include <opencv2/video.hpp>          // cv::DISOpticalFlow

using cv::Mat;

static std::mutex flowMutex;
static cv::Ptr<cv::DISOpticalFlow> disFlow;   // guarded by flowMutex

// ---------------------------------------------------------------------------
// Tunables
// ---------------------------------------------------------------------------

// SPEED -----------------------------------------------------------------------

// DIS runs on frames scaled by this factor, and the flow is upscaled again
// (vectors multiplied accordingly), so everything after that is unchanged.
// 0.5 is roughly 4x less work for DIS. Large motions also become smaller in
// pixels, which DIS handles better. Set to 1.0 for full-resolution flow.
static constexpr float kFlowScale = 0.5f;

// DIS quality knobs. 0 = keep the PRESET_MEDIUM value (fastest).
// Raising them helps fast motion but slows the flow step a lot.
// With kFlowScale = 0.5 you can afford e.g. 24 / 8.
static constexpr int kDisGradientIters    = 0;
static constexpr int kDisVariationalIters = 0;

// Vectors shorter than this are left as they are by the smoothing step
// (they would come out ~unchanged anyway, and most of a static background
// falls under it, so this skips most of the work).
static constexpr float kSkipSmoothPx = 0.5f;

// QUALITY ---------------------------------------------------------------------

// Forward-backward check: allowed squared error = thresh^2 + kRelTol * (|f|^2 + |r|^2).
static constexpr float kRelTol = 0.01f;

// Vectors longer than this fraction of the larger frame side are treated as broken.
static constexpr float kMaxMagFrac = 0.25f;

// Smoothing: slow pixels use a small window, fast pixels a larger one.
static constexpr int   kRadius      = 2;
static constexpr int   kRadiusFast  = 4;
static constexpr float kFastSpeedPx = 16.0f;

// If only one direction passed the consistency check, borrow the negated
// vector of the other one.
static constexpr bool kUseCrossFill = true;

// Global-motion (camera) fallback for pixels that are still rejected.
static constexpr bool  kUseGlobalFallback = true;
static constexpr int   kRansacIters       = 96;
static constexpr int   kMinSamples        = 100;
static constexpr float kMinInlierFrac     = 0.30f;
static constexpr float kInlierTolPx       = 1.5f;
static constexpr float kInlierTolRel      = 0.05f;
static constexpr float kTextureThresh     = 16.0f;

// FAST-MOTION RESCUE ------------------------------------------------------------
// DIS cannot follow small objects that move far between frames: it returns the
// background's motion for them (usually ~0), the forward-backward check agrees
// with that wrong answer, and the object ends up with no blur. This pass finds
// pixels the current flow does not explain, looks for where they went by block
// matching at low resolution, and writes those vectors in. Costs almost nothing
// on frames without such objects. Set kUseRescue = false to switch it off.
static constexpr bool  kUseRescue        = true;
static constexpr float kRescueScale      = 0.25f;  // matching resolution (fraction of the frame)
static constexpr float kRescueBlurSigma  = 1.0f;   // keep ~1: unblurred, sub-pixel shifts ruin the match
static constexpr float kRescueResThresh  = 8.0f;   // mean |diff| (0..255) above which a pixel is "unexplained"
static constexpr int   kRescueTile       = 6;      // tile size at match resolution (objects much smaller than 4x this are missed)
static constexpr int   kRescueTileStep   = 3;
static constexpr float kRescueTileMinFrac= 0.30f;  // share of a tile that must be unexplained
static constexpr float kRescueRangeFrac  = 0.20f;  // search radius, fraction of the larger frame side
static constexpr int   kRescueMaxTiles   = 1000;   // cost cap; the most unexplained tiles are kept
static constexpr int   kRescueMaxCands   = 96;     // max distinct motions handled per frame
static constexpr float kRescueMaxRms     = 14.0f;  // accepted RMS error (gray levels) of a tile match
static constexpr float kRescueMinStd     = 10.0f;  // tiles flatter than this cannot be matched reliably
static constexpr float kRescueLabAbs     = 2.0f;   // per-pixel acceptance, x kRescueResThresh
static constexpr float kRescueLabGain    = 0.9f;   // new vector must explain the pixel this much better
static constexpr float kRescueMaxSuspect = 0.35f;  // more unexplained than this = scene cut / flash: skip

static void throwJava(JNIEnv* env, const char* cls, const char* msg) {
    if (jclass c = env->FindClass(cls)) env->ThrowNew(c, msg);
}

// ---------------------------------------------------------------------------
// Flow cache
// ---------------------------------------------------------------------------
//
// The raw DIS flows do not depend on sensitivity / blur / samples, only on the
// three frames. Two cases are reused:
//   1) Same three frames as the last call (a slider moved): all 4 flows reused.
//   2) The window slid forward by one frame (export, playback): 2 of the 4
//      flows were already computed by the previous call and are reused.
// Everything is stored at the (small) flow resolution to keep memory low.
struct FlowCache {
    bool valid = false;
    Mat prev, curr, next;                    // small gray frames of the last call
    Mat fwd, back, fwdCheck, backCheck;      // raw small flows of the last call
};
static FlowCache cache;   // guarded by flowMutex

static bool sameBytes(const Mat& a, const Mat& b) {
    if (a.empty() || b.empty()) return false;
    if (a.size() != b.size() || a.type() != b.type()) return false;
    if (!a.isContinuous() || !b.isContinuous()) return false;
    return std::memcmp(a.data, b.data, a.total() * a.elemSize()) == 0;
}

// Upscales a CV_32FC2 flow to w x h and scales the vectors to match.
static Mat upscaleFlow(const Mat& small, int w, int h) {
    if (small.cols == w && small.rows == h) return small;
    Mat full;
    cv::resize(small, full, cv::Size(w, h), 0, 0, cv::INTER_LINEAR);
    cv::multiply(full,
                 cv::Scalar(static_cast<double>(w) / small.cols,
                            static_cast<double>(h) / small.rows),
                 full);
    return full;
}

// ---------------------------------------------------------------------------
// Forward-backward consistency
// ---------------------------------------------------------------------------

// Bilinear lookup of a CV_32FC2 field. Returns false if (x, y) is outside it.
static inline bool sampleFlowBilinear(const Mat& m, float x, float y, float& rx, float& ry) {
    if (!(x >= 0.0f && y >= 0.0f &&
          x <= static_cast<float>(m.cols - 1) &&
          y <= static_cast<float>(m.rows - 1))) {
        return false;   // also catches NaN
    }

    const int x0 = static_cast<int>(x);
    const int y0 = static_cast<int>(y);
    const int x1 = std::min(x0 + 1, m.cols - 1);
    const int y1 = std::min(y0 + 1, m.rows - 1);
    const float ax = x - static_cast<float>(x0);
    const float ay = y - static_cast<float>(y0);

    const cv::Vec2f& a = m.at<cv::Vec2f>(y0, x0);
    const cv::Vec2f& b = m.at<cv::Vec2f>(y0, x1);
    const cv::Vec2f& c = m.at<cv::Vec2f>(y1, x0);
    const cv::Vec2f& d = m.at<cv::Vec2f>(y1, x1);

    const float w00 = (1.0f - ax) * (1.0f - ay);
    const float w10 = ax * (1.0f - ay);
    const float w01 = (1.0f - ax) * ay;
    const float w11 = ax * ay;

    rx = a[0] * w00 + b[0] * w10 + c[0] * w01 + d[0] * w11;
    ry = a[1] * w00 + b[1] * w10 + c[1] * w01 + d[1] * w11;
    return true;
}

// For each pixel p with flow f(p), look up the reverse flow r at p + f(p).
// If |f(p) + r| is too large the vector is unreliable.
//   out   : the flow, with unreliable vectors zeroed
//   valid : 255 where the vector passed, 0 where it was rejected
// Rows are processed in parallel.
static void consistencyFilter(const Mat& flow, const Mat& check, float thresh,
                              float maxMag2, Mat& out, Mat& valid) {
    CV_Assert(flow.type() == CV_32FC2 && check.type() == CV_32FC2);
    CV_Assert(flow.size() == check.size());

    out = Mat::zeros(flow.size(), CV_32FC2);
    valid = Mat::zeros(flow.size(), CV_8UC1);

    const int w = flow.cols;
    const int h = flow.rows;
    const float thresh2 = thresh * thresh;

    cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& rg) {
        for (int y = rg.start; y < rg.end; ++y) {
            const cv::Vec2f* f = flow.ptr<cv::Vec2f>(y);
            cv::Vec2f* o = out.ptr<cv::Vec2f>(y);
            uchar* v = valid.ptr<uchar>(y);

            for (int x = 0; x < w; ++x) {
                const float fx = f[x][0];
                const float fy = f[x][1];

                if (!std::isfinite(fx) || !std::isfinite(fy)) continue;

                const float f2 = fx * fx + fy * fy;
                if (f2 > maxMag2) continue;

                float rx, ry;
                if (!sampleFlowBilinear(check, static_cast<float>(x) + fx,
                                               static_cast<float>(y) + fy, rx, ry)) {
                    continue;   // points outside the frame
                }

                const float ex = fx + rx;
                const float ey = fy + ry;
                const float e2 = ex * ex + ey * ey;
                const float r2 = rx * rx + ry * ry;

                if (e2 <= thresh2 + kRelTol * (f2 + r2)) {
                    o[x] = cv::Vec2f(fx, fy);
                    v[x] = 255;
                }
            }
        }
    });
}

// Cross-fill between the two directions: under roughly linear motion the
// backward vector is the negative of the forward one. When one direction fails
// (e.g. a disoccluded pixel) and the other is fine, the good one is mirrored.
static void crossFill(Mat& fwd, Mat& fwdValid, Mat& back, Mat& backValid) {
    CV_Assert(fwd.size() == back.size());

    for (int y = 0; y < fwd.rows; ++y) {
        cv::Vec2f* f = fwd.ptr<cv::Vec2f>(y);
        cv::Vec2f* b = back.ptr<cv::Vec2f>(y);
        uchar* fv = fwdValid.ptr<uchar>(y);
        uchar* bv = backValid.ptr<uchar>(y);

        for (int x = 0; x < fwd.cols; ++x) {
            const bool fOk = fv[x] != 0;
            const bool bOk = bv[x] != 0;
            if (fOk == bOk) continue;

            if (!fOk) {
                f[x] = cv::Vec2f(-b[x][0], -b[x][1]);
                fv[x] = 255;
            } else {
                b[x] = cv::Vec2f(-f[x][0], -f[x][1]);
                bv[x] = 255;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Global (camera) motion fallback
// ---------------------------------------------------------------------------

// Affine motion model in normalised coordinates:
//   fx = a0*u + a1*v + a2
//   fy = b0*u + b1*v + b2
// where u = (x - cx) / s, v = (y - cy) / s, s = max(w, h) / 2.
struct GlobalMotion {
    bool ok = false;
    double a[3] = {0.0, 0.0, 0.0};
    double b[3] = {0.0, 0.0, 0.0};
};

struct Sample { float u, v, fx, fy; };

static inline double det3(const double A[3][3]) {
    return A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) -
           A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) +
           A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
}

// Solves A x = r with Cramer's rule. Returns false if A is (near) singular.
static bool solve3(const double A[3][3], const double r[3], double x[3]) {
    const double det = det3(A);
    if (!(std::fabs(det) > 1e-9)) return false;

    for (int c = 0; c < 3; ++c) {
        double M[3][3];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                M[i][j] = (j == c) ? r[i] : A[i][j];
        x[c] = det3(M) / det;
    }
    return true;
}

static inline bool isInlier(const double a[3], const double b[3], const Sample& s) {
    const double px = a[0] * s.u + a[1] * s.v + a[2];
    const double py = b[0] * s.u + b[1] * s.v + b[2];
    const double ex = static_cast<double>(s.fx) - px;
    const double ey = static_cast<double>(s.fy) - py;
    const double tol = kInlierTolPx + kInlierTolRel * std::sqrt(px * px + py * py);
    return ex * ex + ey * ey <= tol * tol;
}

// Mask of pixels with enough local texture for optical flow to be reliable.
static void buildTextureMask(const Mat& gray, Mat& mask) {
    Mat f32, gx, gy, mag, smooth;
    gray.convertTo(f32, CV_32F);
    cv::Sobel(f32, gx, CV_32F, 1, 0, 3);
    cv::Sobel(f32, gy, CV_32F, 0, 1, 3);
    cv::magnitude(gx, gy, mag);
    cv::boxFilter(mag, smooth, -1, cv::Size(9, 9));
    cv::compare(smooth, static_cast<double>(kTextureThresh), mask, cv::CMP_GE);   // CV_8U, 255 = textured
}

// Fits the dominant (camera) motion from reliable, textured vectors using RANSAC.
static GlobalMotion estimateGlobalMotion(const Mat& flow, const Mat& valid, const Mat& texOk) {
    GlobalMotion g;

    const int w = flow.cols;
    const int h = flow.rows;
    const float cx = 0.5f * static_cast<float>(w - 1);
    const float cy = 0.5f * static_cast<float>(h - 1);
    const float inv = 1.0f / (0.5f * static_cast<float>(std::max(w, h)));

    // Subsample to roughly 12k candidate points.
    const int stride = std::max(1, static_cast<int>(
        std::sqrt(static_cast<double>(w) * static_cast<double>(h) / 12000.0)));

    std::vector<Sample> pts;
    pts.reserve(16384);
    for (int y = stride / 2; y < h; y += stride) {
        const cv::Vec2f* f = flow.ptr<cv::Vec2f>(y);
        const uchar* vRow = valid.ptr<uchar>(y);
        const uchar* tRow = texOk.ptr<uchar>(y);
        for (int x = stride / 2; x < w; x += stride) {
            if (!vRow[x] || !tRow[x]) continue;
            Sample s;
            s.u  = (static_cast<float>(x) - cx) * inv;
            s.v  = (static_cast<float>(y) - cy) * inv;
            s.fx = f[x][0];
            s.fy = f[x][1];
            pts.push_back(s);
        }
    }

    const int n = static_cast<int>(pts.size());
    if (n < kMinSamples) return g;

    // Small deterministic xorshift RNG (same result every run).
    uint32_t rng = 0x9E3779B9u;
    auto next = [&rng]() {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        return rng;
    };

    double bestA[3] = {0.0, 0.0, 0.0};
    double bestB[3] = {0.0, 0.0, 0.0};
    int bestCount = 0;

    for (int it = 0; it < kRansacIters; ++it) {
        const int i0 = static_cast<int>(next() % static_cast<uint32_t>(n));
        const int i1 = static_cast<int>(next() % static_cast<uint32_t>(n));
        const int i2 = static_cast<int>(next() % static_cast<uint32_t>(n));
        if (i0 == i1 || i1 == i2 || i0 == i2) continue;

        const Sample& p0 = pts[i0];
        const Sample& p1 = pts[i1];
        const Sample& p2 = pts[i2];

        const double A[3][3] = {
            { p0.u, p0.v, 1.0 },
            { p1.u, p1.v, 1.0 },
            { p2.u, p2.v, 1.0 },
        };
        // Skip nearly collinear / tiny triangles: they give wild models.
        if (std::fabs(det3(A)) < 0.02) continue;

        const double rx[3] = { p0.fx, p1.fx, p2.fx };
        const double ry[3] = { p0.fy, p1.fy, p2.fy };

        double a[3], b[3];
        if (!solve3(A, rx, a) || !solve3(A, ry, b)) continue;

        int count = 0;
        for (const Sample& s : pts) {
            if (isInlier(a, b, s)) ++count;
        }

        if (count > bestCount) {
            bestCount = count;
            for (int k = 0; k < 3; ++k) { bestA[k] = a[k]; bestB[k] = b[k]; }
        }
    }

    if (static_cast<float>(bestCount) < kMinInlierFrac * static_cast<float>(n)) return g;

    // Least-squares refit on the inliers (two passes).
    double a[3] = { bestA[0], bestA[1], bestA[2] };
    double b[3] = { bestB[0], bestB[1], bestB[2] };

    for (int pass = 0; pass < 2; ++pass) {
        double ATA[3][3] = {};
        double ATx[3] = {};
        double ATy[3] = {};
        int count = 0;

        for (const Sample& s : pts) {
            if (!isInlier(a, b, s)) continue;
            const double row[3] = { s.u, s.v, 1.0 };
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) ATA[i][j] += row[i] * row[j];
                ATx[i] += row[i] * s.fx;
                ATy[i] += row[i] * s.fy;
            }
            ++count;
        }
        if (count < 3) break;

        double na[3], nb[3];
        if (!solve3(ATA, ATx, na) || !solve3(ATA, ATy, nb)) break;
        for (int k = 0; k < 3; ++k) { a[k] = na[k]; b[k] = nb[k]; }
    }

    g.ok = true;
    for (int k = 0; k < 3; ++k) { g.a[k] = a[k]; g.b[k] = b[k]; }
    return g;
}

// Gives every rejected pixel the camera's motion at that position and marks
// it valid, so the smoothing step treats it like any other vector.
static void fillRejectedWithGlobal(const GlobalMotion& g, Mat& flow, Mat& valid) {
    const int w = flow.cols;
    const int h = flow.rows;
    const float cx = 0.5f * static_cast<float>(w - 1);
    const float cy = 0.5f * static_cast<float>(h - 1);
    const float inv = 1.0f / (0.5f * static_cast<float>(std::max(w, h)));

    for (int y = 0; y < h; ++y) {
        cv::Vec2f* f = flow.ptr<cv::Vec2f>(y);
        uchar* vRow = valid.ptr<uchar>(y);
        const double vv = static_cast<double>((static_cast<float>(y) - cy) * inv);

        for (int x = 0; x < w; ++x) {
            if (vRow[x]) continue;
            const double u = static_cast<double>((static_cast<float>(x) - cx) * inv);
            f[x] = cv::Vec2f(static_cast<float>(g.a[0] * u + g.a[1] * vv + g.a[2]),
                             static_cast<float>(g.b[0] * u + g.b[1] * vv + g.b[2]));
            vRow[x] = 255;
        }
    }
}

// ---------------------------------------------------------------------------
// Edge-aware smoothing
// ---------------------------------------------------------------------------

// Smooths the *valid* vectors only (rows in parallel).
//  - Pixels still marked invalid stay (0, 0).
//  - Valid zero vectors (static pixels) take part in the average.
//  - Neighbours whose vector differs a lot from the centre's get a low weight,
//    so foreground and background vectors are not blended across edges.
//  - Fast pixels (> kFastSpeedPx) use a larger window.
//  - Near-zero vectors (< kSkipSmoothPx) are copied as they are.
static void smoothValidVectors(const Mat& in, const Mat& valid, Mat& out) {
    CV_Assert(in.type() == CV_32FC2 && valid.type() == CV_8UC1);
    CV_Assert(in.size() == valid.size());

    out = Mat::zeros(in.size(), CV_32FC2);

    // Spatial kernels, computed once.
    constexpr int kSlowSize = 2 * kRadius + 1;
    constexpr int kFastSize = 2 * kRadiusFast + 1;
    float tabSlow[kSlowSize * kSlowSize];
    float tabFast[kFastSize * kFastSize];

    for (int ky = -kRadius; ky <= kRadius; ++ky)
        for (int kx = -kRadius; kx <= kRadius; ++kx)
            tabSlow[(ky + kRadius) * kSlowSize + (kx + kRadius)] =
                std::exp(-static_cast<float>(kx * kx + ky * ky) / 3.0f);

    for (int ky = -kRadiusFast; ky <= kRadiusFast; ++ky)
        for (int kx = -kRadiusFast; kx <= kRadiusFast; ++kx)
            tabFast[(ky + kRadiusFast) * kFastSize + (kx + kRadiusFast)] =
                std::exp(-static_cast<float>(kx * kx + ky * ky) / 12.0f);

    const int rows = in.rows;
    const int cols = in.cols;

    cv::parallel_for_(cv::Range(0, rows), [&](const cv::Range& rg) {
        for (int y = rg.start; y < rg.end; ++y) {
            const cv::Vec2f* inRow = in.ptr<cv::Vec2f>(y);
            const uchar* validRow = valid.ptr<uchar>(y);
            cv::Vec2f* o = out.ptr<cv::Vec2f>(y);

            for (int x = 0; x < cols; ++x) {
                if (!validRow[x]) continue;

                const cv::Vec2f c = inRow[x];
                const float cLen = std::sqrt(c[0] * c[0] + c[1] * c[1]);

                if (cLen < kSkipSmoothPx) {   // static pixel: nothing to smooth
                    o[x] = c;
                    continue;
                }

                const bool fast = cLen > kFastSpeedPx;
                const int rad = fast ? kRadiusFast : kRadius;
                const int tabSize = 2 * rad + 1;
                const float* tab = fast ? tabFast : tabSlow;

                const float s = 0.15f * cLen + 1.0f;
                const float invS2 = 1.0f / (s * s);

                float sumX = 0.0f;
                float sumY = 0.0f;
                float weightSum = 0.0f;

                for (int ky = -rad; ky <= rad; ++ky) {
                    const int yy = y + ky;
                    if (yy < 0 || yy >= rows) continue;

                    const cv::Vec2f* row = in.ptr<cv::Vec2f>(yy);
                    const uchar* vRow = valid.ptr<uchar>(yy);

                    for (int kx = -rad; kx <= rad; ++kx) {
                        const int xx = x + kx;
                        if (xx < 0 || xx >= cols) continue;
                        if (!vRow[xx]) continue;

                        const cv::Vec2f v = row[xx];
                        const float dx = v[0] - c[0];
                        const float dy = v[1] - c[1];

                        const float range = 1.0f / (1.0f + (dx * dx + dy * dy) * invS2);
                        const float weight = tab[(ky + rad) * tabSize + (kx + rad)] * range;

                        sumX += v[0] * weight;
                        sumY += v[1] * weight;
                        weightSum += weight;
                    }
                }

                // The centre pixel is valid and has weight 1, so weightSum > 0.
                o[x] = cv::Vec2f(sumX / weightSum, sumY / weightSum);
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Fast-motion rescue
// ---------------------------------------------------------------------------

struct RescueTile  { int x, y; float energy; };
struct RescueMatch { bool ok = false; float vx = 0.0f, vy = 0.0f, mse = 0.0f; };
struct RescueCand  { float vx, vy; std::vector<cv::Point> tiles; };

// Works at kRescueScale of the frame. fwd/back are full-resolution flows that
// have already been filtered and filled; they are changed in place and the
// rescued pixels are marked valid.
//
//  1. Warp next (and prev) with the current flow and compare with curr. Where
//     the difference is large the flow does not explain the image.
//  2. Cover those places with small tiles and find, by template matching in
//     next, where each tile went. A match only counts if the same tile also
//     matches in prev at the opposite offset (linear motion), which removes
//     most chance matches.
//  3. Tiles that found the same motion are merged into one candidate vector.
//  4. Every candidate is tried on the pixels around the tiles that produced
//     it. A pixel takes it if it explains both neighbouring frames clearly
//     better than the current flow does. Backward vector = -forward vector.
static void rescueFastMotion(const Mat& prevGray, const Mat& currGray, const Mat& nextGray,
                             Mat& fwd, Mat& fwdValid, Mat& back, Mat& backValid) {
    const int W = currGray.cols;
    const int H = currGray.rows;
    const int T = kRescueTile;
    const int qw = cvRound(W * kRescueScale);
    const int qh = cvRound(H * kRescueScale);
    if (qw < 8 * T || qh < 8 * T) return;           // frame too small
    const float sx = static_cast<float>(W) / qw;
    const float sy = static_cast<float>(H) / qh;

    // Low-resolution, slightly blurred gray frames.
    auto prep = [&](const Mat& g) {
        Mat s, f;
        cv::resize(g, s, cv::Size(qw, qh), 0, 0, cv::INTER_AREA);
        s.convertTo(f, CV_32F);
        cv::GaussianBlur(f, f, cv::Size(0, 0), kRescueBlurSigma);
        return f;
    };
    const Mat Pq = prep(prevGray);
    const Mat Cq = prep(currGray);
    const Mat Nq = prep(nextGray);

    // Current flows at match resolution (vectors in match pixels).
    Mat Ffq, Fbq;
    cv::resize(fwd,  Ffq, cv::Size(qw, qh), 0, 0, cv::INTER_AREA);
    cv::resize(back, Fbq, cv::Size(qw, qh), 0, 0, cv::INTER_AREA);
    const cv::Scalar toQ(1.0 / sx, 1.0 / sy);
    cv::multiply(Ffq, toQ, Ffq);
    cv::multiply(Fbq, toQ, Fbq);

    // Pixel coordinate grids.
    Mat gx(qh, qw, CV_32F), gy(qh, qw, CV_32F);
    for (int y = 0; y < qh; ++y) {
        float* a = gx.ptr<float>(y);
        float* b = gy.ptr<float>(y);
        for (int x = 0; x < qw; ++x) { a[x] = static_cast<float>(x); b[x] = static_cast<float>(y); }
    }

    // |curr(p) - other(p + F(p))| box-filtered with a 5x5 and a 3x3 window.
    // Pixels whose target lies outside the frame get 0 (nothing to compare).
    auto residual = [&](const Mat& other, const Mat& F, Mat& r5, Mat& r3) {
        Mat fc[2];
        cv::split(F, fc);
        Mat mx, my, warped, diff;
        cv::add(gx, fc[0], mx);
        cv::add(gy, fc[1], my);
        cv::remap(other, warped, mx, my, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
        cv::absdiff(Cq, warped, diff);
        cv::boxFilter(diff, r5, -1, cv::Size(5, 5));
        cv::boxFilter(diff, r3, -1, cv::Size(3, 3));

        Mat c1, c2, c3, c4, inside, outside;
        cv::compare(mx, 0.0, c1, cv::CMP_GE);
        cv::compare(my, 0.0, c2, cv::CMP_GE);
        cv::compare(mx, static_cast<double>(qw - 1), c3, cv::CMP_LE);
        cv::compare(my, static_cast<double>(qh - 1), c4, cv::CMP_LE);
        cv::bitwise_and(c1, c2, inside);
        cv::bitwise_and(inside, c3, inside);
        cv::bitwise_and(inside, c4, inside);
        cv::bitwise_not(inside, outside);
        r5.setTo(0, outside);
        r3.setTo(0, outside);
    };

    Mat Rn5, Rn3, Rp5, Rp3, Rcur, Rlab;
    residual(Nq, Ffq, Rn5, Rn3);
    residual(Pq, Fbq, Rp5, Rp3);
    cv::max(Rn5, Rp5, Rcur);     // used to find where to look
    cv::max(Rn3, Rp3, Rlab);     // used to decide per pixel (same window as the candidates)

    // Unexplained pixels.
    Mat S8;
    cv::compare(Rcur, static_cast<double>(kRescueResThresh), S8, cv::CMP_GT);
    cv::morphologyEx(S8, S8, cv::MORPH_OPEN, Mat::ones(3, 3, CV_8U));

    const int suspect = cv::countNonZero(S8);
    if (suspect < T * T / 2) return;                                   // nothing to do
    if (suspect > kRescueMaxSuspect * static_cast<float>(qw) * qh) return;   // cut / flash

    Mat S01, S01f;
    cv::threshold(S8, S01, 0, 1, cv::THRESH_BINARY);
    S01.convertTo(S01f, CV_32F);

    // Tiles that are mostly unexplained, strongest first.
    Mat sumS, sumR;
    cv::integral(S01, sumS, CV_32S);
    cv::integral(Rcur, sumR, CV_64F);

    std::vector<RescueTile> tiles;
    for (int y = 0; y + T <= qh; y += kRescueTileStep) {
        for (int x = 0; x + T <= qw; x += kRescueTileStep) {
            const int cnt = sumS.at<int>(y + T, x + T) - sumS.at<int>(y, x + T)
                          - sumS.at<int>(y + T, x)     + sumS.at<int>(y, x);
            if (cnt < kRescueTileMinFrac * T * T) continue;
            const double rs = sumR.at<double>(y + T, x + T) - sumR.at<double>(y, x + T)
                            - sumR.at<double>(y + T, x)     + sumR.at<double>(y, x);
            const double area = static_cast<double>(T) * T;
            tiles.push_back({x, y, static_cast<float>((cnt / area) * (rs / area))});
        }
    }
    if (tiles.empty()) return;
    std::sort(tiles.begin(), tiles.end(),
              [](const RescueTile& a, const RescueTile& b) { return a.energy > b.energy; });
    if (static_cast<int>(tiles.size()) > kRescueMaxTiles) tiles.resize(kRescueMaxTiles);

    // Find where each tile went (in parallel).
    const int rq = std::max(4, cvRound(kRescueRangeFrac * std::max(qw, qh)));
    const double maxMse = static_cast<double>(kRescueMaxRms) * kRescueMaxRms;
    std::vector<RescueMatch> matches(tiles.size());

    cv::parallel_for_(cv::Range(0, static_cast<int>(tiles.size())), [&](const cv::Range& rg) {
        for (int i = rg.start; i < rg.end; ++i) {
            const RescueTile& t = tiles[i];
            const cv::Rect tr(t.x, t.y, T, T);
            const Mat tmpl = Cq(tr);
            const Mat m8 = S8(tr);
            const Mat mf = S01f(tr);

            const double cnt = cv::sum(mf)[0];
            if (cnt < 1.0) continue;

            cv::Scalar mean, sd;
            cv::meanStdDev(tmpl, mean, sd, m8);
            if (sd[0] < kRescueMinStd) continue;              // too flat to match

            const int x0 = std::max(t.x - rq, 0);
            const int y0 = std::max(t.y - rq, 0);
            const int x1 = std::min(t.x + T + rq, qw);
            const int y1 = std::min(t.y + T + rq, qh);
            const Mat win = Nq(cv::Rect(x0, y0, x1 - x0, y1 - y0));

            Mat res;
            cv::matchTemplate(win, tmpl, res, cv::TM_SQDIFF, mf);
            double mn = 0.0;
            cv::Point loc;
            cv::minMaxLoc(res, &mn, nullptr, &loc, nullptr);
            const double mse = mn / cnt;
            if (!(mse <= maxMse)) continue;                   // also catches NaN

            // Sub-pixel position from a parabola through the minimum.
            auto parab = [](float a, float b, float c) {
                const float d = a - 2.0f * b + c;
                return std::fabs(d) < 1e-9f ? 0.0f : std::clamp(0.5f * (a - c) / d, -0.5f, 0.5f);
            };
            float dx = 0.0f, dy = 0.0f;
            if (loc.x > 0 && loc.x < res.cols - 1)
                dx = parab(res.at<float>(loc.y, loc.x - 1), res.at<float>(loc.y, loc.x),
                           res.at<float>(loc.y, loc.x + 1));
            if (loc.y > 0 && loc.y < res.rows - 1)
                dy = parab(res.at<float>(loc.y - 1, loc.x), res.at<float>(loc.y, loc.x),
                           res.at<float>(loc.y + 1, loc.x));

            const float vx = static_cast<float>(x0 + loc.x - t.x) + dx;
            const float vy = static_cast<float>(y0 + loc.y - t.y) + dy;

            // Not interesting if the current flow already says the same.
            const cv::Scalar cur = cv::mean(Ffq(tr), m8);
            if (std::fabs(vx - static_cast<float>(cur[0])) < 1.5f &&
                std::fabs(vy - static_cast<float>(cur[1])) < 1.5f) continue;

            // The tile must also be found in prev at the opposite offset.
            const int pxi = cvRound(t.x - vx);
            const int pyi = cvRound(t.y - vy);
            if (pxi >= 0 && pyi >= 0 && pxi + T <= qw && pyi + T <= qh) {
                Mat d;
                cv::subtract(Pq(cv::Rect(pxi, pyi, T, T)), tmpl, d);
                cv::multiply(d, d, d);
                if (cv::mean(d, m8)[0] > 2.0 * maxMse) continue;
            }

            RescueMatch& out = matches[i];
            out.ok = true;
            out.vx = vx;
            out.vy = vy;
            out.mse = static_cast<float>(mse);
        }
    });

    // Merge tiles that found the same motion, best matches first.
    std::vector<int> order;
    for (int i = 0; i < static_cast<int>(matches.size()); ++i)
        if (matches[i].ok) order.push_back(i);
    if (order.empty()) return;
    std::sort(order.begin(), order.end(),
              [&](int a, int b) { return matches[a].mse < matches[b].mse; });

    std::vector<RescueCand> cands;
    for (int i : order) {
        const RescueMatch& mt = matches[i];
        const cv::Point pos(tiles[i].x, tiles[i].y);
        int hit = -1;
        for (size_t c = 0; c < cands.size(); ++c) {
            if (std::fabs(cands[c].vx - mt.vx) <= 1.5f && std::fabs(cands[c].vy - mt.vy) <= 1.5f) {
                hit = static_cast<int>(c);
                break;
            }
        }
        if (hit >= 0) {
            cands[hit].tiles.push_back(pos);
        } else if (static_cast<int>(cands.size()) < kRescueMaxCands) {
            RescueCand c;
            c.vx = mt.vx;
            c.vy = mt.vy;
            c.tiles.push_back(pos);
            cands.push_back(c);
        }
    }

    // Decide per pixel. A candidate is only tried near the tiles that found it,
    // otherwise it would win by chance on unrelated texture.
    Mat best = Rlab.clone();
    Mat lab(qh, qw, CV_16S, cv::Scalar(-1));
    const float accept = kRescueResThresh * kRescueLabAbs;

    for (size_t k = 0; k < cands.size(); ++k) {
        const RescueCand& c = cands[k];

        int bx0 = qw, by0 = qh, bx1 = 0, by1 = 0;
        for (const cv::Point& p : c.tiles) {
            bx0 = std::min(bx0, p.x);      by0 = std::min(by0, p.y);
            bx1 = std::max(bx1, p.x + T);  by1 = std::max(by1, p.y + T);
        }
        bx0 = std::max(bx0 - T, 0);   by0 = std::max(by0 - T, 0);
        bx1 = std::min(bx1 + T, qw);  by1 = std::min(by1 + T, qh);
        const cv::Rect roi(bx0, by0, bx1 - bx0, by1 - by0);

        Mat sup = Mat::zeros(roi.size(), CV_8U);
        for (const cv::Point& p : c.tiles) {
            const int a0 = std::max(p.x - bx0 - 1, 0);
            const int b0 = std::max(p.y - by0 - 1, 0);
            const int a1 = std::min(p.x - bx0 + T + 1, roi.width);
            const int b1 = std::min(p.y - by0 + T + 1, roi.height);
            if (a1 > a0 && b1 > b0) sup(cv::Rect(a0, b0, a1 - a0, b1 - b0)).setTo(1);
        }
        cv::dilate(sup, sup, Mat::ones(3, 3, CV_8U));

        Mat mxN, myN, mxP, myP;
        cv::add(gx(roi), cv::Scalar(c.vx),  mxN);
        cv::add(gy(roi), cv::Scalar(c.vy),  myN);
        cv::add(gx(roi), cv::Scalar(-c.vx), mxP);
        cv::add(gy(roi), cv::Scalar(-c.vy), myP);

        Mat wn, wp, dn, dp, En, Ep;
        cv::remap(Nq, wn, mxN, myN, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
        cv::remap(Pq, wp, mxP, myP, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
        cv::absdiff(Cq(roi), wn, dn);
        cv::absdiff(Cq(roi), wp, dp);
        cv::boxFilter(dn, En, -1, cv::Size(3, 3));
        cv::boxFilter(dp, Ep, -1, cv::Size(3, 3));

        for (int y = 0; y < roi.height; ++y) {
            const uchar* sRow = sup.ptr<uchar>(y);
            const float* enRow = En.ptr<float>(y);
            const float* epRow = Ep.ptr<float>(y);
            const int ry = by0 + y;
            for (int x = 0; x < roi.width; ++x) {
                if (!sRow[x]) continue;
                const int rx = bx0 + x;
                const float rl = Rlab.at<float>(ry, rx);
                if (!(rl > kRescueResThresh)) continue;       // current flow is fine here

                const float nx = rx + c.vx, ny = ry + c.vy;   // where it lands in next
                const float px = rx - c.vx, py = ry - c.vy;   // where it came from in prev
                const bool inN = nx >= 0.0f && ny >= 0.0f && nx <= qw - 1 && ny <= qh - 1;
                const bool inP = px >= 0.0f && py >= 0.0f && px <= qw - 1 && py <= qh - 1;

                float e;
                if (inN && inP) e = std::max(enRow[x], epRow[x]);
                else if (inN)   e = enRow[x];
                else if (inP)   e = epRow[x];
                else            continue;

                float& b = best.at<float>(ry, rx);
                if (e < kRescueLabGain * b && e < accept) {
                    b = e;
                    lab.at<short>(ry, rx) = static_cast<short>(k);
                }
            }
        }
    }

    // Write the winners back at full resolution.
    Mat labF;
    cv::resize(lab, labF, cv::Size(W, H), 0, 0, cv::INTER_NEAREST);

    cv::parallel_for_(cv::Range(0, H), [&](const cv::Range& rg) {
        for (int y = rg.start; y < rg.end; ++y) {
            const short* l = labF.ptr<short>(y);
            cv::Vec2f* f = fwd.ptr<cv::Vec2f>(y);
            cv::Vec2f* b = back.ptr<cv::Vec2f>(y);
            uchar* fv = fwdValid.ptr<uchar>(y);
            uchar* bv = backValid.ptr<uchar>(y);
            for (int x = 0; x < W; ++x) {
                if (l[x] < 0) continue;
                const RescueCand& c = cands[l[x]];
                f[x] = cv::Vec2f(c.vx * sx, c.vy * sy);
                b[x] = cv::Vec2f(-c.vx * sx, -c.vy * sy);
                fv[x] = 255;
                bv[x] = 255;
            }
        }
    });
}

// ---------------------------------------------------------------------------
// JNI
// ---------------------------------------------------------------------------

// If you already have initEngine elsewhere, delete this one and make
// `disFlow` an `extern` declaration instead of defining it above.
extern "C" JNIEXPORT void JNICALL
Java_com_openvectorblur_NativeFlow_initEngine(JNIEnv* env, jobject) {
    try {
        std::lock_guard<std::mutex> lock(flowMutex);
        disFlow = cv::DISOpticalFlow::create(cv::DISOpticalFlow::PRESET_MEDIUM);
        if (kDisGradientIters > 0)
            disFlow->setGradientDescentIterations(kDisGradientIters);
        if (kDisVariationalIters > 0)
            disFlow->setVariationalRefinementIterations(kDisVariationalIters);
        cache = FlowCache();   // settings may have changed: drop cached flows
    } catch (const std::exception& e) {
        throwJava(env, "java/lang/RuntimeException", e.what());
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_openvectorblur_NativeFlow_computeBidirectionalVectors(
        JNIEnv* env, jobject,
        jbyteArray prevArr, jbyteArray currArr, jbyteArray nextArr,
        jint width, jint height, jfloat sensitivity, jfloatArray outArr) {

    if (width <= 0 || height <= 0) {
        throwJava(env, "java/lang/IllegalArgumentException", "bad size");
        return;
    }

    // 64-bit math so large frames can't overflow the size checks.
    const int64_t px = static_cast<int64_t>(width) * height;
    if (px * 4 > INT32_MAX) {
        throwJava(env, "java/lang/IllegalArgumentException", "frame too large");
        return;
    }
    if (env->GetArrayLength(prevArr) < px || env->GetArrayLength(currArr) < px ||
        env->GetArrayLength(nextArr) < px || env->GetArrayLength(outArr) < px * 4) {
        throwJava(env, "java/lang/IllegalArgumentException", "array too small");
        return;
    }

    if (!std::isfinite(sensitivity)) sensitivity = 0.5f;
    sensitivity = std::clamp(sensitivity, 0.0f, 1.0f);

    try {
        std::lock_guard<std::mutex> lock(flowMutex);

        if (!disFlow) {
            throwJava(env, "java/lang/IllegalStateException", "initEngine not called");
            return;
        }

        Mat prevGray(height, width, CV_8UC1);
        Mat currGray(height, width, CV_8UC1);
        Mat nextGray(height, width, CV_8UC1);
        env->GetByteArrayRegion(prevArr, 0, static_cast<jsize>(px), reinterpret_cast<jbyte*>(prevGray.data));
        env->GetByteArrayRegion(currArr, 0, static_cast<jsize>(px), reinterpret_cast<jbyte*>(currGray.data));
        env->GetByteArrayRegion(nextArr, 0, static_cast<jsize>(px), reinterpret_cast<jbyte*>(nextGray.data));
        if (env->ExceptionCheck()) return;   // JNI already queued the exception

        // --- Optical flow at reduced resolution -------------------------------
        const bool scaled = kFlowScale < 0.999f;
        const int sw = scaled ? std::min(width,  std::max(32, cvRound(static_cast<double>(width)  * kFlowScale))) : width;
        const int sh = scaled ? std::min(height, std::max(32, cvRound(static_cast<double>(height) * kFlowScale))) : height;

        Mat prevS, currS, nextS;
        if (scaled) {
            cv::resize(prevGray, prevS, cv::Size(sw, sh), 0, 0, cv::INTER_AREA);
            cv::resize(currGray, currS, cv::Size(sw, sh), 0, 0, cv::INTER_AREA);
            cv::resize(nextGray, nextS, cv::Size(sw, sh), 0, 0, cv::INTER_AREA);
        } else {
            prevS = prevGray;
            currS = currGray;
            nextS = nextGray;
        }

        // All flows are CV_32FC2 (x, y per pixel). Outputs start empty, so DIS
        // does not treat them as an initial flow.
        Mat fwdS, backS, fwdCheckS, backCheckS;
        bool reused = false;

        if (cache.valid && sameBytes(cache.curr, currS) &&
            sameBytes(cache.prev, prevS) && sameBytes(cache.next, nextS)) {
            // Same three frames as last time: nothing to recompute.
            fwdS = cache.fwd;
            backS = cache.back;
            fwdCheckS = cache.fwdCheck;
            backCheckS = cache.backCheck;
            reused = true;
        } else if (cache.valid && sameBytes(cache.curr, prevS) && sameBytes(cache.next, currS)) {
            // Window slid forward by one frame: the previous call already
            // computed curr->prev (as its fwdCheck) and prev->curr (as its fwd).
            backS = cache.fwdCheck;       // curr -> prev
            backCheckS = cache.fwd;       // prev -> curr
            cache.valid = false;
            disFlow->calc(currS, nextS, fwdS);        // curr -> next
            disFlow->calc(nextS, currS, fwdCheckS);   // next -> curr
            reused = true;
        }

        if (!reused) {
            cache.valid = false;
            disFlow->calc(currS, nextS, fwdS);        // curr -> next
            disFlow->calc(currS, prevS, backS);       // curr -> prev
            disFlow->calc(nextS, currS, fwdCheckS);   // next -> curr
            disFlow->calc(prevS, currS, backCheckS);  // prev -> curr
        }

        cache.prev = prevS;
        cache.curr = currS;
        cache.next = nextS;
        cache.fwd = fwdS;
        cache.back = backS;
        cache.fwdCheck = fwdCheckS;
        cache.backCheck = backCheckS;
        cache.valid = true;

        // Back to full resolution (vectors scaled to full-resolution pixels).
        const Mat flowFwd       = upscaleFlow(fwdS,       width, height);
        const Mat flowBack      = upscaleFlow(backS,      width, height);
        const Mat flowFwdCheck  = upscaleFlow(fwdCheckS,  width, height);
        const Mat flowBackCheck = upscaleFlow(backCheckS, width, height);

        // Placeholder mapping: higher sensitivity = stricter consistency check
        // (4.0 px tolerance at 0.0, 0.5 px at 1.0). Adjust to taste.
        const float thresh = 4.0f - 3.5f * sensitivity;

        const float maxMag = kMaxMagFrac * static_cast<float>(std::max(width, height));
        const float maxMag2 = maxMag * maxMag;

        Mat fwdOk, backOk, fwdValid, backValid;
        consistencyFilter(flowFwd, flowFwdCheck, thresh, maxMag2, fwdOk, fwdValid);
        consistencyFilter(flowBack, flowBackCheck, thresh, maxMag2, backOk, backValid);

        // 1) Fit the camera model from *measured* vectors only (before any
        //    filling), so borrowed or guessed vectors cannot bias it.
        GlobalMotion gFwd, gBack;
        if (kUseGlobalFallback) {
            Mat texOk;
            buildTextureMask(currGray, texOk);
            gFwd  = estimateGlobalMotion(fwdOk,  fwdValid,  texOk);
            gBack = estimateGlobalMotion(backOk, backValid, texOk);
        }

        // 2) Borrow from the other direction where only one passed.
        if (kUseCrossFill) {
            crossFill(fwdOk, fwdValid, backOk, backValid);
        }

        // 3) Whatever is still rejected gets the camera's motion.
        if (kUseGlobalFallback) {
            if (gFwd.ok)  fillRejectedWithGlobal(gFwd,  fwdOk,  fwdValid);
            if (gBack.ok) fillRejectedWithGlobal(gBack, backOk, backValid);
        }

        // 4) Objects DIS could not follow at all (it reports background motion
        //    for them, which the checks above cannot tell is wrong).
        if (kUseRescue) {
            rescueFastMotion(prevGray, currGray, nextGray, fwdOk, fwdValid, backOk, backValid);
        }

        Mat fwdSmoothed, backSmoothed;
        smoothValidVectors(fwdOk, fwdValid, fwdSmoothed);
        smoothValidVectors(backOk, backValid, backSmoothed);

        // Interleave as fx, fy, bx, by per pixel (CV_32FC4).
        // `src` channels are numbered across the array: fwd = 0,1 and back = 2,3.
        const Mat src[2] = { fwdSmoothed, backSmoothed };
        Mat merged(height, width, CV_32FC4);
        const int fromTo[] = { 0, 0, 1, 1, 2, 2, 3, 3 };
        cv::mixChannels(src, 2, &merged, 1, fromTo, 4);

        CV_Assert(merged.isContinuous() &&
                  static_cast<int64_t>(merged.total()) * merged.channels() == px * 4);

        env->SetFloatArrayRegion(outArr, 0, static_cast<jsize>(px * 4),
                                 reinterpret_cast<const jfloat*>(merged.data));
    } catch (const std::exception& e) {   // also catches cv::Exception and bad_alloc
        cache.valid = false;              // never keep a half-finished cache
        if (!env->ExceptionCheck())
            throwJava(env, "java/lang/RuntimeException", e.what());
    }
}
