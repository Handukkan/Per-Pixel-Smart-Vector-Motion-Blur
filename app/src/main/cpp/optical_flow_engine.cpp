#include <jni.h>

#include <chrono>
#include <string>
#include <algorithm>   // std::clamp (requires C++17), std::min, std::max
#include <cmath>       // std::isfinite, std::sqrt, std::exp, std::fabs
#include <cstdint>
#include <cstdlib>     // std::abs(int)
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

// Refill: pixels whose vector was rejected by the checks get a GUESSED vector (copied from
// the nearest measured pixel, mirrored from the other direction, or the camera model). Next
// to a fast object the nearest measured vector is the OBJECT's, which smears the object's
// motion over the background around it (DIS itself does that over a wide halo, and the
// checks correctly reject it). For each block of guessed pixels the vectors measured nearby
// are therefore offered as alternatives, and one replaces the guess when it explains the
// pixels clearly better in the next frame or (constant velocity) in the previous one.
static constexpr bool  kUseRefill        = true;
static constexpr int   kRefillBlock      = 4;       // px
static constexpr int   kRefillMinGuessed = 6;       // guessed pixels a block needs (of 16)
static constexpr float kRefillOkCost     = 6.0f;    // gray levels: the guess is already fine
static constexpr float kRefillMargin     = 4.0f;    // gray levels the winner must be better by
static constexpr float kRefillRel        = 0.6f;    // ... and by this factor
static constexpr float kRefillMaxCost    = 10.0f;   // gray levels: a good match in absolute terms
static constexpr int   kRefillMinSupport = 2;       // samples that must agree on a candidate
static constexpr int   kRefillMaxModes   = 10;      // frame-wide dominant motions offered to every block
static constexpr float kRefillModeBin    = 2.0f;    // px: histogram bin of the mode search
static constexpr int   kRefillModeMin    = 40;      // samples (every 3rd pixel) a motion needs to count as a mode
static constexpr float kRefillMinCoverage = 0.5f;  // share of the measured field the modes must explain


// Scene cuts: across a hard cut the flow is meaningless and the blur would smear one shot
// into the other. Like MVTools' scene-change test (thSCD1 / thSCD2) the pair is declared a
// cut when most blocks stay unexplained EVEN AFTER motion compensation. A block counts as
// unexplained when its mean absolute error (average offset removed, so exposure changes and
// flashes are ignored) exceeds kCutBlockErr gray levels. The cut direction gets no vectors
// at all (zero blur on that side), and nothing is mirrored into it from the other side.
static constexpr bool  kUseCutDetection = true;
static constexpr int   kCutBlock        = 16;      // block size at flow resolution
static constexpr float kCutBlockErr     = 18.0f;
static constexpr float kCutMovingFrac   = 0.70f;   // unexplained blocks with motion compensation ...
static constexpr float kCutStillFrac    = 0.60f;   // ... and without it (a fast pan must not look like a cut)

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

// Rejected pixels first copy the NEAREST valid vector if one is within this
// distance (full-res px). This keeps the inside of fast, flat-coloured objects
// moving with the object instead of snapping to the camera's motion (which for a
// static camera is ~0 and shows up as "jelly" / torn blur). 0 disables.
static constexpr float kFillMaxDistPx = 48.0f;

// Edge-aware smoothing also looks at the image itself: neighbours whose gray
// value differs from the centre by much more than this are barely used, so the
// vector field follows the real object edges (important for hard pixel-art edges).
static constexpr float kGuideSigma = 24.0f;

// Global-motion (camera) fallback for pixels that are still rejected after the
// nearest-vector fill (i.e. far from any valid vector).
static constexpr bool  kUseGlobalFallback = true;
static constexpr int   kRansacIters       = 96;
static constexpr int   kMinSamples        = 100;
static constexpr float kMinInlierFrac     = 0.30f;
static constexpr float kInlierTolPx       = 1.5f;
static constexpr float kInlierTolRel      = 0.05f;
static constexpr float kTextureThresh     = 16.0f;

// RUNTIME OPTIONS (set from Kotlin via NativeFlow.configure) ---------------------

// Overlay tracking: banners / text / translucent GUI that stay put while the
// scene moves behind them.
static bool gOverlay = false;   // guarded by flowMutex
// Fine detail: small, fast, low-contrast texture (asphalt, grass, gravel).
static bool gFine = false;      // guarded by flowMutex
// Large motion: objects that jump farther than DIS can follow are re-found by
// block matching (see recoverMovers). With kAutoMoverRecovery it also runs when this
// flag is off: it costs ~nothing on footage with no such object (early exit) and it
// only writes vectors that clearly beat DIS photometrically.
static bool gLargeMotion = false;   // guarded by flowMutex
static constexpr bool kAutoMoverRecovery = true;
// Fast-motion recovery: very fast motion (camera moving forward / zooming over
// tiled ground, fast pans) pushes pixels out of the frame. Their flow cannot be
// verified, so it used to be thrown away. See recoverOffFrame().
static bool gFast = false;          // guarded by flowMutex

// FAST-MOTION RECOVERY ---------------------------------------------------------
// Unverifiable vectors (landing point outside the frame) are kept as candidates
// up to this fraction of the longer side.
static constexpr float kOffMaxMagFrac    = 0.75f;
// Recovery only runs when enough unverifiable pixels are FAST: at least kOffMinPixelFrac of
// all pixels with a raw vector of at least kOffMinMagFrac of the longer side (2% = 26 px
// at 1280). Slower footage never pays for it and behaves exactly as before.
static constexpr float kOffMinPixelFrac  = 0.002f;
static constexpr float kOffMinMagFrac    = 0.02f;
// The plane model fitted over verified + candidate vectors must explain at least
// this fraction of its samples, or it is not trusted.
static constexpr float kOffMinInlierFrac = 0.40f;
// ...and this fraction before it may fill a pixel that has no measured
// opposite-direction vector to cross-check against.
static constexpr float kOffTrustedInlierFrac = 0.60f;
// Plausibility test against the measured opposite-direction vector (verified,
// because the pixel's source is inside the frame): a forward vector must point
// roughly opposite to the backward one, and may differ in length because motion
// accelerates under perspective (near ground: |fwd| / |bwd| = (Z+dz)/(Z-dz)).
static constexpr float kOffLooseCos     = 0.50f;
static constexpr float kOffLooseRatioLo = 0.40f;
static constexpr float kOffLooseRatioHi = 8.00f;
static constexpr float kOffTightCos     = 0.90f;
static constexpr float kOffTightRatioLo = 0.60f;
static constexpr float kOffTightRatioHi = 3.00f;
// Opposite vectors shorter than this carry no direction information.
static constexpr float kOffMinOppPx     = 2.0f;
// A pixel with no evidence either way may take the plane model's vector if it lies
// within this distance (fraction of the longer side) of a verified pixel that the
// model explains.
static constexpr float kOffZoneRadiusFrac = 0.15f;
// Photometric arbitration: a verified vector that is much SLOWER than the plane
// predicts (typically DIS giving up on repetitive texture and returning ~0 in both
// directions, which passes the forward-backward check) is replaced by the plane
// prediction if the image refutes it: the 7x7 mean absolute difference between the
// frame and the other frame sampled at the vector exceeds kOffRefuteResid, while
// a static overlay or sky (really unchanged) stays near 0.
static constexpr float kOffRefuteResid   = 14.0f;   // gray levels
static constexpr float kOffSlowFrac      = 0.5f;    // |v| < this * |plane prediction| ...
static constexpr float kOffSlowMinPredPx = 8.0f;    // ... and the prediction is at least this long
static constexpr float kOffPredBetter    = 0.75f;   // in-frame prediction must leave < this * the vector's residual

static constexpr int    kLmDiff       = 20;    // gray levels: "DIS did not explain this pixel"
static constexpr int    kLmMinArea    = 48;    // smaller blobs are noise (full-res px)
static constexpr int    kLmMaxBlobs   = 12;    // largest first (limits cost)
static constexpr int    kLmGrowPx     = 24;    // an object is grown this far beyond its matched blob
static constexpr float  kLmEvidenceMaxAlpha = 0.90f;   // pixels more opaque than this are never movers
static constexpr float  kLmSearchFrac = 0.45f; // search radius, fraction of longer side
static constexpr double kLmMinStd     = 8.0;   // flatter templates cannot be located
static constexpr float  kLmMaxErr     = 14.0f; // max mean gray error to accept a match
static constexpr float  kLmMaxMse     = 400.0f; // coarse match error (per pixel, half-res) above which a match is not believed

static inline float flowScaleNow() { return gFine ? 0.75f : kFlowScale; }
static inline float relTolNow()    { return gFine ? 0.03f : kRelTol; }
static inline float texThreshNow() { return gFine ? 8.0f  : kTextureThresh; }

// Overlay detection.
// Every pixel is tested against two hypotheses using the three frames:
//   Z = "this pixel stayed put":      max(|curr - prev|, |curr - next|)
//   M = "this pixel followed the scene flow": the same, but prev / next are
//       first warped onto curr with the (raw DIS) flow at that pixel.
// A pixel that belongs to a static overlay has Z << M. Moving scene has M << Z.
// Flat areas (M ~ Z ~ 0) give no evidence either way and are never flagged.
// The decision uses the RATIO z = Z / (Z + M), not absolute gray levels, so a
// translucent logo (moving background shows through, Z is far from 0) is still
// found. Raise kOvRatioLo/Hi to catch fainter logos (more false positives),
// lower them to be stricter.
//
// TIGHT MASK: the ambiguous band (ratio ~0.5) used to give a PARTIAL overlay score.
// That band is exactly what a halo of bad flow around a GUI edge, or a fast object
// whose flow failed, produces, so it blurred away real motion. The band is now
// narrower and sits lower, so only clear "stayed put" evidence counts.
static constexpr float kOvRatioLo   = 0.20f;   // ratio <= Lo : certainly static
static constexpr float kOvRatioHi   = 0.48f;   // ratio >= Hi : certainly moving
// Where BOTH flow directions failed the consistency check, the "moved with the
// scene" hypothesis M cannot be trusted (halo at GUI edges, fast objects). A pixel
// there only counts as overlay if it is almost perfectly static (Z <= this).
static constexpr float kOvUnreliableMaxZ = 6.0f;
// Hysteresis: a region is only kept if it contains at least one pixel this sure.
static constexpr float kOvSeedAlpha = 0.80f;
static constexpr float kOvGrowAlpha = 0.40f;
// Edge ramp used when the overlay score scales the blur vector (sharper = the
// un-blurred area hugs the GUI instead of fading out over several pixels).
static constexpr float kOvEdgeLo = 0.30f;
static constexpr float kOvEdgeHi = 0.70f;
static constexpr float kOvGate      = 12.0f;   // Z + M must exceed this (gray levels) to count
// Detected regions smaller than this (full-res px, after closing) are noise and ignored.
static constexpr int   kOverlayMinAreaPx = 16;
// Pixels with an overlay score above this have their flow thrown away and re-
// built from the surroundings.
static constexpr float kOverlayInvalidAlpha = 0.5f;
// Re-built (interpolated) region = overlay pixels grown by this many px, so the
// contaminated halo around the overlay is covered as well.
static constexpr int   kOverlayMargin     = 19;

// Smooth look: the vector field is low-pass filtered (sigma as a fraction of the longer
// side) for the shader's plain line-average blur, so object outlines melt instead of tearing.
static constexpr float kSmoothLookSigmaFrac = 0.005f;
static bool gSmoothLook = false;   // guarded by flowMutex
// Engine size. The whole engine (flow, filtering, recovery, fills) can run on frames a few times
// smaller than the video; the vectors are scaled back up at the end. Smooth look averages and
// blurs the field at about this resolution anyway, so full size only adds cost.
//   0 = automatic (long side about kEngineTargetLong), 1 = off (full size), 2..4 = forced.
static constexpr int kEngineTargetLong = 512;
static int  gEngineDownMode = 1;   // guarded by flowMutex
static int  gLastEngineDown = 1;   // factor of the previous call: the flow cache depends on it

// ---------------------------------------------------------------------------
// Stage timer (cheap: one clock read per stage). NativeFlow.timingReport() returns the average
// per frame since the last report, so the app log shows where the flow time goes.
// ---------------------------------------------------------------------------
enum Stage { S_RESIZE, S_DIS, S_FILTER, S_OVERLAY, S_FAST, S_CAMERA, S_MOVERS, S_FILLS, S_REFILL, S_OUTLIER, S_SMOOTH, S_OUTPUT, S_COUNT };
static const char* const kStageName[S_COUNT] = {
    "prep", "DIS", "filter", "overlay", "fast", "camera", "movers", "fills", "gfill", "outliers", "smooth", "out" };
static double gStageMs[S_COUNT];                       // guarded by flowMutex
static int    gStageCalls = 0;
static std::chrono::steady_clock::time_point gStageLast;
static inline void stageBegin() { gStageLast = std::chrono::steady_clock::now(); }
static inline void stageEnd(Stage st) {
    const auto now = std::chrono::steady_clock::now();
    gStageMs[st] += std::chrono::duration<double, std::milli>(now - gStageLast).count();
    gStageLast = now;
}

static constexpr int kSmoothLookDown = 4;   // the look's low-pass runs at 1/4 size

static void applyDisSettings() {
    disFlow = cv::DISOpticalFlow::create(cv::DISOpticalFlow::PRESET_MEDIUM);
    if (kDisGradientIters > 0)
        disFlow->setGradientDescentIterations(kDisGradientIters);
    if (kDisVariationalIters > 0)
        disFlow->setVariationalRefinementIterations(kDisVariationalIters);
    // Fine detail: let DIS work at the finest pyramid level it is given
    // (MEDIUM stops one level above it, which erases small texture).
    if (gFine)
        disFlow->setFinestScale(0);
}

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
//   offFrame (optional) : 255 where the vector could NOT BE CHECKED because it
//           lands outside the frame (and is no longer than offMaxMag2). These are
//           not known to be wrong, only unverifiable: for fast forward / zoom
//           motion that is exactly the near ground rushing out of the picture.
// Rows are processed in parallel.
static void consistencyFilter(const Mat& flow, const Mat& check, float thresh,
                              float maxMag2, Mat& out, Mat& valid,
                              Mat* offFrame = nullptr, float offMaxMag2 = 0.0f) {
    CV_Assert(flow.type() == CV_32FC2 && check.type() == CV_32FC2);
    CV_Assert(flow.size() == check.size());

    out = Mat::zeros(flow.size(), CV_32FC2);
    valid = Mat::zeros(flow.size(), CV_8UC1);
    if (offFrame) *offFrame = Mat::zeros(flow.size(), CV_8UC1);

    const int w = flow.cols;
    const int h = flow.rows;
    const float thresh2 = thresh * thresh;
    const float relTol = relTolNow();

    cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& rg) {
        for (int y = rg.start; y < rg.end; ++y) {
            const cv::Vec2f* f = flow.ptr<cv::Vec2f>(y);
            cv::Vec2f* o = out.ptr<cv::Vec2f>(y);
            uchar* v = valid.ptr<uchar>(y);
            uchar* off = offFrame ? offFrame->ptr<uchar>(y) : nullptr;

            for (int x = 0; x < w; ++x) {
                const float fx = f[x][0];
                const float fy = f[x][1];

                if (!std::isfinite(fx) || !std::isfinite(fy)) continue;

                const float f2 = fx * fx + fy * fy;
                const bool tooLong = f2 > maxMag2;

                float rx, ry;
                if (!sampleFlowBilinear(check, static_cast<float>(x) + fx,
                                               static_cast<float>(y) + fy, rx, ry)) {
                    // Points outside the frame: cannot be checked. Remember it
                    // (fast-motion recovery decides later), but never accept it here.
                    if (off && f2 <= offMaxMag2) off[x] = 255;
                    continue;
                }
                if (tooLong) continue;

                const float ex = fx + rx;
                const float ey = fy + ry;
                const float e2 = ex * ex + ey * ey;
                const float r2 = rx * rx + ry * ry;

                if (e2 <= thresh2 + relTol * (f2 + r2)) {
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

// Gives every rejected pixel within maxDist of a valid one that valid pixel's
// vector (nearest neighbour, via a distance transform with labels) and marks it
// valid. Pixels farther away are left rejected for the global fallback.
//
// `sources` (optional): only these pixels may donate their vector (default: every
// valid pixel). Fast-motion recovery uses it to keep plane-model vectors from
// leaking into neighbouring pixels that belong to something else (a static HUD).
static void fillRejectedNearest(Mat& flow, Mat& valid, float maxDist, const Mat* sources = nullptr) {
    if (maxDist <= 0.0f) return;

    const Mat& src = sources ? *sources : valid;
    const int nValid = cv::countNonZero(valid);
    if (nValid == static_cast<int>(valid.total()) || cv::countNonZero(src) == 0) return;

    // distanceTransform measures distance to the nearest ZERO pixel,
    // so zero = donor, 255 = anything else.
    Mat rejected;
    cv::compare(src, 0, rejected, cv::CMP_EQ);

    Mat dist, labels;
    cv::distanceTransform(rejected, dist, labels, cv::DIST_L2, cv::DIST_MASK_5,
                          cv::DIST_LABEL_PIXEL);

    double maxLabelD = 0.0;
    cv::minMaxLoc(labels, nullptr, &maxLabelD);
    const int maxLabel = static_cast<int>(maxLabelD);

    // label -> the vector of that valid pixel
    std::vector<cv::Vec2f> table(static_cast<size_t>(maxLabel) + 1, cv::Vec2f(0.0f, 0.0f));
    for (int y = 0; y < flow.rows; ++y) {
        const cv::Vec2f* f = flow.ptr<cv::Vec2f>(y);
        const uchar* v = src.ptr<uchar>(y);
        const int* l = labels.ptr<int>(y);
        for (int x = 0; x < flow.cols; ++x) {
            if (v[x] && l[x] >= 0 && l[x] <= maxLabel) table[l[x]] = f[x];
        }
    }

    for (int y = 0; y < flow.rows; ++y) {
        cv::Vec2f* f = flow.ptr<cv::Vec2f>(y);
        uchar* v = valid.ptr<uchar>(y);
        const int* l = labels.ptr<int>(y);
        const float* d = dist.ptr<float>(y);
        for (int x = 0; x < flow.cols; ++x) {
            if (v[x] || d[x] > maxDist) continue;
            if (l[x] < 1 || l[x] > maxLabel) continue;
            f[x] = table[l[x]];
            v[x] = 255;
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
    float inlierFrac = 0.0f;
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
    cv::compare(smooth, static_cast<double>(texThreshNow()), mask, cv::CMP_GE);   // CV_8U, 255 = textured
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
    g.inlierFrac = static_cast<float>(bestCount) / static_cast<float>(n);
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
// Plane (perspective) motion model: roads, floors, walls
// ---------------------------------------------------------------------------
//
// A road seen from a driver's camera does not move like an affine field: far
// rows move slowly, near rows fast. A homography models that, so fast, low-
// contrast asphalt that optical flow cannot track can still get the right vector.

struct PlaneMotion {
    bool ok = false;
    float inlierFrac = 0.0f;
    double H[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
};

struct PSample { float x, y, fx, fy; };

// Flow (px) that the homography predicts at (x, y).
static inline bool planePredict(const double H[9], float x, float y, double& px, double& py) {
    const double w = H[6] * x + H[7] * y + H[8];
    if (!(std::fabs(w) > 1e-9)) return false;
    px = (H[0] * x + H[1] * y + H[2]) / w - x;
    py = (H[3] * x + H[4] * y + H[5]) / w - y;
    return std::isfinite(px) && std::isfinite(py);
}

static inline bool planeInlier(const double H[9], const PSample& s) {
    double px, py;
    if (!planePredict(H, s.x, s.y, px, py)) return false;
    const double ex = static_cast<double>(s.fx) - px;
    const double ey = static_cast<double>(s.fy) - py;
    const double tol = kInlierTolPx + kInlierTolRel * std::sqrt(px * px + py * py);
    return ex * ex + ey * ey <= tol * tol;
}

static PlaneMotion estimatePlaneMotion(const Mat& flow, const Mat& valid, const Mat& texOk) {
    PlaneMotion pm;

    const int w = flow.cols;
    const int h = flow.rows;
    const int stride = std::max(1, static_cast<int>(
        std::sqrt(static_cast<double>(w) * static_cast<double>(h) / 12000.0)));

    std::vector<PSample> pts;
    pts.reserve(16384);
    for (int y = stride / 2; y < h; y += stride) {
        const cv::Vec2f* f = flow.ptr<cv::Vec2f>(y);
        const uchar* vRow = valid.ptr<uchar>(y);
        const uchar* tRow = texOk.ptr<uchar>(y);
        for (int x = stride / 2; x < w; x += stride) {
            if (!vRow[x] || !tRow[x]) continue;
            pts.push_back({ static_cast<float>(x), static_cast<float>(y), f[x][0], f[x][1] });
        }
    }

    const int n = static_cast<int>(pts.size());
    if (n < kMinSamples) return pm;

    uint32_t rng = 0xA511E9B3u;
    auto next = [&rng]() {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        return rng;
    };

    // 2 * triangle area must exceed this, or the four points are (nearly) collinear.
    const float minCross = 0.004f * static_cast<float>(w) * static_cast<float>(h);
    auto cross = [](const PSample& a, const PSample& b, const PSample& c) {
        return std::fabs((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x));
    };

    double bestH[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    int bestCount = 0;

    for (int it = 0; it < 64; ++it) {
        int idx[4];
        for (int k = 0; k < 4; ++k) idx[k] = static_cast<int>(next() % static_cast<uint32_t>(n));
        if (idx[0] == idx[1] || idx[0] == idx[2] || idx[0] == idx[3] ||
            idx[1] == idx[2] || idx[1] == idx[3] || idx[2] == idx[3]) continue;

        const PSample& a = pts[idx[0]];
        const PSample& b = pts[idx[1]];
        const PSample& c = pts[idx[2]];
        const PSample& d = pts[idx[3]];
        if (cross(a, b, c) < minCross || cross(a, b, d) < minCross ||
            cross(a, c, d) < minCross || cross(b, c, d) < minCross) continue;

        cv::Point2f src[4], dst[4];
        for (int k = 0; k < 4; ++k) {
            const PSample& q = pts[idx[k]];
            src[k] = cv::Point2f(q.x, q.y);
            dst[k] = cv::Point2f(q.x + q.fx, q.y + q.fy);
        }

        Mat Hm;
        try {
            Hm = cv::getPerspectiveTransform(src, dst);
        } catch (const cv::Exception&) {
            continue;
        }
        if (Hm.empty() || Hm.type() != CV_64F || Hm.rows != 3 || Hm.cols != 3) continue;

        double H[9];
        bool finite = true;
        for (int k = 0; k < 9; ++k) {
            H[k] = Hm.at<double>(k / 3, k % 3);
            if (!std::isfinite(H[k])) finite = false;
        }
        if (!finite) continue;

        int count = 0;
        for (const PSample& s : pts) {
            if (planeInlier(H, s)) ++count;
        }
        if (count > bestCount) {
            bestCount = count;
            for (int k = 0; k < 9; ++k) bestH[k] = H[k];
        }
    }

    if (static_cast<float>(bestCount) < kMinInlierFrac * static_cast<float>(n)) return pm;

    pm.ok = true;
    pm.inlierFrac = static_cast<float>(bestCount) / static_cast<float>(n);
    for (int k = 0; k < 9; ++k) pm.H[k] = bestH[k];
    return pm;
}

static void fillRejectedWithPlane(const PlaneMotion& pm, Mat& flow, Mat& valid) {
    for (int y = 0; y < flow.rows; ++y) {
        cv::Vec2f* f = flow.ptr<cv::Vec2f>(y);
        uchar* v = valid.ptr<uchar>(y);
        for (int x = 0; x < flow.cols; ++x) {
            if (v[x]) continue;
            double px, py;
            if (!planePredict(pm.H, static_cast<float>(x), static_cast<float>(y), px, py)) continue;
            f[x] = cv::Vec2f(static_cast<float>(px), static_cast<float>(py));
            v[x] = 255;
        }
    }
}

// ---------------------------------------------------------------------------
// Fast-motion recovery
// ---------------------------------------------------------------------------
//
// Very fast motion (camera moving forward or zooming over tiled ground, hard
// pans) breaks the flow pipeline in two ways:
//
//  a) The pixels that move the most are exactly those that LEAVE the frame (the
//     near ground at the bottom of the picture). The forward-backward check
//     cannot be evaluated outside the frame, so consistencyFilter() rejected
//     them, however good their flow was.
//  b) Beyond roughly 80 px per frame the optical flow itself starts to fail on
//     repetitive texture, and the check rejects those vectors too.
//
// The fallbacks then guessed: the mirrored opposite vector is too short under
// perspective, the nearest-vector fill copies a slower pixel, and the camera/plane
// model was fitted only to the slow, verified far field and could not extrapolate
// to the fast near field. Result: no blur, or a wrong blob, on the fastest pixels.
//
// What is done instead (per direction D, with O the opposite direction):
//   1. Vectors that land outside the frame are kept as unverified CANDIDATES.
//   2. A plane (homography) model is fitted for D over verified vectors AND
//      candidates together (RANSAC), so the near field takes part in the fit.
//      The same is done for O.
//   3. For every pixel still rejected in D we ask whether it lies on that plane.
//      The evidence is the measured vector of O at the same pixel: O is verified
//      there (its source pixel is inside the frame) and, if it agrees with O's own
//      plane model, the pixel is on the plane and D's model prediction is trusted.
//      That also tells us what to do with the raw vector: keep it if it agrees with
//      the model, otherwise use the model's prediction.
//   4. Pixels without such evidence are left alone for the older fills (nearest
//      vector, mirrored vector, camera model), so a surface the plane model does
//      not describe (a tree, a moving object) is not painted with ground motion.

static inline bool oppositeAgrees(const cv::Vec2f& v, const cv::Vec2f& opp,
                                  float cosMin, float ratioLo, float ratioHi) {
    const float om = std::sqrt(opp[0] * opp[0] + opp[1] * opp[1]);
    const float vm = std::sqrt(v[0] * v[0] + v[1] * v[1]);
    if (!(om >= kOffMinOppPx) || !(vm > 1e-3f)) return false;
    const float c = -(v[0] * opp[0] + v[1] * opp[1]) / (vm * om);
    const float r = vm / om;
    return c >= cosMin && r >= ratioLo && r <= ratioHi;
}

// Does the plane model explain vector (vx, vy) at (x, y)? (tolerance widened by `slack`)
static inline bool planeExplains(const PlaneMotion& pm, float x, float y, float vx, float vy, double slack) {
    double px, py;
    if (!planePredict(pm.H, x, y, px, py)) return false;
    const double ex = static_cast<double>(vx) - px;
    const double ey = static_cast<double>(vy) - py;
    const double tol = slack * (kInlierTolPx + kInlierTolRel * std::sqrt(px * px + py * py));
    return ex * ex + ey * ey <= tol * tol;
}

// Number of unverifiable pixels (not valid, landing outside the frame) whose raw
// vector is at least minMag long.
static int countFastOffFrameCandidates(const Mat& rawFlow, const Mat& offMask, const Mat& valid, float minMag) {
    const float minMag2 = minMag * minMag;
    int n = 0;
    for (int y = 0; y < rawFlow.rows; ++y) {
        const cv::Vec2f* f = rawFlow.ptr<cv::Vec2f>(y);
        const uchar* o = offMask.ptr<uchar>(y);
        const uchar* v = valid.ptr<uchar>(y);
        for (int x = 0; x < rawFlow.cols; ++x) {
            if (o[x] && !v[x] && f[x][0] * f[x][0] + f[x][1] * f[x][1] >= minMag2) ++n;
        }
    }
    return n;
}

// Fits the plane model for one direction over its verified vectors plus its
// unverified (off-frame) candidates. Returns pm.ok == false if no model explains
// enough of the samples. The caller decides whether recovery is worth running at
// all; when it is, BOTH directions are fitted, because the model of the direction
// with few off-frame pixels (the slow, contracting one) is what vouches for the
// pixels of the other.
static PlaneMotion fitFastPlane(const Mat& rawFlow, const Mat& offMask, const Mat& texOk,
                                const Mat& flow, const Mat& valid) {
    PlaneMotion pm;
    CV_Assert(rawFlow.type() == CV_32FC2 && flow.type() == CV_32FC2);
    CV_Assert(rawFlow.size() == flow.size() && offMask.size() == flow.size());

    Mat cand;
    cv::compare(valid, 0, cand, cv::CMP_EQ);
    cv::bitwise_and(cand, offMask, cand);

    Mat comb = flow.clone();
    Mat combValid = valid.clone();
    rawFlow.copyTo(comb, cand);
    combValid.setTo(255, cand);
    pm = estimatePlaneMotion(comb, combValid, texOk);
    if (pm.ok && pm.inlierFrac < kOffMinInlierFrac) pm.ok = false;
    return pm;
}

// Context maps (distances to nearby structure) do not need pixel precision, so they
// are computed on a grid sampled every kCtxStep pixels and expanded back.
static constexpr int kCtxStep = 4;

// distanceTransform to the nearest zero pixel of `src` (255 = not a source); returns
// 1e9 everywhere if there is no source at all.
static Mat distanceToZero(const Mat& src) {
    Mat dst;
    if (cv::countNonZero(src) == static_cast<int>(src.total())) dst = Mat(src.size(), CV_32F, cv::Scalar(1e9f));
    else cv::distanceTransform(src, dst, cv::DIST_L2, cv::DIST_MASK_5);
    return dst;
}

// Expands a coarse (kCtxStep-sampled) distance map to full size, in full-resolution pixels.
static Mat expandDistance(const Mat& coarse, cv::Size full) {
    Mat big;
    cv::resize(coarse, big, full, 0, 0, cv::INTER_LINEAR);
    big *= static_cast<float>(kCtxStep);
    return big;
}

// 255 where a pixel lies within `radius` of a verified pixel that the plane model
// explains (that is, near measurements which confirm the model).
static Mat planeSupportZone(const PlaneMotion& pm, const Mat& flow, const Mat& valid, float radius) {
    Mat zone = Mat::zeros(flow.size(), CV_8UC1);
    if (!pm.ok) return zone;

    const int sw = (flow.cols + kCtxStep - 1) / kCtxStep, sh = (flow.rows + kCtxStep - 1) / kCtxStep;
    Mat notSupported(sh, sw, CV_8UC1, cv::Scalar(255));   // zero = supported
    int nSupported = 0;
    for (int sy = 0; sy < sh; ++sy) {
        const int y = std::min(sy * kCtxStep + kCtxStep / 2, flow.rows - 1);
        const cv::Vec2f* f = flow.ptr<cv::Vec2f>(y);
        const uchar* v = valid.ptr<uchar>(y);
        uchar* n = notSupported.ptr<uchar>(sy);
        for (int sx = 0; sx < sw; ++sx) {
            const int x = std::min(sx * kCtxStep + kCtxStep / 2, flow.cols - 1);
            if (v[x] && planeExplains(pm, static_cast<float>(x), static_cast<float>(y), f[x][0], f[x][1], 1.5)) {
                n[sx] = 0;
                ++nSupported;
            }
        }
    }
    if (nSupported == 0) return zone;

    const Mat dist = expandDistance(distanceToZero(notSupported), flow.size());
    cv::compare(dist, static_cast<double>(radius), zone, cv::CMP_LE);
    return zone;
}

static Mat flowResidual(const Mat& cur, const Mat& other, const Mat& flow);   // defined below

// 7x7 mean absolute difference between the two frames at the SAME position: ~0
// where the picture did not change (static HUD, held item, sky), large on textured
// content that moved.
static Mat staticResidual(const Mat& cur, const Mat& other) {
    Mat d8, d32, res;
    cv::absdiff(cur, other, d8);
    d8.convertTo(d32, CV_32F);
    cv::boxFilter(d32, res, -1, cv::Size(7, 7));
    return res;
}

// Context for deciding whether a pixel may take the plane's vector: distance (px) to
// the nearest TEXTURED structure that
//   dIn : moves like the plane (a verified vector the model explains), versus
//   dOut: contradicts it, either because the picture there is unchanged between the
//         frames (static: judged from the images alone, not from what DIS said, which
//         is unreliable exactly around fast motion), or because a verified vector the
//         model does not explain is confirmed by the images (an independent mover).
// `resV` is flowResidual() of `flow`, `resZero` is staticResidual().
static void texturedStructureDistances(const PlaneMotion& pm, const Mat& flow, const Mat& valid,
                                       const Mat& texOk, const Mat& resV, const Mat& resZero,
                                       Mat& dIn, Mat& dOut) {
    const int sw = (flow.cols + kCtxStep - 1) / kCtxStep, sh = (flow.rows + kCtxStep - 1) / kCtxStep;
    Mat notIn(sh, sw, CV_8UC1, cv::Scalar(255));
    Mat notOut(sh, sw, CV_8UC1, cv::Scalar(255));
    for (int sy = 0; sy < sh; ++sy) {
        const int y = std::min(sy * kCtxStep + kCtxStep / 2, flow.rows - 1);
        const cv::Vec2f* f = flow.ptr<cv::Vec2f>(y);
        const uchar* v = valid.ptr<uchar>(y);
        const uchar* t = texOk.ptr<uchar>(y);
        const float* rv = resV.ptr<float>(y);
        const float* rz = resZero.ptr<float>(y);
        uchar* ni = notIn.ptr<uchar>(sy);
        uchar* no = notOut.ptr<uchar>(sy);
        for (int sx = 0; sx < sw; ++sx) {
            const int x = std::min(sx * kCtxStep + kCtxStep / 2, flow.cols - 1);
            if (!t[x]) continue;
            if (rz[x] <= kOffRefuteResid) { no[sx] = 0; continue; }         // textured and unchanged: static
            if (!v[x]) continue;
            if (planeExplains(pm, static_cast<float>(x), static_cast<float>(y), f[x][0], f[x][1], 1.5)) ni[sx] = 0;
            else if (rv[x] <= kOffRefuteResid) no[sx] = 0;                  // independent mover
        }
    }
    dIn = expandDistance(distanceToZero(notIn), flow.size());
    dOut = expandDistance(distanceToZero(notOut), flow.size());
}

// rawFlow / offMask : raw flow of this direction and its unverifiable pixels
// oppFlow / oppValid: VERIFIED vectors of the opposite direction (a snapshot taken
//                     before that direction was itself recovered)
// pm / pmOpp        : plane models of this and of the opposite direction
// flow / valid      : this direction's verified vectors; accepted pixels are added
static void recoverFastMotion(const Mat& rawFlow, const Mat& offMask, const Mat& texOk,
                              const Mat& cur, const Mat& other,
                              const Mat& oppFlow, const Mat& oppValid,
                              const PlaneMotion& pm, const PlaneMotion& pmOpp,
                              float maxLen, Mat& flow, Mat& valid, Mat& touched, int* accepted) {
    if (accepted) *accepted = 0;
    if (!pm.ok) return;

    // Where nothing contradicts the plane and verified plane pixels are close by.
    // (Built from the vectors as they are now, before this pass adds any.)
    const float zoneRadius = kOffZoneRadiusFrac * static_cast<float>(std::max(flow.cols, flow.rows));
    const Mat zone = planeSupportZone(pm, flow, valid, zoneRadius);
    // ...but only where the nearest textured structure agrees with the plane: a flat static
    // panel (HUD, held item) is bounded by static edges that contradict it.
    Mat dIn, dOut;
    texturedStructureDistances(pm, flow, valid, texOk, flowResidual(cur, other, flow), staticResidual(cur, other), dIn, dOut);

    const double maxLen2 = static_cast<double>(maxLen) * static_cast<double>(maxLen);
    int nAcc = 0;

    for (int y = 0; y < flow.rows; ++y) {
        const uchar* off = offMask.ptr<uchar>(y);
        const uchar* zn = zone.ptr<uchar>(y);
        const float* di = dIn.ptr<float>(y);
        const float* dout = dOut.ptr<float>(y);
        const cv::Vec2f* raw = rawFlow.ptr<cv::Vec2f>(y);
        const cv::Vec2f* opp = oppFlow.ptr<cv::Vec2f>(y);
        const uchar* ov = oppValid.ptr<uchar>(y);
        cv::Vec2f* f = flow.ptr<cv::Vec2f>(y);
        uchar* v = valid.ptr<uchar>(y);

        for (int x = 0; x < flow.cols; ++x) {
            if (v[x]) continue;

            const float fx = static_cast<float>(x), fy = static_cast<float>(y);
            const bool haveOpp = ov[x] != 0;
            const bool isCand = off[x] != 0;

            double px = 0.0, py = 0.0;
            if (!planePredict(pm.H, fx, fy, px, py) || px * px + py * py > maxLen2) continue;
            const cv::Vec2f pred(static_cast<float>(px), static_cast<float>(py));

            // Is this pixel on the plane? Strong evidence: the measured opposite vector
            // agrees with the opposite plane model, and the prediction agrees with it.
            const bool onPlane = haveOpp && pmOpp.ok &&
                planeExplains(pmOpp, fx, fy, opp[x][0], opp[x][1], 1.5) &&
                oppositeAgrees(pred, opp[x], kOffLooseCos, kOffLooseRatioLo, kOffLooseRatioHi);

            bool take = false;
            cv::Vec2f out(0.0f, 0.0f);

            if (onPlane) {
                // keep the raw vector if the model explains it (it may carry finer detail), else the model's
                if (isCand && planeExplains(pm, fx, fy, raw[x][0], raw[x][1], 1.0)) out = raw[x];
                else out = pred;
                take = true;
            } else if (haveOpp) {
                // The opposite direction measured something here that the plane does not explain
                // (or that disagrees with the prediction). Only an unverifiable raw vector that
                // the opposite measurement vouches for may be kept; otherwise leave it alone.
                if (isCand) {
                    const cv::Vec2f r = raw[x];
                    if (planeExplains(pm, fx, fy, r[0], r[1], 1.0) &&
                        oppositeAgrees(r, opp[x], kOffLooseCos, kOffLooseRatioLo, kOffLooseRatioHi)) {
                        out = r; take = true;
                    } else if (oppositeAgrees(r, opp[x], kOffTightCos, kOffTightRatioLo, kOffTightRatioHi)) {
                        out = r; take = true;
                    }
                }
            } else if (pm.inlierFrac >= kOffTrustedInlierFrac && (isCand || (zn[x] && di[x] < dout[x]))) {
                // No measurement on either side, but a model that explains most of the picture,
                // and either an unverifiable raw vector or verified plane pixels close by.
                out = (isCand && planeExplains(pm, fx, fy, raw[x][0], raw[x][1], 1.0)) ? raw[x] : pred;
                take = true;
            }

            if (take) {
                f[x] = out;
                v[x] = 255;
                touched.at<uchar>(y, x) = 255;
                ++nAcc;
            }
        }
    }
    if (accepted) *accepted = nAcc;
}

// Perspective-aware cross-fill. crossFill() mirrors the measured vector of one
// direction into the other, which is only right for constant image-space velocity.
// Under fast forward motion the near ground ACCELERATES: |fwd| / |bwd| =
// (Z + dz) / (Z - dz), up to 2x and more at the bottom of the frame. So the mirrored
// vector is scaled by the ratio of the two plane models' predictions at that pixel
// (the models only supply the ratio; direction and size come from the measurement).
// Used for pixels where the measurement itself lies on its plane model; everything
// else is mirrored unscaled, exactly as before.
static void crossFillScaled(Mat& fwd, Mat& fwdValid, Mat& back, Mat& backValid,
                            const PlaneMotion& pmF, const PlaneMotion& pmB) {
    CV_Assert(fwd.size() == back.size());
    const bool models = pmF.ok && pmB.ok;
    constexpr float kMinRatio = 0.25f, kMaxRatio = 4.0f;

    for (int y = 0; y < fwd.rows; ++y) {
        cv::Vec2f* f = fwd.ptr<cv::Vec2f>(y);
        cv::Vec2f* b = back.ptr<cv::Vec2f>(y);
        uchar* fv = fwdValid.ptr<uchar>(y);
        uchar* bv = backValid.ptr<uchar>(y);

        for (int x = 0; x < fwd.cols; ++x) {
            const bool fOk = fv[x] != 0;
            const bool bOk = bv[x] != 0;
            if (fOk == bOk) continue;

            // src = the direction we have, dst = the one we fill
            const cv::Vec2f src = fOk ? f[x] : b[x];
            const PlaneMotion& pmSrc = fOk ? pmF : pmB;
            const PlaneMotion& pmDst = fOk ? pmB : pmF;
            float scale = 1.0f;

            if (models) {
                const float fx = static_cast<float>(x), fy = static_cast<float>(y);
                double sx, sy, dx, dy;
                if (planeExplains(pmSrc, fx, fy, src[0], src[1], 1.5) &&
                    planePredict(pmSrc.H, fx, fy, sx, sy) && planePredict(pmDst.H, fx, fy, dx, dy)) {
                    const double sm = std::sqrt(sx * sx + sy * sy);
                    const double dm = std::sqrt(dx * dx + dy * dy);
                    if (sm > 1.0 && dm > 1e-3)
                        scale = std::clamp(static_cast<float>(dm / sm), kMinRatio, kMaxRatio);
                }
            }

            const cv::Vec2f m(-src[0] * scale, -src[1] * scale);
            if (fOk) { b[x] = m; bv[x] = 255; }
            else     { f[x] = m; fv[x] = 255; }
        }
    }
}

// ---------------------------------------------------------------------------
// Static overlays (banners, text, translucent GUI)
// ---------------------------------------------------------------------------

static inline float smooth01(float x, float lo, float hi) {
    const float t = std::clamp((x - lo) / (hi - lo), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// Builds absolute sampling coordinates (x + fx, y + fy) for cv::remap.
static Mat flowToMap(const Mat& flow) {
    Mat map(flow.size(), CV_32FC2);
    for (int y = 0; y < flow.rows; ++y) {
        const cv::Vec2f* f = flow.ptr<cv::Vec2f>(y);
        cv::Vec2f* m = map.ptr<cv::Vec2f>(y);
        for (int x = 0; x < flow.cols; ++x) {
            const bool ok = std::isfinite(f[x][0]) && std::isfinite(f[x][1]);
            m[x] = cv::Vec2f(static_cast<float>(x) + (ok ? f[x][0] : 0.0f),
                             static_cast<float>(y) + (ok ? f[x][1] : 0.0f));
        }
    }
    return map;
}

// alpha (CV_32F, 0..1): how much a pixel is covered by something that does not
// move. 1 = opaque static content, 0 = nothing static on top, in between =
// translucent.
//
// fwd / back are the RAW full-resolution DIS flows (curr->next, curr->prev),
// not the consistency-filtered ones. A small logo is swallowed by the
// background motion, so its flow is "valid" and large: using flow to veto the
// overlay (the old behaviour) hid exactly the overlays that matter. Instead the
// flow is used as the *scene motion hypothesis*, and a pixel is an overlay when
// "stayed put" explains the three frames clearly better than "moved with the
// scene" (see the constants above).
static void buildOverlayAlpha(const Mat& prev, const Mat& curr, const Mat& next,
                              const Mat& fwd, const Mat& back,
                              const Mat& fwdValid, const Mat& backValid, Mat& alpha) {
    CV_Assert(prev.type() == CV_8UC1 && curr.type() == CV_8UC1 && next.type() == CV_8UC1);
    CV_Assert(fwdValid.type() == CV_8UC1 && backValid.type() == CV_8UC1);
    CV_Assert(fwd.type() == CV_32FC2 && back.type() == CV_32FC2);

    // prev / next warped onto curr by the scene flow.
    Mat warpPrev, warpNext;
    cv::remap(prev, warpPrev, flowToMap(back), cv::noArray(),
              cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    cv::remap(next, warpNext, flowToMap(fwd), cv::noArray(),
              cv::INTER_LINEAR, cv::BORDER_REPLICATE);

    Mat raw(curr.size(), CV_32F);
    cv::parallel_for_(cv::Range(0, curr.rows), [&](const cv::Range& rg) {
        for (int y = rg.start; y < rg.end; ++y) {
            const uchar* c  = curr.ptr<uchar>(y);
            const uchar* p  = prev.ptr<uchar>(y);
            const uchar* n  = next.ptr<uchar>(y);
            const uchar* wp = warpPrev.ptr<uchar>(y);
            const uchar* wn = warpNext.ptr<uchar>(y);
            const uchar* fv = fwdValid.ptr<uchar>(y);
            const uchar* bv = backValid.ptr<uchar>(y);
            float* a = raw.ptr<float>(y);
            for (int x = 0; x < curr.cols; ++x) {
                const int cc = c[x];
                const float z = static_cast<float>(std::max(std::abs(cc - p[x]),  std::abs(cc - n[x])));
                const float m = static_cast<float>(std::max(std::abs(cc - wp[x]), std::abs(cc - wn[x])));
                const float sum = z + m;
                const float evidence = smooth01(sum, 0.5f * kOvGate, kOvGate);
                const float ratio = z / (sum + 1e-3f);
                float score = (1.0f - smooth01(ratio, kOvRatioLo, kOvRatioHi)) * evidence;
                // Flow unreliable in both directions -> M is meaningless here.
                if (!fv[x] && !bv[x] && z > kOvUnreliableMaxZ) score = 0.0f;
                a[x] = score;
            }
        }
    });

    // Light cleanup. Kept small on purpose: every box / close / dilate step grows
    // the mask past the real GUI edge, and that growth is un-blurred scene.
    //   3x3 close (joins glyph strokes) -> single 3x3 smooth
    const Mat k3 = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
    Mat tmp;
    cv::morphologyEx(raw, tmp, cv::MORPH_CLOSE, k3);
    cv::boxFilter(tmp, alpha, -1, cv::Size(3, 3));

    // Hysteresis + speck removal: keep a connected region (alpha > kOvGrowAlpha)
    // only if it is big enough AND contains a pixel with alpha > kOvSeedAlpha.
    // Weak, seedless blobs (halos, failed flow on fast objects) are dropped.
    Mat bin, labels, stats, centroids;
    cv::compare(alpha, static_cast<double>(kOvGrowAlpha), bin, cv::CMP_GT);
    const int n = cv::connectedComponentsWithStats(bin, labels, stats, centroids, 8, CV_32S);
    if (n <= 1) {
        alpha.setTo(0.0f);
        return;
    }
    std::vector<float> peak(static_cast<size_t>(n), 0.0f);
    for (int y = 0; y < labels.rows; ++y) {
        const int* l = labels.ptr<int>(y);
        const float* a = alpha.ptr<float>(y);
        for (int x = 0; x < labels.cols; ++x)
            if (l[x] > 0 && a[x] > peak[static_cast<size_t>(l[x])]) peak[static_cast<size_t>(l[x])] = a[x];
    }
    std::vector<uchar> keep(static_cast<size_t>(n), 0);
    for (int i = 1; i < n; ++i) {
        if (stats.at<int>(i, cv::CC_STAT_AREA) >= kOverlayMinAreaPx &&
            peak[static_cast<size_t>(i)] >= kOvSeedAlpha) keep[i] = 255;
    }
    Mat keepMask(alpha.size(), CV_8UC1);
    for (int y = 0; y < keepMask.rows; ++y) {
        const int* l = labels.ptr<int>(y);
        uchar* k = keepMask.ptr<uchar>(y);
        for (int x = 0; x < keepMask.cols; ++x) k[x] = keep[static_cast<size_t>(l[x])];
    }
    cv::dilate(keepMask, keepMask, k3);   // keep only a 1px soft edge of surviving regions
    Mat dropMask;
    cv::compare(keepMask, 0, dropMask, cv::CMP_EQ);
    alpha.setTo(0.0f, dropMask);
}

// Throws away the flow wherever alpha > thr.
static void invalidateWhere(const Mat& alpha, float thr, Mat& flow, Mat& valid) {
    for (int y = 0; y < flow.rows; ++y) {
        const float* a = alpha.ptr<float>(y);
        cv::Vec2f* f = flow.ptr<cv::Vec2f>(y);
        uchar* v = valid.ptr<uchar>(y);
        for (int x = 0; x < flow.cols; ++x) {
            if (a[x] > thr) {
                v[x] = 0;
                f[x] = cv::Vec2f(0.0f, 0.0f);
            }
        }
    }
}

// Blur strength follows how much of the pixel is NOT covered by the overlay:
// opaque overlay -> vector 0 (text stays sharp), translucent -> partial blur.
static void scaleByOpacity(const Mat& alpha, Mat& flow) {
    for (int y = 0; y < flow.rows; ++y) {
        const float* a = alpha.ptr<float>(y);
        cv::Vec2f* f = flow.ptr<cv::Vec2f>(y);
        for (int x = 0; x < flow.cols; ++x) {
            // Sharpened ramp: a faint 0.3 score no longer eats 30% of the blur.
            f[x] *= (1.0f - smooth01(a[x], kOvEdgeLo, kOvEdgeHi));
        }
    }
}

// Smooth interpolation of the rejected pixels inside `region` from all valid
// pixels (push-pull pyramid): works over any distance, so it can cross a banner
// that covers half the screen, unlike the nearest-pixel fill.
// Entries of `flow` where valid == 0 must be (0, 0).
static void pushPullFill(Mat& flow, Mat& valid, const Mat& region) {
    if (cv::countNonZero(valid) == 0) return;

    std::vector<Mat> fl, wt;   // premultiplied flow (flow * weight) and weight
    {
        Mat w0;
        valid.convertTo(w0, CV_32F, 1.0 / 255.0);
        Mat f0(flow.size(), CV_32FC2);
        for (int y = 0; y < flow.rows; ++y) {
            const cv::Vec2f* f = flow.ptr<cv::Vec2f>(y);
            const float* w = w0.ptr<float>(y);
            cv::Vec2f* o = f0.ptr<cv::Vec2f>(y);
            for (int x = 0; x < flow.cols; ++x) o[x] = f[x] * w[x];
        }
        fl.push_back(f0);
        wt.push_back(w0);
    }

    while (std::min(fl.back().rows, fl.back().cols) > 4 && fl.size() < 14) {
        const cv::Size sz((fl.back().cols + 1) / 2, (fl.back().rows + 1) / 2);
        Mat fd, wd;
        cv::resize(fl.back(), fd, sz, 0, 0, cv::INTER_AREA);
        cv::resize(wt.back(), wd, sz, 0, 0, cv::INTER_AREA);
        fl.push_back(fd);
        wt.push_back(wd);
    }

    Mat accF = fl.back();
    Mat accW = wt.back();
    for (int l = static_cast<int>(fl.size()) - 2; l >= 0; --l) {
        Mat upF, upW;
        cv::resize(accF, upF, fl[l].size(), 0, 0, cv::INTER_LINEAR);
        cv::resize(accW, upW, wt[l].size(), 0, 0, cv::INTER_LINEAR);

        Mat nF(fl[l].size(), CV_32FC2), nW(wt[l].size(), CV_32F);
        for (int y = 0; y < nF.rows; ++y) {
            const cv::Vec2f* of = fl[l].ptr<cv::Vec2f>(y);
            const float* ow = wt[l].ptr<float>(y);
            const cv::Vec2f* uf = upF.ptr<cv::Vec2f>(y);
            const float* uw = upW.ptr<float>(y);
            cv::Vec2f* rf = nF.ptr<cv::Vec2f>(y);
            float* rw = nW.ptr<float>(y);
            for (int x = 0; x < nF.cols; ++x) {
                const float inv = 1.0f - std::min(1.0f, ow[x]);
                rf[x] = of[x] + uf[x] * inv;
                rw[x] = ow[x] + uw[x] * inv;
            }
        }
        accF = nF;
        accW = nW;
    }

    for (int y = 0; y < flow.rows; ++y) {
        cv::Vec2f* f = flow.ptr<cv::Vec2f>(y);
        uchar* v = valid.ptr<uchar>(y);
        const uchar* r = region.ptr<uchar>(y);
        const cv::Vec2f* af = accF.ptr<cv::Vec2f>(y);
        const float* aw = accW.ptr<float>(y);
        for (int x = 0; x < flow.cols; ++x) {
            if (v[x] || !r[x] || !(aw[x] > 1e-6f)) continue;
            f[x] = af[x] / aw[x];
            v[x] = 255;
        }
    }
}

// ---------------------------------------------------------------------------
// Scene cuts
// ---------------------------------------------------------------------------

// Fraction of kCutBlock x kCutBlock blocks of (a - b) whose mean absolute error, after
// removing the block's average offset, exceeds kCutBlockErr. a, b: CV_8UC1, same size.
static float unexplainedBlockFraction(const Mat& a, const Mat& b) {
    Mat a32, b32, d;
    a.convertTo(a32, CV_32F);
    b.convertTo(b32, CV_32F);
    cv::subtract(a32, b32, d);

    const cv::Size grid(std::max(1, a.cols / kCutBlock), std::max(1, a.rows / kCutBlock));
    Mat dc, dcUp, ad, mad, bad;
    cv::resize(d, dc, grid, 0, 0, cv::INTER_AREA);           // per-block offset
    cv::resize(dc, dcUp, d.size(), 0, 0, cv::INTER_NEAREST);
    cv::absdiff(d, dcUp, ad);
    cv::resize(ad, mad, grid, 0, 0, cv::INTER_AREA);         // per-block mean abs error
    cv::compare(mad, static_cast<double>(kCutBlockErr), bad, cv::CMP_GT);
    return static_cast<float>(cv::countNonZero(bad)) / static_cast<float>(grid.area());
}

// True if `other` is a different shot than `curr`. `flow` is curr -> other at the
// resolution of the (CV_8UC1) frames.
static bool detectSceneCut(const Mat& curr, const Mat& other, const Mat& flow) {
    if (!kUseCutDetection) return false;
    if (curr.cols < 2 * kCutBlock || curr.rows < 2 * kCutBlock) return false;
    Mat warped;
    cv::remap(other, warped, flowToMap(flow), cv::noArray(), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    const float moving = unexplainedBlockFraction(curr, warped);
    const float still  = moving >= kCutMovingFrac ? unexplainedBlockFraction(curr, other) : 0.0f;
    return moving >= kCutMovingFrac && still >= kCutStillFrac;
}

// ---------------------------------------------------------------------------
// Fast movers (block matching)
// ---------------------------------------------------------------------------

// DIS is coarse-to-fine: an object that is small compared with how far it moves
// (a thrown ball, a bird, a hand swinging past) vanishes at the coarse levels and
// ends up with a zero vector. Such an object shows up as pixels that differ from
// BOTH neighbouring frames and that the DIS vector explains in neither direction.
// This finds those blobs, searches for each one in the neighbouring frames, and
// writes the vector where it clearly beats DIS.
//
// Under roughly constant velocity the blob must be found at +d in the next frame
// AND at -d in the previous one. Both frames are searched at once and their
// matching errors are added, which removes the ambiguity of repeating textures
// (grass, gravel, tiles) where either frame alone has many equally good positions.
// If that joint test fails (accelerating object, object missing in one frame) each
// frame is searched on its own, with a stricter ambiguity test.
//
//   curr, prev, next : full-resolution gray frames
//   disFwd, disBack  : raw full-resolution DIS flows curr -> next / curr -> prev
//   alpha            : overlay alpha (may be empty). The overlay detector judges with the RAW
//                      flow, which is garbage on exactly these objects, so it can mistake part of
//                      a fast ball for a static logo. A pixel that a verified match moves is not
//                      static: its alpha is cleared here.
// ---------------------------------------------------------------------------
// Masked SSD template search with shared spectra
// ---------------------------------------------------------------------------
// cv::matchTemplate(TM_SQDIFF, mask) transforms the whole search image again for every call.
// recoverMovers searches the same two images once per object, so here the spectra of the
// image and of image^2 are computed once, and the template's once per object (shared by the
// next and previous frame). Same quantity as TM_SQDIFF with a mask:
//   ssd(x, y) = sum m*I^2 - 2 sum m*T*I + sum (m*T)^2        (up to float rounding)
struct ImageSpectra {
    cv::Size size;      // image size
    cv::Size fft;       // padded transform size
    Mat f1, f2;         // spectra of I and I^2 (CCS packed)
    bool ready = false;
    void build(const Mat& u8) {
        size = u8.size();
        fft = cv::Size(cv::getOptimalDFTSize(size.width), cv::getOptimalDFTSize(size.height));
        Mat I, I2, pI = Mat::zeros(fft, CV_32F), pI2 = Mat::zeros(fft, CV_32F);
        u8.convertTo(I, CV_32F);
        cv::multiply(I, I, I2);
        I.copyTo(pI(cv::Rect(0, 0, size.width, size.height)));
        I2.copyTo(pI2(cv::Rect(0, 0, size.width, size.height)));
        cv::dft(pI, f1);
        cv::dft(pI2, f2);
        ready = true;
    }
};

struct TemplateSpectra {
    cv::Size size;
    Mat ft, fm;         // spectra of mask*T and of mask
    double sumT2 = 0.0; // sum (mask*T)^2
    void build(const Mat& tplU8, const Mat& mask01u8, cv::Size fft) {
        size = tplU8.size();
        Mat T, M, TM;
        tplU8.convertTo(T, CV_32F);
        mask01u8.convertTo(M, CV_32F, 1.0 / 255.0);
        cv::multiply(T, M, TM);
        sumT2 = cv::sum(TM.mul(TM))[0];
        Mat pT = Mat::zeros(fft, CV_32F), pM = Mat::zeros(fft, CV_32F);
        TM.copyTo(pT(cv::Rect(0, 0, size.width, size.height)));
        M.copyTo(pM(cv::Rect(0, 0, size.width, size.height)));
        cv::dft(pT, ft);
        cv::dft(pM, fm);
    }
};

// res(y, x) = masked SSD of the template placed with its top-left at (x, y) of the image,
// for every position where it lies completely inside (size (W - tw + 1) x (H - th + 1)).
static void maskedSsd(const ImageSpectra& img, const TemplateSpectra& tpl, Mat& res) {
    Mat a, b;
    cv::mulSpectrums(img.f1, tpl.ft, a, 0, true);
    cv::mulSpectrums(img.f2, tpl.fm, b, 0, true);
    cv::addWeighted(a, -2.0, b, 1.0, 0.0, a);
    Mat full;
    cv::dft(a, full, cv::DFT_INVERSE | cv::DFT_SCALE | cv::DFT_REAL_OUTPUT);
    res = full(cv::Rect(0, 0, img.size.width - tpl.size.width + 1,
                              img.size.height - tpl.size.height + 1)).clone();
    res += static_cast<float>(tpl.sumT2);
}

static void recoverMovers(const Mat& curr, const Mat& prev, const Mat& next,
                          const Mat& disFwd, const Mat& disBack, Mat& alpha,
                          Mat& fwd, Mat& fwdValid, Mat& back, Mat& backValid) {
    const int W = curr.cols;
    const int H = curr.rows;
    if (W < 64 || H < 64) return;
    const Mat k3 = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
    const Mat k5 = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5));
    const Mat k9 = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(9, 9));

    // Evidence of a mover: differs from both neighbours, and DIS explains neither.
    Mat warpN, warpP, errN, errP, chgN, chgP;
    cv::remap(next, warpN, flowToMap(disFwd),  cv::noArray(), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    cv::remap(prev, warpP, flowToMap(disBack), cv::noArray(), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    cv::absdiff(curr, warpN, errN);
    cv::absdiff(curr, warpP, errP);
    cv::absdiff(curr, next, chgN);
    cv::absdiff(curr, prev, chgP);

    Mat ev, t1, t2;
    cv::compare(chgN, kLmDiff, ev, cv::CMP_GT);
    cv::compare(chgP, kLmDiff, t1, cv::CMP_GT);
    cv::bitwise_and(ev, t1, ev);
    cv::compare(errN, kLmDiff, t1, cv::CMP_GT);
    cv::compare(errP, kLmDiff, t2, cv::CMP_GT);
    cv::bitwise_or(t1, t2, t1);
    cv::bitwise_and(ev, t1, ev);
    if (!alpha.empty()) {
        cv::compare(alpha, static_cast<double>(kLmEvidenceMaxAlpha), t1, cv::CMP_GT);
        ev.setTo(0, t1);                                // certainly a static overlay
    }
    cv::morphologyEx(ev, ev, cv::MORPH_OPEN, k3);
    if (cv::countNonZero(ev) < kLmMinArea) return;      // nothing to fix: cheap exit
    cv::morphologyEx(ev, ev, cv::MORPH_CLOSE, k9);      // the crescents of one object become one blob

    Mat labels, stats, centroids;
    const int n = cv::connectedComponentsWithStats(ev, labels, stats, centroids, 8, CV_32S);
    struct Blob { int area, label; cv::Rect box; };
    std::vector<Blob> blobs;
    const int maxArea = W * H / 5;                      // bigger than this is not "an object"
    for (int i = 1; i < n; ++i) {
        const int area = stats.at<int>(i, cv::CC_STAT_AREA);
        if (area < kLmMinArea || area > maxArea) continue;
        blobs.push_back({ area, i, cv::Rect(
            stats.at<int>(i, cv::CC_STAT_LEFT),  stats.at<int>(i, cv::CC_STAT_TOP),
            stats.at<int>(i, cv::CC_STAT_WIDTH), stats.at<int>(i, cv::CC_STAT_HEIGHT)) });
    }
    std::sort(blobs.begin(), blobs.end(), [](const Blob& a, const Blob& b) { return a.area > b.area; });
    if (blobs.size() > static_cast<size_t>(kLmMaxBlobs)) blobs.resize(kLmMaxBlobs);
    if (blobs.empty()) return;

    // The coarse search runs at half resolution.
    Mat currH, nextH, prevH;
    cv::resize(curr, currH, cv::Size(W / 2, H / 2), 0, 0, cv::INTER_AREA);
    cv::resize(next, nextH, cv::Size(W / 2, H / 2), 0, 0, cv::INTER_AREA);
    cv::resize(prev, prevH, cv::Size(W / 2, H / 2), 0, 0, cv::INTER_AREA);
    const int R = std::max(8, static_cast<int>(kLmSearchFrac * static_cast<float>(std::max(W, H))) / 2);
    constexpr float kInf = 1e30f;
    ImageSpectra specN, specP;      // built once there is at least one object to search for

    // Lowest value of `cost` and the lowest one outside a 17x17 window around it.
    auto bestOf = [](const Mat& cost, int& bx, int& by, float& best, float& second) {
        best = kInf; bx = by = 0;
        for (int y = 0; y < cost.rows; ++y) {
            const float* c = cost.ptr<float>(y);
            for (int x = 0; x < cost.cols; ++x)
                if (c[x] < best) { best = c[x]; bx = x; by = y; }
        }
        second = kInf;
        for (int y = 0; y < cost.rows; ++y) {
            const float* c = cost.ptr<float>(y);
            for (int x = 0; x < cost.cols; ++x)
                if ((std::abs(x - bx) > 8 || std::abs(y - by) > 8) && c[x] < second) second = c[x];
        }
    };

    // Writes `d` (full-res displacement into `other`) over the WHOLE object that the matched
    // blob belongs to. The blob itself only holds the high-contrast part of the object
    // (its leading / trailing crescents); the rest (low-contrast parts, the area that
    // overlaps its own previous / next position) is explained about equally well by "stays
    // put" and by the true motion, so a per-pixel test cannot decide it. Instead the object
    // is grown from the blob over the pixels that d explains clearly better than both "no
    // motion" and DIS, then closed and hole-filled.
    auto growAndWrite = [&](const cv::Rect& roi, const Mat& seed, const Mat& other,
                            const Mat& errOld, int dx, int dy, Mat& flow, Mat& valid) {
        const cv::Rect win = cv::Rect(roi.x - kLmGrowPx, roi.y - kLmGrowPx,
                                      roi.width + 2 * kLmGrowPx, roi.height + 2 * kLmGrowPx) & cv::Rect(0, 0, W, H);
        if (win.width < 8 || win.height < 8) return;

        Mat e(win.size(), CV_32F), z(win.size(), CV_32F), o(win.size(), CV_32F);
        for (int y = 0; y < win.height; ++y) {
            const int gy = win.y + y;
            const uchar* cr = curr.ptr<uchar>(gy) + win.x;
            const uchar* ot = other.ptr<uchar>(gy) + win.x;
            const uchar* eo = errOld.ptr<uchar>(gy) + win.x;
            float* ep = e.ptr<float>(y);
            float* zp = z.ptr<float>(y);
            float* op = o.ptr<float>(y);
            const int sy = gy + dy;
            for (int x = 0; x < win.width; ++x) {
                const int sx = win.x + x + dx;
                ep[x] = (sx >= 0 && sx < W && sy >= 0 && sy < H)
                            ? static_cast<float>(std::abs(static_cast<int>(cr[x]) - static_cast<int>(other.at<uchar>(sy, sx))))
                            : 255.0f;
                zp[x] = static_cast<float>(std::abs(static_cast<int>(cr[x]) - static_cast<int>(ot[x])));
                op[x] = static_cast<float>(eo[x]);
            }
        }
        // The match error is judged locally (5x5); "stays put" and "DIS" over a larger
        // neighbourhood (9x9), so a few pixels whose gray value happens to equal the
        // background's cannot punch holes into the object.
        cv::boxFilter(e, e, -1, cv::Size(5, 5));
        cv::boxFilter(z, z, -1, cv::Size(9, 9));
        cv::boxFilter(o, o, -1, cv::Size(9, 9));

        Mat seedW = Mat::zeros(win.size(), CV_8UC1);
        seed.copyTo(seedW(cv::Rect(roi.x - win.x, roi.y - win.y, roi.width, roi.height)));

        Mat cand(win.size(), CV_8UC1, cv::Scalar(0));
        Mat strong = Mat::zeros(win.size(), CV_8UC1);   // d beats "stays put" AND DIS here
        for (int y = 0; y < win.height; ++y) {
            const float* ep = e.ptr<float>(y);
            const float* zp = z.ptr<float>(y);
            const float* op = o.ptr<float>(y);
            const uchar* sp = seedW.ptr<uchar>(y);
            uchar* cp = cand.ptr<uchar>(y);
            uchar* st = strong.ptr<uchar>(y);
            for (int x = 0; x < win.width; ++x) {
                if (!(ep[x] < kLmMaxErr)) continue;
                const bool better = ep[x] + 1.0f < std::min(zp[x], op[x]);
                if (sp[x] || better) cp[x] = 255;
                if (better) st[x] = 255;
            }
        }
        // Only what is connected to the matched blob belongs to the object.
        Mat lab;
        const int nl = cv::connectedComponents(cand, lab, 8, CV_32S);
        std::vector<uchar> keep(static_cast<size_t>(nl), 0);
        for (int y = 0; y < win.height; ++y) {
            const int* lp = lab.ptr<int>(y);
            const uchar* sp = seedW.ptr<uchar>(y);
            for (int x = 0; x < win.width; ++x)
                if (sp[x] && lp[x] > 0) keep[lp[x]] = 1;
        }
        Mat obj = Mat::zeros(win.size(), CV_8UC1);
        for (int y = 0; y < win.height; ++y) {
            const int* lp = lab.ptr<int>(y);
            uchar* op2 = obj.ptr<uchar>(y);
            for (int x = 0; x < win.width; ++x)
                if (lp[x] > 0 && keep[lp[x]]) op2[x] = 255;
        }
        cv::morphologyEx(obj, obj, cv::MORPH_CLOSE, k9);
        {
            Mat tmp = obj.clone();
            std::vector<std::vector<cv::Point>> contours;
            cv::findContours(tmp, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
            cv::drawContours(obj, contours, -1, cv::Scalar(255), cv::FILLED);
        }
        for (int y = 0; y < win.height; ++y) {
            const uchar* op2 = obj.ptr<uchar>(y);
            const uchar* st = strong.ptr<uchar>(y);
            cv::Vec2f* f = flow.ptr<cv::Vec2f>(win.y + y) + win.x;
            uchar* v = valid.ptr<uchar>(win.y + y) + win.x;
            float* a = alpha.empty() ? nullptr : alpha.ptr<float>(win.y + y) + win.x;
            for (int x = 0; x < win.width; ++x) {
                if (!op2[x]) continue;
                if (a && a[x] > kOverlayInvalidAlpha && !st[x]) continue;   // weak evidence cannot beat an overlay
                f[x] = cv::Vec2f(static_cast<float>(dx), static_cast<float>(dy));
                v[x] = 255;
                if (a) a[x] = 0.0f;                                         // it moves: not a static overlay
            }
        }
    };

    // Per object: (0) cheap serial set-up, (1) the expensive search, which only reads the images
    // and runs for all objects in parallel, (2) refine + write, serial and in the original object
    // order (writes of one object can change what the next one sees). Same result as doing the
    // three steps object by object.
    struct Candidate {
        int x0, y0, x1, y1;
        cv::Rect roi, half;
        Mat mask, tpl, maskH;
        int count = 0;
        bool ok = false;                       // search finished with both neighbours available
        int dN[2] = { 0, 0 }, dP[2] = { 0, 0 };
        bool foundN = false, foundP = false;
    };
    std::vector<Candidate> cands;
    cands.reserve(blobs.size());

    for (const Blob& blob : blobs) {
        Candidate c;
        c.x0 = std::max(0, blob.box.x - 6) & ~1;
        c.y0 = std::max(0, blob.box.y - 6) & ~1;
        c.x1 = std::min(W, blob.box.x + blob.box.width + 6);
        c.y1 = std::min(H, blob.box.y + blob.box.height + 6);
        c.roi = cv::Rect(c.x0, c.y0, c.x1 - c.x0, c.y1 - c.y0);

        // The object: its blob, grown to include its edges and with holes filled
        // (the part that overlaps its own previous / next position is not "changed").
        Mat mask;
        cv::compare(labels(c.roi), blob.label, mask, cv::CMP_EQ);
        cv::dilate(mask, mask, k5);
        {
            Mat tmp = mask.clone();
            std::vector<std::vector<cv::Point>> contours;
            cv::findContours(tmp, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
            cv::drawContours(mask, contours, -1, cv::Scalar(255), cv::FILLED);
        }
        const Mat tpl = curr(c.roi);

        cv::Scalar mean, stddev;
        cv::meanStdDev(tpl, mean, stddev, mask);
        if (stddev[0] < kLmMinStd) continue;            // flat: cannot be located

        c.half = cv::Rect(c.x0 / 2, c.y0 / 2, c.roi.width / 2, c.roi.height / 2);
        if (c.half.width < 4 || c.half.height < 4) continue;
        Mat maskH;
        cv::resize(mask, maskH, c.half.size(), 0, 0, cv::INTER_NEAREST);
        c.count = cv::countNonZero(maskH);
        if (c.count < 16) continue;

        c.mask = mask;
        c.tpl = tpl;
        c.maskH = maskH;
        cands.push_back(std::move(c));
    }
    if (cands.empty()) return;

    specN.build(nextH);                                  // shared by all objects (read-only below)
    specP.build(prevH);

    // cost[(dy + R), (dx + R)] = mean squared error of the template placed at displacement
    // (dx, dy) (half-res px) in the other frame, plus a tiny length penalty so the shortest of
    // equally good positions wins (e.g. along a straight line).
    auto searchBlob = [&](Candidate& c) {
        const cv::Rect half = c.half;
        const int count = c.count;
        TemplateSpectra tplSpec;
        bool tplReady = false;
        auto searchCost = [&](const Mat& otherH, const ImageSpectra& spec, Mat& cost) -> bool {
            const int sx0 = std::max(0, half.x - R);
            const int sy0 = std::max(0, half.y - R);
            const int sx1 = std::min(otherH.cols, half.x + half.width + R);
            const int sy1 = std::min(otherH.rows, half.y + half.height + R);
            if (sx1 - sx0 < half.width || sy1 - sy0 < half.height) return false;
            if (!tplReady) { tplSpec.build(currH(half), c.maskH, spec.fft); tplReady = true; }
            Mat res;
            maskedSsd(spec, tplSpec, res);       // over the whole image; the window is cut below
            cost = Mat(2 * R + 1, 2 * R + 1, CV_32F, cv::Scalar(kInf));
            const int yEnd = sy1 - half.height, xEnd = sx1 - half.width;   // last valid top-left
            for (int y = sy0; y <= yEnd; ++y) {
                const float* r = res.ptr<float>(y);
                const int dy = y - half.y;
                if (dy < -R || dy > R) continue;
                float* cp = cost.ptr<float>(dy + R);
                for (int x = sx0; x <= xEnd; ++x) {
                    const int dx = x - half.x;
                    if (dx < -R || dx > R) continue;
                    cp[dx + R] = std::max(r[x], 0.0f) / static_cast<float>(count) +
                                 0.05f * std::sqrt(static_cast<float>(dx * dx + dy * dy));
                }
            }
            return true;
        };

        Mat costN, costP;
        const bool haveN = searchCost(nextH, specN, costN);
        const bool haveP = searchCost(prevH, specP, costP);
        if (!haveN || !haveP) return;                   // object at the frame edge: leave it to DIS
        c.ok = true;

        // 1) Joint search: next at +d, previous at -d.
        {
            Mat joint(costN.size(), CV_32F);            // joint(d) = costN(d) + costP(-d)
            const int last = 2 * R;
            for (int y = 0; y <= last; ++y) {
                const float* a = costN.ptr<float>(y);
                const float* b = costP.ptr<float>(last - y);
                float* j = joint.ptr<float>(y);
                for (int x = 0; x <= last; ++x) j[x] = a[x] + b[last - x];
            }
            int bx, by; float best, second;
            bestOf(joint, bx, by, best, second);
            if (best < 2.0f * kLmMaxMse && !(second < 1.5f * best + 120.0f)) {
                c.dN[0] = 2 * (bx - R);  c.dN[1] = 2 * (by - R);
                c.dP[0] = -c.dN[0];      c.dP[1] = -c.dN[1];
                c.foundN = c.foundP = true;
            }
        }
        // 2) Otherwise each frame on its own (stricter: a single frame is more ambiguous).
        if (!c.foundN || !c.foundP) {
            int bx, by; float best, second;
            if (!c.foundN) {
                bestOf(costN, bx, by, best, second);
                if (best < kLmMaxMse && !(second < 1.5f * best + 60.0f)) {
                    c.dN[0] = 2 * (bx - R); c.dN[1] = 2 * (by - R); c.foundN = true;
                }
            }
            if (!c.foundP) {
                bestOf(costP, bx, by, best, second);
                if (best < kLmMaxMse && !(second < 1.5f * best + 60.0f)) {
                    c.dP[0] = 2 * (bx - R); c.dP[1] = 2 * (by - R); c.foundP = true;
                }
            }
        }
    };

    const int nc = static_cast<int>(cands.size());
    cv::parallel_for_(cv::Range(0, nc), [&](const cv::Range& r) {
        for (int i = r.start; i < r.end; ++i) searchBlob(cands[static_cast<size_t>(i)]);
    }, static_cast<double>(nc));                         // one stripe per object

    // Refine at full resolution around the coarse guess (wider for longer vectors: the joint
    // search assumed constant velocity) and write the result.
    for (const Candidate& c : cands) {
        if (!c.ok) continue;
        auto refineAndAccept = [&](const Mat& other, const Mat& errOld, int gx, int gy,
                                   Mat& flow, Mat& valid) {
            const int len2 = gx * gx + gy * gy;
            const int rr = std::clamp(2 + static_cast<int>(0.10f * std::sqrt(static_cast<float>(len2))), 2, 8);
            const int side = 2 * rr + 1;
            std::vector<double> sads(static_cast<size_t>(side) * side, -1.0);   // -1: not testable
            cv::parallel_for_(cv::Range(0, side), [&](const cv::Range& rows) {
                for (int iy = rows.start; iy < rows.end; ++iy) {
                    const int dy = gy - rr + iy;
                    for (int ix = 0; ix < side; ++ix) {
                        const int dx = gx - rr + ix;
                        if (c.x0 + dx < 0 || c.y0 + dy < 0 || c.x1 + dx > W || c.y1 + dy > H) continue;
                        sads[static_cast<size_t>(iy) * side + ix] =
                            cv::norm(c.tpl, other(c.roi + cv::Point(dx, dy)), cv::NORM_L1, c.mask);
                    }
                }
            });
            double bestSad = -1.0;
            int bx = 0, by = 0;
            for (int iy = 0; iy < side; ++iy) {          // same scan order and tie-break as before
                for (int ix = 0; ix < side; ++ix) {
                    const double sad = sads[static_cast<size_t>(iy) * side + ix];
                    if (sad < 0.0) continue;
                    if (bestSad < 0.0 || sad < bestSad) { bestSad = sad; bx = gx - rr + ix; by = gy - rr + iy; }
                }
            }
            if (bestSad < 0.0 || bx * bx + by * by < 64) return;   // DIS is fine below 8 px
            growAndWrite(c.roi, c.mask, other, errOld, bx, by, flow, valid);
        };
        if (c.foundN) refineAndAccept(next, errN, c.dN[0], c.dN[1], fwd,  fwdValid);
        if (c.foundP) refineAndAccept(prev, errP, c.dP[0], c.dP[1], back, backValid);
    }
}

// ---------------------------------------------------------------------------
// Refill of guessed vectors
// ---------------------------------------------------------------------------

// The motions that occur over and over in the frame (background, a camera-tracked layer, a big
// moving object ...): peaks of the 2-D histogram of the measured vectors.
static std::vector<cv::Vec2f> findMotionModes(const Mat& flow, const Mat& measured, float* coverage) {
    const int W = flow.cols, H = flow.rows;
    const int range = std::max(16, static_cast<int>(0.35f * static_cast<float>(std::max(W, H))));
    const int half = static_cast<int>(static_cast<float>(range) / kRefillModeBin);
    const int nb = 2 * half + 1;
    Mat hist = Mat::zeros(nb, nb, CV_32F);
    for (int y = 1; y < H; y += 3) {
        const uchar* m = measured.ptr<uchar>(y);
        const cv::Vec2f* f = flow.ptr<cv::Vec2f>(y);
        for (int x = 1; x < W; x += 3) {
            if (!m[x]) continue;
            const int ix = cvRound(f[x][0] / kRefillModeBin) + half;
            const int iy = cvRound(f[x][1] / kRefillModeBin) + half;
            if (ix >= 0 && ix < nb && iy >= 0 && iy < nb) hist.at<float>(iy, ix) += 1.0f;
        }
    }
    cv::boxFilter(hist, hist, -1, cv::Size(3, 3), cv::Point(-1, -1), false);   // un-normalised: merge neighbouring bins
    std::vector<cv::Vec2f> modes;
    for (int i = 0; i < kRefillMaxModes; ++i) {
        double peak; cv::Point at;
        cv::minMaxLoc(hist, nullptr, &peak, nullptr, &at);
        if (peak < kRefillModeMin) break;
        modes.emplace_back(static_cast<float>(at.x - half) * kRefillModeBin, static_cast<float>(at.y - half) * kRefillModeBin);
        const cv::Rect kill(std::max(0, at.x - 2), std::max(0, at.y - 2),
                            std::min(nb, at.x + 3) - std::max(0, at.x - 2), std::min(nb, at.y + 3) - std::max(0, at.y - 2));
        hist(kill).setTo(0);
    }
    // A bin is 2 px wide, but on textured ground a vector that is 1 px off already mismatches
    // badly: refine every mode to the mean of the measured vectors that belong to it.
    for (cv::Vec2f& m : modes) {
        double sx = 0.0, sy = 0.0;
        int n = 0;
        for (int pass = 0; pass < 2; ++pass) {
            sx = sy = 0.0; n = 0;
            for (int y = 1; y < H; y += 3) {
                const uchar* mm = measured.ptr<uchar>(y);
                const cv::Vec2f* f = flow.ptr<cv::Vec2f>(y);
                for (int x = 1; x < W; x += 3) {
                    if (!mm[x]) continue;
                    if (std::fabs(f[x][0] - m[0]) <= 2.5f && std::fabs(f[x][1] - m[1]) <= 2.5f) { sx += f[x][0]; sy += f[x][1]; ++n; }
                }
            }
            if (n > 0) m = cv::Vec2f(static_cast<float>(sx / n), static_cast<float>(sy / n));
        }
    }
    // How much of the measured field do the modes explain? A scene made of a few layers: nearly
    // all of it. A continuous field (camera moving over a road, zoom, rotation): little, and
    // then "dominant motions" say nothing about the pixels in between.
    int total = 0, explained = 0;
    for (int y = 1; y < H; y += 3) {
        const uchar* mm = measured.ptr<uchar>(y);
        const cv::Vec2f* f = flow.ptr<cv::Vec2f>(y);
        for (int x = 1; x < W; x += 3) {
            if (!mm[x]) continue;
            ++total;
            for (const cv::Vec2f& m : modes)
                if (std::fabs(f[x][0] - m[0]) <= 2.5f && std::fabs(f[x][1] - m[1]) <= 2.5f) { ++explained; break; }
        }
    }
    if (coverage) *coverage = total > 0 ? static_cast<float>(explained) / static_cast<float>(total) : 0.0f;
    return modes;
}

// curr / other / opposite : full-resolution gray frames; `other` is the frame `flow` points into,
//                           `opposite` the one on the other side of curr (constant velocity)
// measured                : pixels whose vector was measured (not guessed); the only donors
// guessed                 : pixels that were rejected and then given a copied / mirrored vector
// alpha                   : overlay alpha (may be empty); overlay blocks are left alone
static void refillGuessed(const Mat& curr, const Mat& other, const Mat& opposite, const Mat& measured,
                          const Mat& guessed, const Mat& alpha, Mat& flow) {
    const int W = flow.cols;
    const int H = flow.rows;
    const int B = kRefillBlock;
    if (W < 8 * B || H < 8 * B) return;

    static const int kDir[8][2] = { {1,0}, {-1,0}, {0,1}, {0,-1}, {1,1}, {-1,-1}, {1,-1}, {-1,1} };
    static const int kRad[5] = { 8, 16, 32, 48, 72 };
    constexpr int kMaxCand = 6;

    // Mean abs difference between curr and `img` sampled at (x + sgn*vx, y + sgn*vy), 4x4 samples.
    auto sampleCost = [&](const Mat& img, int cx, int cy, float vx, float vy, float sgn) {
        float sum = 0.0f;
        for (int j = -3; j <= 3; j += 2) {
            for (int i = -3; i <= 3; i += 2) {
                const int px = std::clamp(cx + i, 0, W - 1);
                const int py = std::clamp(cy + j, 0, H - 1);
                const float fx = static_cast<float>(px) + sgn * vx;
                const float fy = static_cast<float>(py) + sgn * vy;
                float diff = 40.0f;                                          // outside: no evidence
                if (fx >= 0.0f && fy >= 0.0f && fx <= static_cast<float>(W - 1) && fy <= static_cast<float>(H - 1)) {
                    const int ix = std::min(static_cast<int>(fx), W - 2);
                    const int iy = std::min(static_cast<int>(fy), H - 2);
                    const float ax = fx - static_cast<float>(ix);
                    const float ay = fy - static_cast<float>(iy);
                    const uchar* p0 = img.ptr<uchar>(iy) + ix;
                    const uchar* p1 = img.ptr<uchar>(iy + 1) + ix;
                    const float o = (p0[0] * (1.0f - ax) + p0[1] * ax) * (1.0f - ay) +
                                    (p1[0] * (1.0f - ax) + p1[1] * ax) * ay;
                    diff = std::min(std::fabs(static_cast<float>(curr.at<uchar>(py, px)) - o), 40.0f);
                }
                sum += diff;
            }
        }
        return sum * (1.0f / 16.0f);
    };
    // A vector is judged by the better of the two frames: a pixel hidden in one of them
    // (occlusion) is still visible in the other.
    auto cost = [&](int cx, int cy, float vx, float vy) {
        return std::min(sampleCost(other, cx, cy, vx, vy, 1.0f), sampleCost(opposite, cx, cy, vx, vy, -1.0f));
    };

    float coverage = 0.0f;
    const std::vector<cv::Vec2f> modes = findMotionModes(flow, measured, &coverage);
    if (coverage < kRefillMinCoverage) return;          // not a layered scene: leave the guesses alone
    const int bw = (W + B - 1) / B;
    const int bh = (H + B - 1) / B;
    cv::parallel_for_(cv::Range(0, bh), [&](const cv::Range& range) {
        for (int by = range.start; by < range.end; ++by) {
            for (int bx = 0; bx < bw; ++bx) {
                const int x0 = bx * B, y0 = by * B;
                const int x1 = std::min(W, x0 + B), y1 = std::min(H, y0 + B);
                int nGuessed = 0, gx = -1, gy = -1;
                for (int y = y0; y < y1; ++y)
                    for (int x = x0; x < x1; ++x)
                        if (guessed.at<uchar>(y, x)) { if (gx < 0) { gx = x; gy = y; } ++nGuessed; }
                if (nGuessed < kRefillMinGuessed) continue;
                const int cx = x0 + B / 2, cy = y0 + B / 2;
                if (!alpha.empty() && alpha.at<float>(cy, cx) > 0.1f) continue;

                const cv::Vec2f def = flow.at<cv::Vec2f>(gy, gx);
                const float defCost = cost(cx, cy, def[0], def[1]);
                if (defCost < kRefillOkCost) continue;                       // the guess already explains it

                // Vectors measured around the block, grouped.
                cv::Vec2f cand[kMaxCand];
                int support[kMaxCand];
                int nc = 0;
                for (int ri = 0; ri < 5; ++ri) {
                    for (int di = 0; di < 8; ++di) {
                        const int sx = cx + kDir[di][0] * kRad[ri];
                        const int sy = cy + kDir[di][1] * kRad[ri];
                        if (sx < 0 || sy < 0 || sx >= W || sy >= H || !measured.at<uchar>(sy, sx)) continue;
                        const cv::Vec2f c = flow.at<cv::Vec2f>(sy, sx);
                        int k = 0;
                        for (; k < nc; ++k) {
                            const float tol = std::max(1.5f, 0.12f * (std::fabs(cand[k][0]) + std::fabs(cand[k][1])));
                            if (std::fabs(c[0] - cand[k][0]) + std::fabs(c[1] - cand[k][1]) <= tol) break;
                        }
                        if (k < nc) ++support[k];
                        else if (nc < kMaxCand) { cand[nc] = c; support[nc] = 1; ++nc; }
                    }
                }
                // Candidates: the frame-wide dominant motions, and vectors measured nearby that
                // at least two samples agree on (a lone odd vector proves nothing).
                cv::Vec2f bestV(0.0f, 0.0f);
                bool have = false;
                float bestCost = kRefillMaxCost;
                auto consider = [&](const cv::Vec2f& v) {
                    const float c = cost(cx, cy, v[0], v[1]);
                    if (c < bestCost) { bestCost = c; bestV = v; have = true; }
                };
                for (const cv::Vec2f& m : modes) consider(m);
                consider(cv::Vec2f(0.0f, 0.0f));
                for (int k = 0; k < nc; ++k)
                    if (support[k] >= kRefillMinSupport) consider(cand[k]);
                if (!have || !(bestCost < defCost - kRefillMargin) || !(bestCost < kRefillRel * defCost)) continue;

                for (int y = y0; y < y1; ++y)
                    for (int x = x0; x < x1; ++x)
                        if (guessed.at<uchar>(y, x)) flow.at<cv::Vec2f>(y, x) = bestV;
            }
        }
    });
}

// Large rotating motion leaves the field shattered: rejected pixels get guesses from
// different sources (mirror, neighbour, camera), patch by patch. Pixels that disagree
// with the median of their wider surroundings (taken at 1/4 size) are replaced by it.
static void removeOutlierPatches(Mat& flow, const Mat& measured) {
    Mat ch[2], med[2];
    cv::split(flow, ch);
    for (int c = 0; c < 2; ++c) {
        Mat small;
        cv::resize(ch[c], small, cv::Size(std::max(1, flow.cols / 4), std::max(1, flow.rows / 4)), 0, 0, cv::INTER_NEAREST);
        for (int i = 0; i < 4; ++i) cv::medianBlur(small, small, 5);
        cv::resize(small, med[c], flow.size(), 0, 0, cv::INTER_LINEAR);
    }
    // Pixels are independent, so rows run in parallel (row pointers instead of .at<> per pixel).
    cv::parallel_for_(cv::Range(0, flow.rows), [&](const cv::Range& rows) {
        for (int y = rows.start; y < rows.end; ++y) {
            cv::Vec2f* f = flow.ptr<cv::Vec2f>(y);
            const uchar* mr = measured.ptr<uchar>(y);
            const float* m0 = med[0].ptr<float>(y);
            const float* m1 = med[1].ptr<float>(y);
            for (int x = 0; x < flow.cols; ++x) {
                if (mr[x]) continue;                  // verified vectors (small fast objects) stay
                const cv::Vec2f m(m0[x], m1[x]);
                const float tol = std::max(3.0f, 0.25f * std::sqrt(m.dot(m)));
                const cv::Vec2f d = f[x] - m;
                if (d.dot(d) > tol * tol) f[x] = m;
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Edge-aware smoothing
// ---------------------------------------------------------------------------

// Smooths the *valid* vectors only (rows in parallel).
//  - Pixels still marked invalid stay (0, 0).
//  - Valid zero vectors (static pixels) take part in the average.
//  - Each pixel gets a ROBUST reference vector: the median of its 3x3 neighbours
//    that look like it in the guide image. Neighbours are weighted against that
//    reference, not against the pixel's own (possibly wrong) vector, so a single
//    outlier is pulled back to its surroundings instead of being kept.
//  - Neighbours whose vector differs a lot from the reference, or whose gray
//    value differs a lot from the centre's, get a low weight, so foreground and
//    background are not blended across edges.
//  - Fast pixels (> kFastSpeedPx) use a larger window.
//  - Isolated near-zero vectors (< kSkipSmoothPx, with static neighbours) are
//    copied as they are.
//  guide : full-resolution CV_8UC1 frame the flow belongs to.
static void smoothValidVectors(const Mat& in, const Mat& valid, const Mat& guide, Mat& out) {
    CV_Assert(in.type() == CV_32FC2 && valid.type() == CV_8UC1 && guide.type() == CV_8UC1);
    CV_Assert(in.size() == valid.size() && in.size() == guide.size());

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
    const float invG2 = 1.0f / (kGuideSigma * kGuideSigma);
    const int simThresh = static_cast<int>(2.0f * kGuideSigma);
    constexpr float kStaticNeighbourPx = 4.0f * kSkipSmoothPx;

    cv::parallel_for_(cv::Range(0, rows), [&](const cv::Range& rg) {
        for (int y = rg.start; y < rg.end; ++y) {
            const cv::Vec2f* inRow = in.ptr<cv::Vec2f>(y);
            const uchar* validRow = valid.ptr<uchar>(y);
            const uchar* gRow = guide.ptr<uchar>(y);
            cv::Vec2f* o = out.ptr<cv::Vec2f>(y);

            for (int x = 0; x < cols; ++x) {
                if (!validRow[x]) continue;

                const cv::Vec2f c = inRow[x];
                const float cLen = std::sqrt(c[0] * c[0] + c[1] * c[1]);

                if (cLen < kSkipSmoothPx) {
                    // Static pixel. Copy it, unless it sits inside moving
                    // pixels (then it is probably a hole and goes through the
                    // full path below).
                    bool isolated = true;
                    const int nx[4] = { x - 1, x + 1, x,     x     };
                    const int ny[4] = { y,     y,     y - 1, y + 1 };
                    for (int k = 0; k < 4 && isolated; ++k) {
                        if (nx[k] < 0 || nx[k] >= cols || ny[k] < 0 || ny[k] >= rows) continue;
                        if (!valid.at<uchar>(ny[k], nx[k])) continue;
                        const cv::Vec2f& nv = in.at<cv::Vec2f>(ny[k], nx[k]);
                        if (std::sqrt(nv[0] * nv[0] + nv[1] * nv[1]) > kStaticNeighbourPx)
                            isolated = false;
                    }
                    if (isolated) {
                        o[x] = c;
                        continue;
                    }
                }

                const int gc = gRow[x];

                // Robust reference: median of the 3x3 neighbours that match the
                // centre in the guide image (centre included).
                float mx[9], my[9];
                int n = 0;
                for (int ky = -1; ky <= 1; ++ky) {
                    const int yy = y + ky;
                    if (yy < 0 || yy >= rows) continue;
                    const cv::Vec2f* row = in.ptr<cv::Vec2f>(yy);
                    const uchar* vRow = valid.ptr<uchar>(yy);
                    const uchar* gr = guide.ptr<uchar>(yy);
                    for (int kx = -1; kx <= 1; ++kx) {
                        const int xx = x + kx;
                        if (xx < 0 || xx >= cols || !vRow[xx]) continue;
                        if (std::abs(static_cast<int>(gr[xx]) - gc) > simThresh) continue;
                        mx[n] = row[xx][0];
                        my[n] = row[xx][1];
                        ++n;
                    }
                }
                cv::Vec2f ref = c;
                if (n >= 3) {
                    std::nth_element(mx, mx + n / 2, mx + n);
                    std::nth_element(my, my + n / 2, my + n);
                    ref = cv::Vec2f(mx[n / 2], my[n / 2]);
                }
                const float refLen = std::sqrt(ref[0] * ref[0] + ref[1] * ref[1]);

                const bool fast = refLen > kFastSpeedPx;
                const int rad = fast ? kRadiusFast : kRadius;
                const int tabSize = 2 * rad + 1;
                const float* tab = fast ? tabFast : tabSlow;

                const float s = 0.15f * refLen + 1.0f;
                const float invS2 = 1.0f / (s * s);

                float sumX = 0.0f;
                float sumY = 0.0f;
                float weightSum = 0.0f;

                for (int ky = -rad; ky <= rad; ++ky) {
                    const int yy = y + ky;
                    if (yy < 0 || yy >= rows) continue;

                    const cv::Vec2f* row = in.ptr<cv::Vec2f>(yy);
                    const uchar* vRow = valid.ptr<uchar>(yy);
                    const uchar* gr = guide.ptr<uchar>(yy);

                    for (int kx = -rad; kx <= rad; ++kx) {
                        const int xx = x + kx;
                        if (xx < 0 || xx >= cols) continue;
                        if (!vRow[xx]) continue;

                        const cv::Vec2f v = row[xx];
                        const float dx = v[0] - ref[0];
                        const float dy = v[1] - ref[1];
                        const float dg = static_cast<float>(static_cast<int>(gr[xx]) - gc);

                        const float range = 1.0f / (1.0f + (dx * dx + dy * dy) * invS2);
                        const float guideW = 1.0f / (1.0f + dg * dg * invG2);
                        const float weight = tab[(ky + rad) * tabSize + (kx + rad)] * range * guideW;

                        sumX += v[0] * weight;
                        sumY += v[1] * weight;
                        weightSum += weight;
                    }
                }

                o[x] = (weightSum > 1e-6f)
                           ? cv::Vec2f(sumX / weightSum, sumY / weightSum)
                           : ref;
            }
        }
    });
}

// Smooth look: edge-aware smoothing + the look's low-pass, both at 1/kSmoothLookDown size.
// The look averages the field down by that factor and blurs it right after, so running the
// (expensive) per-pixel edge-aware filter at full resolution first only did work that the
// averaging threw away. Here the flow is averaged over its VALID pixels only, filtered at the
// small size, blurred and scaled back up: roughly kSmoothLookDown^2 times less work.
static void smoothValidVectorsLowRes(const Mat& in, const Mat& valid, const Mat& guide, Mat& out) {
    const cv::Size full = in.size();
    const cv::Size small(std::max(1, full.width / kSmoothLookDown), std::max(1, full.height / kSmoothLookDown));

    Mat masked = Mat::zeros(full, CV_32FC2);
    in.copyTo(masked, valid);                              // invalid vectors must not leak in
    Mat validF;
    valid.convertTo(validF, CV_32F, 1.0 / 255.0);

    Mat flowS, fracS, guideS, validS;
    cv::resize(masked, flowS, small, 0, 0, cv::INTER_AREA);
    cv::resize(validF, fracS, small, 0, 0, cv::INTER_AREA);
    cv::resize(guide,  guideS, small, 0, 0, cv::INTER_AREA);

    // Average over the valid pixels of each block; a block is valid if any of its pixels is.
    validS = fracS > 0.0f;                                 // CV_8U 0/255
    Mat chan[2];
    cv::split(flowS, chan);
    Mat denom;
    cv::max(fracS, 1e-6f, denom);
    cv::divide(chan[0], denom, chan[0]);
    cv::divide(chan[1], denom, chan[1]);
    cv::merge(chan, 2, flowS);

    Mat smoothedS;
    smoothValidVectors(flowS, validS, guideS, smoothedS);

    const double sigma = kSmoothLookSigmaFrac * std::max(full.width, full.height) / kSmoothLookDown;
    cv::GaussianBlur(smoothedS, smoothedS, cv::Size(0, 0), sigma);
    cv::resize(smoothedS, out, full, 0, 0, cv::INTER_LINEAR);
}

// ---------------------------------------------------------------------------
// JNI
// ---------------------------------------------------------------------------

// If you already have initEngine elsewhere, delete this one and make
// `disFlow` an `extern` declaration instead of defining it above.
// ---------------------------------------------------------------------------
// Fast-motion recovery, part 2: photometric arbitration
// ---------------------------------------------------------------------------

// Mean absolute difference (7x7) between `cur` and `other` sampled at x + flow(x).
// Pixels whose sample falls outside the frame get 0 ("unknown, do not refute").
static Mat flowResidual(const Mat& cur, const Mat& other, const Mat& flow) {
    Mat map = flowToMap(flow);
    Mat warped;
    cv::remap(other, warped, map, cv::noArray(), cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0));

    Mat diff8, diff32, res;
    cv::absdiff(cur, warped, diff8);
    diff8.convertTo(diff32, CV_32F);
    cv::boxFilter(diff32, res, -1, cv::Size(7, 7));

    const float maxX = static_cast<float>(flow.cols - 1);
    const float maxY = static_cast<float>(flow.rows - 1);
    for (int y = 0; y < res.rows; ++y) {
        const cv::Vec2f* m = map.ptr<cv::Vec2f>(y);
        float* r = res.ptr<float>(y);
        for (int x = 0; x < res.cols; ++x) {
            if (!(m[x][0] >= 0.0f && m[x][0] <= maxX && m[x][1] >= 0.0f && m[x][1] <= maxY)) r[x] = 0.0f;
        }
    }
    return res;
}

// Replaces verified vectors that are much slower than the plane model predicts,
// where verified plane pixels are close by, in two cases:
//  1. TEXTURED pixels the images refute. If the plane prediction lands inside the
//     frame it must also explain the images clearly better; if it lands outside the
//     frame it cannot be checked and the refuted vector is simply not believed.
//  2. FLAT pixels (no texture). The measured vector carries no information there (a
//     zero vector in a flat patch passes every check), yet the patch is swept by the
//     smear of the textured edges around it, so the plane decides, but only if the
//     nearest textured structure agrees with the plane. A flat static panel (HUD,
//     held item) is bounded by static edges that contradict it and stays untouched.
static void arbitrateWithPlane(const PlaneMotion& pm, const Mat& cur, const Mat& other, const Mat& texOk,
                               float maxLen, Mat& flow, Mat& valid, Mat& touched, int* changed) {
    if (changed) *changed = 0;
    if (!pm.ok) return;

    const float radius = kOffZoneRadiusFrac * static_cast<float>(std::max(flow.cols, flow.rows));

    // The plane's own prediction field (where it is usable).
    Mat predField(flow.size(), CV_32FC2, cv::Scalar(0, 0));
    const double maxLen2 = static_cast<double>(maxLen) * static_cast<double>(maxLen);
    for (int y = 0; y < flow.rows; ++y) {
        cv::Vec2f* pf = predField.ptr<cv::Vec2f>(y);
        for (int x = 0; x < flow.cols; ++x) {
            double px, py;
            if (planePredict(pm.H, static_cast<float>(x), static_cast<float>(y), px, py) &&
                px * px + py * py <= maxLen2) {
                pf[x] = cv::Vec2f(static_cast<float>(px), static_cast<float>(py));
            }
        }
    }
    const Mat resP = flowResidual(cur, other, predField);

    const float maxX = static_cast<float>(flow.cols - 1);
    const float maxY = static_cast<float>(flow.rows - 1);
    int n = 0;

    for (int pass = 0; pass < 2; ++pass) {          // pass 0: textured pixels, pass 1: flat pixels
        const Mat zone = planeSupportZone(pm, flow, valid, radius);
        Mat resV, dIn, dOut;
        if (pass == 0) resV = flowResidual(cur, other, flow);
        else texturedStructureDistances(pm, flow, valid, texOk, flowResidual(cur, other, flow), staticResidual(cur, other), dIn, dOut);

        for (int y = 0; y < flow.rows; ++y) {
            cv::Vec2f* f = flow.ptr<cv::Vec2f>(y);
            const uchar* v = valid.ptr<uchar>(y);
            const uchar* zn = zone.ptr<uchar>(y);
            const uchar* tx = texOk.ptr<uchar>(y);
            const cv::Vec2f* pf = predField.ptr<cv::Vec2f>(y);
            const float* rp = resP.ptr<float>(y);
            const float* rv = pass == 0 ? resV.ptr<float>(y) : nullptr;
            const float* di = pass == 1 ? dIn.ptr<float>(y) : nullptr;
            const float* dout = pass == 1 ? dOut.ptr<float>(y) : nullptr;

            for (int x = 0; x < flow.cols; ++x) {
                if (!v[x] || !zn[x]) continue;
                const float pm2 = pf[x][0] * pf[x][0] + pf[x][1] * pf[x][1];
                const float vm2 = f[x][0] * f[x][0] + f[x][1] * f[x][1];
                if (pm2 < kOffSlowMinPredPx * kOffSlowMinPredPx) continue;
                if (vm2 >= kOffSlowFrac * kOffSlowFrac * pm2) continue;   // not "much slower than predicted"

                if (pass == 0) {
                    if (!tx[x]) continue;
                    if (!(rv[x] > kOffRefuteResid)) continue;              // the images do not refute it
                    const float lx = static_cast<float>(x) + pf[x][0];
                    const float ly = static_cast<float>(y) + pf[x][1];
                    const bool lands = lx >= 0.0f && lx <= maxX && ly >= 0.0f && ly <= maxY;
                    if (lands && !(rp[x] < kOffPredBetter * rv[x])) continue;   // must explain it clearly better
                } else {
                    if (tx[x]) continue;
                    if (!(di[x] <= radius && di[x] < dout[x])) continue;   // nearest textured structure must agree with the plane
                }

                f[x] = pf[x];
                touched.at<uchar>(y, x) = 255;
                ++n;
            }
        }
    }
    if (changed) *changed = n;
}

extern "C" JNIEXPORT void JNICALL
Java_com_openvectorblur_NativeFlow_initEngine(JNIEnv* env, jobject) {
    try {
        std::lock_guard<std::mutex> lock(flowMutex);
        applyDisSettings();
        cache = FlowCache();   // settings may have changed: drop cached flows
    } catch (const std::exception& e) {
        throwJava(env, "java/lang/RuntimeException", e.what());
    }
}

// Switches overlay tracking / fine-detail mode. Cheap when nothing changed, so
// it is fine to call at the start of every export / preview.
extern "C" JNIEXPORT void JNICALL
Java_com_openvectorblur_NativeFlow_configure(JNIEnv* env, jobject,
                                             jboolean overlayTracking, jboolean fineDetail,
                                             jboolean largeMotion, jboolean fastMotion) {
    try {
        std::lock_guard<std::mutex> lock(flowMutex);
        const bool o = (overlayTracking == JNI_TRUE);
        const bool f = (fineDetail == JNI_TRUE);
        const bool l = (largeMotion == JNI_TRUE);
        const bool m = (fastMotion == JNI_TRUE);
        if (o == gOverlay && f == gFine && l == gLargeMotion && m == gFast) return;
        gLargeMotion = l;
        gOverlay = o;
        gFine = f;
        gFast = m;
        if (disFlow) applyDisSettings();   // otherwise initEngine will do it
        cache = FlowCache();               // flows depend on these settings
    } catch (const std::exception& e) {
        throwJava(env, "java/lang/RuntimeException", e.what());
    }
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_openvectorblur_NativeFlow_timingReport(JNIEnv* env, jobject) {
    std::string out;
    {
        std::lock_guard<std::mutex> lock(flowMutex);
        if (gStageCalls > 0) {
            double total = 0.0;
            for (int i = 0; i < S_COUNT; ++i) total += gStageMs[i];
            char buf[48];
            for (int i = 0; i < S_COUNT; ++i) {
                std::snprintf(buf, sizeof buf, "%s%s=%.0f", i ? " " : "", kStageName[i], gStageMs[i] / gStageCalls);
                out += buf;
            }
            std::snprintf(buf, sizeof buf, " | total=%.0f ms", total / gStageCalls);
            out += buf;
        }
        for (double& v : gStageMs) v = 0.0;
        gStageCalls = 0;
    }
    return env->NewStringUTF(out.c_str());
}

// Rec.601 luma of a bottom-up RGBA buffer (the same integer formula the decoder used in Kotlin).
extern "C" JNIEXPORT void JNICALL
Java_com_openvectorblur_NativeFlow_rgbaToGray(JNIEnv* env, jobject, jobject rgba, jbyteArray gray, jint pixels) {
    if (pixels <= 0) return;
    const jlong cap = env->GetDirectBufferCapacity(rgba);
    const uint8_t* src = static_cast<const uint8_t*>(env->GetDirectBufferAddress(rgba));
    if (!src || cap < static_cast<jlong>(pixels) * 4 || env->GetArrayLength(gray) < pixels) {
        throwJava(env, "java/lang/IllegalArgumentException", "rgbaToGray: bad buffers");
        return;
    }
    jbyte* dst = static_cast<jbyte*>(env->GetPrimitiveArrayCritical(gray, nullptr));
    if (!dst) return;
    for (jint i = 0; i < pixels; ++i) {
        const uint32_t r = src[4 * i], g = src[4 * i + 1], b = src[4 * i + 2];
        dst[i] = static_cast<jbyte>((77 * r + 150 * g + 29 * b) >> 8);
    }
    env->ReleasePrimitiveArrayCritical(gray, dst, 0);
}

// Size the engine works at for a video of fullW x fullH, and the size of the vectors it returns
// (the same). Automatic scaling needs Smooth look (the field is low-passed anyway) and is not
// used for Fine detail / Overlay tracking, which need pixel-accurate flow and edges.
// Caller holds flowMutex.
static void engineDimsFor(int fullW, int fullH, int& down, int& w, int& h) {
    down = gEngineDownMode;
    if (down == 0) {
        const int longSide = std::max(fullW, fullH);
        down = (gSmoothLook && !gFine && !gOverlay)
                   ? std::clamp((longSide + kEngineTargetLong / 2) / kEngineTargetLong, 1, 4)
                   : 1;
    }
    down = std::max(1, down);
    w = fullW;
    h = fullH;
    if (down > 1) {
        w = std::min(fullW, std::max(32, fullW / down));
        h = std::min(fullH, std::max(32, fullH / down));
    }
}

// Packed (width << 16) | height of the vectors computeBidirectionalVectors writes for a frame
// of this size with the current settings. Vectors are in pixels of THAT size.
extern "C" JNIEXPORT jint JNICALL
Java_com_openvectorblur_NativeFlow_flowSize(JNIEnv*, jobject, jint width, jint height) {
    std::lock_guard<std::mutex> lock(flowMutex);
    int down, w, h;
    engineDimsFor(width, height, down, w, h);
    return (static_cast<jint>(w) << 16) | static_cast<jint>(h);
}

extern "C" JNIEXPORT void JNICALL
Java_com_openvectorblur_NativeFlow_setEngineDownscale(JNIEnv*, jobject, jint factor) {
    std::lock_guard<std::mutex> lock(flowMutex);
    gEngineDownMode = std::clamp(static_cast<int>(factor), 0, 4);
}

extern "C" JNIEXPORT void JNICALL
Java_com_openvectorblur_NativeFlow_setSmoothVectors(JNIEnv*, jobject, jboolean on) {
    std::lock_guard<std::mutex> lock(flowMutex);
    gSmoothLook = (on == JNI_TRUE);   // applied after the cached raw flows: no cache reset
}

extern "C" JNIEXPORT void JNICALL
Java_com_openvectorblur_NativeFlow_computeBidirectionalVectors(
        JNIEnv* env, jobject,
        jbyteArray prevArr, jbyteArray currArr, jbyteArray nextArr,
        jint fullWidth, jint fullHeight, jfloat sensitivity, jfloatArray outArr) {

    if (fullWidth <= 0 || fullHeight <= 0) {
        throwJava(env, "java/lang/IllegalArgumentException", "bad size");
        return;
    }

    // 64-bit math so large frames can't overflow the size checks.
    const int64_t fullPx = static_cast<int64_t>(fullWidth) * fullHeight;
    if (fullPx * 4 > INT32_MAX) {
        throwJava(env, "java/lang/IllegalArgumentException", "frame too large");
        return;
    }
    if (env->GetArrayLength(prevArr) < fullPx || env->GetArrayLength(currArr) < fullPx ||
        env->GetArrayLength(nextArr) < fullPx) {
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

        stageBegin();
        Mat prevFull(fullHeight, fullWidth, CV_8UC1);
        Mat currFull(fullHeight, fullWidth, CV_8UC1);
        Mat nextFull(fullHeight, fullWidth, CV_8UC1);
        env->GetByteArrayRegion(prevArr, 0, static_cast<jsize>(fullPx), reinterpret_cast<jbyte*>(prevFull.data));
        env->GetByteArrayRegion(currArr, 0, static_cast<jsize>(fullPx), reinterpret_cast<jbyte*>(currFull.data));
        env->GetByteArrayRegion(nextArr, 0, static_cast<jsize>(fullPx), reinterpret_cast<jbyte*>(nextFull.data));
        if (env->ExceptionCheck()) return;   // JNI already queued the exception

        // Engine size: everything below (flow, filtering, recovery, fills) runs on frames
        // `down` times smaller than the video; the vectors are scaled back up at the end.
        int down, width, height;
        engineDimsFor(fullWidth, fullHeight, down, width, height);
        if (down != gLastEngineDown) { cache.valid = false; gLastEngineDown = down; }   // cached flows have another size
        Mat prevGray, currGray, nextGray;
        if (down > 1) {
            cv::resize(prevFull, prevGray, cv::Size(width, height), 0, 0, cv::INTER_AREA);
            cv::resize(currFull, currGray, cv::Size(width, height), 0, 0, cv::INTER_AREA);
            cv::resize(nextFull, nextGray, cv::Size(width, height), 0, 0, cv::INTER_AREA);
        } else {
            prevGray = prevFull; currGray = currFull; nextGray = nextFull;
        }
        const int64_t px = static_cast<int64_t>(width) * height;
        if (env->GetArrayLength(outArr) < px * 4) {
            throwJava(env, "java/lang/IllegalArgumentException", "output array too small for the engine size");
            return;
        }

        // --- Optical flow at reduced resolution -------------------------------
        const float fs = std::min(1.0f, flowScaleNow() * static_cast<float>(down));   // same absolute DIS size
        const bool scaled = fs < 0.999f;
        const int sw = scaled ? std::min(width,  std::max(32, cvRound(static_cast<double>(width)  * fs))) : width;
        const int sh = scaled ? std::min(height, std::max(32, cvRound(static_cast<double>(height) * fs))) : height;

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

        stageEnd(S_RESIZE);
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

        stageEnd(S_DIS);
        // Hard cut between the frames? Then that direction has no valid motion at all.
        // A neighbour that is byte-identical to the current frame (first / last frame of the
        // clip, or a duplicated frame) carries no motion. Treat that side as absent, so its
        // zeros are never borrowed into the real side, and mirror the real side at the end.
        const bool fwdStill  = sameBytes(currGray, nextGray);
        const bool backStill = sameBytes(currGray, prevGray);
        const bool fwdCut  = fwdStill  || detectSceneCut(currS, nextS, fwdS);
        const bool backCut = backStill || detectSceneCut(currS, prevS, backS);
        const bool anyCut  = fwdCut || backCut;

        // Back to full resolution (vectors scaled to full-resolution pixels).
        // Across a cut the raw flow is garbage: replace it by "no motion" so no later stage
        // (overlay detection, fast-motion fit, ...) can learn from it.
        Mat flowFwd       = upscaleFlow(fwdS,       width, height);
        Mat flowBack      = upscaleFlow(backS,      width, height);
        Mat flowFwdCheck  = upscaleFlow(fwdCheckS,  width, height);
        Mat flowBackCheck = upscaleFlow(backCheckS, width, height);
        if (fwdCut)  { flowFwd  = Mat::zeros(flowFwd.size(),  CV_32FC2); flowFwdCheck  = Mat::zeros(flowFwd.size(),  CV_32FC2); }
        if (backCut) { flowBack = Mat::zeros(flowBack.size(), CV_32FC2); flowBackCheck = Mat::zeros(flowBack.size(), CV_32FC2); }

        // Placeholder mapping: higher sensitivity = stricter consistency check
        // (4.0 px tolerance at 0.0, 0.5 px at 1.0). Adjust to taste.
        const float thresh = 4.0f - 3.5f * sensitivity;

        const float maxMag = kMaxMagFrac * static_cast<float>(std::max(width, height));
        const float maxMag2 = maxMag * maxMag;

        const float offMaxMag = kOffMaxMagFrac * static_cast<float>(std::max(width, height));
        const float offMaxMag2 = offMaxMag * offMaxMag;

        Mat fwdOk, backOk, fwdValid, backValid, fwdOff, backOff;
        consistencyFilter(flowFwd, flowFwdCheck, thresh, maxMag2, fwdOk, fwdValid,
                          gFast ? &fwdOff : nullptr, offMaxMag2);
        consistencyFilter(flowBack, flowBackCheck, thresh, maxMag2, backOk, backValid,
                          gFast ? &backOff : nullptr, offMaxMag2);

        // A cut direction owns no vectors: nothing is valid, nothing may be borrowed into it.
        if (fwdCut)  { fwdOk.setTo(0);  fwdValid.setTo(0);  if (gFast) fwdOff.setTo(0); }
        if (backCut) { backOk.setTo(0); backValid.setTo(0); if (gFast) backOff.setTo(0); }

        stageEnd(S_FILTER);
        // 1) Fit the camera model from *measured* vectors only (before any
        //    filling), so borrowed or guessed vectors cannot bias it.
        // 0) Static overlays: find them, and throw away their flow. Their
        //    (valid, zero) vectors would otherwise dominate the camera-model
        //    fit and be mistaken for "the scene does not move".
        Mat alphaEff;
        if (gOverlay) {
            // Uses the RAW flows (flowFwd / flowBack): see buildOverlayAlpha.
            buildOverlayAlpha(prevGray, currGray, nextGray, flowFwd, flowBack,
                              fwdValid, backValid, alphaEff);
            invalidateWhere(alphaEff, kOverlayInvalidAlpha, fwdOk,  fwdValid);
            invalidateWhere(alphaEff, kOverlayInvalidAlpha, backOk, backValid);
            if (gFast) {
                Mat ovMask;
                cv::compare(alphaEff, static_cast<double>(kOverlayInvalidAlpha), ovMask, cv::CMP_GT);
                fwdOff.setTo(0, ovMask);
                backOff.setTo(0, ovMask);
            }
        }

        Mat texOk;
        if (kUseGlobalFallback || gFast) buildTextureMask(currGray, texOk);

        stageEnd(S_OVERLAY);
        // 0b) Fast-motion recovery: vectors that land outside the frame could not be
        //     checked above. Validate them against a plane model and against the
        //     measured opposite-direction vector (see recoverOffFrame). Each direction
        //     is cross-checked against a snapshot of the other one's VERIFIED vectors.
        PlaneMotion offPmF, offPmB;   // plane models of fast-motion recovery (ok == false if unused)
        Mat fwdTouched = Mat::zeros(fwdOk.size(), CV_8UC1), backTouched = Mat::zeros(fwdOk.size(), CV_8UC1);
        if (gFast) {
            const Mat fwdOk0 = fwdOk.clone(),  fwdValid0 = fwdValid.clone();
            const Mat backOk0 = backOk.clone(), backValid0 = backValid.clone();
            const int minCand = static_cast<int>(kOffMinPixelFrac * static_cast<float>(px));
            const float minMag = kOffMinMagFrac * static_cast<float>(std::max(width, height));
            if (countFastOffFrameCandidates(flowFwd,  fwdOff,  fwdValid,  minMag) >= minCand ||
                countFastOffFrameCandidates(flowBack, backOff, backValid, minMag) >= minCand) {
                offPmF = fitFastPlane(flowFwd,  fwdOff,  texOk, fwdOk,  fwdValid);
                offPmB = fitFastPlane(flowBack, backOff, texOk, backOk, backValid);
            }
            int nF = 0, nB = 0;
            recoverFastMotion(flowFwd,  fwdOff,  texOk, currGray, nextGray, backOk0, backValid0, offPmF, offPmB, offMaxMag, fwdOk,  fwdValid,  fwdTouched,  &nF);
            recoverFastMotion(flowBack, backOff, texOk, currGray, prevGray, fwdOk0,  fwdValid0,  offPmB, offPmF, offMaxMag, backOk, backValid, backTouched, &nB);
            int aF = 0, aB = 0;
            arbitrateWithPlane(offPmF, currGray, nextGray, texOk, offMaxMag, fwdOk,  fwdValid,  fwdTouched,  &aF);
            arbitrateWithPlane(offPmB, currGray, prevGray, texOk, offMaxMag, backOk, backValid, backTouched, &aB);
            (void)aF; (void)aB;
        }

        stageEnd(S_FAST);
        GlobalMotion gFwd, gBack;
        PlaneMotion pFwd, pBack;
        if (kUseGlobalFallback) {
            gFwd  = estimateGlobalMotion(fwdOk,  fwdValid,  texOk);
            gBack = estimateGlobalMotion(backOk, backValid, texOk);
            if (gFine || offPmF.ok || offPmB.ok) {
                pFwd  = estimatePlaneMotion(fwdOk,  fwdValid,  texOk);
                pBack = estimatePlaneMotion(backOk, backValid, texOk);
            }
        }

        stageEnd(S_CAMERA);
        // 1b) Large jumps DIS lost. Done after the camera fit (so it cannot bias
        //     it) and before the fills (so they do not guess over these pixels).
        //     Matched vectors are not subject to kMaxMagFrac.
        if ((gLargeMotion || kAutoMoverRecovery) && !anyCut) {
            recoverMovers(currGray, prevGray, nextGray, flowFwd, flowBack, alphaEff,
                          fwdOk, fwdValid, backOk, backValid);
        }

        stageEnd(S_MOVERS);
        // Vectors measured so far; everything the fills below add is a guess.
        const Mat fwdMeasured = fwdValid.clone(), backMeasured = backValid.clone();

        // 2) Borrow from the other direction where only one passed.
        if (kUseCrossFill && !anyCut) {
            if (gFast) crossFillScaled(fwdOk, fwdValid, backOk, backValid, offPmF, offPmB);
            else       crossFill(fwdOk, fwdValid, backOk, backValid);
        }

        // 2b) Overlay region (+ margin): interpolate smoothly from everything
        //     around it, however far that is.
        if (gOverlay) {
            Mat ov;
            cv::compare(alphaEff, 0.1, ov, cv::CMP_GT);
            cv::dilate(ov, ov, cv::getStructuringElement(
                cv::MORPH_RECT, cv::Size(kOverlayMargin, kOverlayMargin)));
            pushPullFill(fwdOk,  fwdValid,  ov);
            pushPullFill(backOk, backValid, ov);
        }

        // 3) Rejected pixels near valid ones copy the nearest valid vector
        //    (keeps fast objects' interiors moving with the object).
        // Vectors that fast-motion recovery put there (plane model) may not donate to the
        // remaining rejected pixels: they would carry ground motion into whatever lies next
        // to the ground (a static HUD panel). Measured vectors donate exactly as before.
        if (gFast) {
            Mat fwdDonors, backDonors, notT;
            cv::bitwise_not(fwdTouched, notT);  cv::bitwise_and(fwdValid, notT, fwdDonors);
            cv::bitwise_not(backTouched, notT); cv::bitwise_and(backValid, notT, backDonors);
            fillRejectedNearest(fwdOk,  fwdValid,  kFillMaxDistPx, &fwdDonors);
            fillRejectedNearest(backOk, backValid, kFillMaxDistPx, &backDonors);
        } else {
            fillRejectedNearest(fwdOk,  fwdValid,  kFillMaxDistPx);
            fillRejectedNearest(backOk, backValid, kFillMaxDistPx);
        }

        // 3b) Check the copied / mirrored guesses against the pixels. Only these: the camera-
        //     and plane-model fills of step 4 describe continuous fields (a road in perspective)
        //     that "dominant motions" cannot, and fast-motion recovery validates them itself.
        if (kUseRefill) {
            Mat fwdGuess, backGuess, notM;
            cv::bitwise_not(fwdMeasured, notM);  cv::bitwise_and(fwdValid, notM, fwdGuess);
            cv::bitwise_not(backMeasured, notM); cv::bitwise_and(backValid, notM, backGuess);
            if (!fwdCut)  refillGuessed(currGray, nextGray, prevGray, fwdMeasured,  fwdGuess,  alphaEff, fwdOk);
            if (!backCut) refillGuessed(currGray, prevGray, nextGray, backMeasured, backGuess, alphaEff, backOk);
        }

        stageEnd(S_FILLS);
        // 4) Whatever is still rejected (far from any valid vector) gets the
        //    camera's motion.
        if (kUseGlobalFallback) {
            // Perspective (road) model wins when it explains clearly more
            // vectors than the affine camera model.
            if (pFwd.ok && (!gFwd.ok || pFwd.inlierFrac > 1.1f * gFwd.inlierFrac))
                fillRejectedWithPlane(pFwd, fwdOk, fwdValid);
            else if (gFwd.ok)
                fillRejectedWithGlobal(gFwd, fwdOk, fwdValid);

            if (pBack.ok && (!gBack.ok || pBack.inlierFrac > 1.1f * gBack.inlierFrac))
                fillRejectedWithPlane(pBack, backOk, backValid);
            else if (gBack.ok)
                fillRejectedWithGlobal(gBack, backOk, backValid);
        }

        stageEnd(S_REFILL);
        removeOutlierPatches(fwdOk, fwdMeasured);
        removeOutlierPatches(backOk, backMeasured);

        stageEnd(S_OUTLIER);
        Mat fwdSmoothed, backSmoothed;
        if (gSmoothLook) {
            smoothValidVectorsLowRes(fwdOk,  fwdValid,  currGray, fwdSmoothed);
            smoothValidVectorsLowRes(backOk, backValid, currGray, backSmoothed);
        } else {
            smoothValidVectors(fwdOk,  fwdValid,  currGray, fwdSmoothed);
            smoothValidVectors(backOk, backValid, currGray, backSmoothed);
        }

        stageEnd(S_SMOOTH);
        // Opaque overlay -> no blur on it (text stays sharp); translucent -> partial.
        if (gOverlay) {
            scaleByOpacity(alphaEff, fwdSmoothed);
            scaleByOpacity(alphaEff, backSmoothed);
        }

        // Constant velocity for the missing side (never across a real scene cut).
        if (backStill && !fwdCut)  fwdSmoothed.convertTo(backSmoothed, -1, -1.0);
        if (fwdStill && !backCut)  backSmoothed.convertTo(fwdSmoothed, -1, -1.0);

        // Interleave as fx, fy, bx, by per pixel (CV_32FC4).
        // `src` channels are numbered across the array: fwd = 0,1 and back = 2,3.
        const Mat src[2] = { fwdSmoothed, backSmoothed };
        Mat merged(height, width, CV_32FC4);
        const int fromTo[] = { 0, 0, 1, 1, 2, 2, 3, 3 };
        cv::mixChannels(src, 2, &merged, 1, fromTo, 4);

        // The vectors stay at engine size, in engine pixels: the GPU scales them to the frame
        // (flowScale in rsmb_vector_blur.frag), which is far less data to move around.
        CV_Assert(merged.isContinuous() &&
                  static_cast<int64_t>(merged.total()) * merged.channels() == px * 4);

        env->SetFloatArrayRegion(outArr, 0, static_cast<jsize>(px * 4),
                                 reinterpret_cast<const jfloat*>(merged.data));
    stageEnd(S_OUTPUT);
        ++gStageCalls;
    } catch (const std::exception& e) {   // also catches cv::Exception and bad_alloc
        cache.valid = false;              // never keep a half-finished cache
        if (!env->ExceptionCheck())
            throwJava(env, "java/lang/RuntimeException", e.what());
    }
}