#include <jni.h>

#include <algorithm>   // std::clamp (requires C++17), std::min, std::max
#include <cmath>       // std::isfinite, std::sqrt, std::exp, std::fabs
#include <cstdint>
#include <exception>
#include <mutex>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>   // Sobel, boxFilter (used for the texture mask)
#include <opencv2/video.hpp>     // cv::DISOpticalFlow

using cv::Mat;

static std::mutex flowMutex;
static cv::Ptr<cv::DISOpticalFlow> disFlow;   // guarded by flowMutex

// ---------------------------------------------------------------------------
// Tunables
// ---------------------------------------------------------------------------

// Forward-backward check: allowed squared error = thresh^2 + kRelTol * (|f|^2 + |r|^2).
static constexpr float kRelTol = 0.01f;

// Vectors longer than this fraction of the larger frame side are treated as broken.
static constexpr float kMaxMagFrac = 0.25f;

static constexpr int kRadius = 2;   // smoothing radius

// Global-motion (camera) fallback.
// Rejected pixels (occlusions, flat areas, bad flow) get the camera's motion
// instead of (0, 0). Set to false to get the previous behaviour.
static constexpr bool  kUseGlobalFallback = true;
static constexpr int   kRansacIters       = 96;
static constexpr int   kMinSamples        = 100;    // need at least this many reliable points
static constexpr float kMinInlierFrac     = 0.30f;  // camera must explain >= 30 % of them
static constexpr float kInlierTolPx       = 1.5f;   // inlier tolerance (pixels) ...
static constexpr float kInlierTolRel      = 0.05f;  // ... plus 5 % of the predicted speed
// Mean Sobel magnitude over a 9x9 window (Sobel 3x3 gives ~8x the per-pixel
// slope, so 16 is roughly 2 gray levels per pixel). Below this the area is
// "flat" and its flow is not trusted for estimating the camera model.
static constexpr float kTextureThresh     = 16.0f;

static void throwJava(JNIEnv* env, const char* cls, const char* msg) {
    if (jclass c = env->FindClass(cls)) env->ThrowNew(c, msg);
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
static void consistencyFilter(const Mat& flow, const Mat& check, float thresh,
                              float maxMag2, Mat& out, Mat& valid) {
    CV_Assert(flow.type() == CV_32FC2 && check.type() == CV_32FC2);
    CV_Assert(flow.size() == check.size());

    out = Mat::zeros(flow.size(), CV_32FC2);
    valid = Mat::zeros(flow.size(), CV_8UC1);

    const int w = flow.cols;
    const int h = flow.rows;
    const float thresh2 = thresh * thresh;

    for (int y = 0; y < h; ++y) {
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
}

// ---------------------------------------------------------------------------
// Global (camera) motion fallback
// ---------------------------------------------------------------------------

// Affine motion model in normalised coordinates:
//   fx = a0*u + a1*v + a2
//   fy = b0*u + b1*v + b2
// where u = (x - cx) / s, v = (y - cy) / s, s = max(w, h) / 2.
// Covers pans, zooms and roll. Written by hand so no extra OpenCV module
// (calib3d) is needed.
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

    // Small deterministic xorshift RNG (same result every run, no <random> needed).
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

    // The camera has to explain a good share of the reliable vectors,
    // otherwise there is no dominant global motion to fall back on.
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

// Smooths the *valid* vectors only.
//  - Pixels still marked invalid stay (0, 0).
//  - Valid zero vectors (static pixels) take part in the average.
//  - Neighbours whose vector differs a lot from the centre's get a low weight,
//    so foreground and background vectors are not blended across edges.
static void smoothValidVectors(const Mat& in, const Mat& valid, Mat& out) {
    CV_Assert(in.type() == CV_32FC2 && valid.type() == CV_8UC1);
    CV_Assert(in.size() == valid.size());

    out = Mat::zeros(in.size(), CV_32FC2);

    constexpr int kSize = 2 * kRadius + 1;
    float spatial[kSize][kSize];
    for (int ky = -kRadius; ky <= kRadius; ++ky) {
        for (int kx = -kRadius; kx <= kRadius; ++kx) {
            spatial[ky + kRadius][kx + kRadius] =
                std::exp(-static_cast<float>(kx * kx + ky * ky) / 3.0f);
        }
    }

    for (int y = 0; y < in.rows; ++y) {
        const cv::Vec2f* inRow = in.ptr<cv::Vec2f>(y);
        const uchar* validRow = valid.ptr<uchar>(y);
        cv::Vec2f* o = out.ptr<cv::Vec2f>(y);

        for (int x = 0; x < in.cols; ++x) {
            if (!validRow[x]) continue;

            const cv::Vec2f c = inRow[x];
            const float cLen = std::sqrt(c[0] * c[0] + c[1] * c[1]);

            const float s = 0.15f * cLen + 1.0f;
            const float invS2 = 1.0f / (s * s);

            float sumX = 0.0f;
            float sumY = 0.0f;
            float weightSum = 0.0f;

            for (int ky = -kRadius; ky <= kRadius; ++ky) {
                const int yy = y + ky;
                if (yy < 0 || yy >= in.rows) continue;

                const cv::Vec2f* row = in.ptr<cv::Vec2f>(yy);
                const uchar* vRow = valid.ptr<uchar>(yy);

                for (int kx = -kRadius; kx <= kRadius; ++kx) {
                    const int xx = x + kx;
                    if (xx < 0 || xx >= in.cols) continue;
                    if (!vRow[xx]) continue;

                    const cv::Vec2f v = row[xx];
                    const float dx = v[0] - c[0];
                    const float dy = v[1] - c[1];

                    const float range = 1.0f / (1.0f + (dx * dx + dy * dy) * invS2);
                    const float weight = spatial[ky + kRadius][kx + kRadius] * range;

                    sumX += v[0] * weight;
                    sumY += v[1] * weight;
                    weightSum += weight;
                }
            }

            // The centre pixel is valid and has weight 1, so weightSum > 0.
            o[x] = cv::Vec2f(sumX / weightSum, sumY / weightSum);
        }
    }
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

        // All outputs are CV_32FC2 (x, y per pixel). They start empty, so DIS
        // does not treat them as an initial flow.
        Mat flowFwd, flowBack, flowFwdCheck, flowBackCheck;
        disFlow->calc(currGray, nextGray, flowFwd);        // curr -> next
        disFlow->calc(currGray, prevGray, flowBack);       // curr -> prev
        disFlow->calc(nextGray, currGray, flowFwdCheck);   // next -> curr
        disFlow->calc(prevGray, currGray, flowBackCheck);  // prev -> curr

        // Placeholder mapping: higher sensitivity = stricter consistency check
        // (4.0 px tolerance at 0.0, 0.5 px at 1.0). Adjust to taste.
        const float thresh = 4.0f - 3.5f * sensitivity;

        const float maxMag = kMaxMagFrac * static_cast<float>(std::max(width, height));
        const float maxMag2 = maxMag * maxMag;

        Mat fwdOk, backOk, fwdValid, backValid;
        consistencyFilter(flowFwd, flowFwdCheck, thresh, maxMag2, fwdOk, fwdValid);
        consistencyFilter(flowBack, flowBackCheck, thresh, maxMag2, backOk, backValid);

        // Camera-motion fallback: estimate the dominant motion from the
        // reliable, textured vectors and use it for rejected pixels.
        if (kUseGlobalFallback) {
            Mat texOk;
            buildTextureMask(currGray, texOk);

            const GlobalMotion gFwd  = estimateGlobalMotion(fwdOk,  fwdValid,  texOk);
            const GlobalMotion gBack = estimateGlobalMotion(backOk, backValid, texOk);

            if (gFwd.ok)  fillRejectedWithGlobal(gFwd,  fwdOk,  fwdValid);
            if (gBack.ok) fillRejectedWithGlobal(gBack, backOk, backValid);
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
        if (!env->ExceptionCheck())
            throwJava(env, "java/lang/RuntimeException", e.what());
    }
}
