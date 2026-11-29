#include <jni.h>

#include <algorithm>   // std::clamp (requires C++17), std::min
#include <cmath>       // std::isfinite, std::sqrt, std::exp
#include <cstdint>
#include <exception>
#include <mutex>

#include <opencv2/core.hpp>
#include <opencv2/video.hpp>   // cv::DISOpticalFlow

using cv::Mat;

static std::mutex flowMutex;
static cv::Ptr<cv::DISOpticalFlow> disFlow;   // guarded by flowMutex

// Forward-backward check: allowed squared error = thresh^2 + kRelTol * (|f|^2 + |r|^2).
// The relative term stops fast-moving pixels from being rejected just because
// their absolute error is larger (standard Sundaram et al. criterion).
static constexpr float kRelTol = 0.01f;

// Vectors longer than this fraction of the larger frame side are treated as
// broken. (The old code used a fixed 300 px, which is wrong for 4K or for 360p.)
static constexpr float kMaxMagFrac = 0.25f;

static constexpr int kRadius = 2;

static void throwJava(JNIEnv* env, const char* cls, const char* msg) {
    if (jclass c = env->FindClass(cls)) env->ThrowNew(c, msg);
}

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

// Forward-backward consistency check.
// For each pixel p with flow f(p), look up the reverse flow r at p + f(p).
// If |f(p) + r| is too large the vector is unreliable.
//
// Outputs:
//   out   : the flow, with unreliable vectors zeroed
//   valid : 255 where the vector passed, 0 where it was rejected
// The mask is needed because a *valid* zero vector (static pixel) and a
// *rejected* vector would otherwise both look like (0, 0).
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

// Edge-aware smoothing of the *valid* vectors only.
//
//  - Rejected pixels stay (0, 0): we do not invent motion for them. Filling
//    them from neighbours pushes object motion into the background at
//    disocclusions, which shows up as halos / a gel-like look.
//  - Valid zero vectors (static pixels) take part in the average like any
//    other valid vector. The old version skipped them, so moving vectors
//    leaked into static neighbours.
//  - Neighbours whose vector differs a lot from the centre's get a low
//    weight, so foreground and background vectors are not blended into
//    in-between motions across object edges.
static void smoothValidVectors(const Mat& in, const Mat& valid, Mat& out) {
    CV_Assert(in.type() == CV_32FC2 && valid.type() == CV_8UC1);
    CV_Assert(in.size() == valid.size());

    out = Mat::zeros(in.size(), CV_32FC2);

    // Spatial weights are the same for every pixel: compute them once.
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

            // Tolerance grows with speed (10-15 % of the speed, at least 1 px).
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

                    // Cheap edge-stopping weight (no exp per tap).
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

    // std::clamp passes NaN straight through, which would make every vector
    // fail the consistency check. Guard it explicitly.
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
