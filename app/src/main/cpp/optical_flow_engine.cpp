#include <jni.h>

#include <algorithm>   // std::clamp (requires C++17)
#include <cstdint>
#include <exception>
#include <mutex>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video.hpp>   // cv::DISOpticalFlow

using cv::Mat;

static std::mutex flowMutex;
static cv::Ptr<cv::DISOpticalFlow> disFlow;   // guarded by flowMutex

static void throwJava(JNIEnv* env, const char* cls, const char* msg) {
    if (jclass c = env->FindClass(cls)) env->ThrowNew(c, msg);
}

// Forward-backward consistency check.
// For each pixel p with flow f(p), look up the reverse flow r at p + f(p).
// If |f(p) + r| exceeds `thresh` pixels, the vector is considered unreliable
// and is zeroed. Vectors pointing outside the frame are zeroed too.
static void consistencyFilter(const Mat& flow, const Mat& check, float thresh, Mat& out) {
    CV_Assert(flow.type() == CV_32FC2 && check.type() == CV_32FC2);
    CV_Assert(flow.size() == check.size());

    out = Mat::zeros(flow.size(), CV_32FC2);

    const int w = flow.cols;
    const int h = flow.rows;
    const float thresh2 = thresh * thresh;

    for (int y = 0; y < h; ++y) {
        const cv::Vec2f* f = flow.ptr<cv::Vec2f>(y);
        cv::Vec2f* o = out.ptr<cv::Vec2f>(y);

        for (int x = 0; x < w; ++x) {
            const float fx = f[x][0];
            const float fy = f[x][1];

            if (!std::isfinite(fx) || !std::isfinite(fy)) continue;

            const int tx = cvRound(x + fx);
            const int ty = cvRound(y + fy);

            if (tx < 0 || tx >= w || ty < 0 || ty >= h) continue;

            const cv::Vec2f& r = check.at<cv::Vec2f>(ty, tx);

            const float ex = fx + r[0];
            const float ey = fy + r[1];

            if (ex * ex + ey * ey <= thresh2) {
                o[x] = cv::Vec2f(fx, fy);
            }
        }
    }
}

static void smoothValidVectors(const Mat& in, Mat& out) {
    CV_Assert(in.type() == CV_32FC2);

    out = Mat::zeros(in.size(), CV_32FC2);

    constexpr int radius = 2;

    for (int y = 0; y < in.rows; ++y) {
        cv::Vec2f* o = out.ptr<cv::Vec2f>(y);

        for (int x = 0; x < in.cols; ++x) {
            float sumX = 0.0f;
            float sumY = 0.0f;
            float weightSum = 0.0f;

            for (int ky = -radius; ky <= radius; ++ky) {
                const int yy = y + ky;
                if (yy < 0 || yy >= in.rows) continue;

                const cv::Vec2f* row = in.ptr<cv::Vec2f>(yy);

                for (int kx = -radius; kx <= radius; ++kx) {
                    const int xx = x + kx;
                    if (xx < 0 || xx >= in.cols) continue;

                    const cv::Vec2f v = row[xx];

                    const float length2 = v[0] * v[0] + v[1] * v[1];
                    if (length2 < 1e-8f) continue;

                    // Reject obviously broken vector magnitudes.
                    if (std::sqrt(length2) > 300.0f) continue;

                    const float distance2 =
                        static_cast<float>(kx * kx + ky * ky);
                    const float weight =
                        std::exp(-distance2 / 3.0f);

                    sumX += v[0] * weight;
                    sumY += v[1] * weight;
                    weightSum += weight;
                }
            }

            if (weightSum > 0.0f) {
                o[x] = cv::Vec2f(
                    sumX / weightSum,
                    sumY / weightSum
                );
            }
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

        // All outputs are CV_32FC2 (x, y per pixel).
        Mat flowFwd, flowBack, flowFwdCheck, flowBackCheck;
        disFlow->calc(currGray, nextGray, flowFwd);        // curr -> next
        disFlow->calc(currGray, prevGray, flowBack);       // curr -> prev
        disFlow->calc(nextGray, currGray, flowFwdCheck);   // next -> curr
        disFlow->calc(prevGray, currGray, flowBackCheck);  // prev -> curr

        // Placeholder mapping: higher sensitivity = stricter consistency check
        // (4.0 px tolerance at 0.0, 0.5 px at 1.0). Adjust to taste.
        const float thresh = 4.0f - 3.5f * sensitivity;

        Mat fwdOk, backOk;
        consistencyFilter(flowFwd, flowFwdCheck, thresh, fwdOk);
        consistencyFilter(flowBack, flowBackCheck, thresh, backOk);
        Mat fwdSmoothed;
        Mat backSmoothed;
        smoothValidVectors(fwdOk, fwdSmoothed);
        smoothValidVectors(backOk, backSmoothed);
        
        fwdOk = fwdSmoothed;
        backOk = backSmoothed;

        // Interleave as fx, fy, bx, by per pixel.
        std::vector<Mat> f, b;
        cv::split(fwdOk, f);    // f[0] = fx, f[1] = fy
        cv::split(backOk, b);   // b[0] = bx, b[1] = by

        const Mat chans[4] = { f[0], f[1], b[0], b[1] };
        Mat merged;
        cv::merge(chans, 4, merged);   // CV_32FC4

        CV_Assert(merged.isContinuous() &&
                  static_cast<int64_t>(merged.total()) * merged.channels() == px * 4);

        env->SetFloatArrayRegion(outArr, 0, static_cast<jsize>(px * 4),
                                 reinterpret_cast<const jfloat*>(merged.data));
    } catch (const std::exception& e) {   // also catches cv::Exception and bad_alloc
        if (!env->ExceptionCheck())
            throwJava(env, "java/lang/RuntimeException", e.what());
    }
}
