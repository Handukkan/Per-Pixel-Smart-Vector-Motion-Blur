#include <mutex>
#include <opencv2/imgproc.hpp>

static std::mutex flowMutex;

static void throwJava(JNIEnv* env, const char* cls, const char* msg) {
    if (jclass c = env->FindClass(cls)) env->ThrowNew(c, msg);
}

extern "C" JNIEXPORT void JNICALL
Java_com_openvectorblur_NativeFlow_computeBidirectionalVectors(
        JNIEnv* env, jobject,
        jbyteArray prevArr, jbyteArray currArr, jbyteArray nextArr,
        jint width, jint height, jfloat sensitivity, jfloatArray outArr) {

    if (!disFlow) { throwJava(env, "java/lang/IllegalStateException", "initEngine not called"); return; }
    if (width <= 0 || height <= 0) { throwJava(env, "java/lang/IllegalArgumentException", "bad size"); return; }

    const jsize px = width * height;
    if (env->GetArrayLength(prevArr) < px || env->GetArrayLength(currArr) < px ||
        env->GetArrayLength(nextArr) < px || env->GetArrayLength(outArr) < px * 4) {
        throwJava(env, "java/lang/IllegalArgumentException", "array too small");
        return;
    }

    sensitivity = std::clamp(sensitivity, 0.0f, 1.0f);

    Mat prevGray(height, width, CV_8UC1), currGray(height, width, CV_8UC1), nextGray(height, width, CV_8UC1);
    env->GetByteArrayRegion(prevArr, 0, px, reinterpret_cast<jbyte*>(prevGray.data));
    env->GetByteArrayRegion(currArr, 0, px, reinterpret_cast<jbyte*>(currGray.data));
    env->GetByteArrayRegion(nextArr, 0, px, reinterpret_cast<jbyte*>(nextGray.data));

    try {
        std::lock_guard<std::mutex> lock(flowMutex);

        Mat flowFwd, flowBack, flowFwdCheck, flowBackCheck;
        disFlow->calc(currGray, nextGray, flowFwd);
        disFlow->calc(currGray, prevGray, flowBack);
        disFlow->calc(nextGray, currGray, flowFwdCheck);
        disFlow->calc(prevGray, currGray, flowBackCheck);

        // ... your per-pixel loop and blur here ...

        Mat merged;
        cv::merge(vecChannels, 4, merged);  // interleaves fx, fy, bx, by
        env->SetFloatArrayRegion(outArr, 0, px * 4, reinterpret_cast<float*>(merged.data));
    } catch (const cv::Exception& e) {
        throwJava(env, "java/lang/RuntimeException", e.what());
    }
}
