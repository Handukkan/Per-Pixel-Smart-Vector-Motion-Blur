#include <jni.h>
#include <opencv2/opencv.hpp>
#include <opencv2/video/tracking.hpp>
#include <vector>
#include <cmath>
#include <algorithm>

using namespace cv;

static Ptr<DISOpticalFlow> disFlow;

extern "C" JNIEXPORT void JNICALL
Java_com_openvectorblur_NativeFlow_initEngine(JNIEnv*, jobject) {
    disFlow = DISOpticalFlow::create(DISOpticalFlow::PRESET_MEDIUM);
    disFlow->setFinestScale(1);
    disFlow->setPatchSize(8);
    disFlow->setPatchStride(3);
    disFlow->setGradientDescentIterations(16);
    disFlow->setVariationalRefinementIterations(5);
    disFlow->setVariationalRefinementAlpha(20.0f);
    disFlow->setVariationalRefinementDelta(5.0f);
    disFlow->setVariationalRefinementGamma(10.0f);
}

extern "C" JNIEXPORT void JNICALL
Java_com_openvectorblur_NativeFlow_computeBidirectionalVectors(
        JNIEnv* env, jobject,
        jbyteArray prevGrayArr, jbyteArray currGrayArr, jbyteArray nextGrayArr,
        jint width, jint height, jfloat sensitivity, jfloatArray outRgbaVectors) {

    jbyte* prevPtr = env->GetByteArrayElements(prevGrayArr, nullptr);
    jbyte* currPtr = env->GetByteArrayElements(currGrayArr, nullptr);
    jbyte* nextPtr = env->GetByteArrayElements(nextGrayArr, nullptr);

    Mat prevGray(height, width, CV_8UC1, reinterpret_cast<unsigned char*>(prevPtr));
    Mat currGray(height, width, CV_8UC1, reinterpret_cast<unsigned char*>(currPtr));
    Mat nextGray(height, width, CV_8UC1, reinterpret_cast<unsigned char*>(nextPtr));

    Mat flowFwd, flowBack, flowFwdCheck, flowBackCheck;
    disFlow->calc(currGray, nextGray, flowFwd);        // Frame N -> N+1
    disFlow->calc(currGray, prevGray, flowBack);       // Frame N -> N-1
    disFlow->calc(nextGray, currGray, flowFwdCheck);   // Forward consistency check
    disFlow->calc(prevGray, currGray, flowBackCheck);  // Backward consistency check

    Mat vecChannels[4];
    for (int c = 0; c < 4; ++c) {
        vecChannels[c] = Mat::zeros(height, width, CV_32FC1);
    }

    float maxDriftSq = (1.02f - sensitivity) * 32.0f;
    maxDriftSq *= maxDriftSq;
    float maxLumaDiff = (1.05f - sensitivity) * 80.0f;

    for (int y = 0; y < height; ++y) {
        const Point2f* fwdRow  = flowFwd.ptr<Point2f>(y);
        const Point2f* backRow = flowBack.ptr<Point2f>(y);
        const uchar* currLuma  = currGray.ptr<uchar>(y);

        float* outFx = vecChannels[0].ptr<float>(y);
        float* outFy = vecChannels[1].ptr<float>(y);
        float* outBx = vecChannels[2].ptr<float>(y);
        float* outBy = vecChannels[3].ptr<float>(y);

        for (int x = 0; x < width; ++x) {
            Point2f vf = fwdRow[x];
            Point2f vb = backRow[x];

            // Forward Occlusion & Cut Check (Eliminates Jelly Frames)
            int fnx = std::clamp(static_cast<int>(std::round(x + vf.x)), 0, width - 1);
            int fny = std::clamp(static_cast<int>(std::round(y + vf.y)), 0, height - 1);
            Point2f vfInv = flowFwdCheck.at<Point2f>(fny, fnx);
            float fDriftSq = (vf.x + vfInv.x) * (vf.x + vfInv.x) + (vf.y + vfInv.y) * (vf.y + vfInv.y);
            float fLumaDiff = std::abs(static_cast<float>(currLuma[x]) - static_cast<float>(nextGray.at<uchar>(fny, fnx)));
            float confF = (fDriftSq > maxDriftSq || fLumaDiff > maxLumaDiff) ? 0.0f : 1.0f;

            // Backward Occlusion & Cut Check
            int bnx = std::clamp(static_cast<int>(std::round(x + vb.x)), 0, width - 1);
            int bny = std::clamp(static_cast<int>(std::round(y + vb.y)), 0, height - 1);
            Point2f vbInv = flowBackCheck.at<Point2f>(bny, bnx);
            float bDriftSq = (vb.x + vbInv.x) * (vb.x + vbInv.x) + (vb.y + vbInv.y) * (vb.y + vbInv.y);
            float bLumaDiff = std::abs(static_cast<float>(currLuma[x]) - static_cast<float>(prevGray.at<uchar>(bny, bnx)));
            float confB = (bDriftSq > maxDriftSq || bLumaDiff > maxLumaDiff) ? 0.0f : 1.0f;

            outFx[x] = (vf.x / static_cast<float>(width)) * confF;
            outFy[x] = (vf.y / static_cast<float>(height)) * confF;
            outBx[x] = (vb.x / static_cast<float>(width)) * confB;
            outBy[x] = (vb.y / static_cast<float>(height)) * confB;
        }
    }

    // Spatial Smoothing on Vectors (Anti-Halo Silhouette Snap)
    for (int c = 0; c < 4; ++c) {
        Mat smoothed;
        GaussianBlur(vecChannels[c], smoothed, Size(5, 5), 1.2);
        vecChannels[c] = smoothed;
    }

    std::vector<float> packedRgba(width * height * 4);
    for (int y = 0; y < height; ++y) {
        const float* fx = vecChannels[0].ptr<float>(y);
        const float* fy = vecChannels[1].ptr<float>(y);
        const float* bx = vecChannels[2].ptr<float>(y);
        const float* by = vecChannels[3].ptr<float>(y);
        for (int x = 0; x < width; ++x) {
            int idx = (y * width + x) * 4;
            packedRgba[idx + 0] = fx[x];
            packedRgba[idx + 1] = fy[x];
            packedRgba[idx + 2] = bx[x];
            packedRgba[idx + 3] = by[x];
        }
    }

    env->SetFloatArrayRegion(outRgbaVectors, 0, packedRgba.size(), packedRgba.data());

    env->ReleaseByteArrayElements(prevGrayArr, prevPtr, JNI_ABORT);
    env->ReleaseByteArrayElements(currGrayArr, currPtr, JNI_ABORT);
    env->ReleaseByteArrayElements(nextGrayArr, nextPtr, JNI_ABORT);
}
