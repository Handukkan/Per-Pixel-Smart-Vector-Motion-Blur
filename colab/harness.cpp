// Runs the REAL engine (optical_flow_engine.cpp) on PNG frames f000.png.. through a stub JNIEnv.
// usage: harness <dir> <first> <last> <outprefix> <overlay> <fine> <large> <sens> [fast=0]
#include ENGINE_CPP
#include <cstdio>
#include <string>
#include <opencv2/imgcodecs.hpp>

struct FakeArr { void* data; jsize len; };
static jsize F_GetArrayLength(JNIEnv*, jarray a) { return ((FakeArr*)a)->len; }
static void F_GetByteArrayRegion(JNIEnv*, jbyteArray a, jsize s, jsize l, jbyte* buf) {
    memcpy(buf, (char*)((FakeArr*)a)->data + s, l);
}
static void F_SetFloatArrayRegion(JNIEnv*, jfloatArray a, jsize s, jsize l, const jfloat* buf) {
    memcpy((char*)((FakeArr*)a)->data + s * 4, buf, (size_t)l * 4);
}
static jboolean F_ExceptionCheck(JNIEnv*) { return JNI_FALSE; }
static jclass F_FindClass(JNIEnv*, const char*) { return nullptr; }

static cv::Mat gray(const std::string& p) {
    cv::Mat m = cv::imread(p, cv::IMREAD_GRAYSCALE);
    if (m.empty()) { fprintf(stderr, "cannot read %s\n", p.c_str()); exit(2); }
    return m;
}

int main(int argc, char** argv) {
    if (argc < 9) { fprintf(stderr, "usage: dir first last outprefix overlay fine large sens\n"); return 1; }
    std::string dir = argv[1];
    int first = atoi(argv[2]), last = atoi(argv[3]);
    std::string outp = argv[4];
    bool ov = atoi(argv[5]), fine = atoi(argv[6]), large = atoi(argv[7]); bool fast = argc > 9 ? atoi(argv[9]) : false;
    float sens = (float)atof(argv[8]);

    JNINativeInterface_ tbl; memset(&tbl, 0, sizeof(tbl));
    tbl.GetArrayLength = F_GetArrayLength;
    tbl.GetByteArrayRegion = F_GetByteArrayRegion;
    tbl.SetFloatArrayRegion = F_SetFloatArrayRegion;
    tbl.ExceptionCheck = F_ExceptionCheck;
    tbl.FindClass = F_FindClass;
    JNIEnv_ envObj; const JNINativeInterface_* ptr = &tbl; memcpy((void*)&envObj, &ptr, sizeof(ptr));
    JNIEnv* env = &envObj;

    Java_com_openvectorblur_NativeFlow_initEngine(env, nullptr);
    Java_com_openvectorblur_NativeFlow_configure(env, nullptr, ov, fine, large, fast);
    // optional 10th argument: "Smooth look" (the app's default is on) low-pass filters the vectors
    Java_com_openvectorblur_NativeFlow_setSmoothVectors(env, nullptr, (argc > 10 && atoi(argv[10])) ? JNI_TRUE : JNI_FALSE);

    char buf[512];
    for (int i = first; i <= last; ++i) {
        snprintf(buf, sizeof buf, "%s/f%05d.png", dir.c_str(), i - 1); cv::Mat p = gray(buf);
        snprintf(buf, sizeof buf, "%s/f%05d.png", dir.c_str(), i);     cv::Mat c = gray(buf);
        snprintf(buf, sizeof buf, "%s/f%05d.png", dir.c_str(), i + 1); cv::Mat n = gray(buf);
        int w = c.cols, h = c.rows;
        FakeArr pa{p.data, (jsize)(w*h)}, ca{c.data, (jsize)(w*h)}, na{n.data, (jsize)(w*h)};
        std::vector<float> out((size_t)w*h*4, 0.f);
        FakeArr oa{out.data(), (jsize)out.size()};
        Java_com_openvectorblur_NativeFlow_computeBidirectionalVectors(
            env, nullptr, (jbyteArray)&pa, (jbyteArray)&ca, (jbyteArray)&na, w, h, sens, (jfloatArray)&oa);
        snprintf(buf, sizeof buf, "%s_%05d.bin", outp.c_str(), i);
        FILE* f = fopen(buf, "wb"); fwrite(out.data(), 4, out.size(), f); fclose(f);
    }
    return 0;
}
